//! Paired per-site internal representation health diagnostics (`A4.06`):
//! computes activation energy, dead-channel ratio, centered covariance eigenvalues + exact FP64
//! effective rank (`r <= min(N - 1, D)`), linear probe separability, gradient norm, and causal
//! intervention delta on an identical valid token mask across all sites.

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Default CPU exact Gram diagonalization limits (matching `0008-covariance-rank.patch`).
pub const DEFAULT_MAX_GRAM_DIM: usize = 256;
pub const DEFAULT_MAX_GRAM_WORK: usize = 134_217_728;

/// Standard architectural observation sites paired on identical valid tokens (`A4.06`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReprSiteKind {
    Embedding,
    LayerIn,
    LayerOut,
    SharedBranch,
    RoutedBranch,
    PreProjH,
    PostProjZ,
    Predictor,
}

/// Diagnostic classification cleanly separating constant collapse, sample insufficiency,
/// low-rank collapse, and high-rank task information loss (budget violations return `Err`!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReprHealthStatus {
    Healthy,
    ConstantZeroEnergy,
    InsufficientSamples,
    LowRankCollapse,
    InformationLoss,
}

/// Configuration thresholds and resource budgets for paired representation health audits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReprHealthConfig {
    pub max_gram_dim: usize,
    pub max_gram_work: usize,
    pub dead_channel_var_eps: f64,
    pub min_effective_rank: f64,
    pub min_linear_probe_accuracy: f64,
}

impl Default for ReprHealthConfig {
    fn default() -> Self {
        Self {
            max_gram_dim: DEFAULT_MAX_GRAM_DIM,
            max_gram_work: DEFAULT_MAX_GRAM_WORK,
            dead_channel_var_eps: 1e-12,
            min_effective_rank: 1.5,
            min_linear_probe_accuracy: 0.65,
        }
    }
}

/// Raw capture for one architectural site aligned to a batch of `total_tokens` positions.
#[derive(Clone, Debug)]
pub struct SiteCaptureInput<'a> {
    pub site: ReprSiteKind,
    pub layer_index: usize,
    /// Per-token hidden vectors `[total_tokens][dim]`.
    pub activations: &'a [Vec<f32>],
    /// Optional per-token upstream gradients `[total_tokens][dim]` on the same positions.
    pub gradients: Option<&'a [Vec<f32>]>,
    /// Optional binary/multi-class task labels per token for linear probe separability.
    pub probe_labels: Option<&'a [usize]>,
    /// Optional measured task metric delta under causal intervention at this site.
    pub causal_intervention_delta: Option<f64>,
}

/// Complete representation health report for one site on the shared valid token mask.
#[derive(Clone, Debug, PartialEq)]
pub struct SiteReprHealthReport {
    pub site: ReprSiteKind,
    pub layer_index: usize,
    pub valid_token_count: usize,
    pub channel_dim: usize,
    /// Mean squared activation energy over valid tokens & channels.
    pub activation_energy: f64,
    /// Trace of centered sample covariance `sum_i lambda_i`.
    pub centered_variance_energy: f64,
    /// Fraction of channels whose variance across valid tokens is `<= dead_channel_var_eps`.
    pub dead_channel_ratio: f64,
    /// Descending non-negative eigenvalues of centered sample covariance `(1/(N-1)) X_c^T X_c`.
    pub covariance_eigenvalues: Vec<f64>,
    /// Exact FP64 entropy effective rank `exp(-sum p ln p) <= min(N - 1, D)`, or `None` when `N < 2`.
    pub effective_rank: Option<f64>,
    /// Linear prototype/centroid probe accuracy on valid tokens (if labels provided).
    pub linear_probe_accuracy: Option<f64>,
    /// L2 norm of gradients across valid tokens (if gradients provided).
    pub grad_norm: Option<f64>,
    /// Measured causal intervention delta at this site (if supplied).
    pub causal_intervention_delta: Option<f64>,
    pub status: ReprHealthStatus,
}

/// Computes centered covariance eigenvalues and exact FP64 effective rank (`exp(-sum p ln p)`).
/// - Returns `Ok((Vec::new(), None, 0.0))` when `N < 2` (`InsufficientSamples`).
/// - Returns `Ok((vec![0.0; m], Some(0.0), 0.0))` when centered trace == 0 (`ConstantZeroEnergy`).
/// - Returns `Err(Compose(BudgetExceeded))` when `min(N, D) > max_gram_dim` or work exceeds budget —
///   NEVER subsampling and NEVER reporting `0` on budget overflow!
pub fn exact_centered_covariance_spectrum(
    rows: &[Vec<f32>],
    max_gram_dim: usize,
    max_gram_work: usize,
) -> CoreResult<(Vec<f64>, Option<f64>, f64)> {
    let n = rows.len();
    if n == 0 {
        return Ok((Vec::new(), None, 0.0));
    }
    let d = rows[0].len();
    if d == 0
        || rows
            .iter()
            .any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
    {
        return Err(CoreError::InvalidLayout(
            "representation matrix requires non-empty finite equal-width rows",
        ));
    }
    if n < 2 {
        return Ok((Vec::new(), None, 0.0));
    }

    let m = n.min(d);
    let width = n.max(d);
    if m > max_gram_dim
        || n.checked_mul(d)
            .and_then(|v| v.checked_mul(m))
            .is_none_or(|work| work > max_gram_work)
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BudgetExceeded,
            "",
            None,
            Some("covariance_gram".to_string()),
            format!("min(N,D) <= {max_gram_dim} and N*D*min(N,D) <= {max_gram_work}"),
            format!("N={n} D={d} m={m}"),
            "exact full-dimension Gram budget exceeded; never report 0 or silently subsample",
        )));
    }

    let mut mean = vec![0.0_f64; d];
    for row in rows {
        for (acc, &v) in mean.iter_mut().zip(row) {
            *acc += f64::from(v);
        }
    }
    for v in &mut mean {
        *v /= n as f64;
    }

    let centered = |a: usize, b: usize| -> f64 {
        let (r, c) = if n <= d { (a, b) } else { (b, a) };
        f64::from(rows[r][c]) - mean[c]
    };

    let mut gram = vec![0.0_f64; m * m];
    let mut raw_trace = 0.0_f64;
    for i in 0..m {
        for j in i..m {
            let dot: f64 = (0..width).map(|k| centered(i, k) * centered(j, k)).sum();
            gram[i * m + j] = dot;
            gram[j * m + i] = dot;
        }
        raw_trace += gram[i * m + i];
    }

    if raw_trace <= 0.0 || !raw_trace.is_finite() {
        return Ok((vec![0.0_f64; m], Some(0.0), 0.0));
    }

    let cov_trace = raw_trace / ((n - 1) as f64);
    for g in &mut gram {
        *g /= raw_trace;
    }

    // Cyclic symmetric Jacobi diagonalization on normalized Gram matrix
    let mut converged = false;
    for _ in 0..64 {
        let mut changed = false;
        for p in 0..m {
            for q in p + 1..m {
                let a = gram[p * m + q];
                if a.abs() <= 1e-14 {
                    continue;
                }
                changed = true;
                let t0 = (gram[q * m + q] - gram[p * m + p]) / (2.0 * a);
                let t = t0.signum() / (t0.abs() + t0.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                gram[p * m + p] -= t * a;
                gram[q * m + q] += t * a;
                gram[p * m + q] = 0.0;
                gram[q * m + p] = 0.0;
                for r in 0..m {
                    if r == p || r == q {
                        continue;
                    }
                    let (u, v) = (gram[r * m + p], gram[r * m + q]);
                    gram[r * m + p] = c * u - s * v;
                    gram[p * m + r] = gram[r * m + p];
                    gram[r * m + q] = s * u + c * v;
                    gram[q * m + r] = gram[r * m + q];
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(CoreError::NumericalFault(
            "centered covariance Jacobi diagonalization did not converge",
        ));
    }

    let mut norm_eigs: Vec<f64> = (0..m).map(|i| gram[i * m + i].max(0.0)).collect();
    norm_eigs.sort_by(|a, b| b.total_cmp(a));

    let pos_eigs: Vec<f64> = norm_eigs.iter().copied().filter(|&v| v > 1e-14).collect();
    let sum_p: f64 = pos_eigs.iter().sum();
    if !sum_p.is_finite() || sum_p <= 0.0 {
        return Ok((vec![0.0_f64; m], Some(0.0), 0.0));
    }
    let entropy: f64 = pos_eigs
        .iter()
        .map(|&v| {
            let p = v / sum_p;
            -p * p.ln()
        })
        .sum();
    let rank = entropy.exp();
    let theoretical_cap = (n - 1).min(d) as f64;
    if !rank.is_finite() || rank > theoretical_cap + 1e-7 {
        return Err(CoreError::NumericalFault(
            "effective rank violated theoretical upper bound min(N-1, D)",
        ));
    }
    let cov_eigs: Vec<f64> = norm_eigs.iter().map(|&v| v * cov_trace).collect();
    Ok((cov_eigs, Some(rank.min(theoretical_cap)), cov_trace))
}

/// Evaluates paired representation health across multiple sites using the EXACT SAME valid token mask!
pub fn evaluate_paired_repr_health(
    sites: &[SiteCaptureInput<'_>],
    valid_token_mask: &[bool],
    cfg: ReprHealthConfig,
) -> CoreResult<Vec<SiteReprHealthReport>> {
    if sites.is_empty() || valid_token_mask.is_empty() {
        return Err(CoreError::InvalidLayout(
            "evaluate_paired_repr_health requires non-empty sites and valid_token_mask",
        ));
    }
    let total_tokens = valid_token_mask.len();
    let mut reports = Vec::with_capacity(sites.len());

    for cap in sites {
        if cap.activations.len() != total_tokens {
            return Err(CoreError::InvalidLayout(
                "site activation token count disagrees with shared valid_token_mask",
            ));
        }
        if let Some(grads) = cap.gradients {
            if grads.len() != total_tokens {
                return Err(CoreError::InvalidLayout(
                    "site gradient token count disagrees with shared valid_token_mask",
                ));
            }
        }
        if let Some(labels) = cap.probe_labels {
            if labels.len() != total_tokens {
                return Err(CoreError::InvalidLayout(
                    "site probe_labels count disagrees with shared valid_token_mask",
                ));
            }
        }

        let valid_rows: Vec<Vec<f32>> = cap
            .activations
            .iter()
            .zip(valid_token_mask)
            .filter(|&(_, &ok)| ok)
            .map(|(row, _)| row.clone())
            .collect();
        let valid_count = valid_rows.len();
        let d = cap.activations.first().map_or(0, Vec::len);
        if d == 0 {
            return Err(CoreError::InvalidLayout(
                "site capture has zero channel dim",
            ));
        }

        let activation_energy = if valid_count == 0 {
            0.0
        } else {
            let sum_sq: f64 = valid_rows
                .iter()
                .flat_map(|r| r.iter())
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            sum_sq / ((valid_count * d) as f64)
        };

        let dead_channel_ratio = if valid_count < 2 {
            0.0
        } else {
            let mut mean = vec![0.0_f64; d];
            for r in &valid_rows {
                for (m, &v) in mean.iter_mut().zip(r) {
                    *m += f64::from(v) / (valid_count as f64);
                }
            }
            let mut dead = 0_usize;
            for c in 0..d {
                let var: f64 = valid_rows
                    .iter()
                    .map(|r| {
                        let diff = f64::from(r[c]) - mean[c];
                        diff * diff
                    })
                    .sum::<f64>()
                    / ((valid_count - 1) as f64);
                if var <= cfg.dead_channel_var_eps {
                    dead += 1;
                }
            }
            (dead as f64) / (d as f64)
        };

        let (cov_eigs, eff_rank, cov_trace) =
            exact_centered_covariance_spectrum(&valid_rows, cfg.max_gram_dim, cfg.max_gram_work)?;

        let grad_norm = match cap.gradients {
            Some(grads) => {
                let mut sq = 0.0_f64;
                for (row, &ok) in grads.iter().zip(valid_token_mask) {
                    if !ok {
                        continue;
                    }
                    if row.len() != d || row.iter().any(|v| !v.is_finite()) {
                        return Err(CoreError::InvalidLayout("invalid site gradient row"));
                    }
                    for &v in row {
                        sq += f64::from(v) * f64::from(v);
                    }
                }
                Some(sq.sqrt())
            }
            None => None,
        };

        let linear_probe_accuracy = match cap.probe_labels {
            Some(labels) if valid_count >= 2 => {
                let valid_labels: Vec<usize> = labels
                    .iter()
                    .zip(valid_token_mask)
                    .filter_map(|(&l, &ok)| ok.then_some(l))
                    .collect();
                Some(leave_one_out_centroid_probe(&valid_rows, &valid_labels))
            }
            _ => None,
        };

        let status = if valid_count < 2 {
            ReprHealthStatus::InsufficientSamples
        } else if cov_trace == 0.0 {
            ReprHealthStatus::ConstantZeroEnergy
        } else if (centered_rank_cap(valid_count, d) as f64) + 1e-9 < cfg.min_effective_rank {
            // Centered sample covariance rank is bounded by min(N - 1, D); e.g. N=2 has cap=1.0
            // which can never satisfy min_effective_rank=1.5, so mark InsufficientSamples (D16A).
            ReprHealthStatus::InsufficientSamples
        } else if dead_channel_ratio >= 1.0 - 1e-12 {
            // Uniformly dead / collapsed channels below variance eps MUST NOT be classified Healthy (D16B).
            ReprHealthStatus::ConstantZeroEnergy
        } else if eff_rank.is_some_and(|r| r < cfg.min_effective_rank) {
            ReprHealthStatus::LowRankCollapse
        } else if linear_probe_accuracy.is_some_and(|acc| acc < cfg.min_linear_probe_accuracy) {
            ReprHealthStatus::InformationLoss
        } else {
            ReprHealthStatus::Healthy
        };

        reports.push(SiteReprHealthReport {
            site: cap.site,
            layer_index: cap.layer_index,
            valid_token_count: valid_count,
            channel_dim: d,
            activation_energy,
            centered_variance_energy: cov_trace,
            dead_channel_ratio,
            covariance_eigenvalues: cov_eigs,
            effective_rank: eff_rank,
            linear_probe_accuracy,
            grad_norm,
            causal_intervention_delta: cap.causal_intervention_delta,
            status,
        });
    }

    Ok(reports)
}

/// Theoretical centered covariance rank ceiling `min(N - 1, D)` for `N` valid samples of width `D` (D16A).
#[must_use]
pub const fn centered_rank_cap(valid_n: usize, dim: usize) -> usize {
    let n_minus_1 = valid_n.saturating_sub(1);
    if n_minus_1 < dim { n_minus_1 } else { dim }
}

/// Action-conditioned JEPA trajectory control metrics paired with pre-/post-projection rank
/// diagnostics and holdout transfer task accuracy (D16B).
#[derive(Clone, Debug, PartialEq)]
pub struct JepaActionControlAudit {
    pub trajectory_count: usize,
    pub true_action_mse: f64,
    pub shuffled_action_mse: f64,
    pub mismatched_successor_mse: f64,
    pub no_action_mse: f64,
    pub multistep_rollout_mse: f64,
    pub pre_proj_rank: Option<f64>,
    pub post_proj_rank: Option<f64>,
    pub pre_proj_rank_cap: usize,
    pub post_proj_rank_cap: usize,
    pub holdout_transfer_probe_accuracy: Option<f64>,
    pub action_controls_passed: bool,
    pub rank_degradation_detected: bool,
    pub generalization_claimed: bool,
}

/// Audits pre-projection `H` and post-projection `Z` on the exact same valid trajectory mask
/// alongside JEPA action controls and an optional independent holdout transfer task (D16B).
///
/// Even when action controls pass (`true < shuffled`, `true < mismatched`, `true < no_action`),
/// a rank drop (e.g. `4 -> 1`) and holdout transfer failure are recorded separately so action
/// predictability is never conflated with general representation preservation.
#[allow(clippy::too_many_arguments)]
pub fn audit_jepa_projection_and_controls(
    pre_proj_h: &[Vec<f32>],
    post_proj_z: &[Vec<f32>],
    valid_mask: &[bool],
    holdout_transfer_labels: Option<&[usize]>,
    trajectory_count: usize,
    true_action_mse: f64,
    shuffled_action_mse: f64,
    mismatched_successor_mse: f64,
    no_action_mse: f64,
    multistep_rollout_mse: f64,
    cfg: ReprHealthConfig,
) -> CoreResult<JepaActionControlAudit> {
    if trajectory_count == 0
        || ![
            true_action_mse,
            shuffled_action_mse,
            mismatched_successor_mse,
            no_action_mse,
            multistep_rollout_mse,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0)
    {
        return Err(CoreError::InvalidLayout(
            "JEPA control audit requires positive trajectory_count and finite non-negative MSEs",
        ));
    }
    let reports = evaluate_paired_repr_health(
        &[
            SiteCaptureInput {
                site: ReprSiteKind::PreProjH,
                layer_index: 0,
                activations: pre_proj_h,
                gradients: None,
                probe_labels: holdout_transfer_labels,
                causal_intervention_delta: None,
            },
            SiteCaptureInput {
                site: ReprSiteKind::PostProjZ,
                layer_index: 0,
                activations: post_proj_z,
                gradients: None,
                probe_labels: holdout_transfer_labels,
                causal_intervention_delta: None,
            },
        ],
        valid_mask,
        cfg,
    )?;
    let pre = &reports[0];
    let post = &reports[1];
    let action_controls_passed = true_action_mse < shuffled_action_mse
        && true_action_mse < mismatched_successor_mse
        && true_action_mse < no_action_mse;
    let rank_degradation_detected = match (pre.effective_rank, post.effective_rank) {
        (Some(r_pre), Some(r_post)) => r_post + 0.5 < r_pre,
        _ => false,
    };
    let generalization_claimed = holdout_transfer_labels.is_some()
        && action_controls_passed
        && !rank_degradation_detected
        && post
            .linear_probe_accuracy
            .is_some_and(|acc| acc >= cfg.min_linear_probe_accuracy);

    Ok(JepaActionControlAudit {
        trajectory_count,
        true_action_mse,
        shuffled_action_mse,
        mismatched_successor_mse,
        no_action_mse,
        multistep_rollout_mse,
        pre_proj_rank: pre.effective_rank,
        post_proj_rank: post.effective_rank,
        pre_proj_rank_cap: centered_rank_cap(pre.valid_token_count, pre.channel_dim),
        post_proj_rank_cap: centered_rank_cap(post.valid_token_count, post.channel_dim),
        holdout_transfer_probe_accuracy: post.linear_probe_accuracy,
        action_controls_passed,
        rank_degradation_detected,
        generalization_claimed,
    })
}

/// Deterministic leave-one-out linear nearest-centroid probe accuracy across valid samples.
fn leave_one_out_centroid_probe(rows: &[Vec<f32>], labels: &[usize]) -> f64 {
    let n = rows.len();
    let d = rows[0].len();
    let mut classes: Vec<usize> = labels.to_vec();
    classes.sort_unstable();
    classes.dedup();
    if classes.len() < 2 {
        return 0.0;
    }

    let mut correct = 0_usize;
    for hold in 0..n {
        let mut best_class = classes[0];
        let mut best_dist = f64::INFINITY;
        for &cls in &classes {
            let mut centroid = vec![0.0_f64; d];
            let mut cnt = 0_usize;
            for i in 0..n {
                if i == hold || labels[i] != cls {
                    continue;
                }
                cnt += 1;
                for c in 0..d {
                    centroid[c] += f64::from(rows[i][c]);
                }
            }
            if cnt == 0 {
                continue;
            }
            let mut dist = 0.0_f64;
            for c in 0..d {
                let mu = centroid[c] / (cnt as f64);
                let diff = f64::from(rows[hold][c]) - mu;
                dist += diff * diff;
            }
            if dist < best_dist {
                best_dist = dist;
                best_class = cls;
            }
        }
        if best_class == labels[hold] {
            correct += 1;
        }
    }
    (correct as f64) / (n as f64)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t_a4_06_pos() {
        // 1. Construct well-separated representations on N=6 samples, D=4 channels.
        let base_rows = vec![
            vec![2.0_f32, 0.4, -0.2, 0.1],
            vec![1.8, -0.3, 0.5, -0.2],
            vec![2.2, 0.1, 0.3, 0.4],
            vec![-2.0, -0.5, 0.2, -0.3],
            vec![-1.9, 0.4, -0.4, 0.2],
            vec![-2.1, -0.2, -0.1, -0.5],
        ];
        let labels = [0_usize, 0, 0, 1, 1, 1];
        let grads = vec![vec![0.1_f32, -0.2, 0.3, -0.1]; 6];
        let mask = [true; 6];

        let (eigs_base, rank_base, trace_base) =
            exact_centered_covariance_spectrum(&base_rows, 256, DEFAULT_MAX_GRAM_WORK).unwrap();
        let r0 = rank_base.unwrap();
        let cap = (base_rows.len() - 1).min(base_rows[0].len()) as f64;
        assert!(r0 <= cap + 1e-9);
        assert!(r0 > 1.0 && trace_base > 0.0);

        // 2. Channel permutation invariance: permute columns [2, 0, 3, 1] -> exact same spectrum & rank!
        let perm = [2_usize, 0, 3, 1];
        let perm_rows: Vec<Vec<f32>> = base_rows
            .iter()
            .map(|row| perm.iter().map(|&p| row[p]).collect())
            .collect();
        let (eigs_perm, rank_perm, _) =
            exact_centered_covariance_spectrum(&perm_rows, 256, DEFAULT_MAX_GRAM_WORK).unwrap();
        assert!((r0 - rank_perm.unwrap()).abs() < 1e-9);
        for (a, b) in eigs_base.iter().zip(&eigs_perm) {
            assert!((a - b).abs() < 1e-9);
        }

        // 3. Orthogonal rotation invariance (block-diagonal Givens rotation in planes (0,1) & (2,3))!
        let theta = 0.73_f64;
        let (c, s) = (theta.cos(), theta.sin());
        let rot_rows: Vec<Vec<f32>> = base_rows
            .iter()
            .map(|r| {
                vec![
                    (c * f64::from(r[0]) - s * f64::from(r[1])) as f32,
                    (s * f64::from(r[0]) + c * f64::from(r[1])) as f32,
                    (c * f64::from(r[2]) - s * f64::from(r[3])) as f32,
                    (s * f64::from(r[2]) + c * f64::from(r[3])) as f32,
                ]
            })
            .collect();
        let (eigs_rot, rank_rot, _) =
            exact_centered_covariance_spectrum(&rot_rows, 256, DEFAULT_MAX_GRAM_WORK).unwrap();
        assert!((r0 - rank_rot.unwrap()).abs() < 1e-5);
        for (a, b) in eigs_base.iter().zip(&eigs_rot) {
            assert!((a - b).abs() < 1e-5);
        }

        // 4. Verify r <= min(N - 1, D) when N < D (N=3, D=8 -> r <= 2.0)!
        let wide_rows = vec![
            vec![1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0_f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0_f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let (_, rank_wide, _) =
            exact_centered_covariance_spectrum(&wide_rows, 256, DEFAULT_MAX_GRAM_WORK).unwrap();
        assert!((rank_wide.unwrap() - 2.0).abs() < 1e-9);

        // 5. Paired multi-site evaluation on identical valid token mask!
        let sites = [
            SiteCaptureInput {
                site: ReprSiteKind::PreProjH,
                layer_index: 2,
                activations: &base_rows,
                gradients: Some(&grads),
                probe_labels: Some(&labels),
                causal_intervention_delta: Some(0.18),
            },
            SiteCaptureInput {
                site: ReprSiteKind::PostProjZ,
                layer_index: 2,
                activations: &rot_rows,
                gradients: Some(&grads),
                probe_labels: Some(&labels),
                causal_intervention_delta: Some(0.16),
            },
        ];
        let cfg = ReprHealthConfig {
            min_effective_rank: 1.2,
            ..ReprHealthConfig::default()
        };
        let reports = evaluate_paired_repr_health(&sites, &mask, cfg).unwrap();
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].status, ReprHealthStatus::Healthy);
        assert!(reports[0].linear_probe_accuracy.unwrap() > 0.9);
        assert!(reports[0].grad_norm.unwrap() > 0.0);
        assert_eq!(reports[0].causal_intervention_delta, Some(0.18));
    }

    #[test]
    fn t_a4_06_neg() {
        // 1. BudgetExceeded MUST return Err(ComposeErrorCode::BudgetExceeded), NEVER 0!
        let oversized = vec![vec![0.1_f32; 8]; 8];
        let tiny_budget = ReprHealthConfig {
            max_gram_dim: 4,
            ..ReprHealthConfig::default()
        };
        let err = evaluate_paired_repr_health(
            &[SiteCaptureInput {
                site: ReprSiteKind::LayerOut,
                layer_index: 0,
                activations: &oversized,
                gradients: None,
                probe_labels: None,
                causal_intervention_delta: None,
            }],
            &[true; 8],
            tiny_budget,
        )
        .unwrap_err();
        assert_eq!(err.compose_code(), Some(ComposeErrorCode::BudgetExceeded));

        // 2. N < 2 valid samples -> InsufficientSamples with effective_rank == None (NOT 0!)
        let two_rows = vec![vec![1.0_f32, 2.0], vec![3.0, 4.0]];
        let one_valid = evaluate_paired_repr_health(
            &[SiteCaptureInput {
                site: ReprSiteKind::Embedding,
                layer_index: 0,
                activations: &two_rows,
                gradients: None,
                probe_labels: None,
                causal_intervention_delta: None,
            }],
            &[true, false],
            ReprHealthConfig::default(),
        )
        .unwrap();
        assert_eq!(one_valid[0].status, ReprHealthStatus::InsufficientSamples);
        assert_eq!(one_valid[0].effective_rank, None);

        // 3. ConstantZeroEnergy (rank=0) vs InformationLoss (high rank, collapsed task probe) cleanly separated!
        let constant = vec![vec![1.5_f32, -0.5, 0.25, 0.75]; 8];
        // Orthogonal high-rank rows whose class labels cancel symmetrically -> LOO probe collapses!
        let high_rank_uninformative = vec![
            vec![1.0_f32, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];
        // Identical vectors assigned opposite labels [0,0,0,0, 1,1,1,1] -> identical centroids, 0% LOO acc!
        let labels = [0_usize, 0, 0, 0, 1, 1, 1, 1];
        let mask = [true; 8];
        let reports = evaluate_paired_repr_health(
            &[
                SiteCaptureInput {
                    site: ReprSiteKind::SharedBranch,
                    layer_index: 1,
                    activations: &constant,
                    gradients: None,
                    probe_labels: Some(&labels),
                    causal_intervention_delta: None,
                },
                SiteCaptureInput {
                    site: ReprSiteKind::Predictor,
                    layer_index: 1,
                    activations: &high_rank_uninformative,
                    gradients: None,
                    probe_labels: Some(&labels),
                    causal_intervention_delta: None,
                },
            ],
            &mask,
            ReprHealthConfig::default(),
        )
        .unwrap();
        assert_eq!(reports[0].status, ReprHealthStatus::ConstantZeroEnergy);
        assert_eq!(reports[0].effective_rank, Some(0.0));
        assert_eq!(reports[1].status, ReprHealthStatus::InformationLoss);
        assert!(reports[1].effective_rank.unwrap() > 2.5);
        assert!(reports[1].linear_probe_accuracy.unwrap() < 0.25);
    }

    #[test]
    fn d16_two_sample_rank_cap_all_dead_channels_and_jepa_4_to_1_rank_drop() {
        // 1. N=2, D=2 -> centered rank cap = min(2-1, 2) = 1.0 < threshold 1.5 -> InsufficientSamples!
        let two_2d = vec![vec![1.0_f32, 0.0], vec![0.0, 1.0]];
        let rep_2 = evaluate_paired_repr_health(
            &[SiteCaptureInput {
                site: ReprSiteKind::LayerOut,
                layer_index: 0,
                activations: &two_2d,
                gradients: None,
                probe_labels: None,
                causal_intervention_delta: None,
            }],
            &[true, true],
            ReprHealthConfig::default(),
        )
        .unwrap();
        assert_eq!(rep_2[0].status, ReprHealthStatus::InsufficientSamples);
        assert!((rep_2[0].effective_rank.unwrap() - 1.0).abs() < 1e-9);

        // 2. Uniformly scaled tiny orthogonal corners where ALL channel variances <= dead_channel_var_eps
        //    MUST NOT be classified Healthy!
        let eps_scale = 1e-7_f32;
        let tiny_orth = vec![
            vec![eps_scale, 0.0, 0.0, 0.0],
            vec![0.0, eps_scale, 0.0, 0.0],
            vec![0.0, 0.0, eps_scale, 0.0],
            vec![0.0, 0.0, 0.0, eps_scale],
            vec![-eps_scale, 0.0, 0.0, 0.0],
        ];
        let rep_dead = evaluate_paired_repr_health(
            &[SiteCaptureInput {
                site: ReprSiteKind::PreProjH,
                layer_index: 0,
                activations: &tiny_orth,
                gradients: None,
                probe_labels: None,
                causal_intervention_delta: None,
            }],
            &[true; 5],
            ReprHealthConfig::default(),
        )
        .unwrap();
        assert!((rep_dead[0].dead_channel_ratio - 1.0).abs() < 1e-12);
        assert_ne!(rep_dead[0].status, ReprHealthStatus::Healthy);

        // 3. 8 trajectories with 4 orthogonal features in H (rank 4), projected to keep ONLY
        //    dim 0 (action dim -> rank 1), with holdout transfer task depending on dropped dim 1!
        let mut h_rows = Vec::new();
        let mut z_rows = Vec::new();
        let mut holdout_labels = Vec::new();
        for idx in 0..8_usize {
            let b0 = if (idx & 1) != 0 { 1.0_f32 } else { -1.0_f32 };
            let b1 = if (idx & 2) != 0 { 1.0_f32 } else { -1.0_f32 };
            let b2 = if (idx & 4) != 0 { 1.0_f32 } else { -1.0_f32 };
            let b3 = if ((idx & 1) ^ ((idx >> 1) & 1) ^ ((idx >> 2) & 1)) != 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            h_rows.push(vec![b0, b1, b2, b3]);
            z_rows.push(vec![b0, 0.0, 0.0, 0.0]);
            holdout_labels.push((idx >> 1) & 1); // depends strictly on dropped feature b1!
        }
        let audit = audit_jepa_projection_and_controls(
            &h_rows,
            &z_rows,
            &[true; 8],
            Some(&holdout_labels),
            8,
            0.01,
            0.50,
            0.60,
            0.40,
            0.05,
            ReprHealthConfig::default(),
        )
        .unwrap();
        assert!(audit.action_controls_passed);
        assert!((audit.pre_proj_rank.unwrap() - 4.0).abs() < 1e-6);
        assert!((audit.post_proj_rank.unwrap() - 1.0).abs() < 1e-6);
        assert!(audit.rank_degradation_detected);
        assert!(!audit.generalization_claimed);
        assert!(audit.holdout_transfer_probe_accuracy.unwrap() <= 0.5);
    }
}
