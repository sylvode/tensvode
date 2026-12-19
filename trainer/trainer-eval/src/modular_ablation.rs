//! Native Modular Ablation Suite Evaluator (`B1.09`):
//! compares `M0` (post-hoc prune), `M1` (random grouping), `M2` (A-evidence grouping),
//! `M3` (+ subnet sampling), `M4` (+ frozen/stop-grad teacher KD), `M5a`/`M5b` (+ bridge /
//! budget router), `M6` (combined), and `DenseReference` under matched unique-token AND
//! matched total-compute views, strictly rejecting causal gain claims when budget,
//! initialization provenance (`warm_start` vs `native_init`), or data exposure are mismatched.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};

/// Canonical B1.09 ablation matrix arms plus matched-budget dense reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AblationArm {
    /// Ordinary MoE trained then post-hoc pruned using A-evidence (baseline).
    M0PostHocPrune,
    /// Same capacity with random expert grouping.
    M1RandomGrouping,
    /// A-evidence grouping replacing random grouping.
    M2AEvidenceGrouping,
    /// M2 + legal subnet sampling (no subnet distillation).
    M3SubnetSampling,
    /// M3 + frozen / stop-grad teacher distillation.
    M4FrozenTeacherKd,
    /// M4 + cross-family / residual low-rank bridge.
    M5aBridge,
    /// M4 + budget-aware dynamic router.
    M5bBudgetRouter,
    /// Combined M5a + M5b (valid only after individual M5a/M5b evaluations exist).
    M6Combined,
    /// Matched-budget dense reference baseline.
    DenseReference,
}

/// Budget-matching lens under which arms are compared (`B1.09`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetComparisonView {
    /// Equal unique real training tokens consumed.
    MatchedUniqueTokens,
    /// Equal total training compute (FLOPs including multi-subnet forwards & teacher passes).
    MatchedTotalCompute,
}

/// Initialization provenance: MUST NEVER be mixed across a causal comparison (`B1.09` / Sec 8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InitProvenance {
    /// Inherited authorized parent weights from stage A.
    WarmStart { parent_digest: String },
    /// Random initialization from scratch consuming ONLY A structural priors.
    NativeInit { init_seed: u64 },
}

impl InitProvenance {
    #[must_use]
    pub const fn same_family(&self, other: &Self) -> bool {
        matches!(
            (self, other),
            (Self::WarmStart { .. }, Self::WarmStart { .. })
                | (Self::NativeInit { .. }, Self::NativeInit { .. })
        )
    }
}

/// Dataset split & exposure ledger for an ablation arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataExposureSpec {
    pub split_registry_digest: String,
    pub unique_train_tokens: u64,
    pub total_compute_flops: u64,
    /// Must be `false` for all development/ablation arms; `true` invalidates causal claims!
    pub sealed_split_exposed: bool,
}

/// Complete measured outcomes for one arm in the B1.09 modular ablation matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct AblationArmRecord {
    pub arm: AblationArm,
    pub init_provenance: InitProvenance,
    pub exposure: DataExposureSpec,
    pub seed_count: usize,
    pub full_net_score: f64,
    pub extracted_subnet_score: f64,
    pub worst_protected_domain_score: f64,
    pub unseen_combination_score: f64,
    pub export_bytes: u64,
    /// Total training + screening + teacher + eval cost in normalized compute units.
    pub training_cost_units: f64,
    /// Per-request marginal inference cost in normalized compute units.
    pub marginal_inference_cost_units: f64,
}

impl AblationArmRecord {
    pub fn validate(&self) -> CoreResult<()> {
        if self.exposure.split_registry_digest.trim().is_empty() {
            return Err(CoreError::Config(
                "ablation arm missing split_registry_digest",
            ));
        }
        if self.exposure.unique_train_tokens == 0 || self.exposure.total_compute_flops == 0 {
            return Err(CoreError::Config(
                "ablation arm requires positive unique_train_tokens and total_compute_flops",
            ));
        }
        if self.seed_count == 0 {
            return Err(CoreError::Config("ablation arm requires seed_count >= 1"));
        }
        let metrics = [
            self.full_net_score,
            self.extracted_subnet_score,
            self.worst_protected_domain_score,
            self.unseen_combination_score,
            self.training_cost_units,
            self.marginal_inference_cost_units,
        ];
        if metrics.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite metric in AblationArmRecord",
            ));
        }
        if self.training_cost_units < 0.0 || self.marginal_inference_cost_units < 0.0 {
            return Err(CoreError::Config("cost units must be non-negative"));
        }
        Ok(())
    }
}

/// Paired causal comparison verdict between a baseline arm and a candidate arm.
#[derive(Clone, Debug, PartialEq)]
pub struct CausalAblationVerdict {
    pub baseline_arm: AblationArm,
    pub candidate_arm: AblationArm,
    pub view: BudgetComparisonView,
    pub delta_full_net: f64,
    pub delta_extracted_subnet: f64,
    pub delta_worst_protected: f64,
    pub delta_unseen_combination: f64,
    pub export_byte_ratio: f64,
    /// Extra training cost divided by per-request inference savings (None if candidate is not cheaper).
    pub training_amortization_requests: Option<f64>,
    pub protected_domain_ok: bool,
    pub causal_gain_supported: bool,
}

/// Complete report across an ablation suite evaluated under a specific budget-matching view.
#[derive(Clone, Debug, PartialEq)]
pub struct ModularAblationSuiteReport {
    pub view: BudgetComparisonView,
    pub arm_summaries: BTreeMap<AblationArm, AblationArmRecord>,
    pub pairwise_verdicts: Vec<CausalAblationVerdict>,
    pub best_extracted_arm: AblationArm,
}

/// Strict native modular ablation evaluator (`B1.09`).
#[derive(Clone, Copy, Debug)]
pub struct ModularAblationEvaluator {
    /// Maximum allowed relative discrepancy in matched budget (e.g. `0.02` for 2%).
    pub budget_rel_tolerance: f64,
    /// Minimum acceptable score on the worst protected domain.
    pub protected_domain_floor: f64,
}

impl Default for ModularAblationEvaluator {
    fn default() -> Self {
        Self {
            budget_rel_tolerance: 0.02,
            protected_domain_floor: 0.70,
        }
    }
}

impl ModularAblationEvaluator {
    /// Verifies causal comparability between `baseline` and `candidate` under `view`, rejecting
    /// mismatched budget, mismatched `warm_start` vs `native_init` provenance, mismatched data
    /// splits, or sealed-set exposure!
    pub fn evaluate_causal_pair(
        &self,
        baseline: &AblationArmRecord,
        candidate: &AblationArmRecord,
        view: BudgetComparisonView,
    ) -> CoreResult<CausalAblationVerdict> {
        baseline.validate()?;
        candidate.validate()?;

        if baseline.exposure.sealed_split_exposed || candidate.exposure.sealed_split_exposed {
            return Err(CoreError::Config(
                "causal gain rejected: sealed holdout exposure detected in ablation arm",
            ));
        }
        if !baseline
            .init_provenance
            .same_family(&candidate.init_provenance)
        {
            return Err(CoreError::Config(
                "causal gain rejected: mismatched init provenance (warm_start vs native_init)",
            ));
        }
        if baseline.exposure.split_registry_digest != candidate.exposure.split_registry_digest {
            return Err(CoreError::Config(
                "causal gain rejected: mismatched dataset split_registry_digest",
            ));
        }

        let (base_budget, cand_budget) = match view {
            BudgetComparisonView::MatchedUniqueTokens => (
                baseline.exposure.unique_train_tokens as f64,
                candidate.exposure.unique_train_tokens as f64,
            ),
            BudgetComparisonView::MatchedTotalCompute => (
                baseline.exposure.total_compute_flops as f64,
                candidate.exposure.total_compute_flops as f64,
            ),
        };
        let rel_diff = (cand_budget - base_budget).abs() / base_budget.max(1.0);
        if rel_diff > self.budget_rel_tolerance {
            return Err(CoreError::Config(
                "causal gain rejected: training budget mismatch exceeds tolerance for comparison view",
            ));
        }

        let delta_full_net = candidate.full_net_score - baseline.full_net_score;
        let delta_extracted_subnet =
            candidate.extracted_subnet_score - baseline.extracted_subnet_score;
        let delta_worst_protected =
            candidate.worst_protected_domain_score - baseline.worst_protected_domain_score;
        let delta_unseen_combination =
            candidate.unseen_combination_score - baseline.unseen_combination_score;

        let export_byte_ratio = if baseline.export_bytes > 0 {
            (candidate.export_bytes as f64) / (baseline.export_bytes as f64)
        } else {
            1.0
        };

        let extra_train_cost =
            (candidate.training_cost_units - baseline.training_cost_units).max(0.0);
        let per_req_savings =
            baseline.marginal_inference_cost_units - candidate.marginal_inference_cost_units;
        let training_amortization_requests = if per_req_savings > 1e-12 {
            Some(extra_train_cost / per_req_savings)
        } else {
            None
        };

        let protected_domain_ok =
            candidate.worst_protected_domain_score >= self.protected_domain_floor;
        let causal_gain_supported =
            protected_domain_ok && delta_extracted_subnet > 0.0 && delta_unseen_combination >= 0.0;

        Ok(CausalAblationVerdict {
            baseline_arm: baseline.arm,
            candidate_arm: candidate.arm,
            view,
            delta_full_net,
            delta_extracted_subnet,
            delta_worst_protected,
            delta_unseen_combination,
            export_byte_ratio,
            training_amortization_requests,
            protected_domain_ok,
            causal_gain_supported,
        })
    }

    /// Evaluates a full modular ablation suite (`M0`..`M6` + `DenseReference`) under `view`.
    /// Enforces that `M6Combined` cannot be evaluated without both `M5aBridge` and `M5bBudgetRouter`
    /// present in the suite, and verifies all pairwise causal comparisons strictly!
    pub fn evaluate_suite(
        &self,
        records: &[AblationArmRecord],
        view: BudgetComparisonView,
    ) -> CoreResult<ModularAblationSuiteReport> {
        if records.is_empty() {
            return Err(CoreError::Config("ablation suite cannot be empty"));
        }
        let mut by_arm: BTreeMap<AblationArm, AblationArmRecord> = BTreeMap::new();
        for rec in records {
            rec.validate()?;
            if by_arm.insert(rec.arm, rec.clone()).is_some() {
                return Err(CoreError::Config("duplicate AblationArm in suite"));
            }
        }

        // Enforce prerequisite ordering for M6Combined (Spec Sec 9.4: only combine after singles!)
        if by_arm.contains_key(&AblationArm::M6Combined)
            && (!by_arm.contains_key(&AblationArm::M5aBridge)
                || !by_arm.contains_key(&AblationArm::M5bBudgetRouter))
        {
            return Err(CoreError::Config(
                "M6Combined requires both M5aBridge and M5bBudgetRouter single-factor ablations",
            ));
        }

        // Canonical ablation ladder edges to compare when both endpoints are present.
        let ladder = [
            (AblationArm::M0PostHocPrune, AblationArm::M1RandomGrouping),
            (
                AblationArm::M1RandomGrouping,
                AblationArm::M2AEvidenceGrouping,
            ),
            (
                AblationArm::M2AEvidenceGrouping,
                AblationArm::M3SubnetSampling,
            ),
            (
                AblationArm::M3SubnetSampling,
                AblationArm::M4FrozenTeacherKd,
            ),
            (AblationArm::M4FrozenTeacherKd, AblationArm::M5aBridge),
            (AblationArm::M4FrozenTeacherKd, AblationArm::M5bBudgetRouter),
            (AblationArm::M0PostHocPrune, AblationArm::M6Combined),
            (AblationArm::DenseReference, AblationArm::M6Combined),
        ];

        let mut verdicts = Vec::new();
        let mut validated_arms = BTreeSet::new();
        for (base_arm, cand_arm) in ladder {
            if let (Some(base), Some(cand)) = (by_arm.get(&base_arm), by_arm.get(&cand_arm)) {
                verdicts.push(self.evaluate_causal_pair(base, cand, view)?);
                validated_arms.insert(base_arm);
                validated_arms.insert(cand_arm);
            }
        }
        // Also ensure every arm in the suite shares provenance/exposure/budget with the anchor arm!
        if let Some(anchor) = by_arm.values().next() {
            for other in by_arm.values().skip(1) {
                if !validated_arms.contains(&other.arm) {
                    let _ = self.evaluate_causal_pair(anchor, other, view)?;
                }
            }
        }

        let best_extracted_arm = by_arm
            .values()
            .filter(|r| r.worst_protected_domain_score >= self.protected_domain_floor)
            .max_by(|a, b| {
                a.extracted_subnet_score
                    .total_cmp(&b.extracted_subnet_score)
            })
            .or_else(|| by_arm.values().next())
            .map(|r| r.arm)
            .ok_or(CoreError::Config("no arms in suite"))?;

        Ok(ModularAblationSuiteReport {
            view,
            arm_summaries: by_arm,
            pairwise_verdicts: verdicts,
            best_extracted_arm,
        })
    }
}

/// Dataset split role for strict group-level mutual exclusion (D18A).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GroupSplitRole {
    Train,
    Dev,
    Protected,
    BlindHoldout,
}

/// Group/template/trajectory-keyed paired evaluation record across seeds (D18A/D18B).
#[derive(Clone, Debug, PartialEq)]
pub struct GroupEvalSample {
    pub group_id: String,
    pub template_family: String,
    pub trajectory_id: String,
    pub seed: u64,
    pub role: GroupSplitRole,
    pub is_protected_domain: bool,
    pub baseline_score: f64,
    pub candidate_score: f64,
}

/// Outcome of group-disjoint paired bootstrap generalization verification (D18A/D18B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairedGeneralizationVerdict {
    DecidedGain,
    UndecidedInsufficientOrCrossing,
    RejectedProtectedRegression,
}

/// Structured paired bootstrap report over independent blind holdout groups (D18B).
#[derive(Clone, Debug, PartialEq)]
pub struct GroupPairedBootstrapReport {
    pub group_count: usize,
    pub seed_count: usize,
    pub mean_delta: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub worst_protected_delta: f64,
    pub delivered_bytes: u64,
    pub verdict: PairedGeneralizationVerdict,
}

/// Validates group/template/trajectory mutual exclusion across `Train`, `Dev`, `Protected`, and
/// `BlindHoldout`, checks seed pairing completeness and blind-selection isolation, and computes a
/// deterministic paired bootstrap confidence interval over `BlindHoldout` groups (D18A/D18B).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_group_disjoint_paired_bootstrap(
    all_split_registry: &[GroupEvalSample],
    blind_used_for_selection: bool,
    target_min_gain: f64,
    protected_non_inferiority_margin: f64,
    min_blind_groups: usize,
    bootstrap_resamples: usize,
    delivered_bytes: u64,
) -> CoreResult<GroupPairedBootstrapReport> {
    if blind_used_for_selection {
        return Err(CoreError::Config(
            "D18 violation: blind holdout participated in candidate selection",
        ));
    }
    if !target_min_gain.is_finite()
        || !protected_non_inferiority_margin.is_finite()
        || protected_non_inferiority_margin < 0.0
    {
        return Err(CoreError::Config("D18 thresholds must be finite"));
    }

    // 1. Enforce strict mutual exclusion of group_id, template_family, AND trajectory_id across
    //    distinct split roles (catches renamed duplicates and adjacent-frame cross-split leaks!).
    let mut group_role: BTreeMap<&str, GroupSplitRole> = BTreeMap::new();
    let mut template_role: BTreeMap<&str, GroupSplitRole> = BTreeMap::new();
    let mut traj_role: BTreeMap<&str, GroupSplitRole> = BTreeMap::new();
    let mut blind_by_group_seed: BTreeMap<(&str, u64), &GroupEvalSample> = BTreeMap::new();
    let mut blind_groups: BTreeSet<&str> = BTreeSet::new();
    let mut blind_seeds: BTreeSet<u64> = BTreeSet::new();

    for s in all_split_registry {
        if s.group_id.trim().is_empty()
            || s.template_family.trim().is_empty()
            || s.trajectory_id.trim().is_empty()
        {
            return Err(CoreError::Config(
                "D18 sample missing group_id, template_family, or trajectory_id",
            ));
        }
        if !s.baseline_score.is_finite() || !s.candidate_score.is_finite() {
            return Err(CoreError::NumericalFault(
                "D18 sample contains non-finite score",
            ));
        }
        if let Some(&prev) = group_role.get(s.group_id.as_str())
            && prev != s.role
        {
            return Err(CoreError::Config(
                "D18 cross-split leakage: same group_id appears in multiple splits",
            ));
        }
        group_role.insert(s.group_id.as_str(), s.role);

        if let Some(&prev) = template_role.get(s.template_family.as_str())
            && prev != s.role
        {
            return Err(CoreError::Config(
                "D18 cross-split leakage: renamed duplicate shares template_family across splits",
            ));
        }
        template_role.insert(s.template_family.as_str(), s.role);

        if let Some(&prev) = traj_role.get(s.trajectory_id.as_str())
            && prev != s.role
        {
            return Err(CoreError::Config(
                "D18 cross-split leakage: same trajectory_id spans multiple splits",
            ));
        }
        traj_role.insert(s.trajectory_id.as_str(), s.role);

        if s.role == GroupSplitRole::BlindHoldout {
            if blind_by_group_seed
                .insert((s.group_id.as_str(), s.seed), s)
                .is_some()
            {
                return Err(CoreError::Config(
                    "D18 duplicate (group_id, seed) pair in blind holdout",
                ));
            }
            blind_groups.insert(s.group_id.as_str());
            blind_seeds.insert(s.seed);
        }
    }

    if blind_groups.is_empty() || blind_seeds.is_empty() {
        return Err(CoreError::Config(
            "D18 requires non-empty BlindHoldout samples",
        ));
    }

    // 2. Verify complete rectangular seed pairing across all blind groups (rejects seed mismatch).
    let mut group_deltas: Vec<f64> = Vec::with_capacity(blind_groups.len());
    let mut worst_protected_delta = f64::INFINITY;
    for &gid in &blind_groups {
        let mut sum_d = 0.0_f64;
        let mut is_prot = false;
        for &seed in &blind_seeds {
            let Some(sample) = blind_by_group_seed.get(&(gid, seed)) else {
                return Err(CoreError::Config(
                    "D18 seed mismatch: missing paired (group_id, seed) entry in blind holdout",
                ));
            };
            sum_d += sample.candidate_score - sample.baseline_score;
            is_prot |= sample.is_protected_domain;
        }
        let g_delta = sum_d / (blind_seeds.len() as f64);
        group_deltas.push(g_delta);
        if is_prot {
            worst_protected_delta = worst_protected_delta.min(g_delta);
        }
    }
    if !worst_protected_delta.is_finite() {
        worst_protected_delta = 0.0;
    }

    let n = group_deltas.len();
    let mean_delta = group_deltas.iter().sum::<f64>() / (n as f64);

    // 3. Deterministic paired bootstrap (SplitMix64) over groups for 95% percentile CI.
    let resamples = bootstrap_resamples.max(100);
    let mut means = Vec::with_capacity(resamples);
    let mut state: u64 = 0xD180_5EED_CAFE_BABEu64;
    let next_u64 = |st: &mut u64| -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..resamples {
        let mut acc = 0.0_f64;
        for _ in 0..n {
            let idx = (next_u64(&mut state) as usize) % n;
            acc += group_deltas[idx];
        }
        means.push(acc / (n as f64));
    }
    means.sort_by(f64::total_cmp);
    let lo_idx = ((resamples as f64) * 0.025).floor() as usize;
    let hi_idx = (((resamples as f64) * 0.975).ceil() as usize).min(resamples - 1);
    let ci_lower = means[lo_idx];
    let ci_upper = means[hi_idx];

    let verdict = if worst_protected_delta < -protected_non_inferiority_margin {
        PairedGeneralizationVerdict::RejectedProtectedRegression
    } else if n < min_blind_groups || ci_lower <= target_min_gain {
        PairedGeneralizationVerdict::UndecidedInsufficientOrCrossing
    } else {
        PairedGeneralizationVerdict::DecidedGain
    };

    Ok(GroupPairedBootstrapReport {
        group_count: n,
        seed_count: blind_seeds.len(),
        mean_delta,
        ci_lower,
        ci_upper,
        worst_protected_delta,
        delivered_bytes,
        verdict,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn mk_arm(
        arm: AblationArm,
        prov: InitProvenance,
        unique_tok: u64,
        flops: u64,
        full: f64,
        sub: f64,
        prot: f64,
        unseen: f64,
        bytes: u64,
        train_cost: f64,
        inf_cost: f64,
    ) -> AblationArmRecord {
        AblationArmRecord {
            arm,
            init_provenance: prov,
            exposure: DataExposureSpec {
                split_registry_digest: "sha256:split-reg-v1".to_string(),
                unique_train_tokens: unique_tok,
                total_compute_flops: flops,
                sealed_split_exposed: false,
            },
            seed_count: 3,
            full_net_score: full,
            extracted_subnet_score: sub,
            worst_protected_domain_score: prot,
            unseen_combination_score: unseen,
            export_bytes: bytes,
            training_cost_units: train_cost,
            marginal_inference_cost_units: inf_cost,
        }
    }

    #[test]
    fn t_b1_09_pos() {
        let eval = ModularAblationEvaluator::default();
        let prov = InitProvenance::NativeInit { init_seed: 42 };
        let tok = 1_000_000_u64;
        let flops_m = 5_000_000_000_u64;

        // 1. MatchedUniqueTokens view across M0..M6 + DenseReference
        let suite_tokens = vec![
            mk_arm(
                AblationArm::M0PostHocPrune,
                prov.clone(),
                tok,
                flops_m,
                0.80,
                0.68,
                0.72,
                0.60,
                120_000,
                100.0,
                1.00,
            ),
            mk_arm(
                AblationArm::M1RandomGrouping,
                prov.clone(),
                tok,
                flops_m,
                0.80,
                0.69,
                0.72,
                0.62,
                120_000,
                105.0,
                0.98,
            ),
            mk_arm(
                AblationArm::M2AEvidenceGrouping,
                prov.clone(),
                tok,
                flops_m,
                0.81,
                0.73,
                0.75,
                0.67,
                118_000,
                110.0,
                0.92,
            ),
            mk_arm(
                AblationArm::M3SubnetSampling,
                prov.clone(),
                tok,
                flops_m * 2,
                0.81,
                0.77,
                0.76,
                0.72,
                118_000,
                140.0,
                0.88,
            ),
            mk_arm(
                AblationArm::M4FrozenTeacherKd,
                prov.clone(),
                tok,
                flops_m * 3,
                0.82,
                0.80,
                0.78,
                0.75,
                118_000,
                180.0,
                0.85,
            ),
            mk_arm(
                AblationArm::M5aBridge,
                prov.clone(),
                tok,
                flops_m * 3,
                0.82,
                0.81,
                0.79,
                0.77,
                121_000,
                195.0,
                0.86,
            ),
            mk_arm(
                AblationArm::M5bBudgetRouter,
                prov.clone(),
                tok,
                flops_m * 3,
                0.82,
                0.81,
                0.79,
                0.76,
                119_000,
                190.0,
                0.75,
            ),
            mk_arm(
                AblationArm::M6Combined,
                prov.clone(),
                tok,
                flops_m * 3,
                0.83,
                0.84,
                0.80,
                0.79,
                122_000,
                210.0,
                0.72,
            ),
            mk_arm(
                AblationArm::DenseReference,
                prov.clone(),
                tok,
                flops_m,
                0.82,
                0.71,
                0.74,
                0.65,
                240_000,
                100.0,
                1.40,
            ),
        ];

        let rep_tok = eval
            .evaluate_suite(&suite_tokens, BudgetComparisonView::MatchedUniqueTokens)
            .unwrap();
        assert_eq!(rep_tok.arm_summaries.len(), 9);
        assert_eq!(rep_tok.best_extracted_arm, AblationArm::M6Combined);
        let m6_vs_m0 = rep_tok
            .pairwise_verdicts
            .iter()
            .find(|v| {
                v.baseline_arm == AblationArm::M0PostHocPrune
                    && v.candidate_arm == AblationArm::M6Combined
            })
            .unwrap();
        assert!(m6_vs_m0.causal_gain_supported);
        assert!(m6_vs_m0.delta_extracted_subnet > 0.15);
        assert!(m6_vs_m0.delta_unseen_combination > 0.15);
        // Training amortization: extra 110 cost / 0.28 per-request savings = ~392.86 requests!
        let break_even = m6_vs_m0.training_amortization_requests.unwrap();
        assert!((break_even - (110.0 / 0.28)).abs() < 1e-6);

        // 2. MatchedTotalCompute view (unique tokens may vary, total FLOPs matched within tolerance!)
        let m0_compute = mk_arm(
            AblationArm::M0PostHocPrune,
            prov.clone(),
            1_500_000,
            flops_m * 3,
            0.81,
            0.70,
            0.73,
            0.63,
            120_000,
            180.0,
            1.00,
        );
        let m4_compute = mk_arm(
            AblationArm::M4FrozenTeacherKd,
            prov,
            1_000_000,
            flops_m * 3,
            0.82,
            0.80,
            0.78,
            0.75,
            118_000,
            180.0,
            0.85,
        );
        let comp_verdict = eval
            .evaluate_causal_pair(
                &m0_compute,
                &m4_compute,
                BudgetComparisonView::MatchedTotalCompute,
            )
            .unwrap();
        assert!(comp_verdict.causal_gain_supported);
    }

    #[test]
    fn t_b1_09_neg() {
        let eval = ModularAblationEvaluator::default();
        let native = InitProvenance::NativeInit { init_seed: 1 };
        let warm = InitProvenance::WarmStart {
            parent_digest: "sha256:parent-a".to_string(),
        };

        let base = mk_arm(
            AblationArm::M0PostHocPrune,
            native.clone(),
            1_000_000,
            5_000_000,
            0.80,
            0.70,
            0.74,
            0.65,
            100_000,
            100.0,
            1.0,
        );

        // 1. Mismatched init provenance (warm_start vs native_init) MUST be rejected!
        let warm_cand = mk_arm(
            AblationArm::M4FrozenTeacherKd,
            warm,
            1_000_000,
            5_000_000,
            0.88,
            0.85,
            0.82,
            0.80,
            100_000,
            100.0,
            0.8,
        );
        assert!(
            eval.evaluate_causal_pair(&base, &warm_cand, BudgetComparisonView::MatchedUniqueTokens)
                .is_err()
        );

        // 2. Mismatched unique-token budget MUST be rejected under MatchedUniqueTokens!
        let extra_tokens = mk_arm(
            AblationArm::M3SubnetSampling,
            native.clone(),
            2_000_000,
            5_000_000,
            0.86,
            0.82,
            0.80,
            0.78,
            100_000,
            100.0,
            0.9,
        );
        assert!(
            eval.evaluate_causal_pair(
                &base,
                &extra_tokens,
                BudgetComparisonView::MatchedUniqueTokens
            )
            .is_err()
        );

        // 3. Mismatched total compute FLOPs MUST be rejected under MatchedTotalCompute!
        let extra_flops = mk_arm(
            AblationArm::M3SubnetSampling,
            native.clone(),
            1_000_000,
            15_000_000,
            0.86,
            0.82,
            0.80,
            0.78,
            100_000,
            100.0,
            0.9,
        );
        assert!(
            eval.evaluate_causal_pair(
                &base,
                &extra_flops,
                BudgetComparisonView::MatchedTotalCompute
            )
            .is_err()
        );

        // 4. Mismatched data split OR sealed holdout exposure MUST be rejected!
        let mut wrong_split = base.clone();
        wrong_split.arm = AblationArm::M2AEvidenceGrouping;
        wrong_split.exposure.split_registry_digest = "sha256:other-split".to_string();
        assert!(
            eval.evaluate_causal_pair(
                &base,
                &wrong_split,
                BudgetComparisonView::MatchedUniqueTokens
            )
            .is_err()
        );

        let mut sealed_leak = base.clone();
        sealed_leak.arm = AblationArm::M2AEvidenceGrouping;
        sealed_leak.exposure.sealed_split_exposed = true;
        assert!(
            eval.evaluate_causal_pair(
                &base,
                &sealed_leak,
                BudgetComparisonView::MatchedUniqueTokens
            )
            .is_err()
        );

        // 5. M6Combined without single-factor M5a/M5b prerequisites MUST be rejected!
        let m6_only = mk_arm(
            AblationArm::M6Combined,
            native,
            1_000_000,
            5_000_000,
            0.85,
            0.82,
            0.80,
            0.78,
            100_000,
            120.0,
            0.8,
        );
        assert!(
            eval.evaluate_suite(&[base, m6_only], BudgetComparisonView::MatchedUniqueTokens)
                .is_err()
        );
    }

    #[test]
    fn d18_group_disjoint_leakage_seed_mismatch_protected_regression_and_bootstrap() {
        let mk = |g: &str, tf: &str, tr: &str, seed: u64, role, prot: bool, b: f64, c: f64| {
            GroupEvalSample {
                group_id: g.to_string(),
                template_family: tf.to_string(),
                trajectory_id: tr.to_string(),
                seed,
                role,
                is_protected_domain: prot,
                baseline_score: b,
                candidate_score: c,
            }
        };

        // 1. Clean disjoint blind holdout with consistent positive gain -> DecidedGain
        let mut clean = vec![mk(
            "tr1",
            "fam_train",
            "traj_train",
            1,
            GroupSplitRole::Train,
            false,
            0.5,
            0.6,
        )];
        for i in 0..6 {
            for seed in [1, 2] {
                clean.push(mk(
                    &format!("b{i}"),
                    &format!("fam_b{i}"),
                    &format!("traj_b{i}"),
                    seed,
                    GroupSplitRole::BlindHoldout,
                    i == 0,
                    0.70,
                    0.82,
                ));
            }
        }
        let ok = evaluate_group_disjoint_paired_bootstrap(&clean, false, 0.05, 0.02, 4, 400, 1024)
            .unwrap();
        assert_eq!(ok.verdict, PairedGeneralizationVerdict::DecidedGain);
        assert!(ok.ci_lower > 0.05);

        // 2. Blind holdout used for selection -> Err
        assert!(
            evaluate_group_disjoint_paired_bootstrap(&clean, true, 0.05, 0.02, 4, 400, 1024)
                .is_err()
        );

        // 3. Renamed duplicate sharing template_family across Train and BlindHoldout -> Err
        let mut leak_tpl = clean.clone();
        leak_tpl.push(mk(
            "b_renamed",
            "fam_train",
            "traj_new",
            1,
            GroupSplitRole::BlindHoldout,
            false,
            0.7,
            0.9,
        ));
        assert!(
            evaluate_group_disjoint_paired_bootstrap(&leak_tpl, false, 0.05, 0.02, 4, 400, 1024)
                .is_err()
        );

        // 4. Same trajectory spanning Dev and BlindHoldout -> Err
        let mut leak_traj = clean.clone();
        leak_traj.push(mk(
            "dev_adj",
            "fam_dev",
            "traj_b0",
            1,
            GroupSplitRole::Dev,
            false,
            0.7,
            0.8,
        ));
        assert!(
            evaluate_group_disjoint_paired_bootstrap(&leak_traj, false, 0.05, 0.02, 4, 400, 1024)
                .is_err()
        );

        // 5. Missing seed pairing -> Err
        let mut seed_miss = clean.clone();
        seed_miss.pop();
        assert!(
            evaluate_group_disjoint_paired_bootstrap(&seed_miss, false, 0.05, 0.02, 4, 400, 1024)
                .is_err()
        );

        // 6. Majority improves, but protected domain drops beyond margin -> RejectedProtectedRegression
        let mut prot_drop = clean.clone();
        for s in &mut prot_drop {
            if s.is_protected_domain {
                s.candidate_score = 0.60; // -0.10 drop > 0.02 margin
            }
        }
        let r_prot =
            evaluate_group_disjoint_paired_bootstrap(&prot_drop, false, 0.05, 0.02, 4, 400, 1024)
                .unwrap();
        assert_eq!(
            r_prot.verdict,
            PairedGeneralizationVerdict::RejectedProtectedRegression
        );
    }

    #[test]
    fn x03_recipe_lineage_verifies_inkling2_jev_and_ds41_and_blocks_leaks_and_stale_state() {
        let valid = vec![
            RecipeStageRecord {
                stage_id: "s0_reassemble".to_string(),
                model_family: "inkling2_jev_fused".to_string(),
                stage_kind: RecipeStageKind::LosslessReassembly,
                parent_artifact_sha256: "sha256:base".to_string(),
                output_artifact_sha256: "sha256:s0".to_string(),
                kv_generation: 1,
                ssd_paged: true,
                hot_reload_verified: true,
                rollback_target_sha256: "sha256:base".to_string(),
                missing_components: Vec::new(),
                reused_stale_state: false,
                eval_leakage_detected: false,
                first_diff_layer: None,
            },
            RecipeStageRecord {
                stage_id: "s1_quant_jev".to_string(),
                model_family: "inkling2_jev_fused".to_string(),
                stage_kind: RecipeStageKind::JevFusionEmbed,
                parent_artifact_sha256: "sha256:s0".to_string(),
                output_artifact_sha256: "sha256:s1".to_string(),
                kv_generation: 2,
                ssd_paged: true,
                hot_reload_verified: true,
                rollback_target_sha256: "sha256:s0".to_string(),
                missing_components: Vec::new(),
                reused_stale_state: false,
                eval_leakage_detected: false,
                first_diff_layer: Some(17),
            },
        ];
        assert_eq!(verify_recipe_lineage(&valid).unwrap().len(), 2);

        let mut stale = valid.clone();
        stale[1].reused_stale_state = true;
        assert!(verify_recipe_lineage(&stale).is_err());

        let mut leak = valid.clone();
        leak[1].eval_leakage_detected = true;
        assert!(verify_recipe_lineage(&leak).is_err());

        let mut missing = valid;
        missing[1]
            .missing_components
            .push("jev.head.weight".to_string());
        assert!(verify_recipe_lineage(&missing).is_err());
    }
}

/// Model-processing lineage stage connecting disassembly, compression, recovery, and fusion (X03).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecipeStageKind {
    LosslessReassembly,
    StructuredPrune,
    Quantize,
    LowRankCompensate,
    RecoveryReload,
    JevFusionEmbed,
}

/// Single reversible stage entry inside `recipe-lineage.json` (X03).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecipeStageRecord {
    pub stage_id: String,
    pub model_family: String,
    pub stage_kind: RecipeStageKind,
    pub parent_artifact_sha256: String,
    pub output_artifact_sha256: String,
    pub kv_generation: u64,
    pub ssd_paged: bool,
    pub hot_reload_verified: bool,
    pub rollback_target_sha256: String,
    pub missing_components: Vec<String>,
    pub reused_stale_state: bool,
    pub eval_leakage_detected: bool,
    pub first_diff_layer: Option<usize>,
}

/// Verifies single-variable reversible lineage across stages (Inkling-2+JEV & DS41), blocking
/// broken parent chains, missing tensors/components, stale state reuse, or evaluation leakage (X03).
pub fn verify_recipe_lineage(stages: &[RecipeStageRecord]) -> CoreResult<Vec<String>> {
    if stages.is_empty() {
        return Err(CoreError::Config("X03 recipe lineage cannot be empty"));
    }
    let mut verified_ids = Vec::with_capacity(stages.len());
    let mut prev_output: Option<&str> = None;
    let mut prev_kv_gen = 0_u64;
    for st in stages {
        if st.stage_id.trim().is_empty()
            || st.parent_artifact_sha256.trim().is_empty()
            || st.output_artifact_sha256.trim().is_empty()
            || st.rollback_target_sha256.trim().is_empty()
        {
            return Err(CoreError::Config(
                "X03 stage missing digest or rollback provenance",
            ));
        }
        if !st.missing_components.is_empty() {
            return Err(CoreError::InvalidLayout(
                "X03 blocked: missing component in recipe stage",
            ));
        }
        if st.reused_stale_state {
            return Err(CoreError::InvalidLayout(
                "X03 blocked: stale state reused across hot-reload or splice",
            ));
        }
        if st.eval_leakage_detected {
            return Err(CoreError::Config(
                "X03 blocked: evaluation leakage detected in recipe stage",
            ));
        }
        if st.rollback_target_sha256 != st.parent_artifact_sha256 {
            return Err(CoreError::Config(
                "X03 blocked: stage must be single-variable reversible to its parent artifact",
            ));
        }
        if let Some(prev) = prev_output {
            if st.parent_artifact_sha256 != prev {
                return Err(CoreError::InvalidLayout(
                    "X03 blocked: broken parent->output lineage chain",
                ));
            }
            if st.kv_generation <= prev_kv_gen {
                return Err(CoreError::InvalidLayout(
                    "X03 blocked: KV generation must advance monotonically across stages",
                ));
            }
        }
        prev_output = Some(st.output_artifact_sha256.as_str());
        prev_kv_gen = st.kv_generation;
        verified_ids.push(st.stage_id.clone());
    }
    Ok(verified_ids)
}
