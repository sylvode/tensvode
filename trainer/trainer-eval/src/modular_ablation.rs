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
}
