//! DeepSeek-V4.1 four-domain FP64 KL evaluator, first-diff layer locator, code compile/execute
//! sandbox gate, and production vs research authorization enforcement (`Q79`, `DS10`, `Q64`, `Q80`).
//!
//! Re-exports [`CodeExecTask`] / [`evaluate_code_exec_tasks`] from [`crate::code_sandbox`],
//! [`QuantVerifyReceipt`] from [`crate::receipt_audit`], and [`F12ReleaseIndex`] /
//! [`EvidenceAuditBundle`] from [`crate::release_index`].

pub use crate::code_sandbox::{
    CodeExecCheckKind, CodeExecOutcome, CodeExecSummary, CodeExecTask, evaluate_code_exec_tasks,
};
pub use crate::receipt_audit::{
    CaseOutcome, DomainReceiptMetric, EvidenceLevel, QUANT_VERIFY_RECEIPT_SCHEMA,
    QuantVerifyReceipt, ReceiptDiscovery, ReceiptHardware, ReceiptIoLedger, ReceiptMemoryLedger,
    ReceiptQualityMetrics, ReceiptStatus, ReleaseScope, ResidencyMode, VerifyNode,
};
pub use crate::release_index::{
    EVIDENCE_AUDIT_BUNDLE_DOMAIN, EvidenceAuditBundle, EvidenceOrigin, F12_RELEASE_INDEX_DOMAIN,
    F12_RELEASE_INDEX_SCHEMA, F12IndexEntry, F12MatrixKey, F12ReleaseIndex, LicenseAttribution,
    RollbackAnchor,
};

use crate::bootstrap::{
    PROD_GATE_MAX_ACC_DROP_CI95_UB_PP, PROD_GATE_MAX_CODE_EXEC_DROP_PP,
    PROD_GATE_MAX_DELTA_NLL_CI95_UB,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_calibration::{
    BASELINE_CONTEXT_TOKENS_1M, SplitRole, attribute_first_exceeded_layer, guard_calibration_split,
    stats_score_layer_perturbation, stats_score_layer_perturbation_with_targets,
};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};
use tensvode_quant_recovery::compute_mean_nll_f64;

/// Canonical `TVQ1:` domain tag for [`FourDomainEvalReport`] digests (`Q79`).
pub const DS41_FOUR_DOMAIN_EVAL_DOMAIN: &str = "ds41_four_domain_eval_v1";

/// The four mandatory evaluation domains for `DS10` / `Q79` (`chat`, `code`, `math`, `prose`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalDomain {
    Chat,
    Code,
    Math,
    Prose,
}

impl EvalDomain {
    /// All four required domains in canonical order.
    pub const ALL: [Self; 4] = [Self::Chat, Self::Code, Self::Math, Self::Prose];

    /// Canonical lowercase domain identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Code => "code",
            Self::Math => "math",
            Self::Prose => "prose",
        }
    }

    /// Canonical 1-byte discriminant for `TVQ1:` digest computation.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Chat => 0,
            Self::Code => 1,
            Self::Math => 2,
            Self::Prose => 3,
        }
    }
}

/// Per-domain baseline vs candidate full-vocabulary logits and optional MoE route sets (`Q79`).
#[derive(Clone, Debug, PartialEq)]
pub struct DomainSliceLogits {
    pub domain: EvalDomain,
    pub baseline_logits: Vec<f32>,
    pub candidate_logits: Vec<f32>,
    pub vocab_size: usize,
    pub target_token_ids: Vec<usize>,
    pub baseline_routes: Vec<Vec<u32>>,
    pub candidate_routes: Vec<Vec<u32>>,
}

/// Per-layer logit trace for earliest divergence (`first_diff_layer`) attribution (`Q79`).
#[derive(Clone, Debug, PartialEq)]
pub struct LayerLogitTrace {
    pub layer_idx: u32,
    pub baseline_logits: Vec<f32>,
    pub candidate_logits: Vec<f32>,
    pub vocab_size: usize,
}

/// Exact FP64 metrics for one domain or aggregate across all four domains (`Q79`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainEvalMetrics {
    pub num_positions: usize,
    pub kl_div: f64,
    pub rev_kl: f64,
    pub top1_agree: f64,
    pub top5_agree: f64,
    pub delta_nll: f64,
    pub baseline_nll: f64,
    pub candidate_nll: f64,
    pub baseline_ppl: f64,
    pub ppl: f64,
    pub ppl_increase_pct: f64,
    pub route_overlap: f64,
}

/// Input bundle for four-domain DeepSeek-V4.1 FP64 KL + code execution evaluation (`Q79`, `DS10`).
#[derive(Clone, Debug, PartialEq)]
pub struct FourDomainEvalInput {
    pub eval_split_name: String,
    pub eval_split_role: SplitRole,
    pub baseline_digest: Digest,
    pub candidate_digest: Digest,
    pub profile_label: String,
    pub requested_release_scope: ReleaseScope,
    pub slices: Vec<DomainSliceLogits>,
    pub layer_traces: Vec<LayerLogitTrace>,
    pub first_diff_kl_threshold: f64,
    pub first_diff_mse_threshold: f64,
    pub code_exec_tasks: Vec<CodeExecTask>,
    pub baseline_code_exec_pass_rate: f64,
    pub delta_nll_ci95_ub: f64,
    pub acc_drop_ci95_upper_pp: f64,
    pub tested_context_tokens: u64,
}

/// Complete four-domain FP64 KL, layer attribution, code-exec sandbox, and scope verdict (`Q79`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FourDomainEvalReport {
    pub eval_split_name: String,
    pub baseline_digest: Digest,
    pub candidate_digest: Digest,
    pub profile_label: String,
    pub per_domain: BTreeMap<EvalDomain, DomainEvalMetrics>,
    pub aggregate: DomainEvalMetrics,
    pub first_diff_layer: Option<u32>,
    pub code_exec: CodeExecSummary,
    pub baseline_code_exec_pass_rate: f64,
    pub code_exec_drop_pp: f64,
    pub delta_nll_ci95_ub: f64,
    pub acc_drop_ci95_upper_pp: f64,
    pub passes_production_gate: bool,
    pub authorized_release_scope: ReleaseScope,
    pub tested_context_tokens: u64,
    pub context_1m_verified: bool,
    pub report_digest: Digest,
}

/// Evaluates DeepSeek-V4.1 across all four domains (`chat`, `code`, `math`, `prose`) in exact FP64,
/// locates `first_diff_layer`, executes the code sandbox gate, and enforces production vs research
/// authorization (`Q79`, `DS10`).
///
/// Hard rejections:
/// - Self-comparison (`baseline_digest == candidate_digest`) -> `DomainMismatch` (exit 54).
/// - `sealed_holdout` / forbidden split leakage (`guard_calibration_split`) -> `HOLDOUT_EXPOSED` (exit 32).
/// - Requesting `ReleaseScope::Production` when `delta_nll_ci95_ub > 0.03` OR
///   `code_exec_drop_pp > 2.0` OR `acc_drop_ci95_upper_pp > 1.0` -> `LossyNotAuthorized` (exit 59).
pub fn evaluate_four_domain_ds41(
    input: &FourDomainEvalInput,
    cancel: &CancelToken,
) -> CoreResult<FourDomainEvalReport> {
    cancel.check("evaluate_four_domain_ds41")?;

    // 1. Refuse sealed_holdout leakage via canonical calibration split guard (exit 32).
    guard_calibration_split(&input.eval_split_name, input.eval_split_role)?;

    // 2. Validate digests and refuse self-comparison (exit 54).
    validate_non_empty_id("FourDomainEvalInput.profile_label", &input.profile_label)?;
    validate_no_host_path("FourDomainEvalInput.profile_label", &input.profile_label)?;
    if input.baseline_digest == Digest::zero() || input.candidate_digest == Digest::zero() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "evaluate_four_domain_ds41",
            "baseline_digest and candidate_digest must be non-zero",
        ));
    }
    if input.baseline_digest == input.candidate_digest {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "evaluate_four_domain_ds41",
            format!(
                "self-comparison refused: baseline_digest == candidate_digest ({})",
                input.baseline_digest
            ),
        ));
    }
    if !input.baseline_code_exec_pass_rate.is_finite()
        || !(0.0..=1.0).contains(&input.baseline_code_exec_pass_rate)
        || !input.delta_nll_ci95_ub.is_finite()
        || !input.acc_drop_ci95_upper_pp.is_finite()
    {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "evaluate_four_domain_ds41",
            "non-finite or out-of-range gate parameters",
        ));
    }

    // 3. Score all 4 required domains in exact FP64.
    let mut per_domain: BTreeMap<EvalDomain, DomainEvalMetrics> = BTreeMap::new();
    let mut tot_pos = 0_usize;
    let mut sum_kl = 0.0_f64;
    let mut sum_rev_kl = 0.0_f64;
    let mut sum_top1 = 0.0_f64;
    let mut sum_top5 = 0.0_f64;
    let mut sum_delta_nll = 0.0_f64;
    let mut sum_base_nll = 0.0_f64;
    let mut sum_cand_nll = 0.0_f64;
    let mut sum_route_overlap = 0.0_f64;

    for slice in &input.slices {
        cancel.check("evaluate_four_domain_ds41")?;
        let score = stats_score_layer_perturbation_with_targets(
            &slice.baseline_logits,
            &slice.candidate_logits,
            slice.vocab_size,
            Some(&slice.target_token_ids),
        )?;
        let baseline_nll = compute_mean_nll_f64(
            &slice.baseline_logits,
            slice.vocab_size,
            &slice.target_token_ids,
        )?;
        let candidate_nll = compute_mean_nll_f64(
            &slice.candidate_logits,
            slice.vocab_size,
            &slice.target_token_ids,
        )?;
        let baseline_ppl = baseline_nll.exp();
        let ppl = candidate_nll.exp();
        let ppl_increase_pct = if baseline_ppl > 0.0 {
            ((ppl - baseline_ppl) / baseline_ppl) * 100.0
        } else {
            0.0
        };
        let route_overlap = compute_route_overlap(&slice.baseline_routes, &slice.candidate_routes)?;

        let metrics = DomainEvalMetrics {
            num_positions: score.num_positions,
            kl_div: score.kl_div,
            rev_kl: score.rev_kl,
            top1_agree: score.top1_agree,
            top5_agree: score.top5_agree,
            delta_nll: score.delta_nll,
            baseline_nll,
            candidate_nll,
            baseline_ppl,
            ppl,
            ppl_increase_pct,
            route_overlap,
        };
        if per_domain.insert(slice.domain, metrics).is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "evaluate_four_domain_ds41",
                format!("duplicate domain slice `{}`", slice.domain.as_str()),
            ));
        }

        let w = score.num_positions as f64;
        tot_pos += score.num_positions;
        sum_kl += score.kl_div * w;
        sum_rev_kl += score.rev_kl * w;
        sum_top1 += score.top1_agree * w;
        sum_top5 += score.top5_agree * w;
        sum_delta_nll += score.delta_nll * w;
        sum_base_nll += baseline_nll * w;
        sum_cand_nll += candidate_nll * w;
        sum_route_overlap += route_overlap * w;
    }

    for required in EvalDomain::ALL {
        if !per_domain.contains_key(&required) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "evaluate_four_domain_ds41",
                format!(
                    "missing mandatory evaluation domain `{}` (all four chat/code/math/prose slices are required)",
                    required.as_str()
                ),
            ));
        }
    }

    let inv_pos = 1.0 / (tot_pos as f64);
    let agg_base_nll = sum_base_nll * inv_pos;
    let agg_cand_nll = sum_cand_nll * inv_pos;
    let agg_base_ppl = agg_base_nll.exp();
    let agg_ppl = agg_cand_nll.exp();
    let agg_ppl_inc = if agg_base_ppl > 0.0 {
        ((agg_ppl - agg_base_ppl) / agg_base_ppl) * 100.0
    } else {
        0.0
    };
    let aggregate = DomainEvalMetrics {
        num_positions: tot_pos,
        kl_div: sum_kl * inv_pos,
        rev_kl: sum_rev_kl * inv_pos,
        top1_agree: sum_top1 * inv_pos,
        top5_agree: sum_top5 * inv_pos,
        delta_nll: sum_delta_nll * inv_pos,
        baseline_nll: agg_base_nll,
        candidate_nll: agg_cand_nll,
        baseline_ppl: agg_base_ppl,
        ppl: agg_ppl,
        ppl_increase_pct: agg_ppl_inc,
        route_overlap: sum_route_overlap * inv_pos,
    };

    // 4. First-diff layer attribution.
    let first_diff_layer = if input.layer_traces.is_empty() {
        None
    } else {
        let mut layer_scores = Vec::with_capacity(input.layer_traces.len());
        for trace in &input.layer_traces {
            cancel.check("evaluate_four_domain_ds41")?;
            let s = stats_score_layer_perturbation(
                &trace.baseline_logits,
                &trace.candidate_logits,
                trace.vocab_size,
            )?;
            layer_scores.push((trace.layer_idx, s));
        }
        attribute_first_exceeded_layer(
            &layer_scores,
            input.first_diff_kl_threshold,
            input.first_diff_mse_threshold,
        )?
    };

    // 5. Code compilation/execution sandbox gate.
    let code_exec = evaluate_code_exec_tasks(&input.code_exec_tasks, cancel)?;
    let code_exec_drop_pp = (input.baseline_code_exec_pass_rate - code_exec.pass_rate) * 100.0;

    // 6. Strict production vs research scope enforcement (§12.2, DS.6, DS10, Q79).
    let passes_production_gate = input.delta_nll_ci95_ub <= PROD_GATE_MAX_DELTA_NLL_CI95_UB
        && aggregate.delta_nll <= PROD_GATE_MAX_DELTA_NLL_CI95_UB
        && input.acc_drop_ci95_upper_pp <= PROD_GATE_MAX_ACC_DROP_CI95_UB_PP
        && code_exec_drop_pp <= PROD_GATE_MAX_CODE_EXEC_DROP_PP;

    let authorized_release_scope = if passes_production_gate {
        input.requested_release_scope
    } else {
        if input.requested_release_scope == ReleaseScope::Production {
            return Err(CoreError::quant(
                QuantErrorCode::LossyNotAuthorized,
                "evaluate_four_domain_ds41",
                format!(
                    "profile `{}` refused for production release (must remain release_scope=\"research\"): delta_nll_ci95_ub={:.4} (<=0.03), aggregate.delta_nll={:.4}, code_exec_drop_pp={:.2} (<=2.0), acc_drop_ci95_upper_pp={:.2} (<=1.0)",
                    input.profile_label,
                    input.delta_nll_ci95_ub,
                    aggregate.delta_nll,
                    code_exec_drop_pp,
                    input.acc_drop_ci95_upper_pp
                ),
            ));
        }
        ReleaseScope::Research
    };

    let context_1m_verified = input.tested_context_tokens >= BASELINE_CONTEXT_TOKENS_1M;

    let mut enc = CanonicalEncoder::new();
    enc.write_str(&input.eval_split_name);
    enc.write_digest(&input.baseline_digest);
    enc.write_digest(&input.candidate_digest);
    enc.write_str(&input.profile_label);
    for (dom, m) in &per_domain {
        enc.write_u8(dom.tag());
        enc.write_finite_f64(m.kl_div)?;
        enc.write_finite_f64(m.delta_nll)?;
        enc.write_finite_f64(m.ppl)?;
        enc.write_finite_f64(m.route_overlap)?;
    }
    enc.write_finite_f64(aggregate.kl_div)?;
    enc.write_finite_f64(code_exec.pass_rate)?;
    enc.write_finite_f64(code_exec_drop_pp)?;
    enc.write_u8(authorized_release_scope.tag());
    enc.write_u64(input.tested_context_tokens);
    let report_digest = enc.finish_domain(DS41_FOUR_DOMAIN_EVAL_DOMAIN);

    Ok(FourDomainEvalReport {
        eval_split_name: input.eval_split_name.clone(),
        baseline_digest: input.baseline_digest,
        candidate_digest: input.candidate_digest,
        profile_label: input.profile_label.clone(),
        per_domain,
        aggregate,
        first_diff_layer,
        code_exec,
        baseline_code_exec_pass_rate: input.baseline_code_exec_pass_rate,
        code_exec_drop_pp,
        delta_nll_ci95_ub: input.delta_nll_ci95_ub,
        acc_drop_ci95_upper_pp: input.acc_drop_ci95_upper_pp,
        passes_production_gate,
        authorized_release_scope,
        tested_context_tokens: input.tested_context_tokens,
        context_1m_verified,
        report_digest,
    })
}

fn compute_route_overlap(base: &[Vec<u32>], cand: &[Vec<u32>]) -> CoreResult<f64> {
    if base.len() != cand.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "evaluate_four_domain_ds41",
            format!(
                "baseline_routes len ({}) != candidate_routes len ({})",
                base.len(),
                cand.len()
            ),
        ));
    }
    if base.is_empty() {
        return Ok(1.0);
    }
    let mut sum = 0.0_f64;
    for (b_vec, c_vec) in base.iter().zip(cand.iter()) {
        let b_set: BTreeSet<u32> = b_vec.iter().copied().collect();
        let c_set: BTreeSet<u32> = c_vec.iter().copied().collect();
        let union = b_set.union(&c_set).count();
        if union == 0 {
            sum += 1.0;
        } else {
            let inter = b_set.intersection(&c_set).count();
            sum += (inter as f64) / (union as f64);
        }
    }
    Ok(sum / (base.len() as f64))
}
