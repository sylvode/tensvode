//! Public data models, constraints, and outcome types for `plan.select.v1` (`Q24`, `Q76`).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{CoreError, CoreResult, Digest, OpId, QuantErrorCode};

use crate::memory_ledger::{MemoryAllocation, MemoryDomainCeiling};

/// Domain tag for canonical `plan.select.v1` digests (`TVQ1:plan_select_v1`).
pub const PLAN_SELECT_DOMAIN: &str = "plan_select_v1";

/// Item count threshold at or below which exact integer DP / Branch-and-Bound is used (§8.2).
pub const EXACT_SOLVER_MAX_ITEMS: usize = 32;

/// One candidate quantization option for a [`DecisionItem`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateOption {
    pub option_id: String,
    pub format_id: String,
    pub bits_x100: u32,
    pub index_bits: u128,
    pub bytes_by_domain: BTreeMap<String, u64>,
    pub distortion_loss: f64,
    pub decode_latency_us: u64,
}

/// One quantizable projection or coupled decision group in the mixed-precision problem.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionItem {
    pub item_id: String,
    pub layer_idx: u32,
    pub role: String,
    pub scalar_count: u64,
    pub options: Vec<CandidateOption>,
}

/// Exact rational bit-per-weight ceiling enforced via integer multiplication (`DS.6`, `Q76`):
/// `denominator * sum(index_bits) <= numerator * total_scalars`
/// (e.g., `100 * sum <= 115 * 543_581_798_400` for DeepSeek-V4.1 R4 `1.15 bpw`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitCeilingConstraint {
    pub numerator: u128,
    pub denominator: u128,
    pub total_scalars: u128,
}

impl BitCeilingConstraint {
    /// Validates non-zero denominator/scalars and checked integer product bounds.
    pub fn validate(&self) -> CoreResult<()> {
        if self.denominator == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "BitCeilingConstraint::validate",
                "bit ceiling denominator must be >= 1",
            ));
        }
        if self.total_scalars == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "BitCeilingConstraint::validate",
                "bit ceiling total_scalars must be >= 1",
            ));
        }
        let _ = self
            .numerator
            .checked_mul(self.total_scalars)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "BitCeilingConstraint::validate",
                    "numerator * total_scalars u128 overflow",
                )
            })?;
        Ok(())
    }

    /// Exact integer maximum allowable `sum(index_bits)` satisfying
    /// `denominator * sum <= numerator * total_scalars`.
    pub fn max_total_index_bits(&self) -> CoreResult<u128> {
        self.validate()?;
        let rhs = self
            .numerator
            .checked_mul(self.total_scalars)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "BitCeilingConstraint::max_total_index_bits",
                    "numerator * total_scalars u128 overflow",
                )
            })?;
        Ok(rhs / self.denominator)
    }

    /// Exact integer check `denominator * total_index_bits <= numerator * total_scalars`.
    pub fn is_satisfied(&self, total_index_bits: u128) -> CoreResult<bool> {
        self.validate()?;
        let lhs = self
            .denominator
            .checked_mul(total_index_bits)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "BitCeilingConstraint::is_satisfied",
                    "denominator * total_index_bits u128 overflow",
                )
            })?;
        let rhs = self
            .numerator
            .checked_mul(self.total_scalars)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "BitCeilingConstraint::is_satisfied",
                    "numerator * total_scalars u128 overflow",
                )
            })?;
        Ok(lhs <= rhs)
    }
}

/// Hard hardware, budget, bitrate, serving-baseline, and exclusion constraints for `plan.select.v1`.
///
/// The solver strictly preserves `required_context_tokens`, `required_concurrency`, and
/// `required_router_top_k` without ever silently downgrading them to force feasibility.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanConstraints {
    pub ceilings: Vec<MemoryDomainCeiling>,
    pub fixed_allocations: Vec<MemoryAllocation>,
    pub bit_ceiling: Option<BitCeilingConstraint>,
    pub required_context_tokens: u64,
    pub required_concurrency: u32,
    pub required_router_top_k: u32,
    pub excluded_choices: BTreeSet<(String, String)>,
    pub max_iterations: u32,
}

/// Single chosen item-to-option assignment within a [`SelectedPlan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectedChoice {
    pub item_id: String,
    pub layer_idx: u32,
    pub role: String,
    pub option_id: String,
    pub format_id: String,
    pub bits_x100: u32,
    pub index_bits: u128,
    pub bytes_by_domain: BTreeMap<String, u64>,
    pub distortion_loss: f64,
    pub decode_latency_us: u64,
}

/// Per-layer bitrate distribution histogram and aggregate footprint (`Q24`, `Q76`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerBitrateSummary {
    pub layer_idx: u32,
    pub item_count: usize,
    pub total_scalars: u64,
    pub total_index_bits: u128,
    pub avg_index_bpw: f64,
    pub total_bytes_by_domain: BTreeMap<String, u64>,
    pub bits_x100_histogram: BTreeMap<u32, usize>,
}

/// Indicates which solver tier produced a [`SelectedPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolverAlgorithm {
    ExactDpOrBranchAndBound,
    LagrangianMckp2Opt,
}

/// Deterministic, verified mixed-precision selection emitted by `plan.select.v1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectedPlan {
    pub op_id: OpId,
    pub algorithm: SolverAlgorithm,
    pub plan_selection_digest: Digest,
    pub choices: Vec<SelectedChoice>,
    pub total_distortion_loss: f64,
    pub total_decode_latency_us: u64,
    pub total_index_bits: u128,
    pub total_scalars: u128,
    /// Per-domain peak live bytes (`fixed_peak_live + variable_live`).
    pub peak_bytes_by_domain: BTreeMap<String, u64>,
    /// Per-domain peak required bytes (`fixed_peak_live + variable_live + reserve <= ceiling`).
    pub peak_required_bytes_by_domain: BTreeMap<String, u64>,
    pub layer_bpw_histogram: BTreeMap<u32, LayerBitrateSummary>,
    pub required_context_tokens: u64,
    pub required_concurrency: u32,
    pub required_router_top_k: u32,
    pub iterations_run: u32,
}

/// Honest three-way outcome distinguishing feasible plans, mathematically proven infeasibility,
/// and search exhaustion without misreporting timeouts as infeasibility (`Q24`, §8.2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SolverOutcome {
    Feasible(SelectedPlan),
    ProvenInfeasible {
        reason: String,
        min_possible_bytes: BTreeMap<String, u64>,
        deficit_bytes: u64,
    },
    SearchExhausted {
        best_violation_bytes: u64,
        iterations_run: u32,
    },
}

impl SolverOutcome {
    /// Converts a [`SolverOutcome`] into `CoreResult<SelectedPlan>`, mapping infeasible and
    /// exhausted outcomes to `QuantErrorCode::BudgetInfeasible` (CLI exit code `61`).
    pub fn into_result(self) -> CoreResult<SelectedPlan> {
        match self {
            Self::Feasible(plan) => Ok(plan),
            Self::ProvenInfeasible {
                reason,
                deficit_bytes,
                ..
            } => Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                OpId::PlanSelectV1.as_str(),
                format!("proven infeasible (deficit {deficit_bytes} B): {reason}"),
            )),
            Self::SearchExhausted {
                best_violation_bytes,
                iterations_run,
            } => Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                OpId::PlanSelectV1.as_str(),
                format!(
                    "search exhausted after {iterations_run} iterations (best violation {best_violation_bytes} B); infeasibility not proven"
                ),
            )),
        }
    }
}
