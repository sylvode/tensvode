//! Dual-event parallel branch barrier execution and zero-copy transport honesty checks (`Q60`, §9.1, §9.4).
//!
//! Enforces the `"fan_out_wait_all_reduce_commit.v1"` protocol for heterogeneous MoE pairs
//! (e.g., shared expert on `AppleNeuralRegion` in parallel with routed experts on `Metal`),
//! guaranteeing:
//! - Order-invariant bit-identical FP32 reduction regardless of which branch completes first.
//! - Fail-closed atomic commit: if either branch fails, lacks a hardware event completion ticket,
//!   produces non-finite output, or is cancelled before commit, `commit_target` is left untouched.
//! - Honest zero-copy transport claims: cross-host (e.g., dual-Mac TP2) or cross-domain discrete
//!   transfers cannot claim zero-copy.

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};
use tensvode_quant_planner::MemoryDomainId;

use crate::capability::ProviderKind;
use crate::plan::{BARRIER_PROTOCOL_V1, ParallelBranchBarrier};

/// Identifies which side of a [`ParallelBranchBarrier`] completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BranchRole {
    Shared,
    Routed,
}

/// Asynchronous branch completion payload delivered to [`execute_parallel_branch_barrier`].
#[derive(Clone, Debug)]
pub struct BranchCompletion {
    pub role: BranchRole,
    /// Monotonic hardware synchronization event ticket (`>= 1` required for non-CPU branches).
    pub event_ticket: u64,
    /// Computed branch activation tensor or branch execution failure.
    pub result: CoreResult<Vec<f32>>,
}

/// Outcome returned when both barrier branches succeed and atomic commit completes.
#[derive(Clone, Debug, PartialEq)]
pub struct BarrierCommitOutcome {
    pub reduced_output: Vec<f32>,
    pub shared_event_ticket: u64,
    pub routed_event_ticket: u64,
    pub committed: bool,
    pub completion_order: [BranchRole; 2],
}

/// Transport claim between two memory domains/hosts audited for zero-copy honesty (`Q60`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZeroCopyTransferClaim {
    pub source_domain: MemoryDomainId,
    pub target_domain: MemoryDomainId,
    pub source_host: String,
    pub target_host: String,
    pub claim_zero_copy: bool,
}

impl ZeroCopyTransferClaim {
    /// Rejects fabricated zero-copy claims across distinct hosts or non-UMA / distinct domains
    /// (`QuantErrorCode::DomainMismatch`, exit 54).
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id(
            "ZeroCopyTransferClaim.source_domain",
            self.source_domain.as_str(),
        )?;
        validate_no_host_path(
            "ZeroCopyTransferClaim.source_domain",
            self.source_domain.as_str(),
        )?;
        validate_non_empty_id(
            "ZeroCopyTransferClaim.target_domain",
            self.target_domain.as_str(),
        )?;
        validate_no_host_path(
            "ZeroCopyTransferClaim.target_domain",
            self.target_domain.as_str(),
        )?;
        validate_non_empty_id("ZeroCopyTransferClaim.source_host", &self.source_host)?;
        validate_no_host_path("ZeroCopyTransferClaim.source_host", &self.source_host)?;
        validate_non_empty_id("ZeroCopyTransferClaim.target_host", &self.target_host)?;
        validate_no_host_path("ZeroCopyTransferClaim.target_host", &self.target_host)?;

        if self.claim_zero_copy {
            if self.source_host != self.target_host {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "ZeroCopyTransferClaim::validate",
                    format!(
                        "cannot claim zero-copy across distinct hosts `{}` -> `{}` (explicit network/TP transfer required)",
                        self.source_host, self.target_host
                    ),
                ));
            }
            if self.source_domain != self.target_domain || !self.source_domain.is_uma() {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "ZeroCopyTransferClaim::validate",
                    format!(
                        "cannot claim zero-copy between `{}` and `{}` (requires identical UMA domain)",
                        self.source_domain, self.target_domain
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Executes the fail-closed dual-event barrier (`fan_out_wait_all_reduce_commit.v1`) for `Q60`.
///
/// The `completions` pair may arrive in either `[Shared, Routed]` or `[Routed, Shared]` order.
/// Both branches must succeed with valid hardware event tickets (for non-CPU providers), matching
/// lengths, and finite values before `commit_target` is mutated. On any error or cancellation,
/// `commit_target` remains completely untouched (zero partial commit).
pub fn execute_parallel_branch_barrier(
    barrier: &ParallelBranchBarrier,
    completions: [BranchCompletion; 2],
    commit_target: &mut [f32],
    cancel: &CancelToken,
) -> CoreResult<BarrierCommitOutcome> {
    if barrier.barrier_protocol != BARRIER_PROTOCOL_V1 {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "execute_parallel_branch_barrier",
            format!(
                "unsupported barrier protocol `{}` (expected `{BARRIER_PROTOCOL_V1}`)",
                barrier.barrier_protocol
            ),
        ));
    }
    if !barrier.fail_closed_no_partial_commit || !barrier.branch_order_invariant {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "execute_parallel_branch_barrier",
            "ParallelBranchBarrier must enforce fail_closed_no_partial_commit and branch_order_invariant",
        ));
    }

    cancel.check("barrier.wait_all")?;

    let completion_order = [completions[0].role, completions[1].role];
    let [first, second] = completions;
    let (shared, routed) = match (first.role, second.role) {
        (BranchRole::Shared, BranchRole::Routed) => (first, second),
        (BranchRole::Routed, BranchRole::Shared) => (second, first),
        (a, b) => {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "execute_parallel_branch_barrier",
                format!("expected one Shared and one Routed branch completion, got ({a:?}, {b:?})"),
            ));
        }
    };

    // Wait-all fail-closed check: abort before staging or committing if either branch failed.
    let shared_vals = shared.result?;
    let routed_vals = routed.result?;

    verify_hardware_event_ticket(
        "shared_branch",
        barrier.shared_branch.provider,
        shared.event_ticket,
    )?;
    verify_hardware_event_ticket(
        "routed_branch",
        barrier.routed_branch.provider,
        routed.event_ticket,
    )?;

    if shared_vals.len() != routed_vals.len() || shared_vals.len() != commit_target.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "execute_parallel_branch_barrier",
            format!(
                "branch output length mismatch: shared={}, routed={}, commit_target={}",
                shared_vals.len(),
                routed_vals.len(),
                commit_target.len()
            ),
        ));
    }

    // Canonical order-invariant FP32 reduction into a staged buffer (never partial-commit in place).
    let mut staged = Vec::with_capacity(shared_vals.len());
    for (idx, (&s, &r)) in shared_vals.iter().zip(routed_vals.iter()).enumerate() {
        if !s.is_finite() || !r.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "execute_parallel_branch_barrier",
                format!("non-finite branch output at index {idx} (shared={s}, routed={r})"),
            ));
        }
        let sum = s + r;
        if !sum.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "execute_parallel_branch_barrier",
                format!("non-finite reduced sum at index {idx}"),
            ));
        }
        staged.push(sum);
    }

    // Final cancellation fence immediately prior to atomic commit.
    cancel.check("barrier.commit")?;
    commit_target.copy_from_slice(&staged);

    Ok(BarrierCommitOutcome {
        reduced_output: staged,
        shared_event_ticket: shared.event_ticket,
        routed_event_ticket: routed.event_ticket,
        committed: true,
        completion_order,
    })
}

fn verify_hardware_event_ticket(
    branch_label: &str,
    provider: ProviderKind,
    ticket: u64,
) -> CoreResult<()> {
    if provider.is_hardware_accelerator() && ticket == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "execute_parallel_branch_barrier",
            format!(
                "{branch_label} on {provider} completed without a valid hardware synchronization event ticket (ticket=0)"
            ),
        ));
    }
    Ok(())
}
