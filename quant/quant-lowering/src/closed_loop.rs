//! Closed-loop mixed-precision planning and physical lowering verification with automatic
//! `excluded_choices` retry (`§8.2`, `Q24`, `Q25`, `A2-H3`).

use std::collections::BTreeSet;

use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::QuantBindingTable;
use tensvode_quant_planner::{
    DecisionItem, MemoryTimelineLedger, PlanConstraints, SelectedPlan, select_mixed_precision,
};

use crate::capability::{FallbackPolicy, QuantCapabilitySnapshot};
use crate::lower::lower_quant_plan_with_ledger;
use crate::plan::{QuantExecutionPlan, RegionOpNode};

/// Materialized physical lowering input built from a solver's [`SelectedPlan`].
#[derive(Clone, Debug)]
pub struct CandidateLoweringInput {
    pub binding_table: QuantBindingTable,
    pub nodes: Vec<RegionOpNode>,
    pub edges: Vec<(String, String)>,
    pub base_ledger: Option<MemoryTimelineLedger>,
}

/// Verified outcome of closed-loop planning + physical lowering (`§8.2`, `A2-H3`).
#[derive(Clone, Debug)]
pub struct ClosedLoopPlanOutcome {
    pub selected_plan: SelectedPlan,
    pub execution_plan: QuantExecutionPlan,
    pub retries_used: u32,
    pub excluded_choices: BTreeSet<(String, String)>,
}

/// Runs the §8.2 closed-loop planner <-> lowering physical re-verification cycle:
///
/// 1. Calls [`select_mixed_precision`] under the current `excluded_choices`.
/// 2. Invokes `build_lowering_input(&selected_plan)` to construct the concrete
///    `QuantBindingTable`, `RegionOpNode`s, edges, and base [`MemoryTimelineLedger`].
/// 3. Runs [`lower_quant_plan_with_ledger`] to physically verify kernel availability, port bridges,
///    and full peak memory ledger including tile/bridge workspaces.
/// 4. If lowering fails with a recoverable selection error (`KernelUnsupported`,
///    `BudgetInfeasible`, `DomainMismatch`, `LossyNotAuthorized`), excludes the offending
///    `(item_id, option_id)` choice (identified from the error message or highest-cost
///    non-minimal choice) and retries up to `max_retries` times!
#[allow(clippy::too_many_arguments)]
pub fn plan_and_lower_with_retry<F>(
    items: &[DecisionItem],
    base_constraints: &PlanConstraints,
    caps: &QuantCapabilitySnapshot,
    fallback: FallbackPolicy,
    max_retries: u32,
    cancel: &CancelToken,
    mut build_lowering_input: F,
) -> CoreResult<ClosedLoopPlanOutcome>
where
    F: FnMut(&SelectedPlan) -> CoreResult<CandidateLoweringInput>,
{
    let ctx = "plan_and_lower_with_retry";
    cancel.check(ctx)?;
    let mut constraints = base_constraints.clone();

    for attempt in 0..=max_retries {
        cancel.check(ctx)?;
        let selected_plan = select_mixed_precision(items, &constraints, cancel)?.into_result()?;
        let cand = build_lowering_input(&selected_plan)?;
        match lower_quant_plan_with_ledger(
            &cand.binding_table,
            &cand.nodes,
            &cand.edges,
            caps,
            &constraints.ceilings,
            cand.base_ledger.as_ref(),
            fallback,
            cancel,
        ) {
            Ok(execution_plan) => {
                return Ok(ClosedLoopPlanOutcome {
                    selected_plan,
                    execution_plan,
                    retries_used: attempt,
                    excluded_choices: constraints.excluded_choices,
                });
            }
            Err(err) => {
                let recoverable = matches!(
                    err.quant_code(),
                    Some(
                        QuantErrorCode::KernelUnsupported
                            | QuantErrorCode::BudgetInfeasible
                            | QuantErrorCode::DomainMismatch
                            | QuantErrorCode::LossyNotAuthorized
                    )
                );
                if !recoverable || attempt == max_retries {
                    return Err(err);
                }
                let exclude =
                    pick_choice_to_exclude(items, &selected_plan, &constraints, &err).ok_or(err)?;
                constraints.excluded_choices.insert(exclude);
            }
        }
    }

    Err(CoreError::quant(
        QuantErrorCode::BudgetInfeasible,
        ctx,
        "closed-loop planner/lowering retries exhausted",
    ))
}

fn pick_choice_to_exclude(
    items: &[DecisionItem],
    selected: &SelectedPlan,
    constraints: &PlanConstraints,
    err: &CoreError,
) -> Option<(String, String)> {
    let err_msg = err.to_string();
    // 1. Prefer an item explicitly referenced in the lowering error message that has alternatives.
    for ch in &selected.choices {
        if (err_msg.contains(&ch.item_id) || err_msg.contains(&ch.format_id))
            && has_alternative_option(items, &ch.item_id, &ch.option_id, constraints)
        {
            return Some((ch.item_id.clone(), ch.option_id.clone()));
        }
    }
    // 2. Otherwise exclude the highest-byte choice that still has a lower-cost alternative.
    selected
        .choices
        .iter()
        .filter(|ch| has_alternative_option(items, &ch.item_id, &ch.option_id, constraints))
        .max_by(|a, b| {
            let bytes_a: u64 = a.bytes_by_domain.values().copied().sum();
            let bytes_b: u64 = b.bytes_by_domain.values().copied().sum();
            bytes_a
                .cmp(&bytes_b)
                .then_with(|| a.bits_x100.cmp(&b.bits_x100))
                .then_with(|| b.item_id.cmp(&a.item_id))
        })
        .map(|ch| (ch.item_id.clone(), ch.option_id.clone()))
}

fn has_alternative_option(
    items: &[DecisionItem],
    item_id: &str,
    chosen_opt: &str,
    constraints: &PlanConstraints,
) -> bool {
    items
        .iter()
        .find(|it| it.item_id == item_id)
        .is_some_and(|it| {
            it.options.iter().any(|opt| {
                opt.option_id != chosen_opt
                    && !constraints
                        .excluded_choices
                        .contains(&(item_id.to_string(), opt.option_id.clone()))
            })
        })
}
