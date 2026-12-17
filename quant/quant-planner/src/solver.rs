//! Two-tier deterministic mixed-precision budget solver (`plan.select.v1`, `Q24`, `Q76` MCKP).

pub use crate::plan_types::{
    BitCeilingConstraint, CandidateOption, DecisionItem, EXACT_SOLVER_MAX_ITEMS,
    LayerBitrateSummary, PLAN_SELECT_DOMAIN, PlanConstraints, SelectedChoice, SelectedPlan,
    SolverAlgorithm, SolverOutcome,
};

use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, OpId, QuantErrorCode,
};
use tensvode_quant_ir::validate_non_empty_id;

use crate::exact_bnb::{ExactOutcome, NormalizedItem, NormalizedOption, solve_exact_dp_bnb};
use crate::mckp::{MckpOutcome, solve_large_mckp};
use crate::memory_ledger::{
    ExecutionPhase, MemoryAllocation, MemoryDomainId, MemoryTimelineLedger,
};

/// Executes `plan.select.v1`: validates inputs and fixed-ledger ceilings, proves immediate
/// lower-bound infeasibility when unavoidable, runs exact DP/BnB for `<= 32` items or
/// deterministic Lagrangian MCKP + marginal greedy + 2-opt for large scale, and verifies the
/// final plan against [`MemoryTimelineLedger::enforce`] and exact integer [`BitCeilingConstraint`].
pub fn select_mixed_precision(
    items: &[DecisionItem],
    constraints: &PlanConstraints,
    cancel: &CancelToken,
) -> CoreResult<SolverOutcome> {
    cancel.check("plan.select.v1")?;
    validate_constraints_header(constraints)?;

    let fixed_ledger =
        MemoryTimelineLedger::from_allocations(constraints.fixed_allocations.clone())?;
    let fixed_report = fixed_ledger.evaluate(&constraints.ceilings)?;

    let mut domain_names: Vec<String> = fixed_report
        .domain_peaks
        .keys()
        .map(|d| d.0.clone())
        .collect();
    domain_names.sort();
    let domain_index: BTreeMap<String, usize> = domain_names
        .iter()
        .enumerate()
        .map(|(idx, name)| (name.clone(), idx))
        .collect();

    let mut fixed_peak_live = Vec::with_capacity(domain_names.len());
    let mut reserves = Vec::with_capacity(domain_names.len());
    let mut ceiling_bytes = Vec::with_capacity(domain_names.len());
    for name in &domain_names {
        let key = MemoryDomainId::new(name.clone());
        let summary = fixed_report.domain_peaks.get(&key).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "plan.select.v1",
                format!("missing domain summary for `{name}`"),
            )
        })?;
        fixed_peak_live.push(summary.peak_live_bytes);
        reserves.push(summary.reserve_bytes);
        ceiling_bytes.push(summary.ceiling_bytes);
    }

    let (norm_items, empty_item_id) =
        normalize_items(items, &domain_index, &constraints.excluded_choices)?;

    let (min_possible_bytes, max_domain_deficit, worst_domain_msg, min_index_bits) =
        compute_lower_bounds(
            &norm_items,
            &domain_names,
            &fixed_peak_live,
            &reserves,
            &ceiling_bytes,
            constraints,
        )?;

    if let Some(missing_id) = empty_item_id {
        return Ok(SolverOutcome::ProvenInfeasible {
            reason: format!(
                "item `{missing_id}` has zero remaining options after excluded_choices (context={}, concurrency={}, router_top_k={})",
                constraints.required_context_tokens,
                constraints.required_concurrency,
                constraints.required_router_top_k
            ),
            min_possible_bytes,
            deficit_bytes: max_domain_deficit,
        });
    }

    if max_domain_deficit > 0 {
        return Ok(SolverOutcome::ProvenInfeasible {
            reason: worst_domain_msg,
            min_possible_bytes,
            deficit_bytes: max_domain_deficit,
        });
    }

    let max_index_bits = match constraints.bit_ceiling {
        Some(bc) => {
            let mut sum_scalars = 0_u128;
            for item in items {
                sum_scalars = sum_scalars
                    .checked_add(u128::from(item.scalar_count))
                    .ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::BlockGeometry,
                            "plan.select.v1",
                            "sum of DecisionItem::scalar_count u128 overflow",
                        )
                    })?;
            }
            if bc.total_scalars != sum_scalars {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "plan.select.v1",
                    format!(
                        "BitCeilingConstraint.total_scalars ({}) != sum of item scalar_counts ({sum_scalars})",
                        bc.total_scalars
                    ),
                ));
            }
            if !bc.is_satisfied(min_index_bits)? {
                let max_bits = bc.max_total_index_bits()?;
                let deficit_bytes =
                    u64::try_from(min_index_bits.saturating_sub(max_bits).div_ceil(8))
                        .unwrap_or(u64::MAX);
                return Ok(SolverOutcome::ProvenInfeasible {
                    reason: format!(
                        "minimum total index_bits {min_index_bits} exceeds exact bit ceiling {}/{} over {} scalars (max {} bits)",
                        bc.numerator, bc.denominator, bc.total_scalars, max_bits
                    ),
                    min_possible_bytes,
                    deficit_bytes,
                });
            }
            Some(bc.max_total_index_bits()?)
        }
        None => None,
    };

    let domain_budgets: Vec<u64> = (0..domain_names.len())
        .map(|d| ceiling_bytes[d].saturating_sub(fixed_peak_live[d].saturating_add(reserves[d])))
        .collect();

    let (algorithm, chosen_norm_opts, iterations_run) = if norm_items.len()
        <= EXACT_SOLVER_MAX_ITEMS
    {
        match solve_exact_dp_bnb(
            &norm_items,
            &domain_budgets,
            max_index_bits,
            constraints.max_iterations,
            cancel,
        )? {
            ExactOutcome::Feasible {
                chosen_opt_indices,
                iterations_run,
            } => (
                SolverAlgorithm::ExactDpOrBranchAndBound,
                chosen_opt_indices,
                iterations_run,
            ),
            ExactOutcome::ProvenInfeasible {
                min_violation_bytes,
            } => {
                return Ok(SolverOutcome::ProvenInfeasible {
                    reason: format!(
                        "exact branch-and-bound proved zero feasible combinations satisfy coupled domain/bit ceilings (context={}, concurrency={}, router_top_k={})",
                        constraints.required_context_tokens,
                        constraints.required_concurrency,
                        constraints.required_router_top_k
                    ),
                    min_possible_bytes,
                    deficit_bytes: min_violation_bytes,
                });
            }
            ExactOutcome::SearchExhausted {
                best_violation_bytes,
                iterations_run,
            } => {
                return Ok(SolverOutcome::SearchExhausted {
                    best_violation_bytes,
                    iterations_run,
                });
            }
        }
    } else {
        match solve_large_mckp(
            &norm_items,
            &domain_budgets,
            max_index_bits,
            constraints.max_iterations,
            cancel,
        )? {
            MckpOutcome::Feasible {
                chosen_opt_indices,
                iterations_run,
            } => (
                SolverAlgorithm::LagrangianMckp2Opt,
                chosen_opt_indices,
                iterations_run,
            ),
            MckpOutcome::SearchExhausted {
                best_violation_bytes,
                iterations_run,
            } => {
                return Ok(SolverOutcome::SearchExhausted {
                    best_violation_bytes,
                    iterations_run,
                });
            }
        }
    };

    let plan = build_and_verify_plan(
        items,
        &norm_items,
        &chosen_norm_opts,
        &domain_names,
        constraints,
        algorithm,
        iterations_run,
    )?;
    Ok(SolverOutcome::Feasible(plan))
}

fn validate_constraints_header(constraints: &PlanConstraints) -> CoreResult<()> {
    if constraints.required_context_tokens == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "plan.select.v1",
            "required_context_tokens must be >= 1",
        ));
    }
    if constraints.required_concurrency == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "plan.select.v1",
            "required_concurrency must be >= 1",
        ));
    }
    if let Some(bc) = constraints.bit_ceiling {
        bc.validate()?;
    }
    Ok(())
}

fn compute_lower_bounds(
    norm_items: &[NormalizedItem],
    domain_names: &[String],
    fixed_peak_live: &[u64],
    reserves: &[u64],
    ceiling_bytes: &[u64],
    constraints: &PlanConstraints,
) -> CoreResult<(BTreeMap<String, u64>, u64, String, u128)> {
    let mut min_var_bytes = vec![0_u64; domain_names.len()];
    let mut min_index_bits = 0_u128;
    for item in norm_items {
        if item.options.is_empty() {
            continue;
        }
        for d in 0..domain_names.len() {
            let min_d = item
                .options
                .iter()
                .map(|o| o.domain_bytes[d])
                .min()
                .unwrap_or(0);
            min_var_bytes[d] = min_var_bytes[d].checked_add(min_d).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "plan.select.v1",
                    format!(
                        "minimum variable byte sum overflow in domain `{}`",
                        domain_names[d]
                    ),
                )
            })?;
        }
        let min_b = item.options.iter().map(|o| o.index_bits).min().unwrap_or(0);
        min_index_bits = min_index_bits.checked_add(min_b).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "plan.select.v1",
                "minimum index_bits u128 overflow",
            )
        })?;
    }

    let mut min_possible_bytes = BTreeMap::new();
    let mut max_domain_deficit = 0_u64;
    let mut worst_domain_msg = String::new();
    for d in 0..domain_names.len() {
        let min_req = fixed_peak_live[d]
            .checked_add(min_var_bytes[d])
            .and_then(|v| v.checked_add(reserves[d]))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "plan.select.v1",
                    format!(
                        "minimum required bytes overflow in domain `{}`",
                        domain_names[d]
                    ),
                )
            })?;
        min_possible_bytes.insert(domain_names[d].clone(), min_req);
        if min_req > ceiling_bytes[d] {
            let deficit = min_req - ceiling_bytes[d];
            if deficit > max_domain_deficit {
                max_domain_deficit = deficit;
                worst_domain_msg = format!(
                    "domain `{}` requires >= {} B (fixed {} + min_var {} + reserve {}) > ceiling {} B (context={}, concurrency={}, router_top_k={})",
                    domain_names[d],
                    min_req,
                    fixed_peak_live[d],
                    min_var_bytes[d],
                    reserves[d],
                    ceiling_bytes[d],
                    constraints.required_context_tokens,
                    constraints.required_concurrency,
                    constraints.required_router_top_k,
                );
            }
        }
    }
    Ok((
        min_possible_bytes,
        max_domain_deficit,
        worst_domain_msg,
        min_index_bits,
    ))
}

fn normalize_items(
    items: &[DecisionItem],
    domain_index: &BTreeMap<String, usize>,
    excluded_choices: &BTreeSet<(String, String)>,
) -> CoreResult<(Vec<NormalizedItem>, Option<String>)> {
    let mut seen_items = BTreeSet::new();
    let mut norm_items = Vec::with_capacity(items.len());
    let mut first_empty_after_excl: Option<String> = None;

    for (orig_item_idx, item) in items.iter().enumerate() {
        validate_non_empty_id("DecisionItem.item_id", &item.item_id)?;
        validate_non_empty_id("DecisionItem.role", &item.role)?;
        if !seen_items.insert(item.item_id.clone()) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "plan.select.v1",
                format!("duplicate DecisionItem.item_id `{}`", item.item_id),
            ));
        }
        if item.scalar_count == 0 || item.options.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "plan.select.v1",
                format!(
                    "item `{}` must have scalar_count >= 1 and >= 1 option",
                    item.item_id
                ),
            ));
        }

        let mut seen_opts = BTreeSet::new();
        let mut norm_opts = Vec::with_capacity(item.options.len());
        for (orig_opt_idx, opt) in item.options.iter().enumerate() {
            validate_non_empty_id("CandidateOption.option_id", &opt.option_id)?;
            validate_non_empty_id("CandidateOption.format_id", &opt.format_id)?;
            if !seen_opts.insert(opt.option_id.clone()) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "plan.select.v1",
                    format!(
                        "duplicate option_id `{}` on item `{}`",
                        opt.option_id, item.item_id
                    ),
                ));
            }
            if !opt.distortion_loss.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "plan.select.v1",
                    format!(
                        "non-finite distortion_loss on item `{}` option `{}`",
                        item.item_id, opt.option_id
                    ),
                ));
            }
            let mut domain_bytes = vec![0_u64; domain_index.len()];
            let mut total_bytes = 0_u128;
            for (dom_name, &bytes) in &opt.bytes_by_domain {
                let &idx = domain_index.get(dom_name).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "plan.select.v1",
                        format!(
                            "item `{}` option `{}` references undeclared domain `{dom_name}`",
                            item.item_id, opt.option_id
                        ),
                    )
                })?;
                domain_bytes[idx] = bytes;
                total_bytes = total_bytes.saturating_add(u128::from(bytes));
            }
            if excluded_choices.contains(&(item.item_id.clone(), opt.option_id.clone())) {
                continue;
            }
            norm_opts.push(NormalizedOption {
                orig_opt_idx,
                option_id: opt.option_id.clone(),
                index_bits: opt.index_bits,
                domain_bytes,
                total_bytes,
                distortion_loss: opt.distortion_loss,
                decode_latency_us: opt.decode_latency_us,
            });
        }

        norm_opts.sort_by(|a, b| a.option_id.cmp(&b.option_id));
        if norm_opts.is_empty() && first_empty_after_excl.is_none() {
            first_empty_after_excl = Some(item.item_id.clone());
        }
        norm_items.push(NormalizedItem {
            orig_item_idx,
            item_id: item.item_id.clone(),
            options: norm_opts,
        });
    }

    norm_items.sort_by(|a, b| a.item_id.cmp(&b.item_id));
    Ok((norm_items, first_empty_after_excl))
}

#[allow(clippy::too_many_arguments)]
fn build_and_verify_plan(
    raw_items: &[DecisionItem],
    norm_items: &[NormalizedItem],
    chosen_norm_opts: &[usize],
    domain_names: &[String],
    constraints: &PlanConstraints,
    algorithm: SolverAlgorithm,
    iterations_run: u32,
) -> CoreResult<SelectedPlan> {
    let mut choices = Vec::with_capacity(norm_items.len());
    let mut total_distortion_loss = 0.0_f64;
    let mut total_decode_latency_us = 0_u64;
    let mut total_index_bits = 0_u128;
    let mut total_scalars = 0_u128;
    let mut var_bytes_by_domain = vec![0_u64; domain_names.len()];
    let mut layer_bpw_histogram: BTreeMap<u32, LayerBitrateSummary> = BTreeMap::new();

    for (i, norm_item) in norm_items.iter().enumerate() {
        let norm_opt_idx = *chosen_norm_opts.get(i).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "plan.select.v1",
                "solver choice vector length mismatch",
            )
        })?;
        let norm_opt = norm_item.options.get(norm_opt_idx).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "plan.select.v1",
                "solver option index out of bounds",
            )
        })?;
        let raw_item = &raw_items[norm_item.orig_item_idx];
        let raw_opt = &raw_item.options[norm_opt.orig_opt_idx];
        if constraints
            .excluded_choices
            .contains(&(raw_item.item_id.clone(), raw_opt.option_id.clone()))
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "plan.select.v1",
                format!(
                    "solver selected excluded choice ({}, {})",
                    raw_item.item_id, raw_opt.option_id
                ),
            ));
        }

        total_distortion_loss += raw_opt.distortion_loss;
        total_decode_latency_us = checked_add_u64(
            total_decode_latency_us,
            raw_opt.decode_latency_us,
            "total_decode_latency_us overflow",
        )?;
        total_index_bits = checked_add_u128(
            total_index_bits,
            raw_opt.index_bits,
            "total_index_bits overflow",
        )?;
        total_scalars = checked_add_u128(
            total_scalars,
            u128::from(raw_item.scalar_count),
            "total_scalars overflow",
        )?;
        for (d, &b) in norm_opt.domain_bytes.iter().enumerate() {
            var_bytes_by_domain[d] =
                checked_add_u64(var_bytes_by_domain[d], b, "variable bytes overflow")?;
        }

        record_layer_histogram(&mut layer_bpw_histogram, raw_item, raw_opt)?;
        choices.push(SelectedChoice {
            item_id: raw_item.item_id.clone(),
            layer_idx: raw_item.layer_idx,
            role: raw_item.role.clone(),
            option_id: raw_opt.option_id.clone(),
            format_id: raw_opt.format_id.clone(),
            bits_x100: raw_opt.bits_x100,
            index_bits: raw_opt.index_bits,
            bytes_by_domain: raw_opt.bytes_by_domain.clone(),
            distortion_loss: raw_opt.distortion_loss,
            decode_latency_us: raw_opt.decode_latency_us,
        });
    }

    for summary in layer_bpw_histogram.values_mut() {
        summary.avg_index_bpw =
            (summary.total_index_bits as f64) / (summary.total_scalars.max(1) as f64);
    }

    if let Some(bc) = constraints.bit_ceiling
        && !bc.is_satisfied(total_index_bits)?
    {
        return Err(CoreError::quant(
            QuantErrorCode::BudgetInfeasible,
            "plan.select.v1",
            format!(
                "selected plan total_index_bits {total_index_bits} violated bit ceiling {}/{}",
                bc.numerator, bc.denominator
            ),
        ));
    }

    let mut verify_ledger =
        MemoryTimelineLedger::from_allocations(constraints.fixed_allocations.clone())?;
    for (d, dom_name) in domain_names.iter().enumerate() {
        if var_bytes_by_domain[d] > 0 {
            verify_ledger.add_allocation(MemoryAllocation {
                allocation_id: format!("__plan_select_variable_resident__:{dom_name}"),
                domain: MemoryDomainId::new(dom_name.clone()),
                bytes: var_bytes_by_domain[d],
                phases: ExecutionPhase::ALL.to_vec(),
                shared_uma_physical_id: None,
                role: "plan_selected_variable_weights".to_string(),
            })?;
        }
    }
    let verify_report = verify_ledger.enforce(&constraints.ceilings)?;

    let mut peak_bytes_by_domain = BTreeMap::new();
    let mut peak_required_bytes_by_domain = BTreeMap::new();
    for (dom_id, peak) in &verify_report.domain_peaks {
        peak_bytes_by_domain.insert(dom_id.0.clone(), peak.peak_live_bytes);
        peak_required_bytes_by_domain.insert(dom_id.0.clone(), peak.peak_required_bytes);
    }

    let plan_selection_digest = compute_plan_digest(constraints, &choices)?;
    Ok(SelectedPlan {
        op_id: OpId::PlanSelectV1,
        algorithm,
        plan_selection_digest,
        choices,
        total_distortion_loss,
        total_decode_latency_us,
        total_index_bits,
        total_scalars,
        peak_bytes_by_domain,
        peak_required_bytes_by_domain,
        layer_bpw_histogram,
        required_context_tokens: constraints.required_context_tokens,
        required_concurrency: constraints.required_concurrency,
        required_router_top_k: constraints.required_router_top_k,
        iterations_run,
    })
}

fn record_layer_histogram(
    hist: &mut BTreeMap<u32, LayerBitrateSummary>,
    item: &DecisionItem,
    opt: &CandidateOption,
) -> CoreResult<()> {
    let entry = hist
        .entry(item.layer_idx)
        .or_insert_with(|| LayerBitrateSummary {
            layer_idx: item.layer_idx,
            item_count: 0,
            total_scalars: 0,
            total_index_bits: 0,
            avg_index_bpw: 0.0,
            total_bytes_by_domain: BTreeMap::new(),
            bits_x100_histogram: BTreeMap::new(),
        });
    entry.item_count += 1;
    entry.total_scalars = checked_add_u64(
        entry.total_scalars,
        item.scalar_count,
        "layer total_scalars overflow",
    )?;
    entry.total_index_bits = checked_add_u128(
        entry.total_index_bits,
        opt.index_bits,
        "layer total_index_bits overflow",
    )?;
    *entry.bits_x100_histogram.entry(opt.bits_x100).or_insert(0) += 1;
    for (dom_name, &bytes) in &opt.bytes_by_domain {
        let slot = entry
            .total_bytes_by_domain
            .entry(dom_name.clone())
            .or_insert(0);
        *slot = checked_add_u64(*slot, bytes, "layer domain bytes overflow")?;
    }
    Ok(())
}

fn compute_plan_digest(
    constraints: &PlanConstraints,
    choices: &[SelectedChoice],
) -> CoreResult<Digest> {
    let mut enc = CanonicalEncoder::new();
    enc.write_str(OpId::PlanSelectV1.as_str());
    enc.write_u64(constraints.required_context_tokens);
    enc.write_u32(constraints.required_concurrency);
    enc.write_u32(constraints.required_router_top_k);
    match constraints.bit_ceiling {
        None => enc.write_u8(0),
        Some(bc) => {
            enc.write_u8(1);
            write_u128(&mut enc, bc.numerator);
            write_u128(&mut enc, bc.denominator);
            write_u128(&mut enc, bc.total_scalars);
        }
    }
    let mut sorted_ceilings = constraints.ceilings.clone();
    sorted_ceilings.sort_by(|a, b| a.domain.cmp(&b.domain));
    enc.write_u64(sorted_ceilings.len() as u64);
    for c in &sorted_ceilings {
        enc.write_str(c.domain.as_str());
        enc.write_u64(c.ceiling_bytes);
        enc.write_u64(c.reserve_bytes);
    }
    enc.write_u64(choices.len() as u64);
    for ch in choices {
        enc.write_str(&ch.item_id);
        enc.write_u32(ch.layer_idx);
        enc.write_str(&ch.role);
        enc.write_str(&ch.option_id);
        enc.write_str(&ch.format_id);
        enc.write_u32(ch.bits_x100);
        write_u128(&mut enc, ch.index_bits);
        enc.write_u64(ch.bytes_by_domain.len() as u64);
        for (dom, &bytes) in &ch.bytes_by_domain {
            enc.write_str(dom);
            enc.write_u64(bytes);
        }
        enc.write_finite_f64(ch.distortion_loss)?;
        enc.write_u64(ch.decode_latency_us);
    }
    Ok(enc.finish_domain(PLAN_SELECT_DOMAIN))
}

fn checked_add_u64(lhs: u64, rhs: u64, msg: &str) -> CoreResult<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| CoreError::quant(QuantErrorCode::BlockGeometry, "plan.select.v1", msg))
}

fn checked_add_u128(lhs: u128, rhs: u128, msg: &str) -> CoreResult<u128> {
    lhs.checked_add(rhs)
        .ok_or_else(|| CoreError::quant(QuantErrorCode::BlockGeometry, "plan.select.v1", msg))
}

fn write_u128(enc: &mut CanonicalEncoder, value: u128) {
    enc.write_u64(value as u64);
    enc.write_u64((value >> 64) as u64);
}
