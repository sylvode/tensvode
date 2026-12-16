//! Large-scale deterministic Multi-Choice Knapsack (MCKP) solver (`Q24`, `Q76`, `DS.6`).
//!
//! Combines normalized Lagrangian multiplier bisection / dual ascent, feasibility repair,
//! and delegates post-dual refinement to [`crate::mckp_refine`].

use std::cmp::Ordering;
use tensvode_quant_core::{CancelToken, CoreResult};

use crate::exact_bnb::{NormalizedItem, NormalizedOption, min_loss_baseline_violation};
use crate::mckp_refine::{greedy_marginal_upgrade, run_2opt_swap_pass};

/// Outcome of the large-scale MCKP solver (`items.len() > 32`).
///
/// Never claims `ProvenInfeasible` upon search exhaustion; proven lower-bound infeasibility
/// is established upstream before invoking the large-scale solver.
#[derive(Clone, Debug)]
pub(crate) enum MckpOutcome {
    Feasible {
        chosen_opt_indices: Vec<usize>,
        iterations_run: u32,
    },
    SearchExhausted {
        best_violation_bytes: u64,
        iterations_run: u32,
    },
}

#[derive(Clone, Copy, Debug)]
enum ResourceKind {
    Domain(usize),
    IndexBits,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveResource {
    kind: ResourceKind,
    pub(crate) budget: u128,
    pub(crate) scale: f64,
}

impl ActiveResource {
    pub(crate) fn cost_of(self, opt: &NormalizedOption) -> u128 {
        match self.kind {
            ResourceKind::Domain(d) => u128::from(opt.domain_bytes[d]),
            ResourceKind::IndexBits => opt.index_bits,
        }
    }

    fn violation_bytes(self, used: u128) -> u128 {
        if used <= self.budget {
            return 0;
        }
        let diff = used - self.budget;
        match self.kind {
            ResourceKind::Domain(_) => diff,
            ResourceKind::IndexBits => diff.div_ceil(8),
        }
    }
}

const MAX_DUAL_ITERS: u32 = 64;
const MAX_SWAP_PASSES: u32 = 32;

/// Solves large-scale MCKP instances (`items.len() > 32`, up to 46,080+ DS V4.1 projections).
pub(crate) fn solve_large_mckp(
    items: &[NormalizedItem],
    domain_budgets: &[u64],
    max_index_bits: Option<u128>,
    max_iterations: u32,
    cancel: &CancelToken,
) -> CoreResult<MckpOutcome> {
    cancel.check("plan.select.v1")?;

    if max_iterations == 0 {
        let best_violation_bytes =
            min_loss_baseline_violation(items, domain_budgets, max_index_bits)?;
        return Ok(MckpOutcome::SearchExhausted {
            best_violation_bytes,
            iterations_run: 0,
        });
    }

    let resources = collect_active_resources(items, domain_budgets, max_index_bits);
    if resources.is_empty() {
        let chosen = eval_lagrangian(items, &resources, &[]);
        return Ok(MckpOutcome::Feasible {
            chosen_opt_indices: chosen,
            iterations_run: 1,
        });
    }

    let mut iterations_run = 1_u32;
    let zero_lambda = vec![0.0_f64; resources.len()];
    let unconstrained = eval_lagrangian(items, &resources, &zero_lambda);
    let unc_used = compute_usage(items, &resources, &unconstrained);
    if is_feasible(&resources, &unc_used) {
        return Ok(MckpOutcome::Feasible {
            chosen_opt_indices: unconstrained,
            iterations_run,
        });
    }

    let mut best_violation_bytes = max_violation_bytes(&resources, &unc_used);
    let mut best_feasible: Option<(Vec<usize>, Vec<u128>, f64)> = None;
    let mut best_infeasible: (Vec<usize>, Vec<u128>, u64) =
        (unconstrained, unc_used, best_violation_bytes);
    let mut final_lambda = vec![1.0_f64; resources.len()];
    let dual_iters = max_iterations.saturating_sub(1).min(MAX_DUAL_ITERS);

    if resources.len() == 1 {
        run_1d_bisection(
            items,
            &resources,
            dual_iters,
            cancel,
            &mut iterations_run,
            &mut best_violation_bytes,
            &mut best_feasible,
            &mut final_lambda,
        )?;
    } else {
        run_multi_dual_ascent(
            items,
            &resources,
            dual_iters,
            cancel,
            &mut iterations_run,
            &mut best_violation_bytes,
            &mut best_feasible,
            &mut best_infeasible,
            &mut final_lambda,
        )?;
    }

    if best_feasible.is_none()
        && let Some((repaired, rep_used)) =
            try_feasibility_repair(items, &resources, &best_infeasible.0, cancel)?
    {
        let loss = total_loss(items, &repaired);
        best_feasible = Some((repaired, rep_used, loss));
    }

    let Some((mut chosen, mut used, _)) = best_feasible else {
        return Ok(MckpOutcome::SearchExhausted {
            best_violation_bytes,
            iterations_run,
        });
    };

    let weights: Vec<f64> = final_lambda.iter().map(|&l| l.max(1.0)).collect();
    greedy_marginal_upgrade(items, &resources, &weights, &mut chosen, &mut used, cancel)?;

    let swap_budget = max_iterations
        .saturating_sub(iterations_run)
        .min(MAX_SWAP_PASSES);
    for _ in 0..swap_budget {
        cancel.check("plan.select.v1")?;
        if !run_2opt_swap_pass(items, &resources, &weights, &mut chosen, &mut used) {
            break;
        }
        iterations_run = iterations_run.saturating_add(1);
        greedy_marginal_upgrade(items, &resources, &weights, &mut chosen, &mut used, cancel)?;
    }

    Ok(MckpOutcome::Feasible {
        chosen_opt_indices: chosen,
        iterations_run,
    })
}

fn collect_active_resources(
    items: &[NormalizedItem],
    domain_budgets: &[u64],
    max_index_bits: Option<u128>,
) -> Vec<ActiveResource> {
    let mut resources = Vec::new();
    for (d, &budget) in domain_budgets.iter().enumerate() {
        let max_sum: u128 = items
            .iter()
            .map(|it| {
                it.options
                    .iter()
                    .map(|o| u128::from(o.domain_bytes[d]))
                    .max()
                    .unwrap_or(0)
            })
            .fold(0_u128, u128::saturating_add);
        if max_sum > u128::from(budget) {
            let b = u128::from(budget);
            resources.push(ActiveResource {
                kind: ResourceKind::Domain(d),
                budget: b,
                scale: (b.max(1)) as f64,
            });
        }
    }
    if let Some(bit_limit) = max_index_bits {
        let max_sum: u128 = items
            .iter()
            .map(|it| it.options.iter().map(|o| o.index_bits).max().unwrap_or(0))
            .fold(0_u128, u128::saturating_add);
        if max_sum > bit_limit {
            resources.push(ActiveResource {
                kind: ResourceKind::IndexBits,
                budget: bit_limit,
                scale: (bit_limit.max(1)) as f64,
            });
        }
    }
    resources
}

#[allow(clippy::too_many_arguments)]
fn run_1d_bisection(
    items: &[NormalizedItem],
    resources: &[ActiveResource],
    dual_iters: u32,
    cancel: &CancelToken,
    iterations_run: &mut u32,
    best_violation_bytes: &mut u64,
    best_feasible: &mut Option<(Vec<usize>, Vec<u128>, f64)>,
    final_lambda: &mut [f64],
) -> CoreResult<()> {
    let res = resources[0];
    let mut max_slope = 0.0_f64;
    for item in items {
        let min_cost = item
            .options
            .iter()
            .map(|o| res.cost_of(o))
            .min()
            .unwrap_or(0);
        let min_loss = item
            .options
            .iter()
            .map(|o| o.distortion_loss)
            .fold(f64::INFINITY, f64::min);
        let max_loss = item
            .options
            .iter()
            .map(|o| o.distortion_loss)
            .fold(f64::NEG_INFINITY, f64::max);
        let loss_diff = if min_loss.is_finite() && max_loss.is_finite() {
            max_loss - min_loss
        } else {
            0.0
        };
        let min_pos_dc = item
            .options
            .iter()
            .map(|o| res.cost_of(o).saturating_sub(min_cost))
            .filter(|&dc| dc > 0)
            .min();
        if let Some(dc) = min_pos_dc
            && loss_diff > 0.0
        {
            let norm_dc = (dc as f64) / res.scale;
            if norm_dc > 0.0 {
                let slope = loss_diff / norm_dc;
                if slope.is_finite() && slope > max_slope {
                    max_slope = slope;
                }
            }
        }
    }

    let mut lo = 0.0_f64;
    let mut hi = (max_slope * 1.25).max(1.0);
    let mut bracketed = false;
    for _ in 0..48 {
        cancel.check("plan.select.v1")?;
        let x = eval_lagrangian(items, resources, &[hi]);
        let used = compute_usage(items, resources, &x);
        if is_feasible(resources, &used) {
            let loss = total_loss(items, &x);
            update_best_feasible(best_feasible, x, used, loss);
            final_lambda[0] = hi;
            bracketed = true;
            break;
        }
        *best_violation_bytes = (*best_violation_bytes).min(max_violation_bytes(resources, &used));
        hi *= 2.0;
        if !hi.is_finite() {
            break;
        }
    }

    if !bracketed {
        let min_cost_choice = min_normalized_cost_assignment(items, resources);
        let used = compute_usage(items, resources, &min_cost_choice);
        if is_feasible(resources, &used) {
            let loss = total_loss(items, &min_cost_choice);
            update_best_feasible(best_feasible, min_cost_choice, used, loss);
        }
        return Ok(());
    }

    for _ in 0..dual_iters {
        cancel.check("plan.select.v1")?;
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= 1e-12 * hi.max(1.0) {
            break;
        }
        *iterations_run = iterations_run.saturating_add(1);
        let x = eval_lagrangian(items, resources, &[mid]);
        let used = compute_usage(items, resources, &x);
        if is_feasible(resources, &used) {
            hi = mid;
            final_lambda[0] = mid;
            let loss = total_loss(items, &x);
            update_best_feasible(best_feasible, x, used, loss);
        } else {
            lo = mid;
            *best_violation_bytes =
                (*best_violation_bytes).min(max_violation_bytes(resources, &used));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_multi_dual_ascent(
    items: &[NormalizedItem],
    resources: &[ActiveResource],
    dual_iters: u32,
    cancel: &CancelToken,
    iterations_run: &mut u32,
    best_violation_bytes: &mut u64,
    best_feasible: &mut Option<(Vec<usize>, Vec<u128>, f64)>,
    best_infeasible: &mut (Vec<usize>, Vec<u128>, u64),
    final_lambda: &mut [f64],
) -> CoreResult<()> {
    let seed = min_normalized_cost_assignment(items, resources);
    let seed_used = compute_usage(items, resources, &seed);
    if is_feasible(resources, &seed_used) {
        let loss = total_loss(items, &seed);
        update_best_feasible(best_feasible, seed, seed_used, loss);
    } else {
        let viol = max_violation_bytes(resources, &seed_used);
        if viol < *best_violation_bytes {
            *best_violation_bytes = viol;
            *best_infeasible = (seed, seed_used, viol);
        }
    }

    let loss_scale: f64 = items
        .iter()
        .map(|item| {
            let min_l = item
                .options
                .iter()
                .map(|o| o.distortion_loss)
                .fold(f64::INFINITY, f64::min);
            let max_l = item
                .options
                .iter()
                .map(|o| o.distortion_loss)
                .fold(f64::NEG_INFINITY, f64::max);
            if min_l.is_finite() && max_l.is_finite() {
                (max_l - min_l).max(0.0)
            } else {
                0.0
            }
        })
        .sum::<f64>()
        .max(1.0);

    let mut lambda = vec![0.0_f64; resources.len()];
    for iter in 0..dual_iters {
        cancel.check("plan.select.v1")?;
        *iterations_run = iterations_run.saturating_add(1);

        let x = eval_lagrangian(items, resources, &lambda);
        let used = compute_usage(items, resources, &x);
        if is_feasible(resources, &used) {
            let loss = total_loss(items, &x);
            if best_feasible
                .as_ref()
                .is_none_or(|(_, _, prev)| loss < *prev)
            {
                final_lambda.copy_from_slice(&lambda);
            }
            update_best_feasible(best_feasible, x, used, loss);
            for l in &mut lambda {
                *l *= 0.85;
            }
        } else {
            let viol = max_violation_bytes(resources, &used);
            if viol < *best_violation_bytes {
                *best_violation_bytes = viol;
                *best_infeasible = (x, used.clone(), viol);
            }
            let step = (loss_scale * 2.0) / (f64::from(iter) + 1.0).sqrt();
            for (k, res) in resources.iter().enumerate() {
                if used[k] > res.budget {
                    let rel = ((used[k] - res.budget) as f64) / res.scale;
                    let mut next_l = lambda[k] + step * rel.max(0.05);
                    if iter > dual_iters / 2 && best_feasible.is_none() {
                        next_l = next_l.max(lambda[k] * 1.5 + 1.0);
                    }
                    lambda[k] = next_l.min(1e18);
                } else {
                    lambda[k] *= 0.92;
                }
            }
        }
    }
    Ok(())
}

fn eval_lagrangian(
    items: &[NormalizedItem],
    resources: &[ActiveResource],
    lambda: &[f64],
) -> Vec<usize> {
    let mut chosen = Vec::with_capacity(items.len());
    for item in items {
        let mut best_oi = 0_usize;
        let mut best_score = f64::INFINITY;
        for (oi, opt) in item.options.iter().enumerate() {
            let mut score = opt.distortion_loss;
            for (k, res) in resources.iter().enumerate() {
                let l = lambda.get(k).copied().unwrap_or(0.0);
                if l > 0.0 {
                    score += l * ((res.cost_of(opt) as f64) / res.scale);
                }
            }
            let better = oi == 0
                || score
                    .total_cmp(&best_score)
                    .then_with(|| {
                        opt.distortion_loss
                            .total_cmp(&item.options[best_oi].distortion_loss)
                    })
                    .then_with(|| {
                        opt.decode_latency_us
                            .cmp(&item.options[best_oi].decode_latency_us)
                    })
                    .then_with(|| opt.index_bits.cmp(&item.options[best_oi].index_bits))
                    .then_with(|| opt.total_bytes.cmp(&item.options[best_oi].total_bytes))
                    .then_with(|| opt.option_id.cmp(&item.options[best_oi].option_id))
                    == Ordering::Less;
            if better {
                best_oi = oi;
                best_score = score;
            }
        }
        chosen.push(best_oi);
    }
    chosen
}

fn min_normalized_cost_assignment(
    items: &[NormalizedItem],
    resources: &[ActiveResource],
) -> Vec<usize> {
    let mut chosen = Vec::with_capacity(items.len());
    for item in items {
        let mut best_oi = 0_usize;
        let mut best_cost = f64::INFINITY;
        for (oi, opt) in item.options.iter().enumerate() {
            let norm_cost: f64 = resources
                .iter()
                .map(|r| (r.cost_of(opt) as f64) / r.scale)
                .sum();
            let better = oi == 0
                || norm_cost
                    .total_cmp(&best_cost)
                    .then_with(|| {
                        opt.distortion_loss
                            .total_cmp(&item.options[best_oi].distortion_loss)
                    })
                    .then_with(|| opt.option_id.cmp(&item.options[best_oi].option_id))
                    == Ordering::Less;
            if better {
                best_oi = oi;
                best_cost = norm_cost;
            }
        }
        chosen.push(best_oi);
    }
    chosen
}

fn try_feasibility_repair(
    items: &[NormalizedItem],
    resources: &[ActiveResource],
    start: &[usize],
    cancel: &CancelToken,
) -> CoreResult<Option<(Vec<usize>, Vec<u128>)>> {
    let mut chosen = start.to_vec();
    let mut used = compute_usage(items, resources, &chosen);
    for _ in 0..items.len().min(4096) {
        cancel.check("plan.select.v1")?;
        if is_feasible(resources, &used) {
            return Ok(Some((chosen, used)));
        }
        let cur_excess: f64 = resources
            .iter()
            .enumerate()
            .map(|(k, r)| (used[k].saturating_sub(r.budget) as f64) / r.scale)
            .sum();
        let mut best_move: Option<(usize, usize, f64, f64)> = None;
        for (i, item) in items.iter().enumerate() {
            let cur_oi = chosen[i];
            let cur_opt = &item.options[cur_oi];
            for (oi, opt) in item.options.iter().enumerate() {
                if oi == cur_oi {
                    continue;
                }
                let new_excess: f64 = resources
                    .iter()
                    .enumerate()
                    .map(|(k, r)| {
                        let next_u = used[k]
                            .saturating_sub(r.cost_of(cur_opt))
                            .saturating_add(r.cost_of(opt));
                        (next_u.saturating_sub(r.budget) as f64) / r.scale
                    })
                    .sum();
                let reduction = cur_excess - new_excess;
                if reduction <= 1e-15 {
                    continue;
                }
                let ratio = reduction / (opt.distortion_loss - cur_opt.distortion_loss).max(1e-12);
                let better = match best_move {
                    None => true,
                    Some((bi, bo, br, bred)) => {
                        ratio
                            .total_cmp(&br)
                            .then_with(|| reduction.total_cmp(&bred))
                            .then_with(|| bi.cmp(&i))
                            .then_with(|| bo.cmp(&oi))
                            == Ordering::Greater
                    }
                };
                if better {
                    best_move = Some((i, oi, ratio, reduction));
                }
            }
        }
        let Some((i, next_oi, _, _)) = best_move else {
            break;
        };
        let prev_opt = &items[i].options[chosen[i]];
        let next_opt = &items[i].options[next_oi];
        for (k, r) in resources.iter().enumerate() {
            used[k] = used[k]
                .saturating_sub(r.cost_of(prev_opt))
                .saturating_add(r.cost_of(next_opt));
        }
        chosen[i] = next_oi;
    }
    Ok(is_feasible(resources, &used).then_some((chosen, used)))
}

fn compute_usage(
    items: &[NormalizedItem],
    resources: &[ActiveResource],
    chosen: &[usize],
) -> Vec<u128> {
    let mut used = vec![0_u128; resources.len()];
    for (i, &oi) in chosen.iter().enumerate() {
        let opt = &items[i].options[oi];
        for (k, res) in resources.iter().enumerate() {
            used[k] = used[k].saturating_add(res.cost_of(opt));
        }
    }
    used
}

fn is_feasible(resources: &[ActiveResource], used: &[u128]) -> bool {
    resources
        .iter()
        .zip(used.iter())
        .all(|(r, &u)| u <= r.budget)
}

fn max_violation_bytes(resources: &[ActiveResource], used: &[u128]) -> u64 {
    let max_v = resources
        .iter()
        .zip(used.iter())
        .map(|(r, &u)| r.violation_bytes(u))
        .max()
        .unwrap_or(0);
    u64::try_from(max_v).unwrap_or(u64::MAX)
}

fn total_loss(items: &[NormalizedItem], chosen: &[usize]) -> f64 {
    chosen
        .iter()
        .enumerate()
        .map(|(i, &oi)| items[i].options[oi].distortion_loss)
        .sum()
}

fn update_best_feasible(
    best: &mut Option<(Vec<usize>, Vec<u128>, f64)>,
    chosen: Vec<usize>,
    used: Vec<u128>,
    loss: f64,
) {
    if best
        .as_ref()
        .is_none_or(|(_, _, prev)| loss.total_cmp(prev) == Ordering::Less)
    {
        *best = Some((chosen, used, loss));
    }
}
