//! Exact mixed-precision integer solver (`items.len() <= 32`) via lossless Pareto DP
//! and multi-constraint Branch-and-Bound (`Q24`, §8.2).

use std::cmp::Ordering;
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};

use crate::exact_dp::try_pareto_dp_single_resource;

/// Canonical normalized candidate option shared between exact and large-scale solvers.
#[derive(Clone, Debug)]
pub(crate) struct NormalizedOption {
    pub orig_opt_idx: usize,
    pub option_id: String,
    pub index_bits: u128,
    pub domain_bytes: Vec<u64>,
    pub total_bytes: u128,
    pub distortion_loss: f64,
    pub decode_latency_us: u64,
}

/// Canonical normalized decision item (sorted by `item_id`).
#[derive(Clone, Debug)]
pub(crate) struct NormalizedItem {
    pub orig_item_idx: usize,
    pub item_id: String,
    pub options: Vec<NormalizedOption>,
}

/// Outcome of the exact small-scale solver (`items.len() <= 32`).
#[derive(Clone, Debug)]
pub(crate) enum ExactOutcome {
    Feasible {
        chosen_opt_indices: Vec<usize>,
        iterations_run: u32,
    },
    ProvenInfeasible {
        min_violation_bytes: u64,
    },
    SearchExhausted {
        best_violation_bytes: u64,
        iterations_run: u32,
    },
}

const LOSS_PRUNE_EPS: f64 = 1e-11;

/// Solves small instances (`items.len() <= 32`) to provable optimality using Pareto-frontier DP
/// (single active resource) or multi-constraint Branch-and-Bound (multi-domain / byte+bit).
pub(crate) fn solve_exact_dp_bnb(
    items: &[NormalizedItem],
    domain_budgets: &[u64],
    max_index_bits: Option<u128>,
    max_iterations: u32,
    cancel: &CancelToken,
) -> CoreResult<ExactOutcome> {
    cancel.check("plan.select.v1")?;

    if items.is_empty() {
        return Ok(ExactOutcome::Feasible {
            chosen_opt_indices: Vec::new(),
            iterations_run: 0,
        });
    }

    if max_iterations == 0 {
        let best_violation_bytes =
            min_loss_baseline_violation(items, domain_budgets, max_index_bits)?;
        return Ok(ExactOutcome::SearchExhausted {
            best_violation_bytes,
            iterations_run: 0,
        });
    }

    let mut active_domains = Vec::new();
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
            active_domains.push(d);
        }
    }

    let bit_active = match max_index_bits {
        Some(limit) => {
            let max_sum: u128 = items
                .iter()
                .map(|it| it.options.iter().map(|o| o.index_bits).max().unwrap_or(0))
                .fold(0_u128, u128::saturating_add);
            max_sum > limit
        }
        None => false,
    };

    if active_domains.is_empty() && !bit_active {
        let mut chosen = Vec::with_capacity(items.len());
        for item in items {
            chosen.push(best_unconstrained_opt_idx(&item.options)?);
        }
        return Ok(ExactOutcome::Feasible {
            chosen_opt_indices: chosen,
            iterations_run: 1,
        });
    }

    let pruned: Vec<Vec<usize>> = items
        .iter()
        .map(|item| prune_dominated_options(&item.options, &active_domains))
        .collect();
    let node_limit = u64::from(max_iterations).saturating_mul(4096);

    if active_domains.len() + usize::from(bit_active) == 1 {
        let single_domain = active_domains.first().copied();
        if let Some(outcome) = try_pareto_dp_single_resource(
            items,
            &pruned,
            single_domain,
            domain_budgets,
            max_index_bits,
            node_limit,
            cancel,
        )? {
            return Ok(outcome);
        }
    }

    run_branch_and_bound(
        items,
        &pruned,
        &active_domains,
        domain_budgets,
        if bit_active { max_index_bits } else { None },
        node_limit,
        max_iterations,
        cancel,
    )
}

/// Computes the byte/bit violation of the unconstrained minimum-loss choice tuple.
pub(crate) fn min_loss_baseline_violation(
    items: &[NormalizedItem],
    domain_budgets: &[u64],
    max_index_bits: Option<u128>,
) -> CoreResult<u64> {
    let mut used_domains = vec![0_u128; domain_budgets.len()];
    let mut used_bits = 0_u128;
    for item in items {
        let idx = best_unconstrained_opt_idx(&item.options)?;
        let opt = &item.options[idx];
        for (d, &b) in opt.domain_bytes.iter().enumerate() {
            used_domains[d] = used_domains[d].saturating_add(u128::from(b));
        }
        used_bits = used_bits.saturating_add(opt.index_bits);
    }
    let mut max_viol = 0_u128;
    for (&used, &budget) in used_domains.iter().zip(domain_budgets.iter()) {
        let b = u128::from(budget);
        if used > b {
            max_viol = max_viol.max(used - b);
        }
    }
    if let Some(bit_limit) = max_index_bits
        && used_bits > bit_limit
    {
        max_viol = max_viol.max((used_bits - bit_limit).div_ceil(8));
    }
    Ok(u64::try_from(max_viol).unwrap_or(u64::MAX))
}

fn best_unconstrained_opt_idx(options: &[NormalizedOption]) -> CoreResult<usize> {
    let first = options.first().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "exact_bnb::best_unconstrained_opt_idx",
            "item has zero candidate options",
        )
    })?;
    let mut best_idx = 0_usize;
    let mut best = first;
    for (idx, opt) in options.iter().enumerate().skip(1) {
        if cmp_single_option(opt, best) == Ordering::Less {
            best_idx = idx;
            best = opt;
        }
    }
    Ok(best_idx)
}

fn cmp_single_option(a: &NormalizedOption, b: &NormalizedOption) -> Ordering {
    a.distortion_loss
        .total_cmp(&b.distortion_loss)
        .then_with(|| a.decode_latency_us.cmp(&b.decode_latency_us))
        .then_with(|| a.index_bits.cmp(&b.index_bits))
        .then_with(|| a.total_bytes.cmp(&b.total_bytes))
        .then_with(|| a.option_id.cmp(&b.option_id))
}

fn prune_dominated_options(options: &[NormalizedOption], active_domains: &[usize]) -> Vec<usize> {
    let mut kept = Vec::with_capacity(options.len());
    for (i, cand) in options.iter().enumerate() {
        let mut dominated = false;
        for (j, other) in options.iter().enumerate() {
            if i == j {
                continue;
            }
            let obj_le = other.distortion_loss <= cand.distortion_loss
                && other.decode_latency_us <= cand.decode_latency_us
                && other.index_bits <= cand.index_bits
                && other.total_bytes <= cand.total_bytes;
            if !obj_le
                || !active_domains
                    .iter()
                    .all(|&d| other.domain_bytes[d] <= cand.domain_bytes[d])
            {
                continue;
            }
            let strictly_better = other.distortion_loss < cand.distortion_loss
                || other.decode_latency_us < cand.decode_latency_us
                || other.index_bits < cand.index_bits
                || other.total_bytes < cand.total_bytes
                || active_domains
                    .iter()
                    .any(|&d| other.domain_bytes[d] < cand.domain_bytes[d])
                || other.option_id < cand.option_id;
            if strictly_better {
                dominated = true;
                break;
            }
        }
        if !dominated {
            kept.push(i);
        }
    }
    kept.sort_by(|&a, &b| cmp_single_option(&options[a], &options[b]));
    kept
}

struct BnbIncumbent {
    loss: f64,
    latency: u64,
    bits: u128,
    total_bytes: u128,
    chosen_canonical: Vec<usize>,
}

struct BnbState<'a> {
    items: &'a [NormalizedItem],
    pruned: &'a [Vec<usize>],
    dfs_order: Vec<usize>,
    active_domains: &'a [usize],
    active_budgets: Vec<u128>,
    max_bits: Option<u128>,
    suffix_min_bytes: Vec<Vec<u128>>,
    suffix_min_bits: Vec<u128>,
    suffix_min_loss: Vec<f64>,
    cur_choices: Vec<usize>,
    cur_bytes: Vec<u128>,
    best: Option<BnbIncumbent>,
    nodes_visited: u64,
    node_limit: u64,
    exhausted: bool,
    best_violation_bytes: u64,
    cancel: &'a CancelToken,
}

#[allow(clippy::too_many_arguments)]
fn run_branch_and_bound(
    items: &[NormalizedItem],
    pruned: &[Vec<usize>],
    active_domains: &[usize],
    domain_budgets: &[u64],
    max_bits: Option<u128>,
    node_limit: u64,
    max_iterations: u32,
    cancel: &CancelToken,
) -> CoreResult<ExactOutcome> {
    let n = items.len();
    let mut dfs_order: Vec<usize> = (0..n).collect();
    dfs_order.sort_by(|&a, &b| {
        item_loss_spread(&items[b], &pruned[b])
            .total_cmp(&item_loss_spread(&items[a], &pruned[a]))
            .then_with(|| pruned[b].len().cmp(&pruned[a].len()))
            .then_with(|| items[a].item_id.cmp(&items[b].item_id))
    });

    let k_dom = active_domains.len();
    let active_budgets: Vec<u128> = active_domains
        .iter()
        .map(|&d| u128::from(domain_budgets[d]))
        .collect();

    let mut suffix_min_bytes = vec![vec![0_u128; k_dom]; n + 1];
    let mut suffix_min_bits = vec![0_u128; n + 1];
    let mut suffix_min_loss = vec![0.0_f64; n + 1];

    for depth in (0..n).rev() {
        let item_idx = dfs_order[depth];
        let item = &items[item_idx];
        let opts = &pruned[item_idx];
        for (slot, &d) in active_domains.iter().enumerate() {
            let min_b = opts
                .iter()
                .map(|&oi| u128::from(item.options[oi].domain_bytes[d]))
                .min()
                .unwrap_or(0);
            suffix_min_bytes[depth][slot] = suffix_min_bytes[depth + 1][slot].saturating_add(min_b);
        }
        let min_bits = opts
            .iter()
            .map(|&oi| item.options[oi].index_bits)
            .min()
            .unwrap_or(0);
        suffix_min_bits[depth] = suffix_min_bits[depth + 1].saturating_add(min_bits);
        let min_loss = opts
            .iter()
            .map(|&oi| item.options[oi].distortion_loss)
            .fold(f64::INFINITY, f64::min);
        suffix_min_loss[depth] = suffix_min_loss[depth + 1] + min_loss;
    }

    let baseline_viol = min_loss_baseline_violation(items, domain_budgets, max_bits)?;
    let mut state = BnbState {
        items,
        pruned,
        dfs_order,
        active_domains,
        active_budgets,
        max_bits,
        suffix_min_bytes,
        suffix_min_bits,
        suffix_min_loss,
        cur_choices: vec![0; n],
        cur_bytes: vec![0; k_dom],
        best: None,
        nodes_visited: 0,
        node_limit,
        exhausted: false,
        best_violation_bytes: baseline_viol,
        cancel,
    };

    dfs_search(&mut state, 0, 0, 0.0)?;

    let iters = u32::try_from(state.nodes_visited.min(u64::from(max_iterations.max(1))))
        .unwrap_or(max_iterations);
    if state.exhausted {
        // Never claim `ExactDpOrBranchAndBound` optimality when `node_limit` truncated the search
        // tree before proving optimality, even if a non-optimal feasible incumbent was found (A2-H6).
        Ok(ExactOutcome::SearchExhausted {
            best_violation_bytes: if state.best.is_some() {
                0
            } else {
                state.best_violation_bytes
            },
            iterations_run: iters,
        })
    } else if let Some(inc) = state.best {
        Ok(ExactOutcome::Feasible {
            chosen_opt_indices: inc.chosen_canonical,
            iterations_run: iters.max(1),
        })
    } else {
        Ok(ExactOutcome::ProvenInfeasible {
            min_violation_bytes: state.best_violation_bytes,
        })
    }
}

fn dfs_search(
    state: &mut BnbState<'_>,
    depth: usize,
    cur_bits: u128,
    cur_loss: f64,
) -> CoreResult<()> {
    if state.nodes_visited >= state.node_limit {
        state.exhausted = true;
        return Ok(());
    }
    state.nodes_visited = state.nodes_visited.saturating_add(1);
    if (state.nodes_visited & 0x3FF) == 0 {
        state.cancel.check("plan.select.v1")?;
    }

    if depth == state.items.len() {
        let mut canon_loss = 0.0_f64;
        let mut canon_latency = 0_u64;
        let mut canon_bits = 0_u128;
        let mut canon_bytes = 0_u128;
        for (i, &oi) in state.cur_choices.iter().enumerate() {
            let opt = &state.items[i].options[oi];
            canon_loss += opt.distortion_loss;
            canon_latency = canon_latency.saturating_add(opt.decode_latency_us);
            canon_bits = canon_bits.saturating_add(opt.index_bits);
            canon_bytes = canon_bytes.saturating_add(opt.total_bytes);
        }
        let is_better = match &state.best {
            None => true,
            Some(prev) => {
                canon_loss
                    .total_cmp(&prev.loss)
                    .then_with(|| canon_latency.cmp(&prev.latency))
                    .then_with(|| canon_bits.cmp(&prev.bits))
                    .then_with(|| canon_bytes.cmp(&prev.total_bytes))
                    .then_with(|| {
                        cmp_choice_option_ids(
                            state.items,
                            &state.cur_choices,
                            &prev.chosen_canonical,
                        )
                    })
                    == Ordering::Less
            }
        };
        if is_better {
            state.best = Some(BnbIncumbent {
                loss: canon_loss,
                latency: canon_latency,
                bits: canon_bits,
                total_bytes: canon_bytes,
                chosen_canonical: state.cur_choices.clone(),
            });
        }
        return Ok(());
    }

    let item_idx = state.dfs_order[depth];
    let opt_count = state.pruned[item_idx].len();
    for pos in 0..opt_count {
        let oi = state.pruned[item_idx][pos];
        let opt = &state.items[item_idx].options[oi];

        let mut violated = false;
        let mut branch_viol = 0_u128;
        for (slot, &d) in state.active_domains.iter().enumerate() {
            let next_b = state.cur_bytes[slot].saturating_add(u128::from(opt.domain_bytes[d]));
            let min_total = next_b.saturating_add(state.suffix_min_bytes[depth + 1][slot]);
            if min_total > state.active_budgets[slot] {
                violated = true;
                branch_viol = branch_viol.max(min_total - state.active_budgets[slot]);
            }
        }
        let next_bits = cur_bits.saturating_add(opt.index_bits);
        if let Some(bit_limit) = state.max_bits {
            let min_total_bits = next_bits.saturating_add(state.suffix_min_bits[depth + 1]);
            if min_total_bits > bit_limit {
                violated = true;
                branch_viol = branch_viol.max((min_total_bits - bit_limit).div_ceil(8));
            }
        }
        if violated {
            let viol_u64 = u64::try_from(branch_viol).unwrap_or(u64::MAX);
            state.best_violation_bytes = state.best_violation_bytes.min(viol_u64);
            continue;
        }

        let next_loss = cur_loss + opt.distortion_loss;
        if let Some(ref inc) = state.best
            && next_loss + state.suffix_min_loss[depth + 1] > inc.loss + LOSS_PRUNE_EPS
        {
            continue;
        }

        state.cur_choices[item_idx] = oi;
        for (slot, &d) in state.active_domains.iter().enumerate() {
            state.cur_bytes[slot] =
                state.cur_bytes[slot].saturating_add(u128::from(opt.domain_bytes[d]));
        }
        dfs_search(state, depth + 1, next_bits, next_loss)?;
        for (slot, &d) in state.active_domains.iter().enumerate() {
            state.cur_bytes[slot] =
                state.cur_bytes[slot].saturating_sub(u128::from(opt.domain_bytes[d]));
        }
        if state.exhausted {
            return Ok(());
        }
    }
    Ok(())
}

fn item_loss_spread(item: &NormalizedItem, pruned_opts: &[usize]) -> f64 {
    let mut min_l = f64::INFINITY;
    let mut max_l = f64::NEG_INFINITY;
    for &oi in pruned_opts {
        let l = item.options[oi].distortion_loss;
        min_l = min_l.min(l);
        max_l = max_l.max(l);
    }
    if min_l.is_finite() && max_l.is_finite() {
        max_l - min_l
    } else {
        0.0
    }
}

pub(crate) fn cmp_choice_option_ids(
    items: &[NormalizedItem],
    a: &[usize],
    b: &[usize],
) -> Ordering {
    for (i, (&oa, &ob)) in a.iter().zip(b.iter()).enumerate() {
        let ord = items[i].options[oa]
            .option_id
            .cmp(&items[i].options[ob].option_id);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}
