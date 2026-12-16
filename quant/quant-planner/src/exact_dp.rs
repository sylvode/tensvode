//! Single-resource lossless Pareto-frontier exact dynamic programming (`Q24`, §8.2).

use tensvode_quant_core::{CancelToken, CoreResult};

use crate::exact_bnb::{ExactOutcome, NormalizedItem, NormalizedOption, cmp_choice_option_ids};

const MAX_DP_STATES: usize = 16_384;

#[derive(Clone)]
struct DpState {
    cost: u128,
    loss: f64,
    latency: u64,
    bits: u128,
    total_bytes: u128,
    choices: Vec<usize>,
}

/// Solves a single active constraint (`single_domain` or `max_index_bits`) to provable
/// global optimality via Pareto-frontier DP. Returns `Ok(None)` if the frontier exceeds
/// `MAX_DP_STATES` or `node_limit`, signaling caller to fall back to Branch-and-Bound.
pub(crate) fn try_pareto_dp_single_resource(
    items: &[NormalizedItem],
    pruned: &[Vec<usize>],
    single_domain: Option<usize>,
    domain_budgets: &[u64],
    max_index_bits: Option<u128>,
    node_limit: u64,
    cancel: &CancelToken,
) -> CoreResult<Option<ExactOutcome>> {
    let budget: u128 = match single_domain {
        Some(d) => u128::from(domain_budgets[d]),
        None => max_index_bits.unwrap_or(u128::MAX),
    };

    let opt_cost = |opt: &NormalizedOption| -> u128 {
        match single_domain {
            Some(d) => u128::from(opt.domain_bytes[d]),
            None => opt.index_bits,
        }
    };

    let n = items.len();
    let mut suffix_min_cost = vec![0_u128; n + 1];
    for i in (0..n).rev() {
        let min_c = pruned[i]
            .iter()
            .map(|&oi| opt_cost(&items[i].options[oi]))
            .min()
            .unwrap_or(0);
        suffix_min_cost[i] = suffix_min_cost[i + 1].saturating_add(min_c);
    }

    let mut frontier = vec![DpState {
        cost: 0,
        loss: 0.0,
        latency: 0,
        bits: 0,
        total_bytes: 0,
        choices: Vec::with_capacity(n),
    }];
    let mut expansions = 0_u64;

    for i in 0..n {
        cancel.check("plan.select.v1")?;
        let mut next: Vec<DpState> =
            Vec::with_capacity(frontier.len().saturating_mul(pruned[i].len()));
        for state in &frontier {
            for &oi in &pruned[i] {
                expansions = expansions.saturating_add(1);
                if expansions > node_limit {
                    return Ok(None);
                }
                let opt = &items[i].options[oi];
                let new_cost = state.cost.saturating_add(opt_cost(opt));
                if new_cost.saturating_add(suffix_min_cost[i + 1]) > budget {
                    continue;
                }
                let mut choices = state.choices.clone();
                choices.push(oi);
                next.push(DpState {
                    cost: new_cost,
                    loss: state.loss + opt.distortion_loss,
                    latency: state.latency.saturating_add(opt.decode_latency_us),
                    bits: state.bits.saturating_add(opt.index_bits),
                    total_bytes: state.total_bytes.saturating_add(opt.total_bytes),
                    choices,
                });
            }
        }

        if next.is_empty() {
            let min_viol = suffix_min_cost[0].saturating_sub(budget);
            let viol_bytes = if single_domain.is_some() {
                u64::try_from(min_viol).unwrap_or(u64::MAX)
            } else {
                u64::try_from(min_viol.div_ceil(8)).unwrap_or(u64::MAX)
            };
            return Ok(Some(ExactOutcome::ProvenInfeasible {
                min_violation_bytes: viol_bytes,
            }));
        }

        next.sort_by(|a, b| {
            a.cost
                .cmp(&b.cost)
                .then_with(|| a.loss.total_cmp(&b.loss))
                .then_with(|| a.latency.cmp(&b.latency))
                .then_with(|| a.bits.cmp(&b.bits))
                .then_with(|| a.total_bytes.cmp(&b.total_bytes))
                .then_with(|| cmp_choice_option_ids(items, &a.choices, &b.choices))
        });

        let mut compressed: Vec<DpState> = Vec::with_capacity(next.len());
        for cand in next {
            let mut dominated = false;
            for kept in compressed.iter().rev() {
                if kept.loss <= cand.loss
                    && kept.latency <= cand.latency
                    && kept.bits <= cand.bits
                    && kept.total_bytes <= cand.total_bytes
                {
                    dominated = true;
                    break;
                }
                if kept.loss > cand.loss
                    && kept.latency > cand.latency
                    && kept.bits > cand.bits
                    && kept.total_bytes > cand.total_bytes
                {
                    break;
                }
            }
            if !dominated {
                compressed.push(cand);
                if compressed.len() > MAX_DP_STATES {
                    return Ok(None);
                }
            }
        }
        frontier = compressed;
    }

    let best = frontier.into_iter().min_by(|a, b| {
        a.loss
            .total_cmp(&b.loss)
            .then_with(|| a.latency.cmp(&b.latency))
            .then_with(|| a.bits.cmp(&b.bits))
            .then_with(|| a.total_bytes.cmp(&b.total_bytes))
            .then_with(|| cmp_choice_option_ids(items, &a.choices, &b.choices))
    });

    match best {
        Some(winner) => {
            let iters = u32::try_from(expansions.min(u64::from(u32::MAX))).unwrap_or(u32::MAX);
            Ok(Some(ExactOutcome::Feasible {
                chosen_opt_indices: winner.choices,
                iterations_run: iters.max(1),
            }))
        }
        None => Ok(Some(ExactOutcome::ProvenInfeasible {
            min_violation_bytes: 0,
        })),
    }
}
