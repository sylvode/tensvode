//! Marginal slope greedy upgrade (`Δloss / Δcost`) and deterministic top-K 2-opt swap
//! refinement for large-scale MCKP solutions (`Q24`, `Q76`, `DS.6`).

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use tensvode_quant_core::{CancelToken, CoreResult};

use crate::exact_bnb::NormalizedItem;
use crate::mckp::ActiveResource;

const TOP_K_SWAP: usize = 64;
const SWAP_IMPROVE_EPS: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
struct OrderedF64(f64);

impl PartialEq for OrderedF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UpgradeCandidate {
    priority: OrderedF64,
    gain: OrderedF64,
    item_idx: Reverse<usize>,
    to_opt: Reverse<usize>,
    from_opt: usize,
}

impl PartialOrd for UpgradeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for UpgradeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.gain.cmp(&other.gain))
            .then_with(|| self.item_idx.cmp(&other.item_idx))
            .then_with(|| self.to_opt.cmp(&other.to_opt))
            .then_with(|| other.from_opt.cmp(&self.from_opt))
    }
}

/// Deterministically harvests remaining multi-resource headroom by applying the highest
/// marginal-efficiency (`Δloss / Δcost`) upgrades while strictly preserving feasibility.
pub(crate) fn greedy_marginal_upgrade(
    items: &[NormalizedItem],
    resources: &[ActiveResource],
    weights: &[f64],
    chosen: &mut [usize],
    used: &mut [u128],
    cancel: &CancelToken,
) -> CoreResult<()> {
    let mut heap = BinaryHeap::new();
    for (i, item) in items.iter().enumerate() {
        push_upgrades_for_item(i, item, chosen[i], resources, weights, &mut heap);
    }

    let mut pops = 0_u64;
    while let Some(cand) = heap.pop() {
        pops = pops.saturating_add(1);
        if (pops & 0xFFF) == 0 {
            cancel.check("plan.select.v1")?;
        }
        let i = cand.item_idx.0;
        let to_oi = cand.to_opt.0;
        if chosen[i] != cand.from_opt {
            continue;
        }
        let from_opt = &items[i].options[cand.from_opt];
        let to_opt = &items[i].options[to_oi];

        let mut fits = true;
        for (k, r) in resources.iter().enumerate() {
            let next_u = used[k]
                .saturating_sub(r.cost_of(from_opt))
                .saturating_add(r.cost_of(to_opt));
            if next_u > r.budget {
                fits = false;
                break;
            }
        }
        if !fits {
            continue;
        }

        for (k, r) in resources.iter().enumerate() {
            used[k] = used[k]
                .saturating_sub(r.cost_of(from_opt))
                .saturating_add(r.cost_of(to_opt));
        }
        chosen[i] = to_oi;
        push_upgrades_for_item(i, &items[i], to_oi, resources, weights, &mut heap);
    }
    Ok(())
}

fn push_upgrades_for_item(
    item_idx: usize,
    item: &NormalizedItem,
    cur_oi: usize,
    resources: &[ActiveResource],
    weights: &[f64],
    heap: &mut BinaryHeap<UpgradeCandidate>,
) {
    let cur = &item.options[cur_oi];
    for (oi, opt) in item.options.iter().enumerate() {
        if oi == cur_oi || opt.distortion_loss >= cur.distortion_loss {
            continue;
        }
        let gain = cur.distortion_loss - opt.distortion_loss;
        let norm_delta: f64 = resources
            .iter()
            .enumerate()
            .map(|(k, r)| {
                let inc = r.cost_of(opt).saturating_sub(r.cost_of(cur));
                weights[k] * ((inc as f64) / r.scale)
            })
            .sum();
        let priority = if norm_delta <= 0.0 {
            f64::INFINITY
        } else {
            gain / norm_delta
        };
        heap.push(UpgradeCandidate {
            priority: OrderedF64(priority),
            gain: OrderedF64(gain),
            item_idx: Reverse(item_idx),
            to_opt: Reverse(oi),
            from_opt: cur_oi,
        });
    }
}

/// Runs one deterministic top-K 2-opt swap pass exchanging a low-penalty downgrade on item `a`
/// for a high-gain blocked upgrade on item `b` while preserving all resource ceilings.
pub(crate) fn run_2opt_swap_pass(
    items: &[NormalizedItem],
    resources: &[ActiveResource],
    weights: &[f64],
    chosen: &mut [usize],
    used: &mut [u128],
) -> bool {
    let mut downgrades: Vec<(f64, usize, usize)> = Vec::new();
    let mut blocked_upgrades: Vec<(f64, usize, usize)> = Vec::new();

    for (i, item) in items.iter().enumerate() {
        let cur_oi = chosen[i];
        let cur = &item.options[cur_oi];
        for (oi, opt) in item.options.iter().enumerate() {
            if oi == cur_oi {
                continue;
            }
            if opt.distortion_loss < cur.distortion_loss {
                let gain = cur.distortion_loss - opt.distortion_loss;
                let need: f64 = resources
                    .iter()
                    .enumerate()
                    .map(|(k, r)| {
                        let inc = r.cost_of(opt).saturating_sub(r.cost_of(cur));
                        weights[k] * ((inc as f64) / r.scale)
                    })
                    .sum();
                if need > 0.0 {
                    blocked_upgrades.push((gain / need, i, oi));
                }
            } else {
                let freed: f64 = resources
                    .iter()
                    .enumerate()
                    .map(|(k, r)| {
                        let dec = r.cost_of(cur).saturating_sub(r.cost_of(opt));
                        weights[k] * ((dec as f64) / r.scale)
                    })
                    .sum();
                if freed > 0.0 {
                    let penalty = (opt.distortion_loss - cur.distortion_loss).max(0.0);
                    downgrades.push((penalty / freed, i, oi));
                }
            }
        }
    }

    downgrades.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    downgrades.truncate(TOP_K_SWAP);

    blocked_upgrades.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    blocked_upgrades.truncate(TOP_K_SWAP);

    let mut best_swap: Option<(f64, usize, usize, usize, usize)> = None;
    for &(_, a, down_a) in &downgrades {
        let cur_a = &items[a].options[chosen[a]];
        let opt_a = &items[a].options[down_a];
        let delta_a = opt_a.distortion_loss - cur_a.distortion_loss;
        for &(_, b, up_b) in &blocked_upgrades {
            if a == b {
                continue;
            }
            let cur_b = &items[b].options[chosen[b]];
            let opt_b = &items[b].options[up_b];
            let net_delta = delta_a + (opt_b.distortion_loss - cur_b.distortion_loss);
            if net_delta >= -SWAP_IMPROVE_EPS {
                continue;
            }
            let fits = resources.iter().enumerate().all(|(k, r)| {
                let next_u = used[k]
                    .saturating_sub(r.cost_of(cur_a))
                    .saturating_sub(r.cost_of(cur_b))
                    .saturating_add(r.cost_of(opt_a))
                    .saturating_add(r.cost_of(opt_b));
                next_u <= r.budget
            });
            if !fits {
                continue;
            }
            let better = match best_swap {
                None => true,
                Some((bd, ba, bda, bb, bub)) => {
                    net_delta
                        .total_cmp(&bd)
                        .then_with(|| a.cmp(&ba))
                        .then_with(|| down_a.cmp(&bda))
                        .then_with(|| b.cmp(&bb))
                        .then_with(|| up_b.cmp(&bub))
                        == Ordering::Less
                }
            };
            if better {
                best_swap = Some((net_delta, a, down_a, b, up_b));
            }
        }
    }

    let Some((_, a, down_a, b, up_b)) = best_swap else {
        return false;
    };
    let cur_a = &items[a].options[chosen[a]];
    let opt_a = &items[a].options[down_a];
    let cur_b = &items[b].options[chosen[b]];
    let opt_b = &items[b].options[up_b];
    for (k, r) in resources.iter().enumerate() {
        used[k] = used[k]
            .saturating_sub(r.cost_of(cur_a))
            .saturating_sub(r.cost_of(cur_b))
            .saturating_add(r.cost_of(opt_a))
            .saturating_add(r.cost_of(opt_b));
    }
    chosen[a] = down_a;
    chosen[b] = up_b;
    true
}
