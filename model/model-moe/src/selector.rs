//! Deterministic legal expert retain-set selector (`A2.04`) enforcing `E`, `k`,
//! protection sets, group minimum capacities, block alignment, memory cap, shared
//! expert preservation, and MTP coupling without silent truncation or mutation.

use std::collections::{BTreeMap, BTreeSet};
use tensvode_core_error::{CoreError, CoreResult};

/// Expert ranking and selection strategy over legal candidate pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SelectionStrategy {
    UniformRandom,
    Frequency,
    WeightedContribution,
    GroupProtected,
    CounterfactualGreedy,
}

/// Hard constraints governing any legal expert retain set.
/// Violations are strictly rejected; constraints are never silently relaxed or truncated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionConstraints {
    pub e_original: usize,
    pub e_target: usize,
    pub k: usize,
    pub protected: Vec<usize>,
    pub groups: Vec<Vec<usize>>,
    pub min_per_group: usize,
    pub block_align: usize,
    pub memory_cap_bytes: Option<u64>,
    pub preserve_shared: bool,
    pub mtp_coupled: bool,
}

impl SelectionConstraints {
    /// Validates structural constraint consistency before running selection.
    pub fn validate(&self) -> CoreResult<()> {
        if self.e_original == 0 || self.e_target == 0 {
            return Err(CoreError::Config(
                "SelectionConstraints requires e_original > 0 and e_target > 0",
            ));
        }
        if self.k == 0 {
            return Err(CoreError::Config("SelectionConstraints requires k >= 1"));
        }
        if self.k > self.e_target {
            return Err(CoreError::Config(
                "SelectionConstraints forbids k > e_target",
            ));
        }
        if self.e_target > self.e_original {
            return Err(CoreError::Config(
                "SelectionConstraints forbids e_target > e_original",
            ));
        }
        if self.block_align == 0 {
            return Err(CoreError::Config(
                "SelectionConstraints requires block_align >= 1",
            ));
        }
        if self.block_align > 1 && self.e_target % self.block_align != 0 {
            return Err(CoreError::Config(
                "SelectionConstraints e_target violates block_align",
            ));
        }

        let mut seen_protected = BTreeSet::new();
        for &id in &self.protected {
            if id >= self.e_original {
                return Err(CoreError::Config(
                    "SelectionConstraints protected expert ID out of range",
                ));
            }
            if !seen_protected.insert(id) {
                return Err(CoreError::Config(
                    "SelectionConstraints contains duplicate protected expert ID",
                ));
            }
        }
        if seen_protected.len() > self.e_target {
            return Err(CoreError::Config(
                "SelectionConstraints protected experts exceed e_target",
            ));
        }

        for group in &self.groups {
            if group.is_empty() {
                return Err(CoreError::Config(
                    "SelectionConstraints forbids empty expert group",
                ));
            }
            let mut seen_member = BTreeSet::new();
            for &member in group {
                if member >= self.e_original {
                    return Err(CoreError::Config(
                        "SelectionConstraints group member ID out of range",
                    ));
                }
                if !seen_member.insert(member) {
                    return Err(CoreError::Config(
                        "SelectionConstraints contains duplicate expert ID inside group",
                    ));
                }
            }
            if self.min_per_group > seen_member.len() {
                return Err(CoreError::Config(
                    "SelectionConstraints min_per_group exceeds group size",
                ));
            }
        }

        // Exact lower bound check for disjoint group capacity: even if groups overlap,
        // check minimum remaining slots required when every group must reach min_per_group.
        if !self.groups.is_empty()
            && self.min_per_group > 0
            && !group_minimums_feasible(
                self.e_target,
                &seen_protected,
                &self.groups,
                self.min_per_group,
            )
        {
            return Err(CoreError::Config(
                "SelectionConstraints group min_per_group is unsatisfiable within e_target",
            ));
        }

        Ok(())
    }
}

/// Per-expert scores and resource metadata consumed by [`select_retain_set`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertSelectionInputs {
    pub frequencies: Vec<f64>,
    pub weighted_contributions: Vec<f64>,
    pub counterfactual_deltas: Vec<f64>,
    /// Optional pairwise synergy bonus `((a, b), synergy)` for `CounterfactualGreedy`.
    pub pairwise_synergy: BTreeMap<(usize, usize), f64>,
    /// Storage byte cost per routed expert (`len == e_original`).
    pub expert_bytes: Vec<u64>,
    /// Storage byte cost of the shared branch when `preserve_shared == true`.
    pub shared_bytes: u64,
    /// Experts required by a coupled sparse MTP branch when `mtp_coupled == true`.
    pub mtp_required_experts: Vec<usize>,
}

impl ExpertSelectionInputs {
    pub fn validate(&self, constraints: &SelectionConstraints) -> CoreResult<()> {
        let e = constraints.e_original;
        if self.frequencies.len() != e
            || self.weighted_contributions.len() != e
            || self.counterfactual_deltas.len() != e
            || self.expert_bytes.len() != e
        {
            return Err(CoreError::InvalidLayout(
                "ExpertSelectionInputs vector length mismatch with e_original",
            ));
        }
        if self.frequencies.iter().any(|v| !v.is_finite())
            || self.weighted_contributions.iter().any(|v| !v.is_finite())
            || self.counterfactual_deltas.iter().any(|v| !v.is_finite())
            || self.pairwise_synergy.values().any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "ExpertSelectionInputs contains non-finite score",
            ));
        }
        for &(a, b) in self.pairwise_synergy.keys() {
            if a >= e || b >= e {
                return Err(CoreError::Config(
                    "ExpertSelectionInputs pairwise_synergy key out of range",
                ));
            }
        }
        if constraints.mtp_coupled {
            let mut seen = BTreeSet::new();
            for &id in &self.mtp_required_experts {
                if id >= e {
                    return Err(CoreError::Config(
                        "mtp_required_experts ID out of range",
                    ));
                }
                if !seen.insert(id) {
                    return Err(CoreError::Config(
                        "duplicate ID in mtp_required_experts",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Deterministic, bijective retain-set output with audited elimination reasons.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionResult {
    pub new_to_old: Vec<usize>,
    pub old_to_new: Vec<Option<usize>>,
    pub elimination_reasons: BTreeMap<usize, String>,
    pub seed: u64,
    pub strategy: SelectionStrategy,
    pub total_retained_bytes: u64,
}

/// Selects a legal retain set under `constraints` using `strategy` and deterministic `seed`.
pub fn select_retain_set(
    strategy: SelectionStrategy,
    constraints: &SelectionConstraints,
    inputs: &ExpertSelectionInputs,
    seed: u64,
) -> CoreResult<SelectionResult> {
    constraints.validate()?;
    inputs.validate(constraints)?;

    let e_orig = constraints.e_original;
    let e_target = constraints.e_target;

    // Step 1: Mandatory protected set (+ MTP-coupled required experts if enabled).
    let mut selected = BTreeSet::new();
    for &id in &constraints.protected {
        selected.insert(id);
    }
    if constraints.mtp_coupled {
        for &id in &inputs.mtp_required_experts {
            selected.insert(id);
        }
    }
    if selected.len() > e_target {
        return Err(CoreError::Config(
            "protected + mtp_coupled required experts exceed e_target",
        ));
    }

    // Build deterministic per-expert tie-breaker from seed so ties are strictly reproducible.
    let mut rng = SplitMix64::new(seed ^ strategy_salt(strategy));
    let mut tie_keys = Vec::with_capacity(e_orig);
    for _ in 0..e_orig {
        tie_keys.push(rng.next_u64());
    }

    let primary_score = |id: usize| -> f64 {
        match strategy {
            SelectionStrategy::UniformRandom => 0.0,
            SelectionStrategy::Frequency => inputs.frequencies[id],
            SelectionStrategy::WeightedContribution | SelectionStrategy::GroupProtected => {
                inputs.weighted_contributions[id]
            }
            SelectionStrategy::CounterfactualGreedy => inputs.counterfactual_deltas[id],
        }
    };

    // Step 2: Satisfy per-group min_per_group deficits before general fill.
    if !constraints.groups.is_empty() && constraints.min_per_group > 0 {
        // Greedily pick experts that cover the most unsatisfied groups, breaking ties by score/seed.
        loop {
            let deficits: Vec<usize> = constraints
                .groups
                .iter()
                .map(|g| {
                    let have = g.iter().filter(|id| selected.contains(id)).count();
                    constraints.min_per_group.saturating_sub(have)
                })
                .collect();
            if deficits.iter().all(|&d| d == 0) {
                break;
            }
            if selected.len() >= e_target {
                return Err(CoreError::Config(
                    "group min_per_group cannot be satisfied within e_target",
                ));
            }
            let mut best: Option<(usize, usize, f64, u64)> = None;
            for (cand, &cand_tie) in tie_keys.iter().enumerate().take(e_orig) {
                if selected.contains(&cand) {
                    continue;
                }
                let cover = constraints
                    .groups
                    .iter()
                    .enumerate()
                    .filter(|(gi, g)| deficits[*gi] > 0 && g.contains(&cand))
                    .count();
                if cover == 0 {
                    continue;
                }
                let score = match strategy {
                    SelectionStrategy::CounterfactualGreedy => {
                        counterfactual_marginal_gain(cand, &selected, inputs)
                    }
                    _ => primary_score(cand),
                };
                let key = (cover, score, cand_tie);
                let replace = match best {
                    None => true,
                    Some((b_id, b_cov, b_score, b_tie)) => {
                        key.0 > b_cov
                            || (key.0 == b_cov
                                && (key.1.total_cmp(&b_score).is_gt()
                                    || (key.1.total_cmp(&b_score).is_eq()
                                        && (key.2 < b_tie || (key.2 == b_tie && cand < b_id)))))
                    }
                };
                if replace {
                    best = Some((cand, cover, score, cand_tie));
                }
            }
            let Some((chosen, _, _, _)) = best else {
                return Err(CoreError::Config(
                    "no eligible candidate available to satisfy group min_per_group",
                ));
            };
            selected.insert(chosen);
        }
    }

    // Step 3: Fill remaining slots up to e_target according to strategy.
    while selected.len() < e_target {
        let mut remaining: Vec<usize> = (0..e_orig).filter(|id| !selected.contains(id)).collect();
        if remaining.is_empty() {
            return Err(CoreError::Config("insufficient experts to reach e_target"));
        }
        match strategy {
            SelectionStrategy::UniformRandom => {
                remaining.sort_by(|&a, &b| tie_keys[a].cmp(&tie_keys[b]).then_with(|| a.cmp(&b)));
                selected.insert(remaining[0]);
            }
            SelectionStrategy::Frequency
            | SelectionStrategy::WeightedContribution
            | SelectionStrategy::GroupProtected => {
                remaining.sort_by(|&a, &b| {
                    primary_score(b)
                        .total_cmp(&primary_score(a))
                        .then_with(|| tie_keys[a].cmp(&tie_keys[b]))
                        .then_with(|| a.cmp(&b))
                });
                selected.insert(remaining[0]);
            }
            SelectionStrategy::CounterfactualGreedy => {
                remaining.sort_by(|&a, &b| {
                    let ga = counterfactual_marginal_gain(a, &selected, inputs);
                    let gb = counterfactual_marginal_gain(b, &selected, inputs);
                    gb.total_cmp(&ga)
                        .then_with(|| tie_keys[a].cmp(&tie_keys[b]))
                        .then_with(|| a.cmp(&b))
                });
                selected.insert(remaining[0]);
            }
        }
    }

    // Step 4: Verify exact memory cap (NEVER silently drop experts to fit!).
    let mut total_bytes: u64 = if constraints.preserve_shared {
        inputs.shared_bytes
    } else {
        0
    };
    for &id in &selected {
        total_bytes = total_bytes
            .checked_add(inputs.expert_bytes[id])
            .ok_or(CoreError::ResourceExhausted(
                "retained expert storage byte count overflow",
            ))?;
    }
    if let Some(cap) = constraints.memory_cap_bytes {
        if total_bytes > cap {
            return Err(CoreError::ResourceExhausted(
                "selected retain set exceeds memory_cap_bytes",
            ));
        }
    }

    // Step 5: Canonical ascending original-ID ordering + bijective old_to_new + elimination reasons.
    let new_to_old: Vec<usize> = selected.iter().copied().collect();
    let mut old_to_new = vec![None; e_orig];
    for (new_slot, &old_id) in new_to_old.iter().enumerate() {
        old_to_new[old_id] = Some(new_slot);
    }

    let mut elimination_reasons = BTreeMap::new();
    let cutoff_score = new_to_old
        .iter()
        .map(|&id| primary_score(id))
        .fold(f64::INFINITY, f64::min);
    for old_id in 0..e_orig {
        if old_to_new[old_id].is_none() {
            let reason = match strategy {
                SelectionStrategy::UniformRandom => {
                    format!("not_sampled_uniform_random(seed={seed})")
                }
                SelectionStrategy::Frequency => format!(
                    "frequency_below_cutoff(score={:.6},cutoff={:.6})",
                    inputs.frequencies[old_id], cutoff_score
                ),
                SelectionStrategy::WeightedContribution => format!(
                    "weighted_contribution_below_cutoff(score={:.6},cutoff={:.6})",
                    inputs.weighted_contributions[old_id], cutoff_score
                ),
                SelectionStrategy::GroupProtected => format!(
                    "not_retained_after_group_min_and_protection(score={:.6})",
                    inputs.weighted_contributions[old_id]
                ),
                SelectionStrategy::CounterfactualGreedy => format!(
                    "counterfactual_marginal_gain_below_cutoff(delta={:.6})",
                    inputs.counterfactual_deltas[old_id]
                ),
            };
            elimination_reasons.insert(old_id, reason);
        }
    }

    Ok(SelectionResult {
        new_to_old,
        old_to_new,
        elimination_reasons,
        seed,
        strategy,
        total_retained_bytes: total_bytes,
    })
}

fn counterfactual_marginal_gain(
    cand: usize,
    selected: &BTreeSet<usize>,
    inputs: &ExpertSelectionInputs,
) -> f64 {
    let mut gain = inputs.counterfactual_deltas[cand];
    for &existing in selected {
        let key = if cand < existing {
            (cand, existing)
        } else {
            (existing, cand)
        };
        if let Some(&syn) = inputs.pairwise_synergy.get(&key) {
            gain += syn;
        }
    }
    gain
}

fn group_minimums_feasible(
    e_target: usize,
    protected: &BTreeSet<usize>,
    groups: &[Vec<usize>],
    min_per_group: usize,
) -> bool {
    // Greedy maximum-coverage feasibility check; exact for disjoint groups and tight
    // lower-bound check for overlapping groups.
    let mut chosen = protected.clone();
    loop {
        let deficits: Vec<usize> = groups
            .iter()
            .map(|g| {
                let have = g.iter().filter(|id| chosen.contains(id)).count();
                min_per_group.saturating_sub(have)
            })
            .collect();
        if deficits.iter().all(|&d| d == 0) {
            return true;
        }
        if chosen.len() >= e_target {
            return false;
        }
        // Check if disjoint sum alone exceeds remaining capacity when groups do not overlap.
        let mut candidates = BTreeSet::new();
        for (gi, g) in groups.iter().enumerate() {
            if deficits[gi] > 0 {
                for &m in g {
                    if !chosen.contains(&m) {
                        candidates.insert(m);
                    }
                }
            }
        }
        let mut best_cand = None;
        let mut best_cov = 0_usize;
        for cand in candidates {
            let cov = groups
                .iter()
                .enumerate()
                .filter(|(gi, g)| deficits[*gi] > 0 && g.contains(&cand))
                .count();
            if cov > best_cov {
                best_cov = cov;
                best_cand = Some(cand);
            }
        }
        match best_cand {
            Some(c) => {
                chosen.insert(c);
            }
            None => return false,
        }
    }
}

const fn strategy_salt(strategy: SelectionStrategy) -> u64 {
    match strategy {
        SelectionStrategy::UniformRandom => 0x51A1_0001_u64,
        SelectionStrategy::Frequency => 0x51A1_0002_u64,
        SelectionStrategy::WeightedContribution => 0x51A1_0003_u64,
        SelectionStrategy::GroupProtected => 0x51A1_0004_u64,
        SelectionStrategy::CounterfactualGreedy => 0x51A1_0005_u64,
    }
}

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn base_constraints() -> SelectionConstraints {
        SelectionConstraints {
            e_original: 8,
            e_target: 4,
            k: 2,
            protected: vec![2],
            groups: vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]],
            min_per_group: 1,
            block_align: 2,
            memory_cap_bytes: Some(10_000),
            preserve_shared: true,
            mtp_coupled: false,
        }
    }

    fn base_inputs() -> ExpertSelectionInputs {
        let mut pairwise_synergy = BTreeMap::new();
        pairwise_synergy.insert((2, 7), 0.50);
        ExpertSelectionInputs {
            frequencies: vec![0.30, 0.05, 0.12, 0.04, 0.25, 0.06, 0.03, 0.15],
            weighted_contributions: vec![0.40, 0.05, 0.20, 0.02, 0.35, 0.04, 0.01, 0.30],
            counterfactual_deltas: vec![0.30, 0.02, 0.18, 0.01, 0.28, 0.03, 0.01, 0.25],
            pairwise_synergy,
            expert_bytes: vec![1024; 8],
            shared_bytes: 2048,
            mtp_required_experts: Vec::new(),
        }
    }

    #[test]
    fn t_a2_04_pos() {
        let constraints = base_constraints();
        let inputs = base_inputs();

        for strategy in [
            SelectionStrategy::UniformRandom,
            SelectionStrategy::Frequency,
            SelectionStrategy::WeightedContribution,
            SelectionStrategy::GroupProtected,
            SelectionStrategy::CounterfactualGreedy,
        ] {
            let res_a = select_retain_set(strategy, &constraints, &inputs, 2026).unwrap();
            let res_b = select_retain_set(strategy, &constraints, &inputs, 2026).unwrap();
            // Same seed + input MUST produce identical mapping and elimination reasons.
            assert_eq!(res_a, res_b);
            assert_eq!(res_a.new_to_old.len(), 4);
            assert_eq!(res_a.old_to_new.len(), 8);
            assert_eq!(res_a.elimination_reasons.len(), 4);
            assert!(res_a.new_to_old.contains(&2));
            assert_eq!(res_a.total_retained_bytes, 2048 + 4 * 1024);

            // Verify bijectivity between new_to_old and old_to_new.
            for (slot, &old_id) in res_a.new_to_old.iter().enumerate() {
                assert_eq!(res_a.old_to_new[old_id], Some(slot));
                assert!(!res_a.elimination_reasons.contains_key(&old_id));
            }
            for (old_id, mapped) in res_a.old_to_new.iter().enumerate() {
                if mapped.is_none() {
                    assert!(res_a.elimination_reasons.contains_key(&old_id));
                }
            }
            // Verify every group satisfies min_per_group.
            for group in &constraints.groups {
                let kept_in_group = group.iter().filter(|id| res_a.new_to_old.contains(id)).count();
                assert!(kept_in_group >= constraints.min_per_group);
            }
        }

        // WeightedContribution on base_inputs should select exact Qwen4 example [0, 2, 4, 7].
        let wc = select_retain_set(
            SelectionStrategy::WeightedContribution,
            &constraints,
            &inputs,
            42,
        )
        .unwrap();
        assert_eq!(wc.new_to_old, vec![0, 2, 4, 7]);
        assert_eq!(
            wc.old_to_new,
            vec![
                Some(0),
                None,
                Some(1),
                None,
                Some(2),
                None,
                None,
                Some(3)
            ]
        );
    }

    #[test]
    fn t_a2_04_neg() {
        let inputs = base_inputs();

        // k == 0 rejected.
        let mut c = base_constraints();
        c.k = 0;
        assert!(select_retain_set(SelectionStrategy::Frequency, &c, &inputs, 1).is_err());

        // k > e_target rejected.
        let mut c = base_constraints();
        c.k = 5;
        assert!(select_retain_set(SelectionStrategy::Frequency, &c, &inputs, 1).is_err());

        // e_target > e_original rejected.
        let mut c = base_constraints();
        c.e_target = 10;
        assert!(select_retain_set(SelectionStrategy::Frequency, &c, &inputs, 1).is_err());

        // Protected experts exceeding e_target rejected.
        let mut c = base_constraints();
        c.protected = vec![0, 1, 2, 3, 4];
        assert!(select_retain_set(SelectionStrategy::Frequency, &c, &inputs, 1).is_err());

        // Protected ID out of range rejected.
        let mut c = base_constraints();
        c.protected = vec![8];
        assert!(select_retain_set(SelectionStrategy::Frequency, &c, &inputs, 1).is_err());

        // Duplicate protected IDs rejected.
        let mut c = base_constraints();
        c.protected = vec![2, 2];
        assert!(select_retain_set(SelectionStrategy::Frequency, &c, &inputs, 1).is_err());

        // Empty group rejected.
        let mut c = base_constraints();
        c.groups = vec![vec![0, 1], vec![]];
        assert!(select_retain_set(SelectionStrategy::GroupProtected, &c, &inputs, 1).is_err());

        // Unsatisfiable group min capacity (3 disjoint groups * min 2 = 6 > e_target=4) rejected.
        let mut c = base_constraints();
        c.groups = vec![vec![0, 1], vec![2, 3], vec![4, 5]];
        c.min_per_group = 2;
        assert!(select_retain_set(SelectionStrategy::GroupProtected, &c, &inputs, 1).is_err());

        // Block alignment violation rejected (e_target=4 not divisible by block_align=3).
        let mut c = base_constraints();
        c.block_align = 3;
        assert!(select_retain_set(SelectionStrategy::Frequency, &c, &inputs, 1).is_err());

        // Memory cap exceeded rejected (NEVER silently truncate e_target!).
        let mut c = base_constraints();
        c.memory_cap_bytes = Some(4096); // shared=2048 + 4*1024 = 6144 > 4096
        assert!(matches!(
            select_retain_set(SelectionStrategy::WeightedContribution, &c, &inputs, 1),
            Err(CoreError::ResourceExhausted(_))
        ));
    }
}
