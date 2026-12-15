//! Native modular supernet structural initialization (`B1.02`):
//! converts Stage A domain contribution, pairwise interaction, and protection
//! evidence into reproducible `ExpertGroupPrior` structures, supports strictly
//! separated `WarmStart` vs `NativeInit` provenance tracking, retains the full-net
//! path, and rejects task-label leakage or missing slot provenance.

use std::collections::{BTreeMap, BTreeSet};
use tensvode_core_error::{CoreError, CoreResult};

/// Supernet parameter initialization regime (always reported separately per spec).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InitMode {
    /// Inherit authorized weights from Stage A artifacts with explicit provenance per slot.
    WarmStart,
    /// Inherit structural grouping priors only and initialize parameters from seeded RNG.
    NativeInit,
}

/// Auditable origin record for every expert slot in a supernet pool.
#[derive(Clone, Debug, PartialEq)]
pub enum SlotProvenance {
    Inherited {
        source_model_digest: String,
        source_layer: usize,
        source_expert_id: usize,
        source_weight_digest: String,
    },
    NativeInitialized {
        initializer_name: String,
        rng_seed: u64,
        scale: f32,
    },
    ProjectedExternal {
        source_component_id: String,
        projection_digest: String,
    },
}

impl SlotProvenance {
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::Inherited {
                source_model_digest,
                source_weight_digest,
                ..
            } => {
                if source_model_digest.trim().is_empty() || source_weight_digest.trim().is_empty() {
                    return Err(CoreError::Config(
                        "Inherited SlotProvenance requires non-empty model and weight digests",
                    ));
                }
            }
            Self::NativeInitialized {
                initializer_name,
                scale,
                ..
            } => {
                if initializer_name.trim().is_empty() || !scale.is_finite() || *scale <= 0.0 {
                    return Err(CoreError::Config(
                        "NativeInitialized SlotProvenance requires valid initializer_name and finite positive scale",
                    ));
                }
            }
            Self::ProjectedExternal {
                source_component_id,
                projection_digest,
            } => {
                if source_component_id.trim().is_empty() || projection_digest.trim().is_empty() {
                    return Err(CoreError::Config(
                        "ProjectedExternal SlotProvenance requires non-empty component ID and projection digest",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Stage A domain x expert observational & causal evidence entry.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainEvidenceCell {
    pub domain: String,
    pub expert_id: usize,
    /// `None` denotes unsampled/missing evidence (never coerced to 0.0).
    pub contribution: Option<f64>,
    pub ablation_delta: Option<f64>,
    pub protected: bool,
}

/// Pairwise interaction edge from Stage A joint ablation analysis.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertInteractionEdge {
    pub expert_a: usize,
    pub expert_b: usize,
    pub synergy: f64,
    pub conflict: bool,
}

/// Structural grouping prior derived from Stage A evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertGroupPrior {
    pub group_id: usize,
    pub member_source_ids: Vec<usize>,
    pub protected_members: Vec<usize>,
    pub mutually_exclusive_groups: Vec<usize>,
    pub priority_score: f64,
    pub evidence_domains: Vec<String>,
}

/// Inherited weight record supplied for `InitMode::WarmStart`.
#[derive(Clone, Debug, PartialEq)]
pub struct InheritedSlotWeight {
    pub source_id: usize,
    pub provenance: SlotProvenance,
    pub weights: Vec<f32>,
}

/// Constraints governing supernet initialization and leakage checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupernetInitConstraints {
    pub layer_index: usize,
    pub pool_source_ids: Vec<usize>,
    pub k: usize,
    pub min_subnet_experts: usize,
    pub protected_source_ids: Vec<usize>,
    pub target_group_count: usize,
    pub param_len_per_expert: usize,
    /// Must always be `false`; setting `true` is strictly rejected.
    pub allow_task_label_in_inference_input: bool,
    /// Declared inference feature names audited against task/domain/sealed label leakage.
    pub inference_input_features: Vec<String>,
    /// Heldout unseen canonical expert combinations (sorted original source IDs).
    pub heldout_combinations: Vec<Vec<usize>>,
}

impl SupernetInitConstraints {
    pub fn validate(&self) -> CoreResult<()> {
        if self.allow_task_label_in_inference_input {
            return Err(CoreError::Config(
                "task-label leakage into inference inputs is strictly forbidden",
            ));
        }
        for feat in &self.inference_input_features {
            let lower = feat.to_ascii_lowercase();
            if lower.contains("task_label")
                || lower.contains("domain_label")
                || lower.contains("sealed_label")
                || lower.contains("eval_split")
                || lower.contains("ground_truth")
            {
                return Err(CoreError::Config(
                    "forbidden task/domain/sealed label feature detected in inference inputs",
                ));
            }
        }
        if self.pool_source_ids.is_empty()
            || self.k == 0
            || self.min_subnet_experts < self.k
            || self.min_subnet_experts > self.pool_source_ids.len()
            || self.target_group_count == 0
            || self.target_group_count > self.pool_source_ids.len()
            || self.param_len_per_expert == 0
        {
            return Err(CoreError::Config(
                "invalid SupernetInitConstraints pool/k/group/param dimensions",
            ));
        }
        let mut pool_set = BTreeSet::new();
        for &id in &self.pool_source_ids {
            if !pool_set.insert(id) {
                return Err(CoreError::Config(
                    "SupernetInitConstraints duplicate expert ID in pool_source_ids",
                ));
            }
        }
        let mut prot_set = BTreeSet::new();
        for &pid in &self.protected_source_ids {
            if !pool_set.contains(&pid) || !prot_set.insert(pid) {
                return Err(CoreError::Config(
                    "SupernetInitConstraints protected expert missing from pool or duplicated",
                ));
            }
        }
        Ok(())
    }
}

/// Initialized expert slot descriptor with auditable provenance and weights.
#[derive(Clone, Debug, PartialEq)]
pub struct InitializedExpertSlot {
    pub slot: usize,
    pub source_id: usize,
    pub group_id: usize,
    pub protected: bool,
    pub provenance: SlotProvenance,
    pub weights: Vec<f32>,
}

/// Complete reproducible output of [`SupernetInitializer::initialize`].
#[derive(Clone, Debug, PartialEq)]
pub struct SupernetInitResult {
    pub mode: InitMode,
    pub seed: u64,
    pub full_net_source_ids: Vec<usize>,
    pub groups: Vec<ExpertGroupPrior>,
    /// Fixed-seed random equal-capacity control grouping for M1 vs M2 ablation.
    pub random_control_groups: Vec<ExpertGroupPrior>,
    pub slots: Vec<InitializedExpertSlot>,
    pub heldout_canonical_sets: Vec<Vec<usize>>,
}

/// Supernet structural initializer converting Stage A priors into deterministic
/// groups and provenance-audited expert slots.
pub struct SupernetInitializer;

impl SupernetInitializer {
    /// Builds deterministic `ExpertGroupPrior` clusters from Stage A domain contribution,
    /// pairwise interaction synergy/conflict edges, and protection flags.
    pub fn build_group_priors(
        evidence: &[DomainEvidenceCell],
        interactions: &[ExpertInteractionEdge],
        constraints: &SupernetInitConstraints,
        seed: u64,
    ) -> CoreResult<Vec<ExpertGroupPrior>> {
        constraints.validate()?;
        let pool_set: BTreeSet<usize> = constraints.pool_source_ids.iter().copied().collect();
        let mut protected_set: BTreeSet<usize> =
            constraints.protected_source_ids.iter().copied().collect();

        let mut score_sum: BTreeMap<usize, f64> = BTreeMap::new();
        let mut score_cnt: BTreeMap<usize, usize> = BTreeMap::new();
        let mut domains_by_exp: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
        for cell in evidence {
            if !pool_set.contains(&cell.expert_id) {
                continue;
            }
            if cell.protected {
                protected_set.insert(cell.expert_id);
            }
            if let Some(c) = cell.contribution {
                if !c.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite contribution in DomainEvidenceCell",
                    ));
                }
                *score_sum.entry(cell.expert_id).or_insert(0.0) += c;
                *score_cnt.entry(cell.expert_id).or_insert(0) += 1;
                domains_by_exp
                    .entry(cell.expert_id)
                    .or_default()
                    .insert(cell.domain.clone());
            }
            if let Some(d) = cell.ablation_delta {
                if !d.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite ablation_delta in DomainEvidenceCell",
                    ));
                }
                *score_sum.entry(cell.expert_id).or_insert(0.0) += d;
                *score_cnt.entry(cell.expert_id).or_insert(0) += 1;
            }
        }

        let mut conflicts: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut synergies: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for edge in interactions {
            if !edge.synergy.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite synergy in ExpertInteractionEdge",
                ));
            }
            if edge.expert_a == edge.expert_b {
                continue;
            }
            if pool_set.contains(&edge.expert_a) && pool_set.contains(&edge.expert_b) {
                let pair = if edge.expert_a < edge.expert_b {
                    (edge.expert_a, edge.expert_b)
                } else {
                    (edge.expert_b, edge.expert_a)
                };
                if edge.conflict {
                    conflicts.insert(pair);
                } else {
                    synergies.insert(pair, edge.synergy);
                }
            }
        }

        // Order experts deterministically by evidence priority + seeded tie-break.
        let mut rng = SplitMix64::new(seed ^ 0xB102_A11A_u64);
        let mut tie_map = BTreeMap::new();
        for &id in &constraints.pool_source_ids {
            tie_map.insert(id, rng.next_u64());
        }
        let mut ordered = constraints.pool_source_ids.clone();
        ordered.sort_by(|&a, &b| {
            let sa = mean_score(a, &score_sum, &score_cnt);
            let sb = mean_score(b, &score_sum, &score_cnt);
            sb.total_cmp(&sa)
                .then_with(|| tie_map[&a].cmp(&tie_map[&b]))
                .then_with(|| a.cmp(&b))
        });

        let g_count = constraints.target_group_count;
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); g_count];

        // Assign each expert to the group maximizing synergy while avoiding conflicts.
        for exp_id in ordered {
            let mut best_g = 0_usize;
            let mut best_val = f64::NEG_INFINITY;
            for (gi, members) in buckets.iter().enumerate() {
                let has_conflict = members.iter().any(|&m| {
                    let p = if m < exp_id { (m, exp_id) } else { (exp_id, m) };
                    conflicts.contains(&p)
                });
                let syn: f64 = members
                    .iter()
                    .map(|&m| {
                        let p = if m < exp_id { (m, exp_id) } else { (exp_id, m) };
                        synergies.get(&p).copied().unwrap_or(0.0)
                    })
                    .sum();
                // Balance bonus favors empty/smaller buckets unless strong synergy pulls together.
                let balance_penalty = (members.len() as f64) * 0.25;
                let conflict_penalty = if has_conflict { 1_000.0 } else { 0.0 };
                let val = syn - balance_penalty - conflict_penalty;
                if val > best_val {
                    best_val = val;
                    best_g = gi;
                }
            }
            buckets[best_g].push(exp_id);
        }

        // Compute mutually exclusive group relations whenever members across groups conflict.
        let mut priors = Vec::with_capacity(g_count);
        for (gi, members) in buckets.iter().enumerate() {
            let mut sorted_members = members.clone();
            sorted_members.sort_unstable();
            let prot_members: Vec<usize> = sorted_members
                .iter()
                .copied()
                .filter(|id| protected_set.contains(id))
                .collect();
            let mut mutex = BTreeSet::new();
            for (gj, other) in buckets.iter().enumerate() {
                if gi == gj {
                    continue;
                }
                let cross_conflict = sorted_members.iter().any(|&a| {
                    other.iter().any(|&b| {
                        let p = if a < b { (a, b) } else { (b, a) };
                        conflicts.contains(&p)
                    })
                });
                if cross_conflict {
                    mutex.insert(gj);
                }
            }
            let mut doms = BTreeSet::new();
            let mut prio = 0.0_f64;
            for &m in &sorted_members {
                prio += mean_score(m, &score_sum, &score_cnt);
                if let Some(ds) = domains_by_exp.get(&m) {
                    for d in ds {
                        doms.insert(d.clone());
                    }
                }
            }
            priors.push(ExpertGroupPrior {
                group_id: gi,
                member_source_ids: sorted_members,
                protected_members: prot_members,
                mutually_exclusive_groups: mutex.into_iter().collect(),
                priority_score: prio,
                evidence_domains: doms.into_iter().collect(),
            });
        }
        Ok(priors)
    }

    /// Initializes the supernet expert slots under `mode` (`WarmStart` or `NativeInit`),
    /// preserving full-net path coverage, validating all provenance records, and generating
    /// a fixed-seed random control grouping.
    pub fn initialize(
        mode: InitMode,
        priors: &[ExpertGroupPrior],
        inherited: &BTreeMap<usize, InheritedSlotWeight>,
        constraints: &SupernetInitConstraints,
        seed: u64,
    ) -> CoreResult<SupernetInitResult> {
        constraints.validate()?;
        if priors.is_empty() {
            return Err(CoreError::Config(
                "SupernetInitializer requires non-empty ExpertGroupPrior list",
            ));
        }

        // Verify every pool expert is covered exactly once by priors (retains full-net path).
        let mut expert_to_group = BTreeMap::new();
        for g in priors {
            for &id in &g.member_source_ids {
                if expert_to_group.insert(id, g.group_id).is_some() {
                    return Err(CoreError::Config(
                        "duplicate expert across ExpertGroupPrior definitions",
                    ));
                }
            }
        }
        for &id in &constraints.pool_source_ids {
            if !expert_to_group.contains_key(&id) {
                return Err(CoreError::Config(
                    "ExpertGroupPrior does not retain full-net path (missing pool expert)",
                ));
            }
        }
        if expert_to_group.len() != constraints.pool_source_ids.len() {
            return Err(CoreError::Config(
                "ExpertGroupPrior contains expert outside pool_source_ids",
            ));
        }

        let protected_set: BTreeSet<usize> =
            constraints.protected_source_ids.iter().copied().collect();
        let mut full_net_source_ids = constraints.pool_source_ids.clone();
        full_net_source_ids.sort_unstable();

        let mut slots = Vec::with_capacity(full_net_source_ids.len());
        let scale = (2.0_f32 / (constraints.param_len_per_expert as f32)).sqrt();

        for (slot_idx, &source_id) in full_net_source_ids.iter().enumerate() {
            let group_id = expert_to_group[&source_id];
            let protected = protected_set.contains(&source_id);
            match mode {
                InitMode::WarmStart => {
                    let record = inherited.get(&source_id).ok_or(CoreError::Config(
                        "WarmStart missing explicit weight and provenance record for expert slot",
                    ))?;
                    if record.source_id != source_id {
                        return Err(CoreError::Config(
                            "WarmStart InheritedSlotWeight source_id mismatch",
                        ));
                    }
                    record.provenance.validate()?;
                    if record.weights.len() != constraints.param_len_per_expert {
                        return Err(CoreError::InvalidLayout(
                            "WarmStart inherited weight length mismatch with param_len_per_expert",
                        ));
                    }
                    if record.weights.iter().any(|v| !v.is_finite()) {
                        return Err(CoreError::NumericalFault(
                            "WarmStart inherited weight contains non-finite value",
                        ));
                    }
                    slots.push(InitializedExpertSlot {
                        slot: slot_idx,
                        source_id,
                        group_id,
                        protected,
                        provenance: record.provenance.clone(),
                        weights: record.weights.clone(),
                    });
                }
                InitMode::NativeInit => {
                    let slot_seed = seed
                        ^ ((constraints.layer_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((source_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    let provenance = SlotProvenance::NativeInitialized {
                        initializer_name: "deterministic_he_uniform_v1".to_string(),
                        rng_seed: slot_seed,
                        scale,
                    };
                    provenance.validate()?;
                    let weights =
                        generate_seeded_weights(constraints.param_len_per_expert, scale, slot_seed);
                    slots.push(InitializedExpertSlot {
                        slot: slot_idx,
                        source_id,
                        group_id,
                        protected,
                        provenance,
                        weights,
                    });
                }
            }
        }

        // Fixed-seed equal-capacity random control grouping.
        let random_control_groups =
            build_random_control_groups(&full_net_source_ids, &protected_set, priors.len(), seed);

        // Canonicalize heldout combinations so reversed permutations cannot bypass holdout checks.
        let mut heldout_canonical_sets = Vec::with_capacity(constraints.heldout_combinations.len());
        for comb in &constraints.heldout_combinations {
            let mut sorted = comb.clone();
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.len() < constraints.k
                || !sorted.iter().all(|id| expert_to_group.contains_key(id))
            {
                return Err(CoreError::Config(
                    "invalid heldout combination in SupernetInitConstraints",
                ));
            }
            heldout_canonical_sets.push(sorted);
        }

        Ok(SupernetInitResult {
            mode,
            seed,
            full_net_source_ids,
            groups: priors.to_vec(),
            random_control_groups,
            slots,
            heldout_canonical_sets,
        })
    }
}

fn mean_score(id: usize, sums: &BTreeMap<usize, f64>, counts: &BTreeMap<usize, usize>) -> f64 {
    match (sums.get(&id), counts.get(&id)) {
        (Some(&s), Some(&c)) if c > 0 => s / (c as f64),
        _ => 0.0,
    }
}

fn generate_seeded_weights(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let u = ((rng.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn build_random_control_groups(
    full_ids: &[usize],
    protected: &BTreeSet<usize>,
    group_count: usize,
    seed: u64,
) -> Vec<ExpertGroupPrior> {
    let mut rng = SplitMix64::new(seed ^ 0xC047_8011_u64);
    let mut shuffled: Vec<(u64, usize)> = full_ids.iter().map(|&id| (rng.next_u64(), id)).collect();
    shuffled.sort_unstable_by_key(|&(k, id)| (k, id));

    let bucket_count = group_count.max(1);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); bucket_count];
    for (idx, (_, id)) in shuffled.into_iter().enumerate() {
        buckets[idx % bucket_count].push(id);
    }
    buckets
        .into_iter()
        .enumerate()
        .map(|(gi, mut members)| {
            members.sort_unstable();
            let prot_members = members
                .iter()
                .copied()
                .filter(|id| protected.contains(id))
                .collect();
            ExpertGroupPrior {
                group_id: gi,
                member_source_ids: members,
                protected_members: prot_members,
                mutually_exclusive_groups: Vec::new(),
                priority_score: 0.0,
                evidence_domains: vec!["random_control".to_string()],
            }
        })
        .collect()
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

    fn sample_constraints() -> SupernetInitConstraints {
        SupernetInitConstraints {
            layer_index: 0,
            pool_source_ids: vec![0, 2, 4, 7],
            k: 2,
            min_subnet_experts: 2,
            protected_source_ids: vec![2],
            target_group_count: 2,
            param_len_per_expert: 16,
            allow_task_label_in_inference_input: false,
            inference_input_features: vec!["hidden_state".to_string(), "token_pos".to_string()],
            heldout_combinations: vec![vec![7, 2]],
        }
    }

    fn sample_evidence() -> (Vec<DomainEvidenceCell>, Vec<ExpertInteractionEdge>) {
        let cells = vec![
            DomainEvidenceCell {
                domain: "code".to_string(),
                expert_id: 0,
                contribution: Some(0.55),
                ablation_delta: Some(0.12),
                protected: false,
            },
            DomainEvidenceCell {
                domain: "code".to_string(),
                expert_id: 2,
                contribution: Some(0.45),
                ablation_delta: Some(0.20),
                protected: true,
            },
            DomainEvidenceCell {
                domain: "math".to_string(),
                expert_id: 4,
                contribution: Some(0.50),
                ablation_delta: Some(0.15),
                protected: false,
            },
            DomainEvidenceCell {
                domain: "math".to_string(),
                expert_id: 7,
                contribution: Some(0.48),
                ablation_delta: Some(0.18),
                protected: false,
            },
        ];
        let edges = vec![
            ExpertInteractionEdge {
                expert_a: 0,
                expert_b: 2,
                synergy: 0.40,
                conflict: false,
            },
            ExpertInteractionEdge {
                expert_a: 0,
                expert_b: 4,
                synergy: -0.30,
                conflict: true,
            },
        ];
        (cells, edges)
    }

    #[test]
    fn t_b1_02_pos() {
        let constraints = sample_constraints();
        let (evidence, edges) = sample_evidence();
        let priors_a =
            SupernetInitializer::build_group_priors(&evidence, &edges, &constraints, 77).unwrap();
        let priors_b =
            SupernetInitializer::build_group_priors(&evidence, &edges, &constraints, 77).unwrap();
        assert_eq!(priors_a, priors_b);
        // Conflicting experts 0 and 4 must land in distinct groups with mutual exclusion recorded.
        let g0 = priors_a
            .iter()
            .find(|g| g.member_source_ids.contains(&0))
            .unwrap();
        let g4 = priors_a
            .iter()
            .find(|g| g.member_source_ids.contains(&4))
            .unwrap();
        assert_ne!(g0.group_id, g4.group_id);
        assert!(g0.mutually_exclusive_groups.contains(&g4.group_id));

        // WarmStart preserves exact inherited weights & provenance per slot.
        let mut inherited = BTreeMap::new();
        for &id in &[0_usize, 2, 4, 7] {
            let weights: Vec<f32> = (0..16).map(|j| (id as f32) + (j as f32) * 0.01).collect();
            inherited.insert(
                id,
                InheritedSlotWeight {
                    source_id: id,
                    provenance: SlotProvenance::Inherited {
                        source_model_digest: "sha256:parent_a4".to_string(),
                        source_layer: 0,
                        source_expert_id: id,
                        source_weight_digest: format!("sha256:exp_{id}"),
                    },
                    weights,
                },
            );
        }
        let warm = SupernetInitializer::initialize(
            InitMode::WarmStart,
            &priors_a,
            &inherited,
            &constraints,
            77,
        )
        .unwrap();
        assert_eq!(warm.full_net_source_ids, vec![0, 2, 4, 7]);
        assert_eq!(warm.heldout_canonical_sets, vec![vec![2, 7]]);
        for slot in &warm.slots {
            assert_eq!(slot.weights, inherited[&slot.source_id].weights);
            assert!(matches!(slot.provenance, SlotProvenance::Inherited { .. }));
        }

        // NativeInit records explicit RNG seed & initializer provenance per slot deterministically.
        let native_a = SupernetInitializer::initialize(
            InitMode::NativeInit,
            &priors_a,
            &BTreeMap::new(),
            &constraints,
            77,
        )
        .unwrap();
        let native_b = SupernetInitializer::initialize(
            InitMode::NativeInit,
            &priors_a,
            &BTreeMap::new(),
            &constraints,
            77,
        )
        .unwrap();
        assert_eq!(native_a, native_b);
        for slot in &native_a.slots {
            assert!(matches!(
                slot.provenance,
                SlotProvenance::NativeInitialized { .. }
            ));
            assert_ne!(slot.weights, inherited[&slot.source_id].weights);
        }
    }

    #[test]
    fn t_b1_02_neg() {
        let (evidence, edges) = sample_evidence();

        // 1. Task-label leakage via flag MUST be rejected.
        let mut bad_flag = sample_constraints();
        bad_flag.allow_task_label_in_inference_input = true;
        assert!(SupernetInitializer::build_group_priors(&evidence, &edges, &bad_flag, 1).is_err());

        // 2. Task-label leakage via inference feature name MUST be rejected.
        let mut bad_feat = sample_constraints();
        bad_feat
            .inference_input_features
            .push("task_label_id".to_string());
        assert!(SupernetInitializer::build_group_priors(&evidence, &edges, &bad_feat, 1).is_err());

        // 3. WarmStart with missing provenance/weights for a new expert MUST be rejected.
        let ok_constraints = sample_constraints();
        let priors =
            SupernetInitializer::build_group_priors(&evidence, &edges, &ok_constraints, 7).unwrap();
        let mut partial_inherited = BTreeMap::new();
        for &id in &[0_usize, 2, 4] {
            // Missing expert 7!
            partial_inherited.insert(
                id,
                InheritedSlotWeight {
                    source_id: id,
                    provenance: SlotProvenance::Inherited {
                        source_model_digest: "sha256:parent".to_string(),
                        source_layer: 0,
                        source_expert_id: id,
                        source_weight_digest: format!("sha256:e{id}"),
                    },
                    weights: vec![0.1; 16],
                },
            );
        }
        assert!(
            SupernetInitializer::initialize(
                InitMode::WarmStart,
                &priors,
                &partial_inherited,
                &ok_constraints,
                7
            )
            .is_err()
        );

        // 4. Empty provenance digest for a slot MUST be rejected.
        partial_inherited.insert(
            7,
            InheritedSlotWeight {
                source_id: 7,
                provenance: SlotProvenance::Inherited {
                    source_model_digest: String::new(),
                    source_layer: 0,
                    source_expert_id: 7,
                    source_weight_digest: String::new(),
                },
                weights: vec![0.1; 16],
            },
        );
        assert!(
            SupernetInitializer::initialize(
                InitMode::WarmStart,
                &priors,
                &partial_inherited,
                &ok_constraints,
                7
            )
            .is_err()
        );
    }
}
