//! Deterministic legal supernet/subnet sampler (`B1.03`) with canonical heldout leak protection,
//! multi-rank seed synchronization, explicit tail-padding accounting, and bit-exact resume.

use std::collections::BTreeSet;

use tensvode_core_error::{CoreError, CoreResult};

/// Canonicalized expert-set specification for a legal subnet.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SubnetSpec {
    pub subnet_id: String,
    /// Strictly sorted, duplicate-free original expert IDs.
    pub expert_ids: Vec<usize>,
    pub top_k: usize,
}

impl SubnetSpec {
    /// Constructs a canonicalized `SubnetSpec`, sorting `expert_ids` and rejecting duplicates
    /// or `expert_ids.len() < top_k`.
    pub fn try_new(
        subnet_id: impl Into<String>,
        expert_ids: &[usize],
        top_k: usize,
    ) -> CoreResult<Self> {
        if top_k == 0 {
            return Err(CoreError::Config("subnet top_k must be >= 1"));
        }
        let canonical = canonicalize_expert_combo(expert_ids)?;
        if canonical.len() < top_k {
            return Err(CoreError::Config(
                "out-of-bounds subnet: active expert count < top_k",
            ));
        }
        Ok(Self {
            subnet_id: subnet_id.into(),
            expert_ids: canonical,
            top_k,
        })
    }
}

/// Canonicalizes an expert combination to sorted unique original IDs (rejecting duplicates/empty).
pub fn canonicalize_expert_combo(ids: &[usize]) -> CoreResult<Vec<usize>> {
    if ids.is_empty() {
        return Err(CoreError::Config("expert combination cannot be empty"));
    }
    let mut set = BTreeSet::new();
    for &id in ids {
        if !set.insert(id) {
            return Err(CoreError::Config(
                "duplicate expert ID in subnet combination",
            ));
        }
    }
    Ok(set.into_iter().collect())
}

/// Policy for handling dataset tail batches smaller than `per_rank_batch * world_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailBatchPolicy {
    /// Wrap around and explicitly count repeated tail entries in `tail_padding_tokens`.
    ExplicitCountedPad,
    /// Drop incomplete tail and start next epoch cleanly at cursor 0.
    DropTail,
}

/// Weighted subnet member drawn for one logical optimization step.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedSubnetDraw {
    pub subnet: SubnetSpec,
    pub weight: f64,
    pub role: SubnetDrawRole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubnetDrawRole {
    MaxSubnet,
    MinSubnet,
    SampledLegal,
}

/// One complete deterministic logical step emitted by [`LegalSubnetSampler`].
#[derive(Clone, Debug, PartialEq)]
pub struct LogicalSubnetStep {
    pub logical_step: u64,
    pub epoch: u64,
    pub data_cursor_before: usize,
    pub data_cursor_after: usize,
    /// Per-rank sample indices for this step.
    pub batch_indices: Vec<usize>,
    /// Deduplicated `(max, min, sampled)` subnets with normalized weights (`sum == 1.0`).
    pub active_subnets: Vec<WeightedSubnetDraw>,
    /// Exact unique dataset tokens dispatched across all ranks in this logical step.
    pub step_unique_tokens: u64,
    /// Exact tail-padded / repeated tokens in this logical step (0 unless tail padded).
    pub step_tail_padding_tokens: u64,
    /// Total token-equivalents processed across all active subnets in this logical step.
    pub step_total_subnet_tokens: u64,
    /// Cumulative unique tokens consumed up to and including this step.
    pub cumulative_unique_tokens: u64,
    /// Cumulative tail-padding tokens up to and including this step.
    pub cumulative_tail_padding_tokens: u64,
}

/// Serializable checkpoint state for [`LegalSubnetSampler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LegalSubnetSamplerState {
    pub synced_seed: u64,
    pub rng_state: u64,
    pub logical_step: u64,
    pub epoch: u64,
    pub data_cursor: usize,
    pub cumulative_unique_tokens: u64,
    pub cumulative_tail_padding_tokens: u64,
    pub cumulative_subnet_tokens: u64,
}

/// Deterministic supernet/subnet + data sampler enforcing protected experts,
/// canonical heldout leak rejection, rank seed synchronization, and exact token accounting.
#[derive(Clone, Debug)]
pub struct LegalSubnetSampler {
    max_subnet: SubnetSpec,
    min_subnet: SubnetSpec,
    legal_pool: Vec<SubnetSpec>,
    protected_experts: BTreeSet<usize>,
    heldout_canonical: BTreeSet<Vec<usize>>,
    dataset_len: usize,
    rank: usize,
    world_size: usize,
    tail_policy: TailBatchPolicy,
    state: LegalSubnetSamplerState,
    permutation: Vec<usize>,
}

impl LegalSubnetSampler {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        max_subnet: SubnetSpec,
        min_subnet: SubnetSpec,
        legal_pool: Vec<SubnetSpec>,
        protected_experts: &[usize],
        heldout_combinations: &[Vec<usize>],
        dataset_len: usize,
        synced_seed: u64,
        rank: usize,
        world_size: usize,
        tail_policy: TailBatchPolicy,
    ) -> CoreResult<Self> {
        if world_size == 0 || rank >= world_size {
            return Err(CoreError::Config(
                "invalid rank / world_size in LegalSubnetSampler",
            ));
        }
        if dataset_len == 0 {
            return Err(CoreError::Config("dataset_len must be >= 1"));
        }
        let top_k = max_subnet.top_k;
        if min_subnet.top_k != top_k {
            return Err(CoreError::Config(
                "min_subnet top_k must match max_subnet top_k",
            ));
        }

        let max_set: BTreeSet<usize> = max_subnet.expert_ids.iter().copied().collect();
        let protected_set: BTreeSet<usize> = protected_experts.iter().copied().collect();
        for &p in &protected_set {
            if !max_set.contains(&p) {
                return Err(CoreError::Config(
                    "protected expert missing from max_subnet pool",
                ));
            }
        }

        let mut heldout_canonical = BTreeSet::new();
        for combo in heldout_combinations {
            let canon = canonicalize_expert_combo(combo)?;
            heldout_canonical.insert(canon);
        }

        let validate_member = |spec: &SubnetSpec| -> CoreResult<()> {
            if spec.top_k != top_k || spec.expert_ids.len() < top_k {
                return Err(CoreError::Config(
                    "subnet violates top_k or out-of-bounds expert count",
                ));
            }
            let set: BTreeSet<usize> = spec.expert_ids.iter().copied().collect();
            if !set.is_subset(&max_set) {
                return Err(CoreError::Config(
                    "subnet contains expert outside max_subnet pool",
                ));
            }
            for &p in &protected_set {
                if !set.contains(&p) {
                    return Err(CoreError::Config(
                        "subnet omits a required protected expert",
                    ));
                }
            }
            if heldout_canonical.contains(&spec.expert_ids) {
                return Err(CoreError::Config(
                    "heldout combination leakage detected in training subnet pool",
                ));
            }
            Ok(())
        };

        validate_member(&max_subnet)?;
        validate_member(&min_subnet)?;
        if legal_pool.is_empty() {
            return Err(CoreError::Config("legal_pool must contain >= 1 subnet"));
        }
        for spec in &legal_pool {
            validate_member(spec)?;
        }

        let perm = build_perm(dataset_len, synced_seed, 0);
        let rng_state = synced_seed ^ 0x517C_C1B7_2722_0A95;
        Ok(Self {
            max_subnet,
            min_subnet,
            legal_pool,
            protected_experts: protected_set,
            heldout_canonical,
            dataset_len,
            rank,
            world_size,
            tail_policy,
            state: LegalSubnetSamplerState {
                synced_seed,
                rng_state,
                logical_step: 0,
                epoch: 0,
                data_cursor: 0,
                cumulative_unique_tokens: 0,
                cumulative_tail_padding_tokens: 0,
                cumulative_subnet_tokens: 0,
            },
            permutation: perm,
        })
    }

    /// Checks whether an arbitrary (possibly unsorted/reversed) expert ID list matches a heldout combo.
    pub fn is_heldout(&self, expert_ids: &[usize]) -> CoreResult<bool> {
        let canon = canonicalize_expert_combo(expert_ids)?;
        Ok(self.heldout_canonical.contains(&canon))
    }

    /// Validates an external candidate subnet against protected, bounds, and canonical heldout rules.
    pub fn validate_candidate_combo(&self, expert_ids: &[usize]) -> CoreResult<Vec<usize>> {
        let canon = canonicalize_expert_combo(expert_ids)?;
        if canon.len() < self.max_subnet.top_k {
            return Err(CoreError::Config("candidate subnet len < top_k"));
        }
        let max_set: BTreeSet<usize> = self.max_subnet.expert_ids.iter().copied().collect();
        let set: BTreeSet<usize> = canon.iter().copied().collect();
        if !set.is_subset(&max_set) {
            return Err(CoreError::Config(
                "candidate subnet contains out-of-pool expert",
            ));
        }
        for &p in &self.protected_experts {
            if !set.contains(&p) {
                return Err(CoreError::Config(
                    "candidate subnet missing protected expert",
                ));
            }
        }
        if self.heldout_canonical.contains(&canon) {
            return Err(CoreError::Config(
                "candidate subnet matches canonical heldout combination",
            ));
        }
        Ok(canon)
    }

    #[must_use]
    pub fn snapshot(&self) -> LegalSubnetSamplerState {
        self.state.clone()
    }

    pub fn restore(&mut self, snap: LegalSubnetSamplerState) -> CoreResult<()> {
        if snap.data_cursor > self.dataset_len {
            return Err(CoreError::ArtifactCorrupted(
                "restored sampler cursor exceeds dataset_len",
            ));
        }
        self.permutation = build_perm(self.dataset_len, snap.synced_seed, snap.epoch);
        self.state = snap;
        Ok(())
    }

    /// Advances one logical step, drawing `(max_subnet, min_subnet, sampled_legal_subnet)` with
    /// deduplicated normalized weights, sharded batch indices, and exact unique + tail-padding token counts.
    pub fn next_logical_step(
        &mut self,
        per_rank_batch: usize,
        tokens_per_sample: usize,
    ) -> CoreResult<LogicalSubnetStep> {
        if per_rank_batch == 0 || tokens_per_sample == 0 {
            return Err(CoreError::Config(
                "per_rank_batch and tokens_per_sample must be >= 1",
            ));
        }
        let global_span = per_rank_batch
            .checked_mul(self.world_size)
            .ok_or(CoreError::Config("global batch span overflow"))?;

        let mut step_unique_samples = 0_usize;
        let mut step_pad_samples = 0_usize;

        if self.state.data_cursor >= self.dataset_len
            || (self.tail_policy == TailBatchPolicy::DropTail
                && self.state.data_cursor + global_span > self.dataset_len)
        {
            self.state.epoch += 1;
            self.state.data_cursor = 0;
            self.permutation =
                build_perm(self.dataset_len, self.state.synced_seed, self.state.epoch);
        }

        let cursor_before = self.state.data_cursor;
        let remaining = self.dataset_len.saturating_sub(cursor_before);
        let mut batch_indices = Vec::with_capacity(per_rank_batch);

        for slot in 0..global_span {
            let is_pad = slot >= remaining;
            if is_pad {
                step_pad_samples += 1;
            } else {
                step_unique_samples += 1;
            }
            if slot % self.world_size == self.rank {
                let perm_idx = (cursor_before + slot) % self.dataset_len;
                batch_indices.push(self.permutation[perm_idx]);
            }
        }

        if cursor_before + global_span >= self.dataset_len {
            if self.tail_policy == TailBatchPolicy::ExplicitCountedPad {
                self.state.epoch += 1;
                self.state.data_cursor = 0;
                self.permutation =
                    build_perm(self.dataset_len, self.state.synced_seed, self.state.epoch);
            } else {
                self.state.data_cursor = cursor_before + global_span;
            }
        } else {
            self.state.data_cursor = cursor_before + global_span;
        }

        // Draw sampled_legal_subnet deterministically using synced_seed RNG (identical across ranks!)
        let draw_u64 = next_splitmix(&mut self.state.rng_state);
        let picked_idx = (draw_u64 as usize) % self.legal_pool.len();
        let sampled = self.legal_pool[picked_idx].clone();

        // Combine (max, min, sampled), deduplicate by canonical expert_ids, and normalize weights to sum == 1.0
        let raw_draws = [
            (self.max_subnet.clone(), 0.40_f64, SubnetDrawRole::MaxSubnet),
            (self.min_subnet.clone(), 0.30_f64, SubnetDrawRole::MinSubnet),
            (sampled, 0.30_f64, SubnetDrawRole::SampledLegal),
        ];
        let mut deduped: Vec<WeightedSubnetDraw> = Vec::with_capacity(3);
        for (spec, w, role) in raw_draws {
            if let Some(existing) = deduped
                .iter_mut()
                .find(|d| d.subnet.expert_ids == spec.expert_ids)
            {
                existing.weight += w;
            } else {
                deduped.push(WeightedSubnetDraw {
                    subnet: spec,
                    weight: w,
                    role,
                });
            }
        }
        let w_sum: f64 = deduped.iter().map(|d| d.weight).sum();
        for d in &mut deduped {
            d.weight /= w_sum;
        }

        let step_unique_tokens = (step_unique_samples as u64) * (tokens_per_sample as u64);
        let step_tail_padding_tokens = (step_pad_samples as u64) * (tokens_per_sample as u64);
        let dispatched_tokens = step_unique_tokens + step_tail_padding_tokens;
        let step_total_subnet_tokens = dispatched_tokens * (deduped.len() as u64);

        self.state.cumulative_unique_tokens += step_unique_tokens;
        self.state.cumulative_tail_padding_tokens += step_tail_padding_tokens;
        self.state.cumulative_subnet_tokens += step_total_subnet_tokens;
        let step_num = self.state.logical_step;
        self.state.logical_step += 1;

        Ok(LogicalSubnetStep {
            logical_step: step_num,
            epoch: self.state.epoch,
            data_cursor_before: cursor_before,
            data_cursor_after: self.state.data_cursor,
            batch_indices,
            active_subnets: deduped,
            step_unique_tokens,
            step_tail_padding_tokens,
            step_total_subnet_tokens,
            cumulative_unique_tokens: self.state.cumulative_unique_tokens,
            cumulative_tail_padding_tokens: self.state.cumulative_tail_padding_tokens,
        })
    }

    #[must_use]
    pub const fn synced_seed(&self) -> u64 {
        self.state.synced_seed
    }

    #[must_use]
    pub const fn rng_state(&self) -> u64 {
        self.state.rng_state
    }
}

/// Verifies exact token accounting: `unique_tokens + tail_padding_tokens == raw_dispatched_tokens`.
/// Rejects uncounted tail repetition!
pub fn verify_token_accounting(
    raw_dispatched_tokens: u64,
    unique_tokens: u64,
    tail_padding_tokens: u64,
) -> CoreResult<()> {
    if unique_tokens.checked_add(tail_padding_tokens) != Some(raw_dispatched_tokens) {
        return Err(CoreError::NumericalFault(
            "uncounted tail repetition or token accounting mismatch",
        ));
    }
    Ok(())
}

/// Verifies all cooperating ranks share identical subnet RNG seed & state so no rank split occurs.
pub fn verify_rank_seed_sync(samplers: &[&LegalSubnetSampler]) -> CoreResult<()> {
    let Some(first) = samplers.first() else {
        return Err(CoreError::Config("empty rank sampler slice"));
    };
    for s in &samplers[1..] {
        if s.synced_seed() != first.synced_seed() || s.rng_state() != first.rng_state() {
            return Err(CoreError::Config(
                "rank subnet sampler seed/RNG state diverged",
            ));
        }
    }
    Ok(())
}

fn next_splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_perm(n: usize, seed: u64, epoch: u64) -> Vec<usize> {
    let mut arr: Vec<usize> = (0..n).collect();
    let mut s = seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for i in (1..n).rev() {
        let r = next_splitmix(&mut s) as usize;
        arr.swap(i, r % (i + 1));
    }
    arr
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn fixture_specs() -> (SubnetSpec, SubnetSpec, Vec<SubnetSpec>) {
        let max_s = SubnetSpec::try_new("full", &[0, 2, 4, 7], 2).unwrap();
        let min_s = SubnetSpec::try_new("min", &[0, 2], 2).unwrap();
        let pool = vec![
            SubnetSpec::try_new("s_02", &[0, 2], 2).unwrap(),
            SubnetSpec::try_new("s_24", &[2, 4], 2).unwrap(),
            SubnetSpec::try_new("s_247", &[2, 4, 7], 2).unwrap(),
            SubnetSpec::try_new("s_0247", &[0, 2, 4, 7], 2).unwrap(),
        ];
        (max_s, min_s, pool)
    }

    #[test]
    fn t_b1_03_pos() {
        let (max_s, min_s, pool) = fixture_specs();
        // Heldout [7, 2] given reversed -> canonicalized to [2, 7]!
        let heldout = vec![vec![7, 2]];
        let seed = 0xCAFE_BABE_1234_u64;

        let mut r0 = LegalSubnetSampler::try_new(
            max_s.clone(),
            min_s.clone(),
            pool.clone(),
            &[2],
            &heldout,
            10, // not divisible by global_span=4 -> exercises ExplicitCountedPad!
            seed,
            0,
            2,
            TailBatchPolicy::ExplicitCountedPad,
        )
        .unwrap();
        let mut r1 = LegalSubnetSampler::try_new(
            max_s.clone(),
            min_s.clone(),
            pool.clone(),
            &[2],
            &heldout,
            10,
            seed,
            1,
            2,
            TailBatchPolicy::ExplicitCountedPad,
        )
        .unwrap();

        assert!(r0.is_heldout(&[2, 7]).unwrap());
        assert!(r0.is_heldout(&[7, 2]).unwrap());

        let mut snap_at_5 = None;
        let mut steps_a = Vec::new();
        for step_idx in 0..10 {
            verify_rank_seed_sync(&[&r0, &r1]).unwrap();
            let s0 = r0.next_logical_step(2, 16).unwrap();
            let s1 = r1.next_logical_step(2, 16).unwrap();
            // Both ranks draw identical subnets and normalized weights summing to 1.0!
            assert_eq!(s0.active_subnets, s1.active_subnets);
            let w_sum: f64 = s0.active_subnets.iter().map(|d| d.weight).sum();
            assert!((w_sum - 1.0).abs() < 1e-12);
            // Every active subnet contains protected expert 2 and never heldout [2, 7]
            for draw in &s0.active_subnets {
                assert!(draw.subnet.expert_ids.contains(&2));
                assert_ne!(draw.subnet.expert_ids, vec![2, 7]);
            }
            // Exact token accounting matches dispatched = 4 samples * 16 tokens = 64
            verify_token_accounting(64, s0.step_unique_tokens, s0.step_tail_padding_tokens)
                .unwrap();
            if step_idx == 4 {
                snap_at_5 = Some(r0.snapshot());
            }
            steps_a.push(s0);
        }
        // Tail padding must have been observed and counted on dataset_len=10, global_span=4!
        assert!(steps_a.last().unwrap().cumulative_tail_padding_tokens > 0);
        assert!(steps_a.last().unwrap().cumulative_unique_tokens > 0);

        // Checkpoint restart at step 5 reproduces steps 5..10 bit-identically!
        let mut resumed = LegalSubnetSampler::try_new(
            max_s,
            min_s,
            pool,
            &[2],
            &heldout,
            10,
            seed,
            0,
            2,
            TailBatchPolicy::ExplicitCountedPad,
        )
        .unwrap();
        resumed.restore(snap_at_5.unwrap()).unwrap();
        for expected in &steps_a[5..10] {
            let actual = resumed.next_logical_step(2, 16).unwrap();
            assert_eq!(&actual, expected);
        }
    }

    #[test]
    fn t_b1_03_neg() {
        let (max_s, min_s, pool) = fixture_specs();

        // 1. Out-of-bounds subnet (len < k) rejected
        assert!(SubnetSpec::try_new("too_small", &[2], 2).is_err());

        // 2. Missing protected expert rejected
        let no_prot = SubnetSpec::try_new("no_prot", &[0, 4], 2).unwrap();
        assert!(
            LegalSubnetSampler::try_new(
                max_s.clone(),
                no_prot,
                pool.clone(),
                &[2],
                &[],
                10,
                1,
                0,
                1,
                TailBatchPolicy::ExplicitCountedPad,
            )
            .is_err()
        );

        // 3. Reversed-order heldout combination leakage rejected!
        let leaked_pool = vec![SubnetSpec::try_new("leaked", &[7, 2], 2).unwrap()];
        assert!(
            LegalSubnetSampler::try_new(
                max_s.clone(),
                min_s.clone(),
                leaked_pool,
                &[2],
                &[vec![2, 7]],
                10,
                1,
                0,
                1,
                TailBatchPolicy::ExplicitCountedPad,
            )
            .is_err()
        );

        let sampler = LegalSubnetSampler::try_new(
            max_s.clone(),
            min_s.clone(),
            pool.clone(),
            &[2],
            &[vec![2, 7]],
            10,
            1,
            0,
            2,
            TailBatchPolicy::ExplicitCountedPad,
        )
        .unwrap();
        assert!(sampler.validate_candidate_combo(&[7, 2]).is_err());
        assert!(sampler.validate_candidate_combo(&[0, 99]).is_err());

        // 4. Uncounted tail repetition rejected by token accounting audit!
        assert!(verify_token_accounting(64, 32, 0).is_err());

        // 5. Diverged rank seed rejected!
        let diverged = LegalSubnetSampler::try_new(
            max_s,
            min_s,
            pool,
            &[2],
            &[vec![2, 7]],
            10,
            2, // different seed!
            1,
            2,
            TailBatchPolicy::ExplicitCountedPad,
        )
        .unwrap();
        assert!(verify_rank_seed_sync(&[&sampler, &diverged]).is_err());
    }
}
