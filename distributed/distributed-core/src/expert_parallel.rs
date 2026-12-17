//! Independent Tensor Parallelism (`TP`) verifier and full Expert Parallelism (`EP`)
//! all-to-all dispatch / local expert execution / inverse-permutation combine engine (`A3.09`).
//!
//! Tensor parallelism (`TensorParallelSlicePlan`) and expert parallelism (`ExpertParallelEngine`)
//! are strictly separated subsystems: TP shards dense column/row weights and sum-reduces partial
//! outputs, whereas EP maps global `source_expert_id`s onto owner ranks, exchanges variable-length
//! token counts, scatters routed tokens with a deterministic permutation table, executes local
//! experts (including 0-token empty ranks), combines outputs via inverse permutation in
//! deterministic source-expert order, verifies global routing conservation
//! (`sum_ranks(local_hits) == total_valid_tokens * k`), and commits/rolls back atomically across
//! all ranks (`EpStepTransaction`).

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Injectable or observed distributed step failure triggering full-cluster atomic rollback (`A3.09`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DistributedStepFault {
    RankDivergence {
        rank: usize,
        expected_digest: u64,
        actual_digest: u64,
    },
    CommInterrupted {
        src_rank: usize,
        dst_rank: usize,
        stage: &'static str,
    },
    LocalComputeFault {
        rank: usize,
        expert_id: u32,
    },
    FinalSyncFailed {
        failed_rank: usize,
    },
}

impl DistributedStepFault {
    fn into_core_error(self) -> CoreError {
        match self {
            Self::RankDivergence {
                rank,
                expected_digest,
                actual_digest,
            } => CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                "",
                Some(format!("distributed.rank.{rank}")),
                Some("control_digest".to_string()),
                format!("{expected_digest:#x}"),
                format!("{actual_digest:#x}"),
                "abort all ranks atomically when any rank diverges on step control state",
            )),
            Self::CommInterrupted {
                src_rank,
                dst_rank,
                stage,
            } => CoreError::IoError(format!(
                "distributed all-to-all comm interrupted at stage `{stage}` ({src_rank} -> {dst_rank})"
            )),
            Self::LocalComputeFault { rank, expert_id } => {
                CoreError::InvalidLayout(if rank == usize::MAX && expert_id == u32::MAX {
                    "local expert execution fault"
                } else {
                    "distributed local expert compute fault triggered full-cluster rollback"
                })
            }
            Self::FinalSyncFailed { failed_rank } => CoreError::IoError(format!(
                "distributed final cross-rank synchronization failed on rank {failed_rank}"
            )),
        }
    }
}

/// Megatron-style column/row Tensor Parallelism slicing & parity verifier (`A3.09`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorParallelSlicePlan {
    pub tp_size: usize,
    pub in_dim: usize,
    pub mid_dim: usize,
    pub out_dim: usize,
    pub shard_ranges: Vec<(usize, usize)>,
}

/// Committed per-rank state tracked by [`TpStepTransaction`].
#[derive(Clone, Debug, PartialEq)]
pub struct TpRankCommittedState {
    pub rank: usize,
    pub committed_epoch: u64,
    pub last_output: Vec<f32>,
}

/// Transactional multi-rank TP step coordinator enforcing all-or-nothing commit semantics.
#[derive(Clone, Debug, PartialEq)]
pub struct TpStepTransaction {
    plan: TensorParallelSlicePlan,
    committed: Vec<TpRankCommittedState>,
    rollback_count: u64,
}

impl TensorParallelSlicePlan {
    /// Builds a validated TP slicing plan splitting `mid_dim` evenly across `tp_size` ranks.
    pub fn new(tp_size: usize, in_dim: usize, mid_dim: usize, out_dim: usize) -> CoreResult<Self> {
        if tp_size == 0 || in_dim == 0 || mid_dim == 0 || out_dim == 0 {
            return Err(CoreError::Config(
                "TensorParallelSlicePlan requires non-zero tp_size and matrix dimensions",
            ));
        }
        if !mid_dim.is_multiple_of(tp_size) {
            return Err(CoreError::Config(
                "TensorParallelSlicePlan requires mid_dim divisible by tp_size",
            ));
        }
        let local_mid = mid_dim / tp_size;
        let shard_ranges = (0..tp_size).map(|r| (r * local_mid, local_mid)).collect();
        Ok(Self {
            tp_size,
            in_dim,
            mid_dim,
            out_dim,
            shard_ranges,
        })
    }

    /// Builds a quantized group-aligned TP slicing plan directly from a validated
    /// [`crate::QuantShardingPlan`] (guaranteeing `lcm(group_size, block_elems)` alignment, `A4-H4`).
    pub fn from_quant_sharding_plan(
        qplan: &crate::QuantShardingPlan,
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Self> {
        if qplan.slices.is_empty() || in_dim == 0 || out_dim == 0 {
            return Err(CoreError::Config(
                "QuantShardingPlan must contain at least one slice and non-zero dims",
            ));
        }
        let mut mid_dim = 0_usize;
        let mut shard_ranges = Vec::with_capacity(qplan.slices.len());
        for s in &qplan.slices {
            let start = usize::try_from(s.offset)
                .map_err(|_| CoreError::InvalidLayout("shard offset exceeds usize"))?;
            let len = usize::try_from(s.len)
                .map_err(|_| CoreError::InvalidLayout("shard len exceeds usize"))?;
            shard_ranges.push((start, len));
            mid_dim = mid_dim.saturating_add(len);
        }
        Ok(Self {
            tp_size: qplan.slices.len(),
            in_dim,
            mid_dim,
            out_dim,
            shard_ranges,
        })
    }

    /// Reduces descaled rank-local Split-K quantized partials with single-application bias via
    /// [`crate::split_k_descaled_reduce`] (`A4-H4`).
    pub fn reduce_quant_split_k_partials(
        &self,
        partials_per_rank: &[Vec<f32>],
        bias: Option<&[f32]>,
    ) -> CoreResult<crate::SplitKReductionOutcome> {
        if partials_per_rank.len() != self.tp_size {
            return Err(CoreError::Config(
                "Split-K partial rank count must match tp_size",
            ));
        }
        crate::split_k_descaled_reduce(partials_per_rank, bias, self.out_dim)
    }

    /// Extracts column-parallel slice `[in_dim, local_mid]` from row-major `[in_dim, mid_dim]`.
    pub fn slice_col_weight(&self, w_in_mid: &[f32], rank: usize) -> CoreResult<Vec<f32>> {
        if w_in_mid.len() != self.in_dim * self.mid_dim {
            return Err(CoreError::InvalidLayout(
                "TensorParallelSlicePlan column weight length mismatch",
            ));
        }
        let &(col_start, col_len) = self
            .shard_ranges
            .get(rank)
            .ok_or(CoreError::Config("TP rank out of bounds"))?;
        let mut out = Vec::with_capacity(self.in_dim * col_len);
        for row in 0..self.in_dim {
            let base = row * self.mid_dim + col_start;
            out.extend_from_slice(&w_in_mid[base..base + col_len]);
        }
        Ok(out)
    }

    /// Extracts row-parallel slice `[local_mid, out_dim]` from row-major `[mid_dim, out_dim]`.
    pub fn slice_row_weight(&self, w_mid_out: &[f32], rank: usize) -> CoreResult<Vec<f32>> {
        if w_mid_out.len() != self.mid_dim * self.out_dim {
            return Err(CoreError::InvalidLayout(
                "TensorParallelSlicePlan row weight length mismatch",
            ));
        }
        let &(row_start, row_len) = self
            .shard_ranges
            .get(rank)
            .ok_or(CoreError::Config("TP rank out of bounds"))?;
        let base = row_start * self.out_dim;
        Ok(w_mid_out[base..base + row_len * self.out_dim].to_vec())
    }

    /// Single-rank dense reference computing `(x * W_col) * W_row` in `f64` accumulation -> `f32`.
    pub fn execute_single_rank_reference(
        &self,
        x: &[f32],
        w_col: &[f32],
        w_row: &[f32],
    ) -> CoreResult<Vec<f32>> {
        if x.len() != self.in_dim
            || w_col.len() != self.in_dim * self.mid_dim
            || w_row.len() != self.mid_dim * self.out_dim
        {
            return Err(CoreError::InvalidLayout(
                "TensorParallelSlicePlan single-rank reference dimension mismatch",
            ));
        }
        let mut mid = vec![0.0_f32; self.mid_dim];
        for (c, dst) in mid.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (r, &xv) in x.iter().enumerate() {
                acc += f64::from(xv) * f64::from(w_col[r * self.mid_dim + c]);
            }
            *dst = acc as f32;
        }
        let mut out = vec![0.0_f32; self.out_dim];
        for (c, dst) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (r, &mv) in mid.iter().enumerate() {
                acc += f64::from(mv) * f64::from(w_row[r * self.out_dim + c]);
            }
            *dst = acc as f32;
        }
        Ok(out)
    }

    /// Executes column-parallel then row-parallel sharded matmuls across all `tp_size` ranks
    /// followed by deterministic sum-reduce. Rejects divergent per-rank inputs before reduce.
    pub fn execute_tp_sum_reduce(
        &self,
        x_per_rank: &[&[f32]],
        w_col: &[f32],
        w_row: &[f32],
    ) -> CoreResult<Vec<f32>> {
        if x_per_rank.len() != self.tp_size {
            return Err(CoreError::InvalidLayout(
                "TensorParallelSlicePlan x_per_rank count must equal tp_size",
            ));
        }
        let x0 = x_per_rank[0];
        if x0.len() != self.in_dim {
            return Err(CoreError::InvalidLayout(
                "TensorParallelSlicePlan input vector length mismatch",
            ));
        }
        for (rank, &xr) in x_per_rank.iter().enumerate().skip(1) {
            if xr.len() != x0.len()
                || xr
                    .iter()
                    .zip(x0.iter())
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(DistributedStepFault::RankDivergence {
                    rank,
                    expected_digest: hash_f32_slice(x0),
                    actual_digest: hash_f32_slice(xr),
                }
                .into_core_error());
            }
        }
        let mut sum_acc = vec![0.0_f64; self.out_dim];
        for rank in 0..self.tp_size {
            let local_mid = self.shard_ranges[rank].1;
            let wc = self.slice_col_weight(w_col, rank)?;
            let wr = self.slice_row_weight(w_row, rank)?;
            let mut h_local = vec![0.0_f32; local_mid];
            for (c, dst) in h_local.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (r, &xv) in x0.iter().enumerate() {
                    acc += f64::from(xv) * f64::from(wc[r * local_mid + c]);
                }
                *dst = acc as f32;
            }
            for (c, dst) in sum_acc.iter_mut().enumerate() {
                let mut partial = 0.0_f64;
                for (r, &hv) in h_local.iter().enumerate() {
                    partial += f64::from(hv) * f64::from(wr[r * self.out_dim + c]);
                }
                *dst += partial;
            }
        }
        Ok(sum_acc.into_iter().map(|v| v as f32).collect())
    }

    /// Verifies multi-rank TP sum-reduce matches the single-rank dense reference within `tol`.
    pub fn verify_parity(
        &self,
        x: &[f32],
        w_col: &[f32],
        w_row: &[f32],
        tol: f32,
    ) -> CoreResult<f32> {
        let dense = self.execute_single_rank_reference(x, w_col, w_row)?;
        let replicated: Vec<&[f32]> = vec![x; self.tp_size];
        let tp = self.execute_tp_sum_reduce(&replicated, w_col, w_row)?;
        let mut max_diff = 0.0_f32;
        for (&a, &b) in dense.iter().zip(tp.iter()) {
            if !a.is_finite() || !b.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite value detected in TP parity verification",
                ));
            }
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        if max_diff > tol {
            return Err(CoreError::NumericalFault(
                "TP sum-reduce output exceeded parity tolerance against single-rank dense reference",
            ));
        }
        Ok(max_diff)
    }
}

impl TpStepTransaction {
    #[must_use]
    pub fn new(plan: TensorParallelSlicePlan) -> Self {
        let committed = (0..plan.tp_size)
            .map(|rank| TpRankCommittedState {
                rank,
                committed_epoch: 0,
                last_output: Vec::new(),
            })
            .collect();
        Self {
            plan,
            committed,
            rollback_count: 0,
        }
    }

    #[must_use]
    pub fn committed_states(&self) -> &[TpRankCommittedState] {
        &self.committed
    }

    #[must_use]
    pub const fn rollback_count(&self) -> u64 {
        self.rollback_count
    }

    /// Executes a transactional TP step across all ranks; on rank divergence, comm interruption,
    /// or final sync failure, rolls back EVERY rank with zero committed state mutation.
    pub fn execute_step(
        &mut self,
        epoch: u64,
        x_per_rank: &[&[f32]],
        w_col: &[f32],
        w_row: &[f32],
        injected_fault: Option<DistributedStepFault>,
    ) -> CoreResult<Vec<f32>> {
        if let Some(fault @ DistributedStepFault::RankDivergence { .. }) = injected_fault {
            self.rollback_count = self.rollback_count.saturating_add(1);
            return Err(fault.into_core_error());
        }
        let staged = match self.plan.execute_tp_sum_reduce(x_per_rank, w_col, w_row) {
            Ok(out) => out,
            Err(err) => {
                self.rollback_count = self.rollback_count.saturating_add(1);
                return Err(err);
            }
        };
        if let Some(fault) = injected_fault {
            self.rollback_count = self.rollback_count.saturating_add(1);
            return Err(fault.into_core_error());
        }
        for state in &mut self.committed {
            state.committed_epoch = epoch;
            state.last_output = staged.clone();
        }
        Ok(staged)
    }
}

/// Physical owner location of one global MoE expert inside an Expert Parallel group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExpertOwnerLocation {
    pub owner_rank: usize,
    pub local_slot: usize,
}

/// Deterministic ownership map translating global `source_expert_id` -> `(owner_rank, local_slot)`.
/// Explicitly supports uneven mappings and empty ranks (ranks with 0 local experts or 0 tokens).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertOwnerMap {
    ep_world_size: usize,
    expert_to_owner: Vec<ExpertOwnerLocation>,
    rank_experts: Vec<Vec<u32>>,
}

impl ExpertOwnerMap {
    /// Contiguously partitions `num_experts` across `ep_world_size` ranks (`ep_world_size >= 1`).
    pub fn contiguous(num_experts: usize, ep_world_size: usize) -> CoreResult<Self> {
        if num_experts == 0 || ep_world_size == 0 {
            return Err(CoreError::Config(
                "ExpertOwnerMap requires num_experts >= 1 and ep_world_size >= 1",
            ));
        }
        let base = num_experts / ep_world_size;
        let rem = num_experts % ep_world_size;
        let mut owners = Vec::with_capacity(num_experts);
        for rank in 0..ep_world_size {
            let count = base + usize::from(rank < rem);
            for _ in 0..count {
                owners.push(rank);
            }
        }
        Self::from_assignments(ep_world_size, owners)
    }

    /// Builds an ownership map from explicit per-expert `owner_rank` assignments.
    /// Ranks not referenced in `owners` validly own 0 local experts (empty ranks).
    pub fn from_assignments(ep_world_size: usize, owners: Vec<usize>) -> CoreResult<Self> {
        if ep_world_size == 0 || owners.is_empty() {
            return Err(CoreError::Config(
                "ExpertOwnerMap requires non-zero ep_world_size and at least one expert",
            ));
        }
        let mut rank_experts = vec![Vec::new(); ep_world_size];
        let mut expert_to_owner = Vec::with_capacity(owners.len());
        for (eid, owner_rank) in owners.into_iter().enumerate() {
            if owner_rank >= ep_world_size {
                return Err(CoreError::Config(
                    "ExpertOwnerMap owner_rank exceeds ep_world_size",
                ));
            }
            let local_slot = rank_experts[owner_rank].len();
            rank_experts[owner_rank].push(eid as u32);
            expert_to_owner.push(ExpertOwnerLocation {
                owner_rank,
                local_slot,
            });
        }
        Ok(Self {
            ep_world_size,
            expert_to_owner,
            rank_experts,
        })
    }

    #[must_use]
    pub const fn ep_world_size(&self) -> usize {
        self.ep_world_size
    }

    #[must_use]
    pub fn num_experts(&self) -> usize {
        self.expert_to_owner.len()
    }

    #[must_use]
    pub fn local_expert_count(&self, rank: usize) -> usize {
        self.rank_experts.get(rank).map_or(0, Vec::len)
    }

    #[must_use]
    pub fn global_expert_id(&self, rank: usize, local_slot: usize) -> Option<u32> {
        self.rank_experts
            .get(rank)
            .and_then(|v| v.get(local_slot))
            .copied()
    }

    pub fn owner_of(&self, source_expert_id: u32) -> CoreResult<ExpertOwnerLocation> {
        self.expert_to_owner
            .get(source_expert_id as usize)
            .copied()
            .ok_or(CoreError::InvalidLayout(
                "ExpertOwnerMap source_expert_id out of bounds",
            ))
    }
}

/// Top-k routing specification for one token on its originating rank.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenRouteAssignment {
    pub source_rank: usize,
    pub local_token_idx: usize,
    /// Ordered `(source_expert_id, router_weight)` top-k routes for this token.
    pub routes: Vec<(u32, f32)>,
    /// Invalid/masked padding tokens are skipped from routing while preserving output length.
    pub valid: bool,
}

/// Local batch held by one rank entering an EP all-to-all step.
#[derive(Clone, Debug, PartialEq)]
pub struct RankLocalBatch {
    pub rank: usize,
    pub hidden_dim: usize,
    pub tokens: Vec<Vec<f32>>,
    pub assignments: Vec<TokenRouteAssignment>,
    pub control_digest: u64,
}

/// Result of Step 1 (`exchange_token_counts`): variable-length all-to-all send/recv counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpCountExchange {
    pub ep_world_size: usize,
    pub top_k: usize,
    pub send_counts: Vec<Vec<usize>>,
    pub recv_counts: Vec<Vec<usize>>,
    pub recv_totals: Vec<usize>,
    pub total_valid_tokens: usize,
    pub total_routed_assignments: usize,
}

/// One deterministic scatter/gather permutation entry bridging source token and owner rank slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpPermutationEntry {
    pub source_rank: usize,
    pub local_token_idx: usize,
    pub k_slot: usize,
    pub source_expert_id: u32,
    pub router_weight: f32,
    pub owner_rank: usize,
    pub local_slot: usize,
    pub dispatched_idx: usize,
}

/// One routed token activation delivered to its expert owner rank.
#[derive(Clone, Debug, PartialEq)]
pub struct EpDispatchedItem {
    pub source_expert_id: u32,
    pub local_slot: usize,
    pub permutation_idx: usize,
    pub hidden: Vec<f32>,
}

/// Variable-length bucket of tokens dispatched to one owner rank (empty for 0-token ranks).
#[derive(Clone, Debug, PartialEq)]
pub struct EpDispatchedRankBucket {
    pub owner_rank: usize,
    pub items: Vec<EpDispatchedItem>,
}

/// Full output of Step 2 (`dispatch_tokens_variable`): per-rank buckets and permutation table.
#[derive(Clone, Debug, PartialEq)]
pub struct EpDispatchPlan {
    pub counts: EpCountExchange,
    pub hidden_dim: usize,
    pub tokens_per_source_rank: Vec<usize>,
    pub buckets: Vec<EpDispatchedRankBucket>,
    pub permutation: Vec<EpPermutationEntry>,
}

/// Per-rank expert outputs produced during Step 3 (local expert execution).
#[derive(Clone, Debug, PartialEq)]
pub struct EpLocalRankOutput {
    pub owner_rank: usize,
    pub local_hits: usize,
    pub outputs: Vec<(usize, Vec<f32>)>,
}

/// Conservation & balance metrics for one completed EP step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpStepStats {
    pub local_hits_per_rank: Vec<usize>,
    pub total_valid_tokens: usize,
    pub top_k: usize,
    pub route_conservation_ok: bool,
    pub empty_ranks: Vec<usize>,
}

/// Full output of Step 4 (`combine_with_inverse_permutation`).
#[derive(Clone, Debug, PartialEq)]
pub struct EpCombineOutcome {
    pub per_rank_outputs: Vec<Vec<Vec<f32>>>,
    pub stats: EpStepStats,
}

/// Committed per-rank state maintained by [`EpStepTransaction`].
#[derive(Clone, Debug, PartialEq)]
pub struct EpRankCommittedState {
    pub rank: usize,
    pub committed_epoch: u64,
    pub committed_tokens: usize,
    pub last_outputs: Vec<Vec<f32>>,
}

/// Full Expert Parallelism engine implementing all-to-all count exchange, variable-length
/// dispatch, empty-rank-safe local expert execution, and deterministic inverse-permutation
/// combine (`A3.09`).
#[derive(Clone, Debug)]
pub struct ExpertParallelEngine {
    owner_map: ExpertOwnerMap,
    top_k: usize,
}

impl ExpertParallelEngine {
    pub fn new(owner_map: ExpertOwnerMap, top_k: usize) -> CoreResult<Self> {
        if top_k == 0 || top_k > owner_map.num_experts() {
            return Err(CoreError::Config(
                "ExpertParallelEngine requires 1 <= top_k <= num_experts",
            ));
        }
        Ok(Self { owner_map, top_k })
    }

    #[must_use]
    pub const fn owner_map(&self) -> &ExpertOwnerMap {
        &self.owner_map
    }

    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    /// Validates cross-rank control digest consensus and batch structural invariants.
    pub fn validate_batches(&self, batches: &[RankLocalBatch]) -> CoreResult<usize> {
        let world = self.owner_map.ep_world_size();
        if batches.len() != world {
            return Err(CoreError::InvalidLayout(
                "ExpertParallelEngine batch count does not match ep_world_size",
            ));
        }
        let expected_digest = batches[0].control_digest;
        let hidden_dim = batches[0].hidden_dim;
        if hidden_dim == 0 {
            return Err(CoreError::Config(
                "ExpertParallelEngine requires non-zero hidden_dim",
            ));
        }
        for (idx, b) in batches.iter().enumerate() {
            if b.rank != idx {
                return Err(CoreError::InvalidLayout(
                    "ExpertParallelEngine batch rank ordering mismatch",
                ));
            }
            if b.hidden_dim != hidden_dim {
                return Err(CoreError::InvalidLayout(
                    "ExpertParallelEngine hidden_dim differs across ranks",
                ));
            }
            if b.control_digest != expected_digest {
                return Err(DistributedStepFault::RankDivergence {
                    rank: idx,
                    expected_digest,
                    actual_digest: b.control_digest,
                }
                .into_core_error());
            }
            if b.tokens.len() != b.assignments.len() {
                return Err(CoreError::InvalidLayout(
                    "ExpertParallelEngine tokens and assignments length mismatch",
                ));
            }
            for (tok_idx, (tok, assign)) in b.tokens.iter().zip(b.assignments.iter()).enumerate() {
                if tok.len() != hidden_dim {
                    return Err(CoreError::InvalidLayout(
                        "ExpertParallelEngine token vector length mismatch",
                    ));
                }
                if assign.source_rank != idx || assign.local_token_idx != tok_idx {
                    return Err(CoreError::InvalidLayout(
                        "ExpertParallelEngine assignment source coordinates mismatch",
                    ));
                }
                if assign.valid {
                    if assign.routes.len() != self.top_k {
                        return Err(CoreError::InvalidLayout(
                            "ExpertParallelEngine valid token routes length != top_k",
                        ));
                    }
                    for &(eid, w) in &assign.routes {
                        if !w.is_finite() {
                            return Err(CoreError::NumericalFault(
                                "non-finite router weight in EP assignment",
                            ));
                        }
                        let _ = self.owner_map.owner_of(eid)?;
                    }
                }
            }
        }
        Ok(hidden_dim)
    }

    /// Step 1: All-to-all variable-length routed token count exchange across ranks.
    pub fn exchange_token_counts(&self, batches: &[RankLocalBatch]) -> CoreResult<EpCountExchange> {
        let _ = self.validate_batches(batches)?;
        let world = self.owner_map.ep_world_size();
        let mut send_counts = vec![vec![0_usize; world]; world];
        let mut total_valid_tokens = 0_usize;
        let mut total_routed_assignments = 0_usize;

        for b in batches {
            for assign in &b.assignments {
                if !assign.valid {
                    continue;
                }
                total_valid_tokens += 1;
                for &(eid, _) in &assign.routes {
                    let loc = self.owner_map.owner_of(eid)?;
                    send_counts[b.rank][loc.owner_rank] += 1;
                    total_routed_assignments += 1;
                }
            }
        }

        let mut recv_counts = vec![vec![0_usize; world]; world];
        let mut recv_totals = vec![0_usize; world];
        for src in 0..world {
            for dst in 0..world {
                let c = send_counts[src][dst];
                recv_counts[dst][src] = c;
                recv_totals[dst] += c;
            }
        }
        if total_routed_assignments != total_valid_tokens * self.top_k {
            return Err(CoreError::NumericalFault(
                "EP count exchange violated global route conservation",
            ));
        }

        Ok(EpCountExchange {
            ep_world_size: world,
            top_k: self.top_k,
            send_counts,
            recv_counts,
            recv_totals,
            total_valid_tokens,
            total_routed_assignments,
        })
    }

    /// Step 2: Variable-length token scatter to expert owner ranks with deterministic permutation table.
    pub fn dispatch_tokens_variable(
        &self,
        batches: &[RankLocalBatch],
    ) -> CoreResult<EpDispatchPlan> {
        let hidden_dim = self.validate_batches(batches)?;
        let counts = self.exchange_token_counts(batches)?;
        let world = self.owner_map.ep_world_size();
        let tokens_per_source_rank: Vec<usize> = batches.iter().map(|b| b.tokens.len()).collect();

        // Collect all valid routed items and sort deterministically by owner/slot/source order.
        let mut raw_entries: Vec<EpPermutationEntry> =
            Vec::with_capacity(counts.total_routed_assignments);
        for b in batches {
            for assign in &b.assignments {
                if !assign.valid {
                    continue;
                }
                for (k_slot, &(eid, weight)) in assign.routes.iter().enumerate() {
                    let loc = self.owner_map.owner_of(eid)?;
                    raw_entries.push(EpPermutationEntry {
                        source_rank: assign.source_rank,
                        local_token_idx: assign.local_token_idx,
                        k_slot,
                        source_expert_id: eid,
                        router_weight: weight,
                        owner_rank: loc.owner_rank,
                        local_slot: loc.local_slot,
                        dispatched_idx: 0,
                    });
                }
            }
        }
        raw_entries.sort_by_key(|e| {
            (
                e.owner_rank,
                e.local_slot,
                e.source_rank,
                e.local_token_idx,
                e.k_slot,
            )
        });

        let mut buckets: Vec<EpDispatchedRankBucket> = (0..world)
            .map(|owner_rank| EpDispatchedRankBucket {
                owner_rank,
                items: Vec::with_capacity(counts.recv_totals[owner_rank]),
            })
            .collect();

        for (perm_idx, entry) in raw_entries.iter_mut().enumerate() {
            let bucket = &mut buckets[entry.owner_rank];
            entry.dispatched_idx = bucket.items.len();
            let hidden = batches[entry.source_rank].tokens[entry.local_token_idx].clone();
            bucket.items.push(EpDispatchedItem {
                source_expert_id: entry.source_expert_id,
                local_slot: entry.local_slot,
                permutation_idx: perm_idx,
                hidden,
            });
        }

        for (rank, bucket) in buckets.iter().enumerate() {
            if bucket.items.len() != counts.recv_totals[rank] {
                return Err(CoreError::InvalidLayout(
                    "EP variable dispatch bucket count mismatch against count exchange",
                ));
            }
        }

        Ok(EpDispatchPlan {
            counts,
            hidden_dim,
            tokens_per_source_rank,
            buckets,
            permutation: raw_entries,
        })
    }

    /// Step 3: Local expert execution per rank (explicitly handling 0-token empty ranks cleanly).
    pub fn execute_local_experts<F>(
        &self,
        plan: &EpDispatchPlan,
        mut expert_fn: F,
    ) -> CoreResult<Vec<EpLocalRankOutput>>
    where
        F: FnMut(usize, u32, usize, &[f32]) -> CoreResult<Vec<f32>>,
    {
        let mut results = Vec::with_capacity(plan.buckets.len());
        for bucket in &plan.buckets {
            if bucket.items.is_empty() {
                results.push(EpLocalRankOutput {
                    owner_rank: bucket.owner_rank,
                    local_hits: 0,
                    outputs: Vec::new(),
                });
                continue;
            }
            let mut rank_outs = Vec::with_capacity(bucket.items.len());
            for item in &bucket.items {
                let y = expert_fn(
                    bucket.owner_rank,
                    item.source_expert_id,
                    item.local_slot,
                    &item.hidden,
                )?;
                if y.len() != plan.hidden_dim {
                    return Err(CoreError::InvalidLayout(
                        "EP local expert output length does not match hidden_dim",
                    ));
                }
                if !y.iter().all(|v| v.is_finite()) {
                    return Err(CoreError::NumericalFault(
                        "EP local expert produced non-finite output",
                    ));
                }
                rank_outs.push((item.permutation_idx, y));
            }
            results.push(EpLocalRankOutput {
                owner_rank: bucket.owner_rank,
                local_hits: rank_outs.len(),
                outputs: rank_outs,
            });
        }
        Ok(results)
    }

    /// Step 4: Inverse-permutation scatter & deterministic weighted combine in source-expert order,
    /// enforcing global route conservation (`sum_ranks(local_hits) == total_valid_tokens * k`).
    pub fn combine_with_inverse_permutation(
        &self,
        plan: &EpDispatchPlan,
        local_outputs: &[EpLocalRankOutput],
    ) -> CoreResult<EpCombineOutcome> {
        let world = self.owner_map.ep_world_size();
        if local_outputs.len() != world {
            return Err(CoreError::InvalidLayout(
                "EP combine local_outputs count does not match ep_world_size",
            ));
        }

        let mut local_hits_per_rank = vec![0_usize; world];
        let mut empty_ranks = Vec::new();
        let mut by_perm: Vec<Option<Vec<f32>>> = vec![None; plan.permutation.len()];
        for (rank_idx, rank_out) in local_outputs.iter().enumerate() {
            if rank_out.owner_rank != rank_idx {
                return Err(CoreError::InvalidLayout(
                    "EP combine owner_rank ordering mismatch",
                ));
            }
            local_hits_per_rank[rank_idx] = rank_out.local_hits;
            if rank_out.local_hits == 0 {
                empty_ranks.push(rank_idx);
            }
            for (perm_idx, vec_out) in &rank_out.outputs {
                let slot = by_perm.get_mut(*perm_idx).ok_or(CoreError::InvalidLayout(
                    "EP inverse permutation index out of bounds",
                ))?;
                if slot.is_some() {
                    return Err(CoreError::InvalidLayout(
                        "duplicate permutation index in EP inverse combine",
                    ));
                }
                *slot = Some(vec_out.clone());
            }
        }

        let total_hits: usize = local_hits_per_rank.iter().sum();
        let expected_hits = plan.counts.total_valid_tokens * self.top_k;
        if total_hits != expected_hits || total_hits != plan.permutation.len() {
            return Err(CoreError::NumericalFault(
                "EP global route conservation violated: sum_ranks(local_hits) != total_valid_tokens * k",
            ));
        }

        // Gather contributions back to `(source_rank, local_token_idx)` and sort by
        // `(source_expert_id, k_slot)` for rank-count-invariant deterministic accumulation!
        #[derive(Clone)]
        struct TokenExpertContrib {
            source_expert_id: u32,
            k_slot: usize,
            router_weight: f32,
            output: Vec<f32>,
        }
        type RankTokenContribs = Vec<Vec<TokenExpertContrib>>;

        let mut token_contribs: Vec<RankTokenContribs> = plan
            .tokens_per_source_rank
            .iter()
            .map(|&n_tok| vec![Vec::new(); n_tok])
            .collect();

        for (perm_idx, entry) in plan.permutation.iter().enumerate() {
            let out_vec = by_perm[perm_idx].take().ok_or(CoreError::InvalidLayout(
                "missing expert output for permutation entry during EP combine",
            ))?;
            token_contribs[entry.source_rank][entry.local_token_idx].push(TokenExpertContrib {
                source_expert_id: entry.source_expert_id,
                k_slot: entry.k_slot,
                router_weight: entry.router_weight,
                output: out_vec,
            });
        }

        let mut per_rank_outputs = Vec::with_capacity(world);
        for rank_toks in token_contribs {
            let mut rank_out_vecs = Vec::with_capacity(rank_toks.len());
            for mut contribs in rank_toks {
                contribs.sort_by_key(|c| (c.source_expert_id, c.k_slot));
                let mut acc = vec![0.0_f64; plan.hidden_dim];
                for contrib in contribs {
                    let wf = f64::from(contrib.router_weight);
                    for (dst, &val) in acc.iter_mut().zip(contrib.output.iter()) {
                        *dst += wf * f64::from(val);
                    }
                }
                rank_out_vecs.push(acc.into_iter().map(|v| v as f32).collect());
            }
            per_rank_outputs.push(rank_out_vecs);
        }

        Ok(EpCombineOutcome {
            per_rank_outputs,
            stats: EpStepStats {
                local_hits_per_rank,
                total_valid_tokens: plan.counts.total_valid_tokens,
                top_k: self.top_k,
                route_conservation_ok: true,
                empty_ranks,
            },
        })
    }
}

/// Step 5: Transactional all-or-nothing EP step coordinator enforcing full-cluster rollback on
/// rank divergence, comm interruption, local expert fault, or final sync failure (`A3.09`).
#[derive(Clone, Debug)]
pub struct EpStepTransaction {
    engine: ExpertParallelEngine,
    committed: Vec<EpRankCommittedState>,
    rollback_count: u64,
    last_stats: Option<EpStepStats>,
}

impl EpStepTransaction {
    #[must_use]
    pub fn new(engine: ExpertParallelEngine) -> Self {
        let world = engine.owner_map().ep_world_size();
        let committed = (0..world)
            .map(|rank| EpRankCommittedState {
                rank,
                committed_epoch: 0,
                committed_tokens: 0,
                last_outputs: Vec::new(),
            })
            .collect();
        Self {
            engine,
            committed,
            rollback_count: 0,
            last_stats: None,
        }
    }

    #[must_use]
    pub const fn engine(&self) -> &ExpertParallelEngine {
        &self.engine
    }

    #[must_use]
    pub fn committed_states(&self) -> &[EpRankCommittedState] {
        &self.committed
    }

    #[must_use]
    pub const fn rollback_count(&self) -> u64 {
        self.rollback_count
    }

    #[must_use]
    pub fn last_step_stats(&self) -> Option<&EpStepStats> {
        self.last_stats.as_ref()
    }

    /// Executes Steps 1..5 atomically across all EP ranks. If ANY rank diverges, loses comm,
    /// fails local execution, or fails final barrier sync, ZERO ranks commit state.
    pub fn execute_atomic_step<F>(
        &mut self,
        epoch: u64,
        batches: &[RankLocalBatch],
        expert_fn: F,
        injected_fault: Option<DistributedStepFault>,
    ) -> CoreResult<EpCombineOutcome>
    where
        F: FnMut(usize, u32, usize, &[f32]) -> CoreResult<Vec<f32>>,
    {
        if let Some(fault @ DistributedStepFault::RankDivergence { .. }) = injected_fault {
            self.rollback_count = self.rollback_count.saturating_add(1);
            return Err(fault.into_core_error());
        }

        let plan = match self.engine.dispatch_tokens_variable(batches) {
            Ok(p) => p,
            Err(err) => {
                self.rollback_count = self.rollback_count.saturating_add(1);
                return Err(err);
            }
        };

        if let Some(fault @ DistributedStepFault::CommInterrupted { .. }) = injected_fault {
            self.rollback_count = self.rollback_count.saturating_add(1);
            return Err(fault.into_core_error());
        }

        let local_outputs = match self.engine.execute_local_experts(&plan, expert_fn) {
            Ok(outs) => outs,
            Err(err) => {
                self.rollback_count = self.rollback_count.saturating_add(1);
                return Err(err);
            }
        };

        if let Some(fault @ DistributedStepFault::LocalComputeFault { .. }) = injected_fault {
            self.rollback_count = self.rollback_count.saturating_add(1);
            return Err(fault.into_core_error());
        }

        let combined = match self
            .engine
            .combine_with_inverse_permutation(&plan, &local_outputs)
        {
            Ok(c) => c,
            Err(err) => {
                self.rollback_count = self.rollback_count.saturating_add(1);
                return Err(err);
            }
        };

        // Final cross-rank synchronization barrier BEFORE committing any rank's state!
        if let Some(fault @ DistributedStepFault::FinalSyncFailed { .. }) = injected_fault {
            self.rollback_count = self.rollback_count.saturating_add(1);
            return Err(fault.into_core_error());
        }

        // All 5 stages succeeded on EVERY rank -> commit atomically across all ranks!
        for (rank_idx, state) in self.committed.iter_mut().enumerate() {
            state.committed_epoch = epoch;
            state.committed_tokens = state
                .committed_tokens
                .saturating_add(combined.per_rank_outputs[rank_idx].len());
            state.last_outputs = combined.per_rank_outputs[rank_idx].clone();
        }
        self.last_stats = Some(combined.stats.clone());
        Ok(combined)
    }
}

fn hash_f32_slice(xs: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in xs {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn deterministic_expert_transform(expert_id: u32, hidden: &[f32]) -> CoreResult<Vec<f32>> {
        let scale = 1.0_f32 + (expert_id as f32) * 0.125;
        let bias = ((expert_id % 5) as f32 - 2.0) * 0.05;
        Ok(hidden
            .iter()
            .enumerate()
            .map(|(d, &v)| (v * scale + bias * ((d + 1) as f32)).tanh())
            .collect())
    }

    #[test]
    fn t_a3_09_pos() {
        // Part 1: Tensor Parallel (TP) column/row slicing matches single-rank dense reference!
        let in_dim = 8;
        let mid_dim = 16;
        let out_dim = 8;
        let x: Vec<f32> = (0..in_dim).map(|i| (i as f32 - 3.5) * 0.25).collect();
        let w_col: Vec<f32> = (0..in_dim * mid_dim)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let w_row: Vec<f32> = (0..mid_dim * out_dim)
            .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.04)
            .collect();
        for tp in [2_usize, 4] {
            let plan = TensorParallelSlicePlan::new(tp, in_dim, mid_dim, out_dim).unwrap();
            let max_diff = plan.verify_parity(&x, &w_col, &w_row, 1e-6).unwrap();
            assert!(max_diff <= 1e-6, "TP={tp} parity diff {max_diff} > 1e-6");
            let mut tx = TpStepTransaction::new(plan);
            let reps: Vec<&[f32]> = vec![x.as_slice(); tp];
            let out = tx.execute_step(1, &reps, &w_col, &w_row, None).unwrap();
            assert_eq!(out.len(), out_dim);
            assert!(tx.committed_states().iter().all(|s| s.committed_epoch == 1));
        }

        // Part 2: Expert Parallel (EP) multi-rank (4 ranks INCLUDING empty rank 2 with 0 tokens!)
        // matches single-rank EP reference bit-for-bit/within 1e-6 AND conserves global routing!
        let hidden_dim = 6;
        let top_k = 2;
        let num_experts = 8;

        // Global tokens: 5 total tokens (4 valid + 1 masked/invalid padding token).
        // Routes deliberately NEVER target experts 4 or 5 (owned by rank 2) so rank 2 is an empty rank!
        let global_tokens: Vec<Vec<f32>> = vec![
            vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6],
            vec![-0.4, 0.8, -0.1, 0.2, 0.3, -0.7],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // invalid/padding token
            vec![0.5, 0.25, -0.75, 0.1, 0.9, -0.2],
            vec![-0.3, 0.6, 0.2, -0.8, 0.15, 0.45],
        ];
        let global_routes: Vec<(bool, Vec<(u32, f32)>)> = vec![
            (true, vec![(6, 0.7), (1, 0.3)]),
            (true, vec![(3, 0.6), (0, 0.4)]),
            (false, vec![]),
            (true, vec![(7, 0.55), (2, 0.45)]),
            (true, vec![(1, 0.8), (6, 0.2)]),
        ];

        // Single-rank reference (ep_world_size = 1)
        let map_1 = ExpertOwnerMap::contiguous(num_experts, 1).unwrap();
        let eng_1 = ExpertParallelEngine::new(map_1, top_k).unwrap();
        let batch_1 = vec![RankLocalBatch {
            rank: 0,
            hidden_dim,
            tokens: global_tokens.clone(),
            assignments: global_routes
                .iter()
                .enumerate()
                .map(|(i, (valid, r))| TokenRouteAssignment {
                    source_rank: 0,
                    local_token_idx: i,
                    routes: r.clone(),
                    valid: *valid,
                })
                .collect(),
            control_digest: 0x55aa_0001,
        }];
        let mut tx_1 = EpStepTransaction::new(eng_1);
        let ref_out = tx_1
            .execute_atomic_step(
                1,
                &batch_1,
                |_rank, eid, _slot, h| deterministic_expert_transform(eid, h),
                None,
            )
            .unwrap();
        assert!(ref_out.stats.route_conservation_ok);
        assert_eq!(ref_out.stats.total_valid_tokens, 4);
        assert_eq!(ref_out.stats.local_hits_per_rank, vec![8]);

        // Multi-rank EP (ep_world_size = 4):
        // rank 0 holds tokens [0, 1, 2], rank 1 holds [3], rank 2 holds [] (empty source & empty expert hits!), rank 3 holds [4]
        let map_4 = ExpertOwnerMap::contiguous(num_experts, 4).unwrap();
        assert_eq!(map_4.owner_of(4).unwrap().owner_rank, 2);
        assert_eq!(map_4.owner_of(5).unwrap().owner_rank, 2);
        let eng_4 = ExpertParallelEngine::new(map_4, top_k).unwrap();
        let batches_4 = vec![
            RankLocalBatch {
                rank: 0,
                hidden_dim,
                tokens: global_tokens[0..3].to_vec(),
                assignments: (0..3)
                    .map(|i| TokenRouteAssignment {
                        source_rank: 0,
                        local_token_idx: i,
                        routes: global_routes[i].1.clone(),
                        valid: global_routes[i].0,
                    })
                    .collect(),
                control_digest: 0x55aa_0001,
            },
            RankLocalBatch {
                rank: 1,
                hidden_dim,
                tokens: vec![global_tokens[3].clone()],
                assignments: vec![TokenRouteAssignment {
                    source_rank: 1,
                    local_token_idx: 0,
                    routes: global_routes[3].1.clone(),
                    valid: global_routes[3].0,
                }],
                control_digest: 0x55aa_0001,
            },
            RankLocalBatch {
                rank: 2,
                hidden_dim,
                tokens: Vec::new(),
                assignments: Vec::new(),
                control_digest: 0x55aa_0001,
            },
            RankLocalBatch {
                rank: 3,
                hidden_dim,
                tokens: vec![global_tokens[4].clone()],
                assignments: vec![TokenRouteAssignment {
                    source_rank: 3,
                    local_token_idx: 0,
                    routes: global_routes[4].1.clone(),
                    valid: global_routes[4].0,
                }],
                control_digest: 0x55aa_0001,
            },
        ];

        let mut tx_4 = EpStepTransaction::new(eng_4);
        let ep4_out = tx_4
            .execute_atomic_step(
                1,
                &batches_4,
                |_rank, eid, _slot, h| deterministic_expert_transform(eid, h),
                None,
            )
            .unwrap();

        // Verify empty rank 2 handled cleanly with 0 hits and global routing conservation holds!
        assert!(ep4_out.stats.route_conservation_ok);
        assert_eq!(ep4_out.stats.local_hits_per_rank[2], 0);
        assert_eq!(ep4_out.stats.empty_ranks, vec![2]);
        let total_hits: usize = ep4_out.stats.local_hits_per_rank.iter().sum();
        assert_eq!(total_hits, ep4_out.stats.total_valid_tokens * top_k);
        assert_eq!(total_hits, 8);

        // Flatten multi-rank outputs and verify exact parity with single-rank reference!
        let mut flat_ep4: Vec<Vec<f32>> = Vec::new();
        for r_out in &ep4_out.per_rank_outputs {
            flat_ep4.extend(r_out.iter().cloned());
        }
        assert_eq!(flat_ep4.len(), ref_out.per_rank_outputs[0].len());
        for (tok_idx, (a, b)) in flat_ep4
            .iter()
            .zip(ref_out.per_rank_outputs[0].iter())
            .enumerate()
        {
            for (d, (&av, &bv)) in a.iter().zip(b.iter()).enumerate() {
                assert!(
                    (av - bv).abs() <= 1e-6,
                    "EP single vs multi-rank mismatch at token {tok_idx} dim {d}: {av} vs {bv}"
                );
            }
        }
        // Invalid padding token [2] stays exact zero.
        assert!(flat_ep4[2].iter().all(|&v| v == 0.0));
        assert!(
            tx_4.committed_states()
                .iter()
                .all(|s| s.committed_epoch == 1)
        );
    }

    #[test]
    fn t_a3_09_neg() {
        // 1) EP atomic rollback on rank divergence, comm interruption, local compute fault, and final sync failure!
        let map_4 = ExpertOwnerMap::contiguous(8, 4).unwrap();
        let eng_4 = ExpertParallelEngine::new(map_4, 2).unwrap();
        let mut tx = EpStepTransaction::new(eng_4);

        let make_batches = |digest_r2: u64| -> Vec<RankLocalBatch> {
            (0..4)
                .map(|rank| RankLocalBatch {
                    rank,
                    hidden_dim: 4,
                    tokens: vec![vec![1.0, -0.5, 0.25, 0.75]],
                    assignments: vec![TokenRouteAssignment {
                        source_rank: rank,
                        local_token_idx: 0,
                        routes: vec![((rank * 2) as u32, 0.6), (((rank * 2 + 1) % 8) as u32, 0.4)],
                        valid: true,
                    }],
                    control_digest: if rank == 2 { digest_r2 } else { 0x1001 },
                })
                .collect()
        };

        // 1a) Rank divergence (rank 2 disagrees on control_digest) -> ALL ranks abort with zero committed state!
        let div_batches = make_batches(0x9999);
        let div_err = tx
            .execute_atomic_step(
                1,
                &div_batches,
                |_r, eid, _s, h| deterministic_expert_transform(eid, h),
                None,
            )
            .unwrap_err();
        assert_eq!(
            div_err.compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert!(
            tx.committed_states()
                .iter()
                .all(|s| s.committed_epoch == 0 && s.committed_tokens == 0)
        );

        // 1b) Comm interruption during variable dispatch -> ALL ranks abort with zero committed state!
        let ok_batches = make_batches(0x1001);
        let comm_err = tx
            .execute_atomic_step(
                1,
                &ok_batches,
                |_r, eid, _s, h| deterministic_expert_transform(eid, h),
                Some(DistributedStepFault::CommInterrupted {
                    src_rank: 0,
                    dst_rank: 3,
                    stage: "all_to_all_dispatch",
                }),
            )
            .unwrap_err();
        assert!(matches!(comm_err, CoreError::IoError(_)));
        assert!(
            tx.committed_states()
                .iter()
                .all(|s| s.committed_epoch == 0 && s.committed_tokens == 0)
        );

        // 1c) Local expert compute failure on rank 3 -> ALL ranks abort with zero committed state!
        let local_err = tx
            .execute_atomic_step(
                1,
                &ok_batches,
                |rank, eid, _s, h| {
                    if rank == 3 {
                        return Err(CoreError::NumericalFault("injected rank-3 expert fault"));
                    }
                    deterministic_expert_transform(eid, h)
                },
                None,
            )
            .unwrap_err();
        assert!(matches!(local_err, CoreError::NumericalFault(_)));
        assert!(
            tx.committed_states()
                .iter()
                .all(|s| s.committed_epoch == 0 && s.committed_tokens == 0)
        );

        // 1d) Final sync failure AFTER combine -> ZERO ranks commit!
        let sync_err = tx
            .execute_atomic_step(
                1,
                &ok_batches,
                |_r, eid, _s, h| deterministic_expert_transform(eid, h),
                Some(DistributedStepFault::FinalSyncFailed { failed_rank: 3 }),
            )
            .unwrap_err();
        assert!(matches!(sync_err, CoreError::IoError(_)));
        assert!(
            tx.committed_states()
                .iter()
                .all(|s| s.committed_epoch == 0 && s.committed_tokens == 0)
        );
        assert_eq!(tx.rollback_count(), 4);

        // 2) TP atomic rollback on rank divergence, comm interruption, and final sync failure!
        let tp_plan = TensorParallelSlicePlan::new(2, 4, 4, 4).unwrap();
        let mut tp_tx = TpStepTransaction::new(tp_plan);
        let w = vec![0.5_f32; 16];
        let x0 = [1.0_f32, 2.0, 3.0, 4.0];
        let x1_diverged = [1.0_f32, 2.0, 3.0, 9.0];

        let tp_div = tp_tx
            .execute_step(1, &[&x0, &x1_diverged], &w, &w, None)
            .unwrap_err();
        assert_eq!(
            tp_div.compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert!(
            tp_tx
                .committed_states()
                .iter()
                .all(|s| s.committed_epoch == 0 && s.last_output.is_empty())
        );

        let tp_sync = tp_tx
            .execute_step(
                1,
                &[&x0, &x0],
                &w,
                &w,
                Some(DistributedStepFault::FinalSyncFailed { failed_rank: 1 }),
            )
            .unwrap_err();
        assert!(matches!(tp_sync, CoreError::IoError(_)));
        assert!(
            tp_tx
                .committed_states()
                .iter()
                .all(|s| s.committed_epoch == 0 && s.last_output.is_empty())
        );
        assert_eq!(tp_tx.rollback_count(), 2);
    }
}
