//! Quantization block-boundary-aware Tensor Parallelism (`TP`) & Expert Parallelism (`EP`)
//! planner, Split-K descaled reduction, per-GPU memory ceiling enforcement, and two-phase
//! `READY -> COMMIT(epoch, plan_id) -> ACK` activation state machine (`Q34`).
//!
//! Enforced invariants:
//! 1. `OutPair` sharding along `N` MUST preserve even row pairs (`shard_rows % 2 == 0` and
//!    `offset % 2 == 0`, else [`QuantErrorCode::BlockGeometry`] exit 52).
//! 2. `ih4_swar`, group scales `G`, and block Hadamard `B` sharding along `K` MUST align on
//!    `lcm(B, G, 4)` boundaries (rejecting torn blocks with [`QuantErrorCode::DomainMismatch`]
//!    exit 54).
//! 3. Split-K partial descaled reduction applies bias strictly ONCE after summing all ranks.
//! 4. Independent per-GPU ceiling validation rejects any single rank exceeding its local VRAM
//!    limit even when aggregate cluster memory is below the aggregate ceiling
//!    ([`QuantErrorCode::BudgetInfeasible`] exit 61).
//! 5. Two-phase activation (`READY -> COMMIT(epoch, plan_id) -> ACK`) rejects any rank `plan_id`
//!    mismatch and aborts all affected requests on rank drop with zero partial-reduced dirty
//!    tensor leak.

use std::collections::BTreeSet;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{CanonicalEncoder, Digest, VectorOrLatticeSpec, builtin_format_registry};

/// Domain tag for deterministic `QuantShardingPlan` `plan_id` digests.
pub const QUANT_SHARD_PLAN_DOMAIN: &str = "quant_shard_plan";

/// Sharding dimension for a quantized tensor across distributed ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantShardAxis {
    /// Column-parallel / output-row sharding along `N` (preserves `OutPair` even pairs).
    OutputRowsN,
    /// Row-parallel / Split-K sharding along `K` (enforces `lcm(B, G, 4)` block alignment).
    InputColsK,
    /// Expert-parallel ownership sharding across whole experts.
    ExpertParallel,
}

/// Quantized tensor geometry & rotation/group metadata used for shard boundary planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantShardTensorSpec {
    pub tensor_name: String,
    pub format_id: String,
    pub vector_or_lattice: VectorOrLatticeSpec,
    pub rows_n: u64,
    pub cols_k: u64,
    pub group_size_g: u64,
    /// Block Hadamard transform size `B` (`1` when unrotated; power-of-two e.g. `64`/`128` when rotated).
    pub hadamard_block_b: u64,
    pub axis: QuantShardAxis,
}

/// Half-open shard interval `[offset, offset + len)` assigned to `rank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantShardSlice {
    pub rank: usize,
    pub offset: u64,
    pub len: u64,
}

/// Verified block-boundary-aware TP/EP sharding plan with deterministic `TVQ1:` `plan_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantShardingPlan {
    pub plan_id: Digest,
    pub tensor_name: String,
    pub format_id: String,
    pub axis: QuantShardAxis,
    pub world_size: usize,
    pub alignment_boundary: u64,
    pub slices: Vec<QuantShardSlice>,
}

/// Computes `gcd(a, b)` iteratively without recursion.
#[must_use]
pub const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Overflow-safe least common multiple of two positive integers.
pub fn checked_lcm_u64(a: u64, b: u64) -> CoreResult<u64> {
    if a == 0 || b == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_lcm_u64",
            "LCM inputs must be positive",
        ));
    }
    let g = gcd_u64(a, b);
    (a / g).checked_mul(b).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_lcm_u64",
            "LCM u64 overflow",
        )
    })
}

/// Computes the mandatory K-axis alignment quantum `lcm(B, G, 4)` for `ih4_swar`, group scales `G`,
/// and block Hadamard `B`.
pub fn k_axis_alignment_lcm(hadamard_block_b: u64, group_size_g: u64) -> CoreResult<u64> {
    let lcm_bg = checked_lcm_u64(hadamard_block_b, group_size_g)?;
    checked_lcm_u64(lcm_bg, 4)
}

/// Plans an automatic balanced block-boundary-aware shard partition across `world_size` ranks.
pub fn plan_quant_sharding(
    spec: &QuantShardTensorSpec,
    world_size: usize,
) -> CoreResult<QuantShardingPlan> {
    if world_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "plan_quant_sharding",
            "world_size must be >= 1",
        ));
    }
    let reg = builtin_format_registry();
    let _ = reg.resolve(&spec.format_id)?;
    if spec.rows_n == 0 || spec.cols_k == 0 || spec.group_size_g == 0 || spec.hadamard_block_b == 0
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "plan_quant_sharding",
            "rows_n, cols_k, group_size_g, and hadamard_block_b must be positive",
        ));
    }

    let ws = world_size as u64;
    match spec.axis {
        QuantShardAxis::OutputRowsN => {
            let align = match spec.vector_or_lattice {
                VectorOrLatticeSpec::OutPair { .. } => 2_u64,
                _ => 1_u64,
            };
            if !spec.rows_n.is_multiple_of(align) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "plan_quant_sharding",
                    format!(
                        "OutPair tensor `{}` rows_n={} is not divisible by pair quantum {align}",
                        spec.tensor_name, spec.rows_n
                    ),
                ));
            }
            let total_units = spec.rows_n / align;
            if total_units < ws {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "plan_quant_sharding",
                    format!(
                        "insufficient row-pair quanta ({total_units}) for world_size={world_size}"
                    ),
                ));
            }
            let base_units = total_units / ws;
            let rem_units = total_units % ws;
            let mut offset = 0_u64;
            let mut slices = Vec::with_capacity(world_size);
            for r in 0..world_size {
                let units = base_units + u64::from((r as u64) < rem_units);
                let len = units * align;
                slices.push(QuantShardSlice {
                    rank: r,
                    offset,
                    len,
                });
                offset += len;
            }
            validate_explicit_quant_sharding(spec, &slices)
        }
        QuantShardAxis::InputColsK => {
            let align = k_axis_alignment_lcm(spec.hadamard_block_b, spec.group_size_g)?;
            if !spec.cols_k.is_multiple_of(align) {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "plan_quant_sharding",
                    format!(
                        "K-axis tensor `{}` cols_k={} is not aligned to lcm(B={}, G={}, 4)={align}",
                        spec.tensor_name, spec.cols_k, spec.hadamard_block_b, spec.group_size_g
                    ),
                ));
            }
            let total_blocks = spec.cols_k / align;
            if total_blocks < ws {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "plan_quant_sharding",
                    format!(
                        "cannot split cols_k={} across world_size={world_size} without tearing lcm(B,G,4)={align} blocks",
                        spec.cols_k
                    ),
                ));
            }
            let base_blocks = total_blocks / ws;
            let rem_blocks = total_blocks % ws;
            let mut offset = 0_u64;
            let mut slices = Vec::with_capacity(world_size);
            for r in 0..world_size {
                let blks = base_blocks + u64::from((r as u64) < rem_blocks);
                let len = blks * align;
                slices.push(QuantShardSlice {
                    rank: r,
                    offset,
                    len,
                });
                offset += len;
            }
            validate_explicit_quant_sharding(spec, &slices)
        }
        QuantShardAxis::ExpertParallel => {
            // In EP, each rank owns whole experts (rows_n represents expert count here), never
            // splitting an individual expert's OutPair or K-axis block across ranks.
            if spec.rows_n < ws {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "plan_quant_sharding",
                    format!("expert count {} < EP world_size {world_size}", spec.rows_n),
                ));
            }
            let base = spec.rows_n / ws;
            let rem = spec.rows_n % ws;
            let mut offset = 0_u64;
            let mut slices = Vec::with_capacity(world_size);
            for r in 0..world_size {
                let len = base + u64::from((r as u64) < rem);
                slices.push(QuantShardSlice {
                    rank: r,
                    offset,
                    len,
                });
                offset += len;
            }
            validate_explicit_quant_sharding(spec, &slices)
        }
    }
}

/// Validates an explicitly proposed set of per-rank shard slices against all block-boundary
/// invariants (`OutPair` even N rows -> exit 52; `lcm(B, G, 4)` K-axis blocks -> exit 54).
pub fn validate_explicit_quant_sharding(
    spec: &QuantShardTensorSpec,
    slices: &[QuantShardSlice],
) -> CoreResult<QuantShardingPlan> {
    if slices.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_explicit_quant_sharding",
            "slices must be non-empty",
        ));
    }
    let reg = builtin_format_registry();
    let _ = reg.resolve(&spec.format_id)?;

    let (total_dim, alignment_boundary) = match spec.axis {
        QuantShardAxis::OutputRowsN => {
            let align = match spec.vector_or_lattice {
                VectorOrLatticeSpec::OutPair { .. } => 2_u64,
                _ => 1_u64,
            };
            (spec.rows_n, align)
        }
        QuantShardAxis::InputColsK => {
            let align = k_axis_alignment_lcm(spec.hadamard_block_b, spec.group_size_g)?;
            (spec.cols_k, align)
        }
        QuantShardAxis::ExpertParallel => (spec.rows_n, 1_u64),
    };

    let mut expected_offset = 0_u64;
    for (idx, s) in slices.iter().enumerate() {
        if s.rank != idx {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_explicit_quant_sharding",
                format!("shard rank index mismatch: expected {idx}, got {}", s.rank),
            ));
        }
        if s.len == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_explicit_quant_sharding",
                format!("rank {} has empty zero-length shard", s.rank),
            ));
        }
        if s.offset != expected_offset {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_explicit_quant_sharding",
                format!(
                    "non-contiguous shard offset on rank {}: expected {expected_offset}, got {}",
                    s.rank, s.offset
                ),
            ));
        }

        match spec.axis {
            QuantShardAxis::OutputRowsN => {
                if matches!(spec.vector_or_lattice, VectorOrLatticeSpec::OutPair { .. })
                    && (!s.len.is_multiple_of(2) || !s.offset.is_multiple_of(2))
                {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "validate_explicit_quant_sharding",
                        format!(
                            "OutPair shard on rank {} tears row pair (offset={}, shard_rows={}); shard_rows % 2 == 0 required",
                            s.rank, s.offset, s.len
                        ),
                    ));
                }
            }
            QuantShardAxis::InputColsK => {
                if !s.offset.is_multiple_of(alignment_boundary)
                    || !s.len.is_multiple_of(alignment_boundary)
                {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "validate_explicit_quant_sharding",
                        format!(
                            "torn K-axis block on rank {} (offset={}, len={}): must align to lcm(B={}, G={}, 4)={alignment_boundary}",
                            s.rank, s.offset, s.len, spec.hadamard_block_b, spec.group_size_g
                        ),
                    ));
                }
            }
            QuantShardAxis::ExpertParallel => {}
        }

        expected_offset = expected_offset.checked_add(s.len).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_explicit_quant_sharding",
                "shard offset u64 overflow",
            )
        })?;
    }

    if expected_offset != total_dim {
        let code = match spec.axis {
            QuantShardAxis::InputColsK => QuantErrorCode::DomainMismatch,
            QuantShardAxis::OutputRowsN | QuantShardAxis::ExpertParallel => {
                QuantErrorCode::BlockGeometry
            }
        };
        return Err(CoreError::quant(
            code,
            "validate_explicit_quant_sharding",
            format!("shard coverage {expected_offset} != total dimension {total_dim}"),
        ));
    }

    let plan_id = compute_plan_digest(spec, slices, alignment_boundary);
    Ok(QuantShardingPlan {
        plan_id,
        tensor_name: spec.tensor_name.clone(),
        format_id: spec.format_id.clone(),
        axis: spec.axis,
        world_size: slices.len(),
        alignment_boundary,
        slices: slices.to_vec(),
    })
}

fn compute_plan_digest(
    spec: &QuantShardTensorSpec,
    slices: &[QuantShardSlice],
    alignment_boundary: u64,
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_str(&spec.tensor_name);
    enc.write_str(&spec.format_id);
    enc.write_u8(match spec.axis {
        QuantShardAxis::OutputRowsN => 0,
        QuantShardAxis::InputColsK => 1,
        QuantShardAxis::ExpertParallel => 2,
    });
    enc.write_u64(spec.rows_n);
    enc.write_u64(spec.cols_k);
    enc.write_u64(spec.group_size_g);
    enc.write_u64(spec.hadamard_block_b);
    enc.write_u64(alignment_boundary);
    enc.write_u64(slices.len() as u64);
    for s in slices {
        enc.write_u64(s.rank as u64);
        enc.write_u64(s.offset);
        enc.write_u64(s.len);
    }
    enc.finish_domain(QUANT_SHARD_PLAN_DOMAIN)
}

/// Receipt proving Split-K partial descaled reduction applied optional bias strictly ONCE.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitKReductionOutcome {
    pub output: Vec<f32>,
    pub ranks_reduced: usize,
    pub bias_applied_count: u8,
}

/// Performs deterministic Split-K descaled partial reduction across ranks, adding `bias`
/// strictly ONCE after summing all rank-local descaled partials (never per rank!).
pub fn split_k_descaled_reduce(
    partials_per_rank: &[Vec<f32>],
    bias: Option<&[f32]>,
    expected_len: usize,
) -> CoreResult<SplitKReductionOutcome> {
    if partials_per_rank.is_empty() || expected_len == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "split_k_descaled_reduce",
            "partials_per_rank and expected_len must be non-empty",
        ));
    }
    for (r, p) in partials_per_rank.iter().enumerate() {
        if p.len() != expected_len {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "split_k_descaled_reduce",
                format!(
                    "rank {r} partial len {} != expected {expected_len}",
                    p.len()
                ),
            ));
        }
        if p.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "split_k_descaled_reduce",
                format!("rank {r} partial contains non-finite value"),
            ));
        }
    }
    if let Some(b) = bias {
        if b.len() != expected_len {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "split_k_descaled_reduce",
                format!("bias len {} != expected {expected_len}", b.len()),
            ));
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "split_k_descaled_reduce",
                "bias contains non-finite value",
            ));
        }
    }

    let mut acc = vec![0.0_f64; expected_len];
    for partial in partials_per_rank {
        for (slot, &v) in acc.iter_mut().zip(partial.iter()) {
            *slot += f64::from(v);
        }
    }

    let bias_applied_count = if let Some(b) = bias {
        for (slot, &bv) in acc.iter_mut().zip(b.iter()) {
            *slot += f64::from(bv);
        }
        1
    } else {
        0
    };

    let mut output = Vec::with_capacity(expected_len);
    for (idx, v) in acc.into_iter().enumerate() {
        let narrowed = v as f32;
        if !narrowed.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "split_k_descaled_reduce",
                format!("f64->f32 reduction overflowed to non-finite value at index {idx}"),
            ));
        }
        output.push(narrowed);
    }
    Ok(SplitKReductionOutcome {
        output,
        ranks_reduced: partials_per_rank.len(),
        bias_applied_count,
    })
}

/// Independent per-GPU memory budget envelope checked for each rank separately (`Q34`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerGpuMemoryBudget {
    pub rank: usize,
    pub ceiling_bytes: u64,
    pub resident_weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_workspace_bytes: u64,
    pub comm_buffer_bytes: u64,
}

impl PerGpuMemoryBudget {
    /// Checked sum of all local VRAM domains on this single GPU rank.
    pub fn total_peak_bytes(&self) -> CoreResult<u64> {
        self.resident_weights_bytes
            .checked_add(self.kv_cache_bytes)
            .and_then(|v| v.checked_add(self.activation_workspace_bytes))
            .and_then(|v| v.checked_add(self.comm_buffer_bytes))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BudgetInfeasible,
                    "PerGpuMemoryBudget::total_peak_bytes",
                    format!("rank {} VRAM byte sum overflowed u64", self.rank),
                )
            })
    }
}

/// Verified per-GPU memory audit report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerGpuBudgetAudit {
    pub per_rank_peaks: Vec<(usize, u64, u64)>,
    pub aggregate_peak_bytes: u64,
    pub aggregate_ceiling_bytes: u64,
}

/// Validates every GPU rank independently against its own local VRAM ceiling (`Q34`).
///
/// Rejects ANY single rank whose peak exceeds its ceiling with [`QuantErrorCode::BudgetInfeasible`]
/// (exit 61), reporting the exact rank and byte deficit — even when the cluster aggregate sum is
/// well below the aggregate ceiling (e.g. 4x 32 GiB V100 where rank 3 uses 34 GiB).
pub fn validate_per_gpu_ceilings(budgets: &[PerGpuMemoryBudget]) -> CoreResult<PerGpuBudgetAudit> {
    if budgets.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BudgetInfeasible,
            "validate_per_gpu_ceilings",
            "at least one GPU rank budget is required",
        ));
    }
    let mut per_rank_peaks = Vec::with_capacity(budgets.len());
    let mut aggregate_peak_bytes = 0_u64;
    let mut aggregate_ceiling_bytes = 0_u64;

    for b in budgets {
        let peak = b.total_peak_bytes()?;
        if peak > b.ceiling_bytes {
            let deficit = peak - b.ceiling_bytes;
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "validate_per_gpu_ceilings",
                format!(
                    "rank {} peak {} bytes exceeds local GPU ceiling {} bytes by {} bytes (independent per-GPU enforcement)",
                    b.rank, peak, b.ceiling_bytes, deficit
                ),
            ));
        }
        aggregate_peak_bytes = aggregate_peak_bytes.checked_add(peak).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "validate_per_gpu_ceilings",
                "aggregate peak byte sum overflowed u64",
            )
        })?;
        aggregate_ceiling_bytes = aggregate_ceiling_bytes
            .checked_add(b.ceiling_bytes)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BudgetInfeasible,
                    "validate_per_gpu_ceilings",
                    "aggregate ceiling byte sum overflowed u64",
                )
            })?;
        per_rank_peaks.push((b.rank, peak, b.ceiling_bytes));
    }

    Ok(PerGpuBudgetAudit {
        per_rank_peaks,
        aggregate_peak_bytes,
        aggregate_ceiling_bytes,
    })
}

/// Two-phase distributed quantization plan activation state (`READY -> COMMIT(epoch, plan_id) -> ACK`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantActivationPhase {
    Idle,
    Ready { epoch: u64, plan_id: Digest },
    Committed { epoch: u64, plan_id: Digest },
    Acked { epoch: u64, plan_id: Digest },
    Aborted { epoch: u64, reason: String },
}

/// Atomic two-phase activation coordinator (`READY -> COMMIT(epoch, plan_id) -> ACK`, `Q34`).
///
/// Guarantees:
/// - Rejects any rank reporting a mismatched `plan_id` with
///   [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64).
/// - On rank drop at any stage before full cluster `ACK`, aborts all affected requests and
///   purges every staged partial tensor so zero partial-reduced dirty tensor is ever leaked.
#[derive(Clone, Debug)]
pub struct QuantActivationCoordinator {
    world_size: usize,
    phase: QuantActivationPhase,
    alive_ranks: Vec<bool>,
    staged_partials: Vec<Option<Vec<f32>>>,
    active_requests: Vec<u64>,
    aborted_requests: Vec<u64>,
    published_output: Option<SplitKReductionOutcome>,
}

impl QuantActivationCoordinator {
    /// Creates a new coordinator for `world_size` healthy ranks serving `active_requests`.
    pub fn new(world_size: usize, active_requests: Vec<u64>) -> CoreResult<Self> {
        if world_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantActivationCoordinator::new",
                "world_size must be >= 1",
            ));
        }
        Ok(Self {
            world_size,
            phase: QuantActivationPhase::Idle,
            alive_ranks: vec![true; world_size],
            staged_partials: vec![None; world_size],
            active_requests,
            aborted_requests: Vec::new(),
            published_output: None,
        })
    }

    #[must_use]
    pub const fn phase(&self) -> &QuantActivationPhase {
        &self.phase
    }

    #[must_use]
    pub fn aborted_requests(&self) -> &[u64] {
        &self.aborted_requests
    }

    /// Returns the clean finalized output ONLY after full cluster `ACK`; always `None` if
    /// uncommitted or aborted (proving zero partial-reduced dirty tensor leak).
    #[must_use]
    pub fn published_output(&self) -> Option<&SplitKReductionOutcome> {
        self.published_output.as_ref()
    }

    /// Returns the number of privately staged rank partials currently buffered.
    #[must_use]
    pub fn staged_partial_count(&self) -> usize {
        self.staged_partials.iter().filter(|p| p.is_some()).count()
    }

    /// Phase 1 (`READY`): verifies all `world_size` ranks are alive and report identical `plan_id`.
    pub fn enter_ready(
        &mut self,
        epoch: u64,
        plan_id: Digest,
        rank_plans: &[(usize, Digest)],
    ) -> CoreResult<()> {
        self.check_all_ranks_alive(epoch, "READY")?;
        self.verify_rank_plan_agreement(epoch, plan_id, rank_plans, "READY")?;
        self.published_output = None;
        self.staged_partials.fill(None);
        self.phase = QuantActivationPhase::Ready { epoch, plan_id };
        Ok(())
    }

    /// Privately stages a rank's Split-K partial output during `READY` or `COMMIT`.
    /// Never exposed externally before full cluster `ACK`.
    pub fn stage_rank_partial(&mut self, rank: usize, partial: Vec<f32>) -> CoreResult<()> {
        if rank >= self.world_size {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantActivationCoordinator::stage_rank_partial",
                format!(
                    "rank {rank} out of bounds for world_size {}",
                    self.world_size
                ),
            ));
        }
        if !self.alive_ranks[rank] {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantActivationCoordinator::stage_rank_partial",
                format!("cannot stage partial for dropped rank {rank}"),
            ));
        }
        if !matches!(
            self.phase,
            QuantActivationPhase::Ready { .. } | QuantActivationPhase::Committed { .. }
        ) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantActivationCoordinator::stage_rank_partial",
                format!("cannot stage partial in phase {:?}", self.phase),
            ));
        }
        self.staged_partials[rank] = Some(partial);
        Ok(())
    }

    /// Phase 2 (`COMMIT(epoch, plan_id)`): requires `READY` with matching `(epoch, plan_id)`
    /// and unanimous rank `plan_id` agreement.
    pub fn commit(
        &mut self,
        epoch: u64,
        plan_id: Digest,
        rank_plans: &[(usize, Digest)],
    ) -> CoreResult<()> {
        match self.phase {
            QuantActivationPhase::Ready {
                epoch: ready_epoch,
                plan_id: ready_plan,
            } if ready_epoch == epoch && ready_plan == plan_id => {}
            _ => {
                self.abort_internal(epoch, "COMMIT called without matching READY phase");
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantActivationCoordinator::commit",
                    format!(
                        "COMMIT(epoch={epoch}, plan={plan_id}) conflicts with phase {:?}",
                        self.phase
                    ),
                ));
            }
        }
        self.check_all_ranks_alive(epoch, "COMMIT")?;
        self.verify_rank_plan_agreement(epoch, plan_id, rank_plans, "COMMIT")?;
        self.phase = QuantActivationPhase::Committed { epoch, plan_id };
        Ok(())
    }

    /// Marks `rank` dropped, immediately aborting all affected requests and purging every staged
    /// partial tensor so zero dirty partial output can ever leak.
    pub fn mark_rank_dropped(&mut self, rank: usize, epoch: u64) -> Vec<u64> {
        if rank < self.world_size {
            self.alive_ranks[rank] = false;
        }
        self.abort_internal(epoch, format!("rank {rank} dropped during activation"));
        self.aborted_requests.clone()
    }

    /// Phase 3 (`ACK`): verifies all `world_size` ranks ACK `COMMIT(epoch, plan_id)`, reduces all
    /// staged Split-K partials applying `bias` strictly once, and publishes the clean output.
    pub fn ack_and_finalize(
        &mut self,
        epoch: u64,
        plan_id: Digest,
        acking_ranks: &[usize],
        bias: Option<&[f32]>,
        expected_len: usize,
    ) -> CoreResult<SplitKReductionOutcome> {
        match self.phase {
            QuantActivationPhase::Committed {
                epoch: c_epoch,
                plan_id: c_plan,
            } if c_epoch == epoch && c_plan == plan_id => {}
            _ => {
                self.abort_internal(epoch, "ACK called without matching COMMIT phase");
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantActivationCoordinator::ack_and_finalize",
                    format!("ACK(epoch={epoch}, plan={plan_id}) requires matching COMMIT"),
                ));
            }
        }
        self.check_all_ranks_alive(epoch, "ACK")?;

        let mut seen = BTreeSet::new();
        for &r in acking_ranks {
            if r >= self.world_size {
                self.abort_internal(epoch, format!("invalid ACK rank {r}"));
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantActivationCoordinator::ack_and_finalize",
                    format!("invalid ACK rank {r}"),
                ));
            }
            seen.insert(r);
        }
        if seen.len() != self.world_size {
            self.abort_internal(
                epoch,
                format!(
                    "incomplete ACK quorum: received {}/{} ranks",
                    seen.len(),
                    self.world_size
                ),
            );
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantActivationCoordinator::ack_and_finalize",
                format!(
                    "incomplete ACK quorum: received {}/{} ranks; all affected requests aborted",
                    seen.len(),
                    self.world_size
                ),
            ));
        }

        let mut partials = Vec::with_capacity(self.world_size);
        for (r, slot) in self.staged_partials.iter().enumerate() {
            let Some(p) = slot else {
                self.abort_internal(epoch, format!("missing staged partial for rank {r}"));
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantActivationCoordinator::ack_and_finalize",
                    format!("missing staged partial for rank {r}; aborted with zero dirty leak"),
                ));
            };
            partials.push(p.clone());
        }

        let reduced = match split_k_descaled_reduce(&partials, bias, expected_len) {
            Ok(res) => res,
            Err(err) => {
                self.abort_internal(epoch, "Split-K reduction error during ACK");
                return Err(err);
            }
        };

        self.staged_partials.fill(None);
        self.phase = QuantActivationPhase::Acked { epoch, plan_id };
        self.published_output = Some(reduced.clone());
        Ok(reduced)
    }

    fn check_all_ranks_alive(&mut self, epoch: u64, stage: &str) -> CoreResult<()> {
        for (r, &alive) in self.alive_ranks.iter().enumerate() {
            if !alive {
                self.abort_internal(epoch, format!("rank {r} dead during {stage}"));
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantActivationCoordinator",
                    format!("rank {r} unavailable during {stage}; affected requests aborted"),
                ));
            }
        }
        Ok(())
    }

    fn verify_rank_plan_agreement(
        &mut self,
        epoch: u64,
        expected_plan: Digest,
        rank_plans: &[(usize, Digest)],
        stage: &str,
    ) -> CoreResult<()> {
        let mut seen = BTreeSet::new();
        for &(r, reported) in rank_plans {
            if r >= self.world_size {
                self.abort_internal(epoch, format!("out-of-range rank {r} in {stage}"));
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantActivationCoordinator",
                    format!("out-of-range rank {r} in {stage}"),
                ));
            }
            if reported != expected_plan {
                self.abort_internal(
                    epoch,
                    format!("rank {r} plan_id mismatch in {stage}: {reported} != {expected_plan}"),
                );
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantActivationCoordinator",
                    format!(
                        "rank {r} plan_id mismatch in {stage}: expected {expected_plan}, got {reported}"
                    ),
                ));
            }
            seen.insert(r);
        }
        if seen.len() != self.world_size {
            self.abort_internal(
                epoch,
                format!(
                    "incomplete rank set in {stage}: {}/{}",
                    seen.len(),
                    self.world_size
                ),
            );
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantActivationCoordinator",
                format!(
                    "incomplete rank quorum in {stage}: got {}/{} ranks",
                    seen.len(),
                    self.world_size
                ),
            ));
        }
        Ok(())
    }

    fn abort_internal(&mut self, epoch: u64, reason: impl Into<String>) {
        // Purge all staged partial tensors and published output to guarantee zero dirty leak.
        self.staged_partials.fill(None);
        self.published_output = None;
        for &req_id in &self.active_requests {
            if !self.aborted_requests.contains(&req_id) {
                self.aborted_requests.push(req_id);
            }
        }
        self.phase = QuantActivationPhase::Aborted {
            epoch,
            reason: reason.into(),
        };
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn t_q34_pos_outpair_n_ih4_lcm_k_split_k_single_bias_v100_budget_and_2pc_ack() {
        // 1. OutPair along N preserves even row pairs across TP=4.
        let out_pair_spec = QuantShardTensorSpec {
            tensor_name: "blk.0.ffn_gate".to_string(),
            format_id: "tv.ds_pair_v1".to_string(),
            vector_or_lattice: VectorOrLatticeSpec::OutPair { bits_per_pair: 4 },
            rows_n: 20, // 10 pairs across 4 ranks -> [6, 6, 4, 4] (all even!)
            cols_k: 256,
            group_size_g: 128,
            hadamard_block_b: 1,
            axis: QuantShardAxis::OutputRowsN,
        };
        let n_plan = plan_quant_sharding(&out_pair_spec, 4).unwrap();
        assert_eq!(n_plan.alignment_boundary, 2);
        for s in &n_plan.slices {
            assert_eq!(s.offset % 2, 0);
            assert_eq!(s.len % 2, 0);
        }

        // 2. ih4_swar + group G=32 + Hadamard B=96 along K aligns on lcm(96, 32, 4) = 96.
        assert_eq!(k_axis_alignment_lcm(96, 32).unwrap(), 96);
        assert_eq!(k_axis_alignment_lcm(64, 128).unwrap(), 128);
        let ih4_k_spec = QuantShardTensorSpec {
            tensor_name: "blk.0.ffn_down".to_string(),
            format_id: "tv.ds_ih4_swar_v1".to_string(),
            vector_or_lattice: VectorOrLatticeSpec::Ih4Swar { bits_per_4: 6 },
            rows_n: 128,
            cols_k: 384, // 4 * 96
            group_size_g: 32,
            hadamard_block_b: 96,
            axis: QuantShardAxis::InputColsK,
        };
        let k_plan = plan_quant_sharding(&ih4_k_spec, 4).unwrap();
        assert_eq!(k_plan.alignment_boundary, 96);
        for s in &k_plan.slices {
            assert_eq!(s.offset % 96, 0);
            assert_eq!(s.len % 96, 0);
        }

        // 3. Independent per-GPU ceiling validation on 4x32 GiB V100 (all ranks <= 32 GiB).
        let v100_ok: Vec<PerGpuMemoryBudget> = (0..4)
            .map(|rank| PerGpuMemoryBudget {
                rank,
                ceiling_bytes: 32 * GIB,
                resident_weights_bytes: 20 * GIB,
                kv_cache_bytes: 6 * GIB,
                activation_workspace_bytes: 3 * GIB,
                comm_buffer_bytes: GIB,
            })
            .collect();
        let audit = validate_per_gpu_ceilings(&v100_ok).unwrap();
        assert_eq!(audit.aggregate_peak_bytes, 120 * GIB);
        assert_eq!(audit.aggregate_ceiling_bytes, 128 * GIB);

        // 4. Two-phase READY -> COMMIT(epoch, plan_id) -> ACK with Split-K single bias application.
        let mut coord = QuantActivationCoordinator::new(4, vec![101, 102]).unwrap();
        let rank_plans: Vec<(usize, Digest)> = (0..4).map(|r| (r, k_plan.plan_id)).collect();
        coord.enter_ready(1, k_plan.plan_id, &rank_plans).unwrap();
        assert!(coord.published_output().is_none());

        coord.stage_rank_partial(0, vec![1.0, 2.0, 3.0]).unwrap();
        coord.stage_rank_partial(1, vec![0.5, 1.5, 2.5]).unwrap();
        coord.stage_rank_partial(2, vec![-0.5, 0.5, 1.5]).unwrap();
        coord.stage_rank_partial(3, vec![2.0, -1.0, 0.0]).unwrap();
        // Partials are NEVER exposed before ACK.
        assert!(coord.published_output().is_none());

        coord.commit(1, k_plan.plan_id, &rank_plans).unwrap();
        let bias = [10.0_f32, 20.0, 30.0];
        let outcome = coord
            .ack_and_finalize(1, k_plan.plan_id, &[0, 1, 2, 3], Some(&bias), 3)
            .unwrap();
        // Sum of partials = [3.0, 3.0, 7.0]; + bias strictly ONCE = [13.0, 23.0, 37.0].
        assert_eq!(outcome.bias_applied_count, 1);
        assert_eq!(outcome.output, vec![13.0, 23.0, 37.0]);
        assert!(matches!(
            coord.phase(),
            QuantActivationPhase::Acked { epoch: 1, .. }
        ));
        assert_eq!(coord.published_output(), Some(&outcome));
    }

    #[test]
    fn t_q34_neg_rejects_odd_outpair_torn_k_v100_single_rank_oom_plan_mismatch_and_rank_drop() {
        // 1. OutPair odd shard_rows along N -> BlockGeometry (exit 52).
        let out_pair_spec = QuantShardTensorSpec {
            tensor_name: "blk.0.ffn_gate".to_string(),
            format_id: "tv.ds_pair_v1".to_string(),
            vector_or_lattice: VectorOrLatticeSpec::OutPair { bits_per_pair: 4 },
            rows_n: 10,
            cols_k: 128,
            group_size_g: 128,
            hadamard_block_b: 1,
            axis: QuantShardAxis::OutputRowsN,
        };
        let odd_slices = vec![
            QuantShardSlice {
                rank: 0,
                offset: 0,
                len: 5,
            },
            QuantShardSlice {
                rank: 1,
                offset: 5,
                len: 5,
            },
        ];
        let odd_err = validate_explicit_quant_sharding(&out_pair_spec, &odd_slices).unwrap_err();
        assert_eq!(odd_err.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(odd_err.cli_exit_code(), 52);

        // 2. Torn K-axis block violating lcm(B=64, G=32, 4) = 64 -> DomainMismatch (exit 54).
        let ih4_k_spec = QuantShardTensorSpec {
            tensor_name: "blk.0.ffn_down".to_string(),
            format_id: "tv.ds_ih4_swar_v1".to_string(),
            vector_or_lattice: VectorOrLatticeSpec::Ih4Swar { bits_per_4: 6 },
            rows_n: 64,
            cols_k: 128,
            group_size_g: 32,
            hadamard_block_b: 64,
            axis: QuantShardAxis::InputColsK,
        };
        let torn_k_slices = vec![
            QuantShardSlice {
                rank: 0,
                offset: 0,
                len: 32,
            },
            QuantShardSlice {
                rank: 1,
                offset: 32,
                len: 96,
            },
        ];
        let torn_err = validate_explicit_quant_sharding(&ih4_k_spec, &torn_k_slices).unwrap_err();
        assert_eq!(torn_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(torn_err.cli_exit_code(), 54);

        // 3. 4x32 GiB V100: aggregate 110 GiB < 128 GiB, but rank 3 peak 34 GiB > 32 GiB -> BudgetInfeasible (exit 61).
        let v100_imbalanced = vec![
            PerGpuMemoryBudget {
                rank: 0,
                ceiling_bytes: 32 * GIB,
                resident_weights_bytes: 24 * GIB,
                kv_cache_bytes: 2 * GIB,
                activation_workspace_bytes: 0,
                comm_buffer_bytes: 0,
            },
            PerGpuMemoryBudget {
                rank: 1,
                ceiling_bytes: 32 * GIB,
                resident_weights_bytes: 24 * GIB,
                kv_cache_bytes: 2 * GIB,
                activation_workspace_bytes: 0,
                comm_buffer_bytes: 0,
            },
            PerGpuMemoryBudget {
                rank: 2,
                ceiling_bytes: 32 * GIB,
                resident_weights_bytes: 22 * GIB,
                kv_cache_bytes: 2 * GIB,
                activation_workspace_bytes: 0,
                comm_buffer_bytes: 0,
            },
            PerGpuMemoryBudget {
                rank: 3,
                ceiling_bytes: 32 * GIB,
                resident_weights_bytes: 30 * GIB,
                kv_cache_bytes: 3 * GIB,
                activation_workspace_bytes: GIB,
                comm_buffer_bytes: 0,
            },
        ];
        let oom_err = validate_per_gpu_ceilings(&v100_imbalanced).unwrap_err();
        assert_eq!(oom_err.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
        assert_eq!(oom_err.cli_exit_code(), 61);

        // 4. Two-phase plan_id mismatch -> SnapshotLeaseConflict (exit 64) + aborted requests.
        let plan_a = Digest::hash_domain("test", b"plan_a");
        let plan_b = Digest::hash_domain("test", b"plan_b");
        let mut coord_mismatch = QuantActivationCoordinator::new(2, vec![501, 502]).unwrap();
        let mm_err = coord_mismatch
            .enter_ready(1, plan_a, &[(0, plan_a), (1, plan_b)])
            .unwrap_err();
        assert_eq!(
            mm_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(mm_err.cli_exit_code(), 64);
        assert_eq!(coord_mismatch.aborted_requests(), &[501, 502]);
        assert!(coord_mismatch.published_output().is_none());

        // 5. Rank drop after COMMIT purges staged partials (zero dirty tensor leak) and aborts requests.
        let mut coord_drop = QuantActivationCoordinator::new(2, vec![701, 702]).unwrap();
        coord_drop
            .enter_ready(2, plan_a, &[(0, plan_a), (1, plan_a)])
            .unwrap();
        coord_drop.stage_rank_partial(0, vec![42.0, 99.0]).unwrap();
        coord_drop.stage_rank_partial(1, vec![1.0, 2.0]).unwrap();
        coord_drop
            .commit(2, plan_a, &[(0, plan_a), (1, plan_a)])
            .unwrap();
        let aborted = coord_drop.mark_rank_dropped(1, 2);
        assert_eq!(aborted, vec![701, 702]);
        assert_eq!(coord_drop.staged_partial_count(), 0);
        assert!(coord_drop.published_output().is_none());

        let ack_err = coord_drop
            .ack_and_finalize(2, plan_a, &[0], None, 2)
            .unwrap_err();
        assert_eq!(
            ack_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert!(coord_drop.published_output().is_none());
    }
}
