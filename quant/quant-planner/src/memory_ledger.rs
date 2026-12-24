//! Multi-domain execution-phase memory timeline ledger (`Q23`, §8.2, §8.3).

pub use crate::capacity::{
    BASELINE_CONTEXT_TOKENS_1M, CapacityInput, CapacityReport, DS41_ENGRAM_4K_L1_PAGES,
    DS41_ENGRAM_4K_L14_PAGES, DS41_ENGRAM_4K_LEAF_HASH_BYTES, DS41_ENGRAM_4K_PAGE_BYTES,
    DS41_ENGRAM_4K_ROWS_PER_PAGE, DS41_ENGRAM_4K_SSD_BYTES, DS41_ENGRAM_4K_TOTAL_PAGES,
    DS41_ENGRAM_16K_L1_PAGES, DS41_ENGRAM_16K_L14_PAGES, DS41_ENGRAM_16K_LEAF_HASH_BYTES,
    DS41_ENGRAM_16K_PAGE_BYTES, DS41_ENGRAM_16K_ROWS_PER_PAGE, DS41_ENGRAM_16K_SSD_BYTES,
    DS41_ENGRAM_16K_TOTAL_PAGES, DS41_ENGRAM_L1_ROWS, DS41_ENGRAM_L14_ROWS,
    DS41_ENGRAM_RESIDENT_PROJ_BYTES, DS41_ENGRAM_ROW_BYTES, DS41_ENGRAM_TOTAL_ROWS,
    DS41_FIXED_FULL_MULTIMODAL_BYTES, DS41_FIXED_TEXT_ONLY_BYTES, DS41_FIXED_TEXT_PLUS_MTP_BYTES,
    DS41_PROJECTION_COLS, DS41_PROJECTION_ROWS, DS41_PROJECTIONS_PER_EXPERT,
    DS41_ROUTED_EXPERTS_PER_LAYER, DS41_ROUTED_LAYERS, DS41_ROUTED_PROJECTIONS,
    DS41_ROUTED_SCALARS, DS41_SCALARS_PER_PROJECTION, Ds41EngramPageAccounting, Ds41EngramPageTier,
    Ds41FixedProfile, GIB, MIB, SHA256_BYTES, ds41_ideal_routed_bitstream_bytes,
    ds41_reference_capacity,
};
pub use crate::counterexample::{
    COUNTEREXAMPLE_96GIB_BASE_BYTES, COUNTEREXAMPLE_96GIB_BITMAP_BYTES,
    COUNTEREXAMPLE_96GIB_CEILING_BYTES, COUNTEREXAMPLE_96GIB_DEFICIT_BYTES,
    COUNTEREXAMPLE_96GIB_FIXED_BYTES, COUNTEREXAMPLE_96GIB_GROUP_SIZE,
    COUNTEREXAMPLE_96GIB_RANK_BLOCKS, COUNTEREXAMPLE_96GIB_RANK_INDEX_BYTES,
    COUNTEREXAMPLE_96GIB_SPARSE_RESIDUAL_BYTES, COUNTEREXAMPLE_96GIB_TOTAL_BYTES,
    COUNTEREXAMPLE_96GIB_TOTAL_GROUPS, build_96gib_infeasible_counterexample,
    ceilings_from_devices, ledger_from_binding_table,
};

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tensvode_backend_device::{BackendKind, DeviceDescriptor};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::validate_non_empty_id;

/// Domain tag for canonical memory ledger report digests (`TVQ1:memory_ledger_v1`).
pub const MEMORY_LEDGER_DOMAIN: &str = "memory_ledger_v1";

/// Canonical role tags for sparse residual accounting completeness checks.
pub const ROLE_SPARSE_RESIDUAL: &str = "sparse_residual";
pub const ROLE_RESIDUAL_BITMAP: &str = "residual_bitmap";
pub const ROLE_RESIDUAL_POPCNT: &str = "residual_popcnt";

/// Strongly-typed memory domain identifier (e.g. `"uma0"`, `"cuda0"`..`"cuda3"`, `"host_pinned"`, `"nvme_io"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MemoryDomainId(pub String);

impl MemoryDomainId {
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    #[must_use]
    pub fn uma0() -> Self {
        Self("uma0".to_string())
    }

    #[must_use]
    pub fn cuda(index: u32) -> Self {
        Self(format!("cuda{index}"))
    }

    #[must_use]
    pub fn rocm(index: u32) -> Self {
        Self(format!("rocm{index}"))
    }

    #[must_use]
    pub fn host_rss() -> Self {
        Self("host_rss".to_string())
    }

    #[must_use]
    pub fn host_pinned() -> Self {
        Self("host_pinned".to_string())
    }

    #[must_use]
    pub fn nvme_io() -> Self {
        Self("nvme_io".to_string())
    }

    /// Maps a [`DeviceDescriptor`] to an independent per-device memory domain.
    #[must_use]
    pub fn from_device(device: &DeviceDescriptor) -> Self {
        if device.unified_memory {
            Self(format!("uma{}", device.id.0))
        } else {
            let prefix = match device.kind {
                BackendKind::Cuda => "cuda",
                BackendKind::Metal => "metal",
                BackendKind::Cpu => "cpu",
                BackendKind::Cann => "cann",
                BackendKind::Vulkan => "vulkan",
                BackendKind::Rocm => "rocm",
                BackendKind::IntelXpu => "xpu",
                BackendKind::Wgpu => "wgpu",
            };
            Self(format!("{prefix}{}", device.id.0))
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` if this domain represents unified CPU/GPU memory (`"uma..."`).
    #[must_use]
    pub fn is_uma(&self) -> bool {
        self.0.starts_with("uma")
    }
}

impl fmt::Display for MemoryDomainId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Execution lifecycle phases audited independently on every memory domain (§8.2, `Q23`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExecutionPhase {
    ColdLoad,
    PrefillPeak,
    MultiSlotDecodePeak,
    HotSwapDualResidentPeak,
}

impl ExecutionPhase {
    pub const ALL: [Self; 4] = [
        Self::ColdLoad,
        Self::PrefillPeak,
        Self::MultiSlotDecodePeak,
        Self::HotSwapDualResidentPeak,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ColdLoad => "cold_load",
            Self::PrefillPeak => "prefill_peak",
            Self::MultiSlotDecodePeak => "multi_slot_decode_peak",
            Self::HotSwapDualResidentPeak => "hot_swap_dual_resident_peak",
        }
    }

    pub(crate) fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        let tag = match self {
            Self::ColdLoad => 0_u8,
            Self::PrefillPeak => 1_u8,
            Self::MultiSlotDecodePeak => 2_u8,
            Self::HotSwapDualResidentPeak => 3_u8,
        };
        enc.write_u8(tag);
    }
}

impl fmt::Display for ExecutionPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Independent hard memory ceiling and reserve for a single [`MemoryDomainId`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryDomainCeiling {
    pub domain: MemoryDomainId,
    pub ceiling_bytes: u64,
    pub reserve_bytes: u64,
}

impl MemoryDomainCeiling {
    #[must_use]
    pub fn from_device(device: &DeviceDescriptor, reserve_bytes: u64) -> Self {
        Self {
            domain: MemoryDomainId::from_device(device),
            ceiling_bytes: device.total_memory.0 as u64,
            reserve_bytes,
        }
    }
}

/// One memory allocation tracked across one or more [`ExecutionPhase`]s on a single domain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryAllocation {
    pub allocation_id: String,
    pub domain: MemoryDomainId,
    pub bytes: u64,
    pub phases: Vec<ExecutionPhase>,
    pub shared_uma_physical_id: Option<String>,
    pub role: String,
}

/// Per-`(domain, phase)` exact memory accounting record produced by [`MemoryTimelineLedger::evaluate`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainPhaseUsage {
    pub domain: MemoryDomainId,
    pub phase: ExecutionPhase,
    pub live_bytes: u64,
    pub reserve_bytes: u64,
    pub required_bytes: u64,
    pub ceiling_bytes: u64,
    pub headroom_bytes: u64,
    pub deficit_bytes: u64,
    pub deduplicated_bytes: u64,
    pub active_allocations: usize,
}

/// Per-domain peak summary across all four [`ExecutionPhase`]s.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainPeakSummary {
    pub domain: MemoryDomainId,
    pub peak_phase: ExecutionPhase,
    pub peak_live_bytes: u64,
    pub reserve_bytes: u64,
    pub peak_required_bytes: u64,
    pub ceiling_bytes: u64,
    pub max_deficit_bytes: u64,
    pub feasible: bool,
}

/// Complete deterministic report from [`MemoryTimelineLedger::evaluate`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryLedgerReport {
    pub feasible: bool,
    pub max_deficit_bytes: u64,
    pub worst_domain: Option<MemoryDomainId>,
    pub worst_phase: Option<ExecutionPhase>,
    pub domain_peaks: BTreeMap<MemoryDomainId, DomainPeakSummary>,
    pub phase_matrix: BTreeMap<(MemoryDomainId, ExecutionPhase), DomainPhaseUsage>,
    pub total_deduplicated_bytes: u64,
    pub ledger_digest: Digest,
}

/// Multi-domain execution-phase memory timeline ledger (`Q23`, §8.2).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryTimelineLedger {
    allocations: Vec<MemoryAllocation>,
}

impl MemoryTimelineLedger {
    #[must_use]
    pub fn new() -> Self {
        Self {
            allocations: Vec::new(),
        }
    }

    pub(crate) fn from_trusted_allocations(allocations: Vec<MemoryAllocation>) -> Self {
        Self { allocations }
    }

    /// Constructs a validated ledger from an allocation list.
    pub fn from_allocations(allocations: Vec<MemoryAllocation>) -> CoreResult<Self> {
        let mut ledger = Self::new();
        for alloc in allocations {
            ledger.add_allocation(alloc)?;
        }
        Ok(ledger)
    }

    /// Validates and registers an allocation in the ledger.
    pub fn add_allocation(&mut self, alloc: MemoryAllocation) -> CoreResult<()> {
        validate_allocation(&alloc, "MemoryTimelineLedger::add_allocation")?;
        self.allocations.push(alloc);
        Ok(())
    }

    #[must_use]
    pub fn allocations(&self) -> &[MemoryAllocation] {
        &self.allocations
    }

    /// Evaluates exact `live_bytes[domain, phase] + reserve[domain] <= ceiling[domain]` across all domains.
    pub fn evaluate(&self, ceilings: &[MemoryDomainCeiling]) -> CoreResult<MemoryLedgerReport> {
        let ceiling_map = validate_and_index_ceilings(ceilings)?;
        let merged = self.merge_and_validate_allocations(&ceiling_map)?;

        let mut phase_matrix = BTreeMap::new();
        let mut domain_peaks = BTreeMap::new();
        let mut total_deduplicated_bytes = 0_u64;
        let mut feasible = true;
        let mut max_deficit_bytes = 0_u64;
        let mut worst_domain: Option<MemoryDomainId> = None;
        let mut worst_phase: Option<ExecutionPhase> = None;

        for (domain, ceiling) in &ceiling_map {
            let mut peak_phase = ExecutionPhase::ColdLoad;
            let mut peak_live_bytes = 0_u64;
            let mut peak_required_bytes = ceiling.reserve_bytes;
            let mut domain_max_dedup_bytes = 0_u64;
            let mut domain_max_deficit = 0_u64;
            let mut domain_feasible = true;

            for phase in ExecutionPhase::ALL {
                let usage = evaluate_domain_phase(domain, phase, ceiling, &merged)?;
                domain_max_dedup_bytes = domain_max_dedup_bytes.max(usage.deduplicated_bytes);
                if usage.required_bytes > peak_required_bytes
                    || (usage.required_bytes == peak_required_bytes
                        && usage.live_bytes > peak_live_bytes)
                {
                    peak_phase = phase;
                    peak_live_bytes = usage.live_bytes;
                    peak_required_bytes = usage.required_bytes;
                }
                if usage.deficit_bytes > 0 {
                    domain_feasible = false;
                    feasible = false;
                    domain_max_deficit = domain_max_deficit.max(usage.deficit_bytes);
                    if usage.deficit_bytes > max_deficit_bytes {
                        max_deficit_bytes = usage.deficit_bytes;
                        worst_domain = Some(domain.clone());
                        worst_phase = Some(phase);
                    }
                }
                phase_matrix.insert((domain.clone(), phase), usage);
            }

            total_deduplicated_bytes = checked_add_u64(
                total_deduplicated_bytes,
                domain_max_dedup_bytes,
                "total_deduplicated_bytes overflow",
            )?;
            domain_peaks.insert(
                domain.clone(),
                DomainPeakSummary {
                    domain: domain.clone(),
                    peak_phase,
                    peak_live_bytes,
                    reserve_bytes: ceiling.reserve_bytes,
                    peak_required_bytes,
                    ceiling_bytes: ceiling.ceiling_bytes,
                    max_deficit_bytes: domain_max_deficit,
                    feasible: domain_feasible,
                },
            );
        }

        let ledger_digest = compute_ledger_digest(&phase_matrix);
        Ok(MemoryLedgerReport {
            feasible,
            max_deficit_bytes,
            worst_domain,
            worst_phase,
            domain_peaks,
            phase_matrix,
            total_deduplicated_bytes,
            ledger_digest,
        })
    }

    /// Evaluates the ledger and returns `Err(QuantErrorCode::BudgetInfeasible)` (exit 61) on any breach.
    pub fn enforce(&self, ceilings: &[MemoryDomainCeiling]) -> CoreResult<MemoryLedgerReport> {
        let report = self.evaluate(ceilings)?;
        if !report.feasible {
            let detail = match (&report.worst_domain, report.worst_phase) {
                (Some(d), Some(p)) => match report.phase_matrix.get(&(d.clone(), p)) {
                    Some(u) => format!(
                        "domain `{d}` phase `{p}` requires {} B (live {} B + reserve {} B) > ceiling {} B (deficit {} B)",
                        u.required_bytes,
                        u.live_bytes,
                        u.reserve_bytes,
                        u.ceiling_bytes,
                        u.deficit_bytes
                    ),
                    None => format!(
                        "domain `{d}` phase `{p}` exceeded ceiling by {} B",
                        report.max_deficit_bytes
                    ),
                },
                _ => format!(
                    "memory ledger exceeded ceiling by {} B",
                    report.max_deficit_bytes
                ),
            };
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "MemoryTimelineLedger::enforce",
                detail,
            ));
        }
        Ok(report)
    }

    fn merge_and_validate_allocations(
        &self,
        ceiling_map: &BTreeMap<MemoryDomainId, MemoryDomainCeiling>,
    ) -> CoreResult<BTreeMap<String, MergedAllocation>> {
        let mut merged: BTreeMap<String, MergedAllocation> = BTreeMap::new();
        for alloc in &self.allocations {
            validate_allocation(alloc, "MemoryTimelineLedger::evaluate")?;
            if !ceiling_map.contains_key(&alloc.domain) {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "MemoryTimelineLedger::evaluate",
                    format!(
                        "allocation `{}` targets undeclared memory domain `{}`",
                        alloc.allocation_id, alloc.domain
                    ),
                ));
            }
            if let Some(existing) = merged.get_mut(&alloc.allocation_id) {
                if existing.domain != alloc.domain
                    || existing.bytes != alloc.bytes
                    || existing.shared_uma_physical_id != alloc.shared_uma_physical_id
                {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "MemoryTimelineLedger::evaluate",
                        format!(
                            "conflicting duplicate allocation_id `{}` (domain/bytes/physical_id mismatch)",
                            alloc.allocation_id
                        ),
                    ));
                }
                for &p in &alloc.phases {
                    if !existing.phases.insert(p) {
                        *existing.duplicate_phase_hits.entry(p).or_insert(0) += 1;
                    }
                }
            } else {
                let mut phases = BTreeSet::new();
                let mut duplicate_phase_hits = BTreeMap::new();
                for &p in &alloc.phases {
                    if !phases.insert(p) {
                        *duplicate_phase_hits.entry(p).or_insert(0) += 1;
                    }
                }
                merged.insert(
                    alloc.allocation_id.clone(),
                    MergedAllocation {
                        domain: alloc.domain.clone(),
                        bytes: alloc.bytes,
                        phases,
                        duplicate_phase_hits,
                        shared_uma_physical_id: alloc.shared_uma_physical_id.clone(),
                        role: alloc.role.clone(),
                    },
                );
            }
        }
        Ok(merged)
    }
}

struct MergedAllocation {
    domain: MemoryDomainId,
    bytes: u64,
    phases: BTreeSet<ExecutionPhase>,
    duplicate_phase_hits: BTreeMap<ExecutionPhase, u64>,
    shared_uma_physical_id: Option<String>,
    role: String,
}

fn validate_allocation(alloc: &MemoryAllocation, ctx: &str) -> CoreResult<()> {
    validate_non_empty_id("MemoryAllocation.allocation_id", &alloc.allocation_id)?;
    validate_non_empty_id("MemoryAllocation.domain", &alloc.domain.0)?;
    validate_non_empty_id("MemoryAllocation.role", &alloc.role)?;
    if alloc.phases.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!(
                "allocation `{}` must cover at least one ExecutionPhase",
                alloc.allocation_id
            ),
        ));
    }
    if let Some(ref phys) = alloc.shared_uma_physical_id {
        validate_non_empty_id("MemoryAllocation.shared_uma_physical_id", phys)?;
    }
    Ok(())
}

fn validate_and_index_ceilings(
    ceilings: &[MemoryDomainCeiling],
) -> CoreResult<BTreeMap<MemoryDomainId, MemoryDomainCeiling>> {
    if ceilings.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "MemoryTimelineLedger::evaluate",
            "at least one MemoryDomainCeiling is required",
        ));
    }
    let mut map = BTreeMap::new();
    for c in ceilings {
        validate_non_empty_id("MemoryDomainCeiling.domain", &c.domain.0)?;
        if map.insert(c.domain.clone(), c.clone()).is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "MemoryTimelineLedger::evaluate",
                format!(
                    "duplicate ceiling for domain `{}` (independent per-domain ceilings required)",
                    c.domain
                ),
            ));
        }
    }
    Ok(map)
}

fn evaluate_domain_phase(
    domain: &MemoryDomainId,
    phase: ExecutionPhase,
    ceiling: &MemoryDomainCeiling,
    merged: &BTreeMap<String, MergedAllocation>,
) -> CoreResult<DomainPhaseUsage> {
    let mut live_bytes = 0_u64;
    let mut deduplicated_bytes = 0_u64;
    let mut active_allocations = 0_usize;
    let mut uma_physical: BTreeMap<String, u64> = BTreeMap::new();
    let mut has_sparse_residual = false;
    let mut residual_bitmap_bytes = 0_u64;
    let mut residual_popcnt_bytes = 0_u64;

    for alloc in merged.values() {
        if &alloc.domain != domain || !alloc.phases.contains(&phase) {
            continue;
        }
        active_allocations += 1;
        if let Some(&dup_hits) = alloc.duplicate_phase_hits.get(&phase) {
            let saved = alloc.bytes.checked_mul(dup_hits).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "MemoryTimelineLedger::evaluate",
                    "deduplicated_bytes u64 overflow",
                )
            })?;
            deduplicated_bytes = checked_add_u64(deduplicated_bytes, saved, "dedup overflow")?;
        }

        let charged = charge_uma_aware(domain, alloc, &mut uma_physical, &mut deduplicated_bytes)?;
        live_bytes = checked_add_u64(
            live_bytes,
            charged,
            "live_bytes u64 overflow in domain/phase",
        )?;

        if alloc.bytes > 0 {
            match alloc.role.as_str() {
                ROLE_SPARSE_RESIDUAL => has_sparse_residual = true,
                ROLE_RESIDUAL_BITMAP => {
                    has_sparse_residual = true;
                    residual_bitmap_bytes = checked_add_u64(
                        residual_bitmap_bytes,
                        charged,
                        "residual_bitmap_bytes overflow",
                    )?;
                }
                ROLE_RESIDUAL_POPCNT => {
                    residual_popcnt_bytes = checked_add_u64(
                        residual_popcnt_bytes,
                        charged,
                        "residual_popcnt_bytes overflow",
                    )?;
                }
                _ => {}
            }
        }
    }

    if has_sparse_residual {
        let min_rank = if residual_bitmap_bytes > 0 {
            residual_bitmap_bytes
                .div_ceil(64)
                .checked_mul(4)
                .ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "MemoryTimelineLedger::evaluate",
                        "residual rank index requirement overflow",
                    )
                })?
        } else {
            4
        };
        if residual_popcnt_bytes < min_rank {
            return Err(CoreError::quant(
                QuantErrorCode::ResidualChainBroken,
                "MemoryTimelineLedger::evaluate",
                format!(
                    "domain `{domain}` phase `{phase}` declares sparse residual/bitmap ({residual_bitmap_bytes} B) without sufficient 512-group u32 popcnt rank index (found {residual_popcnt_bytes} B, required >= {min_rank} B)"
                ),
            ));
        }
    }

    let required_bytes = checked_add_u64(
        live_bytes,
        ceiling.reserve_bytes,
        "live_bytes + reserve_bytes u64 overflow",
    )?;
    let (headroom_bytes, deficit_bytes) = if required_bytes <= ceiling.ceiling_bytes {
        (ceiling.ceiling_bytes - required_bytes, 0)
    } else {
        (0, required_bytes - ceiling.ceiling_bytes)
    };

    Ok(DomainPhaseUsage {
        domain: domain.clone(),
        phase,
        live_bytes,
        reserve_bytes: ceiling.reserve_bytes,
        required_bytes,
        ceiling_bytes: ceiling.ceiling_bytes,
        headroom_bytes,
        deficit_bytes,
        deduplicated_bytes,
        active_allocations,
    })
}

fn charge_uma_aware(
    domain: &MemoryDomainId,
    alloc: &MergedAllocation,
    uma_physical: &mut BTreeMap<String, u64>,
    deduplicated_bytes: &mut u64,
) -> CoreResult<u64> {
    if !domain.is_uma() {
        return Ok(alloc.bytes);
    }
    let Some(ref phys_id) = alloc.shared_uma_physical_id else {
        return Ok(alloc.bytes);
    };
    match uma_physical.get_mut(phys_id) {
        Some(prev) => {
            if alloc.bytes > *prev {
                let delta = alloc.bytes - *prev;
                let saved = *prev;
                *prev = alloc.bytes;
                *deduplicated_bytes =
                    checked_add_u64(*deduplicated_bytes, saved, "UMA dedup overflow")?;
                Ok(delta)
            } else {
                *deduplicated_bytes =
                    checked_add_u64(*deduplicated_bytes, alloc.bytes, "UMA dedup overflow")?;
                Ok(0)
            }
        }
        None => {
            uma_physical.insert(phys_id.clone(), alloc.bytes);
            Ok(alloc.bytes)
        }
    }
}

fn checked_add_u64(lhs: u64, rhs: u64, msg: &str) -> CoreResult<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| CoreError::quant(QuantErrorCode::BlockGeometry, "MemoryTimelineLedger", msg))
}

fn compute_ledger_digest(
    phase_matrix: &BTreeMap<(MemoryDomainId, ExecutionPhase), DomainPhaseUsage>,
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_u64(phase_matrix.len() as u64);
    for ((domain, phase), usage) in phase_matrix {
        enc.write_str(domain.as_str());
        phase.canonical_encode(&mut enc);
        enc.write_u64(usage.live_bytes);
        enc.write_u64(usage.reserve_bytes);
        enc.write_u64(usage.ceiling_bytes);
        enc.write_u64(usage.deficit_bytes);
        enc.write_u64(usage.deduplicated_bytes);
    }
    enc.finish_domain(MEMORY_LEDGER_DOMAIN)
}
