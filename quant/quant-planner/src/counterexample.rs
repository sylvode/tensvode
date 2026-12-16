//! 96 GiB deterministic infeasible golden counterexample (`V02`, §8.3) and device/binding
//! ledger projection bridges (`Q23`).

use std::collections::{BTreeMap, BTreeSet};
use tensvode_backend_device::DeviceDescriptor;
use tensvode_quant_core::{CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::{QuantBindingTable, ResidencyKind};

use crate::capacity::{DS41_ROUTED_SCALARS, GIB};
use crate::memory_ledger::{
    ExecutionPhase, MemoryAllocation, MemoryDomainCeiling, MemoryDomainId, MemoryTimelineLedger,
    ROLE_RESIDUAL_BITMAP, ROLE_RESIDUAL_POPCNT, ROLE_SPARSE_RESIDUAL,
};

/// Exact constants for the §8.3 / `V02` 96 GiB deterministic infeasible golden counterexample.
pub const COUNTEREXAMPLE_96GIB_GROUP_SIZE: u64 = 128;
pub const COUNTEREXAMPLE_96GIB_TOTAL_GROUPS: u64 =
    DS41_ROUTED_SCALARS / COUNTEREXAMPLE_96GIB_GROUP_SIZE;
pub const COUNTEREXAMPLE_96GIB_BASE_BYTES: u64 = COUNTEREXAMPLE_96GIB_TOTAL_GROUPS * 18;
pub const COUNTEREXAMPLE_96GIB_SPARSE_RESIDUAL_BYTES: u64 = COUNTEREXAMPLE_96GIB_BASE_BYTES / 10;
pub const COUNTEREXAMPLE_96GIB_BITMAP_BYTES: u64 = COUNTEREXAMPLE_96GIB_TOTAL_GROUPS / 8;
pub const COUNTEREXAMPLE_96GIB_RANK_BLOCKS: u64 = COUNTEREXAMPLE_96GIB_TOTAL_GROUPS / 512;
pub const COUNTEREXAMPLE_96GIB_RANK_INDEX_BYTES: u64 = COUNTEREXAMPLE_96GIB_RANK_BLOCKS * 4;
/// Exact `ceil(17.17 * 2^30) = 18,436,147,119 B` computed in pure integer arithmetic.
pub const COUNTEREXAMPLE_96GIB_FIXED_BYTES: u64 =
    ((1717_u128 * (GIB as u128)).div_ceil(100)) as u64;
/// Exact total `103,085,475,759 B` across base + residual + bitmap + popcnt rank + fixed weights.
pub const COUNTEREXAMPLE_96GIB_TOTAL_BYTES: u64 = COUNTEREXAMPLE_96GIB_BASE_BYTES
    + COUNTEREXAMPLE_96GIB_SPARSE_RESIDUAL_BYTES
    + COUNTEREXAMPLE_96GIB_BITMAP_BYTES
    + COUNTEREXAMPLE_96GIB_RANK_INDEX_BYTES
    + COUNTEREXAMPLE_96GIB_FIXED_BYTES;
/// Hard 96 GiB ceiling (`103,079,215,104 B`).
pub const COUNTEREXAMPLE_96GIB_CEILING_BYTES: u64 = 96 * GIB;
/// Exact provable deficit (`6,260,655 B`) once the 512-group `u32` popcnt rank index is counted.
pub const COUNTEREXAMPLE_96GIB_DEFICIT_BYTES: u64 =
    COUNTEREXAMPLE_96GIB_TOTAL_BYTES - COUNTEREXAMPLE_96GIB_CEILING_BYTES;

/// Converts a slice of hardware [`DeviceDescriptor`]s into independent per-device ceilings.
///
/// Rejects duplicate device domain IDs and never merges discrete GPU memories into a virtual pool.
pub fn ceilings_from_devices(
    devices: &[DeviceDescriptor],
    reserve_bytes_per_device: u64,
) -> CoreResult<Vec<MemoryDomainCeiling>> {
    let mut out = Vec::with_capacity(devices.len());
    let mut seen = BTreeSet::new();
    for dev in devices {
        let ceiling = MemoryDomainCeiling::from_device(dev, reserve_bytes_per_device);
        if !seen.insert(ceiling.domain.clone()) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "ceilings_from_devices",
                format!("duplicate device memory domain `{}`", ceiling.domain),
            ));
        }
        out.push(ceiling);
    }
    Ok(out)
}

/// Projects a [`QuantBindingTable`] and per-variant byte sizes onto a [`MemoryTimelineLedger`].
pub fn ledger_from_binding_table(
    table: &QuantBindingTable,
    variant_bytes: &BTreeMap<Digest, u64>,
    resident_domain: &MemoryDomainId,
    host_pinned_domain: Option<&MemoryDomainId>,
    nvme_io_domain: Option<&MemoryDomainId>,
) -> CoreResult<MemoryTimelineLedger> {
    let mut ledger = MemoryTimelineLedger::new();
    for (key, binding) in &table.bindings {
        let &bytes = variant_bytes.get(&binding.variant_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "ledger_from_binding_table",
                format!(
                    "missing byte size for binding `{key}` variant {}",
                    binding.variant_id
                ),
            )
        })?;
        let domain = match binding.residency {
            ResidencyKind::Resident | ResidencyKind::DeviceTile => resident_domain.clone(),
            ResidencyKind::HostPinned => host_pinned_domain
                .cloned()
                .unwrap_or_else(MemoryDomainId::host_pinned),
            ResidencyKind::SsdPaged | ResidencyKind::SsdExpertStream => nvme_io_domain
                .cloned()
                .unwrap_or_else(MemoryDomainId::nvme_io),
        };
        let phases = match binding.residency {
            ResidencyKind::DeviceTile => vec![
                ExecutionPhase::PrefillPeak,
                ExecutionPhase::MultiSlotDecodePeak,
            ],
            _ => ExecutionPhase::ALL.to_vec(),
        };
        ledger.add_allocation(MemoryAllocation {
            allocation_id: format!("binding:{key}"),
            domain,
            bytes,
            phases,
            shared_uma_physical_id: None,
            role: format!("binding:{:?}", binding.residency),
        })?;
    }
    Ok(ledger)
}

/// Builds the exact §8.3 / `V02` 96 GiB deterministic infeasible golden counterexample:
///
/// - `40 * 384 * 3 = 46,080` projections of `5120 * 2304 = 543,581,798,400` scalars
/// - `G=128` 4-bit symmetric base: `4,246,732,800 * 18 = 76,441,190,400 B`
/// - 10% sparse residual: `7,644,119,040 B`
/// - Global group bitmap: `530,841,600 B`
/// - Per-512-group `u32` popcnt rank index: `8,294,400 * 4 = 33,177,600 B`
/// - Fixed non-routed weights: `ceil(17.17 * 2^30) = 18,436,147,119 B`
/// - Total = `103,085,475,759 B` vs `96 GiB = 103,079,215,104 B` -> exact deficit **`6,260,655 B`**.
#[must_use]
pub fn build_96gib_infeasible_counterexample() -> (Vec<MemoryDomainCeiling>, MemoryTimelineLedger) {
    let domain = MemoryDomainId::uma0();
    let ceilings = vec![MemoryDomainCeiling {
        domain: domain.clone(),
        ceiling_bytes: COUNTEREXAMPLE_96GIB_CEILING_BYTES,
        reserve_bytes: 0,
    }];
    let all_phases = ExecutionPhase::ALL.to_vec();
    let allocs = vec![
        MemoryAllocation {
            allocation_id: "ds41_routed_base_q4_g128".to_string(),
            domain: domain.clone(),
            bytes: COUNTEREXAMPLE_96GIB_BASE_BYTES,
            phases: all_phases.clone(),
            shared_uma_physical_id: None,
            role: "routed_base_q4".to_string(),
        },
        MemoryAllocation {
            allocation_id: "ds41_sparse_residual_10pct".to_string(),
            domain: domain.clone(),
            bytes: COUNTEREXAMPLE_96GIB_SPARSE_RESIDUAL_BYTES,
            phases: all_phases.clone(),
            shared_uma_physical_id: None,
            role: ROLE_SPARSE_RESIDUAL.to_string(),
        },
        MemoryAllocation {
            allocation_id: "ds41_residual_group_bitmap".to_string(),
            domain: domain.clone(),
            bytes: COUNTEREXAMPLE_96GIB_BITMAP_BYTES,
            phases: all_phases.clone(),
            shared_uma_physical_id: None,
            role: ROLE_RESIDUAL_BITMAP.to_string(),
        },
        MemoryAllocation {
            allocation_id: "ds41_residual_popcnt_rank_u32".to_string(),
            domain: domain.clone(),
            bytes: COUNTEREXAMPLE_96GIB_RANK_INDEX_BYTES,
            phases: all_phases.clone(),
            shared_uma_physical_id: None,
            role: ROLE_RESIDUAL_POPCNT.to_string(),
        },
        MemoryAllocation {
            allocation_id: "ds41_fixed_non_routed_weights".to_string(),
            domain,
            bytes: COUNTEREXAMPLE_96GIB_FIXED_BYTES,
            phases: all_phases,
            shared_uma_physical_id: None,
            role: "fixed_non_routed".to_string(),
        },
    ];
    (
        ceilings,
        MemoryTimelineLedger::from_trusted_allocations(allocs),
    )
}
