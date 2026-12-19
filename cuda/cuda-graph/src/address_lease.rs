//! Two-phase CUDA KV address lease & generation retirement manager (`U16`, `address-lease.json`).
//!
//! Enforces:
//! - Two-phase KV growth: if allocating the new generation fails (OOM), the active old generation
//!   remains intact and runnable with zero corruption.
//! - Weight & scale allocation lease pinning: pressure eviction CANNOT free allocations held by
//!   any active or draining graph generation until its async completion ticket retires.
//! - Explicit truncate epoch validation: truncating KV bumps `truncate_epoch` so stale captured
//!   graphs are rejected fail-closed before submission.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::AllocationId;

/// Immutable address & generation descriptor bound to a captured CUDA graph (`U16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvAddressGeneration {
    pub generation_id: u64,
    pub kv_base_addr: u64,
    pub kv_capacity_tokens: usize,
    pub truncate_epoch: u64,
    pub plan_digest: String,
    pub pinned_allocs: Vec<AllocationId>,
}

/// Manages active + draining KV address generations and weight/scale eviction pinning (`U16`).
#[derive(Clone, Debug)]
pub struct TwoPhaseKvLeaseManager {
    active: KvAddressGeneration,
    draining: BTreeMap<u64, KvAddressGeneration>,
    next_generation_id: u64,
}

impl TwoPhaseKvLeaseManager {
    pub fn new(
        kv_base_addr: u64,
        kv_capacity_tokens: usize,
        plan_digest: impl Into<String>,
        pinned_allocs: Vec<AllocationId>,
    ) -> CoreResult<Self> {
        if kv_base_addr == 0 || kv_capacity_tokens == 0 {
            return Err(CoreError::InvalidLayout(
                "KV address and capacity must be non-zero",
            ));
        }
        Ok(Self {
            active: KvAddressGeneration {
                generation_id: 1,
                kv_base_addr,
                kv_capacity_tokens,
                truncate_epoch: 0,
                plan_digest: plan_digest.into(),
                pinned_allocs,
            },
            draining: BTreeMap::new(),
            next_generation_id: 2,
        })
    }

    #[must_use]
    pub fn active(&self) -> &KvAddressGeneration {
        &self.active
    }

    /// Two-phase growth: allocates new KV backing first via `allocate_fn`; if `allocate_fn` fails
    /// (OOM), returns `Err` while leaving `self.active` completely unchanged and launchable!
    pub fn grow_two_phase<F>(
        &mut self,
        new_capacity_tokens: usize,
        new_plan_digest: impl Into<String>,
        new_pinned_allocs: Vec<AllocationId>,
        allocate_fn: F,
    ) -> CoreResult<u64>
    where
        F: FnOnce(usize) -> CoreResult<u64>,
    {
        if new_capacity_tokens <= self.active.kv_capacity_tokens {
            return Err(CoreError::Config(
                "two-phase KV growth requires new_capacity_tokens > current capacity",
            ));
        }
        // Phase 1: allocate new KV storage BEFORE retiring old generation.
        let new_base_addr = allocate_fn(new_capacity_tokens)?;
        if new_base_addr == 0 {
            return Err(CoreError::ResourceExhausted(
                "two-phase KV allocator returned null device address",
            ));
        }
        // Phase 2: move old generation into `draining` (keeping its pinned weights/scales alive)
        // and promote the new generation.
        let gen_id = self.next_generation_id;
        self.next_generation_id += 1;
        let old = std::mem::replace(
            &mut self.active,
            KvAddressGeneration {
                generation_id: gen_id,
                kv_base_addr: new_base_addr,
                kv_capacity_tokens: new_capacity_tokens,
                truncate_epoch: 0,
                plan_digest: new_plan_digest.into(),
                pinned_allocs: new_pinned_allocs,
            },
        );
        self.active.truncate_epoch = old.truncate_epoch;
        self.draining.insert(old.generation_id, old);
        Ok(gen_id)
    }

    /// Records KV truncation, immediately invalidating any graph captured on an older `truncate_epoch`.
    pub fn record_truncate(&mut self) -> u64 {
        self.active.truncate_epoch = self.active.truncate_epoch.saturating_add(1);
        self.active.truncate_epoch
    }

    /// Retires a draining generation ONLY after its GPU completion event finishes.
    pub fn retire_draining_generation(
        &mut self,
        generation_id: u64,
        gpu_completed: bool,
    ) -> CoreResult<Vec<AllocationId>> {
        if !gpu_completed {
            return Err(CoreError::InvalidLayout(
                "cannot retire draining CUDA generation before GPU completion",
            ));
        }
        let old = self
            .draining
            .remove(&generation_id)
            .ok_or(CoreError::Config("unknown draining generation_id"))?;
        Ok(old.pinned_allocs)
    }

    /// Returns true if `alloc` can be safely evicted under memory pressure (false if pinned by
    /// either the active generation OR any still-draining older graph generation!).
    #[must_use]
    pub fn can_evict_allocation(&self, alloc: AllocationId) -> bool {
        if self.active.pinned_allocs.contains(&alloc) {
            return false;
        }
        for entry in self.draining.values() {
            if entry.pinned_allocs.contains(&alloc) {
                return false;
            }
        }
        true
    }

    /// Returns the union of all currently pinned weight/scale allocations across active & draining graphs.
    #[must_use]
    pub fn all_pinned_allocations(&self) -> BTreeSet<AllocationId> {
        let mut set: BTreeSet<AllocationId> = self.active.pinned_allocs.iter().copied().collect();
        for entry in self.draining.values() {
            set.extend(entry.pinned_allocs.iter().copied());
        }
        set
    }

    /// Pre-submission gate verifying plan digest, KV base address, capacity, and truncate epoch (`U16`).
    pub fn validate_submission(
        &self,
        captured: &KvAddressGeneration,
        required_tokens: usize,
    ) -> CoreResult<()> {
        if captured.generation_id != self.active.generation_id {
            return Err(CoreError::InvalidLayout(
                "stale CUDA graph generation rejected before submission",
            ));
        }
        if captured.kv_base_addr != self.active.kv_base_addr {
            return Err(CoreError::InvalidLayout(
                "CUDA graph KV base address mismatch rejected before submission",
            ));
        }
        if captured.truncate_epoch != self.active.truncate_epoch {
            return Err(CoreError::InvalidLayout(
                "CUDA graph stale after KV truncate; recapture required",
            ));
        }
        if captured.plan_digest != self.active.plan_digest {
            return Err(CoreError::InvalidLayout(
                "CUDA graph plan digest mismatch rejected before submission",
            ));
        }
        if required_tokens > self.active.kv_capacity_tokens {
            return Err(CoreError::ResourceExhausted(
                "required_tokens exceeds active KV capacity",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u16_oom_preserves_old_gen_eviction_respects_pinned_weights_and_truncate_invalidates_graph() {
        let mut mgr = TwoPhaseKvLeaseManager::new(
            0x1000_0000,
            4096,
            "plan_v1",
            vec![AllocationId(10), AllocationId(11)],
        )
        .unwrap();
        let captured_g1 = mgr.active().clone();
        mgr.validate_submission(&captured_g1, 2048).unwrap();

        // 1. OOM during two-phase growth leaves generation 1 intact & launchable!
        let oom = mgr.grow_two_phase(8192, "plan_v2", vec![AllocationId(20)], |_| {
            Err(CoreError::ResourceExhausted("simulated VRAM OOM"))
        });
        assert!(oom.is_err());
        assert_eq!(mgr.active().generation_id, 1);
        mgr.validate_submission(&captured_g1, 4096).unwrap();

        // 2. Successful growth moves g1 to draining; pressure eviction CANNOT free g1's weights yet!
        let g2 = mgr
            .grow_two_phase(8192, "plan_v2", vec![AllocationId(20)], |_| Ok(0x2000_0000))
            .unwrap();
        assert_eq!(g2, 2);
        assert!(!mgr.can_evict_allocation(AllocationId(10)));
        assert!(!mgr.can_evict_allocation(AllocationId(20)));
        assert!(mgr.can_evict_allocation(AllocationId(99)));
        assert!(mgr.retire_draining_generation(1, false).is_err());

        // After GPU completion, retiring g1 releases AllocationId(10) for eviction.
        let freed = mgr.retire_draining_generation(1, true).unwrap();
        assert_eq!(freed, vec![AllocationId(10), AllocationId(11)]);
        assert!(mgr.can_evict_allocation(AllocationId(10)));

        // 3. Truncate invalidates captured g2 graph!
        let captured_g2 = mgr.active().clone();
        mgr.validate_submission(&captured_g2, 5000).unwrap();
        mgr.record_truncate();
        assert!(mgr.validate_submission(&captured_g2, 1024).is_err());
    }
}
