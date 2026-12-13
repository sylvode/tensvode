//! `tensvode-runtime-resource` — Explicit memory budget ledger deduplicating shared backing buffers
//! by `AllocationId` so shared model weights & Radix KV pages are never double-counted.

use std::collections::HashMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize};

#[derive(Debug)]
struct TrackedAlloc {
    bytes: ByteSize,
    ref_count: usize,
}

#[derive(Debug)]
pub struct MemoryBudgetLedger {
    hard_limit: ByteSize,
    used_unique_bytes: usize,
    allocations: HashMap<AllocationId, TrackedAlloc>,
}

impl MemoryBudgetLedger {
    #[must_use]
    pub fn new(hard_limit: ByteSize) -> Self {
        Self {
            hard_limit,
            used_unique_bytes: 0,
            allocations: HashMap::new(),
        }
    }

    /// Registers a view or sequence lease onto `alloc_id` of `bytes`.
    /// Only charges `used_unique_bytes` on the FIRST reference to `alloc_id`!
    pub fn acquire_reference(&mut self, alloc_id: AllocationId, bytes: ByteSize) -> CoreResult<()> {
        if let Some(existing) = self.allocations.get_mut(&alloc_id) {
            existing.ref_count += 1;
            return Ok(());
        }
        let next = self
            .used_unique_bytes
            .checked_add(bytes.0)
            .ok_or(CoreError::ResourceExhausted("memory ledger overflow"))?;
        if next > self.hard_limit.0 {
            return Err(CoreError::ResourceExhausted(
                "admission rejected: unique AllocationId memory exceeds hard budget",
            ));
        }
        self.used_unique_bytes = next;
        self.allocations.insert(
            alloc_id,
            TrackedAlloc {
                bytes,
                ref_count: 1,
            },
        );
        Ok(())
    }

    pub fn release_reference(&mut self, alloc_id: AllocationId) {
        let mut remove = false;
        if let Some(existing) = self.allocations.get_mut(&alloc_id) {
            existing.ref_count = existing.ref_count.saturating_sub(1);
            if existing.ref_count == 0 {
                self.used_unique_bytes = self.used_unique_bytes.saturating_sub(existing.bytes.0);
                remove = true;
            }
        }
        if remove {
            self.allocations.remove(&alloc_id);
        }
    }

    #[must_use]
    pub const fn used_unique_bytes(&self) -> ByteSize {
        ByteSize(self.used_unique_bytes)
    }

    #[must_use]
    pub const fn available_bytes(&self) -> ByteSize {
        ByteSize(self.hard_limit.0.saturating_sub(self.used_unique_bytes))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn shared_allocation_id_is_charged_once_across_multiple_views() {
        let mut ledger = MemoryBudgetLedger::new(ByteSize(1024));
        ledger
            .acquire_reference(AllocationId(1), ByteSize(800))
            .unwrap();
        // Second view / sequence sharing AllocationId(1) must NOT double-charge 800B!
        ledger
            .acquire_reference(AllocationId(1), ByteSize(800))
            .unwrap();
        assert_eq!(ledger.used_unique_bytes(), ByteSize(800));

        // Distinct AllocationId(2) of 300B exceeds 1024B budget -> rejected!
        assert!(matches!(
            ledger.acquire_reference(AllocationId(2), ByteSize(300)),
            Err(CoreError::ResourceExhausted(_))
        ));

        ledger.release_reference(AllocationId(1));
        assert_eq!(ledger.used_unique_bytes(), ByteSize(800));
        ledger.release_reference(AllocationId(1));
        assert_eq!(ledger.used_unique_bytes(), ByteSize(0));
    }
}
