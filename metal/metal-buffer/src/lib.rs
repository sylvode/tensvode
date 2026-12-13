//! `tensvode-metal-buffer` — `MTLBuffer` wrapper enforcing `vm_page_size` alignment + sealed-immutable proof
//! for `bytesNoCopy` (falling back to managed copy otherwise) and submission-record reference retention.

use std::collections::BTreeMap;
use tensvode_backend_buffer::{BackingMutability, ManagedBuffer};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize, IsolationDomainId};
use tensvode_metal_device::MetalDeviceProfile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalStorageMode {
    SharedUnified,
    PrivateGpuOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalMappingOutcome {
    BytesNoCopyPageAligned,
    ManagedCopyFallback(&'static str),
}

#[derive(Debug)]
pub struct MetalBuffer {
    pub storage_mode: MetalStorageMode,
    pub mapping_outcome: MetalMappingOutcome,
    pub inner: ManagedBuffer,
}

impl MetalBuffer {
    #[must_use]
    pub fn allocate(
        profile: &MetalDeviceProfile,
        alloc_id: AllocationId,
        domain: IsolationDomainId,
        size: ByteSize,
        storage_mode: MetalStorageMode,
    ) -> Self {
        Self {
            storage_mode,
            mapping_outcome: MetalMappingOutcome::ManagedCopyFallback("fresh zeroed allocation"),
            inner: ManagedBuffer::allocate_zeroed(
                alloc_id,
                profile.descriptor.id,
                profile.descriptor.generation,
                domain,
                size,
            ),
        }
    }

    /// Evaluates Apple `MTLDevice::makeBuffer(bytesNoCopy:length:...)` invariants:
    /// `bytesNoCopy` is allowed ONLY when:
    /// 1. `mutability == BackingMutability::OsSealedImmutable` (never plain unsealed files or hardlinks!),
    /// 2. `host_addr % vm_page_size_bytes == 0`,
    /// 3. `raw_bytes.len() > 0 && raw_bytes.len() % vm_page_size_bytes == 0`,
    /// 4. `raw_bytes.len() <= profile.max_buffer_length.0`.
    ///
    /// Whenever any geometric condition fails on a valid payload, deterministically copies into an aligned managed buffer.
    pub fn from_host_region_checked(
        profile: &MetalDeviceProfile,
        alloc_id: AllocationId,
        domain: IsolationDomainId,
        host_addr: usize,
        raw_bytes: &[u8],
        mutability: BackingMutability,
    ) -> CoreResult<Self> {
        if raw_bytes.len() > profile.max_buffer_length.0 {
            return Err(CoreError::ResourceExhausted(
                "requested Metal buffer exceeds device maxBufferLength",
            ));
        }
        let page = profile.vm_page_size_bytes.max(4096);
        let outcome = if mutability != BackingMutability::OsSealedImmutable {
            MetalMappingOutcome::ManagedCopyFallback("source is not OS-sealed immutable")
        } else if host_addr % page != 0 {
            MetalMappingOutcome::ManagedCopyFallback("base address not aligned to vm_page_size")
        } else if raw_bytes.is_empty() || raw_bytes.len() % page != 0 {
            MetalMappingOutcome::ManagedCopyFallback(
                "byte length not a positive multiple of vm_page_size",
            )
        } else {
            MetalMappingOutcome::BytesNoCopyPageAligned
        };

        let inner = match outcome {
            MetalMappingOutcome::BytesNoCopyPageAligned => ManagedBuffer::from_immutable_sealed(
                alloc_id,
                profile.descriptor.id,
                profile.descriptor.generation,
                domain,
                raw_bytes.to_vec(),
                mutability,
            )?,
            MetalMappingOutcome::ManagedCopyFallback(_) => {
                let mut b = ManagedBuffer::allocate_zeroed(
                    alloc_id,
                    profile.descriptor.id,
                    profile.descriptor.generation,
                    domain,
                    ByteSize(raw_bytes.len()),
                );
                if !raw_bytes.is_empty() {
                    let mut g = b.try_borrow_write()?;
                    g.as_bytes_mut().copy_from_slice(raw_bytes);
                }
                b
            }
        };

        Ok(Self {
            storage_mode: MetalStorageMode::SharedUnified,
            mapping_outcome: outcome,
            inner,
        })
    }
}

/// Retains `AllocationId` references for in-flight command buffers until their `MTLSharedEvent` epoch completes.
#[derive(Debug, Default)]
pub struct MetalSubmissionRetainTable {
    in_flight_by_epoch: BTreeMap<u64, Vec<AllocationId>>,
}

impl MetalSubmissionRetainTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn retain_for_epoch(&mut self, epoch: u64, allocations: &[AllocationId]) {
        let entry = self.in_flight_by_epoch.entry(epoch).or_default();
        for &aid in allocations {
            if !entry.contains(&aid) {
                entry.push(aid);
            }
        }
    }

    pub fn release_completed_up_to(&mut self, completed_epoch: u64) -> usize {
        let keys: Vec<u64> = self
            .in_flight_by_epoch
            .range(..=completed_epoch)
            .map(|(&k, _)| k)
            .collect();
        let mut released = 0;
        for k in keys {
            if let Some(v) = self.in_flight_by_epoch.remove(&k) {
                released += v.len();
            }
        }
        released
    }

    #[must_use]
    pub fn is_retained(&self, alloc_id: AllocationId) -> bool {
        self.in_flight_by_epoch
            .values()
            .any(|list| list.contains(&alloc_id))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_metal_device::AppleGpuFamily;

    #[test]
    fn enforces_16k_page_and_seal_before_bytes_no_copy_and_retains_submissions() {
        let prof =
            MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple9M3, 16, "24C101");
        let dom = IsolationDomainId::authorized_public();
        let page_payload = vec![0x11_u8; 16_384];

        // Unsealed external file -> MUST fallback to managed copy even if 16KB-aligned!
        let b_unsealed = MetalBuffer::from_host_region_checked(
            &prof,
            AllocationId(1),
            dom,
            0x1000_0000,
            &page_payload,
            BackingMutability::MutableExternalOrManaged,
        )
        .unwrap();
        assert!(matches!(
            b_unsealed.mapping_outcome,
            MetalMappingOutcome::ManagedCopyFallback(_)
        ));

        // Sealed immutable + 16KB aligned address & length -> BytesNoCopyPageAligned!
        let b_nocopy = MetalBuffer::from_host_region_checked(
            &prof,
            AllocationId(2),
            dom,
            0x1000_0000,
            &page_payload,
            BackingMutability::OsSealedImmutable,
        )
        .unwrap();
        assert_eq!(
            b_nocopy.mapping_outcome,
            MetalMappingOutcome::BytesNoCopyPageAligned
        );

        // Misaligned base address -> ManagedCopyFallback!
        let b_misaligned = MetalBuffer::from_host_region_checked(
            &prof,
            AllocationId(3),
            dom,
            0x1000_1000, // 4KB aligned, NOT 16KB aligned!
            &page_payload,
            BackingMutability::OsSealedImmutable,
        )
        .unwrap();
        assert!(matches!(
            b_misaligned.mapping_outcome,
            MetalMappingOutcome::ManagedCopyFallback(_)
        ));

        let mut retain = MetalSubmissionRetainTable::new();
        retain.retain_for_epoch(5, &[AllocationId(2), AllocationId(3)]);
        assert!(retain.is_retained(AllocationId(2)));
        assert_eq!(retain.release_completed_up_to(4), 0);
        assert_eq!(retain.release_completed_up_to(5), 2);
        assert!(!retain.is_retained(AllocationId(2)));
    }
}
