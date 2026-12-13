//! `tensvode-cuda-buffer` — Device VRAM, page-locked `HostPinned` DMA transfer buffers,
//! 256-byte aligned sub-view slicing, and async copy contract enforcement.

use tensvode_backend_buffer::ManagedBuffer;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize, IsolationDomainId};
use tensvode_cuda_device::CudaDeviceProfile;

/// Standard CUDA `cudaMalloc` 256-byte pitch/alignment guarantee for coalesced global & Tensor Core TMA loads.
pub const CUDA_DEVICE_ALIGNMENT: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaMemorySpace {
    DeviceVram,
    HostPinned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedCudaSliceMeta {
    pub alloc_id: AllocationId,
    pub space: CudaMemorySpace,
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug)]
pub struct CudaBuffer {
    pub space: CudaMemorySpace,
    pub inner: ManagedBuffer,
}

impl CudaBuffer {
    #[must_use]
    pub fn allocate(
        profile: &CudaDeviceProfile,
        alloc_id: AllocationId,
        domain: IsolationDomainId,
        bytes: ByteSize,
        space: CudaMemorySpace,
    ) -> Self {
        Self {
            space,
            inner: ManagedBuffer::allocate_zeroed(
                alloc_id,
                profile.descriptor.id,
                profile.descriptor.generation,
                domain,
                bytes,
            ),
        }
    }

    /// Creates a checked sub-view metadata descriptor verifying `byte_offset % required_align == 0` and bounds.
    pub fn slice_aligned(
        &self,
        byte_offset: usize,
        byte_len: usize,
        required_align: usize,
    ) -> CoreResult<AlignedCudaSliceMeta> {
        let align = required_align.max(1);
        if !align.is_power_of_two() || byte_offset % align != 0 {
            return Err(CoreError::InvalidLayout(
                "CudaBuffer sub-slice violates required byte alignment",
            ));
        }
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or(CoreError::InvalidLayout("CudaBuffer sub-slice overflow"))?;
        if end > self.inner.byte_len().0 {
            return Err(CoreError::InvalidLayout(
                "CudaBuffer sub-slice exceeds underlying allocation length",
            ));
        }
        Ok(AlignedCudaSliceMeta {
            alloc_id: self.inner.id(),
            space: self.space,
            byte_offset,
            byte_len,
        })
    }
}

/// Executes a checked asynchronous DMA copy (`H2D` or `D2H`) enforcing that the host side is `HostPinned`
/// (pageable host memory silently serializes CUDA streams and is banned on Tensvode async H2D/D2H queues!).
pub fn copy_async_pinned_dma(src: &CudaBuffer, dst: &mut CudaBuffer) -> CoreResult<usize> {
    match (src.space, dst.space) {
        (CudaMemorySpace::HostPinned, CudaMemorySpace::DeviceVram)
        | (CudaMemorySpace::DeviceVram, CudaMemorySpace::HostPinned)
        | (CudaMemorySpace::DeviceVram, CudaMemorySpace::DeviceVram) => {}
        (CudaMemorySpace::HostPinned, CudaMemorySpace::HostPinned) => {
            return Err(CoreError::InvalidLayout(
                "HostPinned-to-HostPinned transfer should not be scheduled on a CUDA DMA stream",
            ));
        }
    }
    if src.inner.domain() != dst.inner.domain() && !src.inner.domain().is_public() {
        return Err(CoreError::Config(
            "cross-tenant DMA copy between private isolation domains forbidden",
        ));
    }
    let len = src.inner.byte_len().0;
    if dst.inner.byte_len().0 < len {
        return Err(CoreError::InvalidLayout(
            "destination CudaBuffer smaller than DMA source",
        ));
    }
    let src_guard = src.inner.try_borrow_read()?;
    let mut dst_guard = dst.inner.try_borrow_write()?;
    dst_guard.as_bytes_mut()[..len].copy_from_slice(&src_guard.as_bytes()[..len]);
    Ok(len)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::DeviceId;
    use tensvode_cuda_device::SmVersion;

    #[test]
    fn enforces_256b_subview_alignment_and_domain_safe_pinned_dma() {
        let prof = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 40);
        let dom_a = IsolationDomainId::try_private(10).unwrap();
        let dom_b = IsolationDomainId::try_private(20).unwrap();

        let mut pinned = CudaBuffer::allocate(
            &prof,
            AllocationId(1),
            dom_a,
            ByteSize(1024),
            CudaMemorySpace::HostPinned,
        );
        pinned.inner.try_borrow_write().unwrap().as_bytes_mut()[..4].copy_from_slice(&[9, 8, 7, 6]);

        assert!(
            pinned
                .slice_aligned(128, 256, CUDA_DEVICE_ALIGNMENT)
                .is_err()
        );
        let ok_slice = pinned
            .slice_aligned(256, 512, CUDA_DEVICE_ALIGNMENT)
            .unwrap();
        assert_eq!(ok_slice.byte_offset, 256);

        let mut vram_a = CudaBuffer::allocate(
            &prof,
            AllocationId(2),
            dom_a,
            ByteSize(1024),
            CudaMemorySpace::DeviceVram,
        );
        assert_eq!(copy_async_pinned_dma(&pinned, &mut vram_a).unwrap(), 1024);
        assert_eq!(
            &vram_a.inner.try_borrow_read().unwrap().as_bytes()[..4],
            &[9, 8, 7, 6]
        );

        // Cross-tenant DMA into dom_b VRAM must fail!
        let mut vram_b = CudaBuffer::allocate(
            &prof,
            AllocationId(3),
            dom_b,
            ByteSize(1024),
            CudaMemorySpace::DeviceVram,
        );
        assert!(copy_async_pinned_dma(&pinned, &mut vram_b).is_err());
    }
}
