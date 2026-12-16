//! Ascend CANN HBM / host-pinned buffer abstractions, 512-byte HBM & 32-byte Fractal-NZ
//! alignment enforcement, zeroization audit tracking, and ACL stream/event tickets.

use tensvode_core_error::{CoreError, CoreResult};

/// Required HBM allocation alignment on Huawei Ascend NPUs (512 bytes for DMA burst & Fractal-NZ).
pub const CANN_HBM_ALIGNMENT: usize = 512;

/// Minimum 32-byte block alignment for Da Vinci Fractal-NZ / UB DMA transfers.
pub const CANN_FRACTAL_NZ_ALIGNMENT: usize = 32;

/// Physical memory domain for an Ascend CANN allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CannMemorySpace {
    DeviceHbm,
    HostPinned,
}

/// Rounds `byte_len` up to the nearest multiple of `CANN_HBM_ALIGNMENT` (512 bytes).
#[must_use]
pub const fn align_up_hbm(byte_len: usize) -> usize {
    if byte_len == 0 {
        return CANN_HBM_ALIGNMENT;
    }
    let rem = byte_len % CANN_HBM_ALIGNMENT;
    if rem == 0 {
        byte_len
    } else {
        byte_len.saturating_add(CANN_HBM_ALIGNMENT - rem)
    }
}

/// Validated sub-slice view inside a `CannBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CannBufferSlice {
    pub space: CannMemorySpace,
    pub base_ptr: u64,
    pub offset: usize,
    pub byte_len: usize,
    pub domain_id: u64,
}

impl CannBufferSlice {
    /// Returns the effective device or host-pinned address for this slice.
    #[must_use]
    pub const fn effective_ptr(&self) -> u64 {
        self.base_ptr.saturating_add(self.offset as u64)
    }
}

/// Descriptor for an Ascend HBM or host-pinned buffer with alignment validation and zeroization audit state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CannBuffer {
    pub space: CannMemorySpace,
    pub byte_len: usize,
    pub device_ptr: u64,
    pub domain_id: u64,
    zeroized: bool,
}

impl CannBuffer {
    /// Creates a validated device HBM buffer descriptor.
    pub fn new_device_hbm(device_ptr: u64, byte_len: usize, domain_id: u64) -> CoreResult<Self> {
        if device_ptr == 0 || byte_len == 0 {
            return Err(CoreError::InvalidLayout(
                "CANN HBM buffer requires non-null device pointer and non-zero length",
            ));
        }
        Ok(Self {
            space: CannMemorySpace::DeviceHbm,
            byte_len,
            device_ptr,
            domain_id,
            zeroized: false,
        })
    }

    /// Creates a validated host-pinned buffer descriptor.
    pub fn new_host_pinned(host_ptr: u64, byte_len: usize, domain_id: u64) -> CoreResult<Self> {
        if host_ptr == 0 || byte_len == 0 {
            return Err(CoreError::InvalidLayout(
                "CANN host-pinned buffer requires non-null pointer and non-zero length",
            ));
        }
        Ok(Self {
            space: CannMemorySpace::HostPinned,
            byte_len,
            device_ptr: host_ptr,
            domain_id,
            zeroized: false,
        })
    }

    /// Validates and constructs an aligned sub-slice (`offset % align == 0` and in-bounds).
    pub fn slice_aligned(
        &self,
        offset: usize,
        len: usize,
        align: usize,
    ) -> CoreResult<CannBufferSlice> {
        if align == 0 || !align.is_power_of_two() {
            return Err(CoreError::InvalidLayout(
                "CANN buffer slice alignment must be a non-zero power of two",
            ));
        }
        if !offset.is_multiple_of(align) {
            return Err(CoreError::InvalidLayout(
                "CANN buffer slice offset violates required alignment",
            ));
        }
        let end = offset.checked_add(len).ok_or(CoreError::InvalidLayout(
            "CANN buffer slice offset overflow",
        ))?;
        if end > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "CANN buffer slice exceeds backing allocation length",
            ));
        }
        Ok(CannBufferSlice {
            space: self.space,
            base_ptr: self.device_ptr,
            offset,
            byte_len: len,
            domain_id: self.domain_id,
        })
    }

    /// Records that `aclrtMemset(..., 0, ...)` zeroization has been issued prior to release.
    pub fn mark_zeroized(&mut self) {
        self.zeroized = true;
    }

    /// Returns whether this buffer has been marked zeroized for memory hygiene auditing.
    #[must_use]
    pub const fn is_zeroized(&self) -> bool {
        self.zeroized
    }
}

/// Monotonic synchronization ticket recorded on an AscendCL stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AclEventTicket {
    pub stream_id: u64,
    pub event_epoch: u64,
    pub raw_event_handle: usize,
}

/// Logical handle tracking an `aclrtStream` and its monotonically increasing event epochs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AclStreamHandle {
    pub stream_id: u64,
    pub event_epoch: u64,
    pub raw_stream_handle: usize,
}

impl AclStreamHandle {
    #[must_use]
    pub const fn new(stream_id: u64, raw_stream_handle: usize) -> Self {
        Self {
            stream_id,
            event_epoch: 0,
            raw_stream_handle,
        }
    }

    /// Advances the stream's event epoch and issues an `AclEventTicket`.
    pub fn record_event_ticket(&mut self) -> AclEventTicket {
        self.record_event_ticket_with_handle(0)
    }

    /// Advances the stream's event epoch and binds a concrete `aclrtEvent` handle.
    pub fn record_event_ticket_with_handle(&mut self, raw_event_handle: usize) -> AclEventTicket {
        self.event_epoch = self.event_epoch.saturating_add(1);
        AclEventTicket {
            stream_id: self.stream_id,
            event_epoch: self.event_epoch,
            raw_event_handle,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn enforces_hbm_alignment_and_zeroization_audit_flag() {
        assert_eq!(align_up_hbm(0), 512);
        assert_eq!(align_up_hbm(1), 512);
        assert_eq!(align_up_hbm(512), 512);
        assert_eq!(align_up_hbm(513), 1024);

        let mut buf = CannBuffer::new_device_hbm(0x1000_0000, 4096, 7).unwrap();
        assert!(!buf.is_zeroized());

        let slice = buf
            .slice_aligned(CANN_HBM_ALIGNMENT, 1024, CANN_HBM_ALIGNMENT)
            .unwrap();
        assert_eq!(slice.effective_ptr(), 0x1000_0000 + 512);
        assert_eq!(slice.byte_len, 1024);

        // Misaligned offset rejected.
        assert!(buf.slice_aligned(64, 512, CANN_HBM_ALIGNMENT).is_err());
        // Out-of-bounds rejected.
        assert!(buf.slice_aligned(3584, 1024, CANN_HBM_ALIGNMENT).is_err());

        buf.mark_zeroized();
        assert!(buf.is_zeroized());
    }

    #[test]
    fn stream_handle_issues_monotonic_event_tickets() {
        let mut stream = AclStreamHandle::new(3, 0xA100);
        let t1 = stream.record_event_ticket();
        let t2 = stream.record_event_ticket_with_handle(0xE200);
        assert_eq!(t1.stream_id, 3);
        assert_eq!(t1.event_epoch, 1);
        assert_eq!(t2.event_epoch, 2);
        assert_eq!(t2.raw_event_handle, 0xE200);
    }
}
