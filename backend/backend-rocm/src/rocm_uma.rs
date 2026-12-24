//! Unified-memory APU (`Strix Halo` `gfx1151`) buffer placement (`ExplicitDeviceCopy` vs
//! `ZeroCopyHostMappedCoherent`), mapped byte-range provenance, explicit `HipEvent` visibility
//! synchronization, and non-double-counted shared physical memory budgeting.

use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::hip_ffi::{DynamicHipDriver, HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_MAPPED};
use crate::hip_memory::{HipDeviceBuffer, HipHostPinnedBuffer};
use crate::hip_queue::{HipEvent, HipStream};

/// Memory placement strategy comparing explicit H2D/D2H copies against coherent host-mapped UMA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RocmUmaPlacementMode {
    /// Standard `hipMalloc` + explicit `hipMemcpy` H2D/D2H transfers (baseline control).
    #[default]
    ExplicitDeviceCopy,
    /// Coherent zero-copy UMA mapping (`HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT` +
    /// `hipHostGetDevicePointer` + explicit `HipEvent` synchronization).
    ZeroCopyHostMappedCoherent,
}

impl RocmUmaPlacementMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExplicitDeviceCopy => "explicit_device_copy",
            Self::ZeroCopyHostMappedCoherent => "zero_copy_host_mapped_coherent",
        }
    }
}

/// Verified `(host_ptr, dev_ptr, byte_len, flags)` record for a coherent host-mapped UMA slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocmUmaMappedRange {
    pub ordinal: u16,
    pub host_ptr: usize,
    pub dev_ptr: usize,
    pub byte_len: usize,
    pub flags: u32,
}

/// Shared physical memory budget evaluator for AMD unified-memory APUs (`Ryzen AI Max+ 395`).
///
/// Enforces BOTH the GPU allocatable ceiling AND host available RAM minus `system_reserve_bytes`,
/// never summing the two overlapping views of the same physical LPDDR5X memory pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocmUmaSharedBudget {
    pub gpu_free_bytes: u64,
    pub host_available_bytes: u64,
    pub system_reserve_bytes: u64,
    pub effective_ceiling_bytes: u64,
}

impl RocmUmaSharedBudget {
    pub fn compute_checked(
        gpu_free_bytes: u64,
        host_available_bytes: u64,
        system_reserve_bytes: u64,
    ) -> CoreResult<Self> {
        if gpu_free_bytes == 0 || host_available_bytes == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "RocmUmaSharedBudget::compute_checked",
                "UMA admission requires non-zero measured gpu_free_bytes and host_available_bytes",
            ));
        }
        let host_usable = host_available_bytes
            .checked_sub(system_reserve_bytes)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BudgetInfeasible,
                    "RocmUmaSharedBudget::compute_checked",
                    "host_available_bytes is below required system_reserve_bytes",
                )
            })?;
        let effective_ceiling_bytes = gpu_free_bytes.min(host_usable);
        Ok(Self {
            gpu_free_bytes,
            host_available_bytes,
            system_reserve_bytes,
            effective_ceiling_bytes,
        })
    }

    pub fn admit_bytes(&self, required_unique_physical_bytes: u64) -> CoreResult<()> {
        if required_unique_physical_bytes > self.effective_ceiling_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "RocmUmaSharedBudget::admit_bytes",
                format!(
                    "required UMA physical footprint {} B exceeds shared ceiling {} B (gpu_free={} B, host_avail={} B, reserve={} B)",
                    required_unique_physical_bytes,
                    self.effective_ceiling_bytes,
                    self.gpu_free_bytes,
                    self.host_available_bytes,
                    self.system_reserve_bytes
                ),
            ));
        }
        Ok(())
    }
}

/// Device-accessible weight or activation slab backed by either [`HipDeviceBuffer`]
/// (`ExplicitDeviceCopy`) or coherent mapped [`HipHostPinnedBuffer`] (`ZeroCopyHostMappedCoherent`).
#[cfg(unix)]
#[derive(Debug)]
pub enum RocmUmaBuffer {
    ExplicitDevice {
        buf: HipDeviceBuffer,
        explicit_h2d_bytes: u64,
    },
    HostMappedCoherent {
        buf: HipHostPinnedBuffer,
        range: RocmUmaMappedRange,
    },
}

#[cfg(unix)]
impl RocmUmaBuffer {
    /// Uploads or maps `payload` onto `ordinal` under `mode`.
    pub fn from_payload(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        mode: RocmUmaPlacementMode,
        can_map_host_memory: bool,
        payload: &[u8],
    ) -> CoreResult<Self> {
        if payload.is_empty() {
            return Err(CoreError::InvalidLayout(
                "RocmUmaBuffer::from_payload requires non-empty payload",
            ));
        }
        match mode {
            RocmUmaPlacementMode::ExplicitDeviceCopy => {
                let buf = HipDeviceBuffer::from_host_bytes(driver, ordinal, payload)?;
                Ok(Self::ExplicitDevice {
                    buf,
                    explicit_h2d_bytes: payload.len() as u64,
                })
            }
            RocmUmaPlacementMode::ZeroCopyHostMappedCoherent => {
                if !can_map_host_memory || !driver.has_host_get_device_pointer() {
                    return Err(CoreError::Unsupported(
                        "ZeroCopyHostMappedCoherent requires can_map_host_memory and hipHostGetDevicePointer",
                    ));
                }
                let flags = HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT;
                let buf = HipHostPinnedBuffer::from_bytes(driver, ordinal, payload, flags)?;
                let host_ptr = buf.host_ptr();
                let dev_ptr = buf.device_ptr()?;
                if host_ptr == 0 || dev_ptr == 0 {
                    return Err(CoreError::IoError(
                        "ZeroCopyHostMappedCoherent mapped buffer produced null host_ptr or dev_ptr"
                            .to_string(),
                    ));
                }
                let range = RocmUmaMappedRange {
                    ordinal,
                    host_ptr,
                    dev_ptr,
                    byte_len: payload.len(),
                    flags,
                };
                Ok(Self::HostMappedCoherent { buf, range })
            }
        }
    }

    /// Allocates a zero-initialized writable buffer of `byte_len` bytes under `mode`.
    pub fn alloc_zeroed(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        mode: RocmUmaPlacementMode,
        can_map_host_memory: bool,
        byte_len: usize,
    ) -> CoreResult<Self> {
        if byte_len == 0 {
            return Err(CoreError::InvalidLayout(
                "RocmUmaBuffer::alloc_zeroed requires non-zero byte_len",
            ));
        }
        match mode {
            RocmUmaPlacementMode::ExplicitDeviceCopy => {
                let mut buf = HipDeviceBuffer::alloc(driver, ordinal, byte_len)?;
                buf.zeroize()?;
                Ok(Self::ExplicitDevice {
                    buf,
                    explicit_h2d_bytes: 0,
                })
            }
            RocmUmaPlacementMode::ZeroCopyHostMappedCoherent => {
                if !can_map_host_memory || !driver.has_host_get_device_pointer() {
                    return Err(CoreError::Unsupported(
                        "ZeroCopyHostMappedCoherent requires can_map_host_memory and hipHostGetDevicePointer",
                    ));
                }
                let flags = HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT;
                let mut buf = HipHostPinnedBuffer::alloc(driver, ordinal, byte_len, flags)?;
                buf.as_bytes_mut().fill(0);
                let host_ptr = buf.host_ptr();
                let dev_ptr = buf.device_ptr()?;
                if host_ptr == 0 || dev_ptr == 0 {
                    return Err(CoreError::IoError(
                        "ZeroCopyHostMappedCoherent alloc produced null host_ptr or dev_ptr"
                            .to_string(),
                    ));
                }
                let range = RocmUmaMappedRange {
                    ordinal,
                    host_ptr,
                    dev_ptr,
                    byte_len,
                    flags,
                };
                Ok(Self::HostMappedCoherent { buf, range })
            }
        }
    }

    #[must_use]
    pub const fn placement_mode(&self) -> RocmUmaPlacementMode {
        match self {
            Self::ExplicitDevice { .. } => RocmUmaPlacementMode::ExplicitDeviceCopy,
            Self::HostMappedCoherent { .. } => RocmUmaPlacementMode::ZeroCopyHostMappedCoherent,
        }
    }

    pub fn device_ptr_u64(&self) -> CoreResult<u64> {
        match self {
            Self::ExplicitDevice { buf, .. } => Ok(buf.device_ptr_u64()),
            Self::HostMappedCoherent { range, .. } => Ok(range.dev_ptr as u64),
        }
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        match self {
            Self::ExplicitDevice { buf, .. } => buf.byte_len(),
            Self::HostMappedCoherent { range, .. } => range.byte_len,
        }
    }

    #[must_use]
    pub const fn explicit_h2d_bytes(&self) -> u64 {
        match self {
            Self::ExplicitDevice {
                explicit_h2d_bytes, ..
            } => *explicit_h2d_bytes,
            Self::HostMappedCoherent { .. } => 0,
        }
    }

    #[must_use]
    pub const fn mapped_range(&self) -> Option<RocmUmaMappedRange> {
        match self {
            Self::ExplicitDevice { .. } => None,
            Self::HostMappedCoherent { range, .. } => Some(*range),
        }
    }

    /// Synchronizes `stream` via an explicit [`HipEvent`] barrier and reads `dst.len()` bytes back
    /// to host (zero `hipMemcpy` when `HostMappedCoherent`, explicit D2H when `ExplicitDevice`).
    pub fn sync_and_read_to_host(&self, stream: &HipStream, dst: &mut [u8]) -> CoreResult<()> {
        let mut ev = HipEvent::new(Arc::clone(stream.driver()), stream.ordinal())?;
        ev.record(stream)?;
        ev.synchronize()?;
        ev.close()?;
        match self {
            Self::ExplicitDevice { buf, .. } => buf.copy_to_host(dst),
            Self::HostMappedCoherent { buf, .. } => buf.read_bytes(0, dst),
        }
    }

    pub fn close(self) -> CoreResult<()> {
        match self {
            Self::ExplicitDevice { buf, .. } => buf.close(),
            Self::HostMappedCoherent { buf, .. } => buf.close(),
        }
    }
}
