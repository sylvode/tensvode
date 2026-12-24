//! Device-ordinal-scoped RAII wrappers for HIP device memory (`HipDeviceBuffer`) and host-pinned /
//! host-mapped unified memory (`HipHostPinnedBuffer`), with pre-FFI validation, fallible `close`,
//! reverse-order drop safety, and strict `hipHostFree` isolation (never falling back to `hipFree`).

#![allow(unsafe_code)]

use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult};

use crate::hip_ffi::{DynamicHipDriver, HIP_HOST_MALLOC_MAPPED};
use crate::hip_queue::HipStream;

/// Pre-FFI validation helper converting a positive `usize` dimension into `u32` fail-closed.
pub fn validate_positive_dim_u32(val: usize, name: &'static str) -> CoreResult<u32> {
    if val == 0 {
        return Err(CoreError::InvalidLayout(name));
    }
    u32::try_from(val).map_err(|_| CoreError::InvalidLayout(name))
}

/// Validates that `eps` is finite and strictly positive (`> 0.0`) before touching HIP FFI.
pub fn validate_positive_finite_eps(eps: f32) -> CoreResult<()> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(CoreError::InvalidLayout(
            "RMSNorm epsilon must be finite and strictly positive (> 0)",
        ));
    }
    Ok(())
}

/// Ordinal-scoped RAII device memory buffer allocated via `hipMalloc` and freed via `hipFree`.
#[cfg(unix)]
#[derive(Debug)]
pub struct HipDeviceBuffer {
    driver: Arc<DynamicHipDriver>,
    ordinal: u16,
    dev_ptr: usize,
    byte_len: usize,
    closed: bool,
}

#[cfg(unix)]
impl HipDeviceBuffer {
    /// Allocates `byte_len` bytes on `ordinal` after validating `byte_len > 0` and ordinal bounds.
    pub fn alloc(driver: Arc<DynamicHipDriver>, ordinal: u16, byte_len: usize) -> CoreResult<Self> {
        if byte_len == 0 {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::alloc size must be non-zero",
            ));
        }
        driver.validate_ordinal(ordinal)?;
        let dev_ptr = driver.malloc_device_scoped(ordinal, byte_len)?;
        Ok(Self {
            driver,
            ordinal,
            dev_ptr,
            byte_len,
            closed: false,
        })
    }

    /// Allocates and uploads `src` (`src.len() > 0`) onto `ordinal`.
    pub fn from_host_bytes(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        src: &[u8],
    ) -> CoreResult<Self> {
        let mut buf = Self::alloc(driver, ordinal, src.len())?;
        buf.copy_from_host(src)?;
        Ok(buf)
    }

    /// Allocates and uploads an `&[f32]` slice as little-endian IEEE-754 bytes onto `ordinal`.
    pub fn from_f32_slice(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        values: &[f32],
    ) -> CoreResult<Self> {
        if values.is_empty() {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::from_f32_slice slice must be non-empty",
            ));
        }
        let byte_len = core::mem::size_of_val(values);
        // SAFETY: `values` is a contiguous `f32` slice read as `byte_len` bytes.
        let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
        Self::from_host_bytes(driver, ordinal, bytes)
    }

    /// Allocates and uploads an `&[u16]` slice onto `ordinal`.
    pub fn from_u16_slice(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        values: &[u16],
    ) -> CoreResult<Self> {
        if values.is_empty() {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::from_u16_slice slice must be non-empty",
            ));
        }
        let byte_len = core::mem::size_of_val(values);
        // SAFETY: `values` is a contiguous `u16` slice read as `byte_len` bytes.
        let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
        Self::from_host_bytes(driver, ordinal, bytes)
    }

    /// Allocates and uploads an `&[u32]` slice onto `ordinal`.
    pub fn from_u32_slice(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        values: &[u32],
    ) -> CoreResult<Self> {
        if values.is_empty() {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::from_u32_slice slice must be non-empty",
            ));
        }
        let byte_len = core::mem::size_of_val(values);
        // SAFETY: `values` is a contiguous `u32` slice read as `byte_len` bytes.
        let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
        Self::from_host_bytes(driver, ordinal, bytes)
    }

    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    #[must_use]
    pub const fn device_ptr(&self) -> usize {
        self.dev_ptr
    }

    #[must_use]
    pub const fn device_ptr_u64(&self) -> u64 {
        self.dev_ptr as u64
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn zeroize(&mut self) -> CoreResult<()> {
        self.driver
            .memset_zero_scoped(self.ordinal, self.dev_ptr, self.byte_len)
    }

    pub fn zeroize_async(&mut self, stream: &HipStream) -> CoreResult<()> {
        if stream.ordinal() != self.ordinal {
            return Err(CoreError::Config(
                "HipDeviceBuffer::zeroize_async stream device ordinal mismatch",
            ));
        }
        self.driver.memset_zero_async_scoped(
            self.ordinal,
            self.dev_ptr,
            self.byte_len,
            stream.raw_handle(),
        )
    }

    pub fn copy_from_host(&mut self, src: &[u8]) -> CoreResult<()> {
        if src.is_empty() || src.len() > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::copy_from_host byte length out of bounds",
            ));
        }
        self.driver
            .memcpy_h2d_scoped(self.ordinal, self.dev_ptr, src)
    }

    pub fn copy_from_host_offset(&mut self, dst_byte_offset: usize, src: &[u8]) -> CoreResult<()> {
        let end = dst_byte_offset
            .checked_add(src.len())
            .ok_or(CoreError::InvalidLayout("H2D offset overflow"))?;
        if src.is_empty() || end > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::copy_from_host_offset byte range out of bounds",
            ));
        }
        self.driver
            .memcpy_h2d_scoped(self.ordinal, self.dev_ptr + dst_byte_offset, src)
    }

    pub fn copy_from_host_async(&mut self, src: &[u8], stream: &HipStream) -> CoreResult<()> {
        if stream.ordinal() != self.ordinal {
            return Err(CoreError::Config(
                "HipDeviceBuffer::copy_from_host_async stream device ordinal mismatch",
            ));
        }
        if src.is_empty() || src.len() > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::copy_from_host_async byte length out of bounds",
            ));
        }
        self.driver
            .memcpy_h2d_async_scoped(self.ordinal, self.dev_ptr, src, stream.raw_handle())
    }

    pub fn copy_f32_from_host(&mut self, values: &[f32]) -> CoreResult<()> {
        let bytes_len = core::mem::size_of_val(values);
        if values.is_empty() || bytes_len > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::copy_f32_from_host slice length out of bounds",
            ));
        }
        // SAFETY: `values` is a contiguous `f32` slice viewed as read-only bytes.
        let src = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes_len) };
        self.copy_from_host(src)
    }

    pub fn copy_u32_from_host(&mut self, values: &[u32]) -> CoreResult<()> {
        let bytes_len = core::mem::size_of_val(values);
        if values.is_empty() || bytes_len > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::copy_u32_from_host slice length out of bounds",
            ));
        }
        // SAFETY: `values` is a contiguous `u32` slice viewed as read-only bytes.
        let src = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes_len) };
        self.copy_from_host(src)
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> CoreResult<()> {
        if dst.is_empty() || dst.len() > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::copy_to_host byte length out of bounds",
            ));
        }
        self.driver
            .memcpy_d2h_scoped(self.ordinal, dst, self.dev_ptr)
    }

    pub fn copy_to_host_offset(&self, src_byte_offset: usize, dst: &mut [u8]) -> CoreResult<()> {
        let end = src_byte_offset
            .checked_add(dst.len())
            .ok_or(CoreError::InvalidLayout("D2H offset overflow"))?;
        if dst.is_empty() || end > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::copy_to_host_offset byte range out of bounds",
            ));
        }
        self.driver
            .memcpy_d2h_scoped(self.ordinal, dst, self.dev_ptr + src_byte_offset)
    }

    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &HipStream) -> CoreResult<()> {
        if stream.ordinal() != self.ordinal {
            return Err(CoreError::Config(
                "HipDeviceBuffer::copy_to_host_async stream device ordinal mismatch",
            ));
        }
        if dst.is_empty() || dst.len() > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::copy_to_host_async byte length out of bounds",
            ));
        }
        self.driver
            .memcpy_d2h_async_scoped(self.ordinal, dst, self.dev_ptr, stream.raw_handle())
    }

    pub fn read_f32_vec(&self, elem_count: usize) -> CoreResult<Vec<f32>> {
        let bytes_len = elem_count
            .checked_mul(4)
            .ok_or(CoreError::InvalidLayout("read_f32_vec byte size overflow"))?;
        if elem_count == 0 || bytes_len > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::read_f32_vec count out of bounds",
            ));
        }
        let mut out = vec![0.0_f32; elem_count];
        // SAFETY: `out` owns `elem_count * 4 == bytes_len` writable bytes.
        let dst =
            unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes_len) };
        self.copy_to_host(dst)?;
        Ok(out)
    }

    pub fn read_u32_vec(&self, elem_count: usize) -> CoreResult<Vec<u32>> {
        let bytes_len = elem_count
            .checked_mul(4)
            .ok_or(CoreError::InvalidLayout("read_u32_vec byte size overflow"))?;
        if elem_count == 0 || bytes_len > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipDeviceBuffer::read_u32_vec count out of bounds",
            ));
        }
        let mut out = vec![0_u32; elem_count];
        // SAFETY: `out` owns `elem_count * 4 == bytes_len` writable bytes.
        let dst =
            unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes_len) };
        self.copy_to_host(dst)?;
        Ok(out)
    }

    /// Explicitly frees the device buffer, reporting any `hipFree` error while isolating the handle
    /// against double-free.
    pub fn close(mut self) -> CoreResult<()> {
        self.closed = true;
        let ptr = self.dev_ptr;
        self.dev_ptr = 0;
        self.driver.free_device_scoped(self.ordinal, ptr)
    }
}

#[cfg(unix)]
impl Drop for HipDeviceBuffer {
    fn drop(&mut self) {
        if !self.closed && self.dev_ptr != 0 {
            let ptr = self.dev_ptr;
            self.dev_ptr = 0;
            self.closed = true;
            let _ = self.driver.free_device_scoped(self.ordinal, ptr);
        }
    }
}

/// Ordinal-scoped RAII host pinned / host-mapped coherent buffer allocated with `hipHostMalloc`
/// and strictly freed with `hipHostFree` (never falling back to `hipFree`).
#[cfg(unix)]
#[derive(Debug)]
pub struct HipHostPinnedBuffer {
    driver: Arc<DynamicHipDriver>,
    ordinal: u16,
    host_ptr: usize,
    mapped_dev_ptr: Option<usize>,
    byte_len: usize,
    flags: u32,
    closed: bool,
}

#[cfg(unix)]
impl HipHostPinnedBuffer {
    /// Allocates `byte_len` pinned host bytes with `flags` on `ordinal`.
    /// When `HIP_HOST_MALLOC_MAPPED` (`0x02`) is set, resolves `hipHostGetDevicePointer`
    /// immediately and frees the host allocation cleanly if device mapping fails.
    pub fn alloc(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        byte_len: usize,
        flags: u32,
    ) -> CoreResult<Self> {
        if byte_len == 0 {
            return Err(CoreError::InvalidLayout(
                "HipHostPinnedBuffer::alloc size must be non-zero",
            ));
        }
        if !driver.has_host_free() {
            return Err(CoreError::Unsupported(
                "hipHostFree symbol missing; refusing HipHostPinnedBuffer allocation",
            ));
        }
        driver.validate_ordinal(ordinal)?;
        let host_ptr = driver.malloc_host_scoped(ordinal, byte_len, flags)?;
        let mapped_dev_ptr = if (flags & HIP_HOST_MALLOC_MAPPED) != 0 {
            match driver.host_get_device_pointer(ordinal, host_ptr) {
                Ok(dp) => Some(dp),
                Err(e) => {
                    let _ = driver.free_host_scoped(ordinal, host_ptr);
                    return Err(e);
                }
            }
        } else {
            None
        };
        Ok(Self {
            driver,
            ordinal,
            host_ptr,
            mapped_dev_ptr,
            byte_len,
            flags,
            closed: false,
        })
    }

    /// Allocates pinned host memory and copies `src` into it.
    pub fn from_bytes(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        src: &[u8],
        flags: u32,
    ) -> CoreResult<Self> {
        let mut buf = Self::alloc(driver, ordinal, src.len(), flags)?;
        buf.write_bytes(0, src)?;
        Ok(buf)
    }

    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    #[must_use]
    pub const fn host_ptr(&self) -> usize {
        self.host_ptr
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.flags
    }

    /// Returns the mapped device pointer when allocated with `HIP_HOST_MALLOC_MAPPED`.
    pub fn device_ptr(&self) -> CoreResult<usize> {
        self.mapped_dev_ptr.ok_or(CoreError::InvalidLayout(
            "HipHostPinnedBuffer was not allocated with HIP_HOST_MALLOC_MAPPED",
        ))
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.host_ptr` points to `self.byte_len` valid pinned host bytes.
        unsafe { core::slice::from_raw_parts(self.host_ptr as *const u8, self.byte_len) }
    }

    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive Rust access to `self.byte_len` pinned bytes.
        unsafe { core::slice::from_raw_parts_mut(self.host_ptr as *mut u8, self.byte_len) }
    }

    pub fn write_bytes(&mut self, offset: usize, src: &[u8]) -> CoreResult<()> {
        let end = offset
            .checked_add(src.len())
            .ok_or(CoreError::InvalidLayout(
                "HipHostPinnedBuffer write overflow",
            ))?;
        if end > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipHostPinnedBuffer::write_bytes range out of bounds",
            ));
        }
        self.as_bytes_mut()[offset..end].copy_from_slice(src);
        Ok(())
    }

    pub fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> CoreResult<()> {
        let end = offset
            .checked_add(dst.len())
            .ok_or(CoreError::InvalidLayout(
                "HipHostPinnedBuffer read overflow",
            ))?;
        if end > self.byte_len {
            return Err(CoreError::InvalidLayout(
                "HipHostPinnedBuffer::read_bytes range out of bounds",
            ));
        }
        dst.copy_from_slice(&self.as_bytes()[offset..end]);
        Ok(())
    }

    /// Explicitly frees pinned host memory via `hipHostFree` (never `hipFree`).
    pub fn close(mut self) -> CoreResult<()> {
        self.closed = true;
        let ptr = self.host_ptr;
        self.host_ptr = 0;
        self.mapped_dev_ptr = None;
        self.driver.free_host_scoped(self.ordinal, ptr)
    }
}

#[cfg(unix)]
impl Drop for HipHostPinnedBuffer {
    fn drop(&mut self) {
        if !self.closed && self.host_ptr != 0 {
            let ptr = self.host_ptr;
            self.host_ptr = 0;
            self.mapped_dev_ptr = None;
            self.closed = true;
            let _ = self.driver.free_host_scoped(self.ordinal, ptr);
        }
    }
}
