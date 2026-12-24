//! Zero-SDK dynamic `dlopen` / `dlsym` FFI driver (`DynamicHipDriver`) for AMD ROCm HIP
//! (`libamdhip64.so` / `TV_ROCM_HIP_LIB`) with device property queries, stream/event management,
//! module kernel launch, and atomic resource accounting.

#![allow(unsafe_code)]

pub use crate::hip_abi::*;

#[cfg(unix)]
use crate::hip_abi::{dlclose, dlopen_c_path, has_raw_sym, load_opt_sym, load_req_sym};
use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

#[cfg(unix)]
type HipGetDeviceCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
#[cfg(unix)]
type HipSetDeviceFn = unsafe extern "C" fn(c_int) -> c_int;
#[cfg(unix)]
type HipDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
#[cfg(unix)]
type HipMemGetInfoFn = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
#[cfg(unix)]
type HipDeviceGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
#[cfg(unix)]
type HipDeviceGetPciBusIdFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
#[cfg(unix)]
type HipDeviceGetUuidFn = unsafe extern "C" fn(*mut [u8; 16], c_int) -> c_int;
#[cfg(unix)]
type HipGetDevicePropertiesFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
#[cfg(unix)]
type HipGetVersionFn = unsafe extern "C" fn(*mut c_int) -> c_int;
#[cfg(unix)]
type HipGetErrorStringFn = unsafe extern "C" fn(c_int) -> *const c_char;
#[cfg(unix)]
type HipMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
#[cfg(unix)]
type HipHostMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;
#[cfg(unix)]
type HipHostGetDevicePointerFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int;
#[cfg(unix)]
type HipFreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
#[cfg(unix)]
type HipMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
#[cfg(unix)]
type HipMemcpyAsyncFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int;
#[cfg(unix)]
type HipMemsetFn = unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int;
#[cfg(unix)]
type HipMemsetAsyncFn = unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> c_int;
#[cfg(unix)]
type HipStreamCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
#[cfg(unix)]
type HipStreamOpFn = unsafe extern "C" fn(*mut c_void) -> c_int;
#[cfg(unix)]
type HipEventCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
#[cfg(unix)]
type HipEventCreateWithFlagsFn = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
#[cfg(unix)]
type HipEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
#[cfg(unix)]
type HipEventOpFn = unsafe extern "C" fn(*mut c_void) -> c_int;
#[cfg(unix)]
type HipEventElapsedTimeFn = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int;
#[cfg(unix)]
type HipModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
#[cfg(unix)]
type HipModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> c_int;
#[cfg(unix)]
type HipModuleGetFunctionFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
#[cfg(unix)]
type HipModuleLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
#[cfg(unix)]
type MockResetStateFn = unsafe extern "C" fn();
#[cfg(unix)]
type MockSetFailRuleFn = unsafe extern "C" fn(*const c_char, u32, c_int);
#[cfg(unix)]
type MockGetStatsFn =
    unsafe extern "C" fn(*mut u64, *mut u64, *mut u64, *mut u64, *mut u64, *mut u64);
#[cfg(unix)]
type MockSetVramBytesFn = unsafe extern "C" fn(c_int, u64, u64);

/// Dynamically loaded AMD ROCm HIP runtime (`libamdhip64`) with strict C ABI validation.
#[cfg(unix)]
pub struct DynamicHipDriver {
    lib_handle: *mut c_void,
    loaded_path: String,
    is_mock: bool,
    force_missing_host_free: AtomicBool,
    hip_get_device_count: HipGetDeviceCountFn,
    hip_set_device: HipSetDeviceFn,
    hip_device_get_name: HipDeviceGetNameFn,
    hip_mem_get_info: Option<HipMemGetInfoFn>,
    hip_device_get_attribute: Option<HipDeviceGetAttributeFn>,
    hip_device_get_pci_bus_id: Option<HipDeviceGetPciBusIdFn>,
    hip_device_get_uuid: Option<HipDeviceGetUuidFn>,
    hip_get_device_properties_r0600: Option<HipGetDevicePropertiesFn>,
    hip_get_device_properties_legacy: Option<HipGetDevicePropertiesFn>,
    hip_driver_get_version: Option<HipGetVersionFn>,
    hip_runtime_get_version: Option<HipGetVersionFn>,
    hip_get_error_string: Option<HipGetErrorStringFn>,
    hip_malloc: HipMallocFn,
    hip_host_malloc: HipHostMallocFn,
    hip_host_get_device_pointer: Option<HipHostGetDevicePointerFn>,
    hip_free: HipFreeFn,
    hip_host_free: Option<HipFreeFn>,
    hip_memcpy: HipMemcpyFn,
    hip_memcpy_async: Option<HipMemcpyAsyncFn>,
    hip_memset: HipMemsetFn,
    hip_memset_async: Option<HipMemsetAsyncFn>,
    hip_stream_create: HipStreamCreateFn,
    hip_stream_synchronize: HipStreamOpFn,
    hip_stream_destroy: HipStreamOpFn,
    hip_event_create: Option<HipEventCreateFn>,
    hip_event_create_with_flags: Option<HipEventCreateWithFlagsFn>,
    hip_event_record: Option<HipEventRecordFn>,
    hip_event_synchronize: Option<HipEventOpFn>,
    hip_event_elapsed_time: Option<HipEventElapsedTimeFn>,
    hip_event_destroy: Option<HipEventOpFn>,
    hip_module_load_data: Option<HipModuleLoadDataFn>,
    hip_module_unload: Option<HipModuleUnloadFn>,
    hip_module_get_function: Option<HipModuleGetFunctionFn>,
    hip_module_launch_kernel: Option<HipModuleLaunchKernelFn>,
    mock_reset_state: Option<MockResetStateFn>,
    mock_set_fail_rule: Option<MockSetFailRuleFn>,
    mock_get_stats: Option<MockGetStatsFn>,
    mock_set_vram_bytes: Option<MockSetVramBytesFn>,
    pub(crate) live_device_allocs: AtomicU64,
    pub(crate) live_host_allocs: AtomicU64,
    pub(crate) live_streams: AtomicU64,
    pub(crate) live_events: AtomicU64,
    pub(crate) live_modules: AtomicU64,
    pub(crate) isolated_leaked_handles: AtomicU64,
    pub(crate) total_kernel_launches: AtomicU64,
}

// SAFETY: Loaded C function pointers and immutable `dlopen` handle are thread-safe to invoke.
#[cfg(unix)]
unsafe impl Send for DynamicHipDriver {}
// SAFETY: HIP runtime entry points and atomic counters are thread-safe to share across threads.
#[cfg(unix)]
unsafe impl Sync for DynamicHipDriver {}

#[cfg(unix)]
impl core::fmt::Debug for DynamicHipDriver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicHipDriver")
            .field("loaded_path", &self.loaded_path)
            .field("is_mock", &self.is_mock)
            .field("has_module_launch", &self.has_module_launch_api())
            .field("has_events", &self.has_event_api())
            .field("stats", &self.resource_stats())
            .finish()
    }
}

#[cfg(unix)]
impl Drop for DynamicHipDriver {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            // SAFETY: `self.lib_handle` was returned by `dlopen` and is closed once on drop.
            let _ = unsafe { dlclose(self.lib_handle) };
            self.lib_handle = core::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
impl DynamicHipDriver {
    pub fn open_system_or_env() -> CoreResult<Self> {
        let (cands, explicit) = candidate_hip_library_paths();
        if explicit {
            let only = cands
                .first()
                .ok_or(CoreError::Config("empty TV_ROCM_HIP_LIB override"))?;
            return Self::open_path(only);
        }
        for cand in &cands {
            if let Ok(drv) = Self::open_path(cand) {
                return Ok(drv);
            }
        }
        Err(CoreError::Unsupported(
            "AMD ROCm HIP runtime library (libamdhip64) not found",
        ))
    }

    pub fn open_path(path: &Path) -> CoreResult<Self> {
        let path_str = path
            .to_str()
            .ok_or(CoreError::InvalidLayout("non-UTF-8 HIP path"))?;
        // SAFETY: `path` is validated UTF-8.
        let handle = unsafe { dlopen_c_path(path)? };
        let res = (|| -> CoreResult<Self> {
            // SAFETY: `handle` is non-null and every symbol literal is NUL-terminated ASCII.
            unsafe {
                let is_mock = has_raw_sym(handle, b"tv_mock_hip_driver_marker\0")
                    || has_raw_sym(handle, b"tv_mock_hip_driver_version\0");
                Ok(Self {
                    lib_handle: handle,
                    loaded_path: path_str.to_string(),
                    is_mock,
                    force_missing_host_free: AtomicBool::new(false),
                    hip_get_device_count: load_req_sym(handle, b"hipGetDeviceCount\0")?,
                    hip_set_device: load_req_sym(handle, b"hipSetDevice\0")?,
                    hip_device_get_name: load_req_sym(handle, b"hipDeviceGetName\0")?,
                    hip_mem_get_info: load_opt_sym(handle, b"hipMemGetInfo\0"),
                    hip_device_get_attribute: load_opt_sym(handle, b"hipDeviceGetAttribute\0"),
                    hip_device_get_pci_bus_id: load_opt_sym(handle, b"hipDeviceGetPCIBusId\0"),
                    hip_device_get_uuid: load_opt_sym(handle, b"hipDeviceGetUuid\0"),
                    hip_get_device_properties_r0600: load_opt_sym(
                        handle,
                        b"hipGetDevicePropertiesR0600\0",
                    ),
                    hip_get_device_properties_legacy: load_opt_sym(
                        handle,
                        b"hipGetDeviceProperties\0",
                    ),
                    hip_driver_get_version: load_opt_sym(handle, b"hipDriverGetVersion\0"),
                    hip_runtime_get_version: load_opt_sym(handle, b"hipRuntimeGetVersion\0"),
                    hip_get_error_string: load_opt_sym(handle, b"hipGetErrorString\0"),
                    hip_malloc: load_req_sym(handle, b"hipMalloc\0")?,
                    hip_host_malloc: load_req_sym(handle, b"hipHostMalloc\0")?,
                    hip_host_get_device_pointer: load_opt_sym(handle, b"hipHostGetDevicePointer\0"),
                    hip_free: load_req_sym(handle, b"hipFree\0")?,
                    hip_host_free: load_opt_sym(handle, b"hipHostFree\0"),
                    hip_memcpy: load_req_sym(handle, b"hipMemcpy\0")?,
                    hip_memcpy_async: load_opt_sym(handle, b"hipMemcpyAsync\0"),
                    hip_memset: load_req_sym(handle, b"hipMemset\0")?,
                    hip_memset_async: load_opt_sym(handle, b"hipMemsetAsync\0"),
                    hip_stream_create: load_req_sym(handle, b"hipStreamCreate\0")?,
                    hip_stream_synchronize: load_req_sym(handle, b"hipStreamSynchronize\0")?,
                    hip_stream_destroy: load_req_sym(handle, b"hipStreamDestroy\0")?,
                    hip_event_create: load_opt_sym(handle, b"hipEventCreate\0"),
                    hip_event_create_with_flags: load_opt_sym(handle, b"hipEventCreateWithFlags\0"),
                    hip_event_record: load_opt_sym(handle, b"hipEventRecord\0"),
                    hip_event_synchronize: load_opt_sym(handle, b"hipEventSynchronize\0"),
                    hip_event_elapsed_time: load_opt_sym(handle, b"hipEventElapsedTime\0"),
                    hip_event_destroy: load_opt_sym(handle, b"hipEventDestroy\0"),
                    hip_module_load_data: load_opt_sym(handle, b"hipModuleLoadData\0"),
                    hip_module_unload: load_opt_sym(handle, b"hipModuleUnload\0"),
                    hip_module_get_function: load_opt_sym(handle, b"hipModuleGetFunction\0"),
                    hip_module_launch_kernel: load_opt_sym(handle, b"hipModuleLaunchKernel\0"),
                    mock_reset_state: load_opt_sym(handle, b"mock_hip_reset_state\0"),
                    mock_set_fail_rule: load_opt_sym(handle, b"mock_hip_set_fail_rule\0"),
                    mock_get_stats: load_opt_sym(handle, b"mock_hip_get_stats\0"),
                    mock_set_vram_bytes: load_opt_sym(handle, b"mock_hip_set_vram_bytes\0"),
                    live_device_allocs: AtomicU64::new(0),
                    live_host_allocs: AtomicU64::new(0),
                    live_streams: AtomicU64::new(0),
                    live_events: AtomicU64::new(0),
                    live_modules: AtomicU64::new(0),
                    isolated_leaked_handles: AtomicU64::new(0),
                    total_kernel_launches: AtomicU64::new(0),
                })
            }
        })();
        if res.is_err() {
            // SAFETY: `handle` is not stored anywhere on error.
            let _ = unsafe { dlclose(handle) };
        }
        res
    }

    #[must_use]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    #[must_use]
    pub const fn is_mock_driver(&self) -> bool {
        self.is_mock
    }

    #[must_use]
    pub fn has_host_free(&self) -> bool {
        self.hip_host_free.is_some() && !self.force_missing_host_free.load(Ordering::Acquire)
    }

    #[must_use]
    pub const fn has_host_get_device_pointer(&self) -> bool {
        self.hip_host_get_device_pointer.is_some()
    }

    #[must_use]
    pub const fn has_module_launch_api(&self) -> bool {
        self.hip_module_load_data.is_some()
            && self.hip_module_unload.is_some()
            && self.hip_module_get_function.is_some()
            && self.hip_module_launch_kernel.is_some()
    }

    #[must_use]
    pub const fn has_event_api(&self) -> bool {
        (self.hip_event_create_with_flags.is_some() || self.hip_event_create.is_some())
            && self.hip_event_record.is_some()
            && self.hip_event_synchronize.is_some()
            && self.hip_event_elapsed_time.is_some()
            && self.hip_event_destroy.is_some()
    }

    pub fn set_force_missing_host_free_for_test(&self, missing: bool) {
        self.force_missing_host_free
            .store(missing, Ordering::Release);
    }

    #[must_use]
    pub fn resource_stats(&self) -> HipDriverResourceStats {
        HipDriverResourceStats {
            live_device_allocs: self.live_device_allocs.load(Ordering::Acquire),
            live_host_allocs: self.live_host_allocs.load(Ordering::Acquire),
            live_streams: self.live_streams.load(Ordering::Acquire),
            live_events: self.live_events.load(Ordering::Acquire),
            live_modules: self.live_modules.load(Ordering::Acquire),
            isolated_leaked_handles: self.isolated_leaked_handles.load(Ordering::Acquire),
            total_kernel_launches: self.total_kernel_launches.load(Ordering::Acquire),
        }
    }

    #[must_use]
    pub fn error_string(&self, rc: c_int) -> String {
        if let Some(f) = self.hip_get_error_string {
            // SAFETY: `hipGetErrorString` returns static `const char*`.
            let ptr = unsafe { f(rc) };
            if !ptr.is_null() {
                // SAFETY: Non-null pointer is NUL-terminated.
                return unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        fallback_hip_error_name(rc).to_string()
    }

    pub fn check_rc(
        &self,
        rc: c_int,
        ordinal: u16,
        symbol: &'static str,
        detail: &str,
    ) -> CoreResult<()> {
        if rc == HIP_SUCCESS {
            return Ok(());
        }
        let err_name = self.error_string(rc);
        let msg = format!(
            "HIP FFI failure on device ordinal {ordinal} in `{symbol}` (rc={rc}, error=`{err_name}`): {detail}"
        );
        if rc == HIP_ERROR_OUT_OF_MEMORY {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                symbol,
                msg,
            ));
        }
        Err(CoreError::IoError(msg))
    }

    pub fn device_count(&self) -> CoreResult<u32> {
        let mut count: c_int = 0;
        // SAFETY: `count` is writable.
        let rc = unsafe { (self.hip_get_device_count)(&raw mut count) };
        self.check_rc(
            rc,
            0,
            "hipGetDeviceCount",
            "failed to query HIP device count",
        )?;
        u32::try_from(count)
            .map_err(|_| CoreError::IoError(format!("negative hipGetDeviceCount {count}")))
    }

    pub fn validate_ordinal(&self, ordinal: u16) -> CoreResult<()> {
        if u32::from(ordinal) >= self.device_count()? {
            return Err(CoreError::Config(
                "requested AMD ROCm HIP device ordinal out of range",
            ));
        }
        Ok(())
    }

    pub fn set_device(&self, ordinal: u16) -> CoreResult<()> {
        // SAFETY: `ordinal` fits in `c_int`.
        let rc = unsafe { (self.hip_set_device)(c_int::from(ordinal)) };
        self.check_rc(
            rc,
            ordinal,
            "hipSetDevice",
            "failed to bind active HIP device",
        )
    }

    pub fn device_name(&self, ordinal: u16) -> CoreResult<String> {
        let mut buf = [0_u8; 256];
        // SAFETY: `buf` is a writable 256-byte buffer.
        let rc = unsafe {
            (self.hip_device_get_name)(buf.as_mut_ptr().cast::<c_char>(), 256, c_int::from(ordinal))
        };
        self.check_rc(
            rc,
            ordinal,
            "hipDeviceGetName",
            "failed to query device name",
        )?;
        buf[255] = 0;
        // SAFETY: `buf` is guaranteed NUL-terminated.
        Ok(unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
            .to_string_lossy()
            .into_owned())
    }

    pub fn mem_info(&self, ordinal: u16) -> CoreResult<(u64, u64)> {
        let f = self.hip_mem_get_info.ok_or_else(|| {
            CoreError::IoError(format!(
                "HIP symbol `hipMemGetInfo` missing on ordinal {ordinal}"
            ))
        })?;
        self.set_device(ordinal)?;
        let (mut free_b, mut total_b) = (0_usize, 0_usize);
        // SAFETY: `free_b` and `total_b` are writable.
        let rc = unsafe { f(&raw mut free_b, &raw mut total_b) };
        self.check_rc(
            rc,
            ordinal,
            "hipMemGetInfo",
            "failed to query device VRAM info",
        )?;
        if total_b == 0 {
            return Err(CoreError::IoError(format!(
                "hipMemGetInfo returned total_bytes=0 on device ordinal {ordinal}"
            )));
        }
        Ok((free_b as u64, total_b as u64))
    }

    pub fn device_attribute(&self, ordinal: u16, attr: c_int) -> CoreResult<i32> {
        let f = self
            .hip_device_get_attribute
            .ok_or(CoreError::Unsupported("hipDeviceGetAttribute not exported"))?;
        let mut val: c_int = 0;
        // SAFETY: `val` is writable.
        let rc = unsafe { f(&raw mut val, attr, c_int::from(ordinal)) };
        self.check_rc(
            rc,
            ordinal,
            "hipDeviceGetAttribute",
            "failed to query attribute",
        )?;
        Ok(val)
    }

    pub fn device_pci_bus_id(&self, ordinal: u16) -> CoreResult<String> {
        let f = self
            .hip_device_get_pci_bus_id
            .ok_or(CoreError::Unsupported("hipDeviceGetPCIBusId not exported"))?;
        let mut buf = [0_u8; 64];
        // SAFETY: `buf` is a writable 64-byte buffer.
        let rc = unsafe { f(buf.as_mut_ptr().cast::<c_char>(), 64, c_int::from(ordinal)) };
        self.check_rc(
            rc,
            ordinal,
            "hipDeviceGetPCIBusId",
            "failed to query PCI bus ID",
        )?;
        buf[63] = 0;
        // SAFETY: `buf` is NUL-terminated.
        Ok(unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
            .to_string_lossy()
            .into_owned())
    }

    pub fn device_uuid_hex(&self, ordinal: u16) -> CoreResult<String> {
        let f = self
            .hip_device_get_uuid
            .ok_or(CoreError::Unsupported("hipDeviceGetUuid not exported"))?;
        let mut raw = [0_u8; 16];
        // SAFETY: `raw` is a writable 16-byte buffer.
        let rc = unsafe { f(&raw mut raw, c_int::from(ordinal)) };
        self.check_rc(rc, ordinal, "hipDeviceGetUuid", "failed to query UUID")?;
        let mut hex = String::with_capacity(32);
        for b in raw {
            use core::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex)
    }

    pub fn raw_device_properties_4k(&self, ordinal: u16) -> CoreResult<[u8; 4096]> {
        #[repr(align(16))]
        struct Aligned4K([u8; 4096]);
        let mut prop = Aligned4K([0_u8; 4096]);
        let (f, sym) = if let Some(r0600) = self.hip_get_device_properties_r0600 {
            (r0600, "hipGetDevicePropertiesR0600")
        } else if let Some(legacy) = self.hip_get_device_properties_legacy {
            (legacy, "hipGetDeviceProperties")
        } else {
            return Err(CoreError::Unsupported(
                "hipGetDeviceProperties not exported",
            ));
        };
        // SAFETY: `prop.0` is 16-byte aligned and 4096 bytes.
        let rc = unsafe { f(prop.0.as_mut_ptr().cast::<c_void>(), c_int::from(ordinal)) };
        self.check_rc(rc, ordinal, sym, "failed to query raw device properties")?;
        Ok(prop.0)
    }

    pub fn driver_version(&self) -> CoreResult<i32> {
        let f = self
            .hip_driver_get_version
            .ok_or(CoreError::Unsupported("hipDriverGetVersion not exported"))?;
        let mut ver: c_int = 0;
        // SAFETY: `ver` is writable.
        let rc = unsafe { f(&raw mut ver) };
        self.check_rc(
            rc,
            0,
            "hipDriverGetVersion",
            "failed to query driver version",
        )?;
        Ok(ver)
    }

    pub fn runtime_version(&self) -> CoreResult<i32> {
        let f = self
            .hip_runtime_get_version
            .ok_or(CoreError::Unsupported("hipRuntimeGetVersion not exported"))?;
        let mut ver: c_int = 0;
        // SAFETY: `ver` is writable.
        let rc = unsafe { f(&raw mut ver) };
        self.check_rc(
            rc,
            0,
            "hipRuntimeGetVersion",
            "failed to query runtime version",
        )?;
        Ok(ver)
    }

    pub fn malloc_device_scoped(&self, ordinal: u16, bytes: usize) -> CoreResult<usize> {
        if bytes == 0 {
            return Err(CoreError::InvalidLayout("hipMalloc size must be non-zero"));
        }
        self.set_device(ordinal)?;
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `ptr` is writable.
        let rc = unsafe { (self.hip_malloc)(&raw mut ptr, bytes) };
        self.check_rc(rc, ordinal, "hipMalloc", "device allocation failed")?;
        if ptr.is_null() {
            return Err(CoreError::IoError(format!(
                "hipMalloc returned null on ordinal {ordinal}"
            )));
        }
        self.live_device_allocs.fetch_add(1, Ordering::AcqRel);
        Ok(ptr as usize)
    }

    pub fn free_device_scoped(&self, ordinal: u16, ptr: usize) -> CoreResult<()> {
        if ptr == 0 {
            return Ok(());
        }
        let set_res = self.set_device(ordinal);
        // SAFETY: `ptr` was allocated via `hipMalloc`.
        let rc = unsafe { (self.hip_free)(ptr as *mut c_void) };
        if rc != HIP_SUCCESS {
            self.isolated_leaked_handles.fetch_add(1, Ordering::AcqRel);
            return self.check_rc(
                rc,
                ordinal,
                "hipFree",
                "device free failed; handle isolated",
            );
        }
        self.live_device_allocs.fetch_sub(1, Ordering::AcqRel);
        set_res
    }

    pub fn malloc_host_scoped(&self, ordinal: u16, bytes: usize, flags: u32) -> CoreResult<usize> {
        if bytes == 0 {
            return Err(CoreError::InvalidLayout(
                "hipHostMalloc size must be non-zero",
            ));
        }
        if !self.has_host_free() {
            return Err(CoreError::Unsupported(
                "hipHostFree missing; refusing hipHostMalloc because hipFree fallback is forbidden",
            ));
        }
        self.set_device(ordinal)?;
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `ptr` is writable.
        let rc = unsafe { (self.hip_host_malloc)(&raw mut ptr, bytes, flags as c_uint) };
        self.check_rc(
            rc,
            ordinal,
            "hipHostMalloc",
            "host pinned allocation failed",
        )?;
        if ptr.is_null() {
            return Err(CoreError::IoError(format!(
                "hipHostMalloc returned null on ordinal {ordinal}"
            )));
        }
        self.live_host_allocs.fetch_add(1, Ordering::AcqRel);
        Ok(ptr as usize)
    }

    pub fn free_host_scoped(&self, ordinal: u16, ptr: usize) -> CoreResult<()> {
        if ptr == 0 {
            return Ok(());
        }
        let Some(free_fn) = self.hip_host_free.filter(|_| self.has_host_free()) else {
            self.isolated_leaked_handles.fetch_add(1, Ordering::AcqRel);
            return Err(CoreError::Unsupported(
                "hipHostFree symbol missing; refusing unsafe fallback to hipFree (handle isolated)",
            ));
        };
        let set_res = self.set_device(ordinal);
        // SAFETY: `ptr` was allocated via `hipHostMalloc`.
        let rc = unsafe { free_fn(ptr as *mut c_void) };
        if rc != HIP_SUCCESS {
            self.isolated_leaked_handles.fetch_add(1, Ordering::AcqRel);
            return self.check_rc(
                rc,
                ordinal,
                "hipHostFree",
                "host free failed; handle isolated",
            );
        }
        self.live_host_allocs.fetch_sub(1, Ordering::AcqRel);
        set_res
    }

    pub fn host_get_device_pointer(&self, ordinal: u16, host_ptr: usize) -> CoreResult<usize> {
        if host_ptr == 0 {
            return Err(CoreError::InvalidLayout(
                "null host pointer in hipHostGetDevicePointer",
            ));
        }
        let f = self
            .hip_host_get_device_pointer
            .ok_or(CoreError::Unsupported(
                "hipHostGetDevicePointer not exported",
            ))?;
        self.set_device(ordinal)?;
        let mut dev_ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `host_ptr` was allocated with `HIP_HOST_MALLOC_MAPPED`.
        let rc = unsafe { f(&raw mut dev_ptr, host_ptr as *mut c_void, 0) };
        self.check_rc(
            rc,
            ordinal,
            "hipHostGetDevicePointer",
            "failed to map host pointer",
        )?;
        if dev_ptr.is_null() {
            return Err(CoreError::IoError(format!(
                "hipHostGetDevicePointer returned null on ordinal {ordinal}"
            )));
        }
        Ok(dev_ptr as usize)
    }

    pub fn memcpy_h2d_scoped(&self, ordinal: u16, dst_dev: usize, src: &[u8]) -> CoreResult<()> {
        if dst_dev == 0 || src.is_empty() {
            return Err(CoreError::InvalidLayout(
                "hipMemcpy H2D requires valid dst and src",
            ));
        }
        self.set_device(ordinal)?;
        // SAFETY: `dst_dev` has capacity `>= src.len()`.
        let rc = unsafe {
            (self.hip_memcpy)(
                dst_dev as *mut c_void,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        self.check_rc(rc, ordinal, "hipMemcpy", "H2D copy failed")
    }

    pub fn memcpy_h2d_async_scoped(
        &self,
        ordinal: u16,
        dst_dev: usize,
        src: &[u8],
        stream: usize,
    ) -> CoreResult<()> {
        if dst_dev == 0 || src.is_empty() {
            return Err(CoreError::InvalidLayout(
                "hipMemcpyAsync H2D requires valid dst and src",
            ));
        }
        self.set_device(ordinal)?;
        if let Some(f) = self.hip_memcpy_async {
            // SAFETY: `dst_dev` and `src` remain valid through stream sync.
            let rc = unsafe {
                f(
                    dst_dev as *mut c_void,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    stream as *mut c_void,
                )
            };
            self.check_rc(rc, ordinal, "hipMemcpyAsync", "async H2D copy failed")
        } else {
            self.memcpy_h2d_scoped(ordinal, dst_dev, src)
        }
    }

    pub fn memcpy_d2h_scoped(
        &self,
        ordinal: u16,
        dst: &mut [u8],
        src_dev: usize,
    ) -> CoreResult<()> {
        if src_dev == 0 || dst.is_empty() {
            return Err(CoreError::InvalidLayout(
                "hipMemcpy D2H requires valid src and dst",
            ));
        }
        self.set_device(ordinal)?;
        // SAFETY: `src_dev` has size `>= dst.len()`.
        let rc = unsafe {
            (self.hip_memcpy)(
                dst.as_mut_ptr().cast::<c_void>(),
                src_dev as *const c_void,
                dst.len(),
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        self.check_rc(rc, ordinal, "hipMemcpy", "D2H copy failed")
    }

    pub fn memcpy_d2h_async_scoped(
        &self,
        ordinal: u16,
        dst: &mut [u8],
        src_dev: usize,
        stream: usize,
    ) -> CoreResult<()> {
        if src_dev == 0 || dst.is_empty() {
            return Err(CoreError::InvalidLayout(
                "hipMemcpyAsync D2H requires valid src and dst",
            ));
        }
        self.set_device(ordinal)?;
        if let Some(f) = self.hip_memcpy_async {
            // SAFETY: `dst` and `src_dev` remain valid through stream sync.
            let rc = unsafe {
                f(
                    dst.as_mut_ptr().cast::<c_void>(),
                    src_dev as *const c_void,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    stream as *mut c_void,
                )
            };
            self.check_rc(rc, ordinal, "hipMemcpyAsync", "async D2H copy failed")
        } else {
            self.memcpy_d2h_scoped(ordinal, dst, src_dev)
        }
    }

    pub fn memcpy_d2d_scoped(
        &self,
        ordinal: u16,
        dst: usize,
        src: usize,
        bytes: usize,
    ) -> CoreResult<()> {
        if dst == 0 || src == 0 || bytes == 0 {
            return Err(CoreError::InvalidLayout(
                "hipMemcpy D2D requires non-null pointers",
            ));
        }
        self.set_device(ordinal)?;
        // SAFETY: `dst` and `src` are valid device allocations of `>= bytes`.
        let rc = unsafe {
            (self.hip_memcpy)(
                dst as *mut c_void,
                src as *const c_void,
                bytes,
                HIP_MEMCPY_DEVICE_TO_DEVICE,
            )
        };
        self.check_rc(rc, ordinal, "hipMemcpy", "D2D copy failed")
    }

    pub fn memset_zero_scoped(&self, ordinal: u16, dst_dev: usize, bytes: usize) -> CoreResult<()> {
        if dst_dev == 0 || bytes == 0 {
            return Err(CoreError::InvalidLayout(
                "hipMemset requires non-null pointer",
            ));
        }
        self.set_device(ordinal)?;
        // SAFETY: `dst_dev` has size `>= bytes`.
        let rc = unsafe { (self.hip_memset)(dst_dev as *mut c_void, 0, bytes) };
        self.check_rc(rc, ordinal, "hipMemset", "device memset failed")
    }

    pub fn memset_zero_async_scoped(
        &self,
        ordinal: u16,
        dst_dev: usize,
        bytes: usize,
        stream: usize,
    ) -> CoreResult<()> {
        if dst_dev == 0 || bytes == 0 {
            return Err(CoreError::InvalidLayout(
                "hipMemsetAsync requires non-null pointer",
            ));
        }
        self.set_device(ordinal)?;
        if let Some(f) = self.hip_memset_async {
            // SAFETY: `dst_dev` has size `>= bytes`.
            let rc = unsafe { f(dst_dev as *mut c_void, 0, bytes, stream as *mut c_void) };
            self.check_rc(rc, ordinal, "hipMemsetAsync", "async memset failed")
        } else {
            self.memset_zero_scoped(ordinal, dst_dev, bytes)
        }
    }

    pub fn stream_create_scoped(&self, ordinal: u16) -> CoreResult<usize> {
        self.set_device(ordinal)?;
        let mut stream: *mut c_void = core::ptr::null_mut();
        // SAFETY: `stream` is writable.
        let rc = unsafe { (self.hip_stream_create)(&raw mut stream) };
        self.check_rc(
            rc,
            ordinal,
            "hipStreamCreate",
            "failed to create HIP stream",
        )?;
        if stream.is_null() {
            return Err(CoreError::IoError(format!(
                "hipStreamCreate returned null on {ordinal}"
            )));
        }
        self.live_streams.fetch_add(1, Ordering::AcqRel);
        Ok(stream as usize)
    }

    pub fn stream_synchronize_scoped(&self, ordinal: u16, stream: usize) -> CoreResult<()> {
        self.set_device(ordinal)?;
        // SAFETY: `stream` is a valid HIP stream handle.
        let rc = unsafe { (self.hip_stream_synchronize)(stream as *mut c_void) };
        self.check_rc(rc, ordinal, "hipStreamSynchronize", "stream sync failed")
    }

    pub fn stream_destroy_scoped(&self, ordinal: u16, stream: usize) -> CoreResult<()> {
        if stream == 0 {
            return Ok(());
        }
        let set_res = self.set_device(ordinal);
        // SAFETY: `stream` was created by `hipStreamCreate`.
        let rc = unsafe { (self.hip_stream_destroy)(stream as *mut c_void) };
        if rc != HIP_SUCCESS {
            self.isolated_leaked_handles.fetch_add(1, Ordering::AcqRel);
            return self.check_rc(rc, ordinal, "hipStreamDestroy", "stream destroy failed");
        }
        self.live_streams.fetch_sub(1, Ordering::AcqRel);
        set_res
    }

    pub fn event_create_scoped(&self, ordinal: u16, flags: u32) -> CoreResult<usize> {
        self.set_device(ordinal)?;
        let mut ev: *mut c_void = core::ptr::null_mut();
        let (rc, sym) = if let Some(f) = self.hip_event_create_with_flags {
            // SAFETY: `ev` is writable.
            (
                unsafe { f(&raw mut ev, flags as c_uint) },
                "hipEventCreateWithFlags",
            )
        } else if let Some(f) = self.hip_event_create {
            if flags != HIP_EVENT_DEFAULT {
                return Err(CoreError::Unsupported("hipEventCreateWithFlags missing"));
            }
            // SAFETY: `ev` is writable.
            (unsafe { f(&raw mut ev) }, "hipEventCreate")
        } else {
            return Err(CoreError::Unsupported(
                "hipEventCreate symbols not exported",
            ));
        };
        self.check_rc(rc, ordinal, sym, "failed to create HIP event")?;
        if ev.is_null() {
            return Err(CoreError::IoError(format!(
                "{sym} returned null on ordinal {ordinal}"
            )));
        }
        self.live_events.fetch_add(1, Ordering::AcqRel);
        Ok(ev as usize)
    }

    pub fn event_record_scoped(&self, ordinal: u16, event: usize, stream: usize) -> CoreResult<()> {
        if event == 0 {
            return Err(CoreError::InvalidLayout("null HIP event in hipEventRecord"));
        }
        let f = self
            .hip_event_record
            .ok_or(CoreError::Unsupported("hipEventRecord missing"))?;
        self.set_device(ordinal)?;
        // SAFETY: `event` and `stream` are valid handles.
        let rc = unsafe { f(event as *mut c_void, stream as *mut c_void) };
        self.check_rc(rc, ordinal, "hipEventRecord", "failed to record HIP event")
    }

    pub fn event_synchronize_scoped(&self, ordinal: u16, event: usize) -> CoreResult<()> {
        if event == 0 {
            return Err(CoreError::InvalidLayout(
                "null HIP event in hipEventSynchronize",
            ));
        }
        let f = self
            .hip_event_synchronize
            .ok_or(CoreError::Unsupported("hipEventSynchronize missing"))?;
        self.set_device(ordinal)?;
        // SAFETY: `event` is a valid recorded handle.
        let rc = unsafe { f(event as *mut c_void) };
        self.check_rc(
            rc,
            ordinal,
            "hipEventSynchronize",
            "failed to sync HIP event",
        )
    }

    pub fn event_elapsed_ms_scoped(
        &self,
        ordinal: u16,
        start: usize,
        stop: usize,
    ) -> CoreResult<f32> {
        if start == 0 || stop == 0 {
            return Err(CoreError::InvalidLayout(
                "null HIP event in hipEventElapsedTime",
            ));
        }
        let f = self
            .hip_event_elapsed_time
            .ok_or(CoreError::Unsupported("hipEventElapsedTime missing"))?;
        self.set_device(ordinal)?;
        let mut ms: f32 = 0.0;
        // SAFETY: `ms` is writable and both events were synchronized.
        let rc = unsafe { f(&raw mut ms, start as *mut c_void, stop as *mut c_void) };
        self.check_rc(
            rc,
            ordinal,
            "hipEventElapsedTime",
            "failed to query elapsed time",
        )?;
        if !ms.is_finite() || ms < 0.0 {
            return Err(CoreError::NumericalFault(
                "invalid hipEventElapsedTime value",
            ));
        }
        Ok(ms)
    }

    pub fn event_destroy_scoped(&self, ordinal: u16, event: usize) -> CoreResult<()> {
        if event == 0 {
            return Ok(());
        }
        let Some(f) = self.hip_event_destroy else {
            self.isolated_leaked_handles.fetch_add(1, Ordering::AcqRel);
            return Err(CoreError::Unsupported(
                "hipEventDestroy missing; handle isolated",
            ));
        };
        let set_res = self.set_device(ordinal);
        // SAFETY: `event` was created via `hipEventCreate*`.
        let rc = unsafe { f(event as *mut c_void) };
        if rc != HIP_SUCCESS {
            self.isolated_leaked_handles.fetch_add(1, Ordering::AcqRel);
            return self.check_rc(rc, ordinal, "hipEventDestroy", "event destroy failed");
        }
        self.live_events.fetch_sub(1, Ordering::AcqRel);
        set_res
    }

    pub fn module_load_data_scoped(&self, ordinal: u16, image: &[u8]) -> CoreResult<usize> {
        if image.is_empty() {
            return Err(CoreError::InvalidLayout(
                "hipModuleLoadData requires non-empty image",
            ));
        }
        let f = self
            .hip_module_load_data
            .ok_or(CoreError::Unsupported("hipModuleLoadData missing"))?;
        self.set_device(ordinal)?;
        let mut module: *mut c_void = core::ptr::null_mut();
        // SAFETY: `image` points to compiled code bytes.
        let rc = unsafe { f(&raw mut module, image.as_ptr().cast::<c_void>()) };
        self.check_rc(
            rc,
            ordinal,
            "hipModuleLoadData",
            "failed to load HIP module",
        )?;
        if module.is_null() {
            return Err(CoreError::IoError(format!(
                "hipModuleLoadData returned null on {ordinal}"
            )));
        }
        self.live_modules.fetch_add(1, Ordering::AcqRel);
        Ok(module as usize)
    }

    pub fn module_get_function_scoped(
        &self,
        ordinal: u16,
        module: usize,
        name: &str,
    ) -> CoreResult<usize> {
        if module == 0 || name.is_empty() {
            return Err(CoreError::InvalidLayout("invalid module or kernel name"));
        }
        let f = self
            .hip_module_get_function
            .ok_or(CoreError::Unsupported("hipModuleGetFunction missing"))?;
        let c_name =
            CString::new(name).map_err(|_| CoreError::InvalidLayout("NUL in kernel name"))?;
        self.set_device(ordinal)?;
        let mut func: *mut c_void = core::ptr::null_mut();
        // SAFETY: `module` is valid and `c_name` is NUL-terminated.
        let rc = unsafe { f(&raw mut func, module as *mut c_void, c_name.as_ptr()) };
        self.check_rc(rc, ordinal, "hipModuleGetFunction", name)?;
        if func.is_null() {
            return Err(CoreError::IoError(format!(
                "null hipFunction_t for `{name}`"
            )));
        }
        Ok(func as usize)
    }

    pub fn module_unload_scoped(&self, ordinal: u16, module: usize) -> CoreResult<()> {
        if module == 0 {
            return Ok(());
        }
        let Some(f) = self.hip_module_unload else {
            self.isolated_leaked_handles.fetch_add(1, Ordering::AcqRel);
            return Err(CoreError::Unsupported(
                "hipModuleUnload missing; handle isolated",
            ));
        };
        let set_res = self.set_device(ordinal);
        // SAFETY: `module` was loaded by `hipModuleLoadData`.
        let rc = unsafe { f(module as *mut c_void) };
        if rc != HIP_SUCCESS {
            self.isolated_leaked_handles.fetch_add(1, Ordering::AcqRel);
            return self.check_rc(rc, ordinal, "hipModuleUnload", "module unload failed");
        }
        self.live_modules.fetch_sub(1, Ordering::AcqRel);
        set_res
    }

    /// Launches a compiled `hipFunction_t` via `hipModuleLaunchKernel`.
    ///
    /// # Safety
    /// Every pointer in `kernel_params` must match `func`'s C parameter ABI for this call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn module_launch_kernel_scoped(
        &self,
        ordinal: u16,
        func: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: usize,
        kernel_params: &mut [*mut c_void],
    ) -> CoreResult<()> {
        if func == 0 || grid.contains(&0) || block.contains(&0) {
            return Err(CoreError::InvalidLayout(
                "invalid kernel launch handle or grid/block dims",
            ));
        }
        if u64::from(block[0]) * u64::from(block[1]) * u64::from(block[2]) > 1024 {
            return Err(CoreError::InvalidLayout("block thread count exceeds 1024"));
        }
        let f = self
            .hip_module_launch_kernel
            .ok_or(CoreError::Unsupported("hipModuleLaunchKernel missing"))?;
        self.set_device(ordinal)?;
        let params_ptr = if kernel_params.is_empty() {
            core::ptr::null_mut()
        } else {
            kernel_params.as_mut_ptr()
        };
        // SAFETY: Caller guarantees `kernel_params` matches `func`'s C ABI.
        let rc = unsafe {
            f(
                func as *mut c_void,
                grid[0] as c_uint,
                grid[1] as c_uint,
                grid[2] as c_uint,
                block[0] as c_uint,
                block[1] as c_uint,
                block[2] as c_uint,
                shared_mem_bytes as c_uint,
                stream as *mut c_void,
                params_ptr,
                core::ptr::null_mut(),
            )
        };
        self.check_rc(rc, ordinal, "hipModuleLaunchKernel", "kernel launch failed")?;
        self.total_kernel_launches.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub fn malloc_device(&self, bytes: usize) -> CoreResult<usize> {
        self.malloc_device_scoped(0, bytes)
    }
    pub fn free_device(&self, ptr: usize) -> CoreResult<()> {
        self.free_device_scoped(0, ptr)
    }
    pub fn malloc_host(&self, bytes: usize, flags: u32) -> CoreResult<usize> {
        self.malloc_host_scoped(0, bytes, flags)
    }
    pub fn free_host(&self, ptr: usize) -> CoreResult<()> {
        self.free_host_scoped(0, ptr)
    }
    pub fn memcpy_h2d(&self, dst: usize, src: &[u8]) -> CoreResult<()> {
        self.memcpy_h2d_scoped(0, dst, src)
    }
    pub fn memcpy_d2h(&self, dst: &mut [u8], src: usize) -> CoreResult<()> {
        self.memcpy_d2h_scoped(0, dst, src)
    }
    pub fn memcpy_d2d(&self, dst: usize, src: usize, bytes: usize) -> CoreResult<()> {
        self.memcpy_d2d_scoped(0, dst, src, bytes)
    }
    pub fn memset_zero(&self, dst: usize, bytes: usize) -> CoreResult<()> {
        self.memset_zero_scoped(0, dst, bytes)
    }
    pub fn stream_create(&self) -> CoreResult<usize> {
        self.stream_create_scoped(0)
    }
    pub fn stream_synchronize(&self, stream: usize) -> CoreResult<()> {
        self.stream_synchronize_scoped(0, stream)
    }
    pub fn stream_destroy(&self, stream: usize) -> CoreResult<()> {
        self.stream_destroy_scoped(0, stream)
    }

    pub fn mock_reset_state(&self) {
        if let Some(f) = self.mock_reset_state {
            // SAFETY: `mock_hip_reset_state` takes no arguments.
            unsafe { f() };
        }
    }

    pub fn mock_set_fail_rule(&self, api_name: &str, fail_on_call_1based: u32, error_code: i32) {
        if let Some(f) = self.mock_set_fail_rule
            && let Ok(c_api) = CString::new(api_name)
        {
            // SAFETY: `c_api` is NUL-terminated.
            unsafe { f(c_api.as_ptr(), fail_on_call_1based, error_code) };
        }
    }

    pub fn mock_c_stats(&self) -> Option<HipDriverResourceStats> {
        let f = self.mock_get_stats?;
        let (mut d, mut h, mut s, mut e, mut m, mut k) = (0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64);
        // SAFETY: All 6 pointers are writable `u64` stack locals.
        unsafe {
            f(
                &raw mut d, &raw mut h, &raw mut s, &raw mut e, &raw mut m, &raw mut k,
            )
        };
        Some(HipDriverResourceStats {
            live_device_allocs: d,
            live_host_allocs: h,
            live_streams: s,
            live_events: e,
            live_modules: m,
            isolated_leaked_handles: self.isolated_leaked_handles.load(Ordering::Acquire),
            total_kernel_launches: k,
        })
    }

    pub fn mock_set_vram_bytes(&self, ordinal: u16, free_bytes: u64, total_bytes: u64) {
        if let Some(f) = self.mock_set_vram_bytes {
            // SAFETY: Passes scalar values to mock C configurator.
            unsafe { f(c_int::from(ordinal), free_bytes, total_bytes) };
        }
    }
}

#[cfg(not(unix))]
#[derive(Debug)]
pub struct DynamicHipDriver;

#[cfg(not(unix))]
impl DynamicHipDriver {
    pub fn open_system_or_env() -> CoreResult<Self> {
        Err(CoreError::Unsupported(
            "dynamic HIP dlopen is only supported on Unix targets",
        ))
    }
    pub fn open_path(_path: &Path) -> CoreResult<Self> {
        Err(CoreError::Unsupported(
            "dynamic HIP dlopen is only supported on Unix targets",
        ))
    }
    #[must_use]
    pub const fn is_mock_driver(&self) -> bool {
        false
    }
}
