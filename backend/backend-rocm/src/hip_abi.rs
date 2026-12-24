//! Verified AMD ROCm HIP C ABI constants (`hipError_t`, `hipMemcpyKind`, `hipHostMalloc` flags,
//! `hipEvent` flags, and `hipDeviceAttribute_t` ordinals from `hip/hip_runtime_api.h`), shared
//! `dlopen`/`dlsym` helpers, and runtime library discovery paths.

#![allow(unsafe_code)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult};

// --- Verified AMD ROCm `hipError_t` constants (`hip/driver_types.h`) ---
pub const HIP_SUCCESS: c_int = 0;
pub const HIP_ERROR_INVALID_VALUE: c_int = 1;
pub const HIP_ERROR_OUT_OF_MEMORY: c_int = 2;
pub const HIP_ERROR_NOT_INITIALIZED: c_int = 3;
pub const HIP_ERROR_DEINITIALIZED: c_int = 4;
pub const HIP_ERROR_NO_DEVICE: c_int = 100;
pub const HIP_ERROR_INVALID_DEVICE: c_int = 101;
pub const HIP_ERROR_INVALID_IMAGE: c_int = 200;
pub const HIP_ERROR_INVALID_CONTEXT: c_int = 201;
pub const HIP_ERROR_MAP_FAILED: c_int = 205;
pub const HIP_ERROR_INVALID_SOURCE: c_int = 300;
pub const HIP_ERROR_FILE_NOT_FOUND: c_int = 301;
pub const HIP_ERROR_INVALID_HANDLE: c_int = 400;
pub const HIP_ERROR_NOT_FOUND: c_int = 500;
pub const HIP_ERROR_NOT_READY: c_int = 600;
pub const HIP_ERROR_LAUNCH_OUT_OF_RESOURCES: c_int = 701;
pub const HIP_ERROR_LAUNCH_FAILURE: c_int = 719;
pub const HIP_ERROR_NOT_SUPPORTED: c_int = 801;
pub const HIP_ERROR_UNKNOWN: c_int = 999;

// --- Verified `hipMemcpyKind` constants (`hip/driver_types.h`) ---
pub const HIP_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const HIP_MEMCPY_DEFAULT: c_int = 4;

// --- Verified `hipHostMalloc` flags (`hip/hip_runtime_api.h`) ---
// Note: 0x04 is WriteCombined, whereas 0x4000_0000 is Coherent.
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0x00;
pub const HIP_HOST_MALLOC_PORTABLE: c_uint = 0x01;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
pub const HIP_HOST_MALLOC_WRITE_COMBINED: c_uint = 0x04;
pub const HIP_HOST_MALLOC_NUMA_USER: c_uint = 0x2000_0000;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;
pub const HIP_HOST_MALLOC_NON_COHERENT: c_uint = 0x8000_0000;

// --- Verified `hipEventCreateWithFlags` flags (`hip/driver_types.h`) ---
pub const HIP_EVENT_DEFAULT: c_uint = 0x0;
pub const HIP_EVENT_BLOCKING_SYNC: c_uint = 0x1;
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 0x2;
pub const HIP_EVENT_INTERPROCESS: c_uint = 0x4;

// --- Verified `hipDeviceAttribute_t` ordinals (`hip/hip_runtime_api.h`, CudaCompatibleBegin=0) ---
pub const HIP_DEVICE_ATTRIBUTE_ECC_ENABLED: c_int = 0;
pub const HIP_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: c_int = 3;
pub const HIP_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM: c_int = 4;
pub const HIP_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 5;
pub const HIP_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS: c_int = 8;
pub const HIP_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: c_int = 9;
pub const HIP_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST: c_int = 14;
pub const HIP_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 16;
pub const HIP_DEVICE_ATTRIBUTE_MANAGED_MEMORY: c_int = 24;
pub const HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 56;
pub const HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 63;
pub const HIP_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: c_int = 65;
pub const HIP_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 67;
pub const HIP_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 68;
pub const HIP_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 69;
pub const HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 74;
pub const HIP_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 87;

/// Snapshot of live resource handles tracked by `DynamicHipDriver` (and C11 mock counters).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipDriverResourceStats {
    pub live_device_allocs: u64,
    pub live_host_allocs: u64,
    pub live_streams: u64,
    pub live_events: u64,
    pub live_modules: u64,
    pub isolated_leaked_handles: u64,
    pub total_kernel_launches: u64,
}

#[cfg(unix)]
unsafe extern "C" {
    pub(crate) fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    pub(crate) fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub(crate) fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(all(unix, target_os = "macos"))]
const RTLD_NOW_LOCAL: c_int = 0x2 | 0x4;
#[cfg(all(unix, not(target_os = "macos")))]
const RTLD_NOW_LOCAL: c_int = 0x2;

#[cfg(unix)]
pub(crate) unsafe fn dlopen_c_path(path: &Path) -> CoreResult<*mut c_void> {
    let path_str = path
        .to_str()
        .ok_or(CoreError::InvalidLayout("non-UTF-8 shared library path"))?;
    let c_path = CString::new(path_str)
        .map_err(|_| CoreError::InvalidLayout("shared library path contains NUL byte"))?;
    // SAFETY: `c_path` is a valid NUL-terminated string.
    let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW_LOCAL) };
    if handle.is_null() {
        return Err(CoreError::Unsupported(
            "dlopen failed for AMD ROCm shared library",
        ));
    }
    Ok(handle)
}

#[cfg(unix)]
pub(crate) unsafe fn load_req_sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> CoreResult<T> {
    // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
    let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        return Err(CoreError::Unsupported(
            "missing required AMD ROCm C ABI symbol",
        ));
    }
    // SAFETY: `T` is a C function pointer matching `*mut c_void` size.
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

#[cfg(unix)]
pub(crate) unsafe fn load_opt_sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
    let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
    // SAFETY: `T` is a C function pointer matching `*mut c_void` size.
    (!ptr.is_null()).then(|| unsafe { core::mem::transmute_copy(&ptr) })
}

#[cfg(unix)]
pub(crate) unsafe fn has_raw_sym(handle: *mut c_void, name: &[u8]) -> bool {
    // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
    let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
    !ptr.is_null()
}

/// Returns candidate search paths for `libamdhip64` in priority order.
/// When `TV_ROCM_HIP_LIB` is set to a non-empty value, returns ONLY that explicit path
/// (`explicit = true`) so misconfigured overrides fail closed without silent fallback.
#[must_use]
pub fn candidate_hip_library_paths() -> (Vec<PathBuf>, bool) {
    if let Ok(env_path) = std::env::var("TV_ROCM_HIP_LIB") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            return (vec![PathBuf::from(trimmed)], true);
        }
    }
    let mut cands = Vec::with_capacity(16);
    if let Ok(rocm_path) = std::env::var("ROCM_PATH") {
        let trimmed = rocm_path.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            cands.push(PathBuf::from(format!("{trimmed}/lib/libamdhip64.so.7")));
            cands.push(PathBuf::from(format!("{trimmed}/lib/libamdhip64.so.6")));
            cands.push(PathBuf::from(format!("{trimmed}/lib/libamdhip64.so")));
        }
    }
    for std_path in [
        "/opt/rocm/lib/libamdhip64.so.7",
        "/opt/rocm/lib/libamdhip64.so.6",
        "/opt/rocm/lib/libamdhip64.so",
        "/opt/rocm/hip/lib/libamdhip64.so",
        "/usr/lib/x86_64-linux-gnu/libamdhip64.so.7",
        "/usr/lib/x86_64-linux-gnu/libamdhip64.so.6",
        "/usr/lib/x86_64-linux-gnu/libamdhip64.so",
        "/usr/lib64/libamdhip64.so.7",
        "/usr/lib64/libamdhip64.so.6",
        "/usr/lib64/libamdhip64.so",
        "/usr/lib/libamdhip64.so",
        "libamdhip64.so.7",
        "libamdhip64.so.6",
        "libamdhip64.so",
        "libamdhip64.dylib",
    ] {
        cands.push(PathBuf::from(std_path));
    }
    (cands, false)
}

/// Fallback human-readable name for standard `hipError_t` values when `hipGetErrorString` is absent.
#[must_use]
pub const fn fallback_hip_error_name(rc: c_int) -> &'static str {
    match rc {
        HIP_SUCCESS => "hipSuccess",
        HIP_ERROR_INVALID_VALUE => "hipErrorInvalidValue",
        HIP_ERROR_OUT_OF_MEMORY => "hipErrorOutOfMemory",
        HIP_ERROR_NOT_INITIALIZED => "hipErrorNotInitialized",
        HIP_ERROR_DEINITIALIZED => "hipErrorDeinitialized",
        HIP_ERROR_NO_DEVICE => "hipErrorNoDevice",
        HIP_ERROR_INVALID_DEVICE => "hipErrorInvalidDevice",
        HIP_ERROR_INVALID_IMAGE => "hipErrorInvalidImage",
        HIP_ERROR_INVALID_CONTEXT => "hipErrorInvalidContext",
        HIP_ERROR_MAP_FAILED => "hipErrorMapFailed",
        HIP_ERROR_INVALID_SOURCE => "hipErrorInvalidSource",
        HIP_ERROR_FILE_NOT_FOUND => "hipErrorFileNotFound",
        HIP_ERROR_INVALID_HANDLE => "hipErrorInvalidHandle",
        HIP_ERROR_NOT_FOUND => "hipErrorNotFound",
        HIP_ERROR_NOT_READY => "hipErrorNotReady",
        HIP_ERROR_LAUNCH_OUT_OF_RESOURCES => "hipErrorLaunchOutOfResources",
        HIP_ERROR_LAUNCH_FAILURE => "hipErrorLaunchFailure",
        HIP_ERROR_NOT_SUPPORTED => "hipErrorNotSupported",
        _ => "hipErrorUnknown",
    }
}
