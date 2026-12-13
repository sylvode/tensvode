//! Zero-SDK dynamic `dlopen` / `dlsym` FFI bindings for Huawei AscendCL (`libascendcl.so`)
//! and optional `aclnn` two-phase workspace operators on Unix (macOS & Linux) with non-Unix stub.

#![allow(unsafe_code)]

use core::ffi::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

use crate::cann_device::{AscendSocProfile, CannDeviceProfile};
use crate::cann_memory::align_up_hbm;

pub const ACL_SUCCESS: c_int = 0;
pub const ACL_MEM_MALLOC_HUGE_FIRST: c_int = 0;
pub const ACL_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const ACL_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const ACL_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const ACL_HBM_MEM: c_int = 1;

/// C-ABI tensor descriptor passed to two-phase `aclnn` workspace entry points.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AclnnTensorDesc {
    pub data: *mut c_void,
    pub rows: u64,
    pub cols: u64,
    pub dtype_code: u32,
    pub reserved: u32,
}

type AclInitFn = unsafe extern "C" fn(*const c_char) -> c_int;
type AclFinalizeFn = unsafe extern "C" fn() -> c_int;
type AclrtGetDeviceCountFn = unsafe extern "C" fn(*mut u32) -> c_int;
type AclrtSetDeviceFn = unsafe extern "C" fn(i32) -> c_int;
type AclrtResetDeviceFn = unsafe extern "C" fn(i32) -> c_int;
type AclrtGetSocNameFn = unsafe extern "C" fn() -> *const c_char;
type AclrtCreateContextFn = unsafe extern "C" fn(*mut *mut c_void, i32) -> c_int;
type AclrtDestroyContextFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type AclrtCreateHandleFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type AclrtDestroyHandleFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type AclrtTwoHandleFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type AclrtMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize, c_int) -> c_int;
type AclrtMallocHostFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type AclrtMemcpyFn = unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, c_int) -> c_int;
type AclrtMemcpyAsyncFn =
    unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, c_int, *mut c_void) -> c_int;
type AclrtMemsetFn = unsafe extern "C" fn(*mut c_void, usize, i32, usize) -> c_int;
type AclrtGetMemInfoFn = unsafe extern "C" fn(c_int, *mut usize, *mut usize) -> c_int;
type TvAclnnMmF32Fn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    *mut c_void,
) -> c_int;
type TvAclnnRmsNormF32Fn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    u32,
    u32,
    f32,
    *mut c_void,
) -> c_int;
type AclnnMmWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    i8,
    *mut u64,
    *mut *mut c_void,
) -> c_int;
type AclnnRmsNormWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    f64,
    *mut c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> c_int;
type AclnnThreeInWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> c_int;
type AclnnTwoInWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> c_int;
type AclnnExecFn = unsafe extern "C" fn(*mut c_void, u64, *mut c_void, *mut c_void) -> c_int;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(all(unix, target_os = "macos"))]
const RTLD_NOW_LOCAL: c_int = 0x2 | 0x4;
#[cfg(all(unix, not(target_os = "macos")))]
const RTLD_NOW_LOCAL: c_int = 0x2;

#[cfg(unix)]
unsafe fn load_req<T: Copy>(handle: *mut c_void, name: &[u8]) -> CoreResult<T> {
    // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
    let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        return Err(CoreError::Unsupported(
            "missing required AscendCL C ABI symbol",
        ));
    }
    // SAFETY: `T` is a C function pointer matching the size of `*mut c_void`.
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

#[cfg(unix)]
unsafe fn load_opt<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
    let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        None
    } else {
        // SAFETY: `T` is a C function pointer matching the size of `*mut c_void`.
        Some(unsafe { core::mem::transmute_copy(&ptr) })
    }
}

fn check_acl(rc: c_int, device: u16, reason: &'static str) -> CoreResult<()> {
    if rc == ACL_SUCCESS {
        Ok(())
    } else {
        Err(CoreError::DeviceFault {
            device: DeviceId(device),
            reason,
        })
    }
}

/// Dynamically loaded AscendCL + optional `aclnn` C ABI dispatch table.
#[cfg(unix)]
pub struct DynamicAscendClDriver {
    lib_handle: *mut c_void,
    loaded_path: String,
    initialized: AtomicBool,
    acl_init: AclInitFn,
    acl_finalize: AclFinalizeFn,
    aclrt_get_device_count: AclrtGetDeviceCountFn,
    aclrt_set_device: AclrtSetDeviceFn,
    aclrt_reset_device: AclrtResetDeviceFn,
    aclrt_get_soc_name: AclrtGetSocNameFn,
    aclrt_create_context: AclrtCreateContextFn,
    aclrt_destroy_context: AclrtDestroyContextFn,
    aclrt_create_stream: AclrtCreateHandleFn,
    aclrt_destroy_stream: AclrtDestroyHandleFn,
    aclrt_synchronize_stream: AclrtDestroyHandleFn,
    aclrt_create_event: AclrtCreateHandleFn,
    aclrt_destroy_event: AclrtDestroyHandleFn,
    aclrt_record_event: AclrtTwoHandleFn,
    aclrt_stream_wait_event: AclrtTwoHandleFn,
    aclrt_malloc: AclrtMallocFn,
    aclrt_free: AclrtDestroyHandleFn,
    aclrt_malloc_host: AclrtMallocHostFn,
    aclrt_free_host: AclrtDestroyHandleFn,
    aclrt_memcpy: AclrtMemcpyFn,
    aclrt_memcpy_async: AclrtMemcpyAsyncFn,
    aclrt_memset: AclrtMemsetFn,
    aclrt_get_mem_info: AclrtGetMemInfoFn,
    tv_aclnn_mm_f32: Option<TvAclnnMmF32Fn>,
    tv_aclnn_rmsnorm_f32: Option<TvAclnnRmsNormF32Fn>,
    aclnn_mm_get_workspace: Option<AclnnMmWsFn>,
    aclnn_mm: Option<AclnnExecFn>,
    aclnn_rmsnorm_get_workspace: Option<AclnnRmsNormWsFn>,
    aclnn_rmsnorm: Option<AclnnExecFn>,
    aclnn_ifa_v4_get_workspace: Option<AclnnThreeInWsFn>,
    aclnn_ifa_v4: Option<AclnnExecFn>,
    aclnn_grouped_mm_v4_get_workspace: Option<AclnnTwoInWsFn>,
    aclnn_grouped_mm_v4: Option<AclnnExecFn>,
    aclnn_wq_bmm_v2_get_workspace: Option<AclnnThreeInWsFn>,
    aclnn_wq_bmm_v2: Option<AclnnExecFn>,
}

// SAFETY: `dlopen` handle and resolved C function pointers are immutable; `initialized` is atomic.
#[cfg(unix)]
unsafe impl Send for DynamicAscendClDriver {}
// SAFETY: AscendCL C entry points are thread-safe and all internal state is immutable or atomic.
#[cfg(unix)]
unsafe impl Sync for DynamicAscendClDriver {}

#[cfg(unix)]
impl Drop for DynamicAscendClDriver {
    fn drop(&mut self) {
        if self.initialized.swap(false, Ordering::AcqRel) {
            // SAFETY: Finalizes an initialized AscendCL runtime once before closing the library.
            let _ = unsafe { (self.acl_finalize)() };
        }
        if !self.lib_handle.is_null() {
            // SAFETY: `lib_handle` was returned by `dlopen` and is closed once here.
            let _ = unsafe { dlclose(self.lib_handle) };
            self.lib_handle = core::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
impl core::fmt::Debug for DynamicAscendClDriver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicAscendClDriver")
            .field("loaded_path", &self.loaded_path)
            .field("initialized", &self.initialized.load(Ordering::Acquire))
            .finish()
    }
}

#[cfg(unix)]
impl DynamicAscendClDriver {
    /// Probes `TV_CANN_ACL_LIB`, `$ASCEND_TOOLKIT_HOME/lib64/libascendcl.so`, and default CANN paths.
    pub fn open_system_or_env() -> CoreResult<Self> {
        if let Ok(custom) = std::env::var("TV_CANN_ACL_LIB") {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                return Self::open_path(Path::new(trimmed));
            }
        }
        let mut candidates = Vec::with_capacity(3);
        if let Ok(home) = std::env::var("ASCEND_TOOLKIT_HOME") {
            let trimmed = home.trim().trim_end_matches('/');
            if !trimmed.is_empty() {
                candidates.push(format!("{trimmed}/lib64/libascendcl.so"));
            }
        }
        candidates.push("/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so".to_string());
        candidates.push("libascendcl.so".to_string());
        for cand in candidates {
            if let Ok(drv) = Self::open_path(Path::new(&cand)) {
                return Ok(drv);
            }
        }
        Err(CoreError::Unsupported(
            "Huawei AscendCL runtime (libascendcl.so) not available on this host",
        ))
    }

    /// Loads an AscendCL shared library via `dlopen`, resolves C ABI symbols, and runs `aclInit(NULL)`.
    pub fn open_path(path: &Path) -> CoreResult<Self> {
        let path_str = path
            .to_str()
            .ok_or(CoreError::Config("non-UTF-8 ACL path"))?;
        let c_path = std::ffi::CString::new(path_str)
            .map_err(|_| CoreError::Config("ACL path contains interior NUL"))?;
        // SAFETY: `c_path` is a valid NUL-terminated path passed to POSIX `dlopen`.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW_LOCAL) };
        if handle.is_null() {
            return Err(CoreError::Unsupported(
                "unable to dlopen AscendCL shared library",
            ));
        }

        let res = (|| -> CoreResult<Self> {
            // SAFETY: Each symbol name matches the stable AscendCL / aclnn C ABI.
            unsafe {
                Ok(Self {
                    lib_handle: handle,
                    loaded_path: path.display().to_string(),
                    initialized: AtomicBool::new(false),
                    acl_init: load_req(handle, b"aclInit\0")?,
                    acl_finalize: load_req(handle, b"aclFinalize\0")?,
                    aclrt_get_device_count: load_req(handle, b"aclrtGetDeviceCount\0")?,
                    aclrt_set_device: load_req(handle, b"aclrtSetDevice\0")?,
                    aclrt_reset_device: load_req(handle, b"aclrtResetDevice\0")?,
                    aclrt_get_soc_name: load_req(handle, b"aclrtGetSocName\0")?,
                    aclrt_create_context: load_req(handle, b"aclrtCreateContext\0")?,
                    aclrt_destroy_context: load_req(handle, b"aclrtDestroyContext\0")?,
                    aclrt_create_stream: load_req(handle, b"aclrtCreateStream\0")?,
                    aclrt_destroy_stream: load_req(handle, b"aclrtDestroyStream\0")?,
                    aclrt_synchronize_stream: load_req(handle, b"aclrtSynchronizeStream\0")?,
                    aclrt_create_event: load_req(handle, b"aclrtCreateEvent\0")?,
                    aclrt_destroy_event: load_req(handle, b"aclrtDestroyEvent\0")?,
                    aclrt_record_event: load_req(handle, b"aclrtRecordEvent\0")?,
                    aclrt_stream_wait_event: load_req(handle, b"aclrtStreamWaitEvent\0")?,
                    aclrt_malloc: load_req(handle, b"aclrtMalloc\0")?,
                    aclrt_free: load_req(handle, b"aclrtFree\0")?,
                    aclrt_malloc_host: load_req(handle, b"aclrtMallocHost\0")?,
                    aclrt_free_host: load_req(handle, b"aclrtFreeHost\0")?,
                    aclrt_memcpy: load_req(handle, b"aclrtMemcpy\0")?,
                    aclrt_memcpy_async: load_req(handle, b"aclrtMemcpyAsync\0")?,
                    aclrt_memset: load_req(handle, b"aclrtMemset\0")?,
                    aclrt_get_mem_info: load_req(handle, b"aclrtGetMemInfo\0")?,
                    tv_aclnn_mm_f32: load_opt(handle, b"tv_aclnn_mm_f32\0"),
                    tv_aclnn_rmsnorm_f32: load_opt(handle, b"tv_aclnn_rmsnorm_f32\0"),
                    aclnn_mm_get_workspace: load_opt(handle, b"aclnnMmGetWorkspaceSize\0"),
                    aclnn_mm: load_opt(handle, b"aclnnMm\0"),
                    aclnn_rmsnorm_get_workspace: load_opt(
                        handle,
                        b"aclnnRmsNormGetWorkspaceSize\0",
                    ),
                    aclnn_rmsnorm: load_opt(handle, b"aclnnRmsNorm\0"),
                    aclnn_ifa_v4_get_workspace: load_opt(
                        handle,
                        b"aclnnIncreFlashAttentionV4GetWorkspaceSize\0",
                    ),
                    aclnn_ifa_v4: load_opt(handle, b"aclnnIncreFlashAttentionV4\0"),
                    aclnn_grouped_mm_v4_get_workspace: load_opt(
                        handle,
                        b"aclnnGroupedMatmulV4GetWorkspaceSize\0",
                    ),
                    aclnn_grouped_mm_v4: load_opt(handle, b"aclnnGroupedMatmulV4\0"),
                    aclnn_wq_bmm_v2_get_workspace: load_opt(
                        handle,
                        b"aclnnWeightQuantBatchMatmulV2GetWorkspaceSize\0",
                    ),
                    aclnn_wq_bmm_v2: load_opt(handle, b"aclnnWeightQuantBatchMatmulV2\0"),
                })
            }
        })();

        let drv = match res {
            Ok(d) => d,
            Err(e) => {
                // SAFETY: `handle` is non-null and not stored on error.
                let _ = unsafe { dlclose(handle) };
                return Err(e);
            }
        };
        drv.init()?;
        Ok(drv)
    }

    #[must_use]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    pub fn init(&self) -> CoreResult<()> {
        if self.initialized.load(Ordering::Acquire) {
            return Ok(());
        }
        // SAFETY: `aclInit(NULL)` initializes AscendCL with default configuration.
        check_acl(
            unsafe { (self.acl_init)(core::ptr::null()) },
            0,
            "aclInit failed",
        )?;
        self.initialized.store(true, Ordering::Release);
        Ok(())
    }

    pub fn finalize(&self) -> CoreResult<()> {
        if !self.initialized.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        // SAFETY: Tears down an initialized AscendCL runtime once.
        check_acl(unsafe { (self.acl_finalize)() }, 0, "aclFinalize failed")
    }

    pub fn device_count(&self) -> CoreResult<u32> {
        let mut count: u32 = 0;
        // SAFETY: `&mut count` is a valid aligned out-pointer.
        check_acl(
            unsafe { (self.aclrt_get_device_count)(&mut count) },
            0,
            "aclrtGetDeviceCount failed",
        )?;
        Ok(count)
    }

    pub fn set_device(&self, device_id: i32) -> CoreResult<()> {
        // SAFETY: Binds calling thread to `device_id`.
        check_acl(
            unsafe { (self.aclrt_set_device)(device_id) },
            device_id.max(0) as u16,
            "aclrtSetDevice failed",
        )
    }

    pub fn reset_device(&self, device_id: i32) -> CoreResult<()> {
        // SAFETY: Releases device `device_id`.
        check_acl(
            unsafe { (self.aclrt_reset_device)(device_id) },
            device_id.max(0) as u16,
            "aclrtResetDevice failed",
        )
    }

    pub fn soc_name(&self) -> CoreResult<String> {
        // SAFETY: `aclrtGetSocName()` returns a static NUL-terminated C string.
        let ptr = unsafe { (self.aclrt_get_soc_name)() };
        if ptr.is_null() {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "aclrtGetSocName returned null",
            });
        }
        // SAFETY: `ptr` is non-null and NUL-terminated.
        Ok(unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned())
    }

    pub fn mem_info(&self) -> CoreResult<(usize, usize)> {
        let (mut free_b, mut total_b) = (0_usize, 0_usize);
        // SAFETY: Valid stack pointers passed to `aclrtGetMemInfo`.
        check_acl(
            unsafe { (self.aclrt_get_mem_info)(ACL_HBM_MEM, &mut free_b, &mut total_b) },
            0,
            "aclrtGetMemInfo failed",
        )?;
        Ok((free_b, total_b))
    }

    pub fn enumerate_device_profiles(&self) -> CoreResult<Vec<CannDeviceProfile>> {
        let count = self.device_count()?;
        if count == 0 {
            return Err(CoreError::Unsupported("zero Ascend NPU devices reported"));
        }
        let soc = AscendSocProfile::from_soc_name(&self.soc_name()?);
        let gib = self
            .mem_info()
            .ok()
            .map(|(_, tot)| (tot / (1024 * 1024 * 1024)).max(1));
        Ok((0..count)
            .map(|i| CannDeviceProfile::for_soc(DeviceId(i as u16), soc, gib))
            .collect())
    }

    pub fn create_context(&self, device_id: i32) -> CoreResult<usize> {
        let mut ctx: *mut c_void = core::ptr::null_mut();
        // SAFETY: `&mut ctx` is a valid out-pointer.
        check_acl(
            unsafe { (self.aclrt_create_context)(&mut ctx, device_id) },
            device_id.max(0) as u16,
            "aclrtCreateContext failed",
        )?;
        Ok(ctx as usize)
    }

    pub fn destroy_context(&self, ctx: usize) -> CoreResult<()> {
        if ctx == 0 {
            return Ok(());
        }
        // SAFETY: `ctx` was created by `aclrtCreateContext`.
        check_acl(
            unsafe { (self.aclrt_destroy_context)(ctx as *mut c_void) },
            0,
            "aclrtDestroyContext failed",
        )
    }

    pub fn alloc_hbm(&self, bytes: usize) -> CoreResult<u64> {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `&mut ptr` is a valid out-pointer for `aclrtMalloc`.
        let rc = unsafe {
            (self.aclrt_malloc)(&mut ptr, align_up_hbm(bytes), ACL_MEM_MALLOC_HUGE_FIRST)
        };
        if rc != ACL_SUCCESS || ptr.is_null() {
            return Err(CoreError::ResourceExhausted("aclrtMalloc failed"));
        }
        Ok(ptr as usize as u64)
    }

    pub fn free_hbm(&self, dev_ptr: u64) -> CoreResult<()> {
        if dev_ptr == 0 {
            return Ok(());
        }
        // SAFETY: `dev_ptr` was returned by `aclrtMalloc`.
        check_acl(
            unsafe { (self.aclrt_free)(dev_ptr as usize as *mut c_void) },
            0,
            "aclrtFree failed",
        )
    }

    pub fn alloc_host_pinned(&self, bytes: usize) -> CoreResult<u64> {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `&mut ptr` is a valid out-pointer for `aclrtMallocHost`.
        let rc = unsafe { (self.aclrt_malloc_host)(&mut ptr, align_up_hbm(bytes)) };
        if rc != ACL_SUCCESS || ptr.is_null() {
            return Err(CoreError::ResourceExhausted("aclrtMallocHost failed"));
        }
        Ok(ptr as usize as u64)
    }

    pub fn free_host_pinned(&self, host_ptr: u64) -> CoreResult<()> {
        if host_ptr == 0 {
            return Ok(());
        }
        // SAFETY: `host_ptr` was returned by `aclrtMallocHost`.
        check_acl(
            unsafe { (self.aclrt_free_host)(host_ptr as usize as *mut c_void) },
            0,
            "aclrtFreeHost failed",
        )
    }

    pub fn memset_zero_hbm(&self, dev_ptr: u64, bytes: usize) -> CoreResult<()> {
        if dev_ptr == 0 || bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dev_ptr` is a valid HBM buffer of at least `bytes` length.
        check_acl(
            unsafe { (self.aclrt_memset)(dev_ptr as usize as *mut c_void, bytes, 0, bytes) },
            0,
            "aclrtMemset failed",
        )
    }

    pub fn memcpy_h2d(&self, dev_dst: u64, host_src: &[u8]) -> CoreResult<()> {
        if host_src.is_empty() {
            return Ok(());
        }
        // SAFETY: `dev_dst` is a valid HBM buffer of at least `host_src.len()` bytes.
        check_acl(
            unsafe {
                (self.aclrt_memcpy)(
                    dev_dst as usize as *mut c_void,
                    host_src.len(),
                    host_src.as_ptr().cast(),
                    host_src.len(),
                    ACL_MEMCPY_HOST_TO_DEVICE,
                )
            },
            0,
            "aclrtMemcpy H2D failed",
        )
    }

    pub fn memcpy_d2h(&self, host_dst: &mut [u8], dev_src: u64) -> CoreResult<()> {
        if host_dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `dev_src` is a valid HBM buffer of at least `host_dst.len()` bytes.
        check_acl(
            unsafe {
                (self.aclrt_memcpy)(
                    host_dst.as_mut_ptr().cast(),
                    host_dst.len(),
                    dev_src as usize as *const c_void,
                    host_dst.len(),
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
            },
            0,
            "aclrtMemcpy D2H failed",
        )
    }

    pub fn memcpy_h2d_async(&self, dev_dst: u64, host_src: &[u8], stream: usize) -> CoreResult<()> {
        if host_src.is_empty() {
            return Ok(());
        }
        // SAFETY: `dev_dst` and `stream` are valid AscendCL handles.
        check_acl(
            unsafe {
                (self.aclrt_memcpy_async)(
                    dev_dst as usize as *mut c_void,
                    host_src.len(),
                    host_src.as_ptr().cast(),
                    host_src.len(),
                    ACL_MEMCPY_HOST_TO_DEVICE,
                    stream as *mut c_void,
                )
            },
            0,
            "aclrtMemcpyAsync H2D failed",
        )
    }

    pub fn memcpy_d2h_async(
        &self,
        host_dst: &mut [u8],
        dev_src: u64,
        stream: usize,
    ) -> CoreResult<()> {
        if host_dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `dev_src` and `stream` are valid AscendCL handles.
        check_acl(
            unsafe {
                (self.aclrt_memcpy_async)(
                    host_dst.as_mut_ptr().cast(),
                    host_dst.len(),
                    dev_src as usize as *const c_void,
                    host_dst.len(),
                    ACL_MEMCPY_DEVICE_TO_HOST,
                    stream as *mut c_void,
                )
            },
            0,
            "aclrtMemcpyAsync D2H failed",
        )
    }

    pub fn create_stream(&self) -> CoreResult<usize> {
        let mut s: *mut c_void = core::ptr::null_mut();
        // SAFETY: `&mut s` is a valid out-pointer.
        check_acl(
            unsafe { (self.aclrt_create_stream)(&mut s) },
            0,
            "aclrtCreateStream failed",
        )?;
        Ok(s as usize)
    }

    pub fn sync_stream(&self, stream: usize) -> CoreResult<()> {
        // SAFETY: `stream` was created by `aclrtCreateStream`.
        check_acl(
            unsafe { (self.aclrt_synchronize_stream)(stream as *mut c_void) },
            0,
            "aclrtSynchronizeStream failed",
        )
    }

    pub fn destroy_stream(&self, stream: usize) -> CoreResult<()> {
        if stream == 0 {
            return Ok(());
        }
        // SAFETY: `stream` was created by `aclrtCreateStream`.
        check_acl(
            unsafe { (self.aclrt_destroy_stream)(stream as *mut c_void) },
            0,
            "aclrtDestroyStream failed",
        )
    }

    pub fn create_event(&self) -> CoreResult<usize> {
        let mut ev: *mut c_void = core::ptr::null_mut();
        // SAFETY: `&mut ev` is a valid out-pointer.
        check_acl(
            unsafe { (self.aclrt_create_event)(&mut ev) },
            0,
            "aclrtCreateEvent failed",
        )?;
        Ok(ev as usize)
    }

    pub fn record_event(&self, event: usize, stream: usize) -> CoreResult<()> {
        // SAFETY: `event` and `stream` are valid AscendCL handles.
        check_acl(
            unsafe { (self.aclrt_record_event)(event as *mut c_void, stream as *mut c_void) },
            0,
            "aclrtRecordEvent failed",
        )
    }

    pub fn stream_wait_event(&self, stream: usize, event: usize) -> CoreResult<()> {
        // SAFETY: `stream` and `event` are valid AscendCL handles.
        check_acl(
            unsafe { (self.aclrt_stream_wait_event)(stream as *mut c_void, event as *mut c_void) },
            0,
            "aclrtStreamWaitEvent failed",
        )
    }

    pub fn destroy_event(&self, event: usize) -> CoreResult<()> {
        if event == 0 {
            return Ok(());
        }
        // SAFETY: `event` was created by `aclrtCreateEvent`.
        check_acl(
            unsafe { (self.aclrt_destroy_event)(event as *mut c_void) },
            0,
            "aclrtDestroyEvent failed",
        )
    }

    #[must_use]
    pub const fn has_aclnn_mm(&self) -> bool {
        (self.aclnn_mm_get_workspace.is_some() && self.aclnn_mm.is_some())
            || self.tv_aclnn_mm_f32.is_some()
    }
    #[must_use]
    pub const fn has_aclnn_rmsnorm(&self) -> bool {
        (self.aclnn_rmsnorm_get_workspace.is_some() && self.aclnn_rmsnorm.is_some())
            || self.tv_aclnn_rmsnorm_f32.is_some()
    }
    #[must_use]
    pub const fn has_aclnn_flash_attention(&self) -> bool {
        self.aclnn_ifa_v4_get_workspace.is_some() && self.aclnn_ifa_v4.is_some()
    }
    #[must_use]
    pub const fn has_aclnn_grouped_matmul(&self) -> bool {
        self.aclnn_grouped_mm_v4_get_workspace.is_some() && self.aclnn_grouped_mm_v4.is_some()
    }
    #[must_use]
    pub const fn has_aclnn_weight_quant_matmul(&self) -> bool {
        self.aclnn_wq_bmm_v2_get_workspace.is_some() && self.aclnn_wq_bmm_v2.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_matmul_f32_hbm(
        &self,
        da: u64,
        db: u64,
        dc: u64,
        m: usize,
        k: usize,
        n: usize,
        stream: usize,
    ) -> CoreResult<()> {
        if let (Some(get_ws), Some(exec)) = (self.aclnn_mm_get_workspace, self.aclnn_mm) {
            let a = AclnnTensorDesc {
                data: da as usize as *mut c_void,
                rows: m as u64,
                cols: k as u64,
                dtype_code: 0,
                reserved: 0,
            };
            let b = AclnnTensorDesc {
                data: db as usize as *mut c_void,
                rows: k as u64,
                cols: n as u64,
                dtype_code: 0,
                reserved: 0,
            };
            let mut c = AclnnTensorDesc {
                data: dc as usize as *mut c_void,
                rows: m as u64,
                cols: n as u64,
                dtype_code: 0,
                reserved: 0,
            };
            let (mut ws_size, mut executor) = (0_u64, core::ptr::null_mut());
            // SAFETY: Stack descriptors remain valid across two-phase aclnnMm dispatch.
            check_acl(
                unsafe {
                    get_ws(
                        core::ptr::addr_of!(a).cast(),
                        core::ptr::addr_of!(b).cast(),
                        core::ptr::addr_of_mut!(c).cast(),
                        0,
                        &mut ws_size,
                        &mut executor,
                    )
                },
                0,
                "aclnnMmGetWorkspaceSize failed",
            )?;
            let ws_ptr = if ws_size > 0 {
                self.alloc_hbm(ws_size as usize)?
            } else {
                0
            };
            // SAFETY: `executor`, `ws_ptr`, and `stream` are valid for `aclnnMm`.
            let rc = unsafe {
                exec(
                    ws_ptr as usize as *mut c_void,
                    ws_size,
                    executor,
                    stream as *mut c_void,
                )
            };
            if ws_ptr != 0 {
                let _ = self.free_hbm(ws_ptr);
            }
            return check_acl(rc, 0, "aclnnMm failed");
        }
        if let Some(bridge) = self.tv_aclnn_mm_f32 {
            // SAFETY: Valid HBM pointers and dimensions passed to `tv_aclnn_mm_f32`.
            return check_acl(
                unsafe {
                    bridge(
                        da as usize as *const c_void,
                        db as usize as *const c_void,
                        dc as usize as *mut c_void,
                        m as u32,
                        k as u32,
                        n as u32,
                        stream as *mut c_void,
                    )
                },
                0,
                "tv_aclnn_mm_f32 failed",
            );
        }
        Err(CoreError::Unsupported(
            "aclnnMm / tv_aclnn_mm_f32 symbol not exported",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_rmsnorm_f32_hbm(
        &self,
        dx: u64,
        dw: u64,
        dout: u64,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: usize,
    ) -> CoreResult<()> {
        if let (Some(get_ws), Some(exec)) = (self.aclnn_rmsnorm_get_workspace, self.aclnn_rmsnorm) {
            let x = AclnnTensorDesc {
                data: dx as usize as *mut c_void,
                rows: rows as u64,
                cols: hidden as u64,
                dtype_code: 0,
                reserved: 0,
            };
            let w = AclnnTensorDesc {
                data: dw as usize as *mut c_void,
                rows: 1,
                cols: hidden as u64,
                dtype_code: 0,
                reserved: 0,
            };
            let mut y = AclnnTensorDesc {
                data: dout as usize as *mut c_void,
                rows: rows as u64,
                cols: hidden as u64,
                dtype_code: 0,
                reserved: 0,
            };
            let (mut ws_size, mut executor) = (0_u64, core::ptr::null_mut());
            // SAFETY: Stack descriptors remain valid across two-phase aclnnRmsNorm dispatch.
            check_acl(
                unsafe {
                    get_ws(
                        core::ptr::addr_of!(x).cast(),
                        core::ptr::addr_of!(w).cast(),
                        f64::from(eps),
                        core::ptr::addr_of_mut!(y).cast(),
                        core::ptr::null_mut(),
                        &mut ws_size,
                        &mut executor,
                    )
                },
                0,
                "aclnnRmsNormGetWorkspaceSize failed",
            )?;
            let ws_ptr = if ws_size > 0 {
                self.alloc_hbm(ws_size as usize)?
            } else {
                0
            };
            // SAFETY: `executor`, `ws_ptr`, and `stream` are valid for `aclnnRmsNorm`.
            let rc = unsafe {
                exec(
                    ws_ptr as usize as *mut c_void,
                    ws_size,
                    executor,
                    stream as *mut c_void,
                )
            };
            if ws_ptr != 0 {
                let _ = self.free_hbm(ws_ptr);
            }
            return check_acl(rc, 0, "aclnnRmsNorm failed");
        }
        if let Some(bridge) = self.tv_aclnn_rmsnorm_f32 {
            // SAFETY: Valid HBM pointers and dimensions passed to `tv_aclnn_rmsnorm_f32`.
            return check_acl(
                unsafe {
                    bridge(
                        dx as usize as *const c_void,
                        dw as usize as *const c_void,
                        dout as usize as *mut c_void,
                        rows as u32,
                        hidden as u32,
                        eps,
                        stream as *mut c_void,
                    )
                },
                0,
                "tv_aclnn_rmsnorm_f32 failed",
            );
        }
        Err(CoreError::Unsupported(
            "aclnnRmsNorm / tv_aclnn_rmsnorm_f32 symbol not exported",
        ))
    }
}

/// Non-Unix stub keeping zero-SDK compilation clean on Windows/WASM targets.
#[cfg(not(unix))]
#[derive(Debug)]
pub struct DynamicAscendClDriver {
    loaded_path: String,
    initialized: AtomicBool,
}

#[cfg(not(unix))]
impl DynamicAscendClDriver {
    pub fn open_system_or_env() -> CoreResult<Self> {
        Err(CoreError::Unsupported("AscendCL requires Unix dlopen"))
    }
    pub fn open_path(_path: &Path) -> CoreResult<Self> {
        Err(CoreError::Unsupported("AscendCL requires Unix dlopen"))
    }
    #[must_use]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }
    pub fn init(&self) -> CoreResult<()> {
        let _ = self.initialized.load(Ordering::Acquire);
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    pub fn finalize(&self) -> CoreResult<()> {
        Ok(())
    }
    pub fn device_count(&self) -> CoreResult<u32> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    pub fn soc_name(&self) -> CoreResult<String> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    pub fn enumerate_device_profiles(&self) -> CoreResult<Vec<CannDeviceProfile>> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    pub fn alloc_hbm(&self, _bytes: usize) -> CoreResult<u64> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    pub fn free_hbm(&self, _dev_ptr: u64) -> CoreResult<()> {
        Ok(())
    }
    pub fn memset_zero_hbm(&self, _dev_ptr: u64, _bytes: usize) -> CoreResult<()> {
        Ok(())
    }
    pub fn memcpy_h2d(&self, _dev_dst: u64, _host_src: &[u8]) -> CoreResult<()> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    pub fn memcpy_d2h(&self, _host_dst: &mut [u8], _dev_src: u64) -> CoreResult<()> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    pub fn create_stream(&self) -> CoreResult<usize> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    pub fn sync_stream(&self, _stream: usize) -> CoreResult<()> {
        Ok(())
    }
    pub fn destroy_stream(&self, _stream: usize) -> CoreResult<()> {
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_matmul_f32_hbm(
        &self,
        _da: u64,
        _db: u64,
        _dc: u64,
        _m: usize,
        _k: usize,
        _n: usize,
        _s: usize,
    ) -> CoreResult<()> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_rmsnorm_f32_hbm(
        &self,
        _dx: u64,
        _dw: u64,
        _dout: u64,
        _r: usize,
        _h: usize,
        _e: f32,
        _s: usize,
    ) -> CoreResult<()> {
        Err(CoreError::Unsupported("AscendCL requires Unix"))
    }
}
