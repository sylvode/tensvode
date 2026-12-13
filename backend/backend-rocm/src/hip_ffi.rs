//! Zero-SDK dynamic `dlopen` / `dlsym` FFI bindings for AMD ROCm HIP (`libamdhip64.so` /
//! `TV_ROCM_HIP_LIB`) and optional Tensvode HIP kernel entry points on Unix (macOS & Linux),
//! with a clean non-Unix stub.

#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

pub const HIP_SUCCESS: c_int = 0;
pub const HIP_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0x00;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x04;

type HipGetDeviceCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type HipSetDeviceFn = unsafe extern "C" fn(c_int) -> c_int;
type HipDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type HipMemGetInfoFn = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type HipMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type HipHostMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;
type HipFreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type HipMemsetFn = unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int;
type HipStreamCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type HipStreamOpFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TvHipMatmulF32Fn =
    unsafe extern "C" fn(*const f32, *const f32, *mut f32, u32, u32, u32, *mut c_void) -> c_int;
type TvHipRmsNormF32Fn =
    unsafe extern "C" fn(*const f32, *const f32, *mut f32, u32, u32, f32, *mut c_void) -> c_int;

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
            "missing required AMD HIP C ABI symbol",
        ));
    }
    // SAFETY: `T` is a C function pointer matching the size of `*mut c_void`.
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

#[cfg(unix)]
unsafe fn load_opt<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
    let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
    // SAFETY: `T` is a C function pointer matching the size of `*mut c_void`.
    (!ptr.is_null()).then(|| unsafe { core::mem::transmute_copy(&ptr) })
}

fn check_hip(rc: c_int, device: u16, reason: &'static str) -> CoreResult<()> {
    if rc == HIP_SUCCESS {
        Ok(())
    } else {
        Err(CoreError::DeviceFault {
            device: DeviceId(device),
            reason,
        })
    }
}

/// Dynamically loaded AMD ROCm HIP runtime (`libamdhip64`) + optional kernel dispatch table.
#[cfg(unix)]
pub struct DynamicHipDriver {
    lib_handle: *mut c_void,
    loaded_path: String,
    hip_get_device_count: HipGetDeviceCountFn,
    hip_set_device: HipSetDeviceFn,
    hip_device_get_name: HipDeviceGetNameFn,
    hip_mem_get_info: Option<HipMemGetInfoFn>,
    hip_malloc: HipMallocFn,
    hip_host_malloc: HipHostMallocFn,
    hip_free: HipFreeFn,
    hip_host_free: Option<HipFreeFn>,
    hip_memcpy: HipMemcpyFn,
    hip_memset: HipMemsetFn,
    hip_stream_create: HipStreamCreateFn,
    hip_stream_synchronize: HipStreamOpFn,
    hip_stream_destroy: HipStreamOpFn,
    tv_hip_matmul_f32: Option<TvHipMatmulF32Fn>,
    tv_hip_rmsnorm_f32: Option<TvHipRmsNormF32Fn>,
}

// SAFETY: Loaded C function pointers and immutable `dlopen` handle are thread-safe to invoke.
#[cfg(unix)]
unsafe impl Send for DynamicHipDriver {}
// SAFETY: HIP runtime entry points are safe to share across threads.
#[cfg(unix)]
unsafe impl Sync for DynamicHipDriver {}

#[cfg(unix)]
impl core::fmt::Debug for DynamicHipDriver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicHipDriver")
            .field("loaded_path", &self.loaded_path)
            .field("has_matmul_kernel", &self.tv_hip_matmul_f32.is_some())
            .field("has_rmsnorm_kernel", &self.tv_hip_rmsnorm_f32.is_some())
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
    /// Probes `TV_ROCM_HIP_LIB` and standard ROCm HIP shared library search locations.
    pub fn open_system_or_env() -> CoreResult<Self> {
        if let Ok(env_path) = std::env::var("TV_ROCM_HIP_LIB") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                return Self::open_path(Path::new(trimmed));
            }
        }
        for cand in [
            "libamdhip64.so",
            "libamdhip64.so.6",
            "/opt/rocm/lib/libamdhip64.so",
            "/opt/rocm/hip/lib/libamdhip64.so",
            "libamdhip64.dylib",
        ] {
            if let Ok(drv) = Self::open_path(Path::new(cand)) {
                return Ok(drv);
            }
        }
        Err(CoreError::Unsupported(
            "AMD ROCm HIP runtime library (libamdhip64) not found",
        ))
    }

    /// Dynamically loads a specific HIP shared library path via `dlopen`.
    pub fn open_path(path: &Path) -> CoreResult<Self> {
        let path_str = path
            .to_str()
            .ok_or(CoreError::InvalidLayout("non-UTF-8 HIP path"))?;
        let c_path = CString::new(path_str)
            .map_err(|_| CoreError::InvalidLayout("HIP library path contains NUL byte"))?;
        // SAFETY: `c_path` is a valid NUL-terminated string.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW_LOCAL) };
        if handle.is_null() {
            return Err(CoreError::Unsupported(
                "dlopen failed for AMD ROCm HIP library",
            ));
        }
        // SAFETY: `handle` is non-null and every symbol name is NUL-terminated ASCII.
        let result = (|| -> CoreResult<Self> {
            Ok(Self {
                lib_handle: handle,
                loaded_path: path_str.to_string(),
                hip_get_device_count: unsafe { load_req(handle, b"hipGetDeviceCount\0")? },
                hip_set_device: unsafe { load_req(handle, b"hipSetDevice\0")? },
                hip_device_get_name: unsafe { load_req(handle, b"hipDeviceGetName\0")? },
                hip_mem_get_info: unsafe { load_opt(handle, b"hipMemGetInfo\0") },
                hip_malloc: unsafe { load_req(handle, b"hipMalloc\0")? },
                hip_host_malloc: unsafe { load_req(handle, b"hipHostMalloc\0")? },
                hip_free: unsafe { load_req(handle, b"hipFree\0")? },
                hip_host_free: unsafe { load_opt(handle, b"hipHostFree\0") },
                hip_memcpy: unsafe { load_req(handle, b"hipMemcpy\0")? },
                hip_memset: unsafe { load_req(handle, b"hipMemset\0")? },
                hip_stream_create: unsafe { load_req(handle, b"hipStreamCreate\0")? },
                hip_stream_synchronize: unsafe { load_req(handle, b"hipStreamSynchronize\0")? },
                hip_stream_destroy: unsafe { load_req(handle, b"hipStreamDestroy\0")? },
                tv_hip_matmul_f32: unsafe { load_opt(handle, b"tv_hip_matmul_f32\0") },
                tv_hip_rmsnorm_f32: unsafe { load_opt(handle, b"tv_hip_rmsnorm_f32\0") },
            })
        })();
        if result.is_err() {
            // SAFETY: `handle` is valid and not stored anywhere on error.
            let _ = unsafe { dlclose(handle) };
        }
        result
    }

    #[must_use]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    #[must_use]
    pub fn has_matmul_kernel(&self) -> bool {
        self.tv_hip_matmul_f32.is_some()
    }

    #[must_use]
    pub fn has_rmsnorm_kernel(&self) -> bool {
        self.tv_hip_rmsnorm_f32.is_some()
    }

    pub fn device_count(&self) -> CoreResult<u32> {
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid writable `c_int` pointer.
        check_hip(
            unsafe { (self.hip_get_device_count)(&mut count) },
            0,
            "hipGetDeviceCount failed",
        )?;
        u32::try_from(count).map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "hipGetDeviceCount returned negative device count",
        })
    }

    pub fn set_device(&self, ordinal: u16) -> CoreResult<()> {
        // SAFETY: `ordinal` fits in `c_int`.
        check_hip(
            unsafe { (self.hip_set_device)(c_int::from(ordinal)) },
            ordinal,
            "hipSetDevice failed",
        )
    }

    pub fn device_name(&self, ordinal: u16) -> CoreResult<String> {
        let mut buf = [0_u8; 256];
        // SAFETY: `buf` is a writable 256-byte buffer; NUL termination is enforced below.
        let rc = unsafe {
            (self.hip_device_get_name)(buf.as_mut_ptr().cast::<c_char>(), 256, c_int::from(ordinal))
        };
        check_hip(rc, ordinal, "hipDeviceGetName failed")?;
        buf[255] = 0;
        // SAFETY: `buf` is guaranteed to contain a NUL byte.
        Ok(unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
            .to_string_lossy()
            .into_owned())
    }

    pub fn mem_info(&self, ordinal: u16) -> CoreResult<(usize, usize)> {
        let f = self
            .hip_mem_get_info
            .ok_or(CoreError::Unsupported("hipMemGetInfo not present"))?;
        self.set_device(ordinal)?;
        let (mut free_b, mut total_b) = (0_usize, 0_usize);
        // SAFETY: `free_b` and `total_b` are valid writable pointers.
        check_hip(
            unsafe { f(&mut free_b, &mut total_b) },
            ordinal,
            "hipMemGetInfo failed",
        )?;
        Ok((free_b, total_b))
    }

    pub fn malloc_device(&self, bytes: usize) -> CoreResult<usize> {
        if bytes == 0 {
            return Err(CoreError::InvalidLayout("hipMalloc size must be non-zero"));
        }
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer for `hipMalloc`.
        check_hip(
            unsafe { (self.hip_malloc)(&mut ptr, bytes) },
            0,
            "hipMalloc failed",
        )?;
        Ok(ptr as usize)
    }

    pub fn malloc_host(&self, bytes: usize, flags: u32) -> CoreResult<usize> {
        if bytes == 0 {
            return Err(CoreError::InvalidLayout(
                "hipHostMalloc size must be non-zero",
            ));
        }
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer for `hipHostMalloc`.
        check_hip(
            unsafe { (self.hip_host_malloc)(&mut ptr, bytes, flags as c_uint) },
            0,
            "hipHostMalloc failed",
        )?;
        Ok(ptr as usize)
    }

    pub fn free_device(&self, ptr: usize) -> CoreResult<()> {
        if ptr == 0 {
            return Ok(());
        }
        // SAFETY: `ptr` was returned by `hipMalloc`.
        check_hip(
            unsafe { (self.hip_free)(ptr as *mut c_void) },
            0,
            "hipFree failed",
        )
    }

    pub fn free_host(&self, ptr: usize) -> CoreResult<()> {
        if ptr == 0 {
            return Ok(());
        }
        let free_fn = self.hip_host_free.unwrap_or(self.hip_free);
        // SAFETY: `ptr` was returned by `hipHostMalloc`.
        check_hip(
            unsafe { free_fn(ptr as *mut c_void) },
            0,
            "hipHostFree failed",
        )
    }

    pub fn memcpy_h2d(&self, dst_dev: usize, src: &[u8]) -> CoreResult<()> {
        if dst_dev == 0 {
            return Err(CoreError::InvalidLayout("null HIP dst pointer"));
        }
        // SAFETY: `dst_dev` is a valid HIP allocation of at least `src.len()` bytes.
        let rc = unsafe {
            (self.hip_memcpy)(
                dst_dev as *mut c_void,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        check_hip(rc, 0, "hipMemcpy H2D failed")
    }

    pub fn memcpy_d2h(&self, dst: &mut [u8], src_dev: usize) -> CoreResult<()> {
        if src_dev == 0 {
            return Err(CoreError::InvalidLayout("null HIP src pointer"));
        }
        // SAFETY: `src_dev` is a valid HIP allocation of at least `dst.len()` bytes.
        let rc = unsafe {
            (self.hip_memcpy)(
                dst.as_mut_ptr().cast::<c_void>(),
                src_dev as *const c_void,
                dst.len(),
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        check_hip(rc, 0, "hipMemcpy D2H failed")
    }

    pub fn memcpy_d2d(&self, dst_dev: usize, src_dev: usize, bytes: usize) -> CoreResult<()> {
        if dst_dev == 0 || src_dev == 0 {
            return Err(CoreError::InvalidLayout("null HIP D2D pointer"));
        }
        // SAFETY: `dst_dev` and `src_dev` are valid HIP allocations of at least `bytes`.
        let rc = unsafe {
            (self.hip_memcpy)(
                dst_dev as *mut c_void,
                src_dev as *const c_void,
                bytes,
                HIP_MEMCPY_DEVICE_TO_DEVICE,
            )
        };
        check_hip(rc, 0, "hipMemcpy D2D failed")
    }

    pub fn memset_zero(&self, dst_dev: usize, bytes: usize) -> CoreResult<()> {
        if dst_dev == 0 {
            return Err(CoreError::InvalidLayout("null HIP memset pointer"));
        }
        // SAFETY: `dst_dev` is a valid HIP allocation of at least `bytes`.
        check_hip(
            unsafe { (self.hip_memset)(dst_dev as *mut c_void, 0, bytes) },
            0,
            "hipMemset failed",
        )
    }

    pub fn stream_create(&self) -> CoreResult<usize> {
        let mut stream: *mut c_void = core::ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer for `hipStreamCreate`.
        check_hip(
            unsafe { (self.hip_stream_create)(&mut stream) },
            0,
            "hipStreamCreate failed",
        )?;
        Ok(stream as usize)
    }

    pub fn stream_synchronize(&self, stream: usize) -> CoreResult<()> {
        // SAFETY: `stream` is a valid HIP stream handle or null default stream.
        check_hip(
            unsafe { (self.hip_stream_synchronize)(stream as *mut c_void) },
            0,
            "hipStreamSynchronize failed",
        )
    }

    pub fn stream_destroy(&self, stream: usize) -> CoreResult<()> {
        if stream == 0 {
            return Ok(());
        }
        // SAFETY: `stream` was returned by `hipStreamCreate`.
        check_hip(
            unsafe { (self.hip_stream_destroy)(stream as *mut c_void) },
            0,
            "hipStreamDestroy failed",
        )
    }

    fn alloc_buf(&self, bytes: usize, unified: bool) -> CoreResult<usize> {
        if unified {
            self.malloc_host(bytes, HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT)
        } else {
            self.malloc_device(bytes)
        }
    }

    fn free_buf(&self, ptr: usize, unified: bool) -> CoreResult<()> {
        if unified {
            self.free_host(ptr)
        } else {
            self.free_device(ptr)
        }
    }

    /// Executes full HIP pipeline: alloc -> H2D -> `tv_hip_matmul_f32` -> sync -> D2H -> zeroize -> free.
    #[allow(clippy::too_many_arguments)]
    pub fn run_matmul_f32(
        &self,
        device_ordinal: u16,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        unified_zero_copy: bool,
    ) -> CoreResult<Vec<f32>> {
        let kernel = self
            .tv_hip_matmul_f32
            .ok_or(CoreError::Unsupported("tv_hip_matmul_f32 not exported"))?;
        let m_u32 = u32::try_from(m).map_err(|_| CoreError::InvalidLayout("m exceeds u32"))?;
        let k_u32 = u32::try_from(k).map_err(|_| CoreError::InvalidLayout("k exceeds u32"))?;
        let n_u32 = u32::try_from(n).map_err(|_| CoreError::InvalidLayout("n exceeds u32"))?;
        let out_elems = m
            .checked_mul(n)
            .ok_or(CoreError::InvalidLayout("matmul size overflow"))?;
        let out_bytes = out_elems
            .checked_mul(4)
            .ok_or(CoreError::InvalidLayout("matmul bytes overflow"))?;
        let (a_bytes, b_bytes) = (core::mem::size_of_val(a), core::mem::size_of_val(b));

        self.set_device(device_ordinal)?;
        let stream = self.stream_create()?;
        let dev_a = self.alloc_buf(a_bytes, unified_zero_copy)?;
        let dev_b = self.alloc_buf(b_bytes, unified_zero_copy)?;
        let dev_out = self.alloc_buf(out_bytes, unified_zero_copy)?;

        let run_res = (|| -> CoreResult<Vec<f32>> {
            // SAFETY: `a` and `b` are contiguous `f32` slices viewed as read-only bytes.
            self.memcpy_h2d(dev_a, unsafe {
                core::slice::from_raw_parts(a.as_ptr().cast::<u8>(), a_bytes)
            })?;
            // SAFETY: `b` is a contiguous `f32` slice viewed as read-only bytes.
            self.memcpy_h2d(dev_b, unsafe {
                core::slice::from_raw_parts(b.as_ptr().cast::<u8>(), b_bytes)
            })?;
            // SAFETY: Device buffers match `(m, k)`, `(k, n)`, `(m, n)` `f32` layouts.
            let rc = unsafe {
                kernel(
                    dev_a as *const f32,
                    dev_b as *const f32,
                    dev_out as *mut f32,
                    m_u32,
                    k_u32,
                    n_u32,
                    stream as *mut c_void,
                )
            };
            check_hip(rc, device_ordinal, "tv_hip_matmul_f32 failed")?;
            self.stream_synchronize(stream)?;
            let mut out = vec![0.0_f32; out_elems];
            // SAFETY: `out` is uniquely owned and `out_bytes == out.len() * 4`.
            self.memcpy_d2h(
                unsafe {
                    core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out_bytes)
                },
                dev_out,
            )?;
            Ok(out)
        })();

        let _ = self.memset_zero(dev_a, a_bytes);
        let _ = self.memset_zero(dev_b, b_bytes);
        let _ = self.memset_zero(dev_out, out_bytes);
        let _ = self.free_buf(dev_out, unified_zero_copy);
        let _ = self.free_buf(dev_b, unified_zero_copy);
        let _ = self.free_buf(dev_a, unified_zero_copy);
        let _ = self.stream_destroy(stream);
        run_res
    }

    /// Executes full HIP pipeline: alloc -> H2D -> `tv_hip_rmsnorm_f32` -> sync -> D2H -> zeroize -> free.
    #[allow(clippy::too_many_arguments)]
    pub fn run_rmsnorm_f32(
        &self,
        device_ordinal: u16,
        x: &[f32],
        w: &[f32],
        eps: f32,
        hidden: usize,
        unified_zero_copy: bool,
    ) -> CoreResult<Vec<f32>> {
        let kernel = self
            .tv_hip_rmsnorm_f32
            .ok_or(CoreError::Unsupported("tv_hip_rmsnorm_f32 not exported"))?;
        let rows_u32 = u32::try_from(x.len() / hidden)
            .map_err(|_| CoreError::InvalidLayout("rows exceeds u32"))?;
        let hidden_u32 =
            u32::try_from(hidden).map_err(|_| CoreError::InvalidLayout("hidden exceeds u32"))?;
        let (x_bytes, w_bytes) = (core::mem::size_of_val(x), core::mem::size_of_val(w));

        self.set_device(device_ordinal)?;
        let stream = self.stream_create()?;
        let dev_x = self.alloc_buf(x_bytes, unified_zero_copy)?;
        let dev_w = self.alloc_buf(w_bytes, unified_zero_copy)?;
        let dev_out = self.alloc_buf(x_bytes, unified_zero_copy)?;

        let run_res = (|| -> CoreResult<Vec<f32>> {
            // SAFETY: `x` is a contiguous `f32` slice viewed as read-only bytes.
            self.memcpy_h2d(dev_x, unsafe {
                core::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x_bytes)
            })?;
            // SAFETY: `w` is a contiguous `f32` slice viewed as read-only bytes.
            self.memcpy_h2d(dev_w, unsafe {
                core::slice::from_raw_parts(w.as_ptr().cast::<u8>(), w_bytes)
            })?;
            // SAFETY: Device buffers match `(rows, hidden)` and `(hidden,)` `f32` layouts.
            let rc = unsafe {
                kernel(
                    dev_x as *const f32,
                    dev_w as *const f32,
                    dev_out as *mut f32,
                    rows_u32,
                    hidden_u32,
                    eps,
                    stream as *mut c_void,
                )
            };
            check_hip(rc, device_ordinal, "tv_hip_rmsnorm_f32 failed")?;
            self.stream_synchronize(stream)?;
            let mut out = vec![0.0_f32; x.len()];
            // SAFETY: `out` is uniquely owned and `x_bytes == out.len() * 4`.
            self.memcpy_d2h(
                unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), x_bytes) },
                dev_out,
            )?;
            Ok(out)
        })();

        let _ = self.memset_zero(dev_x, x_bytes);
        let _ = self.memset_zero(dev_w, w_bytes);
        let _ = self.memset_zero(dev_out, x_bytes);
        let _ = self.free_buf(dev_out, unified_zero_copy);
        let _ = self.free_buf(dev_w, unified_zero_copy);
        let _ = self.free_buf(dev_x, unified_zero_copy);
        let _ = self.stream_destroy(stream);
        run_res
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
}
