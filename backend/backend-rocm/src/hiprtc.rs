//! Dynamic `dlopen` / `dlsym` bindings for AMD ROCm runtime compilation (`libhiprtc.so` /
//! `TV_ROCM_HIPRTC_LIB`), compiling self-contained header-free HIP C++ device kernels for target
//! `--gpu-architecture=<gfx*>` ISAs and capturing full compiler diagnostics on failure.

#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_void};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult};

#[cfg(unix)]
use crate::hip_abi::{dlopen_c_path, has_raw_sym, load_opt_sym, load_req_sym};

// --- Verified `<hip/hiprtc.h>` `hiprtcResult` constants ---
pub const HIPRTC_SUCCESS: c_int = 0;
pub const HIPRTC_ERROR_OUT_OF_MEMORY: c_int = 1;
pub const HIPRTC_ERROR_PROGRAM_CREATION_FAILURE: c_int = 2;
pub const HIPRTC_ERROR_INVALID_INPUT: c_int = 3;
pub const HIPRTC_ERROR_INVALID_PROGRAM: c_int = 4;
pub const HIPRTC_ERROR_INVALID_OPTION: c_int = 5;
pub const HIPRTC_ERROR_COMPILATION: c_int = 6;
pub const HIPRTC_ERROR_BUILTIN_OPERATION_FAILURE: c_int = 7;
pub const HIPRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION: c_int = 8;
pub const HIPRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION: c_int = 9;
pub const HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID: c_int = 10;
pub const HIPRTC_ERROR_INTERNAL_ERROR: c_int = 11;

#[cfg(unix)]
type HiprtcVersionFn = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;
#[cfg(unix)]
type HiprtcGetErrorStringFn = unsafe extern "C" fn(c_int) -> *const c_char;
#[cfg(unix)]
type HiprtcCreateProgramFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
#[cfg(unix)]
type HiprtcCompileProgramFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
#[cfg(unix)]
type HiprtcGetSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
#[cfg(unix)]
type HiprtcGetBufFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
#[cfg(unix)]
type HiprtcDestroyProgramFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

#[cfg(unix)]
unsafe extern "C" {
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Returns candidate search paths for `libhiprtc.so` in priority order.
/// When `TV_ROCM_HIPRTC_LIB` is set to a non-empty string, returns ONLY that explicit path.
#[must_use]
pub fn candidate_hiprtc_library_paths() -> (Vec<PathBuf>, bool) {
    if let Ok(env_path) = std::env::var("TV_ROCM_HIPRTC_LIB") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            return (vec![PathBuf::from(trimmed)], true);
        }
    }
    let mut cands = Vec::with_capacity(18);
    // Allow hermetic single-library C11 mock overrides via `TV_ROCM_HIP_LIB` when it exports hiprtc.
    if let Ok(hip_env) = std::env::var("TV_ROCM_HIP_LIB") {
        let trimmed = hip_env.trim();
        if !trimmed.is_empty() {
            cands.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(rocm_path) = std::env::var("ROCM_PATH") {
        let trimmed = rocm_path.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            cands.push(PathBuf::from(format!("{trimmed}/lib/libhiprtc.so.7")));
            cands.push(PathBuf::from(format!("{trimmed}/lib/libhiprtc.so.6")));
            cands.push(PathBuf::from(format!("{trimmed}/lib/libhiprtc.so")));
        }
    }
    for std_path in [
        "/opt/rocm/lib/libhiprtc.so.7",
        "/opt/rocm/lib/libhiprtc.so.6",
        "/opt/rocm/lib/libhiprtc.so",
        "/opt/rocm/hip/lib/libhiprtc.so",
        "/usr/lib/x86_64-linux-gnu/libhiprtc.so.7",
        "/usr/lib/x86_64-linux-gnu/libhiprtc.so.6",
        "/usr/lib/x86_64-linux-gnu/libhiprtc.so",
        "/usr/lib64/libhiprtc.so.7",
        "/usr/lib64/libhiprtc.so.6",
        "/usr/lib64/libhiprtc.so",
        "/usr/lib/libhiprtc.so",
        "libhiprtc.so.7",
        "libhiprtc.so.6",
        "libhiprtc.so",
        "libhiprtc.dylib",
    ] {
        cands.push(PathBuf::from(std_path));
    }
    (cands, false)
}

/// Compiled device code object returned by [`DynamicHipRtc::compile_hip_source`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipRtcCompiledObject {
    pub code_bytes: Vec<u8>,
    pub compile_log: String,
    pub compile_flags: Vec<String>,
    pub hiprtc_version: (i32, i32),
    pub is_mock: bool,
}

/// Dynamically loaded AMD ROCm HIPRTC compiler (`libhiprtc.so`).
#[cfg(unix)]
pub struct DynamicHipRtc {
    lib_handle: *mut c_void,
    loaded_path: String,
    is_mock: bool,
    hiprtc_version: Option<HiprtcVersionFn>,
    hiprtc_get_error_string: Option<HiprtcGetErrorStringFn>,
    hiprtc_create_program: HiprtcCreateProgramFn,
    hiprtc_compile_program: HiprtcCompileProgramFn,
    hiprtc_get_program_log_size: HiprtcGetSizeFn,
    hiprtc_get_program_log: HiprtcGetBufFn,
    hiprtc_get_code_size: HiprtcGetSizeFn,
    hiprtc_get_code: HiprtcGetBufFn,
    hiprtc_destroy_program: HiprtcDestroyProgramFn,
}

// SAFETY: Loaded C function pointers and immutable `dlopen` handle are thread-safe to invoke.
#[cfg(unix)]
unsafe impl Send for DynamicHipRtc {}
// SAFETY: HIPRTC entry points are thread-safe to share across threads.
#[cfg(unix)]
unsafe impl Sync for DynamicHipRtc {}

#[cfg(unix)]
impl core::fmt::Debug for DynamicHipRtc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicHipRtc")
            .field("loaded_path", &self.loaded_path)
            .field("is_mock", &self.is_mock)
            .field("version", &self.version())
            .finish()
    }
}

#[cfg(unix)]
impl Drop for DynamicHipRtc {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            // SAFETY: `self.lib_handle` was returned by `dlopen` and is closed once on drop.
            let _ = unsafe { dlclose(self.lib_handle) };
            self.lib_handle = core::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
struct HiprtcProgramGuard<'a> {
    rtc: &'a DynamicHipRtc,
    prog: *mut c_void,
}

#[cfg(unix)]
impl Drop for HiprtcProgramGuard<'_> {
    fn drop(&mut self) {
        if !self.prog.is_null() {
            let mut p = self.prog;
            self.prog = core::ptr::null_mut();
            // SAFETY: `hiprtcDestroyProgram` takes `hiprtcProgram*` (`*mut *mut c_void`).
            let _ = unsafe { (self.rtc.hiprtc_destroy_program)(&raw mut p) };
        }
    }
}

#[cfg(unix)]
impl DynamicHipRtc {
    /// Opens `TV_ROCM_HIPRTC_LIB` (failing closed if set and invalid) or searches standard ROCm paths.
    pub fn open_system_or_env() -> CoreResult<Self> {
        let (cands, explicit) = candidate_hiprtc_library_paths();
        if explicit {
            let only = cands
                .first()
                .ok_or(CoreError::Config("empty TV_ROCM_HIPRTC_LIB override"))?;
            return Self::open_path(only);
        }
        for cand in &cands {
            if let Ok(rtc) = Self::open_path(cand) {
                return Ok(rtc);
            }
        }
        Err(CoreError::Unsupported(
            "AMD ROCm HIPRTC runtime compiler library (libhiprtc) not found",
        ))
    }

    /// Dynamically loads a specific `libhiprtc` shared library via `dlopen`.
    pub fn open_path(path: &Path) -> CoreResult<Self> {
        let path_str = path
            .to_str()
            .ok_or(CoreError::InvalidLayout("non-UTF-8 HIPRTC path"))?;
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
                    hiprtc_version: load_opt_sym(handle, b"hiprtcVersion\0"),
                    hiprtc_get_error_string: load_opt_sym(handle, b"hiprtcGetErrorString\0"),
                    hiprtc_create_program: load_req_sym(handle, b"hiprtcCreateProgram\0")?,
                    hiprtc_compile_program: load_req_sym(handle, b"hiprtcCompileProgram\0")?,
                    hiprtc_get_program_log_size: load_req_sym(
                        handle,
                        b"hiprtcGetProgramLogSize\0",
                    )?,
                    hiprtc_get_program_log: load_req_sym(handle, b"hiprtcGetProgramLog\0")?,
                    hiprtc_get_code_size: load_req_sym(handle, b"hiprtcGetCodeSize\0")?,
                    hiprtc_get_code: load_req_sym(handle, b"hiprtcGetCode\0")?,
                    hiprtc_destroy_program: load_req_sym(handle, b"hiprtcDestroyProgram\0")?,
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
    pub const fn is_mock_hiprtc(&self) -> bool {
        self.is_mock
    }

    #[must_use]
    pub fn version(&self) -> (i32, i32) {
        if let Some(f) = self.hiprtc_version {
            let (mut major, mut minor) = (0_i32, 0_i32);
            // SAFETY: `major` and `minor` are valid writable `c_int` pointers.
            if unsafe { f(&raw mut major, &raw mut minor) } == HIPRTC_SUCCESS {
                return (major, minor);
            }
        }
        (0, 0)
    }

    #[must_use]
    pub fn error_string(&self, rc: c_int) -> String {
        if let Some(f) = self.hiprtc_get_error_string {
            // SAFETY: `hiprtcGetErrorString` returns static `const char*`.
            let ptr = unsafe { f(rc) };
            if !ptr.is_null() {
                // SAFETY: Non-null pointer is NUL-terminated.
                return unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        match rc {
            HIPRTC_SUCCESS => "HIPRTC_SUCCESS",
            HIPRTC_ERROR_OUT_OF_MEMORY => "HIPRTC_ERROR_OUT_OF_MEMORY",
            HIPRTC_ERROR_PROGRAM_CREATION_FAILURE => "HIPRTC_ERROR_PROGRAM_CREATION_FAILURE",
            HIPRTC_ERROR_INVALID_INPUT => "HIPRTC_ERROR_INVALID_INPUT",
            HIPRTC_ERROR_INVALID_PROGRAM => "HIPRTC_ERROR_INVALID_PROGRAM",
            HIPRTC_ERROR_INVALID_OPTION => "HIPRTC_ERROR_INVALID_OPTION",
            HIPRTC_ERROR_COMPILATION => "HIPRTC_ERROR_COMPILATION",
            _ => "HIPRTC_ERROR_INTERNAL",
        }
        .to_string()
    }

    fn read_program_log(&self, prog: *mut c_void) -> String {
        let mut log_size: usize = 0;
        // SAFETY: `prog` is a valid `hiprtcProgram` and `log_size` is writable.
        if unsafe { (self.hiprtc_get_program_log_size)(prog, &raw mut log_size) } != HIPRTC_SUCCESS
            || log_size == 0
        {
            return String::new();
        }
        let mut buf = vec![0_u8; log_size.saturating_add(1)];
        // SAFETY: `buf` has capacity `>= log_size`.
        if unsafe { (self.hiprtc_get_program_log)(prog, buf.as_mut_ptr().cast::<c_char>()) }
            != HIPRTC_SUCCESS
        {
            return String::new();
        }
        if let Some(nul_pos) = buf.iter().position(|&b| b == 0) {
            buf.truncate(nul_pos);
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    }

    /// Compiles a self-contained header-free HIP C++ kernel source string for `arch_tag`
    /// (`--gpu-architecture=<arch_tag>`), capturing compiler logs on failure.
    pub fn compile_hip_source(
        &self,
        source: &str,
        program_name: &str,
        arch_tag: &str,
        extra_flags: &[&str],
    ) -> CoreResult<HipRtcCompiledObject> {
        if source.trim().is_empty() || program_name.trim().is_empty() {
            return Err(CoreError::InvalidLayout(
                "HIPRTC source and program_name must be non-empty",
            ));
        }
        let clean_arch = arch_tag.trim();
        if !clean_arch.starts_with("gfx") || clean_arch.len() < 6 {
            return Err(CoreError::Config(
                "HIPRTC target architecture must be a valid `gfx*` ISA tag",
            ));
        }

        let c_src = CString::new(source)
            .map_err(|_| CoreError::InvalidLayout("HIPRTC kernel source contains NUL byte"))?;
        let c_name = CString::new(program_name)
            .map_err(|_| CoreError::InvalidLayout("HIPRTC program_name contains NUL byte"))?;

        let mut flags_str = Vec::with_capacity(extra_flags.len() + 2);
        flags_str.push(format!("--gpu-architecture={clean_arch}"));
        for &ef in extra_flags {
            let t = ef.trim();
            if !t.is_empty() {
                flags_str.push(t.to_string());
            }
        }
        let mut c_flags = Vec::with_capacity(flags_str.len());
        for f in &flags_str {
            c_flags.push(
                CString::new(f.as_str())
                    .map_err(|_| CoreError::InvalidLayout("HIPRTC compile flag contains NUL"))?,
            );
        }
        let flag_ptrs: Vec<*const c_char> = c_flags.iter().map(|s| s.as_ptr()).collect();
        let num_opts = c_int::try_from(flag_ptrs.len())
            .map_err(|_| CoreError::InvalidLayout("HIPRTC option count overflow"))?;

        let mut prog: *mut c_void = core::ptr::null_mut();
        // SAFETY: `c_src` and `c_name` are NUL-terminated; `numHeaders == 0` with null header arrays.
        let rc_create = unsafe {
            (self.hiprtc_create_program)(
                &raw mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                core::ptr::null(),
                core::ptr::null(),
            )
        };
        if rc_create != HIPRTC_SUCCESS || prog.is_null() {
            return Err(CoreError::IoError(format!(
                "hiprtcCreateProgram failed for `{program_name}` (rc={rc_create}, err=`{}`)",
                self.error_string(rc_create)
            )));
        }
        let _guard = HiprtcProgramGuard { rtc: self, prog };

        // SAFETY: `prog` is valid and `flag_ptrs` holds `num_opts` NUL-terminated C strings.
        let rc_compile =
            unsafe { (self.hiprtc_compile_program)(prog, num_opts, flag_ptrs.as_ptr()) };
        let compile_log = self.read_program_log(prog);
        if rc_compile != HIPRTC_SUCCESS {
            return Err(CoreError::IoError(format!(
                "hiprtcCompileProgram failed for `{program_name}` on `{clean_arch}` (rc={rc_compile}, err=`{}`): {compile_log}",
                self.error_string(rc_compile)
            )));
        }

        let mut code_size: usize = 0;
        // SAFETY: `prog` compiled cleanly and `code_size` is writable.
        let rc_sz = unsafe { (self.hiprtc_get_code_size)(prog, &raw mut code_size) };
        if rc_sz != HIPRTC_SUCCESS || code_size == 0 {
            return Err(CoreError::IoError(format!(
                "hiprtcGetCodeSize failed for `{program_name}` (rc={rc_sz}, size={code_size})"
            )));
        }
        let mut code_bytes = vec![0_u8; code_size];
        // SAFETY: `code_bytes` has length `code_size`.
        let rc_code =
            unsafe { (self.hiprtc_get_code)(prog, code_bytes.as_mut_ptr().cast::<c_char>()) };
        if rc_code != HIPRTC_SUCCESS {
            return Err(CoreError::IoError(format!(
                "hiprtcGetCode failed for `{program_name}` (rc={rc_code}, err=`{}`)",
                self.error_string(rc_code)
            )));
        }

        Ok(HipRtcCompiledObject {
            code_bytes,
            compile_log,
            compile_flags: flags_str,
            hiprtc_version: self.version(),
            is_mock: self.is_mock,
        })
    }
}

#[cfg(not(unix))]
#[derive(Debug)]
pub struct DynamicHipRtc;

#[cfg(not(unix))]
impl DynamicHipRtc {
    pub fn open_system_or_env() -> CoreResult<Self> {
        Err(CoreError::Unsupported(
            "dynamic HIPRTC dlopen is only supported on Unix targets",
        ))
    }

    pub fn open_path(_path: &Path) -> CoreResult<Self> {
        Err(CoreError::Unsupported(
            "dynamic HIPRTC dlopen is only supported on Unix targets",
        ))
    }

    #[must_use]
    pub const fn is_mock_hiprtc(&self) -> bool {
        false
    }
}
