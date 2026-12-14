//! Zero-SDK runtime CUDA C++ -> PTX compiler backed by dynamic `libnvrtc.so` (`dlopen`),
//! with automatic `nvcc --ptx` fallback and content-addressed on-disk PTX caching.

#![allow(unsafe_code)]

use core::ffi::{c_char, c_int};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;

use libloading::Library;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

use crate::SmVersion;

const NVRTC_SUCCESS: c_int = 0;

type NvrtcProgram = *mut core::ffi::c_void;
type NvrtcCreateProgramFn = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type NvrtcCompileProgramFn =
    unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int;
type NvrtcGetPtxSizeFn = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int;
type NvrtcGetPtxFn = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int;
type NvrtcGetProgramLogSizeFn = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int;
type NvrtcGetProgramLogFn = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int;
type NvrtcDestroyProgramFn = unsafe extern "C" fn(*mut NvrtcProgram) -> c_int;

/// Compiled NUL-terminated PTX output returned by [`compile_cuda_source_to_ptx`].
#[derive(Clone, Debug)]
pub struct CompiledPtxModule {
    pub ptx_nul: Vec<u8>,
    pub compiler_used: String,
    pub cache_hit: bool,
}

/// Dynamically loaded NVIDIA NVRTC library (`libnvrtc.so` / `nvrtc64_*.dll`).
pub struct DynamicNvrtc {
    _lib: Library,
    loaded_path: String,
    create_program: NvrtcCreateProgramFn,
    compile_program: NvrtcCompileProgramFn,
    get_ptx_size: NvrtcGetPtxSizeFn,
    get_ptx: NvrtcGetPtxFn,
    get_log_size: NvrtcGetProgramLogSizeFn,
    get_log: NvrtcGetProgramLogFn,
    destroy_program: NvrtcDestroyProgramFn,
}

unsafe fn load_nvrtc_sym<T: Copy>(lib: &Library, name: &[u8]) -> CoreResult<T> {
    // SAFETY: Caller supplies NUL-terminated NVRTC C ABI symbols matching `T`.
    let sym = unsafe { lib.get::<T>(name) }
        .map_err(|_| CoreError::Unsupported("missing required NVRTC symbol"))?;
    Ok(*sym)
}

impl DynamicNvrtc {
    /// Probes `TV_NVRTC_LIB` and standard Linux/Windows NVRTC library locations.
    pub fn open_system_or_env() -> CoreResult<Self> {
        if let Ok(custom) = std::env::var("TV_NVRTC_LIB") {
            if !custom.trim().is_empty() {
                return Self::open_from_path(Path::new(&custom));
            }
        }
        let candidates = [
            "libnvrtc.so",
            "libnvrtc.so.12",
            "libnvrtc.so.12.0",
            "libnvrtc.so.11.2",
            "/usr/local/cuda/lib64/libnvrtc.so",
            "/usr/local/cuda/lib64/libnvrtc.so.12",
            "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
            "/usr/lib/x86_64-linux-gnu/libnvrtc.so.12",
            "nvrtc64_120_0.dll",
        ];
        for cand in candidates {
            if let Ok(nvrtc) = Self::open_from_path(Path::new(cand)) {
                return Ok(nvrtc);
            }
        }
        Err(CoreError::Unsupported(
            "libnvrtc.so not available on this host",
        ))
    }

    pub fn open_from_path(path: &Path) -> CoreResult<Self> {
        // SAFETY: Dynamic `dlopen` of standard NVIDIA NVRTC library.
        let lib = unsafe { Library::new(path) }
            .map_err(|_| CoreError::Unsupported("unable to dlopen libnvrtc"))?;
        // SAFETY: Function pointer types match `nvrtc.h` stable C ABI.
        unsafe {
            Ok(Self {
                loaded_path: path.display().to_string(),
                create_program: load_nvrtc_sym(&lib, b"nvrtcCreateProgram\0")?,
                compile_program: load_nvrtc_sym(&lib, b"nvrtcCompileProgram\0")?,
                get_ptx_size: load_nvrtc_sym(&lib, b"nvrtcGetPTXSize\0")?,
                get_ptx: load_nvrtc_sym(&lib, b"nvrtcGetPTX\0")?,
                get_log_size: load_nvrtc_sym(&lib, b"nvrtcGetProgramLogSize\0")?,
                get_log: load_nvrtc_sym(&lib, b"nvrtcGetProgramLog\0")?,
                destroy_program: load_nvrtc_sym(&lib, b"nvrtcDestroyProgram\0")?,
                _lib: lib,
            })
        }
    }

    #[must_use]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    /// Compiles CUDA C++ source text into a NUL-terminated PTX byte buffer targeting `sm`.
    pub fn compile_to_ptx(&self, cuda_src: &str, name: &str, sm: SmVersion) -> CoreResult<Vec<u8>> {
        let c_src = CString::new(cuda_src)
            .map_err(|_| CoreError::InvalidLayout("CUDA source contains interior NUL"))?;
        let c_name = CString::new(name)
            .map_err(|_| CoreError::InvalidLayout("program name contains interior NUL"))?;

        let mut prog: NvrtcProgram = core::ptr::null_mut();
        // SAFETY: Valid NUL-terminated source and name strings.
        let rc_create = unsafe {
            (self.create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                core::ptr::null(),
                core::ptr::null(),
            )
        };
        if rc_create != NVRTC_SUCCESS || prog.is_null() {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "nvrtcCreateProgram failed",
            });
        }

        let arch_opt = format!("--gpu-architecture={}", sm.compute_arch_flag());
        let mut opt_strings = vec![arch_opt, "--use_fast_math".to_string()];
        if Path::new("/usr/local/cuda/include").exists() {
            opt_strings.push("-I/usr/local/cuda/include".to_string());
        }
        let c_opts: Vec<CString> = opt_strings
            .iter()
            .filter_map(|s| CString::new(s.as_str()).ok())
            .collect();
        let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

        // SAFETY: `prog` is live and `opt_ptrs` points to valid NUL-terminated strings.
        let rc_compile =
            unsafe { (self.compile_program)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr()) };
        if rc_compile != NVRTC_SUCCESS {
            let log = self.read_program_log(prog);
            // SAFETY: Releases program handle on compile failure.
            unsafe {
                let _ = (self.destroy_program)(&mut prog);
            }
            return Err(CoreError::IoError(format!(
                "NVRTC compilation failed for `{name}` ({}): {log}",
                sm.compute_arch_flag()
            )));
        }

        let mut ptx_size: usize = 0;
        // SAFETY: Queries required PTX buffer byte length including trailing NUL.
        let rc_sz = unsafe { (self.get_ptx_size)(prog, &mut ptx_size) };
        if rc_sz != NVRTC_SUCCESS || ptx_size == 0 {
            unsafe {
                let _ = (self.destroy_program)(&mut prog);
            }
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "nvrtcGetPTXSize failed",
            });
        }

        let mut buf = vec![0_u8; ptx_size];
        // SAFETY: Writes `ptx_size` bytes into `buf`.
        let rc_ptx = unsafe { (self.get_ptx)(prog, buf.as_mut_ptr().cast()) };
        unsafe {
            let _ = (self.destroy_program)(&mut prog);
        }
        if rc_ptx != NVRTC_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "nvrtcGetPTX failed",
            });
        }
        if !buf.ends_with(b"\0") {
            buf.push(0);
        }
        Ok(buf)
    }

    fn read_program_log(&self, prog: NvrtcProgram) -> String {
        let mut sz: usize = 0;
        // SAFETY: Queries compiler diagnostic log size.
        if unsafe { (self.get_log_size)(prog, &mut sz) } != NVRTC_SUCCESS || sz == 0 {
            return String::new();
        }
        let mut buf = vec![0_u8; sz];
        // SAFETY: Reads compiler log into `buf`.
        if unsafe { (self.get_log)(prog, buf.as_mut_ptr().cast()) } != NVRTC_SUCCESS {
            return String::new();
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).trim().to_string()
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn ptx_cache_path(name: &str, cuda_src: &str, sm: SmVersion) -> Option<PathBuf> {
    let base = if let Ok(custom) = std::env::var("TV_CUDA_CACHE_DIR") {
        if !custom.trim().is_empty() {
            PathBuf::from(custom)
        } else {
            return None;
        }
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".cache/tensvode/cuda-ptx")
    } else {
        std::env::temp_dir().join("tensvode-cuda-ptx")
    };
    let h1 = fnv1a_64(cuda_src.as_bytes());
    let h2 = fnv1a_64(name.as_bytes());
    let fname = format!(
        "{}_{}_{:016x}_{:016x}_{}.ptx",
        name.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
        sm.sm_arch_tag(),
        h1,
        h2,
        cuda_src.len()
    );
    Some(base.join(fname))
}

fn compile_with_nvcc_fallback(cuda_src: &str, name: &str, sm: SmVersion) -> CoreResult<Vec<u8>> {
    let nvcc_bin = std::env::var("TV_NVCC_BIN").unwrap_or_else(|_| {
        if Path::new("/usr/local/cuda/bin/nvcc").exists() {
            "/usr/local/cuda/bin/nvcc".to_string()
        } else {
            "nvcc".to_string()
        }
    });
    let tmp_dir = std::env::temp_dir().join(format!("tv_nvcc_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)
        .map_err(|e| CoreError::IoError(format!("failed to create nvcc tmp dir: {e}")))?;
    let cu_path = tmp_dir.join(format!("{name}.cu"));
    let ptx_path = tmp_dir.join(format!("{name}.ptx"));
    std::fs::write(&cu_path, cuda_src)
        .map_err(|e| CoreError::IoError(format!("failed to write tmp CUDA source: {e}")))?;

    let out = Command::new(&nvcc_bin)
        .args([
            "--ptx",
            "-O3",
            "--use_fast_math",
            "-arch",
            &sm.compute_arch_flag(),
            "-o",
        ])
        .arg(&ptx_path)
        .arg(&cu_path)
        .output()
        .map_err(|e| {
            CoreError::Unsupported(if e.kind() == std::io::ErrorKind::NotFound {
                "neither libnvrtc.so nor nvcc is available on this host"
            } else {
                "failed to spawn nvcc fallback"
            })
        })?;
    let _ = std::fs::remove_file(&cu_path);
    if !out.status.success() {
        let _ = std::fs::remove_file(&ptx_path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(CoreError::IoError(format!(
            "nvcc --ptx compilation failed ({}): {}",
            sm.compute_arch_flag(),
            stderr.trim()
        )));
    }
    let mut bytes = std::fs::read(&ptx_path)
        .map_err(|e| CoreError::IoError(format!("failed to read nvcc PTX output: {e}")))?;
    let _ = std::fs::remove_file(&ptx_path);
    if !bytes.ends_with(b"\0") {
        bytes.push(0);
    }
    Ok(bytes)
}

/// Compiles CUDA C++ source to NUL-terminated PTX targeting `sm`, checking the on-disk cache first,
/// then trying dynamic `libnvrtc.so`, then falling back to `nvcc --ptx`.
pub fn compile_cuda_source_to_ptx(
    cuda_src: &str,
    name: &str,
    sm: SmVersion,
) -> CoreResult<CompiledPtxModule> {
    let cache = ptx_cache_path(name, cuda_src, sm);
    if let Some(ref path) = cache {
        if let Ok(mut cached) = std::fs::read(path) {
            if cached.len() > 32 && cached.windows(8).any(|w| w == b".version") {
                if !cached.ends_with(b"\0") {
                    cached.push(0);
                }
                return Ok(CompiledPtxModule {
                    ptx_nul: cached,
                    compiler_used: "disk-ptx-cache".to_string(),
                    cache_hit: true,
                });
            }
        }
    }

    let (ptx_nul, compiler_used) = match DynamicNvrtc::open_system_or_env() {
        Ok(nvrtc) => match nvrtc.compile_to_ptx(cuda_src, name, sm) {
            Ok(ptx) => (ptx, format!("nvrtc({})", nvrtc.loaded_path())),
            Err(nvrtc_err) => match compile_with_nvcc_fallback(cuda_src, name, sm) {
                Ok(ptx) => (ptx, "nvcc-fallback".to_string()),
                Err(_) => return Err(nvrtc_err),
            },
        },
        Err(_) => (
            compile_with_nvcc_fallback(cuda_src, name, sm)?,
            "nvcc-fallback".to_string(),
        ),
    };

    if let Some(ref path) = cache {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, &ptx_nul).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    Ok(CompiledPtxModule {
        ptx_nul,
        compiler_used,
        cache_hit: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_cache_key_distinguishes_sm_and_source() {
        let p70 = ptx_cache_path(
            "resident",
            "extern \"C\" __global__ void k() {}",
            SmVersion::VOLTA_SM70,
        );
        let p80 = ptx_cache_path(
            "resident",
            "extern \"C\" __global__ void k() {}",
            SmVersion::AMPERE_SM80,
        );
        let p70_b = ptx_cache_path(
            "resident",
            "extern \"C\" __global__ void k2() {}",
            SmVersion::VOLTA_SM70,
        );
        assert_ne!(p70, p80);
        assert_ne!(p70, p70_b);
    }
}
