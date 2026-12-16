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

/// Builds the ordered NVRTC `--gpu-architecture` fallback ladder for `sm`.
///
/// Always begins with `sm.compute_arch_flag()` (clamped so it never goes below `compute_70`).
/// When `sm.sm_code() >= 100` (Blackwell SM100/SM103/SM120/SM121), appends a safe descending
/// forward-compatibility ladder (`compute_120 -> compute_103 -> compute_100 -> compute_90 ->
/// compute_89 -> compute_80`), skipping duplicates and targets `>= sm.sm_code()`, so older
/// CUDA 12.x NVRTC libraries can emit forward-compatible PTX for newer Blackwell GPUs.
#[must_use]
pub fn nvrtc_arch_fallback_ladder(sm: SmVersion) -> Vec<String> {
    let sm_code = sm.sm_code();
    if sm_code < 70 {
        return vec![SmVersion::VOLTA_SM70.compute_arch_flag()];
    }
    let mut ladder = vec![sm.compute_arch_flag()];
    if sm_code >= 100 {
        const FALLBACKS: [SmVersion; 6] = [
            SmVersion::BLACKWELL_SM120,
            SmVersion::BLACKWELL_SM103,
            SmVersion::BLACKWELL_SM100,
            SmVersion::HOPPER_SM90,
            SmVersion::ADA_SM89,
            SmVersion::AMPERE_SM80,
        ];
        for cand in FALLBACKS {
            let c_code = cand.sm_code();
            if c_code < sm_code && c_code >= 70 {
                let tag = cand.compute_arch_flag();
                if !ladder.contains(&tag) {
                    ladder.push(tag);
                }
            }
        }
    }
    ladder
}

fn push_unique_existing(path: PathBuf, out: &mut Vec<PathBuf>) {
    if path.exists() && !out.contains(&path) {
        out.push(path);
    }
}

pub(crate) fn scan_dir_for_libs(dir: &Path, lib_names: &[&str], out: &mut Vec<PathBuf>) {
    for &name in lib_names {
        push_unique_existing(dir.join(name), out);
    }
}

pub(crate) fn scan_versioned_cuda_lib_dirs(
    base_dir: &Path,
    major_prefix: &str,
    lib_names: &[&str],
    out: &mut Vec<PathBuf>,
) {
    let entries = match std::fs::read_dir(base_dir) {
        Ok(rd) => rd,
        Err(_) => return,
    };
    let mut matched: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let name_str = fname.to_string_lossy();
        if name_str.starts_with(major_prefix) {
            matched.push((name_str.into_owned(), entry.path()));
        }
    }
    // Descending sort prefers newer minor toolkits (e.g. cuda-13.1 before cuda-13.0).
    matched.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, dir) in matched {
        scan_dir_for_libs(&dir.join("lib64"), lib_names, out);
    }
}

pub(crate) fn scan_python_nvidia_lib_root(
    lib_root: &Path,
    nvidia_pkg: &str,
    lib_names: &[&str],
    out: &mut Vec<PathBuf>,
) {
    let entries = match std::fs::read_dir(lib_root) {
        Ok(rd) => rd,
        Err(_) => return,
    };
    let mut py_dirs: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let name_str = fname.to_string_lossy();
        if name_str.starts_with("python3.") {
            py_dirs.push((name_str.into_owned(), entry.path()));
        }
    }
    py_dirs.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, py_dir) in py_dirs {
        for pkg_dir in ["dist-packages", "site-packages"] {
            let target = py_dir
                .join(pkg_dir)
                .join("nvidia")
                .join(nvidia_pkg)
                .join("lib");
            scan_dir_for_libs(&target, lib_names, out);
        }
    }
}

pub(crate) fn scan_env_and_python_cuda_libs(
    nvidia_pkg: &str,
    lib_names: &[&str],
    out: &mut Vec<PathBuf>,
) {
    if let Ok(ld_paths) = std::env::var("LD_LIBRARY_PATH") {
        for raw_dir in ld_paths.split(':') {
            let trimmed = raw_dir.trim();
            if !trimmed.is_empty() {
                scan_dir_for_libs(Path::new(trimmed), lib_names, out);
            }
        }
    }
    for env_var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(prefix) = std::env::var(env_var) {
            let trimmed = prefix.trim();
            if !trimmed.is_empty() {
                let lib_dir = Path::new(trimmed).join("lib");
                scan_dir_for_libs(&lib_dir, lib_names, out);
                scan_python_nvidia_lib_root(&lib_dir, nvidia_pkg, lib_names, out);
            }
        }
    }
    for root in [
        "/usr/local/lib",
        "/opt/conda/lib",
        "/usr/lib",
        "/opt/venv/lib",
    ] {
        scan_python_nvidia_lib_root(Path::new(root), nvidia_pkg, lib_names, out);
    }
    for env_parent in ["/venv", "/opt/conda/envs"] {
        if let Ok(entries) = std::fs::read_dir(env_parent) {
            let mut env_dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            env_dirs.sort();
            for env_dir in env_dirs {
                let lib_dir = env_dir.join("lib");
                scan_dir_for_libs(&lib_dir, lib_names, out);
                scan_python_nvidia_lib_root(&lib_dir, nvidia_pkg, lib_names, out);
            }
        }
    }
}

fn collect_nvrtc_candidates() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let nvrtc_names = [
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "libnvrtc.so",
        "libnvrtc.so.11.2",
    ];
    if let Ok(cuda_dir) = std::env::var("TV_CUDA_LIB_DIR") {
        let trimmed = cuda_dir.trim();
        if !trimmed.is_empty() {
            scan_dir_for_libs(Path::new(trimmed), &nvrtc_names, &mut candidates);
        }
    }
    // CUDA 13 probe entries MUST precede older CUDA 12 / 11 entries.
    for cand in [
        "libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so.13",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so.13",
    ] {
        candidates.push(PathBuf::from(cand));
    }
    scan_versioned_cuda_lib_dirs(
        Path::new("/usr/local"),
        "cuda-13",
        &["libnvrtc.so.13", "libnvrtc.so"],
        &mut candidates,
    );
    for cand in [
        "libnvrtc.so.12",
        "libnvrtc.so",
        "libnvrtc.so.12.0",
        "libnvrtc.so.11.2",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so.12",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so.12",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    ] {
        candidates.push(PathBuf::from(cand));
    }
    scan_versioned_cuda_lib_dirs(
        Path::new("/usr/local"),
        "cuda-12",
        &["libnvrtc.so.12", "libnvrtc.so"],
        &mut candidates,
    );
    scan_env_and_python_cuda_libs(
        "cuda_nvrtc",
        &["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"],
        &mut candidates,
    );
    for dll in ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"] {
        candidates.push(PathBuf::from(dll));
    }
    candidates
}

impl DynamicNvrtc {
    /// Probes `TV_NVRTC_LIB`, `TV_CUDA_LIB_DIR`, standard CUDA 13/12/11 paths, `LD_LIBRARY_PATH`,
    /// `/usr/local/cuda-13*/lib64`, and Python `nvidia/cuda_nvrtc/lib` locations.
    pub fn open_system_or_env() -> CoreResult<Self> {
        if let Ok(custom) = std::env::var("TV_NVRTC_LIB") {
            if !custom.trim().is_empty() {
                return Self::open_from_path(Path::new(&custom));
            }
        }
        for cand in collect_nvrtc_candidates() {
            if let Ok(nvrtc) = Self::open_from_path(&cand) {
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
    /// For Blackwell targets (`sm.sm_code() >= 100`), automatically retries through
    /// [`nvrtc_arch_fallback_ladder`] if an older host NVRTC rejects the native arch flag.
    pub fn compile_to_ptx(&self, cuda_src: &str, name: &str, sm: SmVersion) -> CoreResult<Vec<u8>> {
        let c_src = CString::new(cuda_src)
            .map_err(|_| CoreError::InvalidLayout("CUDA source contains interior NUL"))?;
        let c_name = CString::new(name)
            .map_err(|_| CoreError::InvalidLayout("program name contains interior NUL"))?;

        let ladder = nvrtc_arch_fallback_ladder(sm);
        let mut first_err: Option<CoreError> = None;
        for compute_arch in &ladder {
            match self.compile_to_ptx_for_arch(&c_src, &c_name, name, compute_arch) {
                Ok(ptx) => return Ok(ptx),
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        Err(first_err.unwrap_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "nvrtcCompileProgram failed across fallback ladder",
        }))
    }

    fn compile_to_ptx_for_arch(
        &self,
        c_src: &CString,
        c_name: &CString,
        name: &str,
        compute_arch: &str,
    ) -> CoreResult<Vec<u8>> {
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

        let arch_opt = format!("--gpu-architecture={compute_arch}");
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
                "NVRTC compilation failed for `{name}` ({compute_arch}): {log}"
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

    let ladder = nvrtc_arch_fallback_ladder(sm);
    let mut first_err: Option<CoreError> = None;
    for compute_arch in &ladder {
        let out = Command::new(&nvcc_bin)
            .args([
                "--ptx",
                "-O3",
                "--use_fast_math",
                "-arch",
                compute_arch.as_str(),
                "-o",
            ])
            .arg(&ptx_path)
            .arg(&cu_path)
            .output()
            .map_err(|e| {
                let _ = std::fs::remove_file(&cu_path);
                CoreError::Unsupported(if e.kind() == std::io::ErrorKind::NotFound {
                    "neither libnvrtc.so nor nvcc is available on this host"
                } else {
                    "failed to spawn nvcc fallback"
                })
            })?;
        if out.status.success() {
            let _ = std::fs::remove_file(&cu_path);
            let mut bytes = std::fs::read(&ptx_path)
                .map_err(|e| CoreError::IoError(format!("failed to read nvcc PTX output: {e}")))?;
            let _ = std::fs::remove_file(&ptx_path);
            if !bytes.ends_with(b"\0") {
                bytes.push(0);
            }
            return Ok(bytes);
        }
        let _ = std::fs::remove_file(&ptx_path);
        if first_err.is_none() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            first_err = Some(CoreError::IoError(format!(
                "nvcc --ptx compilation failed ({compute_arch}): {}",
                stderr.trim()
            )));
        }
    }
    let _ = std::fs::remove_file(&cu_path);
    Err(first_err.unwrap_or(CoreError::Unsupported(
        "nvcc --ptx compilation failed across fallback ladder",
    )))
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

    #[test]
    fn nvrtc_arch_fallback_ladder_covers_blackwell_and_never_drops_below_sm70() {
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion::BLACKWELL_SM121),
            vec![
                "compute_121",
                "compute_120",
                "compute_103",
                "compute_100",
                "compute_90",
                "compute_89",
                "compute_80",
            ]
        );
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion::BLACKWELL_SM120),
            vec![
                "compute_120",
                "compute_103",
                "compute_100",
                "compute_90",
                "compute_89",
                "compute_80",
            ]
        );
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion::BLACKWELL_SM103),
            vec![
                "compute_103",
                "compute_100",
                "compute_90",
                "compute_89",
                "compute_80",
            ]
        );
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion::BLACKWELL_SM100),
            vec!["compute_100", "compute_90", "compute_89", "compute_80"]
        );
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion::HOPPER_SM90),
            vec!["compute_90"]
        );
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion::ADA_SM89),
            vec!["compute_89"]
        );
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion::AMPERE_SM87),
            vec!["compute_87"]
        );
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion::VOLTA_SM70),
            vec!["compute_70"]
        );
        assert_eq!(
            nvrtc_arch_fallback_ladder(SmVersion { major: 6, minor: 1 }),
            vec!["compute_70"]
        );
    }

    #[test]
    fn nvrtc_probe_orders_cuda13_first_and_discovers_versioned_and_python_libs() {
        let cands = collect_nvrtc_candidates();
        let pos_13 = cands.iter().position(|p| p == Path::new("libnvrtc.so.13"));
        let pos_12 = cands.iter().position(|p| p == Path::new("libnvrtc.so.12"));
        assert!(pos_13.is_some(), "libnvrtc.so.13 missing");
        assert!(pos_12.is_some(), "libnvrtc.so.12 missing");
        assert!(pos_13 < pos_12, "CUDA 13 probe must precede CUDA 12 probe");
        assert!(cands.contains(&PathBuf::from("/usr/local/cuda/lib64/libnvrtc.so.13")));
        assert!(cands.contains(&PathBuf::from("/usr/lib/x86_64-linux-gnu/libnvrtc.so.13")));

        let tmp = std::env::temp_dir().join(format!("tv_nvrtc_scan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let c13 = tmp.join("cuda-13.1/lib64");
        let py_dir = tmp.join("lib/python3.12/dist-packages/nvidia/cuda_nvrtc/lib");
        assert!(std::fs::create_dir_all(&c13).is_ok());
        assert!(std::fs::create_dir_all(&py_dir).is_ok());
        assert!(std::fs::write(c13.join("libnvrtc.so.13"), b"").is_ok());
        assert!(std::fs::write(py_dir.join("libnvrtc.so.12"), b"").is_ok());

        let mut found = Vec::new();
        scan_versioned_cuda_lib_dirs(&tmp, "cuda-13", &["libnvrtc.so.13"], &mut found);
        scan_python_nvidia_lib_root(
            &tmp.join("lib"),
            "cuda_nvrtc",
            &["libnvrtc.so.13", "libnvrtc.so.12"],
            &mut found,
        );
        assert_eq!(found.len(), 2);
        assert_eq!(found[0], c13.join("libnvrtc.so.13"));
        assert_eq!(found[1], py_dir.join("libnvrtc.so.12"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
