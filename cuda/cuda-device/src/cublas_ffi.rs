//! Runtime-loaded NVIDIA cuBLAS (`libcublas.so.12` / `libcublas.so.11` / `libcublas.so`) FFI
//! for zero-SDK Tensor Core FP16/FP32 batched prefill & multi-slot decode GEMM (`cublasGemmEx`).
//!
//! When `libcublas` is unavailable on a host (or disabled via `TV_CUDA_CUBLAS=0`), callers fall
//! back seamlessly to Tensvode's header-free NVRTC tiled GEMM kernels.

#![allow(unsafe_code)]

use core::ffi::{c_int, c_void};
use libloading::Library;
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

use crate::nvrtc::{
    scan_dir_for_libs, scan_env_and_python_cuda_libs, scan_versioned_cuda_lib_dirs,
};

const CUBLAS_STATUS_SUCCESS: c_int = 0;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUDA_R_32F: c_int = 0;
const CUDA_R_16F: c_int = 2;
/// `CUBLAS_COMPUTE_32F` in CUDA 11/12/13 `<cublas_v2.h>`.
const CUBLAS_COMPUTE_32F: c_int = 68;
/// `CUBLAS_GEMM_DEFAULT_TENSOR_OP` in `<cublas_v2.h>`.
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;
/// `CUBLAS_TENSOR_OP_MATH` in `<cublas_v2.h>`.
const CUBLAS_TENSOR_OP_MATH: c_int = 1;

type CublasCreateV2Fn = unsafe extern "C" fn(*mut usize) -> c_int;
type CublasDestroyV2Fn = unsafe extern "C" fn(usize) -> c_int;
type CublasSetStreamV2Fn = unsafe extern "C" fn(usize, usize) -> c_int;
type CublasSetMathModeFn = unsafe extern "C" fn(usize, c_int) -> c_int;
type CublasGemmExFn = unsafe extern "C" fn(
    usize,         // handle
    c_int,         // transa
    c_int,         // transb
    c_int,         // m
    c_int,         // n
    c_int,         // k
    *const c_void, // alpha
    *const c_void, // A
    c_int,         // Atype
    c_int,         // lda
    *const c_void, // B
    c_int,         // Btype
    c_int,         // ldb
    *const c_void, // beta
    *mut c_void,   // C
    c_int,         // Ctype
    c_int,         // ldc
    c_int,         // computeType
    c_int,         // algo
) -> c_int;

/// Dynamically loaded cuBLAS handle factory (`Send + Sync`, keeping `_lib` alive).
pub struct DynamicCublas {
    _lib: Library,
    loaded_path: String,
    cublas_create_v2: CublasCreateV2Fn,
    cublas_destroy_v2: CublasDestroyV2Fn,
    cublas_set_stream_v2: CublasSetStreamV2Fn,
    cublas_set_math_mode: Option<CublasSetMathModeFn>,
    cublas_gemm_ex: CublasGemmExFn,
}

impl core::fmt::Debug for DynamicCublas {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicCublas")
            .field("loaded_path", &self.loaded_path)
            .finish()
    }
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> CoreResult<T> {
    // SAFETY: Caller passes valid NUL-terminated cuBLAS C ABI symbol names and `_lib` outlives Self.
    let sym = unsafe { lib.get::<T>(name) }
        .map_err(|_| CoreError::Unsupported("missing required cuBLAS symbol"))?;
    Ok(*sym)
}

fn collect_cublas_candidates() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let cublas_names = [
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so",
        "libcublas.so.11",
    ];
    if let Ok(cuda_dir) = std::env::var("TV_CUDA_LIB_DIR") {
        let trimmed = cuda_dir.trim();
        if !trimmed.is_empty() {
            scan_dir_for_libs(Path::new(trimmed), &cublas_names, &mut candidates);
        }
    }
    for cand in [
        "libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/lib/x86_64-linux-gnu/libcublas.so.13",
        "/usr/lib/aarch64-linux-gnu/libcublas.so.13",
    ] {
        candidates.push(PathBuf::from(cand));
    }
    scan_versioned_cuda_lib_dirs(
        Path::new("/usr/local"),
        "cuda-13",
        &["libcublas.so.13", "libcublas.so"],
        &mut candidates,
    );
    for cand in [
        "libcublas.so.12",
        "libcublas.so.11",
        "libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
        "/usr/lib/x86_64-linux-gnu/libcublas.so.12",
        "/usr/lib/x86_64-linux-gnu/libcublas.so",
        "/usr/lib/aarch64-linux-gnu/libcublas.so.12",
        "/usr/lib/aarch64-linux-gnu/libcublas.so",
    ] {
        candidates.push(PathBuf::from(cand));
    }
    scan_versioned_cuda_lib_dirs(
        Path::new("/usr/local"),
        "cuda-12",
        &["libcublas.so.12", "libcublas.so"],
        &mut candidates,
    );
    scan_env_and_python_cuda_libs(
        "cublas",
        &["libcublas.so.13", "libcublas.so.12", "libcublas.so"],
        &mut candidates,
    );
    for dll in ["cublas64_13.dll", "cublas64_12.dll"] {
        candidates.push(PathBuf::from(dll));
    }
    candidates
}

impl DynamicCublas {
    /// Probes standard system, CUDA 13/12/11, and Python `nvidia/cublas/lib` paths for
    /// `libcublas.so` (respects `TV_CUDA_CUBLAS=0` and `TV_CUDA_CUBLAS_LIB`).
    pub fn open_system_or_env() -> CoreResult<Self> {
        if matches!(
            std::env::var("TV_CUDA_CUBLAS")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "off" | "no"
        ) {
            return Err(CoreError::Unsupported(
                "cuBLAS disabled via TV_CUDA_CUBLAS=0",
            ));
        }
        if let Ok(custom) = std::env::var("TV_CUDA_CUBLAS_LIB") {
            if !custom.trim().is_empty() {
                return Self::open_from_path(Path::new(&custom));
            }
        }
        for cand in collect_cublas_candidates() {
            if let Ok(cb) = Self::open_from_path(&cand) {
                return Ok(cb);
            }
        }
        Err(CoreError::Unsupported(
            "libcublas.so not available on this host",
        ))
    }

    pub fn open_from_path(path: &Path) -> CoreResult<Self> {
        // SAFETY: Dynamic load of NVIDIA cuBLAS shared library.
        let lib = unsafe { Library::new(path) }
            .map_err(|_| CoreError::Unsupported("unable to dlopen libcublas"))?;
        // SAFETY: All signatures match NVIDIA stable `<cublas_v2.h>` C ABI.
        let cb = unsafe {
            Self {
                loaded_path: path.display().to_string(),
                cublas_create_v2: load_sym(&lib, b"cublasCreate_v2\0")?,
                cublas_destroy_v2: load_sym(&lib, b"cublasDestroy_v2\0")?,
                cublas_set_stream_v2: load_sym(&lib, b"cublasSetStream_v2\0")?,
                cublas_set_math_mode: load_sym(&lib, b"cublasSetMathMode\0").ok(),
                cublas_gemm_ex: load_sym(&lib, b"cublasGemmEx\0")?,
                _lib: lib,
            }
        };
        Ok(cb)
    }

    #[must_use]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    pub fn create_handle(&self, raw_stream: usize) -> CoreResult<usize> {
        let mut handle: usize = 0;
        // SAFETY: Output pointer is a valid aligned stack slot.
        let rc = unsafe { (self.cublas_create_v2)(&mut handle) };
        if rc != CUBLAS_STATUS_SUCCESS || handle == 0 {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cublasCreate_v2 failed",
            });
        }
        if let Some(set_math) = self.cublas_set_math_mode {
            // SAFETY: Enables Tensor Core HMMA math mode on SM70+ handles.
            let _ = unsafe { set_math(handle, CUBLAS_TENSOR_OP_MATH) };
        }
        // SAFETY: Binds handle to caller's live CUDA stream.
        let rc_s = unsafe { (self.cublas_set_stream_v2)(handle, raw_stream) };
        if rc_s != CUBLAS_STATUS_SUCCESS {
            unsafe {
                let _ = (self.cublas_destroy_v2)(handle);
            }
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cublasSetStream_v2 failed",
            });
        }
        Ok(handle)
    }

    pub fn destroy_handle(&self, handle: usize) {
        if handle != 0 {
            // SAFETY: Releases `cublasHandle_t` created by `create_handle`.
            unsafe {
                let _ = (self.cublas_destroy_v2)(handle);
            }
        }
    }

    /// Executes row-major Tensor Core FP16xFP16 -> FP32 GEMM:
    /// `Y[m, n] = (add_res ? Y[m, n] : 0) + X[m, k] * W[n, k]^T`.
    ///
    /// Uses column-major identity `Y^T[n, m] = W^T[n, k]^T * X^T[k, m]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_f16_f32_rowmajor(
        &self,
        handle: usize,
        m: usize,
        n: usize,
        k: usize,
        d_x_f16: u64,
        d_w_f16: u64,
        d_y_f32: u64,
        add_res: bool,
    ) -> CoreResult<()> {
        let alpha: f32 = 1.0;
        let beta: f32 = if add_res { 1.0 } else { 0.0 };
        // SAFETY: Device pointers are live GPU buffers matching `[m,k]`, `[n,k]`, and `[m,n]`.
        let mut rc = unsafe {
            (self.cublas_gemm_ex)(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as c_int,
                m as c_int,
                k as c_int,
                (&raw const alpha).cast(),
                d_w_f16 as *const c_void,
                CUDA_R_16F,
                k as c_int,
                d_x_f16 as *const c_void,
                CUDA_R_16F,
                k as c_int,
                (&raw const beta).cast(),
                d_y_f32 as *mut c_void,
                CUDA_R_32F,
                n as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            // Fallback for older cuBLAS 10/11 enum value `CUDA_R_32F = 0`.
            rc = unsafe {
                (self.cublas_gemm_ex)(
                    handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    (&raw const alpha).cast(),
                    d_w_f16 as *const c_void,
                    CUDA_R_16F,
                    k as c_int,
                    d_x_f16 as *const c_void,
                    CUDA_R_16F,
                    k as c_int,
                    (&raw const beta).cast(),
                    d_y_f32 as *mut c_void,
                    CUDA_R_32F,
                    n as c_int,
                    CUDA_R_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
        }
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cublasGemmEx Tensor Core FP16->FP32 GEMM failed",
            });
        }
        Ok(())
    }

    /// Executes general row-major FP32 GEMM via `cublasGemmEx`:
    /// `C[m, n] = alpha * op(A)[m, k] * op(B)[k, n] + beta * C[m, n]`.
    ///
    /// Uses column-major transpose identity `C^T[n, m] = alpha * op(B)^T[n, k] * op(A)^T[k, m] + beta * C^T[n, m]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_rowmajor(
        &self,
        handle: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        d_a: u64,
        d_b: u64,
        beta: f32,
        d_c: u64,
    ) -> CoreResult<()> {
        let op_b_col = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_a_col = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let ld_b_col = if trans_b { k } else { n };
        let ld_a_col = if trans_a { m } else { k };
        // SAFETY: Device pointers are live FP32 GPU buffers matching row-major shapes.
        let mut rc = unsafe {
            (self.cublas_gemm_ex)(
                handle,
                op_b_col,
                op_a_col,
                n as c_int,
                m as c_int,
                k as c_int,
                (&raw const alpha).cast(),
                d_b as *const c_void,
                CUDA_R_32F,
                ld_b_col as c_int,
                d_a as *const c_void,
                CUDA_R_32F,
                ld_a_col as c_int,
                (&raw const beta).cast(),
                d_c as *mut c_void,
                CUDA_R_32F,
                n as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            rc = unsafe {
                (self.cublas_gemm_ex)(
                    handle,
                    op_b_col,
                    op_a_col,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    (&raw const alpha).cast(),
                    d_b as *const c_void,
                    CUDA_R_32F,
                    ld_b_col as c_int,
                    d_a as *const c_void,
                    CUDA_R_32F,
                    ld_a_col as c_int,
                    (&raw const beta).cast(),
                    d_c as *mut c_void,
                    CUDA_R_32F,
                    n as c_int,
                    CUDA_R_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
        }
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cublasGemmEx FP32 GEMM failed",
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvrtc::scan_python_nvidia_lib_root;

    #[test]
    fn cublas_probe_includes_cuda13_and_discovers_python_nvidia_cublas_lib() {
        let cands = collect_cublas_candidates();
        assert!(cands.contains(&PathBuf::from("/usr/local/cuda/lib64/libcublas.so.13")));
        assert!(cands.contains(&PathBuf::from("/usr/lib/x86_64-linux-gnu/libcublas.so.13")));

        let tmp = std::env::temp_dir().join(format!("tv_cublas_scan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let py_dir = tmp.join("lib/python3.11/site-packages/nvidia/cublas/lib");
        assert!(std::fs::create_dir_all(&py_dir).is_ok());
        assert!(std::fs::write(py_dir.join("libcublas.so.13"), b"").is_ok());
        assert!(std::fs::write(py_dir.join("libcublas.so.12"), b"").is_ok());

        let mut found = Vec::new();
        scan_python_nvidia_lib_root(
            &tmp.join("lib"),
            "cublas",
            &["libcublas.so.13", "libcublas.so.12"],
            &mut found,
        );
        assert_eq!(
            found,
            vec![
                py_dir.join("libcublas.so.13"),
                py_dir.join("libcublas.so.12"),
            ]
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
