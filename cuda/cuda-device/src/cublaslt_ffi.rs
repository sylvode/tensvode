//! Runtime-loaded NVIDIA cuBLASLt (`libcublasLt.so.13` / `libcublasLt.so.12` / `libcublasLt.so`)
//! FFI for zero-SDK native FP8 (`E4M3 x E4M3 -> FP32/FP16`) Tensor Core GEMM on SM89+
//! (Ada, Hopper SM90, Blackwell SM100+).
//!
//! Used by `TV_CUDA_QUANT=fp8` prefill to multiply FP8 weights directly against dynamically
//! quantized FP8 activations without dequantizing weights to FP16 scratch buffers.

#![allow(unsafe_code)]

use core::ffi::{c_int, c_void};
use libloading::Library;
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

use crate::nvrtc::{
    scan_dir_for_libs, scan_env_and_python_cuda_libs, scan_versioned_cuda_lib_dirs,
};

pub const CUBLAS_STATUS_SUCCESS: c_int = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;

/// `<library_types.h>` `cudaDataType_t` constants.
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_8F_E4M3: c_int = 28;

/// `<cublas_v2.h>` `cublasComputeType_t` constant.
pub const CUBLAS_COMPUTE_32F: c_int = 68;

/// `<cublasLt.h>` `cublasLtMatmulDescAttributes_t` constants (verified against CUDA 12/13 & `cudarc`).
pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
pub const CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER: c_int = 23;
pub const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;

/// `<cublasLt.h>` `cublasLtMatmulPreferenceAttributes_t` constant.
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

/// Required element alignment for cuBLASLt FP8 Tensor Core TN GEMM dimensions.
pub const CUBLASLT_FP8_ALIGNMENT: usize = 16;

/// Opaque 64-byte `cublasLtMatmulAlgo_t` layout from `<cublasLt.h>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

/// Exact C ABI layout of `cublasLtMatmulHeuristicResult_t` from `<cublasLt.h>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: c_int,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

impl Default for CublasLtMatmulHeuristicResult {
    fn default() -> Self {
        Self {
            algo: CublasLtMatmulAlgo { data: [0; 8] },
            workspace_size: 0,
            state: CUBLAS_STATUS_SUCCESS,
            waves_count: 0.0,
            reserved: [0; 4],
        }
    }
}

/// Output tensor dtype negotiated with `cublasLtMatmulAlgoGetHeuristic` for an FP8 plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8MatmulOutputDtype {
    Fp32,
    Fp16,
}

impl Fp8MatmulOutputDtype {
    #[must_use]
    pub const fn cuda_data_type(self) -> c_int {
        match self {
            Self::Fp32 => CUDA_R_32F,
            Self::Fp16 => CUDA_R_16F,
        }
    }

    #[must_use]
    pub const fn is_f16(self) -> bool {
        matches!(self, Self::Fp16)
    }
}

/// Cached cuBLASLt descriptors and selected heuristic algorithm for a specific `(m_pad, n, k)`
/// FP8 TN GEMM shape. Reused across layers and calls with zero per-GEMM descriptor overhead.
#[derive(Debug)]
pub struct Fp8GemmPlan {
    pub m_pad: usize,
    pub n: usize,
    pub k: usize,
    pub output_dtype: Fp8MatmulOutputDtype,
    pub fast_accum: bool,
    pub workspace_bytes: usize,
    desc: usize,
    layout_a: usize,
    layout_b: usize,
    layout_c: usize,
    algo: CublasLtMatmulAlgo,
}

type CublasLtCreateFn = unsafe extern "C" fn(*mut usize) -> c_int;
type CublasLtDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CublasLtMatmulDescCreateFn = unsafe extern "C" fn(*mut usize, c_int, c_int) -> c_int;
type CublasLtMatmulDescDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CublasLtMatmulDescSetAttributeFn =
    unsafe extern "C" fn(usize, c_int, *const c_void, usize) -> c_int;
type CublasLtMatrixLayoutCreateFn = unsafe extern "C" fn(*mut usize, c_int, u64, u64, i64) -> c_int;
type CublasLtMatrixLayoutDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CublasLtMatmulPreferenceCreateFn = unsafe extern "C" fn(*mut usize) -> c_int;
type CublasLtMatmulPreferenceDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CublasLtMatmulPreferenceSetAttributeFn =
    unsafe extern "C" fn(usize, c_int, *const c_void, usize) -> c_int;
type CublasLtMatmulAlgoGetHeuristicFn = unsafe extern "C" fn(
    usize,                              // lightHandle
    usize,                              // operationDesc
    usize,                              // Adesc
    usize,                              // Bdesc
    usize,                              // Cdesc
    usize,                              // Ddesc
    usize,                              // preference
    c_int,                              // requestedAlgoCount
    *mut CublasLtMatmulHeuristicResult, // heuristicResultsArray
    *mut c_int,                         // returnAlgoCount
) -> c_int;
type CublasLtMatmulFn = unsafe extern "C" fn(
    usize,                     // lightHandle
    usize,                     // computeDesc
    *const c_void,             // alpha
    *const c_void,             // A
    usize,                     // Adesc
    *const c_void,             // B
    usize,                     // Bdesc
    *const c_void,             // beta
    *const c_void,             // C
    usize,                     // Cdesc
    *mut c_void,               // D
    usize,                     // Ddesc
    *const CublasLtMatmulAlgo, // algo
    *mut c_void,               // workspace
    usize,                     // workspaceSizeInBytes
    usize,                     // stream
) -> c_int;

/// Dynamically loaded cuBLASLt handle factory (`Send + Sync`, keeping `_lib` alive).
pub struct DynamicCublasLt {
    _lib: Library,
    loaded_path: String,
    lt_create: CublasLtCreateFn,
    lt_destroy: CublasLtDestroyFn,
    matmul_desc_create: CublasLtMatmulDescCreateFn,
    matmul_desc_destroy: CublasLtMatmulDescDestroyFn,
    matmul_desc_set_attr: CublasLtMatmulDescSetAttributeFn,
    matrix_layout_create: CublasLtMatrixLayoutCreateFn,
    matrix_layout_destroy: CublasLtMatrixLayoutDestroyFn,
    pref_create: CublasLtMatmulPreferenceCreateFn,
    pref_destroy: CublasLtMatmulPreferenceDestroyFn,
    pref_set_attr: CublasLtMatmulPreferenceSetAttributeFn,
    algo_get_heuristic: CublasLtMatmulAlgoGetHeuristicFn,
    matmul: CublasLtMatmulFn,
}

impl core::fmt::Debug for DynamicCublasLt {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicCublasLt")
            .field("loaded_path", &self.loaded_path)
            .finish()
    }
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> CoreResult<T> {
    // SAFETY: Caller supplies valid NUL-terminated cuBLASLt C ABI symbol names and `_lib` outlives Self.
    let sym = unsafe { lib.get::<T>(name) }
        .map_err(|_| CoreError::Unsupported("missing required cuBLASLt symbol"))?;
    Ok(*sym)
}

pub(crate) fn collect_cublaslt_candidates() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let names = [
        "libcublasLt.so.13",
        "libcublasLt.so.12",
        "libcublasLt.so",
        "libcublasLt.so.11",
    ];
    if let Ok(cuda_dir) = std::env::var("TV_CUDA_LIB_DIR") {
        let trimmed = cuda_dir.trim();
        if !trimmed.is_empty() {
            scan_dir_for_libs(Path::new(trimmed), &names, &mut candidates);
        }
    }
    for cand in [
        "libcublasLt.so.13",
        "/usr/local/cuda/lib64/libcublasLt.so.13",
        "/usr/lib/x86_64-linux-gnu/libcublasLt.so.13",
        "/usr/lib/aarch64-linux-gnu/libcublasLt.so.13",
    ] {
        candidates.push(PathBuf::from(cand));
    }
    scan_versioned_cuda_lib_dirs(
        Path::new("/usr/local"),
        "cuda-13",
        &["libcublasLt.so.13", "libcublasLt.so"],
        &mut candidates,
    );
    for cand in [
        "libcublasLt.so.12",
        "libcublasLt.so",
        "/usr/local/cuda/lib64/libcublasLt.so.12",
        "/usr/local/cuda/lib64/libcublasLt.so",
        "/usr/lib/x86_64-linux-gnu/libcublasLt.so.12",
        "/usr/lib/x86_64-linux-gnu/libcublasLt.so",
        "/usr/lib/aarch64-linux-gnu/libcublasLt.so.12",
        "/usr/lib/aarch64-linux-gnu/libcublasLt.so",
    ] {
        candidates.push(PathBuf::from(cand));
    }
    scan_versioned_cuda_lib_dirs(
        Path::new("/usr/local"),
        "cuda-12",
        &["libcublasLt.so.12", "libcublasLt.so"],
        &mut candidates,
    );
    scan_env_and_python_cuda_libs(
        "cublas",
        &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"],
        &mut candidates,
    );
    for dll in ["cublasLt64_13.dll", "cublasLt64_12.dll"] {
        candidates.push(PathBuf::from(dll));
    }
    candidates
}

fn env_disabled(var: &str) -> bool {
    matches!(
        std::env::var(var)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

impl DynamicCublasLt {
    /// Probes standard system, CUDA 13/12, and Python `nvidia/cublas/lib` paths for
    /// `libcublasLt.so` (respects `TV_CUDA_CUBLAS=0`, `TV_CUDA_CUBLASLT=0`, and
    /// `TV_CUDA_CUBLASLT_LIB`).
    pub fn open_system_or_env() -> CoreResult<Self> {
        if env_disabled("TV_CUDA_CUBLAS") || env_disabled("TV_CUDA_CUBLASLT") {
            return Err(CoreError::Unsupported(
                "cuBLASLt disabled via TV_CUDA_CUBLAS=0 or TV_CUDA_CUBLASLT=0",
            ));
        }
        if let Ok(custom) = std::env::var("TV_CUDA_CUBLASLT_LIB") {
            if !custom.trim().is_empty() {
                return Self::open_from_path(Path::new(&custom));
            }
        }
        for cand in collect_cublaslt_candidates() {
            if let Ok(lt) = Self::open_from_path(&cand) {
                return Ok(lt);
            }
        }
        Err(CoreError::Unsupported(
            "libcublasLt.so not available on this host",
        ))
    }

    pub fn open_from_path(path: &Path) -> CoreResult<Self> {
        // SAFETY: Dynamic load of NVIDIA cuBLASLt shared library.
        let lib = unsafe { Library::new(path) }
            .map_err(|_| CoreError::Unsupported("unable to dlopen libcublasLt"))?;
        // SAFETY: All signatures match NVIDIA stable `<cublasLt.h>` C ABI.
        let lt = unsafe {
            Self {
                loaded_path: path.display().to_string(),
                lt_create: load_sym(&lib, b"cublasLtCreate\0")?,
                lt_destroy: load_sym(&lib, b"cublasLtDestroy\0")?,
                matmul_desc_create: load_sym(&lib, b"cublasLtMatmulDescCreate\0")?,
                matmul_desc_destroy: load_sym(&lib, b"cublasLtMatmulDescDestroy\0")?,
                matmul_desc_set_attr: load_sym(&lib, b"cublasLtMatmulDescSetAttribute\0")?,
                matrix_layout_create: load_sym(&lib, b"cublasLtMatrixLayoutCreate\0")?,
                matrix_layout_destroy: load_sym(&lib, b"cublasLtMatrixLayoutDestroy\0")?,
                pref_create: load_sym(&lib, b"cublasLtMatmulPreferenceCreate\0")?,
                pref_destroy: load_sym(&lib, b"cublasLtMatmulPreferenceDestroy\0")?,
                pref_set_attr: load_sym(&lib, b"cublasLtMatmulPreferenceSetAttribute\0")?,
                algo_get_heuristic: load_sym(&lib, b"cublasLtMatmulAlgoGetHeuristic\0")?,
                matmul: load_sym(&lib, b"cublasLtMatmul\0")?,
                _lib: lib,
            }
        };
        Ok(lt)
    }

    #[must_use]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    pub fn create_handle(&self) -> CoreResult<usize> {
        let mut handle: usize = 0;
        // SAFETY: Output pointer is a valid aligned stack slot.
        let rc = unsafe { (self.lt_create)(&mut handle) };
        if rc != CUBLAS_STATUS_SUCCESS || handle == 0 {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cublasLtCreate failed",
            });
        }
        Ok(handle)
    }

    pub fn destroy_handle(&self, handle: usize) {
        if handle != 0 {
            // SAFETY: Releases `cublasLtHandle_t` created by `create_handle`.
            unsafe {
                let _ = (self.lt_destroy)(handle);
            }
        }
    }

    /// Creates and caches a native cuBLASLt FP8 (`E4M3 x E4M3`) TN GEMM plan computing
    /// row-major `RawY[m_pad, n] = (W_fp8[n, k] * *d_a_scale) @ (X_fp8[m_pad, k] * *d_b_scale)^T`
    /// via column-major identity `RawY^T[n, m_pad] = W^T[k, n]^T * X^T[k, m_pad]`.
    ///
    /// Negotiations prefer `CUDA_R_32F` output with `FAST_ACCUM=1`, then `FAST_ACCUM=0`,
    /// and finally `CUDA_R_16F` output for older CUDA 12.0 drivers.
    #[allow(clippy::too_many_arguments)]
    pub fn create_fp8_plan(
        &self,
        handle: usize,
        m_pad: usize,
        n: usize,
        k: usize,
        d_a_scale: u64,
        d_b_scale: u64,
        max_workspace_bytes: usize,
    ) -> CoreResult<Fp8GemmPlan> {
        if m_pad == 0
            || n == 0
            || k == 0
            || !m_pad.is_multiple_of(CUBLASLT_FP8_ALIGNMENT)
            || !n.is_multiple_of(CUBLASLT_FP8_ALIGNMENT)
            || !k.is_multiple_of(CUBLASLT_FP8_ALIGNMENT)
        {
            return Err(CoreError::InvalidLayout(
                "cuBLASLt FP8 GEMM requires non-zero m_pad, n, k aligned to 16 elements",
            ));
        }
        if d_a_scale == 0 || d_b_scale == 0 {
            return Err(CoreError::InvalidLayout(
                "cuBLASLt FP8 GEMM requires non-null device scale pointers",
            ));
        }

        let attempts = [
            (Fp8MatmulOutputDtype::Fp32, true),
            (Fp8MatmulOutputDtype::Fp32, false),
            (Fp8MatmulOutputDtype::Fp16, true),
            (Fp8MatmulOutputDtype::Fp16, false),
        ];

        for (out_dt, fast_accum) in attempts {
            if let Ok(plan) = self.try_build_fp8_plan(
                handle,
                m_pad,
                n,
                k,
                d_a_scale,
                d_b_scale,
                max_workspace_bytes,
                out_dt,
                fast_accum,
            ) {
                return Ok(plan);
            }
        }

        Err(CoreError::Unsupported(
            "cublasLtMatmulAlgoGetHeuristic found no supported FP8 E4M3 Tensor Core algorithm for shape",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_build_fp8_plan(
        &self,
        handle: usize,
        m_pad: usize,
        n: usize,
        k: usize,
        d_a_scale: u64,
        d_b_scale: u64,
        max_workspace_bytes: usize,
        output_dtype: Fp8MatmulOutputDtype,
        fast_accum: bool,
    ) -> CoreResult<Fp8GemmPlan> {
        let mut desc: usize = 0;
        let mut layout_a: usize = 0;
        let mut layout_b: usize = 0;
        let mut layout_c: usize = 0;
        let mut pref: usize = 0;

        let cleanup = |d: usize, a: usize, b: usize, c: usize, p: usize| unsafe {
            if p != 0 {
                let _ = (self.pref_destroy)(p);
            }
            if c != 0 {
                let _ = (self.matrix_layout_destroy)(c);
            }
            if b != 0 {
                let _ = (self.matrix_layout_destroy)(b);
            }
            if a != 0 {
                let _ = (self.matrix_layout_destroy)(a);
            }
            if d != 0 {
                let _ = (self.matmul_desc_destroy)(d);
            }
        };

        // SAFETY: All descriptor calls follow NVIDIA `<cublasLt.h>` C ABI with exact attribute sizes.
        unsafe {
            if (self.matmul_desc_create)(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)
                != CUBLAS_STATUS_SUCCESS
            {
                return Err(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "cublasLtMatmulDescCreate failed",
                });
            }

            let op_t = CUBLAS_OP_T;
            let op_n = CUBLAS_OP_N;
            let fast_acc_val: i8 = i8::from(fast_accum);
            let a_scale_ptr: *const c_void = d_a_scale as *const c_void;
            let b_scale_ptr: *const c_void = d_b_scale as *const c_void;

            let ok_attrs = (self.matmul_desc_set_attr)(
                desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&raw const op_t).cast(),
                core::mem::size_of::<c_int>(),
            ) == CUBLAS_STATUS_SUCCESS
                && (self.matmul_desc_set_attr)(
                    desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&raw const op_n).cast(),
                    core::mem::size_of::<c_int>(),
                ) == CUBLAS_STATUS_SUCCESS
                && (self.matmul_desc_set_attr)(
                    desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    (&raw const a_scale_ptr).cast(),
                    core::mem::size_of::<*const c_void>(),
                ) == CUBLAS_STATUS_SUCCESS
                && (self.matmul_desc_set_attr)(
                    desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    (&raw const b_scale_ptr).cast(),
                    core::mem::size_of::<*const c_void>(),
                ) == CUBLAS_STATUS_SUCCESS
                && (self.matmul_desc_set_attr)(
                    desc,
                    CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                    (&raw const fast_acc_val).cast(),
                    core::mem::size_of::<i8>(),
                ) == CUBLAS_STATUS_SUCCESS;

            if !ok_attrs {
                cleanup(desc, 0, 0, 0, 0);
                return Err(CoreError::Unsupported(
                    "cublasLtMatmulDescSetAttribute rejected FP8 descriptor attributes",
                ));
            }

            // Column-major layouts for row-major Y[m_pad, n] = X[m_pad, k] * W[n, k]^T:
            // A = W^T [k, n] (op(A) = T -> [n, k]), ld = k
            // B = X^T [k, m_pad] (op(B) = N -> [k, m_pad]), ld = k
            // C = D = Y^T [n, m_pad], ld = n
            if (self.matrix_layout_create)(
                &mut layout_a,
                CUDA_R_8F_E4M3,
                k as u64,
                n as u64,
                k as i64,
            ) != CUBLAS_STATUS_SUCCESS
                || (self.matrix_layout_create)(
                    &mut layout_b,
                    CUDA_R_8F_E4M3,
                    k as u64,
                    m_pad as u64,
                    k as i64,
                ) != CUBLAS_STATUS_SUCCESS
                || (self.matrix_layout_create)(
                    &mut layout_c,
                    output_dtype.cuda_data_type(),
                    n as u64,
                    m_pad as u64,
                    n as i64,
                ) != CUBLAS_STATUS_SUCCESS
            {
                cleanup(desc, layout_a, layout_b, layout_c, 0);
                return Err(CoreError::Unsupported(
                    "cublasLtMatrixLayoutCreate rejected FP8 matrix layout",
                ));
            }

            if (self.pref_create)(&mut pref) != CUBLAS_STATUS_SUCCESS {
                cleanup(desc, layout_a, layout_b, layout_c, 0);
                return Err(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "cublasLtMatmulPreferenceCreate failed",
                });
            }
            let ws_limit = max_workspace_bytes as u64;
            if (self.pref_set_attr)(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&raw const ws_limit).cast(),
                core::mem::size_of::<u64>(),
            ) != CUBLAS_STATUS_SUCCESS
            {
                cleanup(desc, layout_a, layout_b, layout_c, pref);
                return Err(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "cublasLtMatmulPreferenceSetAttribute failed",
                });
            }

            let mut heuristic = CublasLtMatmulHeuristicResult::default();
            let mut returned_count: c_int = 0;
            let rc = (self.algo_get_heuristic)(
                handle,
                desc,
                layout_a,
                layout_b,
                layout_c,
                layout_c,
                pref,
                1,
                &mut heuristic,
                &mut returned_count,
            );
            let _ = (self.pref_destroy)(pref);

            if rc != CUBLAS_STATUS_SUCCESS
                || returned_count <= 0
                || heuristic.state != CUBLAS_STATUS_SUCCESS
            {
                cleanup(desc, layout_a, layout_b, layout_c, 0);
                return Err(CoreError::Unsupported(
                    "no cuBLASLt FP8 heuristic algorithm available",
                ));
            }

            Ok(Fp8GemmPlan {
                m_pad,
                n,
                k,
                output_dtype,
                fast_accum,
                workspace_bytes: heuristic.workspace_size,
                desc,
                layout_a,
                layout_b,
                layout_c,
                algo: heuristic.algo,
            })
        }
    }

    /// Executes a cached [`Fp8GemmPlan`] on `stream` with `alpha = 1.0, beta = 0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_fp8_plan(
        &self,
        handle: usize,
        plan: &Fp8GemmPlan,
        d_w_fp8: u64,
        d_x_fp8: u64,
        d_raw_y: u64,
        d_workspace: u64,
        workspace_bytes: usize,
        stream: usize,
    ) -> CoreResult<()> {
        if workspace_bytes < plan.workspace_bytes {
            return Err(CoreError::InvalidLayout(
                "cuBLASLt FP8 workspace smaller than heuristic requirement",
            ));
        }
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // SAFETY: All device buffers and descriptors match the validated `Fp8GemmPlan` contract.
        let rc = unsafe {
            (self.matmul)(
                handle,
                plan.desc,
                (&raw const alpha).cast(),
                d_w_fp8 as *const c_void,
                plan.layout_a,
                d_x_fp8 as *const c_void,
                plan.layout_b,
                (&raw const beta).cast(),
                d_raw_y as *const c_void,
                plan.layout_c,
                d_raw_y as *mut c_void,
                plan.layout_c,
                &plan.algo,
                if plan.workspace_bytes > 0 {
                    d_workspace as *mut c_void
                } else {
                    core::ptr::null_mut()
                },
                plan.workspace_bytes,
                stream,
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cublasLtMatmul FP8 E4M3 Tensor Core GEMM failed",
            });
        }
        Ok(())
    }

    pub fn destroy_fp8_plan(&self, plan: Fp8GemmPlan) {
        // SAFETY: Releases descriptor handles allocated by `create_fp8_plan`.
        unsafe {
            if plan.layout_c != 0 {
                let _ = (self.matrix_layout_destroy)(plan.layout_c);
            }
            if plan.layout_b != 0 {
                let _ = (self.matrix_layout_destroy)(plan.layout_b);
            }
            if plan.layout_a != 0 {
                let _ = (self.matrix_layout_destroy)(plan.layout_a);
            }
            if plan.desc != 0 {
                let _ = (self.matmul_desc_destroy)(plan.desc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvrtc::scan_python_nvidia_lib_root;

    #[test]
    fn cublaslt_abi_constants_and_struct_sizes_match_cuda12_13_headers() {
        assert_eq!(CUDA_R_32F, 0);
        assert_eq!(CUDA_R_16F, 2);
        assert_eq!(CUDA_R_8F_E4M3, 28);
        assert_eq!(CUBLAS_COMPUTE_32F, 68);
        assert_eq!(CUBLASLT_MATMUL_DESC_TRANSA, 3);
        assert_eq!(CUBLASLT_MATMUL_DESC_TRANSB, 4);
        assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, 17);
        assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, 18);
        assert_eq!(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER, 23);
        assert_eq!(CUBLASLT_MATMUL_DESC_FAST_ACCUM, 25);
        assert_ne!(
            CUBLASLT_MATMUL_DESC_FAST_ACCUM,
            CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER
        );
        assert_eq!(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, 1);
        assert_eq!(core::mem::size_of::<CublasLtMatmulAlgo>(), 64);
        assert_eq!(
            core::mem::size_of::<CublasLtMatmulHeuristicResult>(),
            64 + core::mem::size_of::<usize>() + 24
        );
    }

    #[test]
    fn cublaslt_probe_includes_cuda13_12_and_python_wheel_paths() {
        let cands = collect_cublaslt_candidates();
        assert!(cands.contains(&PathBuf::from("/usr/local/cuda/lib64/libcublasLt.so.13")));
        assert!(cands.contains(&PathBuf::from("/usr/local/cuda/lib64/libcublasLt.so.12")));
        assert!(cands.contains(&PathBuf::from(
            "/usr/lib/x86_64-linux-gnu/libcublasLt.so.12"
        )));

        let tmp = std::env::temp_dir().join(format!("tv_cublaslt_scan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let py_dir = tmp.join("lib/python3.11/site-packages/nvidia/cublas/lib");
        assert!(std::fs::create_dir_all(&py_dir).is_ok());
        assert!(std::fs::write(py_dir.join("libcublasLt.so.13"), b"").is_ok());
        assert!(std::fs::write(py_dir.join("libcublasLt.so.12"), b"").is_ok());

        let mut found = Vec::new();
        scan_python_nvidia_lib_root(
            &tmp.join("lib"),
            "cublas",
            &["libcublasLt.so.13", "libcublasLt.so.12"],
            &mut found,
        );
        assert_eq!(
            found,
            vec![
                py_dir.join("libcublasLt.so.13"),
                py_dir.join("libcublasLt.so.12"),
            ]
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
