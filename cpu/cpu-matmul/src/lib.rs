//! `tensvode-cpu-matmul` — High-performance BLIS-style cache-blocked GEMM (`matrixmultiply::sgemm`
//! with runtime AVX2/FMA/NEON packed microkernels), `core-shape` strided no-copy GEMM, mixed-precision
//! `FP16`/`BF16 -> FP32` GEMM, and `CpuWorkerPool` + `SimdKernelTable` AVX-512/AVX2/NEON GEMV.

#![allow(unsafe_code)]

use tensvode_core_dtype::{Bf16Scalar, DType, F16Scalar};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_shape::{DenseViewSpec, Shape, Strides};
use tensvode_cpu_simd::SimdKernelTable;
use tensvode_cpu_threadpool::CpuWorkerPool;

/// Cache blocking tile dimensions tuned for 32 KiB L1d / 512 KiB L2 caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmTileConfig {
    pub mc: usize,
    pub kc: usize,
    pub nc: usize,
}

impl Default for GemmTileConfig {
    fn default() -> Self {
        Self {
            mc: 32,
            kc: 128,
            nc: 64,
        }
    }
}

/// Pre-transposed & panel-packed right-hand matrix `B^T [n, k]` allowing contiguous unit-stride SIMD vector loads.
#[derive(Clone, Debug)]
pub struct PackedMatrixB {
    pub k: usize,
    pub n: usize,
    pub data_nk: Vec<f32>,
}

impl PackedMatrixB {
    pub fn pack_row_major(b: &[f32], k: usize, n: usize) -> CoreResult<Self> {
        if b.len()
            != k.checked_mul(n)
                .ok_or(CoreError::InvalidLayout("B size overflow"))?
        {
            return Err(CoreError::InvalidLayout(
                "PackedMatrixB::pack_row_major input slice mismatch",
            ));
        }
        let mut data_nk = vec![0.0_f32; n * k];
        for p in 0..k {
            let src_row = &b[p * n..(p + 1) * n];
            for col in 0..n {
                data_nk[col * k + p] = src_row[col];
            }
        }
        Ok(Self { k, n, data_nk })
    }
}

/// Executes strided `C = alpha * A * B + beta * C` via `matrixmultiply::sgemm` AFTER verifying
/// `A`, `B`, and writable `C` against `tensvode-core-shape::DenseViewSpec::validate` (`i128` span +
/// `O(D log D)` stride dominance check).
#[allow(clippy::too_many_arguments)]
pub fn strided_blis_sgemm_f32(
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    a: &[f32],
    rsa: isize,
    csa: isize,
    b: &[f32],
    rsb: isize,
    csb: isize,
    beta: f32,
    c: &mut [f32],
    rsc: isize,
    csc: isize,
) -> CoreResult<()> {
    let elem = DType::FP32.element_bytes();
    let align = DType::FP32.natural_align();
    let _ = DenseViewSpec::validate(
        Shape::new(&[m, k])?,
        Strides::new(&[rsa, csa])?,
        0,
        elem,
        align,
        a.len().saturating_mul(elem),
        false,
    )?;
    let _ = DenseViewSpec::validate(
        Shape::new(&[k, n])?,
        Strides::new(&[rsb, csb])?,
        0,
        elem,
        align,
        b.len().saturating_mul(elem),
        false,
    )?;
    let _ = DenseViewSpec::validate(
        Shape::new(&[m, n])?,
        Strides::new(&[rsc, csc])?,
        0,
        elem,
        align,
        c.len().saturating_mul(elem),
        true,
    )?;

    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        if beta == 0.0 {
            c.fill(0.0);
        } else {
            for v in c.iter_mut() {
                *v *= beta;
            }
        }
        return Ok(());
    }

    // SAFETY: `DenseViewSpec::validate` proved in checked `i128` arithmetic that all reachable element
    // indices of `A [m, k]` and `B [k, n]` fall strictly inside `a` and `b` (rejecting negative-stride
    // underflows), and that `C [m, n]` lies strictly inside mutable `c` with non-overlapping stride
    // dominance (`require_writable = true`).
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a.as_ptr(),
            rsa,
            csa,
            b.as_ptr(),
            rsb,
            csb,
            beta,
            c.as_mut_ptr(),
            rsc,
            csc,
        );
    }
    Ok(())
}

/// Executes `C[m, n] = A[m, k] * B[k, n]` routing `n == 1` GEMV through our host AVX-512/AVX2/NEON
/// `SimdKernelTable` + `CpuWorkerPool`, and multi-column GEMM through BLIS-packed `matrixmultiply::sgemm`.
pub fn tiled_matmul_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    pool: &CpuWorkerPool,
) -> CoreResult<Vec<f32>> {
    if a.len() != m.saturating_mul(k) || b.len() != k.saturating_mul(n) {
        return Err(CoreError::InvalidLayout(
            "tiled_matmul_f32 dimension mismatch",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(Vec::new());
    }
    if k == 0 {
        return Ok(vec![0.0_f32; m * n]);
    }
    if n == 1 {
        let simd = SimdKernelTable::for_host();
        return Ok(pool.parallel_rows(m, |row| {
            (simd.dot_f32)(&a[row * k..(row + 1) * k], b).unwrap_or(0.0)
        }));
    }

    let rsa = isize::try_from(k).map_err(|_| CoreError::InvalidLayout("k stride overflow"))?;
    let rsb = isize::try_from(n).map_err(|_| CoreError::InvalidLayout("n stride overflow"))?;
    let mut out = vec![0.0_f32; m * n];
    strided_blis_sgemm_f32(m, k, n, 1.0, a, rsa, 1, b, rsb, 1, 0.0, &mut out, rsb, 1)?;
    Ok(out)
}

pub fn tiled_matmul_with_config_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    pool: &CpuWorkerPool,
    cfg: GemmTileConfig,
) -> CoreResult<Vec<f32>> {
    if a.len() != m.saturating_mul(k) || b.len() != k.saturating_mul(n) {
        return Err(CoreError::InvalidLayout(
            "tiled_matmul_with_config_f32 dimension mismatch",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(Vec::new());
    }
    if k == 0 {
        return Ok(vec![0.0_f32; m * n]);
    }
    if n == 1 {
        return tiled_matmul_f32(a, b, m, k, n, pool);
    }
    let packed_b = PackedMatrixB::pack_row_major(b, k, n)?;
    matmul_packed_b_f32(a, &packed_b, m, pool, cfg)
}

/// Executes GEMM against a pre-packed `PackedMatrixB [n, k]` using zero-copy transposed strides
/// (`rsb = 1, csb = k`) through BLIS `matrixmultiply::sgemm` when `m >= 2`, or `CpuWorkerPool` AVX-512/AVX2 GEMV for `m == 1` decode!
pub fn matmul_packed_b_f32(
    a: &[f32],
    packed_b: &PackedMatrixB,
    m: usize,
    pool: &CpuWorkerPool,
    _cfg: GemmTileConfig,
) -> CoreResult<Vec<f32>> {
    let k = packed_b.k;
    let n = packed_b.n;
    if a.len() != m.saturating_mul(k) {
        return Err(CoreError::InvalidLayout(
            "matmul_packed_b_f32 A length mismatch",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(Vec::new());
    }
    if k == 0 {
        return Ok(vec![0.0_f32; m * n]);
    }
    if m == 1 {
        let simd = SimdKernelTable::for_host();
        return Ok(pool.parallel_rows(n, |col| {
            let b_col = &packed_b.data_nk[col * k..(col + 1) * k];
            (simd.dot_f32)(a, b_col).unwrap_or(0.0)
        }));
    }
    let rsa = isize::try_from(k).map_err(|_| CoreError::InvalidLayout("k stride overflow"))?;
    let csb = isize::try_from(k).map_err(|_| CoreError::InvalidLayout("k stride overflow"))?;
    let rsc = isize::try_from(n).map_err(|_| CoreError::InvalidLayout("n stride overflow"))?;
    let mut out = vec![0.0_f32; m * n];
    strided_blis_sgemm_f32(
        m,
        k,
        n,
        1.0,
        a,
        rsa,
        1,
        &packed_b.data_nk,
        1,
        csb,
        0.0,
        &mut out,
        rsc,
        1,
    )?;
    Ok(out)
}

/// Mixed-precision `FP16` (`half::f16`) input GEMM with FP32 accumulation via BLIS microkernels.
pub fn matmul_f16_accum_f32(
    a_f16: &[F16Scalar],
    b_f16: &[F16Scalar],
    m: usize,
    k: usize,
    n: usize,
    pool: &CpuWorkerPool,
) -> CoreResult<Vec<f32>> {
    let a: Vec<f32> = a_f16.iter().copied().map(F16Scalar::to_f32).collect();
    let b: Vec<f32> = b_f16.iter().copied().map(F16Scalar::to_f32).collect();
    tiled_matmul_f32(&a, &b, m, k, n, pool)
}

/// Mixed-precision `BF16` (`half::bf16`) input GEMM with FP32 accumulation via BLIS microkernels.
pub fn matmul_bf16_accum_f32(
    a_bf16: &[Bf16Scalar],
    b_bf16: &[Bf16Scalar],
    m: usize,
    k: usize,
    n: usize,
    pool: &CpuWorkerPool,
) -> CoreResult<Vec<f32>> {
    let a: Vec<f32> = a_bf16.iter().copied().map(Bf16Scalar::to_f32).collect();
    let b: Vec<f32> = b_bf16.iter().copied().map(Bf16Scalar::to_f32).collect();
    tiled_matmul_f32(&a, &b, m, k, n, pool)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn blis_sgemm_and_packed_simd_gemm_match_scalar_across_prime_shapes_and_reject_overlapping_c() {
        let pool = CpuWorkerPool::new(3);
        let (m, k, n) = (37, 139, 71);
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.031).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.017).cos()).collect();

        let c_blis = tiled_matmul_f32(&a, &b, m, k, n, &pool).unwrap();
        let c_packed =
            tiled_matmul_with_config_f32(&a, &b, m, k, n, &pool, GemmTileConfig::default())
                .unwrap();
        let c_ref = tensvode_cpu_scalar::matmul_f32(&a, &b, m, k, n).unwrap();

        assert_eq!(c_blis.len(), c_ref.len());
        for i in 0..c_ref.len() {
            assert!((c_blis[i] - c_ref[i]).abs() < 2e-4);
            assert!((c_packed[i] - c_ref[i]).abs() < 2e-4);
        }

        // Self-overlapping output strides on C (shape=[3,3], strides=[2,1]) MUST be rejected by core-shape dominance check!
        let mut bad_c = vec![0.0_f32; 9];
        let err = strided_blis_sgemm_f32(
            3, 3, 3, 1.0, &[1.0; 9], 3, 1, &[1.0; 9], 3, 1, 0.0, &mut bad_c, 2, 1,
        );
        assert!(err.is_err());
    }
}
