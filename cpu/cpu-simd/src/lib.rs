//! `tensvode-cpu-simd` — Runtime CPUID / `hwcap` ISA detection, function-pointer dispatch table, and scalar fallback.

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimdIsaTier {
    Scalar,
    Neon,
    Avx2Fma,
    Avx512F,
}

impl SimdIsaTier {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar-ieee754",
            Self::Neon => "aarch64-neon",
            Self::Avx2Fma => "x86_64-avx2-fma",
            Self::Avx512F => "x86_64-avx512f",
        }
    }

    #[must_use]
    pub const fn f32_lanes(self) -> u32 {
        match self {
            Self::Scalar => 1,
            Self::Neon => 4,
            Self::Avx2Fma => 8,
            Self::Avx512F => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuSimdCaps {
    pub avx2: bool,
    pub avx512f: bool,
    pub neon: bool,
}

impl CpuSimdCaps {
    #[must_use]
    pub fn probe_host() -> Self {
        Self {
            avx2: tensvode_cpu_avx2::is_supported(),
            avx512f: tensvode_cpu_avx512::is_supported(),
            neon: tensvode_cpu_neon::is_supported(),
        }
    }

    #[must_use]
    pub const fn best_tier(self) -> SimdIsaTier {
        if self.avx512f {
            SimdIsaTier::Avx512F
        } else if self.avx2 {
            SimdIsaTier::Avx2Fma
        } else if self.neon {
            SimdIsaTier::Neon
        } else {
            SimdIsaTier::Scalar
        }
    }
}

/// Static function-pointer dispatch table resolved once from probed or overridden `SimdIsaTier`.
pub type DotF32Fn = fn(&[f32], &[f32]) -> CoreResult<f32>;
pub type AxpyF32Fn = fn(f32, &[f32], &mut [f32]) -> CoreResult<()>;
pub type GemvF32Fn = fn(&[f32], &[f32], usize, usize) -> CoreResult<Vec<f32>>;
pub type RmsNormF32Fn = fn(&[f32], &[f32], f32, usize) -> CoreResult<Vec<f32>>;
pub type DotI8Fn = fn(&[i8], &[i8]) -> CoreResult<i32>;

#[derive(Clone, Copy)]
pub struct SimdKernelTable {
    pub tier: SimdIsaTier,
    pub dot_f32: DotF32Fn,
    pub axpy_f32: AxpyF32Fn,
    pub gemv_f32: GemvF32Fn,
    pub rmsnorm_f32: RmsNormF32Fn,
    pub dot_i8: DotI8Fn,
}

impl SimdKernelTable {
    #[must_use]
    pub fn for_host() -> Self {
        Self::for_tier(CpuSimdCaps::probe_host().best_tier())
    }

    #[must_use]
    pub fn for_tier(tier: SimdIsaTier) -> Self {
        match tier {
            SimdIsaTier::Avx512F => Self {
                tier,
                dot_f32: tensvode_cpu_avx512::dot_f32,
                axpy_f32: tensvode_cpu_avx512::axpy_f32,
                gemv_f32: tensvode_cpu_avx512::gemv_f32,
                rmsnorm_f32: tensvode_cpu_avx512::rmsnorm_f32,
                dot_i8: tensvode_cpu_avx512::dot_i8,
            },
            SimdIsaTier::Avx2Fma => Self {
                tier,
                dot_f32: tensvode_cpu_avx2::dot_f32,
                axpy_f32: tensvode_cpu_avx2::axpy_f32,
                gemv_f32: tensvode_cpu_avx2::gemv_f32,
                rmsnorm_f32: tensvode_cpu_avx2::rmsnorm_f32,
                dot_i8: tensvode_cpu_avx2::dot_i8,
            },
            SimdIsaTier::Neon => Self {
                tier,
                dot_f32: tensvode_cpu_neon::dot_f32,
                axpy_f32: tensvode_cpu_neon::axpy_f32,
                gemv_f32: tensvode_cpu_neon::gemv_f32,
                rmsnorm_f32: tensvode_cpu_neon::rmsnorm_f32,
                dot_i8: tensvode_cpu_neon::dot_i8,
            },
            SimdIsaTier::Scalar => Self {
                tier,
                dot_f32: scalar_dot_f32,
                axpy_f32: scalar_axpy_f32,
                gemv_f32: scalar_gemv_f32,
                rmsnorm_f32: tensvode_cpu_scalar::rmsnorm_f32,
                dot_i8: scalar_dot_i8,
            },
        }
    }
}

fn scalar_dot_f32(lhs: &[f32], rhs: &[f32]) -> CoreResult<f32> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::InvalidLayout("scalar_dot_f32 length mismatch"));
    }
    let mut acc = 0.0_f64;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        acc += f64::from(a) * f64::from(b);
    }
    Ok(acc as f32)
}

fn scalar_axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) -> CoreResult<()> {
    if x.len() != y.len() {
        return Err(CoreError::InvalidLayout("scalar_axpy_f32 length mismatch"));
    }
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = (f64::from(*yi) + f64::from(alpha) * f64::from(xi)) as f32;
    }
    Ok(())
}

fn scalar_gemv_f32(w: &[f32], x: &[f32], rows: usize, cols: usize) -> CoreResult<Vec<f32>> {
    tensvode_cpu_scalar::matmul_f32(w, x, rows, cols, 1)
}

fn scalar_dot_i8(lhs: &[i8], rhs: &[i8]) -> CoreResult<i32> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::InvalidLayout("scalar_dot_i8 length mismatch"));
    }
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum())
}

pub fn dispatch_dot_f32(lhs: &[f32], rhs: &[f32]) -> CoreResult<f32> {
    (SimdKernelTable::for_host().dot_f32)(lhs, rhs)
}

pub fn dispatch_dot_i8(lhs: &[i8], rhs: &[i8]) -> CoreResult<i32> {
    (SimdKernelTable::for_host().dot_i8)(lhs, rhs)
}

pub fn dispatch_rmsnorm_f32(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    hidden: usize,
) -> CoreResult<Vec<f32>> {
    (SimdKernelTable::for_host().rmsnorm_f32)(x, weight, eps, hidden)
}

/// Dispatches `C[m, n] = A[m, k] * B[k, n]` using pre-transposed B + best host SIMD dot product.
pub fn dispatch_matmul_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> CoreResult<Vec<f32>> {
    if a.len() != m.saturating_mul(k) || b.len() != k.saturating_mul(n) {
        return Err(CoreError::InvalidLayout(
            "dispatch_matmul_f32 input slice length mismatch",
        ));
    }
    let table = SimdKernelTable::for_host();
    if n == 1 {
        return (table.gemv_f32)(a, b, m, k);
    }
    let mut bt = vec![0.0_f32; n * k];
    for p in 0..k {
        for col in 0..n {
            bt[col * k + p] = b[p * n + col];
        }
    }
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        let a_row = &a[row * k..(row + 1) * k];
        for col in 0..n {
            let b_col = &bt[col * k..(col + 1) * k];
            out[row * n + col] = (table.dot_f32)(a_row, b_col)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn all_four_simd_tiers_agree_within_fp32_tolerance() {
        let a: Vec<f32> = (0..3 * 67).map(|i| ((i as f32) * 0.09).sin()).collect();
        let b: Vec<f32> = (0..67 * 5).map(|i| ((i as f32) * 0.05).cos()).collect();
        let ref_out = tensvode_cpu_scalar::matmul_f32(&a, &b, 3, 67, 5).unwrap();
        let disp_out = dispatch_matmul_f32(&a, &b, 3, 67, 5).unwrap();
        for (u, v) in disp_out.iter().zip(ref_out.iter()) {
            assert!((u - v).abs() < 1e-4);
        }

        for tier in [
            SimdIsaTier::Scalar,
            SimdIsaTier::Neon,
            SimdIsaTier::Avx2Fma,
            SimdIsaTier::Avx512F,
        ] {
            let tbl = SimdKernelTable::for_tier(tier);
            let d = (tbl.dot_f32)(&a[..67], &b[..67]).unwrap();
            let d_ref =
                (SimdKernelTable::for_tier(SimdIsaTier::Scalar).dot_f32)(&a[..67], &b[..67])
                    .unwrap();
            assert!((d - d_ref).abs() < 1e-4, "tier={tier:?}");
        }
    }
}
