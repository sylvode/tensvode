//! `tensvode-cpu-avx2` — x86_64 AVX2 + FMA vectorized microkernels (`f32x8` & `i8x16`) with scalar tail handling.
//!
//! Narrow `#![allow(unsafe_code)]` exemption strictly encapsulating hardware SIMD intrinsics
#![allow(unsafe_code)]

use tensvode_core_error::{CoreError, CoreResult};

/// Returns `true` when the current x86_64 CPU supports both `AVX2` and `FMA`.
#[must_use]
pub fn is_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Computes `sum_i lhs[i] * rhs[i]` using 4x unrolled 256-bit AVX2+FMA accumulators when available.
pub fn dot_f32(lhs: &[f32], rhs: &[f32]) -> CoreResult<f32> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::InvalidLayout("cpu-avx2 dot_f32 length mismatch"));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_supported() {
            // SAFETY: `is_supported()` verified runtime AVX2 + FMA support, and `lhs.len() == rhs.len()`.
            return Ok(unsafe { avx2_dot_f32_impl(lhs, rhs) });
        }
    }
    Ok(scalar_dot_f32(lhs, rhs))
}

/// Computes `y[i] += alpha * x[i]` in place using AVX2+FMA.
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) -> CoreResult<()> {
    if x.len() != y.len() {
        return Err(CoreError::InvalidLayout(
            "cpu-avx2 axpy_f32 length mismatch",
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_supported() {
            // SAFETY: `is_supported()` verified runtime AVX2 + FMA support, and `x.len() == y.len()`.
            unsafe { avx2_axpy_f32_impl(alpha, x, y) };
            return Ok(());
        }
    }
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = xi.mul_add(alpha, *yi);
    }
    Ok(())
}

/// Computes matrix-vector product `y[m] = W[m, k] * x[k]` (`W` row-major `[rows, cols]`).
pub fn gemv_f32(w: &[f32], x: &[f32], rows: usize, cols: usize) -> CoreResult<Vec<f32>> {
    if w.len() != rows.saturating_mul(cols) || x.len() != cols {
        return Err(CoreError::InvalidLayout("cpu-avx2 gemv_f32 shape mismatch"));
    }
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let row_slice = &w[r * cols..(r + 1) * cols];
        *slot = dot_f32(row_slice, x)?;
    }
    Ok(out)
}

/// Vectorized RMSNorm over `[rows, hidden]` using AVX2 sum-of-squares and fused scale*weight multiply.
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> CoreResult<Vec<f32>> {
    if hidden == 0 || x.len() % hidden != 0 || weight.len() != hidden {
        return Err(CoreError::InvalidLayout(
            "cpu-avx2 rmsnorm_f32 dimension mismatch",
        ));
    }
    let rows = x.len() / hidden;
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        let sq_sum = dot_f32(row, row)?;
        let inv_rms = 1.0_f32 / ((sq_sum / (hidden as f32)) + eps).sqrt();
        let dst = &mut out[r * hidden..(r + 1) * hidden];
        #[cfg(target_arch = "x86_64")]
        if is_supported() {
            // SAFETY: `is_supported()` verified AVX2+FMA; `row`, `weight`, and `dst` all have length `hidden`.
            unsafe { avx2_scale_weight_f32_impl(row, weight, inv_rms, dst) };
            continue;
        }
        for i in 0..hidden {
            dst[i] = row[i] * inv_rms * weight[i];
        }
    }
    Ok(out)
}

/// Computes exact signed 8-bit integer dot product `sum_i i32::from(a[i]) * i32::from(b[i])` using AVX2 `vpmaddwd`.
pub fn dot_i8(lhs: &[i8], rhs: &[i8]) -> CoreResult<i32> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::InvalidLayout("cpu-avx2 dot_i8 length mismatch"));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_supported() {
            // SAFETY: `is_supported()` verified runtime AVX2 support and slice lengths match.
            return Ok(unsafe { avx2_dot_i8_impl(lhs, rhs) });
        }
    }
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum())
}

/// Elementwise SwiGLU `out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]`.
pub fn swiglu_f32(gate: &[f32], up: &[f32]) -> CoreResult<Vec<f32>> {
    if gate.len() != up.len() {
        return Err(CoreError::InvalidLayout(
            "cpu-avx2 swiglu_f32 length mismatch",
        ));
    }
    let mut out = vec![0.0_f32; gate.len()];
    for i in 0..gate.len() {
        let g = gate[i];
        let silu = g / (1.0 + (-g).exp());
        out[i] = silu * up[i];
    }
    Ok(out)
}

fn scalar_dot_f32(lhs: &[f32], rhs: &[f32]) -> f32 {
    let mut acc = 0.0_f64;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        acc += f64::from(a) * f64::from(b);
    }
    acc as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unused_unsafe)]
unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps,
    };
    // SAFETY: Caller enabled `avx2,fma` target features; register-only shuffle and horizontal add.
    unsafe {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehl_ps(sum128, sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_shuffle_ps(sums, sums, 1);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_f32_impl(lhs: &[f32], rhs: &[f32]) -> f32 {
    use core::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
    let len = lhs.len();
    let pa = lhs.as_ptr();
    let pb = rhs.as_ptr();
    let mut i = 0;

    // SAFETY: All intrinsics below execute with `avx2,fma` verified and explicit bounds guards `i + 32 <= len` / `i + 8 <= len`.
    let mut sum = unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        while i + 32 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
                acc3,
            );
            i += 32;
        }

        while i + 8 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            i += 8;
        }

        let merged = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        hsum256_ps(merged)
    };
    while i < len {
        sum = lhs[i].mul_add(rhs[i], sum);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_axpy_f32_impl(alpha: f32, x: &[f32], y: &mut [f32]) {
    use core::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let len = x.len();
    let px = x.as_ptr();
    let py = y.as_mut_ptr();
    let mut i = 0;
    // SAFETY: `avx2,fma` verified; `i + 8 <= len` guarantees 32-byte unaligned loads/stores stay in bounds.
    unsafe {
        let valpha = _mm256_set1_ps(alpha);
        while i + 8 <= len {
            let vx = _mm256_loadu_ps(px.add(i));
            let vy = _mm256_loadu_ps(py.add(i));
            _mm256_storeu_ps(py.add(i), _mm256_fmadd_ps(valpha, vx, vy));
            i += 8;
        }
    }
    while i < len {
        y[i] = x[i].mul_add(alpha, y[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_scale_weight_f32_impl(row: &[f32], weight: &[f32], inv_rms: f32, dst: &mut [f32]) {
    use core::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let len = row.len();
    let mut i = 0;
    // SAFETY: `row`, `weight`, and `dst` all have exact length `len` and `i + 8 <= len`.
    unsafe {
        let vs = _mm256_set1_ps(inv_rms);
        while i + 8 <= len {
            let vr = _mm256_loadu_ps(row.as_ptr().add(i));
            let vw = _mm256_loadu_ps(weight.as_ptr().add(i));
            let prod = _mm256_mul_ps(_mm256_mul_ps(vr, vs), vw);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), prod);
            i += 8;
        }
    }
    while i < len {
        dst[i] = row[i] * inv_rms * weight[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_i8_impl(lhs: &[i8], rhs: &[i8]) -> i32 {
    use core::arch::x86_64::{
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_shuffle_epi32, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16,
        _mm256_setzero_si256,
    };
    let len = lhs.len();
    let pa = lhs.as_ptr();
    let pb = rhs.as_ptr();
    let mut i = 0;
    // SAFETY: `avx2` verified; `i + 16 <= len` ensures 16-byte loads from `pa` and `pb` are strictly in-bounds.
    let mut total = unsafe {
        let mut acc = _mm256_setzero_si256();
        while i + 16 <= len {
            let va8 = _mm_loadu_si128(pa.add(i).cast());
            let vb8 = _mm_loadu_si128(pb.add(i).cast());
            let va16 = _mm256_cvtepi8_epi16(va8);
            let vb16 = _mm256_cvtepi8_epi16(vb8);
            let prod32 = _mm256_madd_epi16(va16, vb16);
            acc = _mm256_add_epi32(acc, prod32);
            i += 16;
        }
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256(acc, 1);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
        let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01));
        _mm_cvtsi128_si32(s3)
    };
    while i < len {
        total += i32::from(lhs[i]) * i32::from(rhs[i]);
        i += 1;
    }
    total
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn avx2_dot_gemv_rmsnorm_and_i8_match_scalar_across_tail_lengths() {
        for n in [1_usize, 7, 8, 31, 32, 73, 259] {
            let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).cos()).collect();
            let got = dot_f32(&a, &b).unwrap();
            let truth = tensvode_cpu_scalar::matmul_f32(&a, &b, 1, n, 1).unwrap()[0];
            assert!((got - truth).abs() < 1e-4, "n={n} got={got} truth={truth}");

            let mut y = b.clone();
            axpy_f32(-0.75, &a, &mut y).unwrap();
            for i in 0..n {
                assert!((y[i] - (b[i] - 0.75 * a[i])).abs() < 1e-5);
            }
        }

        let w: Vec<f32> = (0..3 * 37).map(|i| (i as f32 - 50.0) * 0.02).collect();
        let x: Vec<f32> = (0..37).map(|i| (i as f32) * 0.05).collect();
        let y_avx = gemv_f32(&w, &x, 3, 37).unwrap();
        let y_ref = tensvode_cpu_scalar::matmul_f32(&w, &x, 3, 37, 1).unwrap();
        for (u, v) in y_avx.iter().zip(y_ref.iter()) {
            assert!((u - v).abs() < 1e-4);
        }

        let rn_avx = rmsnorm_f32(&w, &x, 1e-5, 37).unwrap();
        let rn_ref = tensvode_cpu_scalar::rmsnorm_f32(&w, &x, 1e-5, 37).unwrap();
        for (u, v) in rn_avx.iter().zip(rn_ref.iter()) {
            assert!((u - v).abs() < 1e-5);
        }

        let qa: Vec<i8> = (0..67_i32).map(|i| ((i % 41) - 20) as i8).collect();
        let qb: Vec<i8> = (0..67_i32).map(|i| ((i * 3 % 53) - 26) as i8).collect();
        let qi = dot_i8(&qa, &qb).unwrap();
        let qi_ref: i32 = qa
            .iter()
            .zip(qb.iter())
            .map(|(&u, &v)| i32::from(u) * i32::from(v))
            .sum();
        assert_eq!(qi, qi_ref);
    }
}
