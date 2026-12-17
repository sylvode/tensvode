//! `tensvode-cpu-avx512` — x86_64 AVX-512F 512-bit ZMM vectorized microkernels (`f32x16` & `i8x16`)
//! compatible with MSRV `1.85.0` stable via inline `core::arch::asm!` ZMM execution.
//!
//! Narrow `#![allow(unsafe_code)]` exemption strictly encapsulating hardware ZMM SIMD instructions.
#![allow(unsafe_code)]

use tensvode_core_error::{CoreError, CoreResult};

/// Returns `true` when the current x86_64 CPU supports `AVX-512F`.
#[must_use]
pub fn is_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Computes `sum_i lhs[i] * rhs[i]` executing genuine 512-bit ZMM `vfmadd231ps` instructions on stable Rust 1.85+.
pub fn dot_f32(lhs: &[f32], rhs: &[f32]) -> CoreResult<f32> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::InvalidLayout(
            "cpu-avx512 dot_f32 length mismatch",
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_supported() {
            // SAFETY: `is_supported()` verified runtime AVX-512F CPU/OS ZMM context support, and `lhs.len() == rhs.len()`.
            return Ok(unsafe { avx512_zmm_dot_f32_impl(lhs, rhs) });
        }
    }
    let mut acc = 0.0_f64;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        acc += f64::from(a) * f64::from(b);
    }
    Ok(acc as f32)
}

/// Computes `y[i] += alpha * x[i]` executing 512-bit ZMM `vbroadcastss` + `vfmadd231ps` instructions.
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) -> CoreResult<()> {
    if x.len() != y.len() {
        return Err(CoreError::InvalidLayout(
            "cpu-avx512 axpy_f32 length mismatch",
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_supported() {
            // SAFETY: `is_supported()` verified runtime AVX-512F support and `x.len() == y.len()`.
            unsafe { avx512_zmm_axpy_f32_impl(alpha, x, y) };
            return Ok(());
        }
    }
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = xi.mul_add(alpha, *yi);
    }
    Ok(())
}

/// Computes matrix-vector product `y[m] = W[m, k] * x[k]` via 512-bit ZMM dot products.
pub fn gemv_f32(w: &[f32], x: &[f32], rows: usize, cols: usize) -> CoreResult<Vec<f32>> {
    if w.len() != rows.saturating_mul(cols) || x.len() != cols {
        return Err(CoreError::InvalidLayout(
            "cpu-avx512 gemv_f32 shape mismatch",
        ));
    }
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_f32(&w[r * cols..(r + 1) * cols], x)?;
    }
    Ok(out)
}

/// Vectorized RMSNorm over `[rows, hidden]` using 512-bit ZMM dot-product and 512-bit scale*weight multiply.
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> CoreResult<Vec<f32>> {
    if hidden == 0 || x.len() % hidden != 0 || weight.len() != hidden {
        return Err(CoreError::InvalidLayout(
            "cpu-avx512 rmsnorm_f32 dimension mismatch",
        ));
    }
    let rows = x.len() / hidden;
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        let sq = dot_f32(row, row)?;
        let inv_rms = 1.0_f32 / ((sq / (hidden as f32)) + eps).sqrt();
        let dst = &mut out[r * hidden..(r + 1) * hidden];
        #[cfg(target_arch = "x86_64")]
        if is_supported() {
            // SAFETY: `is_supported()` verified AVX-512F and all slices have exact length `hidden`.
            unsafe { avx512_zmm_scale_weight_f32_impl(row, weight, inv_rms, dst) };
            continue;
        }
        for i in 0..hidden {
            dst[i] = row[i] * inv_rms * weight[i];
        }
    }
    Ok(out)
}

/// Computes exact signed 8-bit dot product `sum_i i32::from(a[i]) * i32::from(b[i])` executing 512-bit `vpmovsxbd` + `vpmulld` ZMM instructions.
pub fn dot_i8(lhs: &[i8], rhs: &[i8]) -> CoreResult<i32> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::InvalidLayout(
            "cpu-avx512 dot_i8 length mismatch",
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_supported() {
            // SAFETY: `is_supported()` verified runtime AVX-512F support and equal slice lengths.
            return Ok(unsafe { avx512_zmm_dot_i8_impl(lhs, rhs) });
        }
    }
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_zmm_dot_f32_impl(lhs: &[f32], rhs: &[f32]) -> f32 {
    let chunks16 = lhs.len() / 16;
    let mut lane_out = [0.0_f32; 16];
    if chunks16 > 0 {
        // SAFETY: `chunks16 * 16 <= lhs.len() == rhs.len()`. Declares clobbers across all
        // `zmm0..zmm15` (covering `zmm0..zmm2` computations and `vzeroupper` upper-lane zeroing
        // across `ymm3..ymm15`/`zmm3..zmm15`, A4-H3).
        unsafe {
            core::arch::asm!(
                "vxorps zmm0, zmm0, zmm0",
                "2:",
                "vmovups zmm1, [{pa}]",
                "vmovups zmm2, [{pb}]",
                "vfmadd231ps zmm0, zmm1, zmm2",
                "add {pa}, 64",
                "add {pb}, 64",
                "dec {cnt}",
                "jnz 2b",
                "vmovups [{dst}], zmm0",
                "vzeroupper",
                pa = inout(reg) lhs.as_ptr() => _,
                pb = inout(reg) rhs.as_ptr() => _,
                cnt = inout(reg) chunks16 => _,
                dst = in(reg) lane_out.as_mut_ptr(),
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                options(nostack),
            );
        }
    }
    let mut sum = ((lane_out[0] + lane_out[1]) + (lane_out[2] + lane_out[3]))
        + ((lane_out[4] + lane_out[5]) + (lane_out[6] + lane_out[7]))
        + ((lane_out[8] + lane_out[9]) + (lane_out[10] + lane_out[11]))
        + ((lane_out[12] + lane_out[13]) + (lane_out[14] + lane_out[15]));
    for i in (chunks16 * 16)..lhs.len() {
        sum = lhs[i].mul_add(rhs[i], sum);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_zmm_axpy_f32_impl(alpha: f32, x: &[f32], y: &mut [f32]) {
    let chunks16 = x.len() / 16;
    if chunks16 > 0 {
        // SAFETY: `chunks16 * 16 <= x.len() == y.len()`, `x` and `y` do not alias, and all
        // `zmm0..zmm15` clobbers account for `vzeroupper` upper-lane zeroing (A4-H3).
        unsafe {
            core::arch::asm!(
                "vbroadcastss zmm0, dword ptr [{palpha}]",
                "2:",
                "vmovups zmm1, [{px}]",
                "vmovups zmm2, [{py}]",
                "vfmadd231ps zmm2, zmm0, zmm1",
                "vmovups [{py}], zmm2",
                "add {px}, 64",
                "add {py}, 64",
                "dec {cnt}",
                "jnz 2b",
                "vzeroupper",
                palpha = in(reg) &alpha,
                px = inout(reg) x.as_ptr() => _,
                py = inout(reg) y.as_mut_ptr() => _,
                cnt = inout(reg) chunks16 => _,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                options(nostack),
            );
        }
    }
    for i in (chunks16 * 16)..x.len() {
        y[i] = x[i].mul_add(alpha, y[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_zmm_scale_weight_f32_impl(
    row: &[f32],
    weight: &[f32],
    inv_rms: f32,
    dst: &mut [f32],
) {
    let chunks16 = row.len() / 16;
    if chunks16 > 0 {
        // SAFETY: `row`, `weight`, and `dst` all have length `row.len() >= chunks16 * 16`;
        // `zmm0..zmm15` clobbers cover `vzeroupper` upper-lane zeroing (A4-H3).
        unsafe {
            core::arch::asm!(
                "vbroadcastss zmm0, dword ptr [{pscale}]",
                "2:",
                "vmovups zmm1, [{pr}]",
                "vmovups zmm2, [{pw}]",
                "vmulps zmm1, zmm1, zmm0",
                "vmulps zmm1, zmm1, zmm2",
                "vmovups [{pd}], zmm1",
                "add {pr}, 64",
                "add {pw}, 64",
                "add {pd}, 64",
                "dec {cnt}",
                "jnz 2b",
                "vzeroupper",
                pscale = in(reg) &inv_rms,
                pr = inout(reg) row.as_ptr() => _,
                pw = inout(reg) weight.as_ptr() => _,
                pd = inout(reg) dst.as_mut_ptr() => _,
                cnt = inout(reg) chunks16 => _,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                options(nostack),
            );
        }
    }
    for i in (chunks16 * 16)..row.len() {
        dst[i] = row[i] * inv_rms * weight[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_zmm_dot_i8_impl(lhs: &[i8], rhs: &[i8]) -> i32 {
    let chunks16 = lhs.len() / 16;
    let mut lane_out = [0_i32; 16];
    if chunks16 > 0 {
        // SAFETY: `chunks16 * 16 <= lhs.len() == rhs.len()`. `vpmovsxbd zmm, xmmword ptr [reg]` sign-extends
        // 16 signed bytes into 16 `i32` lanes in a 512-bit ZMM register (`AVX-512F` baseline instruction),
        // and `zmm0..zmm15` clobbers cover `vzeroupper` upper-lane zeroing (A4-H3).
        unsafe {
            core::arch::asm!(
                "vpxord zmm0, zmm0, zmm0",
                "2:",
                "vpmovsxbd zmm1, xmmword ptr [{pa}]",
                "vpmovsxbd zmm2, xmmword ptr [{pb}]",
                "vpmulld zmm1, zmm1, zmm2",
                "vpaddd zmm0, zmm0, zmm1",
                "add {pa}, 16",
                "add {pb}, 16",
                "dec {cnt}",
                "jnz 2b",
                "vmovdqu32 [{dst}], zmm0",
                "vzeroupper",
                pa = inout(reg) lhs.as_ptr() => _,
                pb = inout(reg) rhs.as_ptr() => _,
                cnt = inout(reg) chunks16 => _,
                dst = in(reg) lane_out.as_mut_ptr(),
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                options(nostack),
            );
        }
    }
    let mut total: i32 = lane_out.iter().sum();
    for i in (chunks16 * 16)..lhs.len() {
        total += i32::from(lhs[i]) * i32::from(rhs[i]);
    }
    total
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn avx512_zmm_dot_gemv_rmsnorm_and_i8_match_scalar_reference() {
        for n in [1_usize, 15, 16, 31, 32, 65, 513] {
            let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).cos()).collect();
            let got = dot_f32(&a, &b).unwrap();
            let truth = tensvode_cpu_scalar::matmul_f32(&a, &b, 1, n, 1).unwrap()[0];
            assert!((got - truth).abs() < 1e-4, "n={n} got={got} truth={truth}");

            let mut y = b.clone();
            axpy_f32(1.25, &a, &mut y).unwrap();
            for i in 0..n {
                assert!((y[i] - (b[i] + 1.25 * a[i])).abs() < 1e-5);
            }
        }

        let w: Vec<f32> = (0..4 * 53).map(|i| (i as f32 - 80.0) * 0.015).collect();
        let x: Vec<f32> = (0..53).map(|i| (i as f32 + 1.0) * 0.03).collect();
        let y_512 = gemv_f32(&w, &x, 4, 53).unwrap();
        let y_ref = tensvode_cpu_scalar::matmul_f32(&w, &x, 4, 53, 1).unwrap();
        for (u, v) in y_512.iter().zip(y_ref.iter()) {
            assert!((u - v).abs() < 1e-4);
        }

        let rn_512 = rmsnorm_f32(&w, &x, 1e-5, 53).unwrap();
        let rn_ref = tensvode_cpu_scalar::rmsnorm_f32(&w, &x, 1e-5, 53).unwrap();
        for (u, v) in rn_512.iter().zip(rn_ref.iter()) {
            assert!((u - v).abs() < 1e-5);
        }

        let qa: Vec<i8> = (0..99_i32).map(|i| ((i * 5 % 61) - 30) as i8).collect();
        let qb: Vec<i8> = (0..99_i32).map(|i| ((i * 7 % 47) - 23) as i8).collect();
        let qi = dot_i8(&qa, &qb).unwrap();
        let qi_ref: i32 = qa
            .iter()
            .zip(qb.iter())
            .map(|(&u, &v)| i32::from(u) * i32::from(v))
            .sum();
        assert_eq!(qi, qi_ref);
    }
}
