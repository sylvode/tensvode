//! `tensvode-cpu-neon` — ARMv8.2+ / Apple Silicon NEON `float32x4_t` & `int8x16_t` vectorized microkernels.
//!
//! Uses `core::arch::aarch64` intrinsics on `aarch64` targets and an isomorphic 4-lane FMA accumulator model on non-ARM targets.
#![cfg_attr(target_arch = "aarch64", allow(unsafe_code))]

use tensvode_core_error::{CoreError, CoreResult};

/// Returns `true` when compiled for `aarch64` where Advanced SIMD (NEON) is baseline mandatory.
#[must_use]
pub const fn is_supported() -> bool {
    cfg!(target_arch = "aarch64")
}

/// Computes `sum_i lhs[i] * rhs[i]` using 4-lane NEON `vfmaq_f32` accumulators.
pub fn dot_f32(lhs: &[f32], rhs: &[f32]) -> CoreResult<f32> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::InvalidLayout("cpu-neon dot_f32 length mismatch"));
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on all `aarch64` targets and `lhs.len() == rhs.len()`.
        Ok(unsafe { neon_dot_f32_impl(lhs, rhs) })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        Ok(portable_4lane_dot_f32(lhs, rhs))
    }
}

/// Computes `y[i] += alpha * x[i]` using 4-lane NEON `vfmaq_n_f32` semantics.
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) -> CoreResult<()> {
    if x.len() != y.len() {
        return Err(CoreError::InvalidLayout(
            "cpu-neon axpy_f32 length mismatch",
        ));
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on `aarch64` and `x.len() == y.len()`.
        unsafe { neon_axpy_f32_impl(alpha, x, y) };
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = xi.mul_add(alpha, *yi);
        }
        Ok(())
    }
}

/// Computes `y[m] = W[m, k] * x[k]` via 4-lane NEON dot products.
pub fn gemv_f32(w: &[f32], x: &[f32], rows: usize, cols: usize) -> CoreResult<Vec<f32>> {
    if w.len() != rows.saturating_mul(cols) || x.len() != cols {
        return Err(CoreError::InvalidLayout("cpu-neon gemv_f32 shape mismatch"));
    }
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_f32(&w[r * cols..(r + 1) * cols], x)?;
    }
    Ok(out)
}

/// Vectorized RMSNorm over `[rows, hidden]` using 4-lane NEON reduction.
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> CoreResult<Vec<f32>> {
    if hidden == 0 || x.len() % hidden != 0 || weight.len() != hidden {
        return Err(CoreError::InvalidLayout(
            "cpu-neon rmsnorm_f32 dimension mismatch",
        ));
    }
    let rows = x.len() / hidden;
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        let sq = dot_f32(row, row)?;
        let inv_rms = 1.0_f32 / ((sq / (hidden as f32)) + eps).sqrt();
        let dst = &mut out[r * hidden..(r + 1) * hidden];
        for i in 0..hidden {
            dst[i] = row[i] * inv_rms * weight[i];
        }
    }
    Ok(out)
}

/// Signed 8-bit integer dot product matching ARMv8.2 `SDOT` (`vdotq_s32`) 4-way byte accumulation semantics.
pub fn dot_i8(lhs: &[i8], rhs: &[i8]) -> CoreResult<i32> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::InvalidLayout("cpu-neon dot_i8 length mismatch"));
    }
    let mut acc = [0_i32; 4];
    let chunks = lhs.len() / 16;
    for c in 0..chunks {
        let base = c * 16;
        for (lane, acc_slot) in acc.iter_mut().enumerate() {
            let lbase = base + lane * 4;
            let sdot = i32::from(lhs[lbase]) * i32::from(rhs[lbase])
                + i32::from(lhs[lbase + 1]) * i32::from(rhs[lbase + 1])
                + i32::from(lhs[lbase + 2]) * i32::from(rhs[lbase + 2])
                + i32::from(lhs[lbase + 3]) * i32::from(rhs[lbase + 3]);
            *acc_slot += sdot;
        }
    }
    let mut total = acc[0] + acc[1] + acc[2] + acc[3];
    for i in (chunks * 16)..lhs.len() {
        total += i32::from(lhs[i]) * i32::from(rhs[i]);
    }
    Ok(total)
}

#[cfg(not(target_arch = "aarch64"))]
fn portable_4lane_dot_f32(lhs: &[f32], rhs: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 4];
    let chunks = lhs.len() / 4;
    for c in 0..chunks {
        let b = c * 4;
        lanes[0] = lhs[b].mul_add(rhs[b], lanes[0]);
        lanes[1] = lhs[b + 1].mul_add(rhs[b + 1], lanes[1]);
        lanes[2] = lhs[b + 2].mul_add(rhs[b + 2], lanes[2]);
        lanes[3] = lhs[b + 3].mul_add(rhs[b + 3], lanes[3]);
    }
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for i in (chunks * 4)..lhs.len() {
        sum = lhs[i].mul_add(rhs[i], sum);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_dot_f32_impl(lhs: &[f32], rhs: &[f32]) -> f32 {
    use core::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let len = lhs.len();
    let pa = lhs.as_ptr();
    let pb = rhs.as_ptr();
    // SAFETY: NEON is baseline mandatory on `aarch64`.
    let mut acc0 = unsafe { vdupq_n_f32(0.0) };
    // SAFETY: NEON is baseline mandatory on `aarch64`.
    let mut acc1 = unsafe { vdupq_n_f32(0.0) };
    let mut i = 0;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, so two 4-float loads from `pa` and `pb` are valid.
        unsafe {
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        }
        i += 8;
    }
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        unsafe {
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        }
        i += 4;
    }
    // SAFETY: NEON is baseline mandatory on `aarch64`.
    let mut sum = unsafe { vaddvq_f32(vaddq_f32(acc0, acc1)) };
    while i < len {
        sum = lhs[i].mul_add(rhs[i], sum);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_axpy_f32_impl(alpha: f32, x: &[f32], y: &mut [f32]) {
    use core::arch::aarch64::{vfmaq_n_f32, vld1q_f32, vst1q_f32};
    let len = x.len();
    let px = x.as_ptr();
    let py = y.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len`, and `x` and `y` do not alias.
        unsafe {
            let vx = vld1q_f32(px.add(i));
            let vy = vld1q_f32(py.add(i));
            vst1q_f32(py.add(i), vfmaq_n_f32(vy, vx, alpha));
        }
        i += 4;
    }
    while i < len {
        y[i] = x[i].mul_add(alpha, y[i]);
        i += 1;
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn neon_4lane_kernels_match_scalar_reference() {
        let a: Vec<f32> = (0..45).map(|i| (i as f32) * 0.04 - 0.8).collect();
        let b: Vec<f32> = (0..45).map(|i| ((i as f32) * 0.2).cos()).collect();
        let d = dot_f32(&a, &b).unwrap();
        let d_ref = tensvode_cpu_scalar::matmul_f32(&a, &b, 1, 45, 1).unwrap()[0];
        assert!((d - d_ref).abs() < 1e-5);

        let qa: Vec<i8> = (0..35).map(|i| (i as i8) - 17).collect();
        let qb: Vec<i8> = (0..35).map(|i| 15 - (i as i8)).collect();
        let sdot = dot_i8(&qa, &qb).unwrap();
        let sref: i32 = qa
            .iter()
            .zip(qb.iter())
            .map(|(&u, &v)| i32::from(u) * i32::from(v))
            .sum();
        assert_eq!(sdot, sref);
    }
}
