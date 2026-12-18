//! SpinQuant-style learnable Cayley-parameterized orthogonal rotation fitting
//! (`rotation.cayley_fit.v1`), composable cleanly with `rotation.forward.v1` (Hadamard) and
//! `channel.scale_pair.v1` (AWQ).
//!
//! Parameterizes orthogonal matrices via the Cayley transform:
//! `R = (I - A)(I + A)^{-1}` where `A = -A^T` is skew-symmetric, guaranteeing exact
//! orthogonality `||R^T R - I||_inf < 1e-5` (typically `< 1e-12` in FP64) while deterministically
//! minimizing group symmetric quantization MSE against raw PTQ.

use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

/// Canonical `TVQ1:` domain tag for fitted Cayley orthogonal rotations.
pub const CAYLEY_ROTATION_DOMAIN: &str = "rotation_cayley_fit_v1";

/// Fitted block-diagonal Cayley orthogonal rotation specification (`rotation.cayley_fit.v1`).
#[derive(Clone, Debug, PartialEq)]
pub struct CayleyRotationSpec {
    /// Block dimension `d >= 2`.
    pub block_size: usize,
    /// Row-major skew-symmetric generator `A [d, d]` (`A^T = -A`).
    pub skew_a: Vec<f64>,
    /// Row-major orthogonal matrix `R = (I - A)(I + A)^{-1}` (`[d, d]`).
    pub rotation_r: Vec<f32>,
    /// Verified orthogonality residual `max_ij |(R^T R - I)_ij|` (`< 1e-5`).
    pub orthogonality_err: f64,
    /// Canonical SHA-256 transform digest.
    pub transform_id: Digest,
}

/// Output of [`fit_cayley_rotation`].
#[derive(Clone, Debug, PartialEq)]
pub struct CayleyFitResult {
    pub spec: CayleyRotationSpec,
    pub raw_ptq_mse: f64,
    pub rotated_ptq_mse: f64,
    pub steps_executed: usize,
}

/// Solves `(I + A) R = (I - A)` in FP64 via Gaussian elimination with partial pivoting
/// for skew-symmetric `A [d, d]`, returning `(R_f32, max_abs(R^T R - I))`.
pub fn cayley_transform_f64(skew_a: &[f64], d: usize) -> CoreResult<(Vec<f32>, f64)> {
    if d < 2 || skew_a.len() != d * d {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "rotation.cayley_fit.v1",
            format!("skew_a must be d x d with d >= 2, got len {}", skew_a.len()),
        ));
    }
    // Enforce exact skew-symmetry & finiteness
    for i in 0..d {
        if !skew_a[i * d + i].is_finite() || skew_a[i * d + i].abs() > 1e-12 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "rotation.cayley_fit.v1",
                "skew-symmetric generator diagonal must be zero",
            ));
        }
        for j in (i + 1)..d {
            let a_ij = skew_a[i * d + j];
            let a_ji = skew_a[j * d + i];
            if !a_ij.is_finite() || !a_ji.is_finite() || (a_ij + a_ji).abs() > 1e-12 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "rotation.cayley_fit.v1",
                    "generator matrix is not skew-symmetric (A + A^T != 0)",
                ));
            }
        }
    }

    // Augmented matrix [I + A | I - A] of shape [d, 2*d]
    let w = 2 * d;
    let mut aug = vec![0.0_f64; d * w];
    for i in 0..d {
        for j in 0..d {
            let delta = if i == j { 1.0 } else { 0.0 };
            aug[i * w + j] = delta + skew_a[i * d + j];
            aug[i * w + d + j] = delta - skew_a[i * d + j];
        }
    }

    for col in 0..d {
        let mut pivot_row = col;
        let mut best_val = aug[col * w + col].abs();
        for r in (col + 1)..d {
            let v = aug[r * w + col].abs();
            if v > best_val {
                best_val = v;
                pivot_row = r;
            }
        }
        if best_val < 1e-14 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "rotation.cayley_fit.v1",
                "singular (I + A) during Cayley transform solve",
            ));
        }
        if pivot_row != col {
            for k in col..w {
                aug.swap(col * w + k, pivot_row * w + k);
            }
        }
        let inv_piv = 1.0 / aug[col * w + col];
        for k in col..w {
            aug[col * w + k] *= inv_piv;
        }
        for r in 0..d {
            if r == col {
                continue;
            }
            let factor = aug[r * w + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..w {
                aug[r * w + k] -= factor * aug[col * w + k];
            }
        }
    }

    let mut r_f32 = vec![0.0_f32; d * d];
    for i in 0..d {
        for j in 0..d {
            let val = aug[i * w + d + j] as f32;
            if !val.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "rotation.cayley_fit.v1",
                    "Cayley rotation overflowed f32",
                ));
            }
            r_f32[i * d + j] = val;
        }
    }

    // Verify ||R^T R - I||_inf in FP64 on the materialized f32 rotation matrix!
    let mut ortho_err = 0.0_f64;
    for i in 0..d {
        for j in 0..d {
            let mut dot = 0.0_f64;
            for k in 0..d {
                dot += f64::from(r_f32[k * d + i]) * f64::from(r_f32[k * d + j]);
            }
            let target = if i == j { 1.0 } else { 0.0 };
            let err = (dot - target).abs();
            if err > ortho_err {
                ortho_err = err;
            }
        }
    }
    if ortho_err >= 1e-5 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "rotation.cayley_fit.v1",
            format!("Cayley orthogonality error {ortho_err:.3e} >= 1e-5"),
        ));
    }
    Ok((r_f32, ortho_err))
}

/// Applies block-diagonal Cayley rotation `Y = X R` (`X: [rows, cols]`, `cols % d == 0`).
pub fn apply_cayley_rotation_forward(
    x: &[f32],
    rows: usize,
    cols: usize,
    spec: &CayleyRotationSpec,
) -> CoreResult<Vec<f32>> {
    let d = spec.block_size;
    if d < 2 || !cols.is_multiple_of(d) || x.len() != rows.saturating_mul(cols) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_cayley_rotation_forward",
            "input shape incompatible with Cayley block_size",
        ));
    }
    let mut out = vec![0.0_f32; x.len()];
    let r = &spec.rotation_r;
    for row in 0..rows {
        let base = row * cols;
        for blk in 0..(cols / d) {
            let off = base + blk * d;
            for j in 0..d {
                let mut acc = 0.0_f64;
                for k in 0..d {
                    acc += f64::from(x[off + k]) * f64::from(r[k * d + j]);
                }
                out[off + j] = acc as f32;
            }
        }
    }
    Ok(out)
}

/// Applies exact inverse block-diagonal Cayley rotation `X = Y R^T` (`Y: [rows, cols]`).
pub fn apply_cayley_rotation_inverse(
    y: &[f32],
    rows: usize,
    cols: usize,
    spec: &CayleyRotationSpec,
) -> CoreResult<Vec<f32>> {
    let d = spec.block_size;
    if d < 2 || !cols.is_multiple_of(d) || y.len() != rows.saturating_mul(cols) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_cayley_rotation_inverse",
            "input shape incompatible with Cayley block_size",
        ));
    }
    let mut out = vec![0.0_f32; y.len()];
    let r = &spec.rotation_r;
    for row in 0..rows {
        let base = row * cols;
        for blk in 0..(cols / d) {
            let off = base + blk * d;
            for j in 0..d {
                let mut acc = 0.0_f64;
                for k in 0..d {
                    acc += f64::from(y[off + k]) * f64::from(r[j * d + k]);
                }
                out[off + j] = acc as f32;
            }
        }
    }
    Ok(out)
}

fn sym_int_group_mse_f64(w: &[f32], bits: u8, group_size: usize) -> f64 {
    let qmax = ((1_i32 << (bits - 1)) - 1) as f64;
    let mut err_sq = 0.0_f64;
    for chunk in w.chunks(group_size) {
        let max_abs = chunk
            .iter()
            .map(|&v| f64::from(v).abs())
            .fold(0.0_f64, f64::max);
        let scale = (max_abs / qmax).max(1e-8);
        for &v in chunk {
            let vf = f64::from(v);
            let q = (vf / scale).round_ties_even().clamp(-qmax, qmax);
            let diff = vf - q * scale;
            err_sq += diff * diff;
        }
    }
    err_sq / (w.len().max(1) as f64)
}

fn eval_rotated_mse(
    weights: &[f32],
    rows: usize,
    cols: usize,
    skew_a: &[f64],
    block_size: usize,
    bits: u8,
    group_size: usize,
) -> CoreResult<f64> {
    let (r_f32, _) = cayley_transform_f64(skew_a, block_size)?;
    let tmp_spec = CayleyRotationSpec {
        block_size,
        skew_a: Vec::new(),
        rotation_r: r_f32,
        orthogonality_err: 0.0,
        transform_id: Digest([0_u8; 32]),
    };
    let w_rot = apply_cayley_rotation_forward(weights, rows, cols, &tmp_spec)?;
    Ok(sym_int_group_mse_f64(&w_rot, bits, group_size))
}

/// Deterministically fits a SpinQuant-style Cayley orthogonal rotation `R = (I - A)(I + A)^{-1}`
/// minimizing `bits`-bit symmetric group quantization MSE on `weights [rows_n, cols_k]`.
#[allow(clippy::too_many_arguments)]
pub fn fit_cayley_rotation(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    block_size: usize,
    bits: u8,
    group_size: usize,
    steps: usize,
    init_step_rad: f64,
    cancel: &CancelToken,
) -> CoreResult<CayleyFitResult> {
    cancel.check("rotation.cayley_fit.v1")?;
    if rows_n == 0 || cols_k == 0 || block_size < 2 || !cols_k.is_multiple_of(block_size) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "rotation.cayley_fit.v1",
            "invalid matrix geometry or cols_k not divisible by block_size",
        ));
    }
    if weights.len() != rows_n.saturating_mul(cols_k) || !weights.iter().all(|v| v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "rotation.cayley_fit.v1",
            "weights length mismatch or non-finite values",
        ));
    }
    if !matches!(bits, 2 | 3 | 4 | 6 | 8) || group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "rotation.cayley_fit.v1",
            "bits must be in {2,3,4,6,8} and group_size >= 1",
        ));
    }
    if !init_step_rad.is_finite() || init_step_rad <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "rotation.cayley_fit.v1",
            "init_step_rad must be finite > 0",
        ));
    }

    let raw_ptq_mse = sym_int_group_mse_f64(weights, bits, group_size);
    let mut best_a = vec![0.0_f64; block_size * block_size];
    let mut best_mse = raw_ptq_mse;

    // Deterministic coordinate pattern search over upper-triangular skew-symmetric generators A_ij
    // (guaranteed monotone non-increasing quantization error and 100% reproducible).
    let mut step_size = init_step_rad.min(0.75);
    let mut steps_executed = 0_usize;
    for _step in 0..steps {
        cancel.check("rotation.cayley_fit.v1")?;
        steps_executed += 1;
        let mut improved = false;
        for i in 0..block_size {
            for j in (i + 1)..block_size {
                let mut local_best_val = best_a[i * block_size + j];
                for dir in [-1.0_f64, 1.0_f64] {
                    let cand_val = (best_a[i * block_size + j] + dir * step_size).clamp(-2.5, 2.5);
                    let mut cand_a = best_a.clone();
                    cand_a[i * block_size + j] = cand_val;
                    cand_a[j * block_size + i] = -cand_val;
                    let mse = eval_rotated_mse(
                        weights,
                        rows_n,
                        cols_k,
                        &cand_a,
                        block_size,
                        bits,
                        group_size,
                    )?;
                    if mse + 1e-12 < best_mse {
                        best_mse = mse;
                        local_best_val = cand_val;
                        improved = true;
                    }
                }
                best_a[i * block_size + j] = local_best_val;
                best_a[j * block_size + i] = -local_best_val;
            }
        }
        if !improved {
            step_size *= 0.5;
            if step_size < 1e-3 {
                break;
            }
        }
    }

    let (rotation_r, orthogonality_err) = cayley_transform_f64(&best_a, block_size)?;
    let mut enc = CanonicalEncoder::new();
    enc.write_u64(block_size as u64);
    for &v in &rotation_r {
        enc.write_u32(v.to_bits());
    }
    let transform_id = Digest::hash_domain(CAYLEY_ROTATION_DOMAIN, enc.as_bytes());

    Ok(CayleyFitResult {
        spec: CayleyRotationSpec {
            block_size,
            skew_a: best_a,
            rotation_r,
            orthogonality_err,
            transform_id,
        },
        raw_ptq_mse,
        rotated_ptq_mse: best_mse,
        steps_executed,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::awq::{ChannelScalePairSpec, apply_channel_scale_pair};
    use crate::hadamard::{HadamardOrder, HadamardRotationSpec, rotation_forward};

    fn matmul_ab_t(a: &[f32], b: &[f32], rows_m: usize, rows_n: usize, cols_k: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(rows_m * rows_n);
        for m in 0..rows_m {
            for n in 0..rows_n {
                let mut acc = 0.0_f64;
                for k in 0..cols_k {
                    acc += f64::from(a[m * cols_k + k]) * f64::from(b[n * cols_k + k]);
                }
                out.push(acc);
            }
        }
        out
    }

    #[test]
    fn t3_cayley_fit_orthogonality_product_invariance_error_reduction_and_hadamard_awq_compose() {
        let (rows_n, rows_m, cols_k, block_size) = (8_usize, 4_usize, 8_usize, 8_usize);
        // Construct outlier-heavy weight matrix where channel 0 spikes (classic LLM PTQ bottleneck!)
        let mut w = vec![0.0_f32; rows_n * cols_k];
        for r in 0..rows_n {
            for c in 0..cols_k {
                w[r * cols_k + c] = if c == 0 {
                    if r % 2 == 0 { 12.0 } else { -12.0 }
                } else {
                    (((r * 7 + c * 11 + 3) % 17) as f32 - 8.0) * 0.12
                };
            }
        }
        let x: Vec<f32> = (0..rows_m * cols_k)
            .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.15)
            .collect();

        let cancel = CancelToken::new();
        let fit = fit_cayley_rotation(&w, rows_n, cols_k, block_size, 4, 8, 6, 0.35, &cancel).unwrap();

        // 1. Strict orthogonality < 1e-5
        assert!(
            fit.spec.orthogonality_err < 1e-5,
            "orthogonality_err = {}",
            fit.spec.orthogonality_err
        );
        // 2. Provable quantization MSE reduction vs raw PTQ!
        assert!(
            fit.rotated_ptq_mse < fit.raw_ptq_mse * 0.5,
            "expected Cayley rotation to sharply cut INT4 MSE: raw={:.6} vs rotated={:.6}",
            fit.raw_ptq_mse,
            fit.rotated_ptq_mse
        );

        // 3. Exact product invariance (X R)(W R)^T == X W^T and inverse round-trip
        let w_rot = apply_cayley_rotation_forward(&w, rows_n, cols_k, &fit.spec).unwrap();
        let x_rot = apply_cayley_rotation_forward(&x, rows_m, cols_k, &fit.spec).unwrap();
        let ref_prod = matmul_ab_t(&x, &w, rows_m, rows_n, cols_k);
        let rot_prod = matmul_ab_t(&x_rot, &w_rot, rows_m, rows_n, cols_k);
        for (&a, &b) in ref_prod.iter().zip(rot_prod.iter()) {
            assert!((a - b).abs() < 1e-4, "product drift: {a} vs {b}");
        }
        let w_back = apply_cayley_rotation_inverse(&w_rot, rows_n, cols_k, &fit.spec).unwrap();
        for (&a, &b) in w.iter().zip(w_back.iter()) {
            assert!((a - b).abs() < 1e-4, "inverse drift: {a} vs {b}");
        }

        // 4. Clean composition with AWQ (`channel.scale_pair.v1`) + Hadamard (`rotation.forward.v1`)!
        let scales = ChannelScalePairSpec::new(vec![1.5, 0.9, 1.1, 0.8, 1.2, 0.95, 1.05, 1.0]).unwrap();
        let (w_awq, x_awq) = apply_channel_scale_pair(&w, &x, rows_n, rows_m, cols_k, &scales).unwrap();
        let had = HadamardRotationSpec::new(cols_k, 8, 0xCAFE, HadamardOrder::SignsThenHadamardV1).unwrap();
        let w_had = rotation_forward(&w_awq, rows_n, &had).unwrap();
        let x_had = rotation_forward(&x_awq, rows_m, &had).unwrap();
        let w_full = apply_cayley_rotation_forward(&w_had, rows_n, cols_k, &fit.spec).unwrap();
        let x_full = apply_cayley_rotation_forward(&x_had, rows_m, cols_k, &fit.spec).unwrap();
        let full_prod = matmul_ab_t(&x_full, &w_full, rows_m, rows_n, cols_k);
        for (&a, &b) in ref_prod.iter().zip(full_prod.iter()) {
            assert!((a - b).abs() < 1e-3, "AWQ+Hadamard+Cayley composition drift: {a} vs {b}");
        }
    }
}
