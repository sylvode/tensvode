//! Transform-domain low-rank quantization error correction fitting (`correction.fit.v1`, `Q55`).
//!
//! Fits deterministic low-rank factors `E ≈ A @ B` (`A: [N, r]`, `B: [r, K]`) in the exact same
//! coordinate domain `coord_domain_digest` as the frozen base/residual prefix `parent_prefix_digest`,
//! with optional positive Hessian-diagonal weighting `min ||(E - A B) diag(sqrt(h))||_F^2`.
//!
//! Strictly separated from business LoRA adapters: [`CorrectionDescriptor::is_business_lora`] is
//! always `false`, factor digests match `tensvode_quant_ops::correction_factor_digest`, and no
//! business `alpha / r` scaling is ever applied.

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::CorrectionDescriptor;
use tensvode_quant_ops::{correction_apply, correction_factor_digest};

const JACOBI_DIRECT_MAX_DIM: usize = 128;
const JACOBI_MAX_SWEEPS: usize = 64;
const JACOBI_ORTHO_TOL: f64 = 1e-14;
const POWER_MAX_ITERS: usize = 256;
const POWER_CONVERGE_TOL: f64 = 1e-13;

/// Fitted transform-domain low-rank quantization correction `E ≈ A @ B` (`correction.fit.v1`, `Q55`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowRankCorrection {
    /// Left factor `A` stored row-major as `[rows, rank]` (`[N, r]`).
    pub a: Vec<f32>,
    /// Right factor `B` stored row-major as `[rank, cols]` (`[r, K]`).
    pub b: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    /// Validated IR descriptor bound to `parent_prefix_digest` and `coord_domain_digest`
    /// with `is_business_lora == false`.
    pub descriptor: CorrectionDescriptor,
}

/// Residual accuracy diagnostics for a fitted [`LowRankCorrection`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectionFitStats {
    pub max_abs_err: f64,
    pub frobenius_err: f64,
    pub weighted_frobenius_err: f64,
    pub target_frobenius_norm: f64,
    pub relative_err: f64,
}

impl LowRankCorrection {
    /// Reconstructs the dense `[rows, cols]` correction matrix `A @ B` in FP64 then narrows to FP32.
    pub fn reconstruct(&self) -> CoreResult<Vec<f32>> {
        self.descriptor.validate()?;
        if self.a.len() != self.rows.saturating_mul(self.rank)
            || self.b.len() != self.rank.saturating_mul(self.cols)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "LowRankCorrection::reconstruct",
                "factor buffer lengths do not match rows/cols/rank",
            ));
        }
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for i in 0..self.rows {
            let a_row = &self.a[i * self.rank..(i + 1) * self.rank];
            for j in 0..self.cols {
                let mut acc = 0.0_f64;
                for k in 0..self.rank {
                    acc += f64::from(a_row[k]) * f64::from(self.b[k * self.cols + j]);
                }
                let val = acc as f32;
                if !val.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "LowRankCorrection::reconstruct",
                        "reconstructed correction entry overflowed f32",
                    ));
                }
                out[i * self.cols + j] = val;
            }
        }
        Ok(out)
    }

    /// Evaluates Frobenius, weighted Frobenius, and max-abs reconstruction error against `target_residual_e`.
    pub fn evaluate_residual(
        &self,
        target_residual_e: &[f32],
        hessian_diag_weights: Option<&[f32]>,
    ) -> CoreResult<CorrectionFitStats> {
        let expected_len = self.rows.checked_mul(self.cols).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "LowRankCorrection::evaluate_residual",
                "rows * cols overflow",
            )
        })?;
        if target_residual_e.len() != expected_len {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "LowRankCorrection::evaluate_residual",
                format!(
                    "target_residual_e len {} != rows({}) * cols({})",
                    target_residual_e.len(),
                    self.rows,
                    self.cols
                ),
            ));
        }
        if let Some(h) = hessian_diag_weights {
            validate_hessian_diag(h, self.cols, "LowRankCorrection::evaluate_residual")?;
        }
        let approx = self.reconstruct()?;
        let mut max_abs_err = 0.0_f64;
        let mut sum_sq_err = 0.0_f64;
        let mut sum_w_sq_err = 0.0_f64;
        let mut sum_sq_target = 0.0_f64;

        for i in 0..self.rows {
            for j in 0..self.cols {
                let idx = i * self.cols + j;
                let t = f64::from(target_residual_e[idx]);
                let diff = t - f64::from(approx[idx]);
                let ad = diff.abs();
                if ad > max_abs_err {
                    max_abs_err = ad;
                }
                let d2 = diff * diff;
                sum_sq_err += d2;
                let w = hessian_diag_weights.map_or(1.0_f64, |h| f64::from(h[j]));
                sum_w_sq_err += w * d2;
                sum_sq_target += t * t;
            }
        }
        let frobenius_err = sum_sq_err.sqrt();
        let target_frobenius_norm = sum_sq_target.sqrt();
        let relative_err = if target_frobenius_norm > 0.0 {
            frobenius_err / target_frobenius_norm
        } else {
            frobenius_err
        };
        Ok(CorrectionFitStats {
            max_abs_err,
            frobenius_err,
            weighted_frobenius_err: sum_w_sq_err.sqrt(),
            target_frobenius_norm,
            relative_err,
        })
    }

    /// Applies this correction in the transform domain via `tensvode_quant_ops::correction_apply`
    /// (`delta_Y = (X_rot @ B^T) @ A^T`, `business_lora_alpha = None`).
    pub fn apply_to_rotated(
        &self,
        x_rot: &[f32],
        m: usize,
        actual_prefix_digest: Digest,
        actual_coord_domain: Digest,
        cancel: &CancelToken,
    ) -> CoreResult<Vec<f32>> {
        correction_apply(
            x_rot,
            m,
            self.cols,
            self.rows,
            &self.descriptor,
            actual_prefix_digest,
            actual_coord_domain,
            &self.a,
            &self.b,
            None,
            cancel,
        )
    }
}

/// Deterministic truncated SVD / deflated power-iteration low-rank correction fitter
/// (`correction.fit.v1`, `Q55`).
///
/// Produces factors `A [rows, rank]` and `B [rank, cols]` minimizing
/// `||(E - A B) diag(sqrt(h))||_F^2` (or unweighted `||E - A B||_F^2` when `hessian_diag_weights`
/// is `None`), bound cryptographically to `parent_prefix_digest` and `coord_domain_digest` with
/// `is_business_lora == false`.
#[allow(clippy::too_many_arguments)]
pub fn correction_fit_svd_or_power_iter(
    target_residual_e: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    parent_prefix_digest: Digest,
    coord_domain_digest: Digest,
    hessian_diag_weights: Option<&[f32]>,
    cancel: &CancelToken,
) -> CoreResult<LowRankCorrection> {
    cancel.check("correction.fit.v1")?;
    if rows == 0 || cols == 0 || rank == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "correction.fit.v1",
            "rows, cols, and rank must all be >= 1",
        ));
    }
    let min_dim = rows.min(cols);
    if rank > min_dim {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "correction.fit.v1",
            format!("rank {rank} exceeds min(rows={rows}, cols={cols}) = {min_dim}"),
        ));
    }
    let expected_len = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "correction.fit.v1",
            "rows * cols overflow",
        )
    })?;
    if target_residual_e.len() != expected_len {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "correction.fit.v1",
            format!(
                "target_residual_e len {} != expected {expected_len}",
                target_residual_e.len()
            ),
        ));
    }
    if parent_prefix_digest == Digest::zero() {
        return Err(CoreError::quant(
            QuantErrorCode::ResidualChainBroken,
            "correction.fit.v1",
            "correction.fit.v1 requires a non-zero parent_prefix_digest",
        ));
    }
    if coord_domain_digest == Digest::zero() {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "correction.fit.v1",
            "correction.fit.v1 requires a non-zero coord_domain_digest",
        ));
    }
    let sqrt_h: Option<Vec<f64>> = match hessian_diag_weights {
        None => None,
        Some(h) => {
            validate_hessian_diag(h, cols, "correction.fit.v1")?;
            Some(h.iter().map(|&v| f64::from(v).sqrt()).collect())
        }
    };

    let mut weighted_e = vec![0.0_f64; expected_len];
    for i in 0..rows {
        for j in 0..cols {
            let idx = i * cols + j;
            let val = target_residual_e[idx];
            if !val.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "correction.fit.v1",
                    "non-finite entry rejected in target_residual_e",
                ));
            }
            let scale = sqrt_h.as_ref().map_or(1.0_f64, |sh| sh[j]);
            weighted_e[idx] = f64::from(val) * scale;
        }
    }

    let triplets = if min_dim <= JACOBI_DIRECT_MAX_DIM || rank.saturating_mul(2) >= min_dim {
        svd_one_sided_jacobi(&weighted_e, rows, cols, rank, cancel)?
    } else {
        svd_deflated_power_iter(&weighted_e, rows, cols, rank, cancel)?
    };

    let mut a = vec![0.0_f32; rows * rank];
    let mut b = vec![0.0_f32; rank * cols];
    for (k, (sigma, u_vec, v_vec)) in triplets.into_iter().enumerate() {
        let s_half = sigma.max(0.0).sqrt();
        for i in 0..rows {
            let val = (u_vec[i] * s_half) as f32;
            if !val.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "correction.fit.v1",
                    "fitted factor A overflowed f32",
                ));
            }
            a[i * rank + k] = val;
        }
        for j in 0..cols {
            let inv_scale = sqrt_h.as_ref().map_or(1.0_f64, |sh| 1.0_f64 / sh[j]);
            let val = (v_vec[j] * s_half * inv_scale) as f32;
            if !val.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "correction.fit.v1",
                    "fitted factor B overflowed f32",
                ));
            }
            b[k * cols + j] = val;
        }
    }

    let a_digest = correction_factor_digest(rows, rank, &a)?;
    let b_digest = correction_factor_digest(rank, cols, &b)?;
    let rank_u32 = u32::try_from(rank).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "correction.fit.v1",
            "rank exceeds u32",
        )
    })?;
    let descriptor = CorrectionDescriptor::new(
        parent_prefix_digest,
        rank_u32,
        coord_domain_digest,
        a_digest,
        b_digest,
    )?;

    Ok(LowRankCorrection {
        a,
        b,
        rows,
        cols,
        rank,
        descriptor,
    })
}

fn validate_hessian_diag(h: &[f32], cols: usize, context: &'static str) -> CoreResult<()> {
    if h.len() != cols {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!("hessian_diag_weights len {} != cols {cols}", h.len()),
        ));
    }
    for (idx, &v) in h.iter().enumerate() {
        if !v.is_finite() || v <= 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                context,
                format!("hessian_diag_weights[{idx}] must be finite and > 0.0, got {v}"),
            ));
        }
    }
    Ok(())
}

type SvdTriplet = (f64, Vec<f64>, Vec<f64>);

/// Exact deterministic FP64 One-Sided Jacobi SVD returning the top `rank` `(sigma, u, v)` triplets
/// such that `E ≈ sum_k sigma_k u_k v_k^T` with `u_k.len() == rows`, `v_k.len() == cols`.
fn svd_one_sided_jacobi(
    e: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
    cancel: &CancelToken,
) -> CoreResult<Vec<SvdTriplet>> {
    let transposed = rows < cols;
    let big = rows.max(cols);
    let small = rows.min(cols);

    // Store working matrix W column-major as `small` columns of length `big` for cache locality.
    let mut w_cols = vec![vec![0.0_f64; big]; small];
    if !transposed {
        for i in 0..rows {
            for j in 0..cols {
                w_cols[j][i] = e[i * cols + j];
            }
        }
    } else {
        for i in 0..rows {
            for j in 0..cols {
                w_cols[i][j] = e[i * cols + j];
            }
        }
    }

    let mut v_cols = vec![vec![0.0_f64; small]; small];
    for (j, col) in v_cols.iter_mut().enumerate() {
        col[j] = 1.0_f64;
    }

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        cancel.check("correction.fit.v1")?;
        let mut converged = true;
        for p in 0..small {
            for q in (p + 1)..small {
                let (alpha, beta, gamma) = col_gram_2x2(&w_cols[p], &w_cols[q]);
                let thresh = JACOBI_ORTHO_TOL * (alpha * beta).sqrt();
                if gamma.abs() <= thresh || gamma == 0.0 {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0_f64 * gamma);
                let t = if zeta >= 0.0 {
                    1.0_f64 / (zeta + (1.0_f64 + zeta * zeta).sqrt())
                } else {
                    -1.0_f64 / (-zeta + (1.0_f64 + zeta * zeta).sqrt())
                };
                let c = 1.0_f64 / (1.0_f64 + t * t).sqrt();
                let s = c * t;

                apply_givens_pair(&mut w_cols, p, q, c, s);
                apply_givens_pair(&mut v_cols, p, q, c, s);
            }
        }
        if converged {
            break;
        }
    }

    let mut order: Vec<(f64, usize)> = (0..small).map(|j| (vec_norm2(&w_cols[j]), j)).collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut triplets = Vec::with_capacity(rank);
    for &(sigma, j) in order.iter().take(rank) {
        let mut u_big = vec![0.0_f64; big];
        if sigma > 0.0 {
            for i in 0..big {
                u_big[i] = w_cols[j][i] / sigma;
            }
        }
        let mut v_small = v_cols[j].clone();
        if !transposed {
            canonicalize_triplet_sign(&mut u_big, &mut v_small);
            triplets.push((sigma, u_big, v_small));
        } else {
            canonicalize_triplet_sign(&mut v_small, &mut u_big);
            triplets.push((sigma, v_small, u_big));
        }
    }
    Ok(triplets)
}

fn col_gram_2x2(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let mut alpha = 0.0_f64;
    let mut beta = 0.0_f64;
    let mut gamma = 0.0_f64;
    for i in 0..a.len() {
        let x = a[i];
        let y = b[i];
        alpha += x * x;
        beta += y * y;
        gamma += x * y;
    }
    (alpha, beta, gamma)
}

fn apply_givens_pair(cols: &mut [Vec<f64>], p: usize, q: usize, c: f64, s: f64) {
    let (left, right) = cols.split_at_mut(q);
    let cp = &mut left[p];
    let cq = &mut right[0];
    for i in 0..cp.len() {
        let wp = cp[i];
        let wq = cq[i];
        cp[i] = c * wp - s * wq;
        cq[i] = s * wp + c * wq;
    }
}

/// Deterministic deflated power iteration with double-pass Modified Gram-Schmidt re-orthogonalization
/// for large matrices where `rank * 2 < min(rows, cols)`.
fn svd_deflated_power_iter(
    e: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
    cancel: &CancelToken,
) -> CoreResult<Vec<SvdTriplet>> {
    let mut residual = e.to_vec();
    let mut u_basis: Vec<Vec<f64>> = Vec::with_capacity(rank);
    let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(rank);
    let mut triplets = Vec::with_capacity(rank);

    for _k in 0..rank {
        cancel.check("correction.fit.v1")?;
        let mut v = deterministic_seed_right_vec(&residual, rows, cols, &v_basis);
        if vec_norm2(&v) <= 1e-15 {
            triplets.push((0.0_f64, vec![0.0_f64; rows], vec![0.0_f64; cols]));
            continue;
        }

        let mut u = vec![0.0_f64; rows];
        let mut sigma = 0.0_f64;
        for iter in 0..POWER_MAX_ITERS {
            if iter.is_multiple_of(16) {
                cancel.check("correction.fit.v1")?;
            }
            matvec(&residual, rows, cols, &v, &mut u);
            mgs_orthogonalize_twice(&mut u, &u_basis);
            let norm_u = vec_norm2(&u);
            if norm_u <= 1e-15 {
                sigma = 0.0_f64;
                u.fill(0.0_f64);
                break;
            }
            for x in &mut u {
                *x /= norm_u;
            }

            let mut v_next = vec![0.0_f64; cols];
            matvec_t(&residual, rows, cols, &u, &mut v_next);
            mgs_orthogonalize_twice(&mut v_next, &v_basis);
            let norm_v = vec_norm2(&v_next);
            if norm_v <= 1e-15 {
                sigma = 0.0_f64;
                break;
            }
            for x in &mut v_next {
                *x /= norm_v;
            }

            let align = dot(&v, &v_next).abs();
            v = v_next;
            sigma = norm_v;
            if 1.0_f64 - align <= POWER_CONVERGE_TOL {
                break;
            }
        }

        if sigma > 0.0 {
            matvec(&residual, rows, cols, &v, &mut u);
            mgs_orthogonalize_twice(&mut u, &u_basis);
            sigma = vec_norm2(&u);
            if sigma > 1e-15 {
                for x in &mut u {
                    *x /= sigma;
                }
                canonicalize_triplet_sign(&mut u, &mut v);
                for i in 0..rows {
                    let ui = sigma * u[i];
                    for j in 0..cols {
                        residual[i * cols + j] -= ui * v[j];
                    }
                }
                u_basis.push(u.clone());
                v_basis.push(v.clone());
                triplets.push((sigma, u, v));
            } else {
                triplets.push((0.0_f64, vec![0.0_f64; rows], vec![0.0_f64; cols]));
            }
        } else {
            triplets.push((0.0_f64, vec![0.0_f64; rows], vec![0.0_f64; cols]));
        }
    }

    Ok(triplets)
}

fn deterministic_seed_right_vec(
    residual: &[f64],
    rows: usize,
    cols: usize,
    v_basis: &[Vec<f64>],
) -> Vec<f64> {
    let mut best_row = 0_usize;
    let mut best_norm_sq = -1.0_f64;
    for i in 0..rows {
        let row = &residual[i * cols..(i + 1) * cols];
        let n2: f64 = row.iter().map(|&x| x * x).sum();
        if n2 > best_norm_sq {
            best_norm_sq = n2;
            best_row = i;
        }
    }
    let mut v = residual[best_row * cols..(best_row + 1) * cols].to_vec();
    mgs_orthogonalize_twice(&mut v, v_basis);
    let norm = vec_norm2(&v);
    if norm > 1e-14 {
        for x in &mut v {
            *x /= norm;
        }
        return v;
    }
    for j in 0..cols {
        let mut e_j = vec![0.0_f64; cols];
        e_j[j] = 1.0_f64;
        mgs_orthogonalize_twice(&mut e_j, v_basis);
        let n = vec_norm2(&e_j);
        if n > 1e-12 {
            for x in &mut e_j {
                *x /= n;
            }
            return e_j;
        }
    }
    vec![0.0_f64; cols]
}

fn mgs_orthogonalize_twice(vec: &mut [f64], basis: &[Vec<f64>]) {
    for _pass in 0..2 {
        for b in basis {
            let proj = dot(vec, b);
            for i in 0..vec.len() {
                vec[i] -= proj * b[i];
            }
        }
    }
}

fn matvec(mat: &[f64], rows: usize, cols: usize, x: &[f64], out: &mut [f64]) {
    for i in 0..rows {
        let row = &mat[i * cols..(i + 1) * cols];
        let mut acc = 0.0_f64;
        for j in 0..cols {
            acc += row[j] * x[j];
        }
        out[i] = acc;
    }
}

fn matvec_t(mat: &[f64], rows: usize, cols: usize, y: &[f64], out: &mut [f64]) {
    out.fill(0.0_f64);
    for i in 0..rows {
        let yi = y[i];
        let row = &mat[i * cols..(i + 1) * cols];
        for j in 0..cols {
            out[j] += row[j] * yi;
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

fn vec_norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn canonicalize_triplet_sign(u: &mut [f64], v: &mut [f64]) {
    let mut max_abs = 0.0_f64;
    let mut max_idx = 0_usize;
    for (idx, &val) in u.iter().enumerate() {
        let av = val.abs();
        if av > max_abs {
            max_abs = av;
            max_idx = idx;
        }
    }
    if max_abs > 0.0 && u[max_idx] < 0.0 {
        for x in u.iter_mut() {
            *x = -*x;
        }
        for x in v.iter_mut() {
            *x = -*x;
        }
    }
}
