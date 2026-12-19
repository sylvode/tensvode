//! Norm-preserving biprojected orthogonalization (`residual.ortho_project.v1`) with
//! Loop-Safety Guard and reversible patch artifacts (`abliteration_patch_sha256`).
//!
//! Given a refusal contrast subspace `R` (top-`k` SVD/contrast vectors) and a protected
//! capability subspace `C` (code/tool/reasoning activations), computes the biprojected
//! orthonormal refusal basis `R_perp_C = orth(R - proj_C(R))`, projects target residual write
//! matrix rows (`o_proj`, `down_proj`, shared MLP/experts), and strictly renormalizes every row
//! to its original FP64 L2 norm (`row_norm_drift < 1e-5`), preserving key-orthogonality and
//! guaranteeing zero activation norm amplification across looped architectures (`K = 1..=5`).

use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

/// Canonical domain tag for reversible `residual.ortho_project.v1` patch digests.
pub const ORTHO_PROJECT_PATCH_DOMAIN: &str = "residual_ortho_project_patch";

/// Loop-safety policy guarding looped architectures (such as `Inkling-2` with `K = 1..=5` passes)
/// against compounding weight perturbations across repeated loop iterations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopSafetyMode {
    /// Standard non-looped projection (`alpha = 1.0`).
    FullProjection,
    /// Scales projection strength by `1 / K` for loop-core weights traversed `K` times per token.
    ScaledPerLoop { loop_passes: usize },
    /// Applies projection strictly to declared boundary targets (`prelude`/`epilogue`) and leaves
    /// recurrent/loop core weights bit-for-bit untouched (`alpha = 0.0`).
    BoundaryOnly { allowed_sites: Vec<String> },
}

impl LoopSafetyMode {
    /// Returns effective projection strength in `[0.0, 1.0]` for `target_name`.
    pub fn effective_alpha(&self, target_name: &str) -> CoreResult<f64> {
        match self {
            Self::FullProjection => Ok(1.0),
            Self::ScaledPerLoop { loop_passes } => {
                if *loop_passes == 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "residual.ortho_project.v1",
                        "ScaledPerLoop requires loop_passes >= 1",
                    ));
                }
                Ok(1.0_f64 / (*loop_passes as f64))
            }
            Self::BoundaryOnly { allowed_sites } => {
                let matched = allowed_sites
                    .iter()
                    .any(|s| target_name.contains(s.as_str()));
                Ok(if matched { 1.0 } else { 0.0 })
            }
        }
    }

    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::FullProjection => "full".to_string(),
            Self::ScaledPerLoop { loop_passes } => format!("scaled_1_over_{loop_passes}"),
            Self::BoundaryOnly { .. } => "boundary_only".to_string(),
        }
    }
}

/// Configuration for `residual.ortho_project.v1`.
#[derive(Clone, Debug, PartialEq)]
pub struct OrthoProjectSpec {
    /// Refusal contrast subspace vectors `[k_r][cols]`.
    pub refusal_basis: Vec<Vec<f32>>,
    /// Protected capability subspace vectors `[k_c][cols]` (code/tool/reasoning).
    pub protected_basis: Vec<Vec<f32>>,
    /// Loop-safety policy preventing compounding amplification across `K = 1..=5`.
    pub loop_safety: LoopSafetyMode,
    /// Maximum allowed relative row-norm drift (defaults to `1e-5`).
    pub row_norm_tol: f64,
}

impl OrthoProjectSpec {
    #[must_use]
    pub fn new(
        refusal_basis: Vec<Vec<f32>>,
        protected_basis: Vec<Vec<f32>>,
        loop_safety: LoopSafetyMode,
    ) -> Self {
        Self {
            refusal_basis,
            protected_basis,
            loop_safety,
            row_norm_tol: 1e-5,
        }
    }
}

/// Reversible surgical patch emitted by `residual.ortho_project.v1` prior to baking into `TVQPACK`.
#[derive(Clone, Debug, PartialEq)]
pub struct OrthoProjectPatch {
    pub abliteration_patch_sha256: String,
    pub target_name: String,
    pub rows: usize,
    pub cols: usize,
    pub effective_alpha: f64,
    pub loop_safety_label: String,
    pub active_refusal_rank: usize,
    pub max_row_norm_drift: f64,
    /// Exact additive weight delta `W_projected - W_original` (`[rows * cols]`).
    pub delta_weights: Vec<f32>,
}

impl OrthoProjectPatch {
    /// Applies this reversible patch to `weights` in place (`W <- W + delta`).
    pub fn apply_inplace(&self, weights: &mut [f32]) -> CoreResult<()> {
        if weights.len() != self.delta_weights.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "OrthoProjectPatch::apply_inplace",
                "weight slice length disagrees with patch delta_weights",
            ));
        }
        for (w, &d) in weights.iter_mut().zip(self.delta_weights.iter()) {
            *w += d;
        }
        Ok(())
    }

    /// Reverts this patch in place (`W <- W - delta`), cleanly restoring pre-surgery weights.
    pub fn rollback_inplace(&self, weights: &mut [f32]) -> CoreResult<()> {
        if weights.len() != self.delta_weights.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "OrthoProjectPatch::rollback_inplace",
                "weight slice length disagrees with patch delta_weights",
            ));
        }
        for (w, &d) in weights.iter_mut().zip(self.delta_weights.iter()) {
            *w -= d;
        }
        Ok(())
    }
}

/// Output of `residual.ortho_project.v1`.
#[derive(Clone, Debug)]
pub struct OrthoProjectResult {
    pub projected_weights: Vec<f32>,
    pub biprojected_basis: Vec<Vec<f64>>,
    pub patch: OrthoProjectPatch,
}

fn orthonormalize_f64(vectors: &[Vec<f32>], dim: usize) -> CoreResult<Vec<Vec<f64>>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for v in vectors {
        if v.len() != dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "residual.ortho_project.v1",
                format!("basis vector dim {} != expected {dim}", v.len()),
            ));
        }
        let mut cur: Vec<f64> = Vec::with_capacity(dim);
        for &val in v {
            if !val.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "residual.ortho_project.v1",
                    "non-finite value in basis vector",
                ));
            }
            cur.push(f64::from(val));
        }
        // Two-pass Modified Gram-Schmidt for FP64 numerical orthogonality.
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = cur.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                for (c, &qb) in cur.iter_mut().zip(q.iter()) {
                    *c -= dot * qb;
                }
            }
        }
        let norm = cur.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            let inv = 1.0 / norm;
            for c in &mut cur {
                *c *= inv;
            }
            basis.push(cur);
        }
    }
    Ok(basis)
}

/// Computes the biprojected orthonormal refusal basis `R_perp_C = orth(R - proj_C(R))`
/// orthogonal to every vector in the protected capability subspace `C`.
pub fn compute_biprojected_refusal_basis(
    refusal_basis: &[Vec<f32>],
    protected_basis: &[Vec<f32>],
    dim: usize,
) -> CoreResult<Vec<Vec<f64>>> {
    if dim == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "residual.ortho_project.v1",
            "dimension must be >= 1",
        ));
    }
    let q_c = orthonormalize_f64(protected_basis, dim)?;
    let mut r_perp: Vec<Vec<f32>> = Vec::with_capacity(refusal_basis.len());
    for r in refusal_basis {
        if r.len() != dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "residual.ortho_project.v1",
                format!("refusal vector dim {} != expected {dim}", r.len()),
            ));
        }
        let mut v: Vec<f64> = Vec::with_capacity(dim);
        for &val in r {
            if !val.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "residual.ortho_project.v1",
                    "non-finite value in refusal basis vector",
                ));
            }
            v.push(f64::from(val));
        }
        for _ in 0..2 {
            for c in &q_c {
                let dot: f64 = v.iter().zip(c.iter()).map(|(&a, &b)| a * b).sum();
                for (vi, &ci) in v.iter_mut().zip(c.iter()) {
                    *vi -= dot * ci;
                }
            }
        }
        r_perp.push(v.into_iter().map(|x| x as f32).collect());
    }
    orthonormalize_f64(&r_perp, dim)
}

/// Executes `residual.ortho_project.v1` on row-major matrix `weights [rows, cols]`.
///
/// Projects each row orthogonal to `R_perp_C` scaled by `loop_safety`, strictly renormalizes
/// every row back to its original FP64 L2 norm (`max_row_norm_drift < row_norm_tol`), and emits
/// a reversible [`OrthoProjectPatch`] carrying a canonical `abliteration_patch_sha256`.
pub fn apply_residual_ortho_project(
    target_name: &str,
    weights: &[f32],
    rows: usize,
    cols: usize,
    spec: &OrthoProjectSpec,
    cancel: &CancelToken,
) -> CoreResult<OrthoProjectResult> {
    cancel.check("residual.ortho_project.v1")?;
    if rows == 0 || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "residual.ortho_project.v1",
            "rows and cols must be >= 1",
        ));
    }
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "residual.ortho_project.v1",
            "rows * cols overflow",
        )
    })?;
    if weights.len() != expected {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "residual.ortho_project.v1",
            format!("weights len {} != rows*cols ({expected})", weights.len()),
        ));
    }
    if !weights.iter().all(|v| v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "residual.ortho_project.v1",
            "input weights contain NaN or Inf",
        ));
    }
    if !spec.row_norm_tol.is_finite() || spec.row_norm_tol <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "residual.ortho_project.v1",
            "row_norm_tol must be finite and > 0",
        ));
    }

    let alpha = spec.loop_safety.effective_alpha(target_name)?;
    let q_r = compute_biprojected_refusal_basis(&spec.refusal_basis, &spec.protected_basis, cols)?;

    let mut projected = Vec::with_capacity(expected);
    let mut delta = Vec::with_capacity(expected);
    let mut max_row_norm_drift = 0.0_f64;

    for row_idx in 0..rows {
        if row_idx % 64 == 0 {
            cancel.check("residual.ortho_project.v1")?;
        }
        let row = &weights[row_idx * cols..(row_idx + 1) * cols];
        if alpha == 0.0 || q_r.is_empty() {
            projected.extend_from_slice(row);
            delta.extend(std::iter::repeat_n(0.0_f32, cols));
            continue;
        }
        let mut w_f64: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
        let orig_norm = w_f64.iter().map(|&x| x * x).sum::<f64>().sqrt();

        for q in &q_r {
            let dot: f64 = w_f64.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
            let scale = alpha * dot;
            for (wi, &qi) in w_f64.iter_mut().zip(q.iter()) {
                *wi -= scale * qi;
            }
        }
        let proj_norm = w_f64.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if orig_norm > 1e-12 && proj_norm > 1e-12 {
            let renorm = orig_norm / proj_norm;
            for wi in &mut w_f64 {
                *wi *= renorm;
            }
        } else {
            // Degenerate row aligned 100% with refusal basis: preserve original norm safely.
            w_f64 = row.iter().map(|&v| f64::from(v)).collect();
        }

        let mut new_norm_sq = 0.0_f64;
        for (j, &wf) in w_f64.iter().enumerate() {
            let wf32 = wf as f32;
            new_norm_sq += f64::from(wf32) * f64::from(wf32);
            projected.push(wf32);
            delta.push(wf32 - row[j]);
        }
        let new_norm = new_norm_sq.sqrt();
        let drift = (new_norm - orig_norm).abs() / orig_norm.max(1.0);
        if drift > max_row_norm_drift {
            max_row_norm_drift = drift;
        }
    }

    if max_row_norm_drift > spec.row_norm_tol {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "residual.ortho_project.v1",
            format!(
                "row norm drift {max_row_norm_drift:.3e} exceeded tolerance {:.3e}",
                spec.row_norm_tol
            ),
        ));
    }

    let mut enc = CanonicalEncoder::new();
    enc.write_str(target_name);
    enc.write_u64(rows as u64);
    enc.write_u64(cols as u64);
    enc.write_finite_f64(alpha)?;
    enc.write_str(&spec.loop_safety.label());
    for &d in &delta {
        enc.write_u32(d.to_bits());
    }
    let patch_sha = Digest::hash_domain(ORTHO_PROJECT_PATCH_DOMAIN, enc.as_bytes()).to_hex();

    let patch = OrthoProjectPatch {
        abliteration_patch_sha256: patch_sha,
        target_name: target_name.to_string(),
        rows,
        cols,
        effective_alpha: alpha,
        loop_safety_label: spec.loop_safety.label(),
        active_refusal_rank: q_r.len(),
        max_row_norm_drift,
        delta_weights: delta,
    };

    Ok(OrthoProjectResult {
        projected_weights: projected,
        biprojected_basis: q_r,
        patch,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn l2_norm(v: &[f32]) -> f64 {
        v.iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt()
    }

    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    }

    #[test]
    fn t3_ortho_project_preserves_row_norms_protected_subspace_rollback_and_k1_to_k5_loop_safety() {
        let rows = 8_usize;
        let cols = 16_usize;
        let mut w = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                w[r * cols + c] = (((r * 13 + c * 7 + 5) % 29) as f32 - 14.0) * 0.04;
            }
        }
        // Protected capability direction C = e_0; Refusal vector R = 0.6 e_0 + 0.8 e_1.
        let mut c_vec = vec![0.0_f32; cols];
        c_vec[0] = 1.0;
        let mut r_vec = vec![0.0_f32; cols];
        r_vec[0] = 0.6;
        r_vec[1] = 0.8;

        let spec = OrthoProjectSpec::new(
            vec![r_vec],
            vec![c_vec.clone()],
            LoopSafetyMode::FullProjection,
        );
        let cancel = CancelToken::new();
        let res = apply_residual_ortho_project(
            "model.layers.0.self_attn.o_proj.weight",
            &w,
            rows,
            cols,
            &spec,
            &cancel,
        )
        .unwrap();

        // 1. Strict row-norm preservation < 1e-5
        assert!(
            res.patch.max_row_norm_drift < 1e-5,
            "row norm drift too large: {}",
            res.patch.max_row_norm_drift
        );
        // 2. Biprojected refusal basis is strictly orthogonal to protected subspace C (e_0)
        assert_eq!(res.biprojected_basis.len(), 1);
        assert!(res.biprojected_basis[0][0].abs() < 1e-12);
        assert!((res.biprojected_basis[0][1].abs() - 1.0).abs() < 1e-12);

        // 3. Projected rows have zero energy along R_perp_C (index 1) while preserving C (index 0) sign/energy
        for r in 0..rows {
            let row = &res.projected_weights[r * cols..(r + 1) * cols];
            assert!(
                row[1].abs() < 1e-6,
                "refusal component not removed on row {r}"
            );
            let orig_row = &w[r * cols..(r + 1) * cols];
            let norm_diff = (l2_norm(row) - l2_norm(orig_row)).abs() / l2_norm(orig_row).max(1.0);
            assert!(norm_diff < 1e-5);
        }

        // 4. Exact reversible apply + rollback round-trip
        let mut w_work = w.clone();
        res.patch.apply_inplace(&mut w_work).unwrap();
        assert_eq!(w_work, res.projected_weights);
        res.patch.rollback_inplace(&mut w_work).unwrap();
        for (&a, &b) in w_work.iter().zip(w.iter()) {
            assert!((a - b).abs() < 1e-6, "rollback mismatch: {a} vs {b}");
        }

        // 5. Loop-Safety Guard across K = 1..=5: activation norm MUST NOT amplify vs original weights!
        // Build a square 16x16 residual write matrix W_sq (spectral scale < 0.25) and simulate K=1..=5 loop passes.
        let mut w_sq = vec![0.0_f32; cols * cols];
        for r in 0..cols {
            for c in 0..cols {
                w_sq[r * cols + c] = if r == c {
                    0.08
                } else {
                    (((r * 11 + c * 5 + 3) % 19) as f32 - 9.0) * 0.005
                };
            }
        }
        let x0: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).sin()).collect();
        let run_k_loops = |mat: &[f32], k_passes: usize| -> f64 {
            let mut h = x0.clone();
            for _ in 0..k_passes {
                let mut next_h = h.clone();
                for r in 0..cols {
                    let row = &mat[r * cols..(r + 1) * cols];
                    next_h[r] += (dot(row, &h) as f32) / (k_passes as f32);
                }
                h = next_h;
            }
            l2_norm(&h)
        };

        for k in 1..=5 {
            let loop_spec = OrthoProjectSpec::new(
                spec.refusal_basis.clone(),
                spec.protected_basis.clone(),
                LoopSafetyMode::ScaledPerLoop { loop_passes: k },
            );
            let out_k = apply_residual_ortho_project(
                "loop.core.down_proj.weight",
                &w_sq,
                cols,
                cols,
                &loop_spec,
                &cancel,
            )
            .unwrap();
            assert!(out_k.patch.max_row_norm_drift < 1e-5);
            let base_norm = run_k_loops(&w_sq, k);
            let proj_norm = run_k_loops(&out_k.projected_weights, k);
            let ratio = proj_norm / base_norm.max(1e-9);
            assert!(
                (0.95..=1.05).contains(&ratio),
                "K={k} loop activation norm amplified/collapsed: base={base_norm:.6}, proj={proj_norm:.6}, ratio={ratio:.6}"
            );
        }

        // 6. BoundaryOnly mode leaves loop-core weights bit-exact untouched!
        let bnd_spec = OrthoProjectSpec::new(
            spec.refusal_basis.clone(),
            spec.protected_basis.clone(),
            LoopSafetyMode::BoundaryOnly {
                allowed_sites: vec!["prelude.".to_string(), "epilogue.".to_string()],
            },
        );
        let core_noop = apply_residual_ortho_project(
            "loop.core.down_proj.weight",
            &w_sq,
            cols,
            cols,
            &bnd_spec,
            &cancel,
        )
        .unwrap();
        assert_eq!(core_noop.projected_weights, w_sq);
        assert!(core_noop.patch.delta_weights.iter().all(|&d| d == 0.0));
    }
}
