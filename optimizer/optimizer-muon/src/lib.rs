//! `tensvode-optimizer-muon` — Quintic Newton-Schulz orthogonalized matrix momentum optimizer
//! accelerating hidden-layer convergence on small security models.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_optimizer_core::{
    OptimizerStepReport, ShardedParamGrad, all_grads_finite, validate_param_grad_shapes,
};

#[must_use]
pub fn frobenius_normalize(mat: &[f32]) -> Vec<f32> {
    let norm = mat
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    mat.iter().map(|&x| (f64::from(x) / norm) as f32).collect()
}

/// Runs `steps` iterations (default 5) of the quintic Newton-Schulz orthogonalization polynomial:
/// $X_{k+1} = a X_k + (b A_k + c A_k^2) X_k$ where $A_k = X_k X_k^T$ (or $X_k^T X_k$ when `rows > cols`),
/// with coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$ mapping singular values into $\approx [0.7, 1.2]$.
pub fn newton_schulz_orthogonalize_5(
    grad_matrix: &[f32],
    rows: usize,
    cols: usize,
    steps: usize,
) -> CoreResult<Vec<f32>> {
    if rows == 0 || cols == 0 || grad_matrix.len() != rows * cols {
        return Err(CoreError::InvalidLayout(
            "newton_schulz_orthogonalize_5 matrix shape mismatch",
        ));
    }
    let norm_sq: f64 = grad_matrix
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum();
    if norm_sq <= 1e-30 {
        return Ok(vec![0.0_f32; rows * cols]);
    }
    let inv_norm = 1.0 / (norm_sq.sqrt() + 1e-7);

    let transposed = rows > cols;
    let (r, c) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let mut x = vec![0.0_f64; r * c];
    if transposed {
        for i in 0..rows {
            for j in 0..cols {
                x[j * rows + i] = f64::from(grad_matrix[i * cols + j]) * inv_norm;
            }
        }
    } else {
        for (dst, &src) in x.iter_mut().zip(grad_matrix.iter()) {
            *dst = f64::from(src) * inv_norm;
        }
    }

    let (a, b, coef_c) = (3.4445_f64, -4.7750_f64, 2.0315_f64);
    let mut a_mat = vec![0.0_f64; r * r];
    let mut b_mat = vec![0.0_f64; r * r];
    let mut next_x = vec![0.0_f64; r * c];

    for _ in 0..steps {
        for i in 0..r {
            for j in i..r {
                let mut dot = 0.0_f64;
                for k in 0..c {
                    dot += x[i * c + k] * x[j * c + k];
                }
                a_mat[i * r + j] = dot;
                a_mat[j * r + i] = dot;
            }
        }
        for i in 0..r {
            for j in 0..r {
                let mut a2_ij = 0.0_f64;
                for k in 0..r {
                    a2_ij += a_mat[i * r + k] * a_mat[k * r + j];
                }
                b_mat[i * r + j] = b * a_mat[i * r + j] + coef_c * a2_ij;
            }
        }
        for i in 0..r {
            for j in 0..c {
                let mut bx = 0.0_f64;
                for k in 0..r {
                    bx += b_mat[i * r + k] * x[k * c + j];
                }
                next_x[i * c + j] = a * x[i * c + j] + bx;
            }
        }
        x.copy_from_slice(&next_x);
    }

    let mut out = vec![0.0_f32; rows * cols];
    if transposed {
        for i in 0..r {
            for j in 0..c {
                out[j * cols + i] = x[i * c + j] as f32;
            }
        }
    } else {
        for (dst, &src) in out.iter_mut().zip(x.iter()) {
            *dst = src as f32;
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct MuonMatrixOptimizer {
    pub momentum: f64,
    pub weight_decay: f64,
    pub ns_steps: usize,
    bufs: BTreeMap<ParamId, Vec<f32>>,
    shapes: BTreeMap<ParamId, (usize, usize)>,
    step_count: u64,
}

impl MuonMatrixOptimizer {
    #[must_use]
    pub fn new(momentum: f64, weight_decay: f64, ns_steps: usize) -> Self {
        Self {
            momentum,
            weight_decay,
            ns_steps: ns_steps.max(1),
            bufs: BTreeMap::new(),
            shapes: BTreeMap::new(),
            step_count: 0,
        }
    }

    pub fn register_matrix_shape(&mut self, id: ParamId, rows: usize, cols: usize) {
        self.shapes.insert(id, (rows, cols));
    }

    pub fn step_matrices(
        &mut self,
        params: &mut [ShardedParamGrad],
        lr: f64,
        global_vote_finite: bool,
    ) -> CoreResult<OptimizerStepReport> {
        validate_param_grad_shapes(params)?;
        if !global_vote_finite || !all_grads_finite(params) {
            return Ok(OptimizerStepReport {
                committed: false,
                update_step: self.step_count,
                skipped_non_finite: true,
            });
        }
        for p in params {
            let (rows, cols) = self
                .shapes
                .get(&p.param_id)
                .copied()
                .unwrap_or((1, p.master_weights.len()));
            let mbuf = self
                .bufs
                .entry(p.param_id)
                .or_insert_with(|| vec![0.0_f32; p.master_weights.len()]);
            let mut nesterov_in = vec![0.0_f32; p.grads.len()];
            for ((&g, m_ref), nest_ref) in p
                .grads
                .iter()
                .zip(mbuf.iter_mut())
                .zip(nesterov_in.iter_mut())
            {
                let m_new = self.momentum * f64::from(*m_ref) + f64::from(g);
                *m_ref = m_new as f32;
                *nest_ref = (f64::from(g) + self.momentum * m_new) as f32;
            }
            let orth = newton_schulz_orthogonalize_5(&nesterov_in, rows, cols, self.ns_steps)?;
            let rms_scale = ((rows.max(cols) as f64) / (rows.min(cols).max(1) as f64)).sqrt();
            for (w_ref, &o_val) in p.master_weights.iter_mut().zip(orth.iter()) {
                let w = f64::from(*w_ref);
                let w_dec = if p.weight_decay {
                    w * (1.0 - lr * self.weight_decay)
                } else {
                    w
                };
                *w_ref = (w_dec - lr * rms_scale * f64::from(o_val)) as f32;
            }
        }
        self.step_count += 1;
        Ok(OptimizerStepReport {
            committed: true,
            update_step: self.step_count,
            skipped_non_finite: false,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn quintic_newton_schulz_drives_ill_conditioned_matrix_toward_semi_orthogonal_gram() {
        let g = vec![10.0_f32, 0.0, 0.0, 0.2, 0.5, 0.1];
        let orth = newton_schulz_orthogonalize_5(&g, 2, 3, 5).unwrap();
        let r0_sq: f32 = orth[0..3].iter().map(|x| x * x).sum();
        let r1_sq: f32 = orth[3..6].iter().map(|x| x * x).sum();
        let dot01: f32 = orth[0..3]
            .iter()
            .zip(orth[3..6].iter())
            .map(|(a, b)| a * b)
            .sum();
        assert!(r0_sq > 0.45 && r0_sq < 1.35, "r0_sq={r0_sq}");
        assert!(r1_sq > 0.45 && r1_sq < 1.35, "r1_sq={r1_sq}");
        assert!(dot01.abs() < 0.08, "off-diagonal dot01={dot01}");
    }
}
