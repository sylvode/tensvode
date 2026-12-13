//! `tensvode-model-norm` — RMSNorm, LayerNorm, and per-head QK-Norm with FP32/FP64 high-precision variance accumulation.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug)]
pub struct RmsNormLayer {
    pub weight: Vec<f32>,
    pub eps: f32,
}

impl RmsNormLayer {
    pub fn forward(
        &self,
        x: &[f32],
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        backend.rmsnorm_f32(x, &self.weight, self.eps, self.weight.len(), ctx)
    }
}

/// Full affine LayerNorm (`y = ((x - mean) / sqrt(var + eps)) * weight + bias`) accumulated in FP64.
#[derive(Clone, Debug)]
pub struct LayerNormLayer {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f32,
}

impl LayerNormLayer {
    pub fn forward(&self, x: &[f32]) -> CoreResult<Vec<f32>> {
        let h = self.weight.len();
        if h == 0 || self.bias.len() != h || x.len() % h != 0 {
            return Err(CoreError::InvalidLayout(
                "LayerNormLayer input or parameter dimension mismatch",
            ));
        }
        let rows = x.len() / h;
        let mut out = vec![0.0_f32; x.len()];
        for r in 0..rows {
            let row = &x[r * h..(r + 1) * h];
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (h as f64);
            let var = row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / (h as f64);
            let inv_std = 1.0_f64 / (var + f64::from(self.eps)).sqrt();
            let dst = &mut out[r * h..(r + 1) * h];
            for c in 0..h {
                let normed = (f64::from(row[c]) - mean) * inv_std;
                dst[c] = (normed * f64::from(self.weight[c]) + f64::from(self.bias[c])) as f32;
            }
        }
        Ok(out)
    }
}

/// Per-head QK-Norm stabilizing attention logits in small security models (`[tokens, num_heads, head_dim]`).
#[derive(Clone, Debug)]
pub struct QkNormLayer {
    pub head_weight: Vec<f32>,
    pub eps: f32,
}

impl QkNormLayer {
    pub fn forward_heads(&self, q_or_k: &[f32], num_heads: usize) -> CoreResult<Vec<f32>> {
        let head_dim = self.head_weight.len();
        let stride = num_heads.saturating_mul(head_dim);
        if head_dim == 0 || num_heads == 0 || q_or_k.len() % stride != 0 {
            return Err(CoreError::InvalidLayout(
                "QkNormLayer head geometry mismatch",
            ));
        }
        let mut out = vec![0.0_f32; q_or_k.len()];
        for (h_idx, chunk) in q_or_k.chunks_exact(head_dim).enumerate() {
            let mean_sq = chunk
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (head_dim as f64);
            let inv = 1.0_f64 / (mean_sq + f64::from(self.eps)).sqrt();
            let dst = &mut out[h_idx * head_dim..(h_idx + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] = (f64::from(chunk[d]) * inv * f64::from(self.head_weight[d])) as f32;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn layernorm_centers_mean_and_qknorm_normalizes_each_head_independently() {
        let ln = LayerNormLayer {
            weight: vec![1.0; 4],
            bias: vec![0.0; 4],
            eps: 1e-6,
        };
        let y = ln.forward(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let sum: f32 = y.iter().sum();
        assert!(sum.abs() < 1e-5);

        let qkn = QkNormLayer {
            head_weight: vec![1.0; 2],
            eps: 1e-6,
        };
        let q_out = qkn.forward_heads(&[3.0, 3.0, 10.0, 0.0], 2).unwrap();
        assert!((q_out[0] - 1.0).abs() < 1e-4);
        assert!((q_out[2] - std::f32::consts::SQRT_2).abs() < 1e-4);
    }
}
