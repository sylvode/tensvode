// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! Cross-layer / cross-model controlled linear & low-rank feature bridge (`C22`) and
//! action-conditioned JEPA latent predictor with effective-rank collapse monitoring (`C18`/`C22`).

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry, TV_COMPOSE_HEAD_SCHEMA_V1};

/// Controlled low-rank cross-layer / cross-model feature bridge:
/// `y = ((x @ U^T) @ V^T) + bias`, where `U: [rank, src_dim]` and `V: [dst_dim, rank]`.
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankFeatureBridge {
    pub src_dim: usize,
    pub dst_dim: usize,
    pub rank: usize,
    pub u_mat: Vec<f32>, // [rank, src_dim]
    pub v_mat: Vec<f32>, // [dst_dim, rank]
    pub bias: Vec<f32>,  // [dst_dim]
}

impl LowRankFeatureBridge {
    /// Deterministic bounded initialization (`zero_output = true` sets `V = 0, bias = 0`
    /// so initial injection has exact zero perturbation).
    pub fn new(src_dim: usize, dst_dim: usize, rank: usize, zero_output: bool) -> CoreResult<Self> {
        if src_dim == 0 || dst_dim == 0 || rank == 0 {
            return Err(CoreError::InvalidLayout(
                "LowRankFeatureBridge requires src_dim, dst_dim, rank >= 1",
            ));
        }
        let scale = (1.0_f32 / (src_dim as f32).sqrt()).min(0.25);
        let mut u_mat = Vec::with_capacity(rank * src_dim);
        for r in 0..rank {
            for c in 0..src_dim {
                let s = (((r * 131 + c * 17) as f32) * 0.13).sin() * scale;
                u_mat.push(s);
            }
        }
        let v_mat = if zero_output {
            vec![0.0_f32; dst_dim * rank]
        } else {
            let v_scale = (1.0_f32 / (rank as f32).sqrt()).min(0.25);
            (0..dst_dim * rank)
                .map(|i| (((i * 29 + 7) as f32) * 0.17).cos() * v_scale)
                .collect()
        };
        Ok(Self {
            src_dim,
            dst_dim,
            rank,
            u_mat,
            v_mat,
            bias: vec![0.0_f32; dst_dim],
        })
    }

    /// Projects a `[src_dim]` frozen source activation into `[dst_dim]` target hidden space.
    pub fn forward(&self, src_feat: &[f32]) -> CoreResult<Vec<f32>> {
        if src_feat.len() != self.src_dim {
            return Err(CoreError::InvalidLayout(
                "LowRankFeatureBridge input dimension mismatch",
            ));
        }
        let mut mid = vec![0.0_f32; self.rank];
        for (r, slot) in mid.iter_mut().enumerate() {
            let row = &self.u_mat[r * self.src_dim..(r + 1) * self.src_dim];
            *slot = row.iter().zip(src_feat.iter()).map(|(&a, &b)| a * b).sum();
        }
        let mut out = self.bias.clone();
        for (d, slot) in out.iter_mut().enumerate() {
            let row = &self.v_mat[d * self.rank..(d + 1) * self.rank];
            let dot: f32 = row.iter().zip(mid.iter()).map(|(&a, &b)| a * b).sum();
            *slot += dot;
        }
        Ok(out)
    }

    /// Performs one MSE supervised alignment SGD step towards `target_feat`, returning MSE loss.
    pub fn train_mse_step(
        &mut self,
        src_feat: &[f32],
        target_feat: &[f32],
        lr: f32,
    ) -> CoreResult<f32> {
        if src_feat.len() != self.src_dim || target_feat.len() != self.dst_dim {
            return Err(CoreError::InvalidLayout(
                "LowRankFeatureBridge train_mse_step dimension mismatch",
            ));
        }
        let mut mid = vec![0.0_f32; self.rank];
        for (r, slot) in mid.iter_mut().enumerate() {
            let row = &self.u_mat[r * self.src_dim..(r + 1) * self.src_dim];
            *slot = row.iter().zip(src_feat.iter()).map(|(&a, &b)| a * b).sum();
        }
        let mut pred = self.bias.clone();
        for (d, slot) in pred.iter_mut().enumerate() {
            let row = &self.v_mat[d * self.rank..(d + 1) * self.rank];
            let dot: f32 = row.iter().zip(mid.iter()).map(|(&a, &b)| a * b).sum();
            *slot += dot;
        }
        let inv_d = 2.0_f32 / (self.dst_dim as f32);
        let mut loss = 0.0_f32;
        let mut d_out = vec![0.0_f32; self.dst_dim];
        for i in 0..self.dst_dim {
            let diff = pred[i] - target_feat[i];
            loss += diff * diff / (self.dst_dim as f32);
            d_out[i] = diff * inv_d;
        }
        let mut d_mid = vec![0.0_f32; self.rank];
        for d in 0..self.dst_dim {
            let g = d_out[d];
            self.bias[d] -= lr * g;
            for r in 0..self.rank {
                let v_idx = d * self.rank + r;
                d_mid[r] += g * self.v_mat[v_idx];
                self.v_mat[v_idx] -= lr * g * mid[r];
            }
        }
        for r in 0..self.rank {
            let gm = d_mid[r];
            for c in 0..self.src_dim {
                self.u_mat[r * self.src_dim + c] -= lr * gm * src_feat[c];
            }
        }
        Ok(loss)
    }

    /// Exports this bridge as a multi-tensor `tv-compose-head-v1` [`HeadBundle`].
    #[must_use]
    pub fn to_head_bundle(
        &self,
        bundle_id: impl Into<String>,
        base_content_sha256: impl Into<String>,
        graph_semantic_digest: impl Into<String>,
        observer_spec_digest: impl Into<String>,
        provenance: impl Into<String>,
    ) -> HeadBundle {
        HeadBundle {
            schema: TV_COMPOSE_HEAD_SCHEMA_V1.to_string(),
            bundle_id: bundle_id.into(),
            base_content_sha256: base_content_sha256.into(),
            graph_semantic_digest: graph_semantic_digest.into(),
            observer_spec_digest: observer_spec_digest.into(),
            candidate_codec_version: 1,
            calibration_temp: 1.0,
            provenance: provenance.into(),
            tensors: vec![
                HeadTensorEntry {
                    name: "bridge.u".to_string(),
                    shape: vec![self.rank, self.src_dim],
                    values: self.u_mat.clone(),
                },
                HeadTensorEntry {
                    name: "bridge.v".to_string(),
                    shape: vec![self.dst_dim, self.rank],
                    values: self.v_mat.clone(),
                },
                HeadTensorEntry {
                    name: "bridge.bias".to_string(),
                    shape: vec![self.dst_dim],
                    values: self.bias.clone(),
                },
            ],
            signature_hex: None,
        }
    }
}

/// Action-conditioned JEPA latent predictor (`z_hat_{t+1} = W_z z_t + W_a a_t + b`)
/// with VICReg-style variance regularization & effective-rank collapse monitoring (`C18`/`C22`).
#[derive(Clone, Debug, PartialEq)]
pub struct ActionConditionedJepaPredictor {
    pub latent_dim: usize,
    pub action_dim: usize,
    pub w_z: Vec<f32>, // [latent_dim, latent_dim]
    pub w_a: Vec<f32>, // [latent_dim, action_dim]
    pub bias: Vec<f32>,
}

/// Diagnostic telemetry emitted per JEPA evaluation epoch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JepaMetrics {
    pub mse_loss: f32,
    pub cosine_similarity: f32,
    pub effective_rank: f32,
    pub collapsed: bool,
}

impl ActionConditionedJepaPredictor {
    pub fn new(latent_dim: usize, action_dim: usize) -> CoreResult<Self> {
        if latent_dim == 0 || action_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "ActionConditionedJepaPredictor requires positive dimensions",
            ));
        }
        // Start near identity on z_t so initial latent trajectories do not collapse!
        let mut w_z = vec![0.0_f32; latent_dim * latent_dim];
        for i in 0..latent_dim {
            w_z[i * latent_dim + i] = 1.0;
        }
        let scale = 0.05_f32 / (action_dim as f32).sqrt();
        let w_a: Vec<f32> = (0..latent_dim * action_dim)
            .map(|i| (((i * 23 + 3) as f32) * 0.11).sin() * scale)
            .collect();
        Ok(Self {
            latent_dim,
            action_dim,
            w_z,
            w_a,
            bias: vec![0.0_f32; latent_dim],
        })
    }

    pub fn predict(&self, z_t: &[f32], action_emb: &[f32]) -> CoreResult<Vec<f32>> {
        if z_t.len() != self.latent_dim || action_emb.len() != self.action_dim {
            return Err(CoreError::InvalidLayout(
                "ActionConditionedJepaPredictor dimension mismatch",
            ));
        }
        let mut out = self.bias.clone();
        for (i, slot) in out.iter_mut().enumerate() {
            let rz = &self.w_z[i * self.latent_dim..(i + 1) * self.latent_dim];
            let ra = &self.w_a[i * self.action_dim..(i + 1) * self.action_dim];
            let dz: f32 = rz.iter().zip(z_t.iter()).map(|(&a, &b)| a * b).sum();
            let da: f32 = ra.iter().zip(action_emb.iter()).map(|(&a, &b)| a * b).sum();
            *slot += dz + da;
        }
        Ok(out)
    }

    /// Runs one SGD update step minimizing `||z_hat_{t+1} - z_{t+1}||^2 / D`, returning MSE loss.
    pub fn train_step(
        &mut self,
        z_t: &[f32],
        action_emb: &[f32],
        z_next: &[f32],
        lr: f32,
    ) -> CoreResult<f32> {
        if z_next.len() != self.latent_dim {
            return Err(CoreError::InvalidLayout("JEPA z_next dimension mismatch"));
        }
        let pred = self.predict(z_t, action_emb)?;
        let inv_d = 2.0_f32 / (self.latent_dim as f32);
        let mut loss = 0.0_f32;
        for i in 0..self.latent_dim {
            let diff = pred[i] - z_next[i];
            loss += diff * diff / (self.latent_dim as f32);
            let g = diff * inv_d;
            self.bias[i] -= lr * g;
            for j in 0..self.latent_dim {
                self.w_z[i * self.latent_dim + j] -= lr * g * z_t[j];
            }
            for k in 0..self.action_dim {
                self.w_a[i * self.action_dim + k] -= lr * g * action_emb[k];
            }
        }
        Ok(loss)
    }

    /// Evaluates MSE, cosine similarity, and effective rank across a holdout batch of transitions.
    pub fn evaluate_batch(
        &self,
        batch: &[(Vec<f32>, Vec<f32>, Vec<f32>)],
        min_effective_rank: f32,
    ) -> CoreResult<JepaMetrics> {
        if batch.is_empty() {
            return Err(CoreError::InvalidLayout("empty JEPA evaluation batch"));
        }
        let mut total_mse = 0.0_f32;
        let mut total_cos = 0.0_f32;
        let mut preds = Vec::with_capacity(batch.len());
        for (z_t, a_t, z_next) in batch {
            let p = self.predict(z_t, a_t)?;
            let mse: f32 = p
                .iter()
                .zip(z_next.iter())
                .map(|(&x, &y)| (x - y) * (x - y))
                .sum::<f32>()
                / (self.latent_dim as f32);
            let dot: f32 = p.iter().zip(z_next.iter()).map(|(&x, &y)| x * y).sum();
            let np = p.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
            let nn = z_next.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
            total_mse += mse;
            total_cos += dot / (np * nn);
            preds.push(p);
        }
        let n = batch.len() as f32;
        let eff_rank = checked_effective_rank(&preds)?;
        Ok(JepaMetrics {
            mse_loss: total_mse / n,
            cosine_similarity: total_cos / n,
            effective_rank: eff_rank,
            collapsed: eff_rank < min_effective_rank,
        })
    }
}

/// Compatibility wrapper. For artifact decisions prefer checked_effective_rank.
/// Invalid inputs return NaN and must not be interpreted as pass or collapse.
#[must_use]
pub fn compute_effective_rank(x: &[Vec<f32>]) -> f32 {
    checked_effective_rank(x).unwrap_or(f32::NAN)
}

/// Entropy rank of the CENTERED COVARIANCE, not of unsquared singular values.
/// Reference CPU path: use all channels, diagonalize the smaller Gram matrix.
/// Never silently subsample. A zero matrix is assigned rank zero by convention.
pub fn checked_effective_rank(x: &[Vec<f32>]) -> CoreResult<f32> {
    let n = x.len();
    let d = x.first().map_or(0, Vec::len);
    if n < 2
        || d == 0
        || x.iter()
            .any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
    {
        return Err(CoreError::InvalidLayout(
            "rank requires >=2 finite, equal-width rows",
        ));
    }
    let m = d.min(n);
    let width = d.max(n);
    if m > 256
        || n.checked_mul(d)
            .and_then(|v| v.checked_mul(m))
            .is_none_or(|k| k > 134_217_728)
    {
        return Err(CoreError::InvalidLayout(
            "CPU reference Gram budget exceeded",
        ));
    }
    let mut mean = vec![0.0_f64; d];
    for row in x {
        for (acc, &v) in mean.iter_mut().zip(row) {
            *acc += f64::from(v);
        }
    }
    for v in &mut mean {
        *v /= n as f64;
    }
    let centered = |a: usize, b: usize| {
        let (r, c) = if n <= d { (a, b) } else { (b, a) };
        f64::from(x[r][c]) - mean[c]
    };
    let mut gram = vec![0.0; m * m];
    let mut trace = 0.0;
    for i in 0..m {
        for j in i..m {
            let dot = (0..width)
                .map(|k| centered(i, k) * centered(j, k))
                .sum::<f64>();
            gram[i * m + j] = dot;
            gram[j * m + i] = dot;
        }
        trace += gram[i * m + i];
    }
    if trace == 0.0 {
        return Ok(0.0);
    }
    for g in &mut gram {
        *g /= trace;
    }
    // Cyclic symmetric Jacobi: visit ALL off-diagonal pairs in each sweep.
    for _ in 0..48 {
        let mut changed = false;
        for p in 0..m {
            for q in p + 1..m {
                let a = gram[p * m + q];
                if a.abs() <= 1e-14 {
                    continue;
                }
                changed = true;
                let t0 = (gram[q * m + q] - gram[p * m + p]) / (2.0 * a);
                let t = t0.signum() / (t0.abs() + t0.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                gram[p * m + p] -= t * a;
                gram[q * m + q] += t * a;
                gram[p * m + q] = 0.0;
                gram[q * m + p] = 0.0;
                for r in 0..m {
                    if r == p || r == q {
                        continue;
                    }
                    let (u, v) = (gram[r * m + p], gram[r * m + q]);
                    gram[r * m + p] = c * u - s * v;
                    gram[p * m + r] = gram[r * m + p];
                    gram[r * m + q] = s * u + c * v;
                    gram[q * m + r] = gram[r * m + q];
                }
            }
        }
        if !changed {
            let eig: Vec<_> = (0..m)
                .map(|i| gram[i * m + i])
                .filter(|v| *v > 1e-14)
                .collect();
            let sum = eig.iter().sum::<f64>();
            if !sum.is_finite() || sum <= 0.0 {
                return Err(CoreError::InvalidLayout("invalid Gram spectrum"));
            }
            let h = eig
                .into_iter()
                .map(|v| {
                    let p = v / sum;
                    -p * p.ln()
                })
                .sum::<f64>();
            let rank = h.exp();
            if !rank.is_finite() || rank > (n - 1).min(d) as f64 + 1e-7 {
                return Err(CoreError::InvalidLayout("invalid centered rank"));
            }
            return Ok(rank as f32);
        }
    }
    Err(CoreError::InvalidLayout("Gram spectrum did not converge"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn rank_uses_all_channels_at_every_scale() {
        for offset in [0, 32, 62] {
            for scale in [1e-19_f32, 1.0, 1e19] {
                let mut x = vec![vec![0.0; 64]; 4];
                for (i, row) in x.iter_mut().enumerate() {
                    row[offset + i / 2] = if i % 2 == 0 { scale } else { -scale };
                }
                assert!((checked_effective_rank(&x).unwrap() - 2.0).abs() < 1e-6);
            }
        }
        let unequal = [vec![2., 0.], vec![-2., 0.], vec![0., 1.], vec![0., -1.]];
        assert!((checked_effective_rank(&unequal).unwrap() - 1.649_385).abs() < 1e-5);
        let mut simplex = vec![vec![0.; 64]; 40];
        for (i, row) in simplex.iter_mut().enumerate() {
            row[i] = 1.;
        }
        assert!((checked_effective_rank(&simplex).unwrap() - 39.).abs() < 1e-4);
    }

    #[test]
    fn reject_invalid_shape_nonfinite_and_oversized_rank() {
        for x in [
            vec![vec![1.]],
            vec![vec![1.], vec![]],
            vec![vec![f32::NAN], vec![1.]],
            vec![vec![0.; 257]; 257],
        ] {
            assert!(checked_effective_rank(&x).is_err());
        }
    }

    #[test]
    fn low_rank_bridge_converges_and_jepa_detects_collapse_vs_diverse_rank() {
        let mut bridge = LowRankFeatureBridge::new(6, 4, 3, false).unwrap();
        let src = vec![0.5, -0.3, 0.8, 0.2, -0.4, 0.6];
        let tgt = vec![0.2, 0.7, -0.5, 0.4];
        let loss0 = bridge.train_mse_step(&src, &tgt, 0.05).unwrap();
        let mut last = loss0;
        for _ in 0..80 {
            last = bridge.train_mse_step(&src, &tgt, 0.05).unwrap();
        }
        assert!(last < loss0 * 0.1, "loss0={loss0} last={last}");

        // Diverse embeddings -> high effective rank; identical embeddings -> collapsed (rank ~ 0)
        let diverse = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];
        assert!(compute_effective_rank(&diverse) > 2.5);
        let collapsed = vec![vec![1.0, 1.0, 1.0, 1.0]; 4];
        assert!(compute_effective_rank(&collapsed) < 0.01);
    }
}
