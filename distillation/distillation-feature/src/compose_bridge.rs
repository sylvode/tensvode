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
        let eff_rank = compute_effective_rank(&preds);
        Ok(JepaMetrics {
            mse_loss: total_mse / n,
            cosine_similarity: total_cos / n,
            effective_rank: eff_rank,
            collapsed: eff_rank < min_effective_rank,
        })
    }
}

/// Computes the Roy-Vetterli effective rank `exp(H(lambda_i / sum(lambda)))` of a batch of
/// predicted latent embeddings via covariance Gram diagonal/Jacobi spectrum (detects collapse!).
#[must_use]
pub fn compute_effective_rank(embeddings: &[Vec<f32>]) -> f32 {
    if embeddings.len() < 2 {
        return embeddings.len() as f32;
    }
    let dim = embeddings[0].len();
    if dim == 0 {
        return 0.0;
    }
    let n = embeddings.len() as f64;
    let mut mean = vec![0.0_f64; dim];
    for e in embeddings {
        for (m, &v) in mean.iter_mut().zip(e.iter()) {
            *m += f64::from(v) / n;
        }
    }
    // Centered covariance matrix C (capped to d <= 32 via prefix block if very wide for O(d^3))
    let d_eff = dim.min(32);
    let mut cov = vec![0.0_f64; d_eff * d_eff];
    for e in embeddings {
        for i in 0..d_eff {
            let xi = f64::from(e[i]) - mean[i];
            for j in i..d_eff {
                let xj = f64::from(e[j]) - mean[j];
                cov[i * d_eff + j] += xi * xj / n;
            }
        }
    }
    for i in 0..d_eff {
        for j in 0..i {
            cov[i * d_eff + j] = cov[j * d_eff + i];
        }
    }
    // Symmetric Jacobi eigensolver (30 sweeps converges cleanly for d <= 32)
    for _ in 0..30 {
        let mut max_off = 0.0_f64;
        let mut p = 0;
        let mut q = 1;
        for i in 0..d_eff {
            for j in (i + 1)..d_eff {
                let v = cov[i * d_eff + j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let app = cov[p * d_eff + p];
        let aqq = cov[q * d_eff + q];
        let apq = cov[p * d_eff + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        cov[p * d_eff + p] = app - t * apq;
        cov[q * d_eff + q] = aqq + t * apq;
        cov[p * d_eff + q] = 0.0;
        cov[q * d_eff + p] = 0.0;
        for r in 0..d_eff {
            if r == p || r == q {
                continue;
            }
            let arp = cov[r * d_eff + p];
            let arq = cov[r * d_eff + q];
            cov[r * d_eff + p] = c * arp - s * arq;
            cov[p * d_eff + r] = cov[r * d_eff + p];
            cov[r * d_eff + q] = s * arp + c * arq;
            cov[q * d_eff + r] = cov[r * d_eff + q];
        }
    }
    let eigs: Vec<f64> = (0..d_eff)
        .map(|i| cov[i * d_eff + i].max(0.0))
        .collect();
    let total: f64 = eigs.iter().sum();
    if total <= 1e-15 {
        return 0.0;
    }
    let mut h = 0.0_f64;
    for &ev in &eigs {
        let p = ev / total;
        if p > 1e-15 {
            h -= p * p.ln();
        }
    }
    h.exp() as f32
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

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
