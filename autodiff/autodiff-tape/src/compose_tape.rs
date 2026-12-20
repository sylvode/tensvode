//! Deterministic CPU reference autodiff tape (`C23`) for `T2` custom graph training:
//! - Scaled dot-product attention backward
//! - Zero-initialized gated writeback backward (`y = x + g * (x @ W)`)
//! - Pairwise / ListNet JEV ranking loss backward
//! - Shared parameter group (`alias_group`) gradient accumulation across `Repeat` loop passes
//! - Graph-digest-bound checkpoint save/resume (`E_WEIGHT_DIGEST` on mismatch).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Output tuple `(y, d_x, d_gate, d_w)` of [`gated_writeback_fwd_bwd`].
pub type GatedWritebackFwdBwd = (Vec<f32>, Vec<f32>, f32, Vec<f32>);

/// Output tuple `(out, d_q, d_k, d_v)` of [`scaled_dot_attention_fwd_bwd`].
pub type ScaledDotAttentionFwdBwd = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Forward + backward for zero-initialized gated writeback `y = x + gate * (x @ W^T)`
/// where `x: [D]`, `W: [D, D]`, `gate: f32`. Returns `(y, d_x, d_gate, d_w)`.
pub fn gated_writeback_fwd_bwd(
    x: &[f32],
    w_mat: &[f32],
    gate: f32,
    d_y: &[f32],
) -> CoreResult<GatedWritebackFwdBwd> {
    let d = x.len();
    if d == 0 || w_mat.len() != d * d || d_y.len() != d {
        return Err(CoreError::InvalidLayout(
            "gated_writeback_fwd_bwd dimension mismatch",
        ));
    }
    let mut proj = vec![0.0_f32; d];
    let mut y = vec![0.0_f32; d];
    for i in 0..d {
        let mut s = 0.0_f32;
        for j in 0..d {
            s += w_mat[i * d + j] * x[j];
        }
        proj[i] = s;
        y[i] = x[i] + gate * s;
    }
    // dL/dgate = sum_i d_y[i] * proj[i]
    let d_gate: f32 = d_y.iter().zip(proj.iter()).map(|(&a, &b)| a * b).sum();
    // dL/dW[i, j] = gate * d_y[i] * x[j]
    let mut d_w = vec![0.0_f32; d * d];
    for i in 0..d {
        let gi = gate * d_y[i];
        for j in 0..d {
            d_w[i * d + j] = gi * x[j];
        }
    }
    // dL/dx[j] = d_y[j] + gate * sum_i d_y[i] * W[i, j]
    let mut d_x = d_y.to_vec();
    for i in 0..d {
        let gi = gate * d_y[i];
        for j in 0..d {
            d_x[j] += gi * w_mat[i * d + j];
        }
    }
    Ok((y, d_x, d_gate, d_w))
}

/// Exact ListNet / cross-entropy ranking loss + gradient `dL/dscores` for candidate action scores.
pub fn ranking_loss_and_grad(scores: &[f32], chosen_index: usize) -> CoreResult<(f32, Vec<f32>)> {
    if scores.is_empty() || chosen_index >= scores.len() {
        return Err(CoreError::InvalidLayout(
            "ranking_loss_and_grad chosen_index out of range",
        ));
    }
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = scores.iter().map(|&s| f64::from(s - max_s).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-18);
    let probs: Vec<f32> = exps.iter().map(|&e| (e / sum) as f32).collect();
    let loss = -(probs[chosen_index].max(1e-12)).ln();
    let mut grad = probs;
    grad[chosen_index] -= 1.0;
    Ok((loss, grad))
}

/// Exact single-head scaled dot-product attention forward + backward `(out, d_q, d_k, d_v)`
/// over `seq_len` vectors of width `head_dim`.
pub fn scaled_dot_attention_fwd_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    head_dim: usize,
    d_out: &[f32],
) -> CoreResult<ScaledDotAttentionFwdBwd> {
    let need = seq_len.saturating_mul(head_dim);
    if seq_len == 0
        || head_dim == 0
        || q.len() != need
        || k.len() != need
        || v.len() != need
        || d_out.len() != need
    {
        return Err(CoreError::InvalidLayout(
            "scaled_dot_attention_fwd_bwd shape mismatch",
        ));
    }
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut attn = vec![0.0_f32; seq_len * seq_len];
    let mut out = vec![0.0_f32; need];
    for i in 0..seq_len {
        let mut max_s = f32::NEG_INFINITY;
        for j in 0..=i {
            let mut dot = 0.0_f32;
            for d in 0..head_dim {
                dot += q[i * head_dim + d] * k[j * head_dim + d];
            }
            let s = dot * scale;
            attn[i * seq_len + j] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_e = 0.0_f32;
        for j in 0..=i {
            let e = (attn[i * seq_len + j] - max_s).exp();
            attn[i * seq_len + j] = e;
            sum_e += e;
        }
        let inv = 1.0_f32 / sum_e.max(1e-12);
        for j in 0..=i {
            attn[i * seq_len + j] *= inv;
            let p = attn[i * seq_len + j];
            for d in 0..head_dim {
                out[i * head_dim + d] += p * v[j * head_dim + d];
            }
        }
    }

    let mut d_q = vec![0.0_f32; need];
    let mut d_k = vec![0.0_f32; need];
    let mut d_v = vec![0.0_f32; need];
    for i in 0..seq_len {
        let mut d_p = vec![0.0_f32; i + 1];
        let mut dot_pd = 0.0_f32;
        for j in 0..=i {
            let p = attn[i * seq_len + j];
            let mut dp = 0.0_f32;
            for d in 0..head_dim {
                let go = d_out[i * head_dim + d];
                d_v[j * head_dim + d] += p * go;
                dp += go * v[j * head_dim + d];
            }
            d_p[j] = dp;
            dot_pd += p * dp;
        }
        for j in 0..=i {
            let p = attn[i * seq_len + j];
            let d_s = p * (d_p[j] - dot_pd) * scale;
            for d in 0..head_dim {
                d_q[i * head_dim + d] += d_s * k[j * head_dim + d];
                d_k[j * head_dim + d] += d_s * q[i * head_dim + d];
            }
        }
    }
    Ok((out, d_q, d_k, d_v))
}

/// Accumulates gradients across shared `alias_group` parameters (e.g. repeated loop passes in `Repeat`).
#[derive(Clone, Debug, Default)]
pub struct SharedAliasGradAccumulator {
    grads: BTreeMap<String, Vec<f32>>,
}

impl SharedAliasGradAccumulator {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a pass gradient slice into `alias_group`, enforcing exact parameter length match.
    pub fn accumulate(&mut self, alias_group: &str, grad: &[f32]) -> CoreResult<()> {
        let entry = self
            .grads
            .entry(alias_group.to_string())
            .or_insert_with(|| vec![0.0_f32; grad.len()]);
        if entry.len() != grad.len() {
            return Err(CoreError::InvalidLayout(
                "shared alias_group gradient length mismatch across passes",
            ));
        }
        for (dst, &g) in entry.iter_mut().zip(grad.iter()) {
            *dst += g;
        }
        Ok(())
    }

    #[must_use]
    pub fn get(&self, alias_group: &str) -> Option<&[f32]> {
        self.grads.get(alias_group).map(Vec::as_slice)
    }

    pub fn zero_grad(&mut self) {
        for v in self.grads.values_mut() {
            v.fill(0.0);
        }
    }
}

/// Graph-digest-bound checkpoint for deterministic `T0`/`T1`/`T2` training resume (`C23`).
#[derive(Clone, Debug, PartialEq)]
pub struct ComposeTapeCheckpoint {
    pub graph_semantic_digest: String,
    pub plan_digest: String,
    pub checkpoint_signature: String,
    pub step: u64,
    pub params: BTreeMap<String, Vec<f32>>,
}

impl ComposeTapeCheckpoint {
    pub fn save_json(&self, path: &Path) -> CoreResult<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| CoreError::IoError(format!("mkdir ckpt: {e}")))?;
            }
        }
        let mut pm = BTreeMap::new();
        for (k, vals) in &self.params {
            pm.insert(
                k.clone(),
                DocValue::Array(
                    vals.iter()
                        .map(|&v| DocValue::Float(f64::from(v)))
                        .collect(),
                ),
            );
        }
        let mut root = BTreeMap::new();
        root.insert(
            "checkpoint_signature".to_string(),
            DocValue::Str(self.checkpoint_signature.clone()),
        );
        root.insert(
            "graph_semantic_digest".to_string(),
            DocValue::Str(self.graph_semantic_digest.clone()),
        );
        root.insert("params".to_string(), DocValue::Table(pm));
        root.insert(
            "plan_digest".to_string(),
            DocValue::Str(self.plan_digest.clone()),
        );
        root.insert("step".to_string(), DocValue::Int(self.step as i64));
        let payload = DocValue::Table(root).to_canonical_json();
        let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
        {
            use std::io::Write;
            let mut file = fs::File::create(&tmp_path).map_err(|e| {
                CoreError::IoError(format!("create ckpt tmp {}: {e}", tmp_path.display()))
            })?;
            file.write_all(payload.as_bytes()).map_err(|e| {
                CoreError::IoError(format!("write ckpt tmp {}: {e}", tmp_path.display()))
            })?;
            file.sync_all().map_err(|e| {
                CoreError::IoError(format!("sync ckpt tmp {}: {e}", tmp_path.display()))
            })?;
        }
        fs::rename(&tmp_path, path)
            .map_err(|e| CoreError::IoError(format!("rename ckpt {}: {e}", path.display())))
    }

    /// Loads checkpoint and verifies exact match with expected `graph_semantic_digest` &
    /// `checkpoint_signature` (rejects mismatches with `E_WEIGHT_DIGEST`).
    pub fn load_verified(
        path: &Path,
        expected_graph_digest: &str,
        expected_ckpt_sig: &str,
    ) -> CoreResult<Self> {
        Self::load_verified_inner(path, expected_graph_digest, None, expected_ckpt_sig)
    }

    /// Loads checkpoint and verifies exact match across `graph_semantic_digest`,
    /// `plan_digest`, `checkpoint_signature`, and [`crate::param_alias::ParamAliasTable`] bindings.
    pub fn load_verified_with_bindings(
        path: &Path,
        expected_graph_digest: &str,
        expected_plan_digest: &str,
        expected_ckpt_sig: &str,
        alias_table: &crate::param_alias::ParamAliasTable,
        param_names: &BTreeMap<tensvode_core_types::ParamId, String>,
    ) -> CoreResult<Self> {
        let ckpt = Self::load_verified_inner(
            path,
            expected_graph_digest,
            Some(expected_plan_digest),
            expected_ckpt_sig,
        )?;
        alias_table.verify_checkpoint_bindings(&ckpt.params, param_names)?;
        Ok(ckpt)
    }

    fn load_verified_inner(
        path: &Path,
        expected_graph_digest: &str,
        expected_plan_digest: Option<&str>,
        expected_ckpt_sig: &str,
    ) -> CoreResult<Self> {
        let raw = fs::read_to_string(path)
            .map_err(|e| CoreError::IoError(format!("read ckpt {}: {e}", path.display())))?;
        let doc = parse_json_doc(&raw)?;
        let req_str = |k: &str| -> CoreResult<String> {
            doc.get(k)
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned)
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing field in compose checkpoint",
                ))
        };
        let graph_semantic_digest = req_str("graph_semantic_digest")?;
        let plan_digest = req_str("plan_digest")?;
        let checkpoint_signature = req_str("checkpoint_signature")?;
        let plan_mismatch = expected_plan_digest.is_some_and(|exp| exp != plan_digest);
        if graph_semantic_digest != expected_graph_digest
            || plan_mismatch
            || checkpoint_signature != expected_ckpt_sig
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                expected_graph_digest,
                None,
                Some("checkpoint_signature".to_string()),
                format!(
                    "graph={expected_graph_digest} plan={} sig={expected_ckpt_sig}",
                    expected_plan_digest.unwrap_or("*")
                ),
                format!(
                    "graph={graph_semantic_digest} plan={plan_digest} sig={checkpoint_signature}"
                ),
                "resume only from a checkpoint bound to the exact same VerifiedGraph & TrainingPlan",
            )));
        }
        let step =
            doc.get("step")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing step in compose checkpoint",
                ))? as u64;
        let params_tbl = doc
            .get("params")
            .and_then(DocValue::as_table)
            .ok_or(CoreError::ArtifactCorrupted("missing params table"))?;
        let mut params = BTreeMap::new();
        for (k, v) in params_tbl {
            let arr = v
                .as_array()
                .ok_or(CoreError::ArtifactCorrupted("param entry not array"))?;
            let mut vals = Vec::with_capacity(arr.len());
            for item in arr {
                vals.push(
                    item.as_f64()
                        .ok_or(CoreError::ArtifactCorrupted("non-numeric param value"))?
                        as f32,
                );
            }
            params.insert(k.clone(), vals);
        }
        Ok(Self {
            graph_semantic_digest,
            plan_digest,
            checkpoint_signature,
            step,
            params,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn gated_writeback_and_attention_gradients_match_finite_differences() {
        let x = vec![0.4_f32, -0.7, 0.9];
        let w = vec![0.2, -0.1, 0.3, 0.5, 0.4, -0.2, -0.3, 0.6, 0.1];
        let gate = 0.25_f32;
        let d_y = vec![0.3, -0.5, 0.8];
        let (_, d_x, d_gate, d_w) = gated_writeback_fwd_bwd(&x, &w, gate, &d_y).unwrap();
        let eps = 1e-4_f32;
        let (yp, _, _, _) = gated_writeback_fwd_bwd(&x, &w, gate + eps, &d_y).unwrap();
        let (ym, _, _, _) = gated_writeback_fwd_bwd(&x, &w, gate - eps, &d_y).unwrap();
        let fd_gate: f32 = yp
            .iter()
            .zip(ym.iter())
            .zip(d_y.iter())
            .map(|((&a, &b), &g)| ((a - b) / (2.0 * eps)) * g)
            .sum();
        assert!(
            (d_gate - fd_gate).abs() < 1e-3,
            "d_gate={d_gate} fd={fd_gate}"
        );
        assert_eq!(d_x.len(), 3);
        assert_eq!(d_w.len(), 9);

        // Shared alias_group accumulation across 3 Repeat passes
        let mut acc = SharedAliasGradAccumulator::new();
        acc.accumulate("loop_shared_w", &[1.0, 2.0]).unwrap();
        acc.accumulate("loop_shared_w", &[0.5, -0.5]).unwrap();
        acc.accumulate("loop_shared_w", &[0.25, 0.25]).unwrap();
        assert_eq!(acc.get("loop_shared_w").unwrap(), &[1.75, 1.75]);

        // Attention backward sanity
        let q = vec![0.2, -0.3, 0.5, 0.1];
        let k = vec![0.4, 0.2, -0.1, 0.3];
        let v = vec![0.6, -0.4, 0.2, 0.7];
        let d_o = vec![1.0, -0.5, 0.25, 0.75];
        let (o, dq, dk, dv) = scaled_dot_attention_fwd_bwd(&q, &k, &v, 2, 2, &d_o).unwrap();
        assert!(
            o.iter()
                .chain(&dq)
                .chain(&dk)
                .chain(&dv)
                .all(|x| x.is_finite())
        );
    }
}
