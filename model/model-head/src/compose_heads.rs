//! Multi-tensor `tv-compose-head-v1` codec, JEV candidate action scoring head, and
//! temperature-calibrated confidence/abstention head (`C16`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry, TV_COMPOSE_HEAD_SCHEMA_V1};

/// JEV bilinear/linear candidate action scoring head (`score(h, a_i) = (h @ W_h + a_i @ W_a + b) / T`).
#[derive(Clone, Debug, PartialEq)]
pub struct JevCandidateScoringHead {
    pub hidden_dim: usize,
    pub action_dim: usize,
    pub proj_hidden: Vec<f32>, // [action_dim, hidden_dim]
    pub bias: Vec<f32>,        // [action_dim]
    pub calibration_temp: f32,
}

impl JevCandidateScoringHead {
    /// Creates a deterministic small-initialized JEV candidate scoring head.
    #[must_use]
    pub fn new_zero_init(hidden_dim: usize, action_dim: usize, calibration_temp: f32) -> Self {
        Self {
            hidden_dim,
            action_dim,
            proj_hidden: vec![0.0_f32; action_dim.saturating_mul(hidden_dim)],
            bias: vec![0.0_f32; action_dim],
            calibration_temp: calibration_temp.max(1e-4),
        }
    }

    /// Scores each candidate action embedding `[action_dim]` against hidden state `h [hidden_dim]`.
    pub fn score_candidates(
        &self,
        hidden: &[f32],
        candidate_embeddings: &[Vec<f32>],
    ) -> CoreResult<Vec<f32>> {
        if hidden.len() != self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "JevCandidateScoringHead hidden dimension mismatch",
            ));
        }
        let mut query = vec![0.0_f32; self.action_dim];
        for (a, q_slot) in query.iter_mut().enumerate() {
            let row = &self.proj_hidden[a * self.hidden_dim..(a + 1) * self.hidden_dim];
            let mut dot = self.bias[a];
            for (&w, &x) in row.iter().zip(hidden.iter()) {
                dot += w * x;
            }
            *q_slot = dot;
        }
        let inv_t = 1.0_f32 / self.calibration_temp.max(1e-4);
        let mut scores = Vec::with_capacity(candidate_embeddings.len());
        for cand in candidate_embeddings {
            if cand.len() != self.action_dim {
                return Err(CoreError::InvalidLayout(
                    "JevCandidateScoringHead candidate embedding dimension mismatch",
                ));
            }
            let dot: f32 = query.iter().zip(cand.iter()).map(|(&a, &b)| a * b).sum();
            scores.push(dot * inv_t);
        }
        Ok(scores)
    }

    /// Converts this head into a multi-tensor [`HeadBundle`] (`tv-compose-head-v1`).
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
            calibration_temp: self.calibration_temp,
            provenance: provenance.into(),
            tensors: vec![
                HeadTensorEntry {
                    name: "weight".to_string(),
                    shape: vec![self.action_dim, self.hidden_dim],
                    values: self.proj_hidden.clone(),
                },
                HeadTensorEntry {
                    name: "bias".to_string(),
                    shape: vec![self.action_dim],
                    values: self.bias.clone(),
                },
            ],
            signature_hex: None,
        }
    }

    /// Reconstructs a [`JevCandidateScoringHead`] from a validated [`HeadBundle`].
    pub fn from_head_bundle(bundle: &HeadBundle) -> CoreResult<Self> {
        let w = bundle
            .tensors
            .iter()
            .find(|t| t.name == "weight")
            .ok_or(CoreError::InvalidLayout("HeadBundle missing weight tensor"))?;
        if w.shape.len() != 2 {
            return Err(CoreError::InvalidLayout(
                "JevCandidateScoringHead weight must be rank-2",
            ));
        }
        let action_dim = w.shape[0];
        let hidden_dim = w.shape[1];
        let bias = bundle
            .tensors
            .iter()
            .find(|t| t.name == "bias")
            .map_or_else(|| vec![0.0_f32; action_dim], |t| t.values.clone());
        if bias.len() != action_dim {
            return Err(CoreError::InvalidLayout(
                "JevCandidateScoringHead bias length mismatch",
            ));
        }
        Ok(Self {
            hidden_dim,
            action_dim,
            proj_hidden: w.values.clone(),
            bias,
            calibration_temp: bundle.calibration_temp.max(1e-4),
        })
    }
}

/// Temperature-calibrated confidence & abstention summary derived from candidate scores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibratedConfidenceOutput {
    pub best_index: usize,
    pub top1_prob: f32,
    pub top2_margin: f32,
    pub entropy_nats: f32,
    pub should_abstain: bool,
}

/// Computes softmax probabilities, top-1/top-2 margin, entropy, and abstention decision.
#[must_use]
pub fn evaluate_calibrated_confidence(
    scores: &[f32],
    calibration_temp: f32,
    abstain_threshold: f32,
) -> CalibratedConfidenceOutput {
    if scores.is_empty() {
        return CalibratedConfidenceOutput {
            best_index: 0,
            top1_prob: 0.0,
            top2_margin: 0.0,
            entropy_nats: 0.0,
            should_abstain: true,
        };
    }
    let inv_t = 1.0_f32 / calibration_temp.max(1e-4);
    let max_s = scores
        .iter()
        .copied()
        .map(|s| s * inv_t)
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = scores
        .iter()
        .map(|&s| f64::from(s * inv_t - max_s).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-18);
    let mut best_idx = 0_usize;
    let mut top1 = 0.0_f64;
    let mut top2 = 0.0_f64;
    let mut entropy = 0.0_f64;
    for (i, &e) in exps.iter().enumerate() {
        let p = e / sum;
        if p > 1e-15 {
            entropy -= p * p.ln();
        }
        if p >= top1 {
            top2 = top1;
            top1 = p;
            best_idx = i;
        } else if p > top2 {
            top2 = p;
        }
    }
    let top1_f = top1 as f32;
    CalibratedConfidenceOutput {
        best_index: best_idx,
        top1_prob: top1_f,
        top2_margin: (top1 - top2).max(0.0) as f32,
        entropy_nats: entropy as f32,
        should_abstain: top1_f < abstain_threshold,
    }
}

/// Saves a [`HeadBundle`] (`tv-compose-head-v1`) losslessly to `out_dir` with canonical JSON
/// manifest (`head_bundle.json`) and little-endian IEEE-754 tensor payload (`weights.f32.bin`).
pub fn save_head_bundle_dir(bundle: &HeadBundle, out_dir: &Path) -> CoreResult<String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;
    let content_sha = bundle.content_sha256();
    let mut raw_bin = Vec::new();
    let mut tensor_meta = Vec::with_capacity(bundle.tensors.len());
    for t in &bundle.tensors {
        let byte_offset = raw_bin.len();
        for &v in &t.values {
            raw_bin.extend_from_slice(&v.to_le_bytes());
        }
        let mut tm = BTreeMap::new();
        tm.insert("byte_len".to_string(), DocValue::Int((raw_bin.len() - byte_offset) as i64));
        tm.insert("byte_offset".to_string(), DocValue::Int(byte_offset as i64));
        tm.insert("name".to_string(), DocValue::Str(t.name.clone()));
        tm.insert(
            "shape".to_string(),
            DocValue::Array(t.shape.iter().map(|&d| DocValue::Int(d as i64)).collect()),
        );
        tensor_meta.push(DocValue::Table(tm));
    }

    let mut root = BTreeMap::new();
    root.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(bundle.base_content_sha256.clone()),
    );
    root.insert("bundle_id".to_string(), DocValue::Str(bundle.bundle_id.clone()));
    root.insert(
        "calibration_temp".to_string(),
        DocValue::Float(f64::from(bundle.calibration_temp)),
    );
    root.insert(
        "candidate_codec_version".to_string(),
        DocValue::Int(i64::from(bundle.candidate_codec_version)),
    );
    root.insert("content_sha256".to_string(), DocValue::Str(content_sha.clone()));
    root.insert(
        "graph_semantic_digest".to_string(),
        DocValue::Str(bundle.graph_semantic_digest.clone()),
    );
    root.insert(
        "observer_spec_digest".to_string(),
        DocValue::Str(bundle.observer_spec_digest.clone()),
    );
    root.insert("provenance".to_string(), DocValue::Str(bundle.provenance.clone()));
    root.insert("schema".to_string(), DocValue::Str(bundle.schema.clone()));
    if let Some(ref sig) = bundle.signature_hex {
        root.insert("signature_hex".to_string(), DocValue::Str(sig.clone()));
    }
    root.insert("tensors".to_string(), DocValue::Array(tensor_meta));

    fs::write(out_dir.join("weights.f32.bin"), &raw_bin)
        .map_err(|e| CoreError::IoError(format!("write weights.f32.bin: {e}")))?;
    fs::write(
        out_dir.join("head_bundle.json"),
        DocValue::Table(root).to_canonical_json(),
    )
    .map_err(|e| CoreError::IoError(format!("write head_bundle.json: {e}")))?;
    Ok(content_sha)
}

/// Loads and cryptographically verifies a [`HeadBundle`] directory from disk.
pub fn load_head_bundle_dir(dir: &Path) -> CoreResult<HeadBundle> {
    let raw_json = fs::read_to_string(dir.join("head_bundle.json"))
        .map_err(|e| CoreError::IoError(format!("read head_bundle.json: {e}")))?;
    let raw_bin = fs::read(dir.join("weights.f32.bin"))
        .map_err(|e| CoreError::IoError(format!("read weights.f32.bin: {e}")))?;
    let doc = parse_json_doc(&raw_json)?;
    let req_str = |k: &str| -> CoreResult<String> {
        doc.get(k)
            .and_then(DocValue::as_str)
            .map(ToOwned::to_owned)
            .ok_or(CoreError::ArtifactCorrupted("missing field in head_bundle.json"))
    };
    let expected_sha = req_str("content_sha256")?;
    let tensors_arr = doc
        .get("tensors")
        .and_then(DocValue::as_array)
        .ok_or(CoreError::ArtifactCorrupted("missing tensors array"))?;
    let mut tensors = Vec::with_capacity(tensors_arr.len());
    for tv in tensors_arr {
        let name = tv
            .get("name")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted("missing tensor name"))?
            .to_string();
        let off = tv
            .get("byte_offset")
            .and_then(DocValue::as_usize)
            .ok_or(CoreError::ArtifactCorrupted("missing byte_offset"))?;
        let len = tv
            .get("byte_len")
            .and_then(DocValue::as_usize)
            .ok_or(CoreError::ArtifactCorrupted("missing byte_len"))?;
        let end = off
            .checked_add(len)
            .ok_or(CoreError::ArtifactCorrupted("tensor byte range overflow"))?;
        if end > raw_bin.len() || len % 4 != 0 {
            return Err(CoreError::ArtifactCorrupted(
                "head tensor byte range out of bounds",
            ));
        }
        let shape_arr = tv
            .get("shape")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::ArtifactCorrupted("missing tensor shape"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(
                d.as_usize()
                    .ok_or(CoreError::ArtifactCorrupted("invalid tensor dim"))?,
            );
        }
        let values: Vec<f32> = raw_bin[off..end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        tensors.push(HeadTensorEntry {
            name,
            shape,
            values,
        });
    }
    let bundle = HeadBundle {
        schema: req_str("schema")?,
        bundle_id: req_str("bundle_id")?,
        base_content_sha256: req_str("base_content_sha256")?,
        graph_semantic_digest: req_str("graph_semantic_digest")?,
        observer_spec_digest: req_str("observer_spec_digest")?,
        candidate_codec_version: doc
            .get("candidate_codec_version")
            .and_then(DocValue::as_usize)
            .unwrap_or(1) as u32,
        calibration_temp: doc
            .get("calibration_temp")
            .and_then(DocValue::as_f64)
            .unwrap_or(1.0) as f32,
        provenance: req_str("provenance")?,
        tensors,
        signature_hex: doc
            .get("signature_hex")
            .and_then(DocValue::as_str)
            .map(ToOwned::to_owned),
    };
    let actual_sha = bundle.content_sha256();
    if actual_sha != expected_sha {
        return Err(CoreError::ArtifactVerify(
            "head_bundle.json content_sha256 mismatch on reload",
        ));
    }
    Ok(bundle)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn jev_head_bundle_roundtrips_bit_exact_and_scores_candidates() {
        let mut head = JevCandidateScoringHead::new_zero_init(4, 3, 1.0);
        head.proj_hidden = vec![
            1.0, 0.0, 0.0, 0.0, // row 0
            0.0, 1.0, 0.0, 0.0, // row 1
            0.0, 0.0, 1.0, 0.0, // row 2
        ];
        let bundle = head.to_head_bundle("jev-1", "base-sha", "graph-sha", "obs-sha", "trained");
        let tmp = std::env::temp_dir().join("tv_head_bundle_roundtrip_test");
        let _ = fs::remove_dir_all(&tmp);
        let sha = save_head_bundle_dir(&bundle, &tmp).unwrap();
        let reloaded = load_head_bundle_dir(&tmp).unwrap();
        assert_eq!(reloaded.content_sha256(), sha);
        let restored = JevCandidateScoringHead::from_head_bundle(&reloaded).unwrap();
        let scores = restored
            .score_candidates(&[2.0, 0.5, -1.0, 0.0], &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]])
            .unwrap();
        assert!(scores[0] > scores[1]);
        let conf = evaluate_calibrated_confidence(&scores, 1.0, 0.5);
        assert_eq!(conf.best_index, 0);
        assert!(!conf.should_abstain);
        let _ = fs::remove_dir_all(&tmp);
    }
}
