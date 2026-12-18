//! Multi-tensor `tv-compose-head-v1` codec, JEV candidate action scoring head, and
//! temperature-calibrated confidence/abstention head (`C16`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry, TV_COMPOSE_HEAD_SCHEMA_V1};

pub use crate::jev_mor::{
    BOUNDED_QUERY_NAMES, BoundedDecisionRequest, BoundedQueryScores, CalibratedDecisionOutput,
    DomainScores, JEV_DOMAIN_OBJECTIVE_NAMES, JevDomainObjective, JevMoRDecisionHead,
    LoopPassAwareWriteback, NUM_BOUNDED_PREJUDGMENT_QUERIES, NUM_JEV_DOMAIN_OBJECTIVES,
    TV_COMPOSE_JEV_SCHEMA_V2, WritebackPassTracker, deterministic_action_embedding,
};
pub use crate::readout_io::{
    DECISION_CONFIG_FILE, DecisionConfig, READOUT_SAFETENSORS_FILE, ReadoutExportReceipt,
    decode_safetensors_to_f32, encode_f32_safetensors, export_head_bundle_to_readout_dir,
    import_readout_dir_to_head_bundle,
};

/// JEV bilinear/linear candidate action scoring head.
/// Produces RAW unscaled logits (`score(h, a_i) = <h @ W_h^T + b, a_i>`); temperature scaling
/// MUST be applied exactly once downstream via [`calibrate_once`] or [`evaluate_calibrated_confidence`].
#[derive(Clone, Debug, PartialEq)]
pub struct JevCandidateScoringHead {
    pub hidden_dim: usize,
    pub action_dim: usize,
    pub proj_hidden: Vec<f32>, // [action_dim, hidden_dim]
    pub bias: Vec<f32>,        // [action_dim]
    pub calibration_temp: f32,
}

/// Strongly-typed uncalibrated raw action logits (temperature scaling NOT yet applied).
#[derive(Clone, Debug, PartialEq)]
pub struct RawActionScores {
    logits: Vec<f32>,
}

impl RawActionScores {
    pub fn try_new(logits: Vec<f32>) -> CoreResult<Self> {
        if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "RawActionScores requires non-empty finite logits",
            ));
        }
        Ok(Self { logits })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.logits
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.logits.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.logits.is_empty()
    }
}

/// Strongly-typed temperature-calibrated action probabilities.
/// Constructed ONLY via [`calibrate_once`] from [`RawActionScores`], making double-temperature
/// scaling impossible by construction (`A4.08` / T10 fix).
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedActionProbs {
    probs: Vec<f32>,
    applied_temperature: f32,
}

impl CalibratedActionProbs {
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.probs
    }

    #[must_use]
    pub const fn applied_temperature(&self) -> f32 {
        self.applied_temperature
    }

    /// Evaluates abstention directly on already-calibrated probabilities (NEVER re-dividing by `T`).
    #[must_use]
    pub fn should_abstain(&self, abstain_threshold: f32) -> bool {
        self.to_confidence_output(abstain_threshold).should_abstain
    }

    /// Computes best action, top-1 prob, top-2 margin, entropy, and abstention decision
    /// directly from already-calibrated probabilities without any further temperature division.
    #[must_use]
    pub fn to_confidence_output(&self, abstain_threshold: f32) -> CalibratedConfidenceOutput {
        if self.probs.is_empty() {
            return CalibratedConfidenceOutput {
                best_index: 0,
                top1_prob: 0.0,
                top2_margin: 0.0,
                entropy_nats: 0.0,
                should_abstain: true,
            };
        }
        let mut best_idx = 0_usize;
        let mut top1 = -1.0_f64;
        let mut top2 = 0.0_f64;
        let mut entropy = 0.0_f64;
        for (i, &pf) in self.probs.iter().enumerate() {
            let p = f64::from(pf);
            if p > 1e-15 {
                entropy -= p * p.ln();
            }
            if p > top1 {
                if top1 >= 0.0 {
                    top2 = top1;
                }
                top1 = p;
                best_idx = i;
            } else if p > top2 {
                top2 = p;
            }
        }
        let top1_f = top1.max(0.0) as f32;
        CalibratedConfidenceOutput {
            best_index: best_idx,
            top1_prob: top1_f,
            top2_margin: (top1.max(0.0) - top2).max(0.0) as f32,
            entropy_nats: entropy as f32,
            should_abstain: top1_f < abstain_threshold,
        }
    }
}

/// Applies temperature scaling EXACTLY ONCE to [`RawActionScores`] via FP64 stable softmax.
pub fn calibrate_once(raw: &RawActionScores, temp: f32) -> CoreResult<CalibratedActionProbs> {
    if !temp.is_finite() || temp <= 0.0 {
        return Err(CoreError::Config(
            "calibrate_once requires finite temperature > 0",
        ));
    }
    let t = f64::from(temp);
    let max_s = raw
        .logits
        .iter()
        .map(|&s| f64::from(s) / t)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = raw
        .logits
        .iter()
        .map(|&s| (f64::from(s) / t - max_s).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(CoreError::NumericalFault(
            "degenerate softmax denominator in calibrate_once",
        ));
    }
    let probs: Vec<f32> = exps.into_iter().map(|e| (e / sum) as f32).collect();
    Ok(CalibratedActionProbs {
        probs,
        applied_temperature: temp,
    })
}

/// Audits externally supplied probabilities against `raw` and `temp`, rejecting double-temperature
/// scaling (e.g., scaling by `T^2`) or inconsistent distributions!
pub fn verify_single_temperature_calibration(
    raw: &RawActionScores,
    observed_probs: &[f32],
    temp: f32,
) -> CoreResult<()> {
    let expected = calibrate_once(raw, temp)?;
    if observed_probs.len() != expected.probs.len() {
        return Err(CoreError::InvalidLayout(
            "calibrated probability length mismatch",
        ));
    }
    for (&obs, &exp) in observed_probs.iter().zip(&expected.probs) {
        if !obs.is_finite() || (obs - exp).abs() > 1e-4 {
            return Err(CoreError::NumericalFault(
                "calibrated probabilities disagree with single-temperature softmax (possible double calibration)",
            ));
        }
    }
    Ok(())
}

/// Holdout calibration quality metrics (`A4.08`): Brier score & Expected Calibration Error (ECE).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoldoutCalibrationMetrics {
    pub sample_count: usize,
    pub brier_score: f64,
    pub ece: f64,
    pub accuracy: f64,
    pub mean_confidence: f64,
}

/// Computes multi-class Brier score and top-1 Expected Calibration Error (ECE) over holdout predictions.
pub fn compute_holdout_calibration_metrics(
    holdout: &[(CalibratedActionProbs, usize)],
    num_bins: usize,
) -> CoreResult<HoldoutCalibrationMetrics> {
    if holdout.is_empty() || num_bins == 0 {
        return Err(CoreError::Config(
            "holdout calibration metrics require non-empty holdout and num_bins >= 1",
        ));
    }
    let n = holdout.len();
    let mut brier_sum = 0.0_f64;
    let mut correct_total = 0_usize;
    let mut conf_total = 0.0_f64;

    let mut bin_count = vec![0_usize; num_bins];
    let mut bin_conf = vec![0.0_f64; num_bins];
    let mut bin_acc = vec![0.0_f64; num_bins];

    for (cal, label) in holdout {
        let probs = cal.as_slice();
        if *label >= probs.len() {
            return Err(CoreError::InvalidLayout(
                "holdout label index exceeds action count",
            ));
        }
        let mut row_brier = 0.0_f64;
        for (c, &p) in probs.iter().enumerate() {
            let y = if c == *label { 1.0_f64 } else { 0.0_f64 };
            let diff = f64::from(p) - y;
            row_brier += diff * diff;
        }
        brier_sum += row_brier;

        let out = cal.to_confidence_output(0.0);
        let conf = f64::from(out.top1_prob).clamp(0.0, 1.0);
        let is_correct = usize::from(out.best_index == *label);
        correct_total += is_correct;
        conf_total += conf;

        let mut b = (conf * (num_bins as f64)).floor() as usize;
        if b >= num_bins {
            b = num_bins - 1;
        }
        bin_count[b] += 1;
        bin_conf[b] += conf;
        bin_acc[b] += is_correct as f64;
    }

    let mut ece = 0.0_f64;
    for b in 0..num_bins {
        if bin_count[b] > 0 {
            let cnt = bin_count[b] as f64;
            let avg_conf = bin_conf[b] / cnt;
            let avg_acc = bin_acc[b] / cnt;
            ece += (cnt / (n as f64)) * (avg_acc - avg_conf).abs();
        }
    }

    Ok(HoldoutCalibrationMetrics {
        sample_count: n,
        brier_score: brier_sum / (n as f64),
        ece,
        accuracy: (correct_total as f64) / (n as f64),
        mean_confidence: conf_total / (n as f64),
    })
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

    /// Computes RAW uncalibrated scores as strongly-typed [`RawActionScores`].
    /// Temperature scaling is NOT applied here (apply once via [`calibrate_once`]).
    pub fn score_candidates_raw(
        &self,
        hidden: &[f32],
        candidate_embeddings: &[Vec<f32>],
    ) -> CoreResult<RawActionScores> {
        let scores = self.score_candidates(hidden, candidate_embeddings)?;
        RawActionScores::try_new(scores)
    }

    /// Scores each candidate action embedding `[action_dim]` against hidden state `h [hidden_dim]`,
    /// returning RAW uncalibrated logits (T10 fix: never pre-divides by `calibration_temp`!).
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
        if hidden.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite hidden state in JevCandidateScoringHead",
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
        let mut scores = Vec::with_capacity(candidate_embeddings.len());
        for cand in candidate_embeddings {
            if cand.len() != self.action_dim {
                return Err(CoreError::InvalidLayout(
                    "JevCandidateScoringHead candidate embedding dimension mismatch",
                ));
            }
            if cand.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite candidate embedding in JevCandidateScoringHead",
                ));
            }
            let dot: f32 = query.iter().zip(cand.iter()).map(|(&a, &b)| a * b).sum();
            scores.push(dot);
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
        tm.insert(
            "byte_len".to_string(),
            DocValue::Int((raw_bin.len() - byte_offset) as i64),
        );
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
    root.insert(
        "bundle_id".to_string(),
        DocValue::Str(bundle.bundle_id.clone()),
    );
    root.insert(
        "calibration_temp".to_string(),
        DocValue::Float(f64::from(bundle.calibration_temp)),
    );
    root.insert(
        "candidate_codec_version".to_string(),
        DocValue::Int(i64::from(bundle.candidate_codec_version)),
    );
    root.insert(
        "content_sha256".to_string(),
        DocValue::Str(content_sha.clone()),
    );
    root.insert(
        "graph_semantic_digest".to_string(),
        DocValue::Str(bundle.graph_semantic_digest.clone()),
    );
    root.insert(
        "observer_spec_digest".to_string(),
        DocValue::Str(bundle.observer_spec_digest.clone()),
    );
    root.insert(
        "provenance".to_string(),
        DocValue::Str(bundle.provenance.clone()),
    );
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
            .ok_or(CoreError::ArtifactCorrupted(
                "missing field in head_bundle.json",
            ))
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
            .score_candidates(
                &[2.0, 0.5, -1.0, 0.0],
                &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
            )
            .unwrap();
        assert!(scores[0] > scores[1]);
        let conf = evaluate_calibrated_confidence(&scores, 1.0, 0.5);
        assert_eq!(conf.best_index, 0);
        assert!(!conf.should_abstain);
        let _ = fs::remove_dir_all(&tmp);
    }
}
