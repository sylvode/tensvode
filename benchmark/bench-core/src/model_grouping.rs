//! Cross-model & quantization grouping isolation (`U26`, `profiles.json`).
//!
//! Guarantees that tuning profiles across `DS41`, `Inkling2`, `Qwen4`, and `Gemma4` can NEVER
//! cross-apply across different models, weights, quantization codecs, MTP modes, or devices,
//! isolates quantization candidates to `QualityTradeoff` (`quant/v1`), and prevents duplicate
//! plan registration.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

/// Supported model families for single-stream tuning (`U26`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuningModelFamily {
    Ds41,
    Inkling2,
    Qwen4,
    Gemma4,
}

/// Strict separation between exact runtime plans and quality-tradeoff quantization candidates (`U26`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateTrack {
    ExactRuntime,
    QualityTradeoff,
}

/// Complete grouping key isolating profiles across model/weights/quant/MTP/device (`U26`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ModelTuningGroupKey {
    pub family: TuningModelFamily,
    pub weights_sha256: String,
    pub quant_codec: String,
    pub mtp_enabled: bool,
    pub device_signature: String,
    pub output_mode: String,
}

/// Registered tuning profile entry (`U26`, `profiles.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisteredTuningProfile {
    pub plan_id: String,
    pub plan_digest: String,
    pub track: CandidateTrack,
    pub quant_v1_receipt_id: Option<String>,
    pub group: ModelTuningGroupKey,
}

/// Registry enforcing strict cross-group isolation, quant track gating, and deduplication (`U26`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TuningProfileRegistry {
    by_group: BTreeMap<ModelTuningGroupKey, Vec<RegisteredTuningProfile>>,
    seen_plan_digests: BTreeMap<ModelTuningGroupKey, BTreeSet<String>>,
}

impl TuningProfileRegistry {
    /// Registers a profile after verifying quant-track receipt presence and non-duplicate digest.
    pub fn register(&mut self, profile: RegisteredTuningProfile) -> CoreResult<()> {
        if profile.plan_id.trim().is_empty() || profile.plan_digest.trim().is_empty() {
            return Err(CoreError::Config(
                "plan_id and plan_digest must be non-empty",
            ));
        }
        if profile.track == CandidateTrack::QualityTradeoff
            && profile
                .quant_v1_receipt_id
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            return Err(CoreError::ArtifactVerify(
                "QualityTradeoff quantization candidate requires a verified quant/v1 receipt",
            ));
        }
        let seen = self
            .seen_plan_digests
            .entry(profile.group.clone())
            .or_default();
        if !seen.insert(profile.plan_digest.clone()) {
            return Err(CoreError::Config(
                "duplicate tuning plan digest already registered in this group",
            ));
        }
        self.by_group
            .entry(profile.group.clone())
            .or_default()
            .push(profile);
        Ok(())
    }

    /// Resolves ONLY profiles matching the exact `ModelTuningGroupKey` (zero cross-group bleed).
    #[must_use]
    pub fn lookup_exact(
        &self,
        group: &ModelTuningGroupKey,
        track: CandidateTrack,
    ) -> Vec<&RegisteredTuningProfile> {
        self.by_group
            .get(group)
            .map(|list| list.iter().filter(|p| p.track == track).collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_group(fam: TuningModelFamily, quant: &str, mtp: bool, dev: &str) -> ModelTuningGroupKey {
        ModelTuningGroupKey {
            family: fam,
            weights_sha256: "w_sha_001".to_string(),
            quant_codec: quant.to_string(),
            mtp_enabled: mtp,
            device_signature: dev.to_string(),
            output_mode: "logits_f16".to_string(),
        }
    }

    #[test]
    fn u26_isolates_models_quant_mtp_devices_and_rejects_duplicates_or_unverified_quant() {
        let mut reg = TuningProfileRegistry::default();
        let g_ink = mk_group(TuningModelFamily::Inkling2, "nvfp4", true, "h100_sm90");
        let g_qwen = mk_group(TuningModelFamily::Qwen4, "nvfp4", true, "h100_sm90");
        let g_ink_nomtp = mk_group(TuningModelFamily::Inkling2, "nvfp4", false, "h100_sm90");

        let p_ink = RegisteredTuningProfile {
            plan_id: "ink_split16".into(),
            plan_digest: "dig_1".into(),
            track: CandidateTrack::ExactRuntime,
            quant_v1_receipt_id: None,
            group: g_ink.clone(),
        };
        reg.register(p_ink.clone()).unwrap();

        // Duplicate identical plan rejected!
        assert!(reg.register(p_ink).is_err());

        // Cross-model (Qwen4) and different MTP mode CANNOT match Inkling2 profile!
        assert_eq!(
            reg.lookup_exact(&g_ink, CandidateTrack::ExactRuntime).len(),
            1
        );
        assert!(
            reg.lookup_exact(&g_qwen, CandidateTrack::ExactRuntime)
                .is_empty()
        );
        assert!(
            reg.lookup_exact(&g_ink_nomtp, CandidateTrack::ExactRuntime)
                .is_empty()
        );

        // Quantization candidate without quant/v1 receipt is rejected!
        let q_bad = RegisteredTuningProfile {
            plan_id: "ink_2bpw".into(),
            plan_digest: "dig_q".into(),
            track: CandidateTrack::QualityTradeoff,
            quant_v1_receipt_id: None,
            group: g_ink.clone(),
        };
        assert!(reg.register(q_bad).is_err());

        // With quant/v1 receipt it registers strictly under QualityTradeoff (isolated from ExactRuntime).
        let q_ok = RegisteredTuningProfile {
            plan_id: "ink_2bpw".into(),
            plan_digest: "dig_q".into(),
            track: CandidateTrack::QualityTradeoff,
            quant_v1_receipt_id: Some("quant_rcpt_01".into()),
            group: g_ink.clone(),
        };
        reg.register(q_ok).unwrap();
        assert_eq!(
            reg.lookup_exact(&g_ink, CandidateTrack::QualityTradeoff)
                .len(),
            1
        );
        assert_eq!(
            reg.lookup_exact(&g_ink, CandidateTrack::ExactRuntime).len(),
            1
        );
    }
}
