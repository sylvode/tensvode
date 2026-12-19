//! Single authoritative `"tv-handoff/v1"` A->B handoff contract shared across
//! `tensvode-model-ir` (`tv-train handoff`), `tensvode-quant-recovery` (`tv-train quant-handoff`),
//! and PRX joint regression.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};

use crate::{validate_no_host_path, validate_non_empty_id};

/// Canonical schema identifier shared by all A->B handoff artifacts.
pub const UNIFIED_HANDOFF_SCHEMA_V1: &str = "tv-handoff/v1";

/// Canonical `TVQ1:` domain tag for unified `"tv-handoff/v1"` digests.
pub const UNIFIED_HANDOFF_DOMAIN: &str = "tv_unified_handoff_v1";

/// Forbidden split tokens that MUST NEVER appear in handoff training/calibration `data_roles`.
const FORBIDDEN_SPLIT_TOKENS: [&str; 5] = ["sealed", "holdout", "heldout", "blind", "test"];

/// One approved multi-precision / component variant entry inside [`UnifiedHandoffManifest`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnifiedApprovedVariant {
    pub param_key_id: String,
    pub variant_id_hex: String,
    pub format_id: String,
    pub bpw_x100: u32,
    pub measured_latency_us: u64,
    pub measured_bytes: u64,
    pub device_fingerprint: String,
}

impl UnifiedApprovedVariant {
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("UnifiedApprovedVariant.param_key_id", &self.param_key_id)?;
        validate_no_host_path("UnifiedApprovedVariant.param_key_id", &self.param_key_id)?;
        validate_non_empty_id("UnifiedApprovedVariant.format_id", &self.format_id)?;
        validate_no_host_path("UnifiedApprovedVariant.format_id", &self.format_id)?;
        validate_non_empty_id(
            "UnifiedApprovedVariant.device_fingerprint",
            &self.device_fingerprint,
        )?;
        validate_no_host_path(
            "UnifiedApprovedVariant.device_fingerprint",
            &self.device_fingerprint,
        )?;
        let dig = Digest::from_hex(&self.variant_id_hex)?;
        if dig == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "UnifiedApprovedVariant::validate",
                format!("variant `{}` has zero variant_id_hex", self.param_key_id),
            ));
        }
        if self.bpw_x100 == 0 || self.measured_bytes == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "UnifiedApprovedVariant::validate",
                format!(
                    "variant `{}` must have positive bpw_x100 and measured_bytes",
                    self.param_key_id
                ),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn selector(&self) -> String {
        format!("{}@{}", self.param_key_id, self.variant_id_hex)
    }

    fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.param_key_id);
        enc.write_str(&self.variant_id_hex);
        enc.write_str(&self.format_id);
        enc.write_u32(self.bpw_x100);
        enc.write_u64(self.measured_latency_us);
        enc.write_u64(self.measured_bytes);
        enc.write_str(&self.device_fingerprint);
    }
}

/// Authoritative unified `"tv-handoff/v1"` contract bridging component surgery (`model-ir`)
/// and quantization supernet handoff (`quant-recovery`) into a single validated manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnifiedHandoffManifest {
    pub schema: String,
    pub base_digest_hex: String,
    pub family: String,
    pub engine_version: String,
    pub status: String,
    pub data_roles: BTreeMap<String, String>,
    #[serde(default)]
    pub approved_variants: Vec<UnifiedApprovedVariant>,
    #[serde(default)]
    pub allowed_subnet_combinations: Vec<Vec<String>>,
    #[serde(default)]
    pub unseen_combination_ids: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub surgery_map: BTreeMap<String, Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compose_graph_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jev_head_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abliteration_patch_sha256: Option<String>,
}

impl UnifiedHandoffManifest {
    /// Rejects malformed schema, zero base digest, forbidden `sealed`/`holdout`/`test`/`blind`
    /// split tokens in `data_roles` (exit 32 `HoldoutExposed`), host path leaks, duplicate
    /// approved variants, and unseen-combination collisions.
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != UNIFIED_HANDOFF_SCHEMA_V1 {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "UnifiedHandoffManifest::validate",
                format!(
                    "unsupported schema `{}`; expected `{UNIFIED_HANDOFF_SCHEMA_V1}`",
                    self.schema
                ),
            ));
        }
        let base_dig = Digest::from_hex(&self.base_digest_hex)?;
        if base_dig == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "UnifiedHandoffManifest::validate",
                "base_digest_hex must be non-zero",
            ));
        }
        validate_non_empty_id("UnifiedHandoffManifest.family", &self.family)?;
        validate_no_host_path("UnifiedHandoffManifest.family", &self.family)?;
        validate_non_empty_id(
            "UnifiedHandoffManifest.engine_version",
            &self.engine_version,
        )?;
        validate_no_host_path(
            "UnifiedHandoffManifest.engine_version",
            &self.engine_version,
        )?;
        if !matches!(
            self.status.as_str(),
            "research_ready" | "simulation_only" | "blocked" | "rejected"
        ) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "UnifiedHandoffManifest::validate",
                format!("unsupported handoff status `{}`", self.status),
            ));
        }
        for (role_k, role_v) in &self.data_roles {
            validate_non_empty_id("UnifiedHandoffManifest.data_roles.key", role_k)?;
            validate_no_host_path("UnifiedHandoffManifest.data_roles.key", role_k)?;
            validate_non_empty_id("UnifiedHandoffManifest.data_roles.value", role_v)?;
            validate_no_host_path("UnifiedHandoffManifest.data_roles.value", role_v)?;
            reject_forbidden_split_token(role_k)?;
            reject_forbidden_split_token(role_v)?;
        }

        let mut seen_variants: BTreeSet<(String, String)> = BTreeSet::new();
        for v in &self.approved_variants {
            v.validate()?;
            if !seen_variants.insert((v.param_key_id.clone(), v.variant_id_hex.clone())) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "UnifiedHandoffManifest::validate",
                    format!("duplicate approved variant `{}`", v.selector()),
                ));
            }
        }
        for unseen in &self.unseen_combination_ids {
            validate_non_empty_id("UnifiedHandoffManifest.unseen_combination_ids", unseen)?;
            validate_no_host_path("UnifiedHandoffManifest.unseen_combination_ids", unseen)?;
        }
        for combo in &self.allowed_subnet_combinations {
            if combo.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "UnifiedHandoffManifest::validate",
                    "allowed_subnet_combinations entry must be non-empty",
                ));
            }
            let raw_id = combo.join("|");
            let mut sorted = combo.clone();
            sorted.sort();
            let sorted_id = sorted.join("|");
            if self.unseen_combination_ids.contains(&raw_id)
                || self.unseen_combination_ids.contains(&sorted_id)
            {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "UnifiedHandoffManifest::validate",
                    format!(
                        "allowed subnet combination `{raw_id}` collides with unseen_combination_ids"
                    ),
                ));
            }
        }
        for (layer_key, mapping) in &self.surgery_map {
            validate_non_empty_id("UnifiedHandoffManifest.surgery_map.key", layer_key)?;
            validate_no_host_path("UnifiedHandoffManifest.surgery_map.key", layer_key)?;
            let uniq: BTreeSet<u32> = mapping.iter().copied().collect();
            if uniq.len() != mapping.len() {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "UnifiedHandoffManifest::validate",
                    format!("duplicate original expert ID in surgery_map `{layer_key}`"),
                ));
            }
        }
        for opt_dig in [
            self.compose_graph_sha256.as_deref(),
            self.jev_head_sha256.as_deref(),
            self.abliteration_patch_sha256.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            let _ = Digest::from_hex(opt_dig)?;
        }
        Ok(())
    }

    /// Computes canonical `TVQ1:` digest across all fields in deterministic order.
    #[must_use]
    pub fn canonical_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_str(&self.schema);
        enc.write_str(&self.base_digest_hex);
        enc.write_str(&self.family);
        enc.write_str(&self.engine_version);
        enc.write_str(&self.status);
        enc.write_u64(self.data_roles.len() as u64);
        for (k, v) in &self.data_roles {
            enc.write_str(k);
            enc.write_str(v);
        }
        enc.write_u64(self.approved_variants.len() as u64);
        for v in &self.approved_variants {
            v.canonical_encode(&mut enc);
        }
        enc.write_u64(self.allowed_subnet_combinations.len() as u64);
        for combo in &self.allowed_subnet_combinations {
            enc.write_u64(combo.len() as u64);
            for sel in combo {
                enc.write_str(sel);
            }
        }
        enc.write_u64(self.unseen_combination_ids.len() as u64);
        for id in &self.unseen_combination_ids {
            enc.write_str(id);
        }
        enc.write_u64(self.surgery_map.len() as u64);
        for (layer_key, mapping) in &self.surgery_map {
            enc.write_str(layer_key);
            enc.write_u64(mapping.len() as u64);
            for &id in mapping {
                enc.write_u32(id);
            }
        }
        enc.write_str(self.compose_graph_sha256.as_deref().unwrap_or(""));
        enc.write_str(self.jev_head_sha256.as_deref().unwrap_or(""));
        enc.write_str(self.abliteration_patch_sha256.as_deref().unwrap_or(""));
        enc.finish_domain(UNIFIED_HANDOFF_DOMAIN)
    }

    /// Canonical JSON encoding.
    pub fn to_json_pretty(&self) -> CoreResult<String> {
        serde_json::to_string_pretty(self).map_err(|e| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "UnifiedHandoffManifest::to_json_pretty",
                format!("JSON serialize failed: {e}"),
            )
        })
    }

    /// Parses and validates a `"tv-handoff/v1"` JSON document.
    pub fn from_json_validated(raw: &str) -> CoreResult<Self> {
        let parsed: Self = serde_json::from_str(raw).map_err(|e| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "UnifiedHandoffManifest::from_json_validated",
                format!("JSON parse failed: {e}"),
            )
        })?;
        parsed.validate()?;
        Ok(parsed)
    }
}

fn reject_forbidden_split_token(raw: &str) -> CoreResult<()> {
    let lower = raw.to_ascii_lowercase();
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if FORBIDDEN_SPLIT_TOKENS.contains(&tok) {
            return Err(CoreError::ArtifactVerify(
                "HOLDOUT_EXPOSED: forbidden holdout/sealed split token in tv-handoff/v1 data_roles",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn unified_handoff_validates_roundtrips_and_blocks_sealed_split() {
        let mut m = UnifiedHandoffManifest {
            schema: UNIFIED_HANDOFF_SCHEMA_V1.to_string(),
            base_digest_hex: Digest::hash_domain("base", b"v050").to_hex(),
            family: "inkling2_loop".to_string(),
            engine_version: "0.5.0".to_string(),
            status: "research_ready".to_string(),
            data_roles: BTreeMap::from([
                ("train".to_string(), "dev_train_v1".to_string()),
                ("calib".to_string(), "calib_v1".to_string()),
            ]),
            approved_variants: vec![UnifiedApprovedVariant {
                param_key_id: "blk.0.ffn_down".to_string(),
                variant_id_hex: Digest::hash_domain("var", b"ih4_250").to_hex(),
                format_id: "tv.ds_ih4_swar_v1".to_string(),
                bpw_x100: 250,
                measured_latency_us: 140,
                measured_bytes: 1_048_576,
                device_fingerprint: "apple_m5_max".to_string(),
            }],
            allowed_subnet_combinations: vec![vec![format!(
                "blk.0.ffn_down@{}",
                Digest::hash_domain("var", b"ih4_250").to_hex()
            )]],
            unseen_combination_ids: BTreeSet::new(),
            surgery_map: BTreeMap::from([("layer.0".to_string(), vec![0, 2, 5, 7])]),
            compose_graph_sha256: Some(Digest::hash_domain("graph", b"g").to_hex()),
            jev_head_sha256: Some(Digest::hash_domain("jev", b"j").to_hex()),
            abliteration_patch_sha256: None,
        };
        m.validate().unwrap();
        let js = m.to_json_pretty().unwrap();
        let back = UnifiedHandoffManifest::from_json_validated(&js).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.canonical_digest(), m.canonical_digest());

        // Sealed split rejected fail-closed with HOLDOUT_EXPOSED (exit 32)!
        m.data_roles
            .insert("eval".to_string(), "sealed_blind_v1".to_string());
        let err = m.validate().unwrap_err();
        assert_eq!(err.cli_exit_code(), 32);
    }
}
