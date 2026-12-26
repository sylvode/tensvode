//! Causal observation-site feature contracts (`D06`, `D07`, `F09`).
//!
//! Records exact `(model_sha256, site_name, pass_index, layer_index, norm_stage, token_selection,
//! hidden_dim, device, precision, preprocess_sha256, clock_profile)` metadata for both extracted
//! training features and online serving instances, enforcing strict semantic equality instead of
//! inferring compatibility from vector width alone.

use std::collections::BTreeMap;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};

use crate::canonical::canonical_doc_sha256;
use crate::handoff::reject_duplicate_json_keys;

/// Schema identifier for observation-site feature contracts.
pub const TV_OBSERVATION_CONTRACT_SCHEMA_V1: &str = "tv-observation-contract/v1";

/// Canonical observation site identifier for Inkling-2 full-depth post-mix normalized epilogue.
pub const OBS_SITE_EPILOGUE_POST_MIX_NORM: &str = "epilogue.post_mix_norm";
/// Canonical observation site identifier for Inkling-2 GPU Loop-1 output-norm probe (`causal_loop1_gpu`).
pub const OBS_SITE_CAUSAL_LOOP1_GPU: &str = "loop1.output_norm";
/// Canonical observation site identifier for Inkling-2 fused TVQPACK Loop-1 raw probe (`causal_h1`).
pub const OBS_SITE_FUSED_CAUSAL_H1: &str = "loop1.raw_h1";
/// Canonical token-selection tag for state boundary prior to candidate span (`§3.2`).
pub const OBS_TOKEN_STATE_BOUNDARY: &str = "boundary.h_state";
/// Canonical token-selection tag for choice boundary after full candidate span (`§3.2`).
pub const OBS_TOKEN_CHOICE_BOUNDARY: &str = "boundary.h_choice";

/// Event-clock profile recorded in training and serving contracts (`D06` §6.3).
#[derive(Clone, Debug, PartialEq)]
pub struct ClockProfileSpec {
    /// Profile identifier (`"jam_physical_seconds_v1"` or `"prx_discrete_step_50ms_v1"`).
    pub profile_id: String,
    /// Reference step unit in model seconds (`0.05` for JAM-LIBERO-Small and PRX v1 baseline).
    pub step_seconds: f32,
    /// Normalization contract identifier (`"pre_normalized_v1"`, `"libero_minmax_v1"`, `"prx_cond_token_v1"`).
    pub normalization_version: String,
}

impl Default for ClockProfileSpec {
    fn default() -> Self {
        Self {
            profile_id: "prx_discrete_step_50ms_v1".to_string(),
            step_seconds: 0.05,
            normalization_version: "prx_cond_token_v1".to_string(),
        }
    }
}

impl ClockProfileSpec {
    pub fn validate(&self) -> CoreResult<()> {
        if self.profile_id.trim().is_empty() || self.normalization_version.trim().is_empty() {
            return Err(CoreError::Config(
                "ClockProfileSpec requires non-empty profile_id and normalization_version",
            ));
        }
        if !self.step_seconds.is_finite() || self.step_seconds <= 0.0 {
            return Err(CoreError::Config(
                "ClockProfileSpec step_seconds must be finite and > 0",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "normalization_version".to_string(),
            DocValue::Str(self.normalization_version.clone()),
        );
        m.insert(
            "profile_id".to_string(),
            DocValue::Str(self.profile_id.clone()),
        );
        m.insert(
            "step_seconds".to_string(),
            DocValue::Float(f64::from(self.step_seconds)),
        );
        DocValue::Table(m)
    }
}

/// Strict causal observation-site contract binding training features, bridges, and serving heads.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationSiteContract {
    pub schema: String,
    pub model_sha256: String,
    pub site_name: String,
    pub pass_index: usize,
    pub layer_index: usize,
    pub physical_visits: usize,
    pub norm_stage: String,
    pub token_selection: String,
    pub hidden_dim: usize,
    pub device: String,
    pub precision: String,
    pub accum_precision: String,
    pub preprocess_sha256: String,
    pub template_sha256: String,
    pub truncation_policy: String,
    pub mask_kind: String,
    pub time_unit: String,
    pub clock_profile: ClockProfileSpec,
}

impl ObservationSiteContract {
    /// Strict native release constructor forbidding zero-placeholder preprocess/template digests (`§3.3`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_native(
        model_sha256: impl Into<String>,
        site_name: impl Into<String>,
        pass_index: usize,
        layer_index: usize,
        physical_visits: usize,
        norm_stage: impl Into<String>,
        token_selection: impl Into<String>,
        hidden_dim: usize,
        device: impl Into<String>,
        precision: impl Into<String>,
        accum_precision: impl Into<String>,
        preprocess_sha256: impl Into<String>,
        template_sha256: impl Into<String>,
        truncation_policy: impl Into<String>,
        mask_kind: impl Into<String>,
        time_unit: impl Into<String>,
        clock_profile: ClockProfileSpec,
    ) -> CoreResult<Self> {
        let prep = preprocess_sha256.into();
        let tmpl = template_sha256.into();
        let zero64 = "0".repeat(64);
        if prep == zero64 || tmpl == zero64 {
            return Err(CoreError::Config(
                "native ObservationSiteContract forbids all-zero placeholder preprocess/template digests",
            ));
        }
        let c = Self {
            schema: TV_OBSERVATION_CONTRACT_SCHEMA_V1.to_string(),
            model_sha256: model_sha256.into(),
            site_name: site_name.into(),
            pass_index,
            layer_index,
            physical_visits,
            norm_stage: norm_stage.into(),
            token_selection: token_selection.into(),
            hidden_dim,
            device: device.into(),
            precision: precision.into(),
            accum_precision: accum_precision.into(),
            preprocess_sha256: prep,
            template_sha256: tmpl,
            truncation_policy: truncation_policy.into(),
            mask_kind: mask_kind.into(),
            time_unit: time_unit.into(),
            clock_profile,
        };
        c.validate()?;
        if c.physical_visits == 0 {
            return Err(CoreError::InvalidLayout(
                "native ObservationSiteContract requires physical_visits >= 1",
            ));
        }
        Ok(c)
    }

    /// Builds a validated observation-site contract from a runtime `feature_mode` label.
    pub fn from_runtime_feature_mode(
        model_sha256: impl Into<String>,
        feature_mode: &str,
        hidden_dim: usize,
        layers_executed: usize,
        loop_passes_executed: usize,
        device: impl Into<String>,
    ) -> CoreResult<Self> {
        let (site_name, norm_stage) = match feature_mode {
            "causal_full_depth_cpu_post_mix_norm"
            | "epilogue.post_mix_norm"
            | "qwen4_post_mix_norm" => (OBS_SITE_EPILOGUE_POST_MIX_NORM, "post_mix_rmsnorm"),
            "causal_loop1_gpu" | "loop1.output_norm" => {
                (OBS_SITE_CAUSAL_LOOP1_GPU, "loop1_output_rmsnorm")
            }
            "causal_h1" | "loop1.raw_h1" => (OBS_SITE_FUSED_CAUSAL_H1, "unnormalized_residual"),
            "tier0_final_norm" => ("tier0.final_norm", "post_final_norm"),
            "ds41_final_norm" => ("ds41.final_norm", "post_final_norm"),
            other if !other.trim().is_empty() => (other.trim(), "declared_custom"),
            _ => {
                return Err(CoreError::Config(
                    "empty runtime feature_mode in ObservationSiteContract",
                ));
            }
        };
        let contract = Self {
            schema: TV_OBSERVATION_CONTRACT_SCHEMA_V1.to_string(),
            model_sha256: model_sha256.into(),
            site_name: site_name.to_string(),
            pass_index: loop_passes_executed.max(1),
            layer_index: layers_executed.saturating_sub(1),
            physical_visits: layers_executed.max(1),
            norm_stage: norm_stage.to_string(),
            token_selection: "last_valid_causal".to_string(),
            hidden_dim,
            device: device.into(),
            precision: "fp32".to_string(),
            accum_precision: "fp32".to_string(),
            preprocess_sha256: "0".repeat(64),
            template_sha256: "legacy_v1".to_string(),
            truncation_policy: "drop_oldest_history_preserve_candidates".to_string(),
            mask_kind: "causal_prefix".to_string(),
            time_unit: "seconds".to_string(),
            clock_profile: ClockProfileSpec::default(),
        };
        contract.validate()?;
        Ok(contract)
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != TV_OBSERVATION_CONTRACT_SCHEMA_V1 {
            return Err(CoreError::Config(
                "unexpected schema in ObservationSiteContract",
            ));
        }
        if self.model_sha256.trim().is_empty()
            || self.site_name.trim().is_empty()
            || self.norm_stage.trim().is_empty()
            || self.token_selection.trim().is_empty()
            || self.device.trim().is_empty()
            || self.precision.trim().is_empty()
            || self.preprocess_sha256.trim().is_empty()
        {
            return Err(CoreError::Config(
                "ObservationSiteContract contains empty required metadata field",
            ));
        }
        if self.hidden_dim == 0 || self.pass_index == 0 {
            return Err(CoreError::InvalidLayout(
                "ObservationSiteContract requires hidden_dim > 0 and pass_index >= 1",
            ));
        }
        self.clock_profile.validate()
    }

    /// Canonical semantic digest binding the exact causal observation site (excluding transient
    /// host/GPU placement device string when comparing cross-device numerical equivalence at the
    /// exact same mathematical site, while binding model, site, pass, layer, norm_stage, token
    /// selection, dimension, preprocess, and clock profile).
    #[must_use]
    pub fn feature_contract_digest(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert("clock_profile".to_string(), self.clock_profile.to_doc());
        m.insert(
            "hidden_dim".to_string(),
            DocValue::Int(self.hidden_dim as i64),
        );
        m.insert(
            "layer_index".to_string(),
            DocValue::Int(self.layer_index as i64),
        );
        m.insert(
            "model_sha256".to_string(),
            DocValue::Str(self.model_sha256.clone()),
        );
        m.insert(
            "norm_stage".to_string(),
            DocValue::Str(self.norm_stage.clone()),
        );
        m.insert(
            "pass_index".to_string(),
            DocValue::Int(self.pass_index as i64),
        );
        m.insert(
            "preprocess_sha256".to_string(),
            DocValue::Str(self.preprocess_sha256.clone()),
        );
        m.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        m.insert(
            "site_name".to_string(),
            DocValue::Str(self.site_name.clone()),
        );
        m.insert(
            "token_selection".to_string(),
            DocValue::Str(self.token_selection.clone()),
        );
        canonical_doc_sha256(&DocValue::Table(m))
    }

    /// Verifies that `actual` serving/evaluation observations match `expected` training contract.
    /// Explicitly forbids mixing `epilogue.post_mix_norm`, `loop1.output_norm` (`causal_loop1_gpu`),
    /// and `loop1.raw_h1` (`causal_h1`) even when `hidden_dim` is identical (`F09`).
    pub fn verify_compatible(&self, actual: &Self) -> CoreResult<()> {
        self.validate()?;
        actual.validate()?;
        if self.hidden_dim != actual.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "ObservationSiteContract hidden_dim mismatch",
            ));
        }
        if self.model_sha256 != actual.model_sha256 {
            return Err(CoreError::ArtifactVerify(
                "ObservationSiteContract model_sha256 mismatch",
            ));
        }
        if self.site_name != actual.site_name
            || self.pass_index != actual.pass_index
            || self.layer_index != actual.layer_index
            || self.physical_visits != actual.physical_visits
            || self.norm_stage != actual.norm_stage
            || self.token_selection != actual.token_selection
            || self.preprocess_sha256 != actual.preprocess_sha256
            || self.template_sha256 != actual.template_sha256
            || self.truncation_policy != actual.truncation_policy
            || self.mask_kind != actual.mask_kind
            || self.time_unit != actual.time_unit
        {
            return Err(CoreError::ArtifactVerify(
                "incompatible observation site contract: post_mix_norm, causal_loop1_gpu, and causal_h1 cannot be mixed by width alone",
            ));
        }
        Ok(())
    }

    /// Serializes this contract to canonical JSON.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert(
            "accum_precision".to_string(),
            DocValue::Str(self.accum_precision.clone()),
        );
        m.insert("clock_profile".to_string(), self.clock_profile.to_doc());
        m.insert("device".to_string(), DocValue::Str(self.device.clone()));
        m.insert(
            "hidden_dim".to_string(),
            DocValue::Int(self.hidden_dim as i64),
        );
        m.insert(
            "layer_index".to_string(),
            DocValue::Int(self.layer_index as i64),
        );
        m.insert(
            "mask_kind".to_string(),
            DocValue::Str(self.mask_kind.clone()),
        );
        m.insert(
            "model_sha256".to_string(),
            DocValue::Str(self.model_sha256.clone()),
        );
        m.insert(
            "norm_stage".to_string(),
            DocValue::Str(self.norm_stage.clone()),
        );
        m.insert(
            "pass_index".to_string(),
            DocValue::Int(self.pass_index as i64),
        );
        m.insert(
            "physical_visits".to_string(),
            DocValue::Int(self.physical_visits as i64),
        );
        m.insert(
            "precision".to_string(),
            DocValue::Str(self.precision.clone()),
        );
        m.insert(
            "preprocess_sha256".to_string(),
            DocValue::Str(self.preprocess_sha256.clone()),
        );
        m.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        m.insert(
            "site_name".to_string(),
            DocValue::Str(self.site_name.clone()),
        );
        m.insert(
            "template_sha256".to_string(),
            DocValue::Str(self.template_sha256.clone()),
        );
        m.insert(
            "time_unit".to_string(),
            DocValue::Str(self.time_unit.clone()),
        );
        m.insert(
            "token_selection".to_string(),
            DocValue::Str(self.token_selection.clone()),
        );
        m.insert(
            "truncation_policy".to_string(),
            DocValue::Str(self.truncation_policy.clone()),
        );
        DocValue::Table(m).to_canonical_json()
    }

    /// Strictly parses an `ObservationSiteContract` JSON document, rejecting duplicate keys.
    pub fn from_json_strict(raw: &str) -> CoreResult<Self> {
        reject_duplicate_json_keys(raw)?;
        let doc = parse_json_doc(raw)?;
        let req_s = |d: &DocValue, k: &str| -> CoreResult<String> {
            d.get(k)
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned)
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing string field in ObservationSiteContract JSON",
                ))
        };
        let req_u = |d: &DocValue, k: &str| -> CoreResult<usize> {
            d.get(k)
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing uint field in ObservationSiteContract JSON",
                ))
        };
        let cp = doc
            .get("clock_profile")
            .ok_or(CoreError::ArtifactCorrupted(
                "missing clock_profile in ObservationSiteContract JSON",
            ))?;
        let step_seconds = cp.get("step_seconds").and_then(DocValue::as_f64).ok_or(
            CoreError::ArtifactCorrupted("missing step_seconds in clock_profile"),
        )? as f32;
        let layer_index = req_u(&doc, "layer_index")?;
        let precision = req_s(&doc, "precision")?;
        let parsed = Self {
            schema: req_s(&doc, "schema")?,
            model_sha256: req_s(&doc, "model_sha256")?,
            site_name: req_s(&doc, "site_name")?,
            pass_index: req_u(&doc, "pass_index")?,
            layer_index,
            physical_visits: doc
                .get("physical_visits")
                .and_then(DocValue::as_usize)
                .unwrap_or(layer_index + 1),
            norm_stage: req_s(&doc, "norm_stage")?,
            token_selection: req_s(&doc, "token_selection")?,
            hidden_dim: req_u(&doc, "hidden_dim")?,
            device: req_s(&doc, "device")?,
            accum_precision: doc
                .get("accum_precision")
                .and_then(DocValue::as_str)
                .unwrap_or(precision.as_str())
                .to_string(),
            precision,
            preprocess_sha256: req_s(&doc, "preprocess_sha256")?,
            template_sha256: doc
                .get("template_sha256")
                .and_then(DocValue::as_str)
                .unwrap_or("legacy_v1")
                .to_string(),
            truncation_policy: doc
                .get("truncation_policy")
                .and_then(DocValue::as_str)
                .unwrap_or("drop_oldest_history_preserve_candidates")
                .to_string(),
            mask_kind: doc
                .get("mask_kind")
                .and_then(DocValue::as_str)
                .unwrap_or("causal_prefix")
                .to_string(),
            time_unit: doc
                .get("time_unit")
                .and_then(DocValue::as_str)
                .unwrap_or("seconds")
                .to_string(),
            clock_profile: ClockProfileSpec {
                profile_id: req_s(cp, "profile_id")?,
                step_seconds,
                normalization_version: req_s(cp, "normalization_version")?,
            },
        };
        parsed.validate()?;
        Ok(parsed)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn rejects_same_width_cross_site_mixing_between_post_mix_loop1_gpu_and_fused_h1() {
        let sha = "a".repeat(64);
        let c_post = ObservationSiteContract::from_runtime_feature_mode(
            &sha,
            "causal_full_depth_cpu_post_mix_norm",
            2048,
            48,
            3,
            "cpu",
        )
        .unwrap();
        let c_loop1_gpu = ObservationSiteContract::from_runtime_feature_mode(
            &sha,
            "causal_loop1_gpu",
            2048,
            18,
            1,
            "metal",
        )
        .unwrap();
        let c_fused_h1 = ObservationSiteContract::from_runtime_feature_mode(
            &sha,
            "causal_h1",
            2048,
            18,
            1,
            "metal",
        )
        .unwrap();

        assert!(c_post.verify_compatible(&c_post).is_ok());
        assert!(c_post.verify_compatible(&c_loop1_gpu).is_err());
        assert!(c_post.verify_compatible(&c_fused_h1).is_err());
        assert!(c_loop1_gpu.verify_compatible(&c_fused_h1).is_err());
        assert_ne!(
            c_loop1_gpu.feature_contract_digest(),
            c_fused_h1.feature_contract_digest()
        );
    }
}
