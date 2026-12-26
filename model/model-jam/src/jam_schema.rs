//! Authoritative schema, pinned upstream digests (`JAM-LIBERO-Small` 384-D/6L &
//! `JAM-RoboTwin-Base` 768-D/12L), exact tensor inventories, and FP64 special functions
//! (`erf`, exact `GELU`, `SiLU`) for `tv-jam-predictor/v1`.

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::TV_JAM_PREDICTOR_SCHEMA_V1;

/// Pinned upstream JAM source repository and immutable commit SHA (`D03`).
pub const PINNED_JAM_CODE_REPO: &str = "Mengmouxu/JAM";
pub const PINNED_JAM_CODE_REVISION: &str = "ac0b960aee6094338eafd2398bc810e922ea742d";

/// Pinned upstream JAM-LIBERO-Small HuggingFace repository and immutable revision (`D03`).
pub const PINNED_JAM_WEIGHTS_REPO: &str = "Mengmouxu/JAM-LIBERO-Small";
pub const PINNED_JAM_WEIGHTS_REVISION: &str = "b85d02a585c7e2b1f5acf85c1b42408b9354f490";
pub const PINNED_JAM_PROFILE_ID: &str = "jam-libero-small";
pub const PINNED_JAM_FORMAT_VERSION: u32 = 2;

/// Pinned `JAM-LIBERO-Small` `model.ckpt` exact byte size and full-file SHA-256 (`D03`, `D04`).
pub const PINNED_JAM_CKPT_BYTES: u64 = 792_926_642;
pub const PINNED_JAM_CKPT_SHA256: &str =
    "86d841edc171898c8b5cf17f58bd874196bb68648a11d21d22fbc1e0b2af6254";
pub const PINNED_JAM_EMA_TOTAL_TENSORS: usize = 718;

/// Pinned standalone `JAM-LIBERO-Small` `predictor.safetensors` dimensions and canonical digest (`D04`).
pub const PINNED_JAM_PREDICTOR_TENSOR_COUNT: usize = 129;
pub const PINNED_JAM_PREDICTOR_TOTAL_ELEMENTS: usize = 39_013_056;
pub const PINNED_JAM_PREDICTOR_RAW_BYTES: usize = PINNED_JAM_PREDICTOR_TOTAL_ELEMENTS * 4;
pub const PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_BYTES: u64 = 156_064_728;
pub const PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_SHA256: &str =
    "896ef0198424e4f267d23dde6734ec03f37bb3fdd6d5b6936d7a20f26d6e33b2";

/// Upstream model card and attribution URLs recorded in extracted manifests (`D03`, `D10`).
pub const JAM_MODEL_CARD_URL: &str = "https://huggingface.co/Mengmouxu/JAM-LIBERO-Small/tree/b85d02a585c7e2b1f5acf85c1b42408b9354f490";
pub const JAM_LICENSE_NOTE: &str = "Upstream JAM code and JAM-LIBERO-Small checkpoint carry distinct attribution terms (see HuggingFace model card and LICENSE-DINOv3.md; standalone jam.predictor omits DINOv3/SigLIP weights).";

/// Pinned upstream JAM-RoboTwin-Base HuggingFace repository and immutable revision (Phase 2).
pub const PINNED_JAM_ROBOTWIN_WEIGHTS_REPO: &str = "Mengmouxu/JAM-RoboTwin-Base";
pub const PINNED_JAM_ROBOTWIN_WEIGHTS_REVISION: &str = "558a7f2cdd3103247bd43525377519953c87f7c7";
pub const PINNED_JAM_ROBOTWIN_PROFILE_ID: &str = "jam-robotwin-base";
pub const PINNED_JAM_ROBOTWIN_ACTION_PREFIX_VERSION: u32 = 2;

/// Pinned `JAM-RoboTwin-Base` `model.ckpt` exact byte size and full-file SHA-256.
pub const PINNED_JAM_ROBOTWIN_CKPT_BYTES: u64 = 1_923_174_782;
pub const PINNED_JAM_ROBOTWIN_CKPT_SHA256: &str =
    "45dc2213b9e7de7ffaa65bfd827ac4bf53cdc6eeccde3a4211b539dcc0644e46";
pub const PINNED_JAM_ROBOTWIN_EMA_TOTAL_TENSORS: usize = 875;

/// Pinned standalone `JAM-RoboTwin-Base` `predictor.safetensors` dimensions and canonical digest.
pub const PINNED_JAM_ROBOTWIN_PREDICTOR_TENSOR_COUNT: usize = 244;
pub const PINNED_JAM_ROBOTWIN_PREDICTOR_TOTAL_ELEMENTS: usize = 155_935_680;
pub const PINNED_JAM_ROBOTWIN_PREDICTOR_RAW_BYTES: usize =
    PINNED_JAM_ROBOTWIN_PREDICTOR_TOTAL_ELEMENTS * 4;
pub const PINNED_JAM_ROBOTWIN_PREDICTOR_CANONICAL_SAFETENSORS_BYTES: u64 = 623_766_760;
pub const PINNED_JAM_ROBOTWIN_PREDICTOR_CANONICAL_SAFETENSORS_SHA256: &str =
    "496a59ec9b9ccf27d09731bd1cb393162089fae4343ad721a79777257eb0073f";
pub const JAM_ROBOTWIN_MODEL_CARD_URL: &str = "https://huggingface.co/Mengmouxu/JAM-RoboTwin-Base/tree/558a7f2cdd3103247bd43525377519953c87f7c7";
pub const JAM_ROBOTWIN_LICENSE_NOTE: &str = "Upstream JAM code and JAM-RoboTwin-Base checkpoint carry distinct attribution terms (see HuggingFace model card and LICENSE-DINOv3.md; standalone jam.predictor omits DINOv3/SigLIP weights).";

/// Immutable profile specification for a verified upstream JAM release snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinnedJamProfileSpec {
    pub profile_id: &'static str,
    pub alias: &'static str,
    pub weights_repo: &'static str,
    pub weights_revision: &'static str,
    pub format_version: u32,
    pub ckpt_bytes: u64,
    pub ckpt_sha256: &'static str,
    pub ema_total_tensors: usize,
    pub predictor_tensor_count: usize,
    pub predictor_total_elements: usize,
    pub canonical_safetensors_bytes: u64,
    pub canonical_safetensors_sha256: &'static str,
    pub model_card_url: &'static str,
    pub license_note: &'static str,
    pub config: JamPredictorConfig,
}

impl PinnedJamProfileSpec {
    #[must_use]
    pub const fn non_predictor_ema_tensors(&self) -> usize {
        self.ema_total_tensors - self.predictor_tensor_count
    }
}

/// Authoritative catalog of pinned upstream JAM profiles.
pub const PINNED_JAM_PROFILES: &[PinnedJamProfileSpec] = &[
    PinnedJamProfileSpec {
        profile_id: PINNED_JAM_PROFILE_ID,
        alias: "jam-libero-small",
        weights_repo: PINNED_JAM_WEIGHTS_REPO,
        weights_revision: PINNED_JAM_WEIGHTS_REVISION,
        format_version: PINNED_JAM_FORMAT_VERSION,
        ckpt_bytes: PINNED_JAM_CKPT_BYTES,
        ckpt_sha256: PINNED_JAM_CKPT_SHA256,
        ema_total_tensors: PINNED_JAM_EMA_TOTAL_TENSORS,
        predictor_tensor_count: PINNED_JAM_PREDICTOR_TENSOR_COUNT,
        predictor_total_elements: PINNED_JAM_PREDICTOR_TOTAL_ELEMENTS,
        canonical_safetensors_bytes: PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_BYTES,
        canonical_safetensors_sha256: PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_SHA256,
        model_card_url: JAM_MODEL_CARD_URL,
        license_note: JAM_LICENSE_NOTE,
        config: JamPredictorConfig::jam_libero_small(),
    },
    PinnedJamProfileSpec {
        profile_id: PINNED_JAM_ROBOTWIN_PROFILE_ID,
        alias: "jam-robotwin-base",
        weights_repo: PINNED_JAM_ROBOTWIN_WEIGHTS_REPO,
        weights_revision: PINNED_JAM_ROBOTWIN_WEIGHTS_REVISION,
        format_version: PINNED_JAM_FORMAT_VERSION,
        ckpt_bytes: PINNED_JAM_ROBOTWIN_CKPT_BYTES,
        ckpt_sha256: PINNED_JAM_ROBOTWIN_CKPT_SHA256,
        ema_total_tensors: PINNED_JAM_ROBOTWIN_EMA_TOTAL_TENSORS,
        predictor_tensor_count: PINNED_JAM_ROBOTWIN_PREDICTOR_TENSOR_COUNT,
        predictor_total_elements: PINNED_JAM_ROBOTWIN_PREDICTOR_TOTAL_ELEMENTS,
        canonical_safetensors_bytes: PINNED_JAM_ROBOTWIN_PREDICTOR_CANONICAL_SAFETENSORS_BYTES,
        canonical_safetensors_sha256: PINNED_JAM_ROBOTWIN_PREDICTOR_CANONICAL_SAFETENSORS_SHA256,
        model_card_url: JAM_ROBOTWIN_MODEL_CARD_URL,
        license_note: JAM_ROBOTWIN_LICENSE_NOTE,
        config: JamPredictorConfig::jam_robotwin_base(),
    },
];

/// Looks up a pinned JAM profile by `--profile`, curated alias, or HuggingFace `org/repo`.
#[must_use]
pub fn lookup_pinned_jam_profile(id_or_repo: &str) -> Option<&'static PinnedJamProfileSpec> {
    let trimmed = id_or_repo.trim();
    PINNED_JAM_PROFILES.iter().find(|p| {
        p.profile_id.eq_ignore_ascii_case(trimmed)
            || p.alias.eq_ignore_ascii_case(trimmed)
            || p.weights_repo.eq_ignore_ascii_case(trimmed)
    })
}

/// Looks up a pinned JAM profile by exact `model.ckpt` size and full-file SHA-256.
#[must_use]
pub fn lookup_pinned_jam_profile_by_ckpt(
    ckpt_bytes: u64,
    ckpt_sha256: &str,
) -> Option<&'static PinnedJamProfileSpec> {
    let hex = ckpt_sha256.trim();
    PINNED_JAM_PROFILES
        .iter()
        .find(|p| p.ckpt_bytes == ckpt_bytes && p.ckpt_sha256.eq_ignore_ascii_case(hex))
}

const fn default_transition_loss_ref_dt() -> f32 {
    0.1
}

/// Architecture hyperparameters for `SharedCausalPredictor` (`D05` & Phase 2).
///
/// Upstream `jam/factory.py:108` sets `predictor.reference_dt = 1.0 / cfg.reference_fps` (`0.05s` for
/// `reference_fps = 20.0` across both LIBERO-Small and RoboTwin-Base), while `transition_loss.reference_dt`
/// (`0.1s` in upstream `config.json`) scales the `jam/training/transition_loss.py` velocity-matching objective.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JamPredictorConfig {
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub dim_head: usize,
    pub mlp_dim: usize,
    pub delta_hidden_dim: usize,
    pub action_dim: usize,
    pub action_entity_dim: usize,
    pub action_chunk_size: usize,
    pub context_length: usize,
    pub reference_dt: f32,
    pub policy_horizon_seconds: f32,
    #[serde(default = "default_transition_loss_ref_dt")]
    pub transition_loss_reference_dt: f32,
    pub qk_rms_norm_self: bool,
    pub qk_rms_norm_cross: bool,
    pub qk_rms_norm_eps: f32,
    pub layer_norm_eps: f32,
    pub physical_time: bool,
}

impl Default for JamPredictorConfig {
    fn default() -> Self {
        Self::jam_libero_small()
    }
}

impl JamPredictorConfig {
    #[must_use]
    pub const fn jam_libero_small() -> Self {
        Self {
            dim: 384,
            depth: 6,
            heads: 16,
            dim_head: 64,
            mlp_dim: 4096,
            delta_hidden_dim: 1536,
            action_dim: 7,
            action_entity_dim: 7,
            action_chunk_size: 8,
            context_length: 12,
            reference_dt: 0.05,
            policy_horizon_seconds: 0.4,
            transition_loss_reference_dt: 0.1,
            qk_rms_norm_self: true,
            qk_rms_norm_cross: true,
            qk_rms_norm_eps: 1e-6,
            layer_norm_eps: 1e-5,
            physical_time: true,
        }
    }

    #[must_use]
    pub const fn jam_robotwin_base() -> Self {
        Self {
            dim: 768,
            depth: 12,
            heads: 16,
            dim_head: 64,
            mlp_dim: 4096,
            delta_hidden_dim: 3072,
            action_dim: 16,
            action_entity_dim: 8,
            action_chunk_size: 24,
            context_length: 12,
            // Upstream `jam/factory.py:108`: `reference_dt = 1 / float(cfg.reference_fps)` where `reference_fps = 20.0`.
            reference_dt: 0.05,
            // Upstream `jam/factory.py:102`: `prediction_frame_horizon / native_fps = 8 / 16.666666666666668 = 0.48`.
            policy_horizon_seconds: 0.48,
            // Upstream `config.json`: `transition_loss.reference_dt = 0.1` (`velocity` objective time scale).
            transition_loss_reference_dt: 0.1,
            qk_rms_norm_self: true,
            qk_rms_norm_cross: true,
            qk_rms_norm_eps: 1e-6,
            layer_norm_eps: 1e-5,
            physical_time: true,
        }
    }

    #[must_use]
    pub const fn inner_dim(&self) -> usize {
        self.heads * self.dim_head
    }

    #[must_use]
    pub const fn num_action_entities(&self) -> usize {
        match self.action_dim.checked_div(self.action_entity_dim) {
            Some(n) => n,
            None => 0,
        }
    }

    pub fn validate(&self) -> CoreResult<()> {
        if !self.physical_time {
            return Err(CoreError::Config(
                "JamPredictorConfig requires physical_time = true",
            ));
        }
        if self.dim == 0
            || self.depth == 0
            || self.heads == 0
            || self.dim_head == 0
            || self.dim_head % 2 != 0
            || self.mlp_dim == 0
            || self.delta_hidden_dim == 0
            || self.action_dim == 0
            || !matches!(self.action_entity_dim, 7 | 8)
            || self.action_dim % self.action_entity_dim != 0
            || self.action_chunk_size == 0
            || self.context_length == 0
        {
            return Err(CoreError::InvalidLayout(
                "invalid JamPredictorConfig dimensions",
            ));
        }
        if !self.reference_dt.is_finite()
            || self.reference_dt <= 0.0
            || !self.policy_horizon_seconds.is_finite()
            || self.policy_horizon_seconds <= 0.0
            || !self.transition_loss_reference_dt.is_finite()
            || self.transition_loss_reference_dt <= 0.0
            || !self.qk_rms_norm_eps.is_finite()
            || self.qk_rms_norm_eps <= 0.0
            || !self.layer_norm_eps.is_finite()
            || self.layer_norm_eps <= 0.0
        {
            return Err(CoreError::NumericalFault(
                "non-finite or non-positive constant in JamPredictorConfig",
            ));
        }
        Ok(())
    }
}

/// Optional raw control normalization parameters extracted from `action_head` (`D04` §4 & Phase 2).
///
/// Supports both LIBERO 7-DoF `minmax` (`((2 * (u - min) / max(max - min, eps)) - 1).clamp(-clip, clip)`)
/// and RoboTwin 16-DoF `quantile` / `mean_std` (`(u - action_center) / action_scale`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JamActionNormBounds {
    pub action_min: Vec<f32>,
    pub action_max: Vec<f32>,
    pub clip: f32,
    pub eps: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_center: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_scale: Option<Vec<f32>>,
}

impl JamActionNormBounds {
    #[must_use]
    pub fn effective_mode(&self) -> &str {
        self.mode.as_deref().unwrap_or("minmax")
    }

    #[must_use]
    pub fn action_dim(&self) -> usize {
        self.action_min.len()
    }

    pub fn validate(&self) -> CoreResult<()> {
        let n = self.action_min.len();
        if n == 0 || self.action_max.len() != n {
            return Err(CoreError::InvalidLayout(
                "JamActionNormBounds requires non-empty matching action_min/action_max",
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 || !self.clip.is_finite() || self.clip < 0.0 {
            return Err(CoreError::NumericalFault(
                "invalid clip/eps in JamActionNormBounds",
            ));
        }
        match self.effective_mode() {
            "minmax" => {
                if self.clip <= 0.0 {
                    return Err(CoreError::NumericalFault(
                        "minmax JamActionNormBounds requires clip > 0",
                    ));
                }
                for (&mn, &mx) in self.action_min.iter().zip(self.action_max.iter()) {
                    if !mn.is_finite() || !mx.is_finite() || mx <= mn {
                        return Err(CoreError::InvalidLayout(
                            "JamActionNormBounds minmax requires finite action_max > action_min",
                        ));
                    }
                }
            }
            "quantile" | "mean_std" => {
                let (Some(center), Some(scale)) = (&self.action_center, &self.action_scale) else {
                    return Err(CoreError::InvalidLayout(
                        "quantile/mean_std JamActionNormBounds requires action_center and action_scale",
                    ));
                };
                if center.len() != n || scale.len() != n {
                    return Err(CoreError::InvalidLayout(
                        "JamActionNormBounds action_center/action_scale length mismatch",
                    ));
                }
                for (&mn, &mx) in self.action_min.iter().zip(self.action_max.iter()) {
                    if !mn.is_finite() || !mx.is_finite() || mx < mn {
                        return Err(CoreError::InvalidLayout(
                            "JamActionNormBounds requires finite ordered action_min/action_max",
                        ));
                    }
                }
                for (&c, &s) in center.iter().zip(scale.iter()) {
                    if !c.is_finite() || !s.is_finite() || s.abs() == 0.0 {
                        return Err(CoreError::NumericalFault(
                            "JamActionNormBounds requires finite non-zero action_scale",
                        ));
                    }
                }
            }
            _ => {
                return Err(CoreError::Config(
                    "unsupported normalization mode in JamActionNormBounds",
                ));
            }
        }
        Ok(())
    }

    /// Normalizes a raw `action_dim`-DoF control vector (`minmax` or `quantile`/`mean_std`).
    pub fn normalize_raw_control_vec(
        &self,
        raw: &[f32],
        expected_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        self.validate()?;
        if raw.len() != expected_dim || self.action_min.len() != expected_dim {
            return Err(CoreError::InvalidLayout(
                "raw control dimension does not match JamActionNormBounds",
            ));
        }
        let mut out = vec![0.0_f32; expected_dim];
        match self.effective_mode() {
            "quantile" | "mean_std" => {
                let center = self
                    .action_center
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("missing action_center"))?;
                let scale = self
                    .action_scale
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("missing action_scale"))?;
                for i in 0..expected_dim {
                    if !raw[i].is_finite() {
                        return Err(CoreError::NumericalFault(
                            "non-finite raw control coordinate",
                        ));
                    }
                    // Match upstream PyTorch FP32 `(action.float() - center) / scale`
                    out[i] = (raw[i] - center[i]) / scale[i];
                }
            }
            _ => {
                for i in 0..expected_dim {
                    if !raw[i].is_finite() {
                        return Err(CoreError::NumericalFault(
                            "non-finite raw LIBERO control coordinate",
                        ));
                    }
                    let span = (f64::from(self.action_max[i]) - f64::from(self.action_min[i]))
                        .max(f64::from(self.eps));
                    let scaled =
                        2.0 * (f64::from(raw[i]) - f64::from(self.action_min[i])) / span - 1.0;
                    let mut v = scaled as f32;
                    if self.clip > 0.0 {
                        v = v.clamp(-self.clip, self.clip);
                    }
                    out[i] = v;
                }
            }
        }
        Ok(out)
    }

    /// Derivative `d(normalized[coord]) / d(raw[coord])` for analytical backward through raw actions.
    pub fn raw_grad_scale(&self, coord: usize) -> CoreResult<f64> {
        match self.effective_mode() {
            "quantile" | "mean_std" => {
                let scale = self
                    .action_scale
                    .as_ref()
                    .and_then(|s| s.get(coord))
                    .ok_or(CoreError::InvalidLayout("missing action_scale coord"))?;
                Ok(1.0 / f64::from(*scale))
            }
            _ => {
                let span = (f64::from(self.action_max[coord]) - f64::from(self.action_min[coord]))
                    .max(f64::from(self.eps));
                Ok(2.0 / span)
            }
        }
    }

    /// Applies upstream LIBERO 7-DoF minmax control normalization.
    pub fn normalize_raw_control(&self, raw_7dof: &[f32; 7]) -> CoreResult<[f32; 7]> {
        let v = self.normalize_raw_control_vec(raw_7dof, 7)?;
        let mut out = [0.0_f32; 7];
        out.copy_from_slice(&v);
        Ok(out)
    }
}

/// Per-tensor record written to `tensor_index.json` inside `tv-jam-predictor/v1` (`D04`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JamTensorIndexEntry {
    pub name: String,
    pub source_key: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub elements: usize,
    pub data_offset_start: usize,
    pub data_offset_end: usize,
    pub raw_sha256: String,
}

/// Versioned manifest (`predictor.json`) for standalone `tv-jam-predictor/v1` bundles (`D02`, `D04`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JamPredictorManifest {
    pub schema: String,
    pub profile: String,
    pub upstream_code_repo: String,
    pub upstream_code_revision: String,
    pub upstream_weights_repo: String,
    pub upstream_weights_revision: String,
    pub source_format_version: u32,
    pub source_ckpt_bytes: u64,
    pub source_ckpt_sha256: String,
    pub safetensors_file: String,
    pub safetensors_bytes: u64,
    pub container_sha256: String,
    pub tensor_index_file: String,
    pub tensor_index_sha256: String,
    pub tensor_count: usize,
    pub total_elements: usize,
    pub raw_tensor_bytes: usize,
    pub input_contract: String,
    pub action_norm_bounds: Option<JamActionNormBounds>,
    pub model_card_url: String,
    pub license_attribution: String,
    pub config: JamPredictorConfig,
}

impl JamPredictorManifest {
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != TV_JAM_PREDICTOR_SCHEMA_V1 {
            return Err(CoreError::ArtifactVerify(
                "unexpected schema in JamPredictorManifest (expected tv-jam-predictor/v1)",
            ));
        }
        self.config.validate()?;
        if let Some(ref b) = self.action_norm_bounds {
            b.validate()?;
            if b.action_dim() != self.config.action_dim {
                return Err(CoreError::InvalidLayout(
                    "JamPredictorManifest action_norm_bounds dimension disagrees with config.action_dim",
                ));
            }
        }
        let expected_specs = expected_predictor_tensor_specs(&self.config);
        let expected_elems: usize = expected_specs
            .iter()
            .map(|(_, s)| s.iter().product::<usize>())
            .sum();
        if self.tensor_count != expected_specs.len()
            || self.total_elements != expected_elems
            || self.raw_tensor_bytes != expected_elems * 4
        {
            return Err(CoreError::ArtifactVerify(
                "JamPredictorManifest tensor_count/total_elements mismatch against config schema",
            ));
        }
        if let Some(pinned) = lookup_pinned_jam_profile(&self.profile)
            && (self.tensor_count != pinned.predictor_tensor_count
                || self.total_elements != pinned.predictor_total_elements
                || self.raw_tensor_bytes != pinned.predictor_total_elements * 4
                || self.source_format_version != pinned.format_version
                || self.config != pinned.config)
        {
            return Err(CoreError::ArtifactVerify(
                "pinned JAM manifest violates profile tensor/element/config contract",
            ));
        }
        Ok(())
    }
}

/// Returns the exact sorted predictor `(stripped_name, expected_shape)` schema for a given
/// [`JamPredictorConfig`]:
/// - `jam-libero-small` (`dim=384, depth=6, 7/7=1 entity`): `129` tensors, `39,013,056` FP32 elements
/// - `jam-robotwin-base` (`dim=768, depth=12, 16/8=2 entities`): `244` tensors, `155,935,680` FP32 elements
#[must_use]
pub fn expected_predictor_tensor_specs(cfg: &JamPredictorConfig) -> Vec<(String, Vec<usize>)> {
    let d = cfg.dim;
    let inner = cfg.inner_dim();
    let mlp = cfg.mlp_dim;
    let d_hid = cfg.delta_hidden_dim;
    let act_ent = cfg.action_entity_dim;
    let num_ent = cfg.num_action_entities();
    let mut specs = Vec::with_capacity(cfg.depth * 19 + 16);

    if num_ent > 1 {
        specs.push((
            "action_conditioner.entity_position".to_string(),
            vec![num_ent, d],
        ));
    }
    specs.push(("action_conditioner.proj.bias".to_string(), vec![d]));
    specs.push((
        "action_conditioner.proj.weight".to_string(),
        vec![d, act_ent],
    ));
    specs.push(("condition_type.weight".to_string(), vec![2, d]));
    specs.push(("final_norm.bias".to_string(), vec![d]));
    specs.push(("final_norm.weight".to_string(), vec![d]));
    specs.push(("latent_rate_head.0.bias".to_string(), vec![d_hid]));
    specs.push(("latent_rate_head.0.weight".to_string(), vec![d_hid, d]));
    specs.push(("latent_rate_head.1.bias".to_string(), vec![d_hid]));
    specs.push(("latent_rate_head.1.weight".to_string(), vec![d_hid]));
    specs.push(("latent_rate_head.3.bias".to_string(), vec![d]));
    specs.push(("latent_rate_head.3.weight".to_string(), vec![d, d_hid]));

    for l in 0..cfg.depth {
        let p = format!("layers.{l}");
        specs.push((format!("{p}.cross_attn.norm_kv.bias"), vec![d]));
        specs.push((format!("{p}.cross_attn.norm_kv.weight"), vec![d]));
        specs.push((format!("{p}.cross_attn.to_kv.weight"), vec![inner * 2, d]));
        specs.push((format!("{p}.cross_attn.to_out.0.bias"), vec![d]));
        specs.push((format!("{p}.cross_attn.to_out.0.weight"), vec![d, inner]));
        specs.push((format!("{p}.cross_attn.to_q.weight"), vec![inner, d]));
        specs.push((format!("{p}.ffn.0.bias"), vec![mlp]));
        specs.push((format!("{p}.ffn.0.weight"), vec![mlp, d]));
        specs.push((format!("{p}.ffn.3.bias"), vec![d]));
        specs.push((format!("{p}.ffn.3.weight"), vec![d, mlp]));
        specs.push((format!("{p}.norm_cross.bias"), vec![d]));
        specs.push((format!("{p}.norm_cross.weight"), vec![d]));
        specs.push((format!("{p}.norm_ff.bias"), vec![d]));
        specs.push((format!("{p}.norm_ff.weight"), vec![d]));
        specs.push((format!("{p}.norm_self.bias"), vec![d]));
        specs.push((format!("{p}.norm_self.weight"), vec![d]));
        specs.push((format!("{p}.self_attn.to_out.0.bias"), vec![d]));
        specs.push((format!("{p}.self_attn.to_out.0.weight"), vec![d, inner]));
        specs.push((format!("{p}.self_attn.to_qkv.weight"), vec![inner * 3, d]));
    }

    specs.push(("time_embedding.net.0.bias".to_string(), vec![64]));
    specs.push(("time_embedding.net.0.weight".to_string(), vec![64, 2]));
    specs.push(("time_embedding.net.2.bias".to_string(), vec![d]));
    specs.push(("time_embedding.net.2.weight".to_string(), vec![d, 64]));

    specs.sort_by(|a, b| a.0.cmp(&b.0));
    specs
}

/// High-accuracy IEEE-754 FP64 `erf(x)` (`< 1.5e-16` max error via W. J. Cody 1969 rational minimax).
#[must_use]
pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax <= 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
        ];
        let y = ax * ax;
        let mut xnum = A[4] * y;
        let mut xden = y;
        for i in 0..3 {
            xnum = (xnum + A[i]) * y;
            xden = (xden + B[i]) * y;
        }
        return x * (xnum + A[3]) / (xden + B[3]);
    }
    let erfc_ax = if ax <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_376,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_5e3,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        let result = (xnum + C[7]) / (xden + D[7]);
        let sq = (ax * 16.0).floor() / 16.0;
        let del = (ax - sq) * (ax + sq);
        (-sq * sq).exp() * (-del).exp() * result
    } else if ax < 26.6 {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_228e-2,
            6.587_491_615_298_378e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822,
            1.872_952_849_923_460_4,
            5.279_051_029_514_284e-1,
            6.051_834_131_244_132e-2,
            2.335_204_976_268_691_8e-3,
        ];
        const SQRPI: f64 = 0.564_189_583_547_756_3;
        let y = 1.0 / (ax * ax);
        let mut xnum = P[5] * y;
        let mut xden = y;
        for i in 0..4 {
            xnum = (xnum + P[i]) * y;
            xden = (xden + Q[i]) * y;
        }
        let result = y * (xnum + P[4]) / (xden + Q[4]);
        let result = (SQRPI - result) / ax;
        let sq = (ax * 16.0).floor() / 16.0;
        let del = (ax - sq) * (ax + sq);
        (-sq * sq).exp() * (-del).exp() * result
    } else {
        0.0
    };
    let mag = (0.5 - erfc_ax) + 0.5;
    if x < 0.0 { -mag } else { mag }
}

/// Exact PyTorch `nn.GELU()` (`approximate='none'`): `0.5 * x * (1 + erf(x / sqrt(2)))`.
#[must_use]
pub fn gelu_exact_f64(x: f64) -> f64 {
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_f64(x * INV_SQRT_2))
}

/// Analytical derivative of exact `nn.GELU()`: `0.5 * (1 + erf(x / sqrt(2))) + x * exp(-0.5 * x^2) / sqrt(2 * pi)`.
#[must_use]
pub fn gelu_exact_grad_f64(x: f64) -> f64 {
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    0.5 * (1.0 + erf_f64(x * INV_SQRT_2)) + x * (-0.5 * x * x).exp() * INV_SQRT_2PI
}

#[must_use]
pub fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[must_use]
pub fn silu_grad_f64(x: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-x).exp());
    sig * (1.0 + x * (1.0 - sig))
}
