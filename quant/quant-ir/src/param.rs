//! Canonical parameter identity (`ParamKey`), expert provenance (`ExpertOrigin`),
//! tensor role taxonomy (`ParamRole`), half-open slice geometry (`SliceRange`),
//! and DeepSeek-V4.1 dual-namespace tensor name normalization (`Q07`, `DS.2`).

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};

use crate::{validate_no_host_path, validate_non_empty_id};

/// Domain tag for `ParamKey` canonical digests (`TVQ1:param_key\0...`).
pub const PARAM_KEY_DOMAIN: &str = "param_key";

/// Stable provenance of an expert parameter, decoupled from mutable physical storage slot order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExpertOrigin {
    /// Non-expert parameter (attention, norms, dense linear, embedding, head, vision, engram).
    None,
    /// Backbone routed MoE expert identified by immutable original expert ID (e.g. `0..383`).
    Routed(u32),
    /// Shared MoE expert identified by immutable shared expert index (e.g. `0`).
    Shared(u32),
    /// Speculative MTP / DSpark routed MoE expert identified by original ID (e.g. `0..127`).
    MtpRouted(u32),
}

impl ExpertOrigin {
    /// Encodes this provenance deterministically into a `TVQ1:` canonical byte stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        match *self {
            Self::None => enc.write_u8(0),
            Self::Routed(id) => {
                enc.write_u8(1);
                enc.write_u32(id);
            }
            Self::Shared(id) => {
                enc.write_u8(2);
                enc.write_u32(id);
            }
            Self::MtpRouted(id) => {
                enc.write_u8(3);
                enc.write_u32(id);
            }
        }
    }

    /// Returns the immutable original expert ID if this parameter belongs to an expert.
    #[must_use]
    pub const fn origin_id(&self) -> Option<u32> {
        match *self {
            Self::None => None,
            Self::Routed(id) | Self::Shared(id) | Self::MtpRouted(id) => Some(id),
        }
    }

    /// Returns `true` for backbone or MTP routed experts.
    #[must_use]
    pub const fn is_routed(&self) -> bool {
        matches!(self, Self::Routed(_) | Self::MtpRouted(_))
    }
}

/// Canonical architectural role of a tensor within a Tensvode model graph (§4.1, DS.2).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ParamRole {
    Embed,
    Norm,
    LmHead,
    MoeRouter,
    MoeRouterBias,
    MoeRouterBiasVl,
    MoeGate,
    MoeUp,
    MoeDown,
    SharedGate,
    SharedUp,
    SharedDown,
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    AttnSink,
    AttnCompressor,
    AttnIndexer,
    HcMix,
    EngramTable,
    EngramProj,
    MtpMainProj,
    MtpMarkovHead,
    MtpConfidenceHead,
    VisionBlock,
    VisionAligner,
    DenseLinear,
    Other(String),
}

impl ParamRole {
    /// Encodes this role deterministically into a `TVQ1:` canonical byte stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Embed => enc.write_u8(0),
            Self::Norm => enc.write_u8(1),
            Self::LmHead => enc.write_u8(2),
            Self::MoeRouter => enc.write_u8(3),
            Self::MoeRouterBias => enc.write_u8(4),
            Self::MoeRouterBiasVl => enc.write_u8(5),
            Self::MoeGate => enc.write_u8(6),
            Self::MoeUp => enc.write_u8(7),
            Self::MoeDown => enc.write_u8(8),
            Self::SharedGate => enc.write_u8(9),
            Self::SharedUp => enc.write_u8(10),
            Self::SharedDown => enc.write_u8(11),
            Self::AttnQ => enc.write_u8(12),
            Self::AttnK => enc.write_u8(13),
            Self::AttnV => enc.write_u8(14),
            Self::AttnO => enc.write_u8(15),
            Self::AttnSink => enc.write_u8(16),
            Self::AttnCompressor => enc.write_u8(17),
            Self::AttnIndexer => enc.write_u8(18),
            Self::HcMix => enc.write_u8(19),
            Self::EngramTable => enc.write_u8(20),
            Self::EngramProj => enc.write_u8(21),
            Self::MtpMainProj => enc.write_u8(22),
            Self::MtpMarkovHead => enc.write_u8(23),
            Self::MtpConfidenceHead => enc.write_u8(24),
            Self::VisionBlock => enc.write_u8(25),
            Self::VisionAligner => enc.write_u8(26),
            Self::DenseLinear => enc.write_u8(27),
            Self::Other(tag) => {
                enc.write_u8(28);
                enc.write_str(tag);
            }
        }
    }

    /// Validates role metadata hygiene (forbids empty tags and host path leaks in `Other`).
    pub fn validate(&self) -> CoreResult<()> {
        if let Self::Other(tag) = self {
            validate_non_empty_id("ParamRole::Other", tag)?;
            validate_no_host_path("ParamRole::Other", tag)?;
        }
        Ok(())
    }

    /// Returns `true` if this role belongs to the optional vision/aligner branch.
    #[must_use]
    pub const fn is_vision_branch(&self) -> bool {
        matches!(self, Self::VisionBlock | Self::VisionAligner)
    }

    /// Returns `true` if this role belongs to the optional speculative MTP branch.
    #[must_use]
    pub const fn is_mtp_branch(&self) -> bool {
        matches!(
            self,
            Self::MtpMainProj | Self::MtpMarkovHead | Self::MtpConfidenceHead
        )
    }
}

/// Half-open index slice `[start, end)` along a tensor row or column axis (`start < end`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SliceRange {
    pub start: u64,
    pub end: u64,
}

impl SliceRange {
    /// Constructs and validates a non-empty half-open slice `[start, end)`.
    pub fn new(start: u64, end: u64) -> CoreResult<Self> {
        let range = Self { start, end };
        range.validate()?;
        Ok(range)
    }

    /// Validates `start < end`, returning `QuantErrorCode::BlockGeometry` (exit 52) otherwise.
    pub fn validate(&self) -> CoreResult<()> {
        if self.start >= self.end {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SliceRange::validate",
                format!(
                    "invalid half-open slice [{}, {}): start must be strictly less than end",
                    self.start, self.end
                ),
            ));
        }
        Ok(())
    }

    /// Returns the number of elements covered by `[start, end)`.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if the half-open slice contains zero elements (`start >= end`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Returns `true` if two half-open ranges overlap in at least one index.
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    /// Encodes `(start, end)` in canonical little-endian order.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.start);
        enc.write_u64(self.end);
    }
}

/// Unique logical identity of a weight, table, or sliced parameter (§4.1).
///
/// Anchors source model revision, content SHA-256, logical graph node, layer, role,
/// immutable expert origin, optional half-open row/column slices, and tied alias group.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ParamKey {
    pub source_model_rev: String,
    pub source_content_sha256: Digest,
    pub logical_node_id: String,
    pub layer_idx: Option<u32>,
    pub role: ParamRole,
    pub expert_origin: ExpertOrigin,
    pub row_range: Option<SliceRange>,
    pub col_range: Option<SliceRange>,
    pub alias_group: Option<String>,
}

impl ParamKey {
    /// Encodes every semantic field of this `ParamKey` into a `TVQ1:` canonical byte stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.source_model_rev);
        enc.write_digest(&self.source_content_sha256);
        enc.write_str(&self.logical_node_id);
        match self.layer_idx {
            None => enc.write_u8(0),
            Some(idx) => {
                enc.write_u8(1);
                enc.write_u32(idx);
            }
        }
        self.role.canonical_encode(enc);
        self.expert_origin.canonical_encode(enc);
        match self.row_range {
            None => enc.write_u8(0),
            Some(r) => {
                enc.write_u8(1);
                r.canonical_encode(enc);
            }
        }
        match self.col_range {
            None => enc.write_u8(0),
            Some(c) => {
                enc.write_u8(1);
                c.canonical_encode(enc);
            }
        }
        match &self.alias_group {
            None => enc.write_u8(0),
            Some(group) => {
                enc.write_u8(1);
                enc.write_str(group);
            }
        }
    }

    /// Computes the canonical `TVQ1:param_key` SHA-256 digest of this parameter key.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(PARAM_KEY_DOMAIN)
    }

    /// Validates all string identifiers (forbidding host paths and `..`) and half-open slices.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("ParamKey.source_model_rev", &self.source_model_rev)?;
        validate_no_host_path("ParamKey.source_model_rev", &self.source_model_rev)?;
        validate_non_empty_id("ParamKey.logical_node_id", &self.logical_node_id)?;
        validate_no_host_path("ParamKey.logical_node_id", &self.logical_node_id)?;
        self.role.validate()?;
        if let Some(r) = self.row_range {
            r.validate()?;
        }
        if let Some(c) = self.col_range {
            c.validate()?;
        }
        if let Some(ref group) = self.alias_group {
            validate_non_empty_id("ParamKey.alias_group", group)?;
            validate_no_host_path("ParamKey.alias_group", group)?;
        }
        Ok(())
    }

    /// Checks whether two keys target overlapping index spans of the exact same base tensor.
    #[must_use]
    pub fn conflicts_with(&self, other: &Self) -> bool {
        if self.source_model_rev != other.source_model_rev
            || self.source_content_sha256 != other.source_content_sha256
            || self.logical_node_id != other.logical_node_id
            || self.layer_idx != other.layer_idx
            || self.role != other.role
            || self.expert_origin != other.expert_origin
        {
            return false;
        }
        let rows_overlap = match (self.row_range, other.row_range) {
            (Some(a), Some(b)) => a.overlaps(&b),
            _ => true,
        };
        let cols_overlap = match (self.col_range, other.col_range) {
            (Some(a), Some(b)) => a.overlaps(&b),
            _ => true,
        };
        rows_overlap && cols_overlap
    }
}

/// Normalizes DeepSeek-V4.1 dual-namespace tensor names (official release index and `convert.py`
/// export names) into a single canonical tensor key (DS.2 / A02).
///
/// Transformations applied in canonical segment order:
/// - Rejects empty names, empty segments, host paths, or `..` traversal.
/// - Strips a leading `model.` namespace prefix if present.
/// - Maps segment `self_attn` -> `attn`.
/// - Maps segment `mlp` -> `ffn` for non-vision tensors (preserves `vision.*.mlp.*`).
/// - Maps segment `weight_scale_inv` -> `scale`.
/// - Maps segment `e_score_correction_bias` -> `bias` (and `_vl` -> `bias_vl`).
/// - Returns `Ok(None)` for redundant `mtp.<idx>.embed.weight` and `mtp.<idx>.head.weight`
///   copies so callers bind them as `TiedAlias` to the backbone `embed`/`head` weights
///   (while preserving distinct `mtp.2.markov_head.{embed,head}.weight` tensors).
pub fn normalize_ds41_tensor_name(raw_name: &str) -> CoreResult<Option<String>> {
    validate_non_empty_id("ds41_tensor_name", raw_name)?;
    validate_no_host_path("ds41_tensor_name", raw_name)?;

    if raw_name.trim() != raw_name {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "normalize_ds41_tensor_name",
            format!("tensor name `{raw_name}` contains leading or trailing whitespace"),
        ));
    }

    let stripped = raw_name.strip_prefix("model.").unwrap_or(raw_name);
    if stripped.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "normalize_ds41_tensor_name",
            "tensor name cannot be bare `model.` prefix",
        ));
    }

    let raw_segments: Vec<&str> = stripped.split('.').collect();
    if raw_segments.iter().any(|seg| seg.is_empty()) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "normalize_ds41_tensor_name",
            format!("tensor name `{raw_name}` contains empty dot-separated segment"),
        ));
    }

    let is_vision = raw_segments.first().copied() == Some("vision");
    let mut normalized: Vec<&str> = Vec::with_capacity(raw_segments.len());
    for seg in raw_segments {
        let mapped = match seg {
            "self_attn" => "attn",
            "mlp" if !is_vision => "ffn",
            "weight_scale_inv" => "scale",
            "e_score_correction_bias" => "bias",
            "e_score_correction_bias_vl" => "bias_vl",
            other => other,
        };
        normalized.push(mapped);
    }

    // Ignore redundant `mtp.<idx>.embed.weight` and `mtp.<idx>.head.weight` copies;
    // preserve `mtp.2.markov_head.{embed,head}.weight` (which has 5 segments).
    if normalized.len() == 4
        && normalized[0] == "mtp"
        && !normalized[1].is_empty()
        && normalized[1].bytes().all(|b| b.is_ascii_digit())
        && matches!(normalized[2], "embed" | "head")
        && normalized[3] == "weight"
    {
        return Ok(None);
    }

    Ok(Some(normalized.join(".")))
}
