//! Mathematical quantization descriptors: Walsh-Hadamard rotation (`RotationOrder`,
//! `TransformDescriptor`), transform-domain low-rank correction (`CorrectionDescriptor`),
//! speculative draft metadata (`DraftDescriptor`), and parameter quantization specs (`QuantSpec`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use tensvode_quant_core::{
    CanonicalEncoder, CoreError, CoreResult, Digest, QuantDomain, QuantErrorCode,
};

use crate::{encode_quant_domain, validate_no_host_path, validate_non_empty_id};

/// Domain tag for `TransformDescriptor` canonical digests.
pub const TRANSFORM_DESC_DOMAIN: &str = "transform_desc";
/// Domain tag for `CorrectionDescriptor` canonical digests.
pub const CORRECTION_DESC_DOMAIN: &str = "correction_desc";
/// Domain tag for `DraftDescriptor` canonical digests.
pub const DRAFT_DESC_DOMAIN: &str = "draft_desc";
/// Domain tag for `QuantSpec` canonical digests.
pub const QUANT_SPEC_DOMAIN: &str = "quant_spec";

/// Explicit Walsh-Hadamard random-sign multiplication order (§0, §5.2).
///
/// Missing order tags MUST fail deserialization or validation; never guess.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum RotationOrder {
    /// Default v1 convention: `R = S * H_B / sqrt(B)`.
    #[default]
    #[serde(rename = "signs_then_hadamard.v1")]
    SignsThenHadamardV1,
    /// Compatibility v1 convention: `R = H_B * S / sqrt(B)`.
    #[serde(rename = "hadamard_then_signs.v1")]
    HadamardThenSignsV1,
}

impl RotationOrder {
    /// Canonical wire string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SignsThenHadamardV1 => "signs_then_hadamard.v1",
            Self::HadamardThenSignsV1 => "hadamard_then_signs.v1",
        }
    }

    /// Parses an explicit rotation order tag, rejecting missing or unknown strings.
    pub fn parse(tag: &str) -> CoreResult<Self> {
        match tag {
            "signs_then_hadamard.v1" => Ok(Self::SignsThenHadamardV1),
            "hadamard_then_signs.v1" => Ok(Self::HadamardThenSignsV1),
            other => Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "RotationOrder::parse",
                format!("unknown or missing rotation order tag `{other}`"),
            )),
        }
    }

    /// Encodes the rotation order deterministically.
    pub fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        match self {
            Self::SignsThenHadamardV1 => enc.write_u8(1),
            Self::HadamardThenSignsV1 => enc.write_u8(2),
        }
    }
}

/// Canonical descriptor for block Walsh-Hadamard rotation and optional paired channel scaling.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransformDescriptor {
    pub transform_id: Digest,
    pub block_size: u32,
    #[serde(with = "crate::u64_as_dec_string")]
    pub sign_seed: u64,
    pub sign_digest: Digest,
    pub order: RotationOrder,
    pub paired_scale_digest: Option<Digest>,
    pub scale_folded: bool,
}

impl TransformDescriptor {
    /// Builds a validated `TransformDescriptor` with its canonical `transform_id` computed.
    pub fn new(
        block_size: u32,
        sign_seed: u64,
        sign_digest: Digest,
        order: RotationOrder,
        paired_scale_digest: Option<Digest>,
        scale_folded: bool,
    ) -> CoreResult<Self> {
        let mut desc = Self {
            transform_id: Digest::zero(),
            block_size,
            sign_seed,
            sign_digest,
            order,
            paired_scale_digest,
            scale_folded,
        };
        desc.transform_id = desc.compute_transform_id();
        desc.validate()?;
        Ok(desc)
    }

    /// Encodes all semantic fields excluding `transform_id`.
    pub fn canonical_encode_body(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.block_size);
        enc.write_u64(self.sign_seed);
        enc.write_digest(&self.sign_digest);
        self.order.canonical_encode(enc);
        match self.paired_scale_digest {
            None => enc.write_u8(0),
            Some(ref d) => {
                enc.write_u8(1);
                enc.write_digest(d);
            }
        }
        enc.write_bool(self.scale_folded);
    }

    /// Computes the canonical `TVQ1:transform_desc` digest from descriptor fields.
    #[must_use]
    pub fn compute_transform_id(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode_body(&mut enc);
        enc.finish_domain(TRANSFORM_DESC_DOMAIN)
    }

    /// Encodes the full descriptor including `transform_id`.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_digest(&self.transform_id);
        self.canonical_encode_body(enc);
    }

    /// Returns the canonical digest (`compute_transform_id`).
    #[must_use]
    pub fn digest(&self) -> Digest {
        self.compute_transform_id()
    }

    /// Validates power-of-two `block_size`, paired-scale folding consistency, and `transform_id`.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.block_size.is_power_of_two() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "TransformDescriptor::validate",
                format!(
                    "Hadamard block_size {} must be a non-zero power of two",
                    self.block_size
                ),
            ));
        }
        if self.scale_folded && self.paired_scale_digest.is_none() {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "TransformDescriptor::validate",
                "scale_folded=true requires a paired_scale_digest",
            ));
        }
        let expected = self.compute_transform_id();
        if self.transform_id != expected {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "TransformDescriptor::validate",
                format!(
                    "transform_id mismatch: recorded {}, computed {}",
                    self.transform_id, expected
                ),
            ));
        }
        Ok(())
    }
}

/// Transform-domain low-rank quantization error correction `E ~= A * B` (Q55).
///
/// Strictly separated from business LoRA adapters: `is_business_lora` MUST be `false`
/// and business `alpha / r` scaling is forbidden.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorrectionDescriptor {
    pub parent_prefix_digest: Digest,
    pub rank: u32,
    pub coord_domain_digest: Digest,
    pub a_digest: Digest,
    pub b_digest: Digest,
    pub is_business_lora: bool,
}

impl CorrectionDescriptor {
    /// Constructs a validated low-rank quantization correction descriptor (`is_business_lora = false`).
    pub fn new(
        parent_prefix_digest: Digest,
        rank: u32,
        coord_domain_digest: Digest,
        a_digest: Digest,
        b_digest: Digest,
    ) -> CoreResult<Self> {
        let desc = Self {
            parent_prefix_digest,
            rank,
            coord_domain_digest,
            a_digest,
            b_digest,
            is_business_lora: false,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Encodes all fields deterministically into a `TVQ1:` stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_digest(&self.parent_prefix_digest);
        enc.write_u32(self.rank);
        enc.write_digest(&self.coord_domain_digest);
        enc.write_digest(&self.a_digest);
        enc.write_digest(&self.b_digest);
        enc.write_bool(self.is_business_lora);
    }

    /// Computes the canonical `TVQ1:correction_desc` digest.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(CORRECTION_DESC_DOMAIN)
    }

    /// Validates correction invariants, rejecting business LoRA conflation with exit 54.
    pub fn validate(&self) -> CoreResult<()> {
        if self.is_business_lora {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "CorrectionDescriptor::validate",
                "low-rank quantization correction cannot set is_business_lora=true (business alpha/r scaling is forbidden)",
            ));
        }
        if self.rank == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CorrectionDescriptor::validate",
                "correction rank must be >= 1",
            ));
        }
        if self.parent_prefix_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ResidualChainBroken,
                "CorrectionDescriptor::validate",
                "correction requires a non-zero parent_prefix_digest",
            ));
        }
        if self.coord_domain_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "CorrectionDescriptor::validate",
                "correction requires a non-zero coord_domain_digest",
            ));
        }
        if self.a_digest == Digest::zero() || self.b_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "CorrectionDescriptor::validate",
                "correction factor digests a_digest and b_digest must be non-zero",
            ));
        }
        Ok(())
    }

    /// Verifies that this correction matches an actual frozen prefix and coordinate domain.
    pub fn validate_against_parent(
        &self,
        actual_prefix_digest: Digest,
        actual_coord_domain: Digest,
    ) -> CoreResult<()> {
        self.validate()?;
        if self.parent_prefix_digest != actual_prefix_digest {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "CorrectionDescriptor::validate_against_parent",
                format!(
                    "parent prefix mismatch: expected {}, got {}",
                    self.parent_prefix_digest, actual_prefix_digest
                ),
            ));
        }
        if self.coord_domain_digest != actual_coord_domain {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "CorrectionDescriptor::validate_against_parent",
                format!(
                    "coordinate domain mismatch: expected {}, got {}",
                    self.coord_domain_digest, actual_coord_domain
                ),
            ));
        }
        Ok(())
    }
}

/// Descriptor for an attached speculative draft branch (e.g. DeepSeek-V4.1 DSpark MTP).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DraftDescriptor {
    pub family: String,
    pub target_layers: Vec<u32>,
    pub block_size: u32,
    pub noise_token_id: u32,
    pub vocab_size: u32,
    pub tied_embed_alias: bool,
}

impl DraftDescriptor {
    /// Encodes all fields deterministically into a `TVQ1:` stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.family);
        enc.write_u64(self.target_layers.len() as u64);
        for &layer in &self.target_layers {
            enc.write_u32(layer);
        }
        enc.write_u32(self.block_size);
        enc.write_u32(self.noise_token_id);
        enc.write_u32(self.vocab_size);
        enc.write_bool(self.tied_embed_alias);
    }

    /// Computes the canonical `TVQ1:draft_desc` digest.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(DRAFT_DESC_DOMAIN)
    }

    /// Validates draft branch hygiene, layer list uniqueness, and token range.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("DraftDescriptor.family", &self.family)?;
        validate_no_host_path("DraftDescriptor.family", &self.family)?;
        if self.target_layers.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "DraftDescriptor::validate",
                "draft target_layers must be non-empty",
            ));
        }
        let mut seen = BTreeSet::new();
        for &layer in &self.target_layers {
            if !seen.insert(layer) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "DraftDescriptor::validate",
                    format!("duplicate draft target layer {layer}"),
                ));
            }
        }
        if self.block_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "DraftDescriptor::validate",
                "draft block_size must be >= 1",
            ));
        }
        if self.vocab_size == 0 || self.noise_token_id >= self.vocab_size {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "DraftDescriptor::validate",
                format!(
                    "draft noise_token_id {} must be < vocab_size {}",
                    self.noise_token_id, self.vocab_size
                ),
            ));
        }
        Ok(())
    }
}

/// Complete mathematical quantization specification attached to a parameter variant or binding.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantSpec {
    pub format_id: String,
    pub domain: QuantDomain,
    pub group_size: u32,
    pub bits_x100: u32,
    pub transform: Option<TransformDescriptor>,
    pub correction: Option<CorrectionDescriptor>,
    pub residual_stages: u8,
    pub codebook_digest: Option<Digest>,
}

impl QuantSpec {
    /// Encodes all fields deterministically into a `TVQ1:` stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.format_id);
        encode_quant_domain(self.domain, enc);
        enc.write_u32(self.group_size);
        enc.write_u32(self.bits_x100);
        match &self.transform {
            None => enc.write_u8(0),
            Some(t) => {
                enc.write_u8(1);
                t.canonical_encode(enc);
            }
        }
        match &self.correction {
            None => enc.write_u8(0),
            Some(c) => {
                enc.write_u8(1);
                c.canonical_encode(enc);
            }
        }
        enc.write_u8(self.residual_stages);
        match &self.codebook_digest {
            None => enc.write_u8(0),
            Some(cb) => {
                enc.write_u8(1);
                enc.write_digest(cb);
            }
        }
    }

    /// Computes the canonical `TVQ1:quant_spec` digest.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(QUANT_SPEC_DOMAIN)
    }

    /// Validates format ID hygiene, geometry, nested transform/correction, and codebook digest.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("QuantSpec.format_id", &self.format_id)?;
        validate_no_host_path("QuantSpec.format_id", &self.format_id)?;
        if self.group_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantSpec::validate",
                "QuantSpec.group_size must be >= 1",
            ));
        }
        if self.bits_x100 == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantSpec::validate",
                "QuantSpec.bits_x100 must be >= 1",
            ));
        }
        if let Some(ref t) = self.transform {
            t.validate()?;
        }
        if let Some(ref c) = self.correction {
            c.validate()?;
        }
        if let Some(cb) = self.codebook_digest {
            if cb == Digest::zero() {
                return Err(CoreError::quant(
                    QuantErrorCode::CodebookInvalid,
                    "QuantSpec::validate",
                    "codebook_digest cannot be zero when present",
                ));
            }
        }
        Ok(())
    }
}
