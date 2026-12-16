//! Quantized port specifications (`QuantPortSpec`), D08 five-dimensional compatibility
//! enforcement, activation quantization protocols (`ActivationQuantProtocol`), and
//! lowering transition classification (`Conversion`, §4.2).

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use tensvode_quant_core::{
    CanonicalEncoder, CoreError, CoreResult, DType, Digest, FormatKey, OpId, QuantDomain,
    QuantErrorCode, builtin_format_registry, checked_numel_u64,
};

use crate::{encode_quant_domain, validate_no_host_path, validate_non_empty_id};

/// Domain tag for `QuantPortSpec` canonical digests.
pub const PORT_SPEC_DOMAIN: &str = "port_spec";

/// Serde adapter for `tensvode_core_dtype::DType` using canonical SafeTensors dtype codes.
pub mod dtype_serde {
    use super::*;

    pub fn serialize<S: Serializer>(dtype: &DType, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(dtype.safetensors_code())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DType, D::Error> {
        let code = String::deserialize(deserializer)?;
        DType::from_safetensors_code(&code)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown DType wire code `{code}`")))
    }
}

/// Serde adapter for `QuantErrorCode` using canonical `E_QUANT_*` string codes.
pub mod quant_error_code_serde {
    use super::*;

    pub fn serialize<S: Serializer>(
        code: &QuantErrorCode,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(code.code_str())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<QuantErrorCode, D::Error> {
        let s = String::deserialize(deserializer)?;
        for candidate in QuantErrorCode::ALL {
            if candidate.code_str() == s {
                return Ok(candidate);
            }
        }
        Err(serde::de::Error::custom(format!(
            "unknown QuantErrorCode `{s}`"
        )))
    }
}

/// Classification of any weight or activation edge transition during lowering (§4.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Conversion {
    /// Identical FormatKey, semantics, geometry, alignment, and device residency.
    Reuse,
    /// Mathematically lossless code/parameter permutation with proven exact inverse.
    Repack {
        from_layout: FormatKey,
        to_layout: FormatKey,
        repack_op: OpId,
    },
    /// Explicit runtime edge adapter (dequantize, cast, transpose, inverse rotation/scale, or D2D copy).
    Bridge {
        op: OpId,
        workspace_bytes: u64,
        latency_cost_us: u64,
    },
    /// Lossy format/group/codebook/lattice change; requires master weights or --allow-requantize.
    Requantize {
        source_digest: Digest,
        recipe_digest: Digest,
        allow_secondary_loss: bool,
    },
    /// Forbidden or unbudgeted transition; blocks plan compilation with actionable diagnostics.
    Reject {
        #[serde(with = "quant_error_code_serde")]
        code: QuantErrorCode,
        detail: String,
    },
}

/// Dynamic activation or cache quantization protocol active on a graph edge (D08, DS.2, DS.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ActivationQuantProtocol {
    None,
    Fp8E4M3G32Ue8m0,
    Fp4E2M1G32Ue8m0,
    Fp4E2M1G16E4M3,
    Int8PerRow,
    A8Hadamard {
        block_size: u32,
        transform_id: Digest,
    },
}

impl ActivationQuantProtocol {
    /// Encodes the protocol deterministically into a `TVQ1:` canonical stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        match *self {
            Self::None => enc.write_u8(0),
            Self::Fp8E4M3G32Ue8m0 => enc.write_u8(1),
            Self::Fp4E2M1G32Ue8m0 => enc.write_u8(2),
            Self::Fp4E2M1G16E4M3 => enc.write_u8(3),
            Self::Int8PerRow => enc.write_u8(4),
            Self::A8Hadamard {
                block_size,
                transform_id,
            } => {
                enc.write_u8(5);
                enc.write_u32(block_size);
                enc.write_digest(&transform_id);
            }
        }
    }

    /// Validates protocol parameters (power-of-two `block_size` and non-zero `transform_id`).
    pub fn validate(&self) -> CoreResult<()> {
        if let Self::A8Hadamard {
            block_size,
            transform_id,
        } = *self
        {
            if !block_size.is_power_of_two() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "ActivationQuantProtocol::validate",
                    format!("A8Hadamard block_size {block_size} must be a non-zero power of two"),
                ));
            }
            if transform_id == Digest::zero() {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "ActivationQuantProtocol::validate",
                    "A8Hadamard requires a non-zero transform_id",
                ));
            }
        }
        Ok(())
    }
}

/// Complete quantized port contract checked across every graph edge (D08).
///
/// Enforces domain, scalar dtype, shape, plus all 5 D08 semantic dimensions:
/// 1. `device`
/// 2. `layout_id` (physical layout)
/// 3. `activation_protocol`
/// 4. `unfolded_paired_scale`
/// 5. `hadamard_domain`
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantPortSpec {
    #[serde(with = "dtype_serde")]
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub domain: QuantDomain,
    pub device: String,
    pub layout_id: String,
    pub activation_protocol: ActivationQuantProtocol,
    pub unfolded_paired_scale: Option<Digest>,
    pub hadamard_domain: Option<Digest>,
}

impl QuantPortSpec {
    /// Encodes all port fields deterministically into a `TVQ1:` stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(self.dtype.safetensors_code());
        enc.write_u64(self.shape.len() as u64);
        for &dim in &self.shape {
            enc.write_u64(dim);
        }
        encode_quant_domain(self.domain, enc);
        enc.write_str(&self.device);
        enc.write_str(&self.layout_id);
        self.activation_protocol.canonical_encode(enc);
        match &self.unfolded_paired_scale {
            None => enc.write_u8(0),
            Some(d) => {
                enc.write_u8(1);
                enc.write_digest(d);
            }
        }
        match &self.hadamard_domain {
            None => enc.write_u8(0),
            Some(d) => {
                enc.write_u8(1);
                enc.write_digest(d);
            }
        }
    }

    /// Computes the canonical `TVQ1:port_spec` SHA-256 digest.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(PORT_SPEC_DOMAIN)
    }

    /// Validates internal port well-formedness (shape overflow, non-empty IDs, no host paths).
    pub fn validate(&self) -> CoreResult<()> {
        let _ = checked_numel_u64(&self.shape)?;
        validate_non_empty_id("QuantPortSpec.device", &self.device)?;
        validate_no_host_path("QuantPortSpec.device", &self.device)?;
        validate_non_empty_id("QuantPortSpec.layout_id", &self.layout_id)?;
        validate_no_host_path("QuantPortSpec.layout_id", &self.layout_id)?;
        self.activation_protocol.validate()?;
        if let ActivationQuantProtocol::A8Hadamard { transform_id, .. } = self.activation_protocol {
            if let Some(domain_id) = self.hadamard_domain {
                if domain_id != transform_id {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "QuantPortSpec::validate",
                        format!(
                            "A8Hadamard transform_id {transform_id} conflicts with hadamard_domain {domain_id}"
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Enforces D08 compatibility between a producer port (`self`) and consumer port (`expected`).
    ///
    /// Checks domain, dtype, shape, and all 5 D08 dimensions (`device`, `layout_id`,
    /// `activation_protocol`, `unfolded_paired_scale`, `hadamard_domain`). Any mismatch
    /// returns `QuantErrorCode::DomainMismatch` (exit 54).
    pub fn check_quant_compatible(&self, expected: &Self) -> CoreResult<()> {
        if self.domain != expected.domain {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPortSpec::check_quant_compatible",
                format!(
                    "quant domain mismatch: producer {:?}, expected {:?}",
                    self.domain, expected.domain
                ),
            ));
        }
        if self.dtype != expected.dtype {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPortSpec::check_quant_compatible",
                format!(
                    "dtype mismatch: producer {:?}, expected {:?}",
                    self.dtype, expected.dtype
                ),
            ));
        }
        if self.shape != expected.shape {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPortSpec::check_quant_compatible",
                format!(
                    "shape mismatch: producer {:?}, expected {:?}",
                    self.shape, expected.shape
                ),
            ));
        }
        if self.device != expected.device {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPortSpec::check_quant_compatible",
                format!(
                    "device mismatch: producer `{}`, expected `{}` (explicit transfer bridge required)",
                    self.device, expected.device
                ),
            ));
        }
        if self.layout_id != expected.layout_id {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPortSpec::check_quant_compatible",
                format!(
                    "physical layout mismatch: producer `{}`, expected `{}` (repack or layout bridge required)",
                    self.layout_id, expected.layout_id
                ),
            ));
        }
        if self.activation_protocol != expected.activation_protocol {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPortSpec::check_quant_compatible",
                format!(
                    "activation quant protocol mismatch: producer {:?}, expected {:?}",
                    self.activation_protocol, expected.activation_protocol
                ),
            ));
        }
        if self.unfolded_paired_scale != expected.unfolded_paired_scale {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPortSpec::check_quant_compatible",
                format!(
                    "unfolded paired scale mismatch: producer {:?}, expected {:?}",
                    self.unfolded_paired_scale, expected.unfolded_paired_scale
                ),
            ));
        }
        if self.hadamard_domain != expected.hadamard_domain {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPortSpec::check_quant_compatible",
                format!(
                    "Hadamard rotation domain mismatch: producer {:?}, expected {:?}",
                    self.hadamard_domain, expected.hadamard_domain
                ),
            ));
        }
        Ok(())
    }
}

fn estimate_bridge_latency_us(workspace_bytes: u64, us_per_mib: u64) -> u64 {
    let mib = workspace_bytes.div_ceil(1024 * 1024);
    mib.saturating_mul(us_per_mib).max(1)
}

/// Classifies a directed edge transition `from -> to` into `Reuse`, `Repack`, `Bridge`, or `Reject` (§4.2).
#[must_use]
pub fn classify_port_transition(from: &QuantPortSpec, to: &QuantPortSpec) -> Conversion {
    if from.domain != to.domain {
        return Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            detail: format!(
                "cross-domain transition {:?} -> {:?} is forbidden",
                from.domain, to.domain
            ),
        };
    }
    if from.shape != to.shape {
        return Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            detail: format!(
                "shape mismatch {:?} -> {:?} cannot be bridged implicitly",
                from.shape, to.shape
            ),
        };
    }
    let numel = match checked_numel_u64(&from.shape) {
        Ok(n) => n,
        Err(err) => {
            return Conversion::Reject {
                code: err.quant_code().unwrap_or(QuantErrorCode::BlockGeometry),
                detail: err.to_string(),
            };
        }
    };
    if let Err(err) = from
        .activation_protocol
        .validate()
        .and_then(|()| to.activation_protocol.validate())
    {
        return Conversion::Reject {
            code: err.quant_code().unwrap_or(QuantErrorCode::DomainMismatch),
            detail: err.to_string(),
        };
    }
    if from.check_quant_compatible(to).is_ok() {
        return Conversion::Reuse;
    }

    let max_elem_bytes = from.dtype.element_bytes().max(to.dtype.element_bytes()) as u64;
    let Some(workspace_bytes) = numel.checked_mul(max_elem_bytes) else {
        return Conversion::Reject {
            code: QuantErrorCode::BlockGeometry,
            detail: "bridge workspace_bytes u64 overflow".to_string(),
        };
    };

    let dev_diff = from.device != to.device;
    let layout_diff = from.layout_id != to.layout_id;
    let act_diff = from.activation_protocol != to.activation_protocol;
    let scale_diff = from.unfolded_paired_scale != to.unfolded_paired_scale;
    let had_diff = from.hadamard_domain != to.hadamard_domain;
    let dtype_diff = from.dtype != to.dtype;

    // Special fused bridge: unquantized unrotated activations -> A8Hadamard quantized activations.
    if !dev_diff
        && !layout_diff
        && !scale_diff
        && from.domain == QuantDomain::Activation
        && from.activation_protocol == ActivationQuantProtocol::None
        && from.hadamard_domain.is_none()
    {
        if let ActivationQuantProtocol::A8Hadamard { transform_id, .. } = to.activation_protocol {
            if to.hadamard_domain == Some(transform_id) {
                return Conversion::Bridge {
                    op: OpId::ActivationQuantizeV1,
                    workspace_bytes,
                    latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 12),
                };
            }
        }
    }

    let structural_diffs = usize::from(dev_diff)
        + usize::from(layout_diff)
        + usize::from(act_diff)
        + usize::from(scale_diff)
        + usize::from(had_diff);

    if structural_diffs > 1 {
        return Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            detail: "multiple incompatible port dimensions require staged lowering bridges"
                .to_string(),
        };
    }

    if act_diff {
        return classify_activation_protocol_bridge(from, to, workspace_bytes);
    }

    if structural_diffs == 1 && dtype_diff {
        return Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            detail: "simultaneous dtype cast and layout/device/transform transition requires staged bridges"
                .to_string(),
        };
    }

    if had_diff {
        return match (from.hadamard_domain, to.hadamard_domain) {
            (None, Some(_)) => Conversion::Bridge {
                op: OpId::RotationForwardV1,
                workspace_bytes,
                latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 10),
            },
            (Some(_), None) => Conversion::Bridge {
                op: OpId::RotationInverseV1,
                workspace_bytes,
                latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 10),
            },
            (Some(a), Some(b)) => Conversion::Reject {
                code: QuantErrorCode::DomainMismatch,
                detail: format!(
                    "cannot bridge directly between distinct Hadamard domains {a} and {b}; invert first"
                ),
            },
            (None, None) => Conversion::Reuse,
        };
    }

    if scale_diff {
        return match (from.unfolded_paired_scale, to.unfolded_paired_scale) {
            (None, Some(_)) | (Some(_), None) => Conversion::Bridge {
                op: OpId::ChannelScalePairV1,
                workspace_bytes,
                latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 4),
            },
            (Some(a), Some(b)) => Conversion::Reject {
                code: QuantErrorCode::DomainMismatch,
                detail: format!(
                    "cannot bridge directly between distinct paired scales {a} and {b} (prevents double folding)"
                ),
            },
            (None, None) => Conversion::Reuse,
        };
    }

    if layout_diff {
        return classify_layout_transition(from, to, workspace_bytes);
    }

    if dev_diff {
        return Conversion::Bridge {
            op: OpId::LayoutRepackV1,
            workspace_bytes,
            latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 20),
        };
    }

    // Only scalar dtype differs.
    if from.dtype.is_floating_point()
        && to.dtype.is_floating_point()
        && from.dtype != DType::FP8E8M0
        && to.dtype != DType::FP8E8M0
    {
        Conversion::Bridge {
            op: OpId::FloatCastV1,
            workspace_bytes,
            latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 3),
        }
    } else {
        Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            detail: format!(
                "implicit dtype bridge {:?} -> {:?} is forbidden without explicit quant/scale op",
                from.dtype, to.dtype
            ),
        }
    }
}

fn classify_activation_protocol_bridge(
    from: &QuantPortSpec,
    to: &QuantPortSpec,
    workspace_bytes: u64,
) -> Conversion {
    match from.domain {
        QuantDomain::Activation => match (from.activation_protocol, to.activation_protocol) {
            (ActivationQuantProtocol::None, _) => Conversion::Bridge {
                op: OpId::ActivationQuantizeV1,
                workspace_bytes,
                latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 8),
            },
            (_, ActivationQuantProtocol::None) => Conversion::Bridge {
                op: OpId::ActivationDequantizeV1,
                workspace_bytes,
                latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 8),
            },
            (a, b) => Conversion::Reject {
                code: QuantErrorCode::DomainMismatch,
                detail: format!(
                    "cannot directly bridge between distinct activation quant protocols {a:?} and {b:?}"
                ),
            },
        },
        QuantDomain::KvCache => match (from.activation_protocol, to.activation_protocol) {
            (ActivationQuantProtocol::None, _) => Conversion::Bridge {
                op: OpId::KvEncodeV1,
                workspace_bytes,
                latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 8),
            },
            (_, ActivationQuantProtocol::None) => Conversion::Bridge {
                op: OpId::KvDecodeV1,
                workspace_bytes,
                latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 8),
            },
            (a, b) => Conversion::Reject {
                code: QuantErrorCode::DomainMismatch,
                detail: format!(
                    "cannot directly bridge between distinct KV protocols {a:?} and {b:?}"
                ),
            },
        },
        other => Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            detail: format!(
                "activation quantization protocol transition is forbidden in {other:?} domain"
            ),
        },
    }
}

fn classify_layout_transition(
    from: &QuantPortSpec,
    to: &QuantPortSpec,
    workspace_bytes: u64,
) -> Conversion {
    let reg = builtin_format_registry();
    match (reg.resolve(&from.layout_id), reg.resolve(&to.layout_id)) {
        (Ok(a), Ok(b)) => {
            let lossless_repack = a.domain == b.domain
                && a.key.bits_per_weight_x100 == b.key.bits_per_weight_x100
                && a.key.group_size == b.key.group_size
                && a.key.scale_type == b.key.scale_type
                && a.key.vector_or_lattice == b.key.vector_or_lattice
                && a.geometry.block_elems == b.geometry.block_elems
                && a.geometry.block_bytes == b.geometry.block_bytes;
            if lossless_repack {
                Conversion::Repack {
                    from_layout: a.key.clone(),
                    to_layout: b.key.clone(),
                    repack_op: OpId::LayoutRepackV1,
                }
            } else {
                Conversion::Reject {
                    code: QuantErrorCode::LossyNotAuthorized,
                    detail: format!(
                        "format transition `{}` -> `{}` is not a lossless repack; explicit Requantize authorization required",
                        from.layout_id, to.layout_id
                    ),
                }
            }
        }
        (Ok(_), Err(_)) | (Err(_), Ok(_)) => Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            detail: format!(
                "cannot bridge registered quant format and unregistered layout (`{}` -> `{}`)",
                from.layout_id, to.layout_id
            ),
        },
        (Err(_), Err(_)) => Conversion::Bridge {
            op: OpId::LayoutRepackV1,
            workspace_bytes,
            latency_cost_us: estimate_bridge_latency_us(workspace_bytes, 6),
        },
    }
}
