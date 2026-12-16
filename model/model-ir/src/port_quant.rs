//! D08 five-dimensional quantized port semantics for [`PortSpec`].
//!
//! Enforces strict fail-closed compatibility across:
//! 1. `device`
//! 2. `layout` (physical tensor layout)
//! 3. `activation_protocol`
//! 4. `unfolded_paired_scale`
//! 5. `hadamard_domain`

use tensvode_core_error::{
    ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult, QuantErrorCode,
};

use crate::graph::{DimExpr, PortSpec};

/// Canonical prefix for structured D08 quantization semantics stored inside [`PortSpec::quant_scale`].
pub const PORT_QUANT_SEMANTICS_PREFIX: &str = "tvq_d08:";

/// Structured D08 quantization semantics carried by [`PortSpec::quant_scale`].
///
/// Tracks the three quantized-edge dimensions alongside [`PortSpec::device`] and [`PortSpec::layout`]:
/// 1. `activation_protocol`: dynamic activation / KV quantization protocol.
/// 2. `unfolded_paired_scale`: identifier/digest of an unfolded paired channel scale (prevents double-folding).
/// 3. `hadamard_domain`: identifier/digest of an active orthogonal Hadamard rotation domain.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PortQuantSemantics {
    pub activation_protocol: Option<String>,
    pub unfolded_paired_scale: Option<String>,
    pub hadamard_domain: Option<String>,
    pub legacy_scale: Option<String>,
}

impl PortQuantSemantics {
    fn validate_value(field: &str, value: &str) -> CoreResult<()> {
        if value.trim().is_empty()
            || value.contains(';')
            || value.contains('=')
            || value.contains('\n')
            || value.contains('\r')
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "PortQuantSemantics::validate_value",
                format!("invalid D08 {field} metadata value `{value}`"),
            ));
        }
        Ok(())
    }

    fn is_recognized_kv_list(raw: &str) -> bool {
        let mut saw_any = false;
        for part in raw.split(';') {
            let Some((k, _)) = part.split_once('=') else {
                return false;
            };
            if !matches!(
                k.trim(),
                "act"
                    | "activation_protocol"
                    | "ups"
                    | "unfolded_paired_scale"
                    | "had"
                    | "hadamard_domain"
                    | "scale"
                    | "legacy_scale"
            ) {
                return false;
            }
            saw_any = true;
        }
        saw_any
    }

    /// Parses optional [`PortSpec::quant_scale`] into structured D08 quantization semantics.
    pub fn parse(raw: Option<&str>) -> CoreResult<Self> {
        let Some(text) = raw else {
            return Ok(Self::default());
        };
        if text.trim().is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "PortQuantSemantics::parse",
                "blank quant_scale metadata fails closed",
            ));
        }
        let structured_body = if let Some(body) = text.strip_prefix(PORT_QUANT_SEMANTICS_PREFIX) {
            if body.trim().is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "PortQuantSemantics::parse",
                    "empty tvq_d08: metadata body fails closed",
                ));
            }
            Some(body)
        } else if Self::is_recognized_kv_list(text) {
            Some(text)
        } else {
            None
        };

        let Some(body) = structured_body else {
            return Ok(Self {
                legacy_scale: Some(text.to_string()),
                ..Self::default()
            });
        };

        let mut out = Self::default();
        for entry in body.split(';') {
            let Some((raw_k, raw_v)) = entry.split_once('=') else {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "PortQuantSemantics::parse",
                    format!("malformed D08 quant metadata segment `{entry}`"),
                ));
            };
            let k = raw_k.trim();
            let v = raw_v.trim();
            Self::validate_value(k, v)?;
            let slot = match k {
                "act" | "activation_protocol" => &mut out.activation_protocol,
                "ups" | "unfolded_paired_scale" => &mut out.unfolded_paired_scale,
                "had" | "hadamard_domain" => &mut out.hadamard_domain,
                "scale" | "legacy_scale" => &mut out.legacy_scale,
                other => {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "PortQuantSemantics::parse",
                        format!("unknown D08 quant metadata key `{other}`"),
                    ));
                }
            };
            if slot.is_some() {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "PortQuantSemantics::parse",
                    format!("duplicate D08 quant metadata key `{k}`"),
                ));
            }
            *slot = Some(v.to_string());
        }
        Ok(out)
    }

    /// Encodes structured D08 quantization semantics into canonical sorted [`PortSpec::quant_scale`] form.
    pub fn encode(&self) -> CoreResult<Option<String>> {
        if let Some(ref v) = self.activation_protocol {
            Self::validate_value("activation_protocol", v)?;
        }
        if let Some(ref v) = self.unfolded_paired_scale {
            Self::validate_value("unfolded_paired_scale", v)?;
        }
        if let Some(ref v) = self.hadamard_domain {
            Self::validate_value("hadamard_domain", v)?;
        }
        if let Some(ref v) = self.legacy_scale
            && v.trim().is_empty()
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "PortQuantSemantics::encode",
                "legacy_scale cannot be blank",
            ));
        }
        if self.activation_protocol.is_none()
            && self.unfolded_paired_scale.is_none()
            && self.hadamard_domain.is_none()
        {
            return match &self.legacy_scale {
                None => Ok(None),
                Some(s)
                    if !s.starts_with(PORT_QUANT_SEMANTICS_PREFIX)
                        && !Self::is_recognized_kv_list(s) =>
                {
                    Ok(Some(s.clone()))
                }
                Some(s) => {
                    Self::validate_value("legacy_scale", s)?;
                    Ok(Some(format!("{PORT_QUANT_SEMANTICS_PREFIX}scale={s}")))
                }
            };
        }
        let mut parts = Vec::with_capacity(4);
        if let Some(ref v) = self.activation_protocol {
            parts.push(format!("act={v}"));
        }
        if let Some(ref v) = self.hadamard_domain {
            parts.push(format!("had={v}"));
        }
        if let Some(ref v) = self.legacy_scale {
            Self::validate_value("legacy_scale", v)?;
            parts.push(format!("scale={v}"));
        }
        if let Some(ref v) = self.unfolded_paired_scale {
            parts.push(format!("ups={v}"));
        }
        Ok(Some(format!(
            "{PORT_QUANT_SEMANTICS_PREFIX}{}",
            parts.join(";")
        )))
    }
}

/// Checks full D08 compatibility for [`PortSpec::check_compatible`] returning `ComposeErrorCode::PortSemantics`.
pub(crate) fn check_port_d08_compose(
    actual: &PortSpec,
    expected: &PortSpec,
    graph_digest: &str,
    node_or_region: &str,
    port_name: &str,
) -> CoreResult<()> {
    let port_err = |exp: String, act: String, hint: &'static str| {
        CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            graph_digest,
            Some(node_or_region.to_string()),
            Some(port_name.to_string()),
            exp,
            act,
            hint,
        ))
    };

    if actual.device.trim().is_empty()
        || expected.device.trim().is_empty()
        || actual.device != expected.device
    {
        return Err(port_err(
            format!("device={}", expected.device),
            format!("device={}", actual.device),
            "insert an explicit device transfer bridge between incompatible devices",
        ));
    }
    if actual.layout.trim().is_empty()
        || expected.layout.trim().is_empty()
        || actual.layout != expected.layout
    {
        return Err(port_err(
            format!("layout={}", expected.layout),
            format!("layout={}", actual.layout),
            "insert an explicit layout repack or dequantize bridge between incompatible physical layouts",
        ));
    }
    let actual_q = actual.quant_semantics().map_err(|e| {
        port_err(
            "valid D08 quant metadata".to_string(),
            e.to_string(),
            "encode valid structured D08 quant semantics on producer port",
        )
    })?;
    let expected_q = expected.quant_semantics().map_err(|e| {
        port_err(
            "valid D08 quant metadata".to_string(),
            e.to_string(),
            "encode valid structured D08 quant semantics on consumer port",
        )
    })?;
    if actual_q.activation_protocol != expected_q.activation_protocol {
        return Err(port_err(
            format!("activation_protocol={:?}", expected_q.activation_protocol),
            format!("activation_protocol={:?}", actual_q.activation_protocol),
            "insert an explicit activation quantize/dequantize bridge between incompatible activation protocols",
        ));
    }
    if actual_q.unfolded_paired_scale != expected_q.unfolded_paired_scale {
        return Err(port_err(
            format!(
                "unfolded_paired_scale={:?}",
                expected_q.unfolded_paired_scale
            ),
            format!("unfolded_paired_scale={:?}", actual_q.unfolded_paired_scale),
            "insert an explicit paired channel-scale fold/unfold bridge without double-folding",
        ));
    }
    if actual_q.hadamard_domain != expected_q.hadamard_domain {
        return Err(port_err(
            format!("hadamard_domain={:?}", expected_q.hadamard_domain),
            format!("hadamard_domain={:?}", actual_q.hadamard_domain),
            "insert an explicit forward or inverse Hadamard rotation bridge between incompatible rotation domains",
        ));
    }
    if actual_q.legacy_scale != expected_q.legacy_scale {
        return Err(port_err(
            format!("quant_scale={:?}", expected_q.legacy_scale),
            format!("quant_scale={:?}", actual_q.legacy_scale),
            "insert an explicit quant scale bridge between incompatible quant scales",
        ));
    }
    Ok(())
}

/// Checks full D08 compatibility returning [`QuantErrorCode::DomainMismatch`] (exit 54).
pub(crate) fn check_port_d08_quant(
    actual: &PortSpec,
    expected: &PortSpec,
    context: &str,
) -> CoreResult<()> {
    if actual.dtype != expected.dtype
        || actual.semantic_tag != expected.semantic_tag
        || actual.norm_stage != expected.norm_stage
        || actual.pos_encoding != expected.pos_encoding
        || actual.shape.len() != expected.shape.len()
    {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            context,
            format!(
                "base port contract mismatch: producer (dtype={:?}, tag={}, norm={:?}, rank={}) vs expected (dtype={:?}, tag={}, norm={:?}, rank={})",
                actual.dtype,
                actual.semantic_tag.as_str(),
                actual.norm_stage,
                actual.shape.len(),
                expected.dtype,
                expected.semantic_tag.as_str(),
                expected.norm_stage,
                expected.shape.len()
            ),
        ));
    }
    for (a, b) in actual.shape.iter().zip(expected.shape.iter()) {
        if let (DimExpr::Static(sa), DimExpr::Static(sb)) = (a, b)
            && sa != sb
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                context,
                format!("static dim mismatch: producer {sa} != expected {sb}"),
            ));
        }
    }
    if actual.device.trim().is_empty()
        || expected.device.trim().is_empty()
        || actual.device != expected.device
    {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            context,
            format!(
                "D08 device mismatch: producer `{}` != expected `{}`",
                actual.device, expected.device
            ),
        ));
    }
    if actual.layout.trim().is_empty()
        || expected.layout.trim().is_empty()
        || actual.layout != expected.layout
    {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            context,
            format!(
                "D08 physical layout mismatch: producer `{}` != expected `{}`",
                actual.layout, expected.layout
            ),
        ));
    }
    let actual_q = actual.quant_semantics()?;
    let expected_q = expected.quant_semantics()?;
    if actual_q.activation_protocol != expected_q.activation_protocol {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            context,
            format!(
                "D08 activation quant protocol mismatch: producer {:?} != expected {:?}",
                actual_q.activation_protocol, expected_q.activation_protocol
            ),
        ));
    }
    if actual_q.unfolded_paired_scale != expected_q.unfolded_paired_scale {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            context,
            format!(
                "D08 unfolded paired scale mismatch: producer {:?} != expected {:?}",
                actual_q.unfolded_paired_scale, expected_q.unfolded_paired_scale
            ),
        ));
    }
    if actual_q.hadamard_domain != expected_q.hadamard_domain {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            context,
            format!(
                "D08 Hadamard domain mismatch: producer {:?} != expected {:?}",
                actual_q.hadamard_domain, expected_q.hadamard_domain
            ),
        ));
    }
    if actual_q.legacy_scale != expected_q.legacy_scale {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            context,
            format!(
                "D08 quant_scale mismatch: producer {:?} != expected {:?}",
                actual_q.legacy_scale, expected_q.legacy_scale
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::graph::{NormStage, PosEncodingSpec, SemanticTag};
    use tensvode_core_dtype::DType;

    fn d08_port() -> PortSpec {
        PortSpec {
            dtype: DType::BF16,
            shape: vec![DimExpr::Static(5120)],
            layout: "row_major_bf16".to_string(),
            device: "cuda:0".to_string(),
            semantic_tag: SemanticTag::Hidden,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: NormStage::PostNorm,
            quant_scale: None,
        }
        .with_activation_protocol("fp8_e4m3_g32_ue8m0")
        .unwrap()
        .with_unfolded_paired_scale("pair_scale_l14_v1")
        .unwrap()
        .with_hadamard_domain("had64_seed0x41")
        .unwrap()
    }

    #[test]
    fn t_d08_pos() {
        let producer = d08_port();
        let consumer = d08_port();
        assert!(
            producer
                .check_compatible(&consumer, "digest-d08", "layer.14", "h_in")
                .is_ok()
        );
        assert!(
            producer
                .check_quant_port_compatible(&consumer, "layer.14.h_in")
                .is_ok()
        );

        let sem = producer.quant_semantics().unwrap();
        assert_eq!(
            sem.activation_protocol.as_deref(),
            Some("fp8_e4m3_g32_ue8m0")
        );
        assert_eq!(
            sem.unfolded_paired_scale.as_deref(),
            Some("pair_scale_l14_v1")
        );
        assert_eq!(sem.hadamard_domain.as_deref(), Some("had64_seed0x41"));

        // Order-independent structured tags parse equivalently and match canonically.
        let mut alt_order = consumer.clone();
        alt_order.quant_scale = Some(
            "hadamard_domain=had64_seed0x41;unfolded_paired_scale=pair_scale_l14_v1;activation_protocol=fp8_e4m3_g32_ue8m0"
                .to_string(),
        );
        assert!(
            producer
                .check_compatible(&alt_order, "digest-d08", "layer.14", "h_in")
                .is_ok()
        );
        assert!(
            producer
                .check_quant_port_compatible(&alt_order, "layer.14.h_in")
                .is_ok()
        );

        // Plain ports with quant_scale: None remain fully compatible.
        let plain_a = PortSpec {
            quant_scale: None,
            ..d08_port()
        };
        let plain_b = plain_a.clone();
        assert!(
            plain_a
                .check_compatible(&plain_b, "digest-d08", "layer.0", "h")
                .is_ok()
        );
    }

    #[test]
    fn t_d08_neg() {
        let expected = d08_port();

        // 1. Device mismatch fails closed on both compose and quant compatibility checks.
        let mut bad_device = expected.clone();
        bad_device.device = "metal:0".to_string();
        assert_eq!(
            bad_device
                .check_compatible(&expected, "d", "n", "p")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        let qerr = bad_device
            .check_quant_port_compatible(&expected, "ctx")
            .unwrap_err();
        assert_eq!(qerr.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(qerr.cli_exit_code(), 54);

        // 2. Physical layout mismatch fails closed.
        let mut bad_layout = expected.clone();
        bad_layout.layout = "col_major_tiled_v1".to_string();
        assert_eq!(
            bad_layout
                .check_compatible(&expected, "d", "n", "p")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        assert_eq!(
            bad_layout
                .check_quant_port_compatible(&expected, "ctx")
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );

        // 3. Activation quantization protocol mismatch fails closed.
        let bad_act = expected
            .clone()
            .with_activation_protocol("fp4_e2m1_g32_ue8m0")
            .unwrap();
        assert_eq!(
            bad_act
                .check_compatible(&expected, "d", "n", "p")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        assert_eq!(
            bad_act
                .check_quant_port_compatible(&expected, "ctx")
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );

        // 4. Unfolded paired scale mismatch fails closed (prevents double-folding!).
        let bad_ups = expected
            .clone()
            .with_unfolded_paired_scale("pair_scale_l14_v2")
            .unwrap();
        assert_eq!(
            bad_ups
                .check_compatible(&expected, "d", "n", "p")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        assert_eq!(
            bad_ups
                .check_quant_port_compatible(&expected, "ctx")
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );

        // Missing unfolded paired scale on one side also fails closed.
        let mut missing_ups_sem = expected.quant_semantics().unwrap();
        missing_ups_sem.unfolded_paired_scale = None;
        let missing_ups = expected
            .clone()
            .with_quant_semantics(&missing_ups_sem)
            .unwrap();
        assert_eq!(
            missing_ups
                .check_compatible(&expected, "d", "n", "p")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );

        // 5. Hadamard rotation domain mismatch fails closed.
        let bad_had = expected
            .clone()
            .with_hadamard_domain("had128_other")
            .unwrap();
        assert_eq!(
            bad_had
                .check_compatible(&expected, "d", "n", "p")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        assert_eq!(
            bad_had
                .check_quant_port_compatible(&expected, "ctx")
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );

        // Malformed or blank D08 metadata fails closed.
        let mut malformed = expected.clone();
        malformed.quant_scale = Some("tvq_d08:unknown_key=1".to_string());
        assert_eq!(
            malformed
                .check_compatible(&expected, "d", "n", "p")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        assert_eq!(
            malformed
                .check_quant_port_compatible(&expected, "ctx")
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
    }
}
