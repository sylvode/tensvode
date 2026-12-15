//! Same-family splice compatibility matrix and homologous re-insertion verification (`A3.04`).
//!
//! Never approves a splice on tensor shape alone; every contract dimension (family, dtype,
//! layout, quantization, semantic tag, norm stage, position encoding, residual stream,
//! tokenizer digest, state protocol, and device kind) is checked and unknown fields fail closed.

use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

use crate::graph::{ComposeFamilyId, DimExpr, NormStage, PosEncodingSpec, SemanticTag};

/// Authoritative compatibility decision emitted by [`evaluate_splice_compatibility`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpliceVerdict {
    Direct,
    AdapterRequired,
    ReplayRequired,
    AdapterAndReplayRequired,
    Unsupported,
}

impl SpliceVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "DIRECT",
            Self::AdapterRequired => "ADAPTER_REQUIRED",
            Self::ReplayRequired => "REPLAY_REQUIRED",
            Self::AdapterAndReplayRequired => "ADAPTER_AND_REPLAY_REQUIRED",
            Self::Unsupported => "UNSUPPORTED",
        }
    }

    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unsupported, _) | (_, Self::Unsupported) => Self::Unsupported,
            (Self::AdapterAndReplayRequired, _) | (_, Self::AdapterAndReplayRequired) => {
                Self::AdapterAndReplayRequired
            }
            (Self::AdapterRequired, Self::ReplayRequired)
            | (Self::ReplayRequired, Self::AdapterRequired) => Self::AdapterAndReplayRequired,
            (Self::AdapterRequired, _) | (_, Self::AdapterRequired) => Self::AdapterRequired,
            (Self::ReplayRequired, _) | (_, Self::ReplayRequired) => Self::ReplayRequired,
            (Self::Direct, Self::Direct) => Self::Direct,
        }
    }
}

/// Complete typed splice contract for a source or target connection site (`A3.04`).
///
/// Any `None` or empty string field represents an unknown attribute and MUST fail closed as
/// [`SpliceVerdict::Unsupported`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplicePortContract {
    pub family: Option<ComposeFamilyId>,
    pub shape: Vec<DimExpr>,
    pub dtype: Option<DType>,
    pub layout_id: String,
    /// Explicit quantization specification (e.g. `"none"`, `"Q4_K"`, `"NF4"`; empty = unknown).
    pub quant_spec: String,
    pub semantic_tag: Option<SemanticTag>,
    pub norm_stage: Option<NormStage>,
    pub rope_config: Option<PosEncodingSpec>,
    pub residual_stream: String,
    pub tokenizer_digest: String,
    pub state_protocol: String,
    pub device_kind: String,
    /// Optional artifact origin digest used to verify strict homologous re-insertion.
    pub source_origin_digest: Option<String>,
}

/// Single detected contract mismatch between source and target splice ports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpliceMismatch {
    pub dimension: String,
    pub source_value: String,
    pub target_value: String,
    pub required_action: SpliceVerdict,
    pub reason: String,
}

/// Full compatibility evaluation report produced by [`evaluate_splice_compatibility`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpliceCompatibilityReport {
    pub verdict: SpliceVerdict,
    pub mismatches: Vec<SpliceMismatch>,
    pub same_family: bool,
    pub homologous: bool,
}

fn state_protocol_family(proto: &str) -> &str {
    proto.split(':').next().unwrap_or(proto)
}

fn check_unknown_fields(
    side: &str,
    c: &SplicePortContract,
    mismatches: &mut Vec<SpliceMismatch>,
) {
    let mut push_unknown = |dim: &str, reason: &str| {
        mismatches.push(SpliceMismatch {
            dimension: format!("{side}.{dim}"),
            source_value: "<unknown>".to_string(),
            target_value: "<required>".to_string(),
            required_action: SpliceVerdict::Unsupported,
            reason: reason.to_string(),
        });
    };

    if c.family.is_none() || matches!(c.family, Some(ComposeFamilyId::ExternalOpaque(_))) {
        push_unknown("family", "unknown or opaque model family fails closed");
    }
    if c.shape.is_empty()
        || c.shape
            .iter()
            .any(|d| matches!(d, DimExpr::Static(0)))
    {
        push_unknown("shape", "empty or zero-dimension shape fails closed");
    }
    if c.dtype.is_none() {
        push_unknown("dtype", "unknown tensor dtype fails closed");
    }
    if c.layout_id.trim().is_empty() {
        push_unknown("layout_id", "unknown tensor layout fails closed");
    }
    if c.quant_spec.trim().is_empty() {
        push_unknown("quant_spec", "unknown quantization spec fails closed");
    }
    if c.semantic_tag.is_none() {
        push_unknown("semantic_tag", "unknown semantic tag fails closed");
    }
    if c.norm_stage.is_none() {
        push_unknown("norm_stage", "unknown normalization stage fails closed");
    }
    if c.rope_config.is_none() {
        push_unknown("rope_config", "unknown position encoding config fails closed");
    }
    if c.residual_stream.trim().is_empty() {
        push_unknown("residual_stream", "unknown residual stream fails closed");
    }
    if c.tokenizer_digest.trim().is_empty() {
        push_unknown("tokenizer_digest", "unknown tokenizer digest fails closed");
    }
    if c.state_protocol.trim().is_empty() {
        push_unknown("state_protocol", "unknown state protocol fails closed");
    }
    if c.device_kind.trim().is_empty() {
        push_unknown("device_kind", "unknown device kind fails closed");
    }
}

/// Evaluates full multi-dimensional splice compatibility between `source` and `target` (`A3.04`).
///
/// Guarantees:
/// - Unknown or empty fields always fail closed as [`SpliceVerdict::Unsupported`].
/// - Never grants [`SpliceVerdict::Direct`] on matching tensor shape alone.
/// - Mismatched family, semantic tag, tokenizer, residual stream, incompatible position encoding,
///   or incompatible state protocol family fail closed as [`SpliceVerdict::Unsupported`].
#[must_use]
pub fn evaluate_splice_compatibility(
    source: &SplicePortContract,
    target: &SplicePortContract,
) -> SpliceCompatibilityReport {
    let mut mismatches = Vec::new();

    // 1. Unknown fields fail closed immediately.
    check_unknown_fields("source", source, &mut mismatches);
    check_unknown_fields("target", target, &mut mismatches);
    if !mismatches.is_empty() {
        return SpliceCompatibilityReport {
            verdict: SpliceVerdict::Unsupported,
            mismatches,
            same_family: false,
            homologous: false,
        };
    }

    let mut verdict = SpliceVerdict::Direct;
    let src_family = source.family.as_ref();
    let dst_family = target.family.as_ref();
    let same_family = src_family == dst_family;

    // 2. Family check (same-family splice rejects cross-family direct wiring).
    if !same_family {
        verdict = verdict.combine(SpliceVerdict::Unsupported);
        mismatches.push(SpliceMismatch {
            dimension: "family".to_string(),
            source_value: src_family.map_or_else(String::new, ComposeFamilyId::as_str),
            target_value: dst_family.map_or_else(String::new, ComposeFamilyId::as_str),
            required_action: SpliceVerdict::Unsupported,
            reason: "cross-family splice is unsupported on direct path; use explicit cross-family bridge"
                .to_string(),
        });
    }

    // 3. Semantic tag check (hard requirement).
    if source.semantic_tag != target.semantic_tag {
        verdict = verdict.combine(SpliceVerdict::Unsupported);
        mismatches.push(SpliceMismatch {
            dimension: "semantic_tag".to_string(),
            source_value: format!("{:?}", source.semantic_tag),
            target_value: format!("{:?}", target.semantic_tag),
            required_action: SpliceVerdict::Unsupported,
            reason: "cannot connect tensors with different semantic meanings even when shapes match"
                .to_string(),
        });
    }

    // 4. Tokenizer digest check (hard requirement for same-family splicing).
    if source.tokenizer_digest != target.tokenizer_digest {
        verdict = verdict.combine(SpliceVerdict::Unsupported);
        mismatches.push(SpliceMismatch {
            dimension: "tokenizer_digest".to_string(),
            source_value: source.tokenizer_digest.clone(),
            target_value: target.tokenizer_digest.clone(),
            required_action: SpliceVerdict::Unsupported,
            reason: "mismatched tokenizer digest forbids direct or same-family splice".to_string(),
        });
    }

    // 5. Residual stream geometry/channel contract check (hard requirement).
    if source.residual_stream != target.residual_stream {
        verdict = verdict.combine(SpliceVerdict::Unsupported);
        mismatches.push(SpliceMismatch {
            dimension: "residual_stream".to_string(),
            source_value: source.residual_stream.clone(),
            target_value: target.residual_stream.clone(),
            required_action: SpliceVerdict::Unsupported,
            reason: "incompatible residual stream topology (e.g. single-stream vs multi-stream HC)"
                .to_string(),
        });
    }

    // 6. Position encoding / RoPE contract check.
    if source.rope_config != target.rope_config {
        let pos_verdict = match (&source.rope_config, &target.rope_config) {
            (
                Some(PosEncodingSpec::Rope {
                    theta_bits: t1,
                    scale_bits: s1,
                    orig_ctx: o1,
                    target_ctx: c1,
                }),
                Some(PosEncodingSpec::Rope {
                    theta_bits: t2,
                    scale_bits: s2,
                    orig_ctx: o2,
                    target_ctx: c2,
                }),
            ) if t1 == t2 && s1 == s2 && o1 == o2 && c1 != c2 => SpliceVerdict::ReplayRequired,
            _ => SpliceVerdict::Unsupported,
        };
        verdict = verdict.combine(pos_verdict);
        mismatches.push(SpliceMismatch {
            dimension: "rope_config".to_string(),
            source_value: format!("{:?}", source.rope_config),
            target_value: format!("{:?}", target.rope_config),
            required_action: pos_verdict,
            reason: "position encoding / RoPE parameters differ".to_string(),
        });
    }

    // 7. State protocol check.
    if source.state_protocol != target.state_protocol {
        let state_verdict =
            if state_protocol_family(&source.state_protocol)
                == state_protocol_family(&target.state_protocol)
            {
                SpliceVerdict::ReplayRequired
            } else {
                SpliceVerdict::Unsupported
            };
        verdict = verdict.combine(state_verdict);
        mismatches.push(SpliceMismatch {
            dimension: "state_protocol".to_string(),
            source_value: source.state_protocol.clone(),
            target_value: target.state_protocol.clone(),
            required_action: state_verdict,
            reason: "state protocol mismatch requires cold replay or is incompatible".to_string(),
        });
    }

    // 8. Normalization stage check (never Direct when norm stages differ!).
    if source.norm_stage != target.norm_stage {
        verdict = verdict.combine(SpliceVerdict::AdapterRequired);
        mismatches.push(SpliceMismatch {
            dimension: "norm_stage".to_string(),
            source_value: format!("{:?}", source.norm_stage),
            target_value: format!("{:?}", target.norm_stage),
            required_action: SpliceVerdict::AdapterRequired,
            reason: "mismatched normalization stage requires an explicit norm/rescale adapter"
                .to_string(),
        });
    }

    // 9. Shape rank and static dimensions check.
    if source.shape.len() != target.shape.len() {
        verdict = verdict.combine(SpliceVerdict::Unsupported);
        mismatches.push(SpliceMismatch {
            dimension: "shape.rank".to_string(),
            source_value: source.shape.len().to_string(),
            target_value: target.shape.len().to_string(),
            required_action: SpliceVerdict::Unsupported,
            reason: "tensor rank mismatch".to_string(),
        });
    } else {
        for (axis, (a, b)) in source.shape.iter().zip(target.shape.iter()).enumerate() {
            if let (DimExpr::Static(sa), DimExpr::Static(sb)) = (a, b) {
                if sa != sb {
                    verdict = verdict.combine(SpliceVerdict::AdapterRequired);
                    mismatches.push(SpliceMismatch {
                        dimension: format!("shape.axis_{axis}"),
                        source_value: sa.to_string(),
                        target_value: sb.to_string(),
                        required_action: SpliceVerdict::AdapterRequired,
                        reason: "static dimension mismatch requires explicit projection adapter"
                            .to_string(),
                    });
                }
            }
        }
    }

    // 10. Quantization spec and physical layout check.
    if source.quant_spec != target.quant_spec || source.layout_id != target.layout_id {
        verdict = verdict.combine(SpliceVerdict::AdapterRequired);
        mismatches.push(SpliceMismatch {
            dimension: "quant_layout".to_string(),
            source_value: format!("{}:{}", source.quant_spec, source.layout_id),
            target_value: format!("{}:{}", target.quant_spec, target.layout_id),
            required_action: SpliceVerdict::AdapterRequired,
            reason: "quantization or memory layout mismatch requires explicit dequantize/repack adapter"
                .to_string(),
        });
    }

    // 11. DType and device kind checks.
    if source.dtype != target.dtype {
        verdict = verdict.combine(SpliceVerdict::AdapterRequired);
        mismatches.push(SpliceMismatch {
            dimension: "dtype".to_string(),
            source_value: format!("{:?}", source.dtype),
            target_value: format!("{:?}", target.dtype),
            required_action: SpliceVerdict::AdapterRequired,
            reason: "dtype mismatch requires explicit cast adapter".to_string(),
        });
    }
    if source.device_kind != target.device_kind {
        verdict = verdict.combine(SpliceVerdict::AdapterRequired);
        mismatches.push(SpliceMismatch {
            dimension: "device_kind".to_string(),
            source_value: source.device_kind.clone(),
            target_value: target.device_kind.clone(),
            required_action: SpliceVerdict::AdapterRequired,
            reason: "cross-device boundary requires explicit transfer adapter".to_string(),
        });
    }

    let homologous = verdict == SpliceVerdict::Direct
        && same_family
        && match (&source.source_origin_digest, &target.source_origin_digest) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };

    SpliceCompatibilityReport {
        verdict,
        mismatches,
        same_family,
        homologous,
    }
}

/// Verifies strict homologous re-insertion: MUST yield [`SpliceVerdict::Direct`] with matching
/// family, origin digest (when supplied), tokenizer, norm stage, RoPE, layout, quant, and state.
pub fn verify_homologous_reinsertion(
    source: &SplicePortContract,
    target: &SplicePortContract,
) -> CoreResult<SpliceCompatibilityReport> {
    let report = evaluate_splice_compatibility(source, target);
    if report.verdict != SpliceVerdict::Direct || !report.homologous {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            "",
            Some("splice.homologous".to_string()),
            Some("verdict".to_string()),
            "DIRECT homologous re-insertion with matching origin and contract",
            format!(
                "{} (homologous={}, mismatches={})",
                report.verdict.as_str(),
                report.homologous,
                report.mismatches.len()
            ),
            "re-insert only homologous components matching every contract dimension",
        )));
    }
    Ok(report)
}

/// Verifies same-family replacement, rejecting `Unsupported` and enforcing caller opt-in for
/// any required adapter or state cold replay.
pub fn verify_same_family_replacement(
    source: &SplicePortContract,
    target: &SplicePortContract,
    allow_adapter: bool,
    allow_replay: bool,
) -> CoreResult<SpliceCompatibilityReport> {
    let report = evaluate_splice_compatibility(source, target);
    let permitted = match report.verdict {
        SpliceVerdict::Direct => true,
        SpliceVerdict::AdapterRequired => allow_adapter,
        SpliceVerdict::ReplayRequired => allow_replay,
        SpliceVerdict::AdapterAndReplayRequired => allow_adapter && allow_replay,
        SpliceVerdict::Unsupported => false,
    };
    if !report.same_family || !permitted {
        let code = if !report.same_family {
            ComposeErrorCode::FamilyUnsupported
        } else {
            ComposeErrorCode::PortSemantics
        };
        return Err(CoreError::compose(ComposeDiagnostic::new(
            code,
            "",
            Some("splice.same_family".to_string()),
            Some("verdict".to_string()),
            "permitted same-family splice verdict",
            format!(
                "{} (same_family={}, allow_adapter={allow_adapter}, allow_replay={allow_replay})",
                report.verdict.as_str(),
                report.same_family
            ),
            "insert declared adapter/replay strategy or reject incompatible splice",
        )));
    }
    Ok(report)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::canonical::sha256_hex;

    fn base_contract() -> SplicePortContract {
        SplicePortContract {
            family: Some(ComposeFamilyId::Qwen4Production),
            shape: vec![DimExpr::Static(4096)],
            dtype: Some(DType::BF16),
            layout_id: "row_major_bf16".to_string(),
            quant_spec: "Q4_K".to_string(),
            semantic_tag: Some(SemanticTag::Hidden),
            norm_stage: Some(NormStage::PostNorm),
            rope_config: Some(PosEncodingSpec::Rope {
                theta_bits: 1_000_000.0_f64.to_bits(),
                scale_bits: 1.0_f64.to_bits(),
                orig_ctx: 32_768,
                target_ctx: 1_048_576,
            }),
            residual_stream: "hc_4stream".to_string(),
            tokenizer_digest: sha256_hex(b"qwen4-tok"),
            state_protocol: "deltanet_kv:v1".to_string(),
            device_kind: "cuda".to_string(),
            source_origin_digest: Some(sha256_hex(b"qwen4-parent")),
        }
    }

    #[test]
    fn t_a3_04_pos_homologous_splice_returns_direct_and_same_family_adapter_replay_classified() {
        let src = base_contract();
        let dst = base_contract();
        let rep = verify_homologous_reinsertion(&src, &dst).unwrap();
        assert_eq!(rep.verdict, SpliceVerdict::Direct);
        assert!(rep.homologous);
        assert!(rep.same_family);
        assert!(rep.mismatches.is_empty());

        // Same-family replacement with different dtype + compatible state replay.
        let mut repl = base_contract();
        repl.source_origin_digest = Some(sha256_hex(b"qwen4-sibling"));
        repl.dtype = Some(DType::FP16);
        repl.state_protocol = "deltanet_kv:v1:repacked".to_string();
        let rep2 = evaluate_splice_compatibility(&repl, &dst);
        assert_eq!(rep2.verdict, SpliceVerdict::AdapterAndReplayRequired);
        assert!(rep2.same_family);
        assert!(!rep2.homologous);
        // Denied without explicit opt-in, accepted when both adapter & replay are explicitly opted in.
        assert!(verify_same_family_replacement(&repl, &dst, false, false).is_err());
        assert!(verify_same_family_replacement(&repl, &dst, true, false).is_err());
        assert!(verify_same_family_replacement(&repl, &dst, true, true).is_ok());
    }

    #[test]
    fn t_a3_04_neg_same_shape_mismatches_and_unknown_fields_never_direct() {
        let dst = base_contract();

        // 1. Mismatched position encoding (same shape!) -> Unsupported, NEVER Direct.
        let mut bad_pos = base_contract();
        bad_pos.rope_config = Some(PosEncodingSpec::Rope {
            theta_bits: 10_000.0_f64.to_bits(),
            scale_bits: 1.0_f64.to_bits(),
            orig_ctx: 32_768,
            target_ctx: 1_048_576,
        });
        assert_eq!(
            evaluate_splice_compatibility(&bad_pos, &dst).verdict,
            SpliceVerdict::Unsupported
        );
        assert!(verify_homologous_reinsertion(&bad_pos, &dst).is_err());

        // 2. Mismatched norm stage (same shape!) -> AdapterRequired, NEVER Direct.
        let mut bad_norm = base_contract();
        bad_norm.norm_stage = Some(NormStage::PreNorm);
        let r_norm = evaluate_splice_compatibility(&bad_norm, &dst);
        assert_eq!(r_norm.verdict, SpliceVerdict::AdapterRequired);
        assert_ne!(r_norm.verdict, SpliceVerdict::Direct);
        assert!(verify_homologous_reinsertion(&bad_norm, &dst).is_err());

        // 3. Mismatched semantic tag (same shape!) -> Unsupported.
        let mut bad_tag = base_contract();
        bad_tag.semantic_tag = Some(SemanticTag::ResidualStream);
        assert_eq!(
            evaluate_splice_compatibility(&bad_tag, &dst).verdict,
            SpliceVerdict::Unsupported
        );

        // 4. Mismatched tokenizer digest (same shape!) -> Unsupported.
        let mut bad_tok = base_contract();
        bad_tok.tokenizer_digest = sha256_hex(b"other-tok");
        assert_eq!(
            evaluate_splice_compatibility(&bad_tok, &dst).verdict,
            SpliceVerdict::Unsupported
        );

        // 5. Mismatched quantization layout (same shape!) -> AdapterRequired, NEVER Direct.
        let mut bad_quant = base_contract();
        bad_quant.quant_spec = "NF4".to_string();
        bad_quant.layout_id = "nf4_block64".to_string();
        assert_eq!(
            evaluate_splice_compatibility(&bad_quant, &dst).verdict,
            SpliceVerdict::AdapterRequired
        );
        assert!(verify_homologous_reinsertion(&bad_quant, &dst).is_err());

        // 6. Mismatched state protocol family (same shape!) -> Unsupported.
        let mut bad_state = base_contract();
        bad_state.state_protocol = "full_kv:v1".to_string();
        assert_eq!(
            evaluate_splice_compatibility(&bad_state, &dst).verdict,
            SpliceVerdict::Unsupported
        );

        // 7. Unknown/empty fields ALWAYS fail closed as Unsupported!
        let mut unknown_quant = base_contract();
        unknown_quant.quant_spec.clear();
        assert_eq!(
            evaluate_splice_compatibility(&unknown_quant, &dst).verdict,
            SpliceVerdict::Unsupported
        );
        let mut unknown_tok = base_contract();
        unknown_tok.tokenizer_digest.clear();
        assert_eq!(
            evaluate_splice_compatibility(&unknown_tok, &dst).verdict,
            SpliceVerdict::Unsupported
        );
        let mut unknown_rope = base_contract();
        unknown_rope.rope_config = None;
        assert_eq!(
            evaluate_splice_compatibility(&unknown_rope, &dst).verdict,
            SpliceVerdict::Unsupported
        );

        // 8. Cross-family splice -> Unsupported on same-family path.
        let mut cross_fam = base_contract();
        cross_fam.family = Some(ComposeFamilyId::DenseHf);
        assert_eq!(
            evaluate_splice_compatibility(&cross_fam, &dst).verdict,
            SpliceVerdict::Unsupported
        );
        assert_eq!(
            verify_same_family_replacement(&cross_fam, &dst, true, true)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::FamilyUnsupported)
        );
    }
}
