// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! Backend resolution, §7.5 family/capability support matrix, and observer site checks
//! for the deterministic 9-stage composition compiler.

use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_ir::{
    BackendSelection, BackendTarget, ComposeFamilyId, GraphSpec, MissingPolicy, ObserverSpec,
    PatchOp,
};

pub(crate) fn resolve_backend(
    selection: BackendSelection,
    available: &[String],
    graph_digest: &str,
) -> CoreResult<(String, bool)> {
    let has_prefix = |pfx: &str| available.iter().any(|b| b == pfx || b.starts_with(pfx));
    match selection.target {
        BackendTarget::Auto => {
            if let Some(b) = available.iter().find(|b| b.starts_with("metal")) {
                Ok((b.clone(), false))
            } else if let Some(b) = available.iter().find(|b| b.starts_with("cuda")) {
                Ok((b.clone(), false))
            } else {
                Ok(("cpu".to_string(), false))
            }
        }
        BackendTarget::Cpu => {
            if has_prefix("cpu") {
                Ok(("cpu".to_string(), false))
            } else {
                Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendFallback,
                    graph_digest,
                    None,
                    Some("backend".to_string()),
                    "cpu",
                    format!("{available:?}"),
                    "enable cpu backend feature",
                )))
            }
        }
        BackendTarget::Metal => {
            if let Some(b) = available.iter().find(|b| b.starts_with("metal")) {
                Ok((b.clone(), false))
            } else if selection.allow_fallback && has_prefix("cpu") {
                Ok(("cpu".to_string(), true))
            } else {
                Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendFallback,
                    graph_digest,
                    None,
                    Some("backend".to_string()),
                    "metal",
                    format!("{available:?}"),
                    "run on Apple Silicon with `--features metal` or explicitly set allow_fallback=true",
                )))
            }
        }
        BackendTarget::Cuda { tp } => {
            if tp == 0 {
                return Err(CoreError::Config("zero tensor parallel width"));
            }
            let want = if tp > 1 {
                format!("cuda-tp{tp}")
            } else {
                "cuda".to_string()
            };
            if let Some(b) = available.iter().find(|b| {
                let mut parts = b.split('-');
                if parts.next() != Some("cuda") {
                    return false;
                }
                let mut explicit = None;
                for part in parts {
                    if let Some(n) = part.strip_prefix("tp") {
                        if explicit.is_some() {
                            return false;
                        }
                        let Ok(width) = n.parse::<u16>() else {
                            return false;
                        };
                        explicit = Some(width);
                    } else if !part
                        .strip_prefix("sm")
                        .is_some_and(|n| n.parse::<u16>().is_ok())
                    {
                        return false;
                    }
                }
                explicit.unwrap_or(1) == tp
            }) {
                Ok((b.clone(), false))
            } else if selection.allow_fallback && has_prefix("cpu") {
                Ok(("cpu".to_string(), true))
            } else {
                Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendFallback,
                    graph_digest,
                    None,
                    Some("backend".to_string()),
                    want,
                    format!("{available:?}"),
                    "provision NVIDIA GPU with `--features cuda` or set allow_fallback=true",
                )))
            }
        }
    }
}

pub(crate) fn enforce_family_capability(
    family: &ComposeFamilyId,
    op: &PatchOp,
    graph_digest: &str,
) -> CoreResult<()> {
    match family {
        ComposeFamilyId::DenseGgufDirect
        | ComposeFamilyId::DeepSeekMla
        | ComposeFamilyId::ModernBert
        | ComposeFamilyId::Generic(_)
        | ComposeFamilyId::ExternalOpaque(_) => {
            let code = match op {
                PatchOp::SetLoopPasses { .. } => ComposeErrorCode::DepthUnsupported,
                _ => ComposeErrorCode::FamilyUnsupported,
            };
            Err(CoreError::compose(ComposeDiagnostic::new(
                code,
                graph_digest,
                None,
                Some("family".to_string()),
                "composition-enabled family",
                family.as_str(),
                "this family supports `inspect` only in v0.3",
            )))
        }
        ComposeFamilyId::DenseHf => match op {
            PatchOp::SetLoopPasses { .. } => Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                None,
                Some("SetLoopPasses".to_string()),
                "looped family (Inkling2VarLoop or MicroSecHybrid Repeat)",
                family.as_str(),
                "dense HF models do not support variable loop depth",
            ))),
            _ => Ok(()),
        },
        ComposeFamilyId::Inkling2Fixed => match op {
            PatchOp::ReplaceNode { .. } | PatchOp::InsertStatelessBypass { .. } => {
                Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendCap,
                    graph_digest,
                    None,
                    Some("replace_or_bypass".to_string()),
                    "MicroSecHybrid, DenseHf, or Qwen4Reference",
                    family.as_str(),
                    "native fused Inkling2 GGUF supports taps, read-only heads, and declared-site writeback only",
                )))
            }
            PatchOp::SetLoopPasses { .. } => Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                None,
                Some("SetLoopPasses".to_string()),
                "inkling2_varloop (loop.varying=true)",
                family.as_str(),
                "fixed-depth Inkling2 rejects changing loop pass count",
            ))),
            _ => Ok(()),
        },
        ComposeFamilyId::Inkling2VarLoop => match op {
            PatchOp::ReplaceNode { .. } | PatchOp::InsertStatelessBypass { .. } => {
                Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendCap,
                    graph_digest,
                    None,
                    Some("replace_or_bypass".to_string()),
                    "MicroSecHybrid, DenseHf, or Qwen4Reference",
                    family.as_str(),
                    "native fused Inkling2 VarLoop supports taps, read-only heads, writeback, and session depth lock",
                )))
            }
            _ => Ok(()),
        },
        ComposeFamilyId::Qwen4Production => match op {
            PatchOp::ReplaceNode { .. }
            | PatchOp::InsertStatelessBypass { .. }
            | PatchOp::InsertZeroInitGatedWriteback { .. } => {
                Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendCap,
                    graph_digest,
                    None,
                    Some("qwen4_production_edit".to_string()),
                    "epilogue.post_mix_norm tap, read-only head, or frozen source bridge",
                    family.as_str(),
                    "Qwen4ExpGgufEngine supports controlled native observation and read-only heads only",
                )))
            }
            PatchOp::SetLoopPasses { .. } => Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                None,
                Some("SetLoopPasses".to_string()),
                "looped family",
                family.as_str(),
                "Qwen4 production does not have a Repeat loop region",
            ))),
            _ => Ok(()),
        },
        ComposeFamilyId::Qwen4Reference => match op {
            PatchOp::InsertZeroInitGatedWriteback { .. } | PatchOp::AttachCrossBridge { .. } => {
                Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::FamilyUnsupported,
                    graph_digest,
                    None,
                    Some("qwen4_reference_edit".to_string()),
                    "inspect, identity, taps, read-only head, or FFN replace/bypass",
                    family.as_str(),
                    "Qwen4 reference model does not support writeback or cross-model bridge",
                )))
            }
            PatchOp::SetLoopPasses { .. } => Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                None,
                Some("SetLoopPasses".to_string()),
                "looped family",
                family.as_str(),
                "Qwen4 reference does not have a Repeat loop region",
            ))),
            _ => Ok(()),
        },
        ComposeFamilyId::DeepSeekV41Flash | ComposeFamilyId::JamWorldPredictor => match op {
            PatchOp::SetLoopPasses { .. } => Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                None,
                Some("SetLoopPasses".to_string()),
                "looped family",
                family.as_str(),
                "model family does not have a Repeat loop region",
            ))),
            _ => Ok(()),
        },
        ComposeFamilyId::MicroSecHybrid => Ok(()),
    }
}

pub(crate) fn enforce_backend_matrix(
    spec: &GraphSpec,
    effective_backend: &str,
    requested_target: BackendTarget,
    graph_digest: &str,
) -> CoreResult<()> {
    let is_multi_gpu_tp = matches!(requested_target, BackendTarget::Cuda { tp } if tp > 1)
        || effective_backend.contains("tp2")
        || effective_backend.contains("tp4")
        || effective_backend.contains("tp8");

    if is_multi_gpu_tp
        && matches!(
            spec.family,
            ComposeFamilyId::Inkling2Fixed
                | ComposeFamilyId::Inkling2VarLoop
                | ComposeFamilyId::Qwen4Production
        )
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            graph_digest,
            None,
            Some("multi_gpu_tp".to_string()),
            "single-GPU CUDA/Metal or CPU for Inkling2/Qwen4",
            format!("{} on {effective_backend}", spec.family.as_str()),
            "multi-GPU TP inference in v0.3 supports dense GQA Transformers only (F21)",
        )));
    }

    let is_gpu = effective_backend.starts_with("metal") || effective_backend.starts_with("cuda");
    if is_gpu
        && matches!(
            spec.family,
            ComposeFamilyId::MicroSecHybrid | ComposeFamilyId::DenseHf
        )
        && !spec.observers.is_empty()
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            graph_digest,
            None,
            Some("observers".to_string()),
            "cpu reference graph executor for internal observation on MicroSecHybrid/DenseHf",
            format!("{} observers on {effective_backend}", spec.observers.len()),
            "GPU resident dense HF exposes logits natively; run internal observers on CPU",
        )));
    }
    Ok(())
}

pub(crate) fn validate_observer_site(
    spec: &GraphSpec,
    obs: &ObserverSpec,
    graph_digest: &str,
) -> CoreResult<()> {
    let valid_inkling_sites = [
        "prelude.out",
        "loop.pass_end",
        "loop.msg",
        "epilogue.post_mix_norm",
    ];
    let valid_qwen4_sites = ["epilogue.post_mix_norm", "epilogue.hc_streams_raw"];

    let matched = match spec.family {
        ComposeFamilyId::Inkling2Fixed | ComposeFamilyId::Inkling2VarLoop => {
            valid_inkling_sites.contains(&obs.site_selector.as_str())
                || value_exists_in_graph(spec, &obs.site_selector)
        }
        ComposeFamilyId::Qwen4Production => {
            valid_qwen4_sites.contains(&obs.site_selector.as_str())
                || value_exists_in_graph(spec, &obs.site_selector)
        }
        _ => {
            obs.site_selector == "epilogue.post_mix_norm"
                || obs.site_selector.starts_with("layer.")
                || value_exists_in_graph(spec, &obs.site_selector)
        }
    };

    if !matched && obs.on_missing == MissingPolicy::Error {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            graph_digest,
            Some(obs.id.clone()),
            Some(obs.site_selector.clone()),
            "declared stable observation site or graph value",
            &obs.site_selector,
            "use one of the family's declared observation sites from `tv compose inspect`",
        )));
    }
    Ok(())
}

pub(crate) fn value_exists_in_graph(spec: &GraphSpec, value_name: &str) -> bool {
    if spec.inputs.contains_key(value_name) || spec.outputs.contains_key(value_name) {
        return true;
    }
    if value_name == "epilogue.post_mix_norm"
        || value_name == "prelude.out"
        || value_name == "loop.pass_end"
        || value_name == "loop.msg"
    {
        return true;
    }
    spec.nodes
        .iter()
        .any(|n| n.stable_id == value_name || n.outputs.iter().any(|o| o == value_name))
}

pub(crate) fn dtype_byte_width(dt: DType) -> usize {
    match dt {
        DType::FP32 | DType::INT32 => 4,
        DType::FP16 | DType::BF16 => 2,
        DType::FP8E4M3 | DType::FP8E5M2 | DType::FP8E8M0 | DType::INT8 => 1,
    }
}

#[cfg(test)]
mod tp_tests {
    use super::*;
    #[test]
    fn exact_width() {
        let ok = |tp, name: &str| {
            resolve_backend(
                BackendSelection {
                    target: BackendTarget::Cuda { tp },
                    allow_fallback: false,
                },
                &[name.to_owned()],
                "probe",
            )
            .is_ok()
        };
        assert!(ok(2, "cuda-sm86-tp2"));
        assert!(ok(1, "cuda"));
        assert!(!ok(1, "cuda-tp2"));
        assert!(!ok(0, "cuda"));
        assert!(!ok(2, "cuda-tp20"));
        assert!(!ok(2, "cuda-tp2-tp20"));
    }
}
