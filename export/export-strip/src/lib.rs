//! `tensvode-export-strip` — Read-only stripping of training-only optimizer moments, RNG states,
//! gradient accumulators, EMA shadows, and QAT observers without mutating the source checkpoint.

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug, PartialEq)]
pub struct StrippedTensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub data_f32: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripAuditReport {
    pub kept_inference_tensors: usize,
    pub stripped_training_tensors: usize,
    pub kept_bytes: usize,
    pub stripped_bytes: usize,
}

#[must_use]
pub fn is_training_only_tensor_name(name: &str) -> bool {
    const PREFIXES: [&str; 7] = [
        "optim.",
        "rng.",
        "grad.",
        "ema_shadow.",
        "qat_observer.",
        "loss_scaler.",
        "master_fp32_shadow.",
    ];
    PREFIXES.iter().any(|p| name.starts_with(p))
        || name.ends_with(".exp_avg")
        || name.ends_with(".exp_avg_sq")
}

/// Filters out any training-only tensors (`optim.*`, `rng.*`, `grad.*`, `ema_shadow.*`, `qat_observer.*`)
/// and clones clean sorted inference weights without mutating `named_tensors`.
#[must_use]
pub fn strip_training_only_tensors(
    named_tensors: &[(String, Vec<usize>, Vec<f32>)],
) -> Vec<StrippedTensorEntry> {
    let mut clean: Vec<StrippedTensorEntry> = named_tensors
        .iter()
        .filter(|(name, _, _)| !is_training_only_tensor_name(name))
        .map(|(name, shape, data)| StrippedTensorEntry {
            name: name.clone(),
            shape: shape.clone(),
            data_f32: data.clone(),
        })
        .collect();
    clean.sort_by(|a, b| a.name.cmp(&b.name));
    clean
}

/// Audited read-only strip verifying non-empty inference survival, exact shape match, and 100% finiteness.
pub fn strip_and_audit_readonly(
    named_tensors: &[(String, Vec<usize>, Vec<f32>)],
) -> CoreResult<(Vec<StrippedTensorEntry>, StripAuditReport)> {
    let mut kept = Vec::new();
    let mut stripped_count = 0_usize;
    let mut kept_bytes = 0_usize;
    let mut stripped_bytes = 0_usize;

    for (name, shape, data) in named_tensors {
        let bytes = data.len() * 4;
        if is_training_only_tensor_name(name) {
            stripped_count += 1;
            stripped_bytes += bytes;
            continue;
        }
        let expected: usize = shape.iter().copied().product();
        if expected != data.len() {
            return Err(CoreError::InvalidLayout(
                "inference tensor shape product mismatch during export strip",
            ));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite inference weight rejected during export strip",
            ));
        }
        kept_bytes += bytes;
        kept.push(StrippedTensorEntry {
            name: name.clone(),
            shape: shape.clone(),
            data_f32: data.clone(),
        });
    }

    if kept.is_empty() {
        return Err(CoreError::Config(
            "no surviving inference tensors remained after stripping training state",
        ));
    }
    kept.sort_by(|a, b| a.name.cmp(&b.name));

    Ok((
        kept.clone(),
        StripAuditReport {
            kept_inference_tensors: kept.len(),
            stripped_training_tensors: stripped_count,
            kept_bytes,
            stripped_bytes,
        },
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn strips_all_training_metadata_readonly_without_mutating_source_slice() {
        let src = vec![
            ("blk.0.norm".to_string(), vec![2], vec![1.0_f32, 1.0]),
            (
                "optim.blk.0.norm.exp_avg".to_string(),
                vec![2],
                vec![0.1, -0.1],
            ),
            ("qat_observer.blk.0.scale".to_string(), vec![1], vec![0.05]),
            (
                "emb.weight".to_string(),
                vec![2, 2],
                vec![0.2, 0.3, 0.4, 0.5],
            ),
        ];
        let snapshot = src.clone();
        let (clean, audit) = strip_and_audit_readonly(&src).unwrap();
        assert_eq!(src, snapshot);
        assert_eq!(audit.kept_inference_tensors, 2);
        assert_eq!(audit.stripped_training_tensors, 2);
        assert_eq!(clean[0].name, "blk.0.norm");
        assert_eq!(clean[1].name, "emb.weight");
    }
}
