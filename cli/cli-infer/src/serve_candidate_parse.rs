//! Strict fail-closed candidate parser for `/v1/decisions` and `/v1/forecasts`.
//!
//! Enforces `(action_id, semantic_vector)` pair integrity: rejects non-array fields, malformed
//! rows, non-finite elements, dimension mismatches, empty/duplicate IDs, and mismatched
//! label/embedding counts instead of silently dropping or truncating inputs.

use serde_json::Value;
use std::collections::BTreeSet;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{CandidateBinding, validate_candidate_bindings};

/// Parsed candidate payload from a decision or forecast HTTP request.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ParsedDecisionCandidates {
    /// Strict `(action_id, semantic_vector, expected_cost)` bindings (no label-hash fallback).
    Bound(Vec<CandidateBinding>),
    /// Legacy string-only candidate labels (unique, non-empty).
    LabelsOnly(Vec<String>),
}

/// Strictly parses `candidate_embeddings` when present in a JSON object.
/// Fails closed on non-array values, non-array rows, non-numeric or non-finite entries,
/// empty rows, or inconsistent row dimensions.
pub(crate) fn parse_strict_candidate_embeddings(root: &Value) -> CoreResult<Option<Vec<Vec<f32>>>> {
    let Some(val) = root.get("candidate_embeddings") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let arr = val.as_array().ok_or(CoreError::InvalidLayout(
        "`candidate_embeddings` must be an array of numeric vectors",
    ))?;
    if arr.is_empty() {
        return Err(CoreError::InvalidLayout(
            "`candidate_embeddings` must not be empty when provided",
        ));
    }
    let mut rows = Vec::with_capacity(arr.len());
    let mut expected_dim: Option<usize> = None;
    for row_val in arr {
        let row_arr = row_val.as_array().ok_or(CoreError::InvalidLayout(
            "each entry in `candidate_embeddings` must be a numeric array",
        ))?;
        if row_arr.is_empty() {
            return Err(CoreError::InvalidLayout(
                "candidate embedding vector must not be empty",
            ));
        }
        if let Some(dim) = expected_dim {
            if row_arr.len() != dim {
                return Err(CoreError::InvalidLayout(
                    "all rows in `candidate_embeddings` must have identical dimension",
                ));
            }
        } else {
            expected_dim = Some(row_arr.len());
        }
        let mut vec = Vec::with_capacity(row_arr.len());
        for elem in row_arr {
            let num = elem.as_f64().ok_or(CoreError::InvalidLayout(
                "each element in `candidate_embeddings` must be a finite JSON number",
            ))?;
            let f = num as f32;
            if !num.is_finite() || !f.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite value in `candidate_embeddings`",
                ));
            }
            vec.push(f);
        }
        rows.push(vec);
    }
    Ok(Some(rows))
}

/// Strictly parses candidate objects `[{ "id": "...", "embedding": [...], "expected_cost": ... }]`
/// OR paired `(candidates/options, candidate_embeddings)` OR string-only `candidates/options`.
pub(crate) fn parse_strict_decision_candidates(
    root: &Value,
    expected_action_dim: Option<usize>,
) -> CoreResult<ParsedDecisionCandidates> {
    // Form 1: `candidates` is an array of structured candidate objects `{ id, embedding, expected_cost? }`.
    if let Some(arr) = root.get("candidates").and_then(Value::as_array) {
        if arr.iter().any(Value::is_object) {
            if arr.is_empty() {
                return Err(CoreError::InvalidLayout("`candidates` must not be empty"));
            }
            if root
                .get("candidate_embeddings")
                .is_some_and(|v| !v.is_null())
            {
                return Err(CoreError::InvalidLayout(
                    "do not pass both object `candidates` and top-level `candidate_embeddings`",
                ));
            }
            let mut bindings = Vec::with_capacity(arr.len());
            for item in arr {
                let obj = item.as_object().ok_or(CoreError::InvalidLayout(
                    "mixed object and non-object entries in `candidates` are rejected",
                ))?;
                let id = obj
                    .get("id")
                    .or_else(|| obj.get("action_id"))
                    .and_then(Value::as_str)
                    .ok_or(CoreError::InvalidLayout(
                        "candidate object requires string `id`",
                    ))?;
                let emb_arr = obj
                    .get("embedding")
                    .or_else(|| obj.get("semantic_vector"))
                    .and_then(Value::as_array)
                    .ok_or(CoreError::InvalidLayout(
                        "candidate object requires numeric array `embedding`",
                    ))?;
                let mut emb = Vec::with_capacity(emb_arr.len());
                for elem in emb_arr {
                    let n = elem.as_f64().ok_or(CoreError::InvalidLayout(
                        "candidate `embedding` must contain only finite JSON numbers",
                    ))?;
                    let f = n as f32;
                    if !n.is_finite() || !f.is_finite() {
                        return Err(CoreError::NumericalFault(
                            "non-finite value in candidate `embedding`",
                        ));
                    }
                    emb.push(f);
                }
                let expected_cost = match obj
                    .get("expected_cost")
                    .or_else(|| obj.get("cost_estimate_ms"))
                {
                    None | Some(Value::Null) => 0.0_f32,
                    Some(v) => {
                        let c = v.as_f64().ok_or(CoreError::InvalidLayout(
                            "candidate `expected_cost` must be a finite number >= 0",
                        ))?;
                        let cf = c as f32;
                        if !c.is_finite() || !cf.is_finite() || cf < 0.0 {
                            return Err(CoreError::NumericalFault(
                                "candidate `expected_cost` must be finite and >= 0",
                            ));
                        }
                        cf
                    }
                };
                let mut b = CandidateBinding::try_new(id, emb, expected_cost)?;
                if let Some(desc) = obj
                    .get("meaning")
                    .or_else(|| obj.get("description"))
                    .and_then(Value::as_str)
                {
                    b.description = Some(desc.to_string());
                }
                bindings.push(b);
            }
            let dim = expected_action_dim.unwrap_or(bindings[0].semantic_vector.len());
            validate_candidate_bindings(&bindings, dim)?;
            return Ok(ParsedDecisionCandidates::Bound(bindings));
        }
    }

    // Form 2 / Form 3: string labels (`candidates` or `options`) and/or `candidate_embeddings`.
    let labels = parse_strict_string_labels(root)?;
    let embeddings = parse_strict_candidate_embeddings(root)?;

    match (labels, embeddings) {
        (None, None) => Err(CoreError::InvalidLayout(
            "requires non-empty `candidates`, `options`, or `candidate_embeddings`",
        )),
        (Some(lbls), None) => Ok(ParsedDecisionCandidates::LabelsOnly(lbls)),
        (None, Some(embs)) => {
            let dim = expected_action_dim.unwrap_or(embs[0].len());
            let bindings: CoreResult<Vec<CandidateBinding>> = embs
                .into_iter()
                .enumerate()
                .map(|(i, v)| CandidateBinding::try_new(format!("cand_{i}"), v, 0.0))
                .collect();
            let bindings = bindings?;
            validate_candidate_bindings(&bindings, dim)?;
            Ok(ParsedDecisionCandidates::Bound(bindings))
        }
        (Some(lbls), Some(embs)) => {
            if lbls.len() != embs.len() {
                return Err(CoreError::InvalidLayout(
                    "length mismatch between candidate labels and `candidate_embeddings`",
                ));
            }
            let dim = expected_action_dim.unwrap_or(embs[0].len());
            let bindings: CoreResult<Vec<CandidateBinding>> = lbls
                .into_iter()
                .zip(embs)
                .map(|(id, v)| CandidateBinding::try_new(id, v, 0.0))
                .collect();
            let bindings = bindings?;
            validate_candidate_bindings(&bindings, dim)?;
            Ok(ParsedDecisionCandidates::Bound(bindings))
        }
    }
}

fn parse_strict_string_labels(root: &Value) -> CoreResult<Option<Vec<String>>> {
    let field = root
        .get("candidates")
        .filter(|v| !v.is_null())
        .or_else(|| root.get("options").filter(|v| !v.is_null()));
    let Some(val) = field else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or(CoreError::InvalidLayout(
        "`candidates`/`options` must be a non-empty array",
    ))?;
    if arr.is_empty() {
        return Err(CoreError::InvalidLayout(
            "`candidates`/`options` must not be empty",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = BTreeSet::new();
    for item in arr {
        let s = item.as_str().ok_or(CoreError::InvalidLayout(
            "`candidates`/`options` must contain only non-empty strings",
        ))?;
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(CoreError::InvalidLayout(
                "`candidates`/`options` entries must not be blank",
            ));
        }
        if !seen.insert(trimmed.to_string()) {
            return Err(CoreError::InvalidLayout(
                "duplicate candidate ID in `candidates`/`options`",
            ));
        }
        out.push(s.to_string());
    }
    Ok(Some(out))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_malformed_embedding_row_and_duplicate_ids_fail_closed() {
        let bad_row = json!({
            "candidate_embeddings": [[1.0, 0.0], "not-a-row", [0.0, 1.0]]
        });
        assert!(parse_strict_decision_candidates(&bad_row, Some(2)).is_err());

        let bad_elem = json!({
            "candidate_embeddings": [[1.0, "NaN"], [0.0, 1.0]]
        });
        assert!(parse_strict_decision_candidates(&bad_elem, Some(2)).is_err());

        let dim_mismatch = json!({
            "candidate_embeddings": [[1.0, 0.0], [0.0, 1.0, 2.0]]
        });
        assert!(parse_strict_decision_candidates(&dim_mismatch, Some(2)).is_err());

        let dup_id = json!({
            "candidates": [
                {"id": "read", "embedding": [1.0, 0.0]},
                {"id": "read", "embedding": [0.0, 1.0]}
            ]
        });
        assert!(parse_strict_decision_candidates(&dup_id, Some(2)).is_err());

        let count_mismatch = json!({
            "candidates": ["a", "b"],
            "candidate_embeddings": [[1.0, 0.0]]
        });
        assert!(parse_strict_decision_candidates(&count_mismatch, Some(2)).is_err());
    }

    #[test]
    fn parses_strict_object_and_paired_bindings() {
        let obj = json!({
            "candidates": [
                {"id": "inspect", "embedding": [1.0, 0.0], "expected_cost": 4.0},
                {"id": "test", "embedding": [0.0, 1.0], "expected_cost": 120.0}
            ]
        });
        let ParsedDecisionCandidates::Bound(bindings) =
            parse_strict_decision_candidates(&obj, Some(2)).unwrap()
        else {
            panic!("expected Bound");
        };
        assert_eq!(bindings.len(), 2);
        assert_eq!(bindings[0].action_id, "inspect");
        assert_eq!(bindings[1].expected_cost, 120.0);
    }
}
