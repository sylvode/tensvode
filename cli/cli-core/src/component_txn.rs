//! Transactional `tv compose apply` and `tv compose undo` CLI execution with full lossless
//! `GraphSpec` & `InverseEditBatch` JSON codecs (`TV-14`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc, parse_manifest_doc};
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_engine_builder::{ArtifactReadiness, inspect_model_path};
use tensvode_engine_plan::{
    InverseEditBatch, TransactionalEditBatch, TransactionalEditOp, TransactionalGraphEditor,
    verify_graph,
};
use tensvode_engine_sdk::{DiyActionEngine, DiyActionKind, DiyActionRequest};
use tensvode_model_ir::{
    BackendTarget, ComposeFamilyId, EnvSnapshot, GraphSpec, MissingPolicy, ObserverSpec,
    RegionKind, RegionSpec, RollbackStrategy, StateKind, StateSpec, TokenSelector,
    WeightProvenance, sha256_hex,
};

use crate::component_cli::{flag_val, inspect_for_diy, write_json_file};
use crate::component_safety::{OutputAliasGuard, StagedDirGuard};

/// `tv compose apply --input <path> --edits <path> --out <dir>`
pub fn run_compose_apply(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input").ok_or(CoreError::Config(
        "tv compose apply requires --input <path>",
    ))?;
    let edits_path = flag_val(args, "--edits").ok_or(CoreError::Config(
        "tv compose apply requires --edits <path>",
    ))?;
    let out_dir = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv compose apply requires --out <dir>"))?;
    let out_p = Path::new(out_dir);

    // TV-01: Guard output directory against input/edits aliases and non-empty target directories.
    let mut alias_guard = OutputAliasGuard::new();
    alias_guard.add_input_path(Path::new(input))?;
    alias_guard.add_input_path(Path::new(edits_path))?;
    alias_guard.guard_output_dir(
        out_p,
        &[
            "edited_graph.json".to_string(),
            "inverse.json".to_string(),
            "apply_receipt.json".to_string(),
        ],
    )?;

    let edits_raw = fs::read_to_string(edits_path)
        .map_err(|e| CoreError::IoError(format!("read edits {edits_path}: {e}")))?;
    let edits_doc = parse_manifest_doc(&edits_raw)?;
    let op_id = edits_doc
        .get("operation_id")
        .and_then(DocValue::as_str)
        .unwrap_or("cli-apply-1")
        .to_string();

    let env = EnvSnapshot::capture_from_process();
    let (idx, base_graph) = inspect_model_path(input, &env)?;
    let verified = verify_graph(&base_graph)?;
    let pre_digest = verified.semantic_digest().to_string();

    let (readiness, parent_digest, parent_bytes, missing) = inspect_for_diy(input)?;
    let edit_ops_desc = collect_edit_descriptions(&edits_doc)?;
    let req = DiyActionRequest {
        request_id: format!("cli-apply-{op_id}"),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: input.to_string(),
        parent_digest,
        readiness,
        unbound_ops: Vec::new(),
        missing_artifacts: missing,
        parent_bytes,
        device_target: BackendTarget::Cpu,
        data_domain: "dev".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::ApplyEdits {
            edit_ops: edit_ops_desc,
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    let ops = parse_edit_ops_from_doc(&edits_doc)?;
    let batch = TransactionalEditBatch {
        operation_id: op_id.clone(),
        expected_parent_digest: pre_digest.clone(),
        ops,
    };
    let mut editor = TransactionalGraphEditor::new(verified);
    let receipt = editor.apply_batch(&batch)?;
    let post_digest = receipt.new_digest.clone();

    let stage = StagedDirGuard::create_sibling(out_p)?;
    let edited_graph_json = editor
        .current_graph()
        .spec()
        .to_canonical_doc()
        .to_canonical_json();
    write_json_file(&stage.path().join("edited_graph.json"), &edited_graph_json)?;

    let mut inv_doc = BTreeMap::new();
    inv_doc.insert("base_model".to_string(), DocValue::Str(input.to_string()));
    inv_doc.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(idx.content_sha256),
    );
    inv_doc.insert(
        "edits_raw_sha256".to_string(),
        DocValue::Str(sha256_hex(edits_raw.as_bytes())),
    );
    inv_doc.insert(
        "inverse_digest".to_string(),
        DocValue::Str(receipt.inverse.inverse_digest.clone()),
    );
    inv_doc.insert(
        "operation_id".to_string(),
        DocValue::Str(receipt.inverse.original_operation_id.clone()),
    );
    inv_doc.insert(
        "parent_digest_before".to_string(),
        DocValue::Str(receipt.inverse.parent_digest_before.clone()),
    );
    inv_doc.insert(
        "result_digest_after".to_string(),
        DocValue::Str(receipt.inverse.result_digest_after.clone()),
    );
    inv_doc.insert(
        "schema".to_string(),
        DocValue::Str("tv-compose-inverse/v1".to_string()),
    );
    inv_doc.insert(
        "undo_operation_id".to_string(),
        DocValue::Str(receipt.inverse.undo_batch.operation_id.clone()),
    );
    inv_doc.insert(
        "undo_ops".to_string(),
        DocValue::Array(
            receipt
                .inverse
                .undo_batch
                .ops
                .iter()
                .map(serialize_undo_op)
                .collect(),
        ),
    );
    let inv_json = DocValue::Table(inv_doc).to_canonical_json();
    let inv_sha = sha256_hex(inv_json.as_bytes());
    write_json_file(&stage.path().join("inverse.json"), &inv_json)?;

    let mut rep = BTreeMap::new();
    rep.insert(
        "action_plan_digest".to_string(),
        DocValue::Str(plan.semantic_digest),
    );
    rep.insert(
        "inverse_digest".to_string(),
        DocValue::Str(receipt.inverse.inverse_digest),
    );
    rep.insert("inverse_sha256".to_string(), DocValue::Str(inv_sha));
    rep.insert("new_digest".to_string(), DocValue::Str(post_digest));
    rep.insert("operation_id".to_string(), DocValue::Str(op_id));
    rep.insert("parent_digest".to_string(), DocValue::Str(pre_digest));
    rep.insert("status".to_string(), DocValue::Str("applied".to_string()));
    let rep_json = DocValue::Table(rep).to_canonical_json();
    write_json_file(&stage.path().join("apply_receipt.json"), &rep_json)?;
    stage.publish_atomic(out_p)?;
    Ok(rep_json)
}

/// `tv compose undo --input <dir> --inverse <path> --out <dir>`
///
/// Deserializes the REAL `edited_graph.json` and `InverseEditBatch`, verifies inverse integrity
/// and edited-graph digest binding via [`TransactionalGraphEditor::undo_edited_graph`] /
/// [`TransactionalGraphEditor::undo_edited_graph_json`], and rejects empty `{}` or corrupted
/// `edited_graph.json` without writing output (`TV-14`).
pub fn run_compose_undo(args: &[String]) -> CoreResult<String> {
    let input_dir = flag_val(args, "--input")
        .ok_or(CoreError::Config("tv compose undo requires --input <dir>"))?;
    let inverse_path = flag_val(args, "--inverse").ok_or(CoreError::Config(
        "tv compose undo requires --inverse <path>",
    ))?;
    let out_dir =
        flag_val(args, "--out").ok_or(CoreError::Config("tv compose undo requires --out <dir>"))?;
    let out_p = Path::new(out_dir);

    // TV-01: Guard output directory against input/inverse aliases and non-empty target directories.
    let mut alias_guard = OutputAliasGuard::new();
    alias_guard.add_input_path(Path::new(input_dir))?;
    alias_guard.add_input_path(Path::new(inverse_path))?;
    alias_guard.guard_output_dir(
        out_p,
        &[
            "restored_graph.json".to_string(),
            "undo_receipt.json".to_string(),
        ],
    )?;

    let inv_raw = fs::read_to_string(inverse_path)
        .map_err(|e| CoreError::IoError(format!("read inverse {inverse_path}: {e}")))?;
    let inv_sha = sha256_hex(inv_raw.as_bytes());
    let inv_doc = parse_json_doc(&inv_raw)?;

    let inverse = parse_inverse_batch_from_doc(&inv_doc)?;
    inverse.verify_integrity()?;

    let expected_before = inverse.parent_digest_before.clone();
    let expected_after = inverse.result_digest_after.clone();

    let apply_receipt_path = Path::new(input_dir).join("apply_receipt.json");
    let apply_receipt_doc =
        parse_json_doc(&fs::read_to_string(&apply_receipt_path).map_err(|e| {
            CoreError::IoError(format!("read {}: {e}", apply_receipt_path.display()))
        })?)?;
    let observed_after = apply_receipt_doc
        .get("new_digest")
        .and_then(DocValue::as_str)
        .unwrap_or("");
    if observed_after != expected_after {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::StaleSnapshot,
            &expected_after,
            Some("compose.undo".to_string()),
            Some("result_digest_after".to_string()),
            &expected_after,
            observed_after,
            "inverse.json does not match edited directory digest",
        )));
    }

    let req = DiyActionRequest {
        request_id: "cli-compose-undo".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: input_dir.to_string(),
        parent_digest: expected_after.clone(),
        readiness: ArtifactReadiness::Executable,
        unbound_ops: Vec::new(),
        missing_artifacts: Vec::new(),
        parent_bytes: 0,
        device_target: BackendTarget::Cpu,
        data_domain: "dev".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::UndoEdits {
            inverse_digest: inv_sha.clone(),
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    let edited_graph_path = Path::new(input_dir).join("edited_graph.json");
    let edited_graph_raw = fs::read_to_string(&edited_graph_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", edited_graph_path.display())))?;
    if edited_graph_raw.trim().is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "edited_graph.json is empty; cannot apply undo",
        ));
    }

    // Parse full lossless edited GraphSpec (preserving all observer budgets like 32,768,
    // Repeat/Opaque regions, SlidingRingKv/ShortConv states, etc.), and execute authoritative
    // transactional undo verification via `TransactionalGraphEditor`.
    let edited_spec = parse_full_graph_spec_json(&edited_graph_raw)?;
    let can_use_json_fast_path = edited_spec
        .regions
        .iter()
        .all(|r| matches!(r.kind, RegionKind::Sequence))
        && edited_spec.states.iter().all(|s| {
            matches!(
                s.kind,
                StateKind::FullKv
                    | StateKind::PosTable
                    | StateKind::DeltaNetRecurrent
                    | StateKind::PleNgram
            )
        })
        && edited_spec
            .weights
            .iter()
            .all(|w| matches!(w.provenance, WeightProvenance::Artifact));

    let restored_graph = if can_use_json_fast_path {
        TransactionalGraphEditor::undo_edited_graph_json(&edited_graph_raw, &inverse)?
    } else {
        TransactionalGraphEditor::undo_edited_graph(&edited_spec, &inverse)?
    };
    let restored_digest = restored_graph.semantic_digest().to_string();
    if restored_digest != expected_before {
        return Err(CoreError::ArtifactCorrupted(
            "undo did not restore original pre-edit semantic_digest",
        ));
    }

    let stage = StagedDirGuard::create_sibling(out_p)?;
    write_json_file(
        &stage.path().join("restored_graph.json"),
        &restored_graph.spec().to_canonical_doc().to_canonical_json(),
    )?;

    let mut rep = BTreeMap::new();
    rep.insert(
        "action_plan_digest".to_string(),
        DocValue::Str(plan.semantic_digest),
    );
    rep.insert(
        "digest_parity_exact".to_string(),
        DocValue::Bool(restored_digest == expected_before),
    );
    rep.insert(
        "inverse_digest".to_string(),
        DocValue::Str(inverse.inverse_digest),
    );
    rep.insert("inverse_sha256".to_string(), DocValue::Str(inv_sha));
    rep.insert(
        "restored_digest".to_string(),
        DocValue::Str(restored_digest),
    );
    rep.insert("status".to_string(), DocValue::Str("restored".to_string()));
    let rep_json = DocValue::Table(rep).to_canonical_json();
    write_json_file(&stage.path().join("undo_receipt.json"), &rep_json)?;
    stage.publish_atomic(out_p)?;
    Ok(rep_json)
}

fn collect_edit_descriptions(doc: &DocValue) -> CoreResult<Vec<String>> {
    let ops = doc
        .get("ops")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config(
            "edits manifest requires non-empty `ops` array",
        ))?;
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        let kind = op
            .get("kind")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::Config("edit op missing `kind`"))?;
        let target = op
            .get("id")
            .or_else(|| op.get("target_node_id"))
            .and_then(DocValue::as_str)
            .unwrap_or("default");
        out.push(format!("{kind}:{target}"));
    }
    Ok(out)
}

fn parse_dtype_str(s: &str) -> CoreResult<DType> {
    match s {
        "FP32" => Ok(DType::FP32),
        "FP16" => Ok(DType::FP16),
        "BF16" => Ok(DType::BF16),
        "FP8E4M3" => Ok(DType::FP8E4M3),
        "FP8E5M2" => Ok(DType::FP8E5M2),
        "FP8E8M0" | "F8_E8M0" | "UE8M0" => Ok(DType::FP8E8M0),
        "INT8" => Ok(DType::INT8),
        "INT32" => Ok(DType::INT32),
        _ => Err(CoreError::ArtifactCorrupted(
            "unknown DType in edit/graph JSON",
        )),
    }
}

fn parse_token_selector_str(s: &str) -> CoreResult<TokenSelector> {
    if s == "LastValid" {
        return Ok(TokenSelector::LastValid);
    }
    if s == "MeanPool" {
        return Ok(TokenSelector::MeanPool);
    }
    if let Some(inner) = s
        .strip_prefix("Range { ")
        .and_then(|r| r.strip_suffix(" }"))
    {
        let mut start = None;
        let mut end = None;
        for part in inner.split(", ") {
            if let Some(v) = part.strip_prefix("start: ") {
                start = v.parse::<usize>().ok();
            } else if let Some(v) = part.strip_prefix("end: ") {
                end = v.parse::<usize>().ok();
            }
        }
        if let (Some(start), Some(end)) = (start, end) {
            return Ok(TokenSelector::Range { start, end });
        }
    }
    Err(CoreError::ArtifactCorrupted(
        "unsupported TokenSelector in edit/graph JSON",
    ))
}

fn parse_missing_policy_str(s: &str) -> CoreResult<MissingPolicy> {
    match s {
        "Error" => Ok(MissingPolicy::Error),
        "Skip" => Ok(MissingPolicy::Skip),
        _ => Err(CoreError::ArtifactCorrupted(
            "unsupported MissingPolicy in edit/graph JSON",
        )),
    }
}

fn parse_edit_ops_from_doc(doc: &DocValue) -> CoreResult<Vec<TransactionalEditOp>> {
    let arr = doc
        .get("ops")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config(
            "edits manifest requires non-empty `ops` array",
        ))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let kind = item
            .get("kind")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::Config("edit op missing `kind`"))?;
        match kind {
            "attach_observer" => {
                let id = item
                    .get("id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::Config("attach_observer missing `id`"))?
                    .to_string();
                let site = item
                    .get("site")
                    .or_else(|| item.get("site_selector"))
                    .and_then(DocValue::as_str)
                    .unwrap_or("epilogue.post_mix_norm")
                    .to_string();
                let max_bytes = item
                    .get("max_single_bytes")
                    .and_then(DocValue::as_usize)
                    .unwrap_or(65_536);
                let max_total = item
                    .get("max_total_bytes")
                    .and_then(DocValue::as_usize)
                    .unwrap_or_else(|| max_bytes.max(1_048_576));
                let port = item
                    .get("port")
                    .and_then(DocValue::as_str)
                    .unwrap_or("hidden")
                    .to_string();
                let retention = item
                    .get("retention")
                    .and_then(DocValue::as_str)
                    .unwrap_or("step")
                    .to_string();
                let dtype = parse_dtype_str(
                    item.get("dtype")
                        .and_then(DocValue::as_str)
                        .unwrap_or("FP32"),
                )?;
                let token_selector = parse_token_selector_str(
                    item.get("token_selector")
                        .and_then(DocValue::as_str)
                        .unwrap_or("LastValid"),
                )?;
                let on_missing = parse_missing_policy_str(
                    item.get("on_missing")
                        .and_then(DocValue::as_str)
                        .unwrap_or("Error"),
                )?;
                let channels = item
                    .get("channels")
                    .and_then(DocValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                let insert_index = item.get("insert_index").and_then(DocValue::as_usize);
                out.push(TransactionalEditOp::AttachObserver {
                    observer: ObserverSpec {
                        id,
                        site_selector: site,
                        port,
                        channels,
                        token_selector,
                        dtype,
                        retention,
                        max_single_bytes: max_bytes,
                        max_total_bytes: max_total,
                        on_missing,
                    },
                    insert_index,
                });
            }
            "detach_observer" => {
                let id = item
                    .get("id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::Config("detach_observer missing `id`"))?
                    .to_string();
                out.push(TransactionalEditOp::DetachObserver { observer_id: id });
            }
            "update_node_attrs" => {
                let target = item
                    .get("target_node_id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::Config(
                        "update_node_attrs missing `target_node_id`",
                    ))?
                    .to_string();
                let mut expected_old_attrs = BTreeMap::new();
                if let Some(et) = item.get("expected_old_attrs").and_then(DocValue::as_table) {
                    for (k, v) in et {
                        expected_old_attrs.insert(k.clone(), v.as_str().map(ToOwned::to_owned));
                    }
                }
                let mut set_attrs = BTreeMap::new();
                if let Some(st) = item.get("set_attrs").and_then(DocValue::as_table) {
                    for (k, v) in st {
                        if let Some(s) = v.as_str() {
                            set_attrs.insert(k.clone(), s.to_string());
                        }
                    }
                }
                let remove_attrs = item
                    .get("remove_attrs")
                    .and_then(DocValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                out.push(TransactionalEditOp::UpdateNodeAttrs {
                    target_node_id: target,
                    expected_old_attrs,
                    set_attrs,
                    remove_attrs,
                });
            }
            _ => return Err(CoreError::Config("unsupported transactional edit op kind")),
        }
    }
    Ok(out)
}

fn serialize_undo_op(op: &TransactionalEditOp) -> DocValue {
    let mut m = BTreeMap::new();
    match op {
        TransactionalEditOp::DetachObserver { observer_id } => {
            m.insert("id".to_string(), DocValue::Str(observer_id.clone()));
            m.insert(
                "kind".to_string(),
                DocValue::Str("detach_observer".to_string()),
            );
        }
        TransactionalEditOp::AttachObserver {
            observer,
            insert_index,
        } => {
            m.insert(
                "channels".to_string(),
                DocValue::Array(
                    observer
                        .channels
                        .iter()
                        .cloned()
                        .map(DocValue::Str)
                        .collect(),
                ),
            );
            m.insert(
                "dtype".to_string(),
                DocValue::Str(format!("{:?}", observer.dtype)),
            );
            m.insert("id".to_string(), DocValue::Str(observer.id.clone()));
            m.insert(
                "insert_index".to_string(),
                insert_index.map_or(DocValue::Null, |idx| DocValue::Int(idx as i64)),
            );
            m.insert(
                "kind".to_string(),
                DocValue::Str("attach_observer".to_string()),
            );
            m.insert(
                "max_single_bytes".to_string(),
                DocValue::Int(observer.max_single_bytes as i64),
            );
            m.insert(
                "max_total_bytes".to_string(),
                DocValue::Int(observer.max_total_bytes as i64),
            );
            m.insert(
                "on_missing".to_string(),
                DocValue::Str(format!("{:?}", observer.on_missing)),
            );
            m.insert("port".to_string(), DocValue::Str(observer.port.clone()));
            m.insert(
                "retention".to_string(),
                DocValue::Str(observer.retention.clone()),
            );
            m.insert(
                "site".to_string(),
                DocValue::Str(observer.site_selector.clone()),
            );
            m.insert(
                "token_selector".to_string(),
                DocValue::Str(format!("{:?}", observer.token_selector)),
            );
        }
        TransactionalEditOp::UpdateNodeAttrs {
            target_node_id,
            expected_old_attrs,
            set_attrs,
            remove_attrs,
        } => {
            m.insert(
                "expected_old_attrs".to_string(),
                DocValue::Table(
                    expected_old_attrs
                        .iter()
                        .map(|(k, v)| {
                            (
                                k.clone(),
                                v.as_ref()
                                    .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
                            )
                        })
                        .collect(),
                ),
            );
            m.insert(
                "kind".to_string(),
                DocValue::Str("update_node_attrs".to_string()),
            );
            m.insert(
                "remove_attrs".to_string(),
                DocValue::Array(remove_attrs.iter().cloned().map(DocValue::Str).collect()),
            );
            m.insert(
                "set_attrs".to_string(),
                DocValue::Table(
                    set_attrs
                        .iter()
                        .map(|(k, v)| (k.clone(), DocValue::Str(v.clone())))
                        .collect(),
                ),
            );
            m.insert(
                "target_node_id".to_string(),
                DocValue::Str(target_node_id.clone()),
            );
        }
        other => {
            m.insert("kind".to_string(), DocValue::Str(format!("{other:?}")));
        }
    }
    DocValue::Table(m)
}

fn parse_inverse_batch_from_doc(inv_doc: &DocValue) -> CoreResult<InverseEditBatch> {
    let original_operation_id = inv_doc
        .get("operation_id")
        .and_then(DocValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse.json missing operation_id",
        ))?
        .to_string();
    let parent_digest_before = inv_doc
        .get("parent_digest_before")
        .and_then(DocValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse.json missing parent_digest_before",
        ))?
        .to_string();
    let result_digest_after = inv_doc
        .get("result_digest_after")
        .and_then(DocValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse.json missing result_digest_after",
        ))?
        .to_string();
    let undo_operation_id = inv_doc
        .get("undo_operation_id")
        .and_then(DocValue::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("undo:{original_operation_id}"));
    let ops = parse_undo_ops_from_doc(inv_doc)?;

    let undo_batch = TransactionalEditBatch {
        expected_parent_digest: result_digest_after.clone(),
        operation_id: undo_operation_id,
        ops,
    };
    let mut batch = InverseEditBatch {
        original_operation_id,
        parent_digest_before,
        result_digest_after,
        inverse_digest: String::new(),
        undo_batch,
    };
    let declared_digest = inv_doc
        .get("inverse_digest")
        .and_then(DocValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse.json missing inverse_digest",
        ))?;
    batch.inverse_digest = declared_digest.to_string();
    Ok(batch)
}

fn parse_undo_ops_from_doc(inv_doc: &DocValue) -> CoreResult<Vec<TransactionalEditOp>> {
    let arr = inv_doc.get("undo_ops").and_then(DocValue::as_array).ok_or(
        CoreError::ArtifactCorrupted("inverse.json missing undo_ops"),
    )?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let kind = item
            .get("kind")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted("undo op missing kind"))?;
        match kind {
            "detach_observer" => {
                let id = item
                    .get("id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::ArtifactCorrupted("detach_observer missing id"))?
                    .to_string();
                out.push(TransactionalEditOp::DetachObserver { observer_id: id });
            }
            "attach_observer" => {
                let id = item
                    .get("id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::ArtifactCorrupted("attach_observer missing id"))?
                    .to_string();
                let site = item
                    .get("site")
                    .or_else(|| item.get("site_selector"))
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::ArtifactCorrupted("attach_observer missing site"))?
                    .to_string();
                let max_bytes = item
                    .get("max_single_bytes")
                    .and_then(DocValue::as_usize)
                    .ok_or(CoreError::ArtifactCorrupted(
                        "attach_observer missing max_single_bytes",
                    ))?;
                let max_total = item
                    .get("max_total_bytes")
                    .and_then(DocValue::as_usize)
                    .unwrap_or_else(|| max_bytes.max(1_048_576));
                let port = item
                    .get("port")
                    .and_then(DocValue::as_str)
                    .unwrap_or("hidden")
                    .to_string();
                let retention = item
                    .get("retention")
                    .and_then(DocValue::as_str)
                    .unwrap_or("step")
                    .to_string();
                let dtype = parse_dtype_str(
                    item.get("dtype")
                        .and_then(DocValue::as_str)
                        .unwrap_or("FP32"),
                )?;
                let token_selector = parse_token_selector_str(
                    item.get("token_selector")
                        .and_then(DocValue::as_str)
                        .unwrap_or("LastValid"),
                )?;
                let on_missing = parse_missing_policy_str(
                    item.get("on_missing")
                        .and_then(DocValue::as_str)
                        .unwrap_or("Error"),
                )?;
                let channels = item
                    .get("channels")
                    .and_then(DocValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                let insert_index = item.get("insert_index").and_then(DocValue::as_usize);
                out.push(TransactionalEditOp::AttachObserver {
                    observer: ObserverSpec {
                        id,
                        site_selector: site,
                        port,
                        channels,
                        token_selector,
                        dtype,
                        retention,
                        max_single_bytes: max_bytes,
                        max_total_bytes: max_total,
                        on_missing,
                    },
                    insert_index,
                });
            }
            "update_node_attrs" => {
                let target = item
                    .get("target_node_id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::ArtifactCorrupted(
                        "update_node_attrs missing target_node_id",
                    ))?
                    .to_string();
                let mut expected_old_attrs = BTreeMap::new();
                if let Some(et) = item.get("expected_old_attrs").and_then(DocValue::as_table) {
                    for (k, v) in et {
                        expected_old_attrs.insert(k.clone(), v.as_str().map(ToOwned::to_owned));
                    }
                }
                let mut set_attrs = BTreeMap::new();
                if let Some(st) = item.get("set_attrs").and_then(DocValue::as_table) {
                    for (k, v) in st {
                        if let Some(s) = v.as_str() {
                            set_attrs.insert(k.clone(), s.to_string());
                        }
                    }
                }
                let remove_attrs = item
                    .get("remove_attrs")
                    .and_then(DocValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                out.push(TransactionalEditOp::UpdateNodeAttrs {
                    target_node_id: target,
                    expected_old_attrs,
                    set_attrs,
                    remove_attrs,
                });
            }
            _ => {
                return Err(CoreError::ArtifactCorrupted(
                    "unsupported undo op in inverse.json",
                ));
            }
        }
    }
    Ok(out)
}

/// Losslessly parses `edited_graph.json` including ALL `RegionKind`, `StateKind`, `ObserverSpec`,
/// and `WeightProvenance` variants emitted by `GraphSpec::to_canonical_doc()` (`TV-14`).
pub(crate) fn parse_full_graph_spec_json(raw: &str) -> CoreResult<GraphSpec> {
    let mut spec = GraphSpec::from_json_str(raw)?;
    if spec.nodes.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "edited_graph.json has zero nodes",
        ));
    }
    let doc = parse_json_doc(raw)?;
    if let Some(fam_raw) = doc.get("family").and_then(DocValue::as_str) {
        if let Some(ext) = fam_raw.strip_prefix("external:") {
            spec.family = ComposeFamilyId::ExternalOpaque(ext.to_string());
        }
    }
    let str_list = |obj: &DocValue, k: &str| -> Vec<String> {
        obj.get(k)
            .and_then(DocValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    };

    if let Some(arr) = doc.get("regions").and_then(DocValue::as_array) {
        let mut regions = Vec::with_capacity(arr.len());
        for rv in arr {
            let region_id = rv
                .get("region_id")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("region missing region_id"))?
                .to_string();
            let kind_str = rv
                .get("kind")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("region missing kind"))?;
            let kind = parse_region_kind_debug(kind_str)?;
            regions.push(RegionSpec {
                region_id,
                kind,
                node_ids: str_list(rv, "node_ids"),
                state_ids: str_list(rv, "state_ids"),
            });
        }
        spec.regions = regions;
    }

    if let Some(arr) = doc.get("states").and_then(DocValue::as_array) {
        let mut states = Vec::with_capacity(arr.len());
        for sv in arr {
            let state_id = sv
                .get("state_id")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("state missing state_id"))?
                .to_string();
            let kind_str = sv
                .get("kind")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("state missing kind"))?;
            let kind = parse_state_kind_debug(kind_str)?;
            let rollback_strategy = match sv
                .get("rollback_strategy")
                .and_then(DocValue::as_str)
                .unwrap_or("SnapshotRestore")
            {
                "TwoPhaseShadowBuffer" => RollbackStrategy::TwoPhaseShadowBuffer,
                "SnapshotRestore" => RollbackStrategy::SnapshotRestore,
                "ColdReplay" => RollbackStrategy::ColdReplay,
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "unsupported RollbackStrategy in edited_graph.json",
                    ));
                }
            };
            let slot_index = sv
                .get("slot_index")
                .and_then(DocValue::as_usize)
                .unwrap_or(0);
            states.push(StateSpec {
                state_id,
                kind,
                slot_index,
                readers: str_list(sv, "readers"),
                writers: str_list(sv, "writers"),
                rollback_strategy,
            });
        }
        spec.states = states;
    }

    if let Some(arr) = doc.get("observers").and_then(DocValue::as_array) {
        let mut observers = Vec::with_capacity(arr.len());
        for ov in arr {
            let id = ov
                .get("id")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("observer missing id"))?
                .to_string();
            let site_selector = ov
                .get("site_selector")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "observer missing site_selector",
                ))?
                .to_string();
            let port = ov
                .get("port")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("observer missing port"))?
                .to_string();
            let dtype =
                parse_dtype_str(ov.get("dtype").and_then(DocValue::as_str).unwrap_or("FP32"))?;
            let token_selector = parse_token_selector_str(
                ov.get("token_selector")
                    .and_then(DocValue::as_str)
                    .unwrap_or("LastValid"),
            )?;
            let on_missing = parse_missing_policy_str(
                ov.get("on_missing")
                    .and_then(DocValue::as_str)
                    .unwrap_or("Error"),
            )?;
            let max_single_bytes = ov
                .get("max_single_bytes")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactCorrupted(
                    "observer missing max_single_bytes",
                ))?;
            let max_total_bytes = ov
                .get("max_total_bytes")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactCorrupted(
                    "observer missing max_total_bytes",
                ))?;
            let retention = ov
                .get("retention")
                .and_then(DocValue::as_str)
                .unwrap_or("step")
                .to_string();
            observers.push(ObserverSpec {
                id,
                site_selector,
                port,
                channels: str_list(ov, "channels"),
                token_selector,
                dtype,
                retention,
                max_single_bytes,
                max_total_bytes,
                on_missing,
            });
        }
        spec.observers = observers;
    }

    if let Some(w_arr) = doc.get("weights").and_then(DocValue::as_array) {
        for (idx, wv) in w_arr.iter().enumerate() {
            if let Some(w) = spec.weights.get_mut(idx) {
                if let Some(prov) = wv.get("provenance").and_then(DocValue::as_str) {
                    w.provenance = parse_weight_provenance_debug(prov)?;
                }
            }
        }
    }

    Ok(spec)
}

fn parse_state_kind_debug(s: &str) -> CoreResult<StateKind> {
    match s {
        "FullKv" => Ok(StateKind::FullKv),
        "PosTable" => Ok(StateKind::PosTable),
        "DeltaNetRecurrent" => Ok(StateKind::DeltaNetRecurrent),
        "PleNgram" => Ok(StateKind::PleNgram),
        other => {
            if let Some(inner) = other
                .strip_prefix("SlidingRingKv { window: ")
                .and_then(|r| r.strip_suffix(" }"))
            {
                let window = inner.parse::<usize>().map_err(|_| {
                    CoreError::ArtifactCorrupted(
                        "invalid SlidingRingKv window in edited_graph.json",
                    )
                })?;
                return Ok(StateKind::SlidingRingKv { window });
            }
            if let Some(inner) = other
                .strip_prefix("ShortConv { taps: ")
                .and_then(|r| r.strip_suffix(" }"))
            {
                let taps = inner.parse::<usize>().map_err(|_| {
                    CoreError::ArtifactCorrupted("invalid ShortConv taps in edited_graph.json")
                })?;
                return Ok(StateKind::ShortConv { taps });
            }
            Err(CoreError::ArtifactCorrupted(
                "unsupported StateKind in edited_graph.json",
            ))
        }
    }
}

fn parse_weight_provenance_debug(s: &str) -> CoreResult<WeightProvenance> {
    match s {
        "Artifact" => Ok(WeightProvenance::Artifact),
        "TiedAlias" => Ok(WeightProvenance::TiedAlias),
        "FusedSplit" => Ok(WeightProvenance::FusedSplit),
        "Seeded" => Ok(WeightProvenance::Seeded),
        other => {
            if let Some(inner) = other
                .strip_prefix("ExplicitInit { seed: ")
                .and_then(|r| r.strip_suffix(" }"))
            {
                let seed = inner.parse::<u64>().map_err(|_| {
                    CoreError::ArtifactCorrupted("invalid ExplicitInit seed in edited_graph.json")
                })?;
                return Ok(WeightProvenance::ExplicitInit { seed });
            }
            Err(CoreError::ArtifactCorrupted(
                "unsupported WeightProvenance in edited_graph.json",
            ))
        }
    }
}

fn parse_quoted_str_list(bracketed: &str) -> CoreResult<Vec<String>> {
    let trimmed = bracketed.trim();
    if trimmed == "[]" {
        return Ok(Vec::new());
    }
    let parsed = parse_json_doc(trimmed)?;
    let arr = parsed.as_array().ok_or(CoreError::ArtifactCorrupted(
        "expected string array in RegionKind",
    ))?;
    arr.iter()
        .map(|v| {
            v.as_str()
                .map(ToOwned::to_owned)
                .ok_or(CoreError::ArtifactCorrupted(
                    "non-string element in RegionKind",
                ))
        })
        .collect()
}

fn parse_region_kind_debug(s: &str) -> CoreResult<RegionKind> {
    if s == "Sequence" {
        return Ok(RegionKind::Sequence);
    }
    if let Some(inner) = s
        .strip_prefix("Repeat { ")
        .and_then(|r| r.strip_suffix(" }"))
    {
        let min_p = extract_debug_field(inner, "min_passes: ", ", max_passes: ")?
            .parse::<usize>()
            .map_err(|_| CoreError::ArtifactCorrupted("invalid Repeat.min_passes"))?;
        let max_p = extract_debug_field(inner, "max_passes: ", ", default_passes: ")?
            .parse::<usize>()
            .map_err(|_| CoreError::ArtifactCorrupted("invalid Repeat.max_passes"))?;
        let def_p = extract_debug_field(inner, "default_passes: ", ", allowed_passes: ")?
            .parse::<usize>()
            .map_err(|_| CoreError::ArtifactCorrupted("invalid Repeat.default_passes"))?;
        let allowed_raw = extract_debug_field(inner, "allowed_passes: ", ", varying: ")?;
        let allowed_doc = parse_json_doc(allowed_raw)?;
        let allowed_passes = allowed_doc
            .as_array()
            .ok_or(CoreError::ArtifactCorrupted(
                "invalid Repeat.allowed_passes",
            ))?
            .iter()
            .map(|v| {
                v.as_usize().ok_or(CoreError::ArtifactCorrupted(
                    "non-usize Repeat.allowed_passes",
                ))
            })
            .collect::<CoreResult<Vec<_>>>()?;
        let varying_raw = inner
            .rsplit_once(", varying: ")
            .map(|(_, v)| v.trim())
            .ok_or(CoreError::ArtifactCorrupted("missing Repeat.varying"))?;
        let varying = match varying_raw {
            "true" => true,
            "false" => false,
            _ => return Err(CoreError::ArtifactCorrupted("invalid Repeat.varying")),
        };
        return Ok(RegionKind::Repeat {
            min_passes: min_p,
            max_passes: max_p,
            default_passes: def_p,
            allowed_passes,
            varying,
        });
    }
    if let Some(inner) = s
        .strip_prefix("Route { branches: ")
        .and_then(|r| r.strip_suffix(" }"))
    {
        return Ok(RegionKind::Route {
            branches: parse_quoted_str_list(inner)?,
        });
    }
    if let Some(inner) = s
        .strip_prefix("OpaqueNativeRegion { ")
        .and_then(|r| r.strip_suffix(" }"))
    {
        let hint_raw = extract_debug_field(inner, "backend_hint: ", ", supported_sites: ")?;
        let backend_hint = parse_json_doc(hint_raw)?
            .as_str()
            .ok_or(CoreError::ArtifactCorrupted("invalid backend_hint"))?
            .to_string();
        let sites_raw = extract_debug_field(inner, "supported_sites: ", ", unsupported_reason: ")?;
        let supported_sites = parse_quoted_str_list(sites_raw)?;
        let reason_raw = inner
            .rsplit_once(", unsupported_reason: ")
            .map(|(_, v)| v.trim())
            .ok_or(CoreError::ArtifactCorrupted("missing unsupported_reason"))?;
        let unsupported_reason = if reason_raw == "None" {
            None
        } else if let Some(quoted) = reason_raw
            .strip_prefix("Some(")
            .and_then(|r| r.strip_suffix(')'))
        {
            Some(
                parse_json_doc(quoted)?
                    .as_str()
                    .ok_or(CoreError::ArtifactCorrupted("invalid unsupported_reason"))?
                    .to_string(),
            )
        } else {
            return Err(CoreError::ArtifactCorrupted(
                "invalid OpaqueNativeRegion.unsupported_reason",
            ));
        };
        return Ok(RegionKind::OpaqueNativeRegion {
            backend_hint,
            supported_sites,
            unsupported_reason,
        });
    }
    Err(CoreError::ArtifactCorrupted(
        "unsupported RegionKind in edited_graph.json",
    ))
}

fn extract_debug_field<'a>(
    src: &'a str,
    start_marker: &str,
    end_marker: &str,
) -> CoreResult<&'a str> {
    let start = src.find(start_marker).ok_or(CoreError::ArtifactCorrupted(
        "missing field marker in RegionKind",
    ))? + start_marker.len();
    let rest = &src[start..];
    let end = rest.find(end_marker).ok_or(CoreError::ArtifactCorrupted(
        "missing end marker in RegionKind",
    ))?;
    Ok(rest[..end].trim())
}
