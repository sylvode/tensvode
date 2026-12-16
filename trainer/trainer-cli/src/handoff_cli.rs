//! `tv-train handoff` (`A4.10`, `TV-08`) -- Strict A->B handoff bundle builder & CLI.
//!
//! Refuses empty/incomplete evidence JSON (`{}`), refuses promoting `synthetic_demo` runs to
//! `real_measured` or `research_ready`, opens and SHA-256-hashes the actual `selected_weights`,
//! `recovery_summary.json`, and evidence files on disk, binds their exact digests and relative
//! paths into `manifest.json`, and writes a self-contained `checksums.sha256`-verified bundle.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{
    AHandoffManifest, DataRole, EntryMode, EvidenceKind, HandoffComponentRef, HandoffConstraints,
    HandoffEvidence, HandoffIdentity, HandoffQualityGate, HandoffStatus, HandoffSurgeryMapRef,
    HandoffTrainingSpec, TV_HANDOFF_SCHEMA_V1, sha256_hex, validate_handoff,
};

use crate::recover_cli::{doc_as_u64, extract_flag};
use crate::recover_model_io::{SelectedRecoveryWeightsSnapshot, write_bytes_atomic};
use crate::validate_known_flags;

/// Returns `true` when `license_source` is empty or explicitly unverified/unknown (`TV-08`).
pub(crate) fn is_unverified_license_source(raw: &str) -> bool {
    let norm = raw.trim().to_ascii_lowercase();
    norm.is_empty()
        || norm == "unknown"
        || norm == "unverified"
        || norm == "none"
        || norm == "unspecified"
        || norm == "tbd"
        || norm.starts_with("unverified")
        || norm.starts_with("unknown")
}

/// Report returned by [`build_and_write_handoff_bundle`].
#[derive(Clone, Debug)]
pub struct HandoffBundleReport {
    pub manifest: AHandoffManifest,
    pub canonical_sha256: String,
    pub manifest_path: PathBuf,
    pub checksums_path: PathBuf,
    pub bundled_weights_path: PathBuf,
    pub bundled_weights_sha256: String,
}

fn require_nonempty_str<'a>(doc: &'a DocValue, key: &str) -> CoreResult<&'a str> {
    doc.get(key)
        .and_then(DocValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or(CoreError::Config(
            "insufficient handoff evidence: missing required non-empty string field",
        ))
        .map_err(|_| match key {
            "status" => {
                CoreError::Config("insufficient handoff evidence: missing required `status`")
            }
            "evidence_kind" => {
                CoreError::Config("insufficient handoff evidence: missing required `evidence_kind`")
            }
            "entry_mode" => {
                CoreError::Config("insufficient handoff evidence: missing required `entry_mode`")
            }
            "parent_sha256" => {
                CoreError::Config("insufficient handoff evidence: missing required `parent_sha256`")
            }
            "student_sha256" => CoreError::Config(
                "insufficient handoff evidence: missing required `student_sha256`",
            ),
            "teacher_sha256" => CoreError::Config(
                "insufficient handoff evidence: missing required `teacher_sha256`",
            ),
            "selected_weights_path" => CoreError::Config(
                "insufficient handoff evidence: missing required `selected_weights_path`",
            ),
            "selected_weights_sha256" => CoreError::Config(
                "insufficient handoff evidence: missing required `selected_weights_sha256`",
            ),
            "license_source" => CoreError::Config(
                "insufficient handoff evidence: missing required `license_source`",
            ),
            _ => CoreError::Config("insufficient handoff evidence: missing required string field"),
        })
}

fn require_bool(doc: &DocValue, key: &str) -> CoreResult<bool> {
    doc.get(key).and_then(DocValue::as_bool).ok_or(match key {
        "mask_match" => {
            CoreError::Config("insufficient handoff evidence: missing required `mask_match`")
        }
        "revert_match" => {
            CoreError::Config("insufficient handoff evidence: missing required `revert_match`")
        }
        "access_granted" => {
            CoreError::Config("insufficient handoff evidence: missing required `access_granted`")
        }
        "isolated_reload_match" => CoreError::Config(
            "insufficient handoff evidence: missing required `isolated_reload_match`",
        ),
        "reinsertion_match" => {
            CoreError::Config("insufficient handoff evidence: missing required `reinsertion_match`")
        }
        "has_causal_intervention" => CoreError::Config(
            "insufficient handoff evidence: missing required `has_causal_intervention`",
        ),
        "has_random_control" => CoreError::Config(
            "insufficient handoff evidence: missing required `has_random_control`",
        ),
        _ => CoreError::Config("insufficient handoff evidence: missing required boolean field"),
    })
}

fn require_u64(doc: &DocValue, key: &str) -> CoreResult<u64> {
    doc.get(key).and_then(doc_as_u64).ok_or(match key {
        "nonzero_hits" => {
            CoreError::Config("insufficient handoff evidence: missing required `nonzero_hits`")
        }
        _ => CoreError::Config("insufficient handoff evidence: missing required integer field"),
    })
}

fn require_usize(doc: &DocValue, key: &str) -> CoreResult<usize> {
    doc.get(key)
        .and_then(DocValue::as_usize)
        .filter(|&v| v > 0)
        .ok_or(match key {
            "e_original" => CoreError::Config(
                "insufficient handoff evidence: missing required positive `e_original`",
            ),
            "k" => {
                CoreError::Config("insufficient handoff evidence: missing required positive `k`")
            }
            _ => CoreError::Config(
                "insufficient handoff evidence: missing required positive usize field",
            ),
        })
}

fn resolve_safe_file_path(base_dir: &Path, raw_path: &str) -> CoreResult<(PathBuf, String)> {
    let p = Path::new(raw_path);
    if p.is_absolute() {
        let fname = p
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or(CoreError::Config("selected_weights_path missing filename"))?
            .to_string();
        return Ok((p.to_path_buf(), fname));
    }
    for comp in p.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(CoreError::ArtifactVerify(
                "path traversal rejected in selected_weights_path",
            ));
        }
    }
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or(CoreError::Config("selected_weights_path missing filename"))?
        .to_string();
    Ok((base_dir.join(p), fname))
}

/// Builds a formal A->B `AHandoffManifest` from a recovery run dir + strict evidence JSON (`TV-08`),
/// refusing empty/incomplete evidence, refusing promotion of `synthetic_demo` runs to `real_measured`
/// or `research_ready`, hashing actual `selected_weights`, `recovery_summary.json`, and evidence
/// files on disk, and writing a self-contained SHA-256-verified directory bundle.
pub fn build_and_write_handoff_bundle(
    run_dir: &Path,
    evidence_path: &Path,
    out_dir: &Path,
) -> CoreResult<HandoffBundleReport> {
    let summary_path = run_dir.join("recovery_summary.json");
    let summary_bytes = fs::read(&summary_path).map_err(|e| {
        CoreError::IoError(format!(
            "read recovery summary {}: {e}",
            summary_path.display()
        ))
    })?;
    let summary_raw = std::str::from_utf8(&summary_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("recovery_summary.json is not UTF-8"))?;
    let summary_doc = parse_json_doc(summary_raw)
        .map_err(|_| CoreError::Config("invalid JSON in recovery_summary.json"))?;
    let summary_sha = sha256_hex(&summary_bytes);

    let ev_bytes = fs::read(evidence_path).map_err(|e| {
        CoreError::IoError(format!("read evidence {}: {e}", evidence_path.display()))
    })?;
    let ev_raw = std::str::from_utf8(&ev_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("handoff evidence file is not UTF-8"))?;
    let ev_doc = parse_json_doc(ev_raw)
        .map_err(|_| CoreError::Config("invalid JSON in handoff evidence file"))?;
    let ev_sha = sha256_hex(&ev_bytes);

    // 1. Strictly parse ALL mandatory evidence fields (NEVER synthesize defaults from `{}`!).
    let status = HandoffStatus::parse(require_nonempty_str(&ev_doc, "status")?)?;
    let evidence_kind = EvidenceKind::parse(require_nonempty_str(&ev_doc, "evidence_kind")?)?;
    let entry_mode = EntryMode::parse(require_nonempty_str(&ev_doc, "entry_mode")?)?;
    let parent_digest = require_nonempty_str(&ev_doc, "parent_sha256")?.to_string();
    let student_digest = require_nonempty_str(&ev_doc, "student_sha256")?.to_string();
    let teacher_digest = require_nonempty_str(&ev_doc, "teacher_sha256")?.to_string();
    let selected_weights_path_raw = require_nonempty_str(&ev_doc, "selected_weights_path")?;
    let expected_weights_sha = require_nonempty_str(&ev_doc, "selected_weights_sha256")?;

    // TV-08: NEVER default license_training or license_redistribution to true!
    // Missing booleans or empty/unknown/unverified license_source resolve to false ("unknown")
    // and strictly block promotion to research_ready / real_measured.
    let raw_license_source = ev_doc
        .get("license_source")
        .and_then(DocValue::as_str)
        .map(str::trim)
        .unwrap_or("");
    let license_source_verified = !is_unverified_license_source(raw_license_source);
    let raw_license_training = ev_doc.get("license_training").and_then(DocValue::as_bool);
    let raw_license_redistribution = ev_doc
        .get("license_redistribution")
        .and_then(DocValue::as_bool);
    let license_is_unknown = !license_source_verified
        || raw_license_training.is_none()
        || raw_license_redistribution.is_none();
    let (license_source, license_training, license_redistribution, license_auth_status) =
        if license_is_unknown {
            let src = if raw_license_source.is_empty() {
                "unknown".to_string()
            } else {
                raw_license_source.to_string()
            };
            (src, false, false, "unknown")
        } else {
            let lt = raw_license_training.unwrap_or(false);
            let lr = raw_license_redistribution.unwrap_or(false);
            let st = if lt && lr {
                "verified_authorized"
            } else {
                "restricted"
            };
            (raw_license_source.to_string(), lt, lr, st)
        };
    if license_is_unknown
        && (status == HandoffStatus::ResearchReady || evidence_kind == EvidenceKind::RealMeasured)
    {
        return Err(CoreError::Config(
            "unverified or missing license authorization (license_source, license_training, license_redistribution) blocks promotion to research_ready/real_measured",
        ));
    }
    if !license_training && status == HandoffStatus::ResearchReady {
        return Err(CoreError::Config(
            "license_training=false blocks promotion to research_ready handoff",
        ));
    }

    let nonzero_hits = require_u64(&ev_doc, "nonzero_hits")?;
    let mask_match = require_bool(&ev_doc, "mask_match")?;
    let revert_match = require_bool(&ev_doc, "revert_match")?;
    let access_granted = require_bool(&ev_doc, "access_granted")?;
    let isolated_reload_match = require_bool(&ev_doc, "isolated_reload_match")?;
    let reinsertion_match = require_bool(&ev_doc, "reinsertion_match")?;
    let has_causal_intervention = require_bool(&ev_doc, "has_causal_intervention")?;
    let has_random_control = require_bool(&ev_doc, "has_random_control")?;

    let e_original = require_usize(&ev_doc, "e_original")?;
    let k = require_usize(&ev_doc, "k")?;
    let retain_arr = ev_doc
        .get("retain_experts")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config(
            "insufficient handoff evidence: missing required non-empty `retain_experts`",
        ))?;
    let mut new_to_old = Vec::with_capacity(retain_arr.len());
    for v in retain_arr {
        let eid = v.as_usize().ok_or(CoreError::Config(
            "insufficient handoff evidence: retain_experts entries must be non-negative integers",
        ))?;
        if eid >= e_original {
            return Err(CoreError::Config(
                "retain_experts contains expert ID >= e_original",
            ));
        }
        new_to_old.push(eid);
    }
    if k > new_to_old.len() {
        return Err(CoreError::Config("k cannot exceed retain_experts.len()"));
    }

    let roles_arr = ev_doc
        .get("data_roles")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config(
            "insufficient handoff evidence: missing required non-empty `data_roles`",
        ))?;
    let mut data_roles = Vec::with_capacity(roles_arr.len());
    for v in roles_arr {
        let role_str = v
            .as_str()
            .ok_or(CoreError::Config("data_roles must contain strings"))?;
        data_roles.push(DataRole::parse(role_str)?);
    }

    // 2. Reject promoting `synthetic_demo` / `is_synthetic: true` runs to real_measured or research_ready!
    let summary_provenance = summary_doc
        .get("provenance")
        .and_then(DocValue::as_str)
        .unwrap_or("unknown");
    let summary_is_synthetic = summary_doc
        .get("is_synthetic")
        .and_then(DocValue::as_bool)
        .unwrap_or(true);
    if (summary_is_synthetic || summary_provenance != "real_teacher_student_kl")
        && (evidence_kind == EvidenceKind::RealMeasured || status == HandoffStatus::ResearchReady)
    {
        return Err(CoreError::Config(
            "cannot promote synthetic_demo or unverified recovery run to real_measured/research_ready handoff",
        ));
    }

    // 3. Cross-check student, teacher, weights digest, scheme, and seed against recovery_summary.json (`TV-08`)!
    let summary_student = summary_doc
        .get("unrecovered_digest")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "recovery_summary.json missing unrecovered_digest",
        ))?;
    let summary_teacher = summary_doc
        .get("teacher_digest")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "recovery_summary.json missing teacher_digest",
        ))?;
    let summary_weights_sha = summary_doc
        .get("selected_weights_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "recovery_summary.json missing selected_weights_sha256",
        ))?;
    let summary_selected_scheme = summary_doc
        .get("selected_scheme")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "recovery_summary.json missing selected_scheme",
        ))?;
    let summary_selected_seed = summary_doc
        .get("selected_seed")
        .and_then(doc_as_u64)
        .ok_or(CoreError::ArtifactCorrupted(
            "recovery_summary.json missing selected_seed",
        ))?;
    if student_digest != summary_student {
        return Err(CoreError::ArtifactVerify(
            "handoff evidence student_sha256 disagrees with recovery_summary.json",
        ));
    }
    if teacher_digest != summary_teacher {
        return Err(CoreError::ArtifactVerify(
            "handoff evidence teacher_sha256 disagrees with recovery_summary.json",
        ));
    }
    if expected_weights_sha != summary_weights_sha {
        return Err(CoreError::ArtifactVerify(
            "handoff evidence selected_weights_sha256 disagrees with recovery_summary.json selected_weights_sha256",
        ));
    }

    // 4. Open, validate, and hash the ACTUAL selected_weights file on disk!
    let (weights_disk_path, weights_fname) =
        resolve_safe_file_path(run_dir, selected_weights_path_raw)?;
    if !weights_disk_path.is_file() {
        return Err(CoreError::IoError(format!(
            "selected_weights file does not exist: {}",
            weights_disk_path.display()
        )));
    }
    let weights_bytes = fs::read(&weights_disk_path).map_err(|e| {
        CoreError::IoError(format!(
            "read selected_weights {}: {e}",
            weights_disk_path.display()
        ))
    })?;
    let actual_weights_sha = sha256_hex(&weights_bytes);
    if actual_weights_sha != expected_weights_sha {
        return Err(CoreError::ArtifactVerify(
            "selected_weights on-disk SHA-256 disagrees with evidence selected_weights_sha256",
        ));
    }
    if actual_weights_sha != summary_weights_sha {
        return Err(CoreError::ArtifactVerify(
            "selected_weights on-disk SHA-256 disagrees with recovery_summary.json selected_weights_sha256",
        ));
    }
    // Verify the weights file is genuinely parseable, non-synthetic, and bound to THIS exact run (`TV-08`).
    let parsed_weights = SelectedRecoveryWeightsSnapshot::load_from_path(&weights_disk_path)?;
    if parsed_weights.is_synthetic
        && (evidence_kind == EvidenceKind::RealMeasured || status == HandoffStatus::ResearchReady)
    {
        return Err(CoreError::Config(
            "synthetic selected_weights snapshot cannot enter real_measured/research_ready handoff",
        ));
    }
    if parsed_weights.teacher_sha256 != summary_teacher
        || parsed_weights.teacher_sha256 != teacher_digest
    {
        return Err(CoreError::ArtifactVerify(
            "cross-teacher substitution rejected: selected_weights teacher_sha256 disagrees with recovery_summary/evidence",
        ));
    }
    if parsed_weights.student_sha256 != summary_student
        || parsed_weights.student_sha256 != student_digest
    {
        return Err(CoreError::ArtifactVerify(
            "cross-student substitution rejected: selected_weights student_sha256 disagrees with recovery_summary/evidence",
        ));
    }
    if parsed_weights.selected_scheme != summary_selected_scheme {
        return Err(CoreError::ArtifactVerify(
            "cross-run substitution rejected: selected_weights selected_scheme disagrees with recovery_summary.json",
        ));
    }
    if parsed_weights.selected_seed != summary_selected_seed {
        return Err(CoreError::ArtifactVerify(
            "cross-run substitution rejected: selected_weights selected_seed disagrees with recovery_summary.json",
        ));
    }

    let str_or = |doc: &DocValue, key: &str, fallback: &str| -> String {
        doc.get(key)
            .and_then(DocValue::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| fallback.to_string())
    };
    let bool_or = |doc: &DocValue, key: &str, fallback: bool| -> bool {
        doc.get(key).and_then(DocValue::as_bool).unwrap_or(fallback)
    };

    let production_mode = bool_or(&ev_doc, "production_mode", true);
    let previous_sha256 = str_or(&ev_doc, "previous_sha256", &summary_sha);
    let default_teacher_tok = summary_doc
        .get("teacher_tokenizer_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "recovery_summary.json missing teacher_tokenizer_sha256",
        ))?;
    let teacher_tokenizer_sha256 = str_or(&ev_doc, "teacher_tokenizer_sha256", default_teacher_tok);
    let identity_tokenizer_sha256 = str_or(
        &ev_doc,
        "identity_tokenizer_sha256",
        summary_doc
            .get("student_tokenizer_sha256")
            .and_then(DocValue::as_str)
            .unwrap_or(&teacher_tokenizer_sha256),
    );

    let mut revoked_artifacts = Vec::new();
    if let Some(arr) = ev_doc.get("revoked_artifacts").and_then(DocValue::as_array) {
        for v in arr {
            if let Some(s) = v.as_str() {
                revoked_artifacts.push(s.to_string());
            }
        }
    }

    let mut old_to_new = vec![None; e_original];
    for (new_slot, &orig_id) in new_to_old.iter().enumerate() {
        old_to_new[orig_id] = Some(new_slot);
    }
    let protected: Vec<usize> = vec![new_to_old[0]];
    let width_parent = ev_doc
        .get("width_parent")
        .and_then(DocValue::as_usize)
        .unwrap_or(64);
    let width_child = ev_doc
        .get("width_child")
        .and_then(DocValue::as_usize)
        .unwrap_or(32);
    let channel_indices: Vec<Vec<usize>> = (0..new_to_old.len())
        .map(|_| (0..width_child).collect())
        .collect();
    let map_digest = sha256_hex(
        format!("layer0:{e_original}:{k}:{new_to_old:?}:{width_parent}:{width_child}").as_bytes(),
    );

    let bundle_weights_rel = format!("weights/{weights_fname}");
    let bundle_summary_rel = "evidence/recovery_summary.json".to_string();
    let bundle_ev_source_rel = "evidence/handoff_evidence_source.json".to_string();

    let mut dev_metrics = BTreeMap::new();
    if let Some(sel) = summary_doc
        .get("selected_scheme")
        .and_then(DocValue::as_str)
    {
        dev_metrics.insert("selected_scheme".to_string(), sel.to_string());
    }
    if let Some(sd) = summary_doc.get("selected_seed").and_then(doc_as_u64) {
        dev_metrics.insert("selected_seed".to_string(), sd.to_string());
    }
    if let Some(tb) = summary_doc.get("token_budget").and_then(doc_as_u64) {
        dev_metrics.insert("token_budget".to_string(), tb.to_string());
    }
    dev_metrics.insert("context_baseline_tokens".to_string(), "1048576".to_string());
    dev_metrics.insert(
        "recovery_provenance".to_string(),
        summary_provenance.to_string(),
    );
    dev_metrics.insert("license_source".to_string(), license_source);
    dev_metrics.insert(
        "license_authorization".to_string(),
        license_auth_status.to_string(),
    );
    dev_metrics.insert(
        "selected_weights_rel_path".to_string(),
        bundle_weights_rel.clone(),
    );
    dev_metrics.insert(
        "selected_weights_sha256".to_string(),
        actual_weights_sha.clone(),
    );
    dev_metrics.insert(
        "recovery_summary_rel_path".to_string(),
        bundle_summary_rel.clone(),
    );
    dev_metrics.insert("recovery_summary_sha256".to_string(), summary_sha.clone());
    dev_metrics.insert(
        "evidence_source_rel_path".to_string(),
        bundle_ev_source_rel.clone(),
    );
    dev_metrics.insert("evidence_source_sha256".to_string(), ev_sha.clone());

    let manifest = AHandoffManifest {
        schema: TV_HANDOFF_SCHEMA_V1.to_string(),
        version: 1,
        purpose: str_or(&ev_doc, "purpose", "a4_to_b1_modular_handoff"),
        status,
        evidence_kind,
        entry_mode,
        previous_sha256,
        parent_digest: parent_digest.clone(),
        teacher_digest: teacher_digest.clone(),
        teacher_tokenizer_sha256,
        unrecovered_digest: student_digest.clone(),
        nonzero_hits,
        mask_match,
        revert_match,
        access_granted,
        revoked_artifacts,
        data_roles,
        identity: HandoffIdentity {
            parent_digest: parent_digest.clone(),
            graph_semantic_digest: str_or(
                &ev_doc,
                "graph_semantic_digest",
                &sha256_hex(
                    format!("graph:{parent_digest}:{student_digest}:{actual_weights_sha}")
                        .as_bytes(),
                ),
            ),
            family: str_or(&ev_doc, "family", "qwen4_moe"),
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            template_digest: str_or(&ev_doc, "template_digest", &sha256_hex(b"tv-template-v1")),
            tokenizer_sha256: identity_tokenizer_sha256,
            license_training,
            license_redistribution,
            tenant: str_or(&ev_doc, "tenant", "research"),
            producer: str_or(&ev_doc, "producer", "tv-train-handoff"),
            created_at_unix: ev_doc
                .get("created_at_unix")
                .and_then(doc_as_u64)
                .unwrap_or(1_765_000_000),
        },
        components: vec![HandoffComponentRef {
            component_id: str_or(&ev_doc, "component_id", "comp-moe-layer0"),
            mode: str_or(&ev_doc, "component_mode", "physical_rewritten"),
            payload_sha256: actual_weights_sha.clone(),
            layout_id: str_or(&ev_doc, "layout_id", "tvrecw01"),
            trainable_whitelist: vec![
                "blk.0.ffn_down_exps.weight".to_string(),
                "blk.0.ffn_gate_inp.weight".to_string(),
            ],
            alias_groups: BTreeMap::new(),
            source_provenance: str_or(&ev_doc, "source_provenance", "a4_recovery"),
        }],
        maps: vec![HandoffSurgeryMapRef {
            map_id: "map-layer-0".to_string(),
            layer_index: 0,
            schema_version: 1,
            e_original,
            k,
            new_to_old,
            old_to_new,
            protected,
            shared_preserved: true,
            width_parent,
            width_child,
            channel_indices,
            state_protocol: "tv-state-v1".to_string(),
            quant_version: "q8_0".to_string(),
            digest_sha256: map_digest,
        }],
        evidence: HandoffEvidence {
            negative_case_sha256: str_or(&ev_doc, "negative_case_sha256", &ev_sha),
            ablation_sha256: str_or(&ev_doc, "ablation_sha256", &summary_sha),
            split_policy_sha256: str_or(
                &ev_doc,
                "split_policy_sha256",
                &sha256_hex(b"tv-split-policy-v1"),
            ),
            recovered_baseline_sha256: Some(summary_sha.clone()),
            has_causal_intervention,
            has_random_control,
            dev_metrics,
        },
        constraints: HandoffConstraints {
            max_experts_per_layer: e_original,
            min_k: k,
            mutex_pairs: Vec::new(),
            coupled_groups: Vec::new(),
            state_protocol: "tv-state-v1".to_string(),
            hardware_memory_cap_bytes: ev_doc
                .get("hardware_memory_cap_bytes")
                .and_then(doc_as_u64)
                .unwrap_or(16 * 1024 * 1024 * 1024),
        },
        training: HandoffTrainingSpec {
            entry_mode,
            trainable_params: vec![
                "blk.0.ffn_down_exps.weight".to_string(),
                "blk.0.ffn_gate_inp.weight".to_string(),
            ],
            frozen_params: vec!["token_embd.weight".to_string()],
            loss_version: "tv-kd-kl-v1".to_string(),
            has_fp_master_weights: true,
            init_seed: Some(parsed_weights.selected_seed),
        },
        quality: HandoffQualityGate {
            nonzero_hits,
            mask_match,
            revert_match,
            isolated_reload_match,
            reinsertion_match,
        },
    };

    // Strict A->B gate validation via tensvode-model-ir!
    let report = validate_handoff(&manifest, production_mode)?;

    for sub in [
        "identity",
        "components",
        "maps",
        "evidence",
        "constraints",
        "training",
        "quality",
        "weights",
    ] {
        fs::create_dir_all(out_dir.join(sub))
            .map_err(|e| CoreError::IoError(format!("mkdir {sub}: {e}")))?;
    }

    let canonical_json = manifest.to_canonical_json();
    let files: Vec<(String, Vec<u8>)> = vec![
        ("manifest.json".to_string(), format!("{canonical_json}\n").into_bytes()),
        (bundle_weights_rel.clone(), weights_bytes),
        (bundle_summary_rel, summary_bytes),
        (bundle_ev_source_rel, ev_bytes),
        (
            "identity/identity.json".to_string(),
            format!(
                "{{\"parent_digest\":\"{}\",\"family\":\"{}\",\"tokenizer_sha256\":\"{}\"}}\n",
                manifest.identity.parent_digest,
                manifest.identity.family,
                manifest.identity.tokenizer_sha256
            )
            .into_bytes(),
        ),
        (
            "components/components.json".to_string(),
            format!(
                "{{\"component_count\":{},\"primary_id\":\"{}\",\"payload_sha256\":\"{}\"}}\n",
                manifest.components.len(),
                manifest.components[0].component_id,
                manifest.components[0].payload_sha256
            )
            .into_bytes(),
        ),
        (
            "maps/maps.json".to_string(),
            format!(
                "{{\"map_count\":{},\"primary_digest\":\"{}\"}}\n",
                manifest.maps.len(),
                manifest.maps[0].digest_sha256
            )
            .into_bytes(),
        ),
        (
            "evidence/evidence.json".to_string(),
            format!(
                "{{\"ablation_sha256\":\"{}\",\"negative_case_sha256\":\"{}\",\"selected_weights_sha256\":\"{}\"}}\n",
                manifest.evidence.ablation_sha256,
                manifest.evidence.negative_case_sha256,
                actual_weights_sha
            )
            .into_bytes(),
        ),
        (
            "constraints/constraints.json".to_string(),
            format!(
                "{{\"min_k\":{},\"max_experts_per_layer\":{}}}\n",
                manifest.constraints.min_k, manifest.constraints.max_experts_per_layer
            )
            .into_bytes(),
        ),
        (
            "training/training.json".to_string(),
            format!(
                "{{\"entry_mode\":\"{}\",\"loss_version\":\"{}\"}}\n",
                manifest.training.entry_mode.as_str(),
                manifest.training.loss_version
            )
            .into_bytes(),
        ),
        (
            "quality/quality.json".to_string(),
            format!(
                "{{\"nonzero_hits\":{},\"mask_match\":{},\"revert_match\":{},\"isolated_reload_match\":{}}}\n",
                manifest.quality.nonzero_hits,
                manifest.quality.mask_match,
                manifest.quality.revert_match,
                manifest.quality.isolated_reload_match
            )
            .into_bytes(),
        ),
    ];

    let mut checksum_lines = String::new();
    for (rel, content) in &files {
        let p = out_dir.join(rel);
        let digest = write_bytes_atomic(&p, content)?;
        checksum_lines.push_str(&format!("{digest}  {rel}\n"));
    }
    let checksums_path = out_dir.join("checksums.sha256");
    write_bytes_atomic(&checksums_path, checksum_lines.as_bytes())?;

    Ok(HandoffBundleReport {
        manifest,
        canonical_sha256: report.canonical_sha256,
        manifest_path: out_dir.join("manifest.json"),
        checksums_path,
        bundled_weights_path: out_dir.join(&bundle_weights_rel),
        bundled_weights_sha256: actual_weights_sha,
    })
}

/// CLI entrypoint for `tv-train handoff --run <dir> --evidence <path> --out <dir>`.
pub fn run_handoff_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(args, &["--run", "--evidence", "--out"], &[])?;
    let run_dir = extract_flag(args, "--run")?
        .ok_or(CoreError::Config("tv-train handoff requires --run <dir>"))?;
    let evidence = extract_flag(args, "--evidence")?.ok_or(CoreError::Config(
        "tv-train handoff requires --evidence <path>",
    ))?;
    let out = extract_flag(args, "--out")?
        .ok_or(CoreError::Config("tv-train handoff requires --out <dir>"))?;
    let rep =
        build_and_write_handoff_bundle(Path::new(run_dir), Path::new(evidence), Path::new(out))?;
    Ok(format!(
        "tv-train handoff: status={} entry_mode={} weights_sha256={} canonical_sha256={} manifest={}",
        rep.manifest.status.as_str(),
        rep.manifest.entry_mode.as_str(),
        &rep.bundled_weights_sha256[..12],
        &rep.canonical_sha256[..12],
        rep.manifest_path.display()
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod test_support {
    use crate::recover_cli::RecoveryExperimentReport;

    /// Builds a complete, schema-valid strict evidence JSON matching a real [`RecoveryExperimentReport`].
    pub fn build_valid_handoff_evidence_json(
        rep: &RecoveryExperimentReport,
        weights_rel_path: &str,
        weights_sha256: &str,
    ) -> String {
        format!(
            r#"{{
  "status": "research_ready",
  "evidence_kind": "real_measured",
  "entry_mode": "warm_start",
  "retain_experts": [0, 2, 4, 6],
  "e_original": 8,
  "k": 2,
  "data_roles": ["train", "calibration", "dev"],
  "nonzero_hits": 128,
  "mask_match": true,
  "revert_match": true,
  "access_granted": true,
  "isolated_reload_match": true,
  "reinsertion_match": true,
  "has_causal_intervention": true,
  "has_random_control": true,
  "parent_sha256": "{}",
  "student_sha256": "{}",
  "teacher_sha256": "{}",
  "selected_weights_path": "{}",
  "selected_weights_sha256": "{}",
  "license_source": "verified_apache_2_0",
  "license_training": true,
  "license_redistribution": true
}}"#,
            rep.teacher_digest,
            rep.unrecovered_digest,
            rep.teacher_digest,
            weights_rel_path,
            weights_sha256
        )
    }
}
