//! JAM (`JAM-LIBERO-Small` v2 `.ckpt` & standalone `tv-jam-predictor/v1`) strict inspection,
//! full-file SHA-256 verification (never sampled `>64 MiB` shortcuts), and explicit 4-state
//! readiness reporting (`cache_ready`, `parseable`, `bindable`, `executable`) (`D03`, `D04`, `F01`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use tensvode_backend_core::DType;
use tensvode_core_config::parse_json_doc;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, sha256_file};
use tensvode_model_ir::{ArtifactTensorInfo, ComposeFamilyId, sha256_hex};
use tensvode_model_jam::{
    JAM_LICENSE_NOTE, JAM_MODEL_CARD_URL, JamStandaloneBundle, PINNED_JAM_CODE_REPO,
    PINNED_JAM_CODE_REVISION, PINNED_JAM_FORMAT_VERSION, PINNED_JAM_PROFILE_ID,
    PINNED_JAM_PROFILES, PINNED_JAM_WEIGHTS_REPO, PINNED_JAM_WEIGHTS_REVISION,
    PREDICTOR_MANIFEST_FILE, PREDICTOR_SAFETENSORS_FILE, PREDICTOR_TENSOR_INDEX_FILE,
    expected_predictor_tensor_specs, inspect_jam_pytorch_ckpt, lookup_pinned_jam_profile,
    lookup_pinned_jam_profile_by_ckpt,
};

use crate::artifact_binder::{
    ArtifactInspectionReport, ArtifactReadiness, BoundArtifact, BoundShardInfo, BoundTensorRecord,
    StrictArtifactBinder, hash_file_range_sha256, inspect_safetensors_shard_headers,
    path_model_name, validate_safetensors_shard_strict,
};

/// Explicit 4-state readiness tuple separating file presence, format parsing, graph/tensor
/// bindability, and direct runtime executability (`D03`, `F01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FourStateArtifactReadiness {
    pub cache_ready: bool,
    pub parseable: bool,
    pub bindable: bool,
    pub executable: bool,
    pub missing_items: Vec<String>,
}

impl FourStateArtifactReadiness {
    pub fn write_into_metadata(&self, md: &mut BTreeMap<String, String>) {
        md.insert("cache_ready".to_string(), self.cache_ready.to_string());
        md.insert("parseable".to_string(), self.parseable.to_string());
        md.insert("bindable".to_string(), self.bindable.to_string());
        md.insert("executable".to_string(), self.executable.to_string());
        if !self.missing_items.is_empty() {
            md.insert("missing_files".to_string(), self.missing_items.join(","));
        }
    }
}

/// Returns `true` when `path` is a standalone `tv-jam-predictor/v1` directory/file or a
/// `JAM-LIBERO-Small` PyTorch `.ckpt` snapshot directory/file.
#[must_use]
pub fn is_jam_artifact_path(path: &Path) -> bool {
    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        if ext.eq_ignore_ascii_case("ckpt") {
            return true;
        }
        if ext.eq_ignore_ascii_case("safetensors") {
            if let Some(parent) = path.parent()
                && parent.join(PREDICTOR_MANIFEST_FILE).is_file()
            {
                return true;
            }
            if let Ok(entries) = inspect_safetensors_shard_headers(path) {
                let has_act = entries
                    .iter()
                    .any(|e| e.name == "action_conditioner.proj.weight");
                let has_rate = entries
                    .iter()
                    .any(|e| e.name == "latent_rate_head.3.weight");
                if has_act
                    && has_rate
                    && PINNED_JAM_PROFILES
                        .iter()
                        .any(|p| p.predictor_tensor_count == entries.len())
                {
                    return true;
                }
            }
        }
        return false;
    }
    if path.is_dir() {
        if path.join(PREDICTOR_MANIFEST_FILE).is_file() {
            return true;
        }
        if path.join("checkpoint_manifest.json").is_file() || path.join("model.ckpt").is_file() {
            return true;
        }
        let cfg = path.join("config.json");
        if cfg.is_file()
            && let Ok(raw) = fs::read_to_string(&cfg)
            && let Ok(doc) = parse_json_doc(&raw)
            && doc
                .get("architecture")
                .and_then(|v| v.as_str())
                .is_some_and(|a| a.eq_ignore_ascii_case("JAM"))
        {
            return true;
        }
    }
    false
}

pub(crate) fn inspect_jam_artifact_strict(
    binder: &StrictArtifactBinder,
    path: &Path,
) -> CoreResult<ArtifactInspectionReport> {
    // Case 1: Standalone `tv-jam-predictor/v1` directory (or `predictor.safetensors` inside one)
    if path.is_dir() && path.join(PREDICTOR_MANIFEST_FILE).is_file() {
        return inspect_jam_predictor_bundle_dir(binder, path);
    }
    if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        if let Some(parent) = path.parent()
            && parent.join(PREDICTOR_MANIFEST_FILE).is_file()
        {
            return inspect_jam_predictor_bundle_dir(binder, parent);
        }
        return inspect_standalone_jam_safetensors_file(binder, path);
    }

    // Case 2: Raw JAM snapshot directory or single `.ckpt` file
    inspect_jam_source_snapshot(binder, path)
}

fn inspect_jam_predictor_bundle_dir(
    binder: &StrictArtifactBinder,
    dir: &Path,
) -> CoreResult<ArtifactInspectionReport> {
    let mut missing_items = Vec::new();
    for req in [
        PREDICTOR_MANIFEST_FILE,
        PREDICTOR_SAFETENSORS_FILE,
        PREDICTOR_TENSOR_INDEX_FILE,
    ] {
        if !dir.join(req).is_file() {
            missing_items.push(req.to_string());
        }
    }
    let st_path = dir.join(PREDICTOR_SAFETENSORS_FILE);
    let mut shards = Vec::new();
    let mut tensors = Vec::new();
    let mut missing_reasons = Vec::new();
    let mut agg_hasher = Sha256Stream::new();
    agg_hasher.update(b"tensvode-jam-predictor-v1\n");

    for fname in [
        PREDICTOR_MANIFEST_FILE,
        PREDICTOR_SAFETENSORS_FILE,
        PREDICTOR_TENSOR_INDEX_FILE,
    ] {
        let p = dir.join(fname);
        if p.is_file() {
            let (flen, dig) = sha256_file(&p)
                .map_err(|e| CoreError::IoError(format!("hash {}: {e}", p.display())))?;
            let hex = hex_lower(&dig);
            agg_hasher.update(fname.as_bytes());
            agg_hasher.update(b"\0");
            agg_hasher.update(&flen.to_le_bytes());
            agg_hasher.update(hex.as_bytes());
            agg_hasher.update(b"\n");
            if fname == PREDICTOR_SAFETENSORS_FILE {
                let tcount = inspect_safetensors_shard_headers(&st_path)
                    .map(|ents| ents.len())
                    .unwrap_or(0);
                shards.push(BoundShardInfo {
                    shard_idx: 0,
                    relative_name: fname.to_string(),
                    path: p,
                    byte_len: flen,
                    sha256_hex: hex,
                    tensor_count: tcount,
                });
            }
        }
    }
    let aggregate_content_sha256 = agg_hasher.finalize_hex();

    let parseable = dir.join(PREDICTOR_MANIFEST_FILE).is_file()
        && fs::read_to_string(dir.join(PREDICTOR_MANIFEST_FILE)).is_ok_and(|s| {
            serde_json::from_str::<tensvode_model_jam::JamPredictorManifest>(&s).is_ok()
        });

    let loaded_res = JamStandaloneBundle::load_verified(dir);
    let (hidden_dim, num_layers, decl_ctx, loaded_prof, bindable) = match loaded_res {
        Ok(ref bundle) => {
            for entry in &bundle.tensor_index {
                tensors.push(ArtifactTensorInfo {
                    name: entry.name.clone(),
                    shape: entry.shape.clone(),
                    dtype_label: entry.dtype.clone(),
                    byte_len: (entry.elements * 4) as u64,
                });
            }
            (
                Some(bundle.manifest.config.dim),
                Some(bundle.manifest.config.depth),
                Some(bundle.manifest.config.context_length),
                bundle.manifest.profile.clone(),
                true,
            )
        }
        Err(e) => {
            missing_reasons.push(format!("standalone JAM bundle verification failed: {e}"));
            (
                Some(384),
                Some(6),
                Some(12),
                PINNED_JAM_PROFILE_ID.to_string(),
                false,
            )
        }
    };

    for m in &missing_items {
        missing_reasons.push(format!("missing required bundle file: {m}"));
    }

    let four = FourStateArtifactReadiness {
        cache_ready: missing_items.is_empty() && bindable,
        parseable,
        bindable,
        executable: missing_items.is_empty() && bindable,
        missing_items,
    };
    let readiness = if four.executable {
        ArtifactReadiness::Executable
    } else {
        ArtifactReadiness::MetadataOnly
    };
    let mut md = BTreeMap::new();
    md.insert("architecture".to_string(), "JAM".to_string());
    md.insert(
        "artifact_readiness".to_string(),
        readiness.as_str().to_string(),
    );
    md.insert("profile".to_string(), loaded_prof);
    md.insert(
        "runtime_context_budget".to_string(),
        binder.runtime_context_budget.to_string(),
    );
    if let Some(ctx) = decl_ctx {
        md.insert("declared_context_len".to_string(), ctx.to_string());
    }
    four.write_into_metadata(&mut md);

    Ok(ArtifactInspectionReport {
        root_path: dir.to_path_buf(),
        format: "jam_predictor_v1".to_string(),
        family: ComposeFamilyId::JamWorldPredictor,
        model_name: path_model_name(dir, "jam.predictor"),
        readiness,
        hidden_dim,
        num_layers,
        vocab_size: None,
        declared_context_len: decl_ctx,
        runtime_context_budget: binder.runtime_context_budget,
        shard_count: shards.len(),
        shards,
        aggregate_content_sha256,
        tokenizer_sha256: None,
        chat_template_sha256: None,
        declared_tensor_count: tensors.len(),
        tensors,
        metadata: md,
        missing_reasons,
    })
}

fn inspect_standalone_jam_safetensors_file(
    binder: &StrictArtifactBinder,
    file: &Path,
) -> CoreResult<ArtifactInspectionReport> {
    let (flen, dig) = sha256_file(file)
        .map_err(|e| CoreError::IoError(format!("hash {}: {e}", file.display())))?;
    let hex = hex_lower(&dig);
    let entries = validate_safetensors_shard_strict(file, flen)?;
    let mut actual_specs: Vec<(String, Vec<usize>)> = entries
        .iter()
        .map(|e| (e.name.clone(), e.dims.clone()))
        .collect();
    actual_specs.sort_by(|a, b| a.0.cmp(&b.0));
    let matched_profile = PINNED_JAM_PROFILES
        .iter()
        .find(|p| expected_predictor_tensor_specs(&p.config) == actual_specs);
    let exact_schema = matched_profile.is_some();
    let cfg_ref = matched_profile.map_or_else(
        tensvode_model_jam::JamPredictorConfig::jam_libero_small,
        |p| p.config,
    );
    let tensors: Vec<ArtifactTensorInfo> = entries
        .iter()
        .map(|e| ArtifactTensorInfo {
            name: e.name.clone(),
            shape: e.dims.clone(),
            dtype_label: format!("{:?}", e.dtype),
            byte_len: e.byte_len,
        })
        .collect();
    let mut missing_items = vec![
        PREDICTOR_MANIFEST_FILE.to_string(),
        PREDICTOR_TENSOR_INDEX_FILE.to_string(),
    ];
    let mut missing_reasons = vec![
        "single SafeTensors file lacks predictor.json and tensor_index.json bundle metadata"
            .to_string(),
    ];
    if !exact_schema {
        missing_items.push("jam-tensor-schema-mismatch".to_string());
        missing_reasons.push(
            "SafeTensors tensor set does not match any pinned JAM predictor schema".to_string(),
        );
    }
    let four = FourStateArtifactReadiness {
        cache_ready: false,
        parseable: true,
        bindable: exact_schema,
        executable: false,
        missing_items,
    };
    let readiness = if exact_schema {
        ArtifactReadiness::TensorsBound
    } else {
        ArtifactReadiness::MetadataOnly
    };
    let mut md = BTreeMap::new();
    md.insert("architecture".to_string(), "JAM".to_string());
    md.insert(
        "artifact_readiness".to_string(),
        readiness.as_str().to_string(),
    );
    if let Some(p) = matched_profile {
        md.insert("profile".to_string(), p.profile_id.to_string());
    }
    md.insert(
        "runtime_context_budget".to_string(),
        binder.runtime_context_budget.to_string(),
    );
    four.write_into_metadata(&mut md);

    Ok(ArtifactInspectionReport {
        root_path: file.to_path_buf(),
        format: "jam_predictor_safetensors".to_string(),
        family: ComposeFamilyId::JamWorldPredictor,
        model_name: path_model_name(file, "predictor.safetensors"),
        readiness,
        hidden_dim: Some(cfg_ref.dim),
        num_layers: Some(cfg_ref.depth),
        vocab_size: None,
        declared_context_len: Some(cfg_ref.context_length),
        runtime_context_budget: binder.runtime_context_budget,
        shard_count: 1,
        shards: vec![BoundShardInfo {
            shard_idx: 0,
            relative_name: path_model_name(file, PREDICTOR_SAFETENSORS_FILE),
            path: file.to_path_buf(),
            byte_len: flen,
            sha256_hex: hex.clone(),
            tensor_count: tensors.len(),
        }],
        aggregate_content_sha256: hex,
        tokenizer_sha256: None,
        chat_template_sha256: None,
        declared_tensor_count: tensors.len(),
        tensors,
        metadata: md,
        missing_reasons,
    })
}

fn inspect_jam_source_snapshot(
    binder: &StrictArtifactBinder,
    path: &Path,
) -> CoreResult<ArtifactInspectionReport> {
    let (dir_opt, ckpt_path): (Option<&Path>, PathBuf) = if path.is_file() {
        (path.parent(), path.to_path_buf())
    } else {
        (Some(path), path.join("model.ckpt"))
    };

    let mut missing_items = Vec::new();
    let mut missing_reasons = Vec::new();
    let mut agg_entries: Vec<(String, u64, String)> = Vec::new();
    let mut cfg_parseable = false;

    if let Some(dir) = dir_opt {
        for req in ["config.json", "checkpoint_manifest.json"] {
            let p = dir.join(req);
            if p.is_file() {
                let (flen, dig) = sha256_file(&p)
                    .map_err(|e| CoreError::IoError(format!("hash {}: {e}", p.display())))?;
                agg_entries.push((req.to_string(), flen, hex_lower(&dig)));
                if req == "config.json"
                    && let Ok(txt) = fs::read_to_string(&p)
                    && parse_json_doc(&txt).is_ok()
                {
                    cfg_parseable = true;
                }
            } else {
                missing_items.push(req.to_string());
                missing_reasons.push(format!("missing required JAM file: {req}"));
            }
        }
    }

    let mut shards = Vec::new();
    let mut tensors = Vec::new();
    let mut ckpt_parseable = false;
    let mut ckpt_bindable = false;
    let mut ckpt_digest_ok = false;
    let mut detected_prof = lookup_pinned_jam_profile(PINNED_JAM_PROFILE_ID);
    let mut parsed_cfg = tensvode_model_jam::JamPredictorConfig::jam_libero_small();
    if let Some(dir) = dir_opt
        && let Ok(raw) = fs::read_to_string(dir.join("config.json"))
        && raw.contains("\"robotwin\"")
    {
        detected_prof = lookup_pinned_jam_profile("jam-robotwin-base");
        parsed_cfg = tensvode_model_jam::JamPredictorConfig::jam_robotwin_base();
    }

    if ckpt_path.is_file() {
        // D03 / F02: ALWAYS compute full-file SHA-256 on JAM checkpoints (never 192 KiB sampled!).
        let (flen, dig) = sha256_file(&ckpt_path)
            .map_err(|e| CoreError::IoError(format!("hash {}: {e}", ckpt_path.display())))?;
        let ckpt_hex = hex_lower(&dig);
        agg_entries.push(("model.ckpt".to_string(), flen, ckpt_hex.clone()));

        if let Some(spec) = lookup_pinned_jam_profile_by_ckpt(flen, &ckpt_hex) {
            ckpt_digest_ok = true;
            detected_prof = Some(spec);
            parsed_cfg = spec.config;
        } else {
            missing_reasons.push(format!(
                "model.ckpt failed pinned JAM-LIBERO-Small / JAM-RoboTwin-Base size/SHA-256 check (got {flen} B sha256={ckpt_hex})"
            ));
        }

        match inspect_jam_pytorch_ckpt(&ckpt_path, false) {
            Ok(parsed) => {
                parsed_cfg = parsed.config;
                if parsed.detected_profile.is_some() {
                    detected_prof = parsed.detected_profile;
                }
                ckpt_parseable = parsed.format_version == PINNED_JAM_FORMAT_VERSION;
                let expected = expected_predictor_tensor_specs(&parsed_cfg);
                let mut got = Vec::new();
                for (k, tref) in &parsed.ema_tensors {
                    if let Some(stripped) = k.strip_prefix("predictor.") {
                        let elems = tref.element_count().unwrap_or(0);
                        got.push((stripped.to_string(), tref.shape.clone()));
                        tensors.push(ArtifactTensorInfo {
                            name: stripped.to_string(),
                            shape: tref.shape.clone(),
                            dtype_label: "F32".to_string(),
                            byte_len: (elems * 4) as u64,
                        });
                    }
                }
                got.sort_by(|a, b| a.0.cmp(&b.0));
                ckpt_bindable = ckpt_parseable && ckpt_digest_ok && got == expected;
                if !ckpt_bindable {
                    missing_reasons.push(
                        "JAM model.ckpt predictor tensor closure did not match profile schema or pinned digest"
                            .to_string(),
                    );
                }
                shards.push(BoundShardInfo {
                    shard_idx: 0,
                    relative_name: "model.ckpt".to_string(),
                    path: ckpt_path.clone(),
                    byte_len: flen,
                    sha256_hex: ckpt_hex,
                    tensor_count: parsed.ema_tensors.len(),
                });
            }
            Err(e) => {
                missing_reasons.push(format!("JAM model.ckpt pure-Rust parse failed: {e}"));
                shards.push(BoundShardInfo {
                    shard_idx: 0,
                    relative_name: "model.ckpt".to_string(),
                    path: ckpt_path.clone(),
                    byte_len: flen,
                    sha256_hex: ckpt_hex,
                    tensor_count: 0,
                });
            }
        }
    } else {
        missing_items.push("model.ckpt".to_string());
        missing_reasons.push("missing required JAM file: model.ckpt".to_string());
    }

    agg_entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut agg_hasher = Sha256Stream::new();
    agg_hasher.update(b"tensvode-jam-source-v2\n");
    for (name, len, hex) in &agg_entries {
        agg_hasher.update(name.as_bytes());
        agg_hasher.update(b"\0");
        agg_hasher.update(&len.to_le_bytes());
        agg_hasher.update(hex.as_bytes());
        agg_hasher.update(b"\n");
    }
    let aggregate_content_sha256 = agg_hasher.finalize_hex();

    let cache_ready = missing_items.is_empty() && ckpt_digest_ok && ckpt_bindable;
    let parseable = if path.is_file() {
        ckpt_parseable
    } else {
        cfg_parseable || ckpt_parseable
    };
    let four = FourStateArtifactReadiness {
        cache_ready,
        parseable,
        bindable: ckpt_bindable,
        // Raw PyTorch `.ckpt` is offline-materializable only (zero runtime pickle execution!).
        executable: false,
        missing_items,
    };
    let readiness = if ckpt_bindable && cache_ready {
        ArtifactReadiness::TensorsBound
    } else {
        ArtifactReadiness::MetadataOnly
    };

    let (prof_id, w_repo, w_rev, card_url, lic_note) = match detected_prof {
        Some(p) => (
            p.profile_id,
            p.weights_repo,
            p.weights_revision,
            p.model_card_url,
            p.license_note,
        ),
        None => (
            PINNED_JAM_PROFILE_ID,
            PINNED_JAM_WEIGHTS_REPO,
            PINNED_JAM_WEIGHTS_REVISION,
            JAM_MODEL_CARD_URL,
            JAM_LICENSE_NOTE,
        ),
    };
    let mut md = BTreeMap::new();
    md.insert("architecture".to_string(), "JAM".to_string());
    md.insert(
        "artifact_readiness".to_string(),
        readiness.as_str().to_string(),
    );
    md.insert("profile".to_string(), prof_id.to_string());
    md.insert(
        "declared_context_len".to_string(),
        parsed_cfg.context_length.to_string(),
    );
    md.insert("hidden_dim".to_string(), parsed_cfg.dim.to_string());
    md.insert("num_layers".to_string(), parsed_cfg.depth.to_string());
    md.insert(
        "upstream_code_repo".to_string(),
        PINNED_JAM_CODE_REPO.to_string(),
    );
    md.insert(
        "upstream_code_revision".to_string(),
        PINNED_JAM_CODE_REVISION.to_string(),
    );
    md.insert("upstream_weights_repo".to_string(), w_repo.to_string());
    md.insert("upstream_weights_revision".to_string(), w_rev.to_string());
    md.insert("model_card_url".to_string(), card_url.to_string());
    md.insert("license_attribution".to_string(), lic_note.to_string());
    md.insert(
        "runtime_context_budget".to_string(),
        binder.runtime_context_budget.to_string(),
    );
    md.insert(
        "execution_gate_note".to_string(),
        "materialize jam.predictor (tv-jam-predictor/v1) via `tv component materialize` for zero-pickle runtime execution".to_string(),
    );
    four.write_into_metadata(&mut md);

    Ok(ArtifactInspectionReport {
        root_path: path.to_path_buf(),
        format: "jam_pytorch_ckpt_v2".to_string(),
        family: ComposeFamilyId::JamWorldPredictor,
        model_name: path_model_name(path, prof_id),
        readiness,
        hidden_dim: Some(parsed_cfg.dim),
        num_layers: Some(parsed_cfg.depth),
        vocab_size: None,
        declared_context_len: Some(parsed_cfg.context_length),
        runtime_context_budget: binder.runtime_context_budget,
        shard_count: shards.len(),
        shards,
        aggregate_content_sha256,
        tokenizer_sha256: None,
        chat_template_sha256: None,
        declared_tensor_count: tensors.len(),
        tensors,
        metadata: md,
        missing_reasons,
    })
}

pub(crate) fn bind_jam_artifact_strict(
    binder: &StrictArtifactBinder,
    path: &Path,
) -> CoreResult<BoundArtifact> {
    if path.is_dir() && path.join(PREDICTOR_MANIFEST_FILE).is_file() {
        let bundle = JamStandaloneBundle::load_verified(path)?;
        let st_path = path.join(PREDICTOR_SAFETENSORS_FILE);
        let (flen, st_dig) = sha256_file(&st_path)
            .map_err(|e| CoreError::IoError(format!("hash {}: {e}", st_path.display())))?;
        let st_hex = hex_lower(&st_dig);
        let entries = validate_safetensors_shard_strict(&st_path, flen)?;
        let mut bound_tensors = BTreeMap::new();
        let mut weight_bindings = Vec::new();
        for ent in &entries {
            let t_dig = hash_file_range_sha256(&st_path, ent.file_offset, ent.byte_len)?;
            let rec = BoundTensorRecord {
                name: ent.name.clone(),
                shard_idx: 0,
                shard_path: st_path.clone(),
                byte_offset: ent.file_offset,
                byte_len: ent.byte_len,
                dtype: DType::FP32,
                layout_id: "safetensors_FP32".to_string(),
                dims: ent.dims.clone(),
                content_sha256: t_dig,
            };
            weight_bindings.push(rec.to_weight_byte_binding());
            bound_tensors.insert(ent.name.clone(), rec);
        }
        let report = inspect_jam_predictor_bundle_dir(binder, path)?;
        return Ok(BoundArtifact {
            root_path: path.to_path_buf(),
            format: "jam_predictor_v1".to_string(),
            family: ComposeFamilyId::JamWorldPredictor,
            model_name: path_model_name(path, "jam.predictor"),
            readiness: ArtifactReadiness::Executable,
            hidden_dim: bundle.manifest.config.dim,
            num_layers: bundle.manifest.config.depth,
            vocab_size: 0,
            declared_context_len: Some(bundle.manifest.config.context_length),
            runtime_context_budget: binder.runtime_context_budget,
            shards: vec![BoundShardInfo {
                shard_idx: 0,
                relative_name: PREDICTOR_SAFETENSORS_FILE.to_string(),
                path: st_path,
                byte_len: flen,
                sha256_hex: st_hex,
                tensor_count: entries.len(),
            }],
            aggregate_content_sha256: report.aggregate_content_sha256,
            tokenizer_sha256: sha256_hex(b"tv-jam-continuous-latent-384-v1"),
            tokenizer_vocab_size: 0,
            chat_template_sha256: None,
            tensors: bound_tensors,
            weight_bindings,
            metadata: report.metadata,
        });
    }

    // Raw JAM `.ckpt` snapshot directory or file
    let report = inspect_jam_source_snapshot(binder, path)?;
    if report.metadata.get("cache_ready").map(String::as_str) != Some("true")
        || report.metadata.get("bindable").map(String::as_str) != Some("true")
    {
        return Err(CoreError::ArtifactVerify(
            "JAM source snapshot is incomplete or failed full-file SHA-256 / 129-tensor binding check",
        ));
    }
    if binder.require_executable_family {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::FamilyUnsupported,
            &report.aggregate_content_sha256,
            None,
            Some("format".to_string()),
            "jam_predictor_v1 (materialized SafeTensors)",
            "jam_pytorch_ckpt_v2 (raw PyTorch .ckpt)",
            "materialize jam.predictor via `tv component materialize --component jam.predictor` before runtime execution",
        )));
    }

    let ckpt_path = if path.is_file() {
        path.to_path_buf()
    } else {
        path.join("model.ckpt")
    };
    let parsed = inspect_jam_pytorch_ckpt(&ckpt_path, false)?;
    let mut bound_tensors = BTreeMap::new();
    let mut weight_bindings = Vec::new();
    for (k, tref) in &parsed.ema_tensors {
        if let Some(stripped) = k.strip_prefix("predictor.") {
            let elems = tref.element_count()?;
            let rec = BoundTensorRecord {
                name: stripped.to_string(),
                shard_idx: 0,
                shard_path: ckpt_path.clone(),
                byte_offset: (tref.storage_offset * 4) as u64,
                byte_len: (elems * 4) as u64,
                dtype: DType::FP32,
                layout_id: "jam_ckpt_zip_FP32".to_string(),
                dims: tref.shape.clone(),
                content_sha256: sha256_hex(
                    format!("{}:{}:{elems}", tref.archive_key, tref.storage_offset).as_bytes(),
                ),
            };
            weight_bindings.push(rec.to_weight_byte_binding());
            bound_tensors.insert(stripped.to_string(), rec);
        }
    }
    Ok(BoundArtifact {
        root_path: path.to_path_buf(),
        format: "jam_pytorch_ckpt_v2".to_string(),
        family: ComposeFamilyId::JamWorldPredictor,
        model_name: report.model_name,
        readiness: ArtifactReadiness::TensorsBound,
        hidden_dim: 384,
        num_layers: 6,
        vocab_size: 0,
        declared_context_len: Some(12),
        runtime_context_budget: binder.runtime_context_budget,
        shards: report.shards,
        aggregate_content_sha256: report.aggregate_content_sha256,
        tokenizer_sha256: sha256_hex(b"tv-jam-continuous-latent-384-v1"),
        tokenizer_vocab_size: 0,
        chat_template_sha256: None,
        tensors: bound_tensors,
        weight_bindings,
        metadata: report.metadata,
    })
}
