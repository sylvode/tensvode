//! `TVQPACK` v1.0 (`quant.manifest.json`) strict inspection, full Merkle-verified binding,
//! and ambiguous mixed-directory refusal (`Q19`, §7.1, §7.2).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

use tensvode_backend_core::DType;
use tensvode_core_config::parse_json_doc;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_model_config::loop_models::GenericModelFamily;
use tensvode_model_ir::{ArtifactTensorInfo, ComposeFamilyId, ct_eq};
use tensvode_quant_pack::{
    ENGRAM_PAGES_CAPABILITY, MANIFEST_REL_PATH, SegmentRole, VerifiedPackageHandle,
    open_safe_file_under,
};

use crate::artifact_binder::{
    ArtifactInspectionReport, ArtifactReadiness, BoundArtifact, BoundShardInfo, BoundTensorRecord,
    StrictArtifactBinder, extract_hf_chat_template_digest, extract_hf_real_tokenizer_digest,
    parse_hf_config_fields,
};

/// Default `TVQPACK` v1.0 capabilities supported by `tensvode-engine-builder`.
pub const DEFAULT_TVQPACK_CAPABILITIES: &[&str] = &[
    ENGRAM_PAGES_CAPABILITY,
    "tv.ds41.text.v1",
    "tv.ds41.dspark.v1",
    "tv.ds41.vision.v1",
    "tv.ds_ih4_swar_v1",
    "tv.ds_pair_v1",
    "tv.ds_mxfp4_v1",
    "tv.sym_int4_v1",
    "ggml.q4_k_v1",
    "tv.nvfp4.g16_e4m3_global_v1",
];

/// Returns the default supported `TVQPACK` capability set.
#[must_use]
pub fn default_tvqpack_capabilities() -> BTreeSet<String> {
    DEFAULT_TVQPACK_CAPABILITIES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Refuses ambiguous mixed-format directories without guessing (`Q19`, `AmbiguousLegacy` exit 51).
pub(crate) fn check_ambiguous_artifact_dir(
    dir: &Path,
    has_tvqpack: bool,
    has_gguf: bool,
    has_safetensors: bool,
    has_hf_config: bool,
) -> CoreResult<()> {
    if has_tvqpack && (has_gguf || has_safetensors || has_hf_config) {
        return Err(CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            "StrictArtifactBinder",
            format!(
                "ambiguous mixed artifact directory `{}` contains `{MANIFEST_REL_PATH}` alongside GGUF/SafeTensors/config.json; refusing to guess format",
                dir.display()
            ),
        ));
    }
    if has_gguf && has_safetensors {
        return Err(CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            "StrictArtifactBinder",
            format!(
                "ambiguous mixed artifact directory `{}` contains both .gguf and .safetensors shards; refusing to guess format",
                dir.display()
            ),
        ));
    }
    if !has_tvqpack && !has_gguf && !has_hf_config && has_safetensors {
        return Err(CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            "StrictArtifactBinder",
            format!(
                "ambiguous directory `{}` contains raw .safetensors shards without config.json or `{MANIFEST_REL_PATH}`; refusing to guess format",
                dir.display()
            ),
        ));
    }
    Ok(())
}

fn classify_tvqpack_family(model_family: &str) -> (ComposeFamilyId, bool) {
    let lower = model_family.trim().to_ascii_lowercase();
    let is_ds41_token = |needle: &str| {
        lower.match_indices(needle).any(|(idx, _)| {
            let after = lower.as_bytes().get(idx + needle.len()).copied();
            !matches!(after, Some(b'0'..=b'9'))
        })
    };
    if is_ds41_token("deepseek-v4.1")
        || is_ds41_token("deepseek-v41")
        || is_ds41_token("deepseek_v41")
        || is_ds41_token("deepseekv41")
    {
        return (ComposeFamilyId::DeepSeekV41Flash, true);
    }
    if lower.contains("deepseek_v4")
        || lower.contains("deepseek-v4")
        || lower.contains("deepseek v4")
    {
        return (ComposeFamilyId::ExternalOpaque(lower), false);
    }
    if lower.contains("qwen4") {
        return (ComposeFamilyId::Qwen4Production, true);
    }
    if lower.contains("inkling2") {
        return (ComposeFamilyId::Inkling2Fixed, true);
    }
    if lower.contains("gemma3") || lower.contains("translategemma") {
        return (ComposeFamilyId::Generic(GenericModelFamily::Gemma3), true);
    }
    if lower.contains("mistral") {
        return (ComposeFamilyId::Generic(GenericModelFamily::Mistral), true);
    }
    if lower.contains("qwen3_moe") || lower.contains("qwen3moe") {
        return (ComposeFamilyId::Generic(GenericModelFamily::Qwen3MoE), true);
    }
    if lower.contains("llama") || lower.contains("qwen2") || lower.contains("qwen3") {
        return (ComposeFamilyId::DenseHf, true);
    }
    (ComposeFamilyId::ExternalOpaque(lower), false)
}

#[derive(Default)]
struct TvqPackAssetMeta {
    hidden_dim: Option<usize>,
    num_layers: Option<usize>,
    vocab_size: Option<usize>,
    declared_context_len: Option<usize>,
    tokenizer_sha256: Option<String>,
    tokenizer_vocab_size: usize,
    chat_template_sha256: Option<String>,
}

fn load_tvqpack_assets(dir: &Path, handle: &VerifiedPackageHandle) -> CoreResult<TvqPackAssetMeta> {
    let mut meta = TvqPackAssetMeta::default();
    let assets_dir = dir.join("assets");
    if assets_dir.is_dir() {
        if let Ok(mut cfg_file) = open_safe_file_under(dir, "assets/config.json") {
            let mut raw = String::new();
            if cfg_file.read_to_string(&mut raw).is_ok()
                && let Ok(doc) = parse_json_doc(&raw)
            {
                let parsed = parse_hf_config_fields(&doc);
                meta.hidden_dim = parsed.hidden_dim;
                meta.num_layers = parsed.num_layers;
                meta.vocab_size = parsed.vocab_size;
                meta.declared_context_len = parsed.declared_context_len;
            }
        }
        if let Ok((tok_sha, tok_vocab)) = extract_hf_real_tokenizer_digest(&assets_dir) {
            meta.tokenizer_sha256 = tok_sha;
            meta.tokenizer_vocab_size = tok_vocab.unwrap_or(0);
        }
        if let Ok(tmpl_sha) = extract_hf_chat_template_digest(&assets_dir) {
            meta.chat_template_sha256 = tmpl_sha;
        }
    }
    // Fallback to an authentic bundled TokenMap segment digest (never spoof manifest.binding_id!).
    if meta.tokenizer_sha256.is_none() {
        if let Some(rec) = handle
            .qidx()
            .records()
            .iter()
            .find(|r| r.role == SegmentRole::TokenMap)
        {
            meta.tokenizer_sha256 = Some(rec.content_sha256.to_hex());
        }
    }
    if meta.num_layers.is_none() {
        let mut max_layer: Option<usize> = None;
        for rec in handle.qidx().records() {
            for prefix in ["layers.", "model.layers.", "blk."] {
                if let Some(rest) = rec.param_key_id.strip_prefix(prefix)
                    && let Some((num_str, _)) = rest.split_once('.')
                    && let Ok(l) = num_str.parse::<usize>()
                {
                    max_layer = Some(max_layer.map_or(l, |cur| cur.max(l)));
                }
            }
        }
        meta.num_layers = max_layer.map(|m| m + 1);
    }
    Ok(meta)
}

/// Inspects a `TVQPACK` v1.0 directory using strict manifest, capability, `.qidx`, and Merkle header
/// verification (`Q19`).
pub(crate) fn inspect_tvqpack_strict(
    binder: &StrictArtifactBinder,
    dir: &Path,
) -> CoreResult<ArtifactInspectionReport> {
    let caps = default_tvqpack_capabilities();
    let trusted = BTreeMap::new();
    let handle = VerifiedPackageHandle::open_and_verify(dir, &caps, &trusted, false)?;
    let manifest = handle.manifest();
    let (family, is_exec_family) = classify_tvqpack_family(&manifest.model_family);

    let mut per_shard_counts: BTreeMap<u64, usize> = BTreeMap::new();
    let mut tensors = Vec::with_capacity(handle.qidx().records().len());
    for rec in handle.qidx().records() {
        *per_shard_counts.entry(rec.shard_id).or_insert(0) += 1;
        tensors.push(ArtifactTensorInfo {
            name: format!("{}#{}", rec.param_key_id, rec.part),
            shape: vec![rec.payload_bytes as usize],
            dtype_label: format!("tvqpack:{:?}", rec.role),
            byte_len: rec.payload_bytes,
        });
    }

    let mut shards = Vec::with_capacity(manifest.shards.len());
    for (idx, shard) in manifest.shards.iter().enumerate() {
        shards.push(BoundShardInfo {
            shard_idx: idx,
            relative_name: shard.relative_path.clone(),
            path: dir.join(&shard.relative_path),
            byte_len: shard.byte_len,
            sha256_hex: shard.merkle_root_4m.to_hex(),
            tensor_count: per_shard_counts.get(&shard.shard_id).copied().unwrap_or(0),
        });
    }

    let mut missing_reasons = Vec::new();
    if shards.is_empty() {
        missing_reasons.push("TVQPACK manifest declares zero shards".to_string());
    }
    if tensors.is_empty() && manifest.engram_page_tables.is_empty() {
        missing_reasons.push("TVQPACK .qidx contains zero segment records".to_string());
    }

    let readiness = if !missing_reasons.is_empty() {
        ArtifactReadiness::MetadataOnly
    } else if is_exec_family {
        ArtifactReadiness::Executable
    } else {
        ArtifactReadiness::TensorsBound
    };

    let mut metadata = BTreeMap::new();
    metadata.insert("model_family".to_string(), manifest.model_family.clone());
    metadata.insert(
        "source_model_rev".to_string(),
        manifest.source_model_rev.clone(),
    );
    metadata.insert("graph_ref".to_string(), manifest.graph_ref.to_hex());
    metadata.insert("binding_id".to_string(), manifest.binding_id.to_hex());
    metadata.insert("root_digest".to_string(), handle.root_digest().to_hex());
    metadata.insert(
        "artifact_readiness".to_string(),
        readiness.as_str().to_string(),
    );
    metadata.insert(
        "runtime_context_budget".to_string(),
        binder.runtime_context_budget.to_string(),
    );
    metadata.insert(
        "excluded_branches".to_string(),
        manifest.excluded_branches.join(","),
    );
    metadata.insert(
        "required_capabilities".to_string(),
        manifest.required_capabilities.join(","),
    );

    let asset_meta = load_tvqpack_assets(dir, &handle)?;
    Ok(ArtifactInspectionReport {
        root_path: dir.to_path_buf(),
        format: "tvqpack".to_string(),
        family,
        model_name: manifest.model_family.clone(),
        readiness,
        hidden_dim: asset_meta.hidden_dim,
        num_layers: asset_meta.num_layers,
        vocab_size: asset_meta.vocab_size,
        declared_context_len: asset_meta.declared_context_len,
        runtime_context_budget: binder.runtime_context_budget,
        shard_count: shards.len(),
        shards,
        aggregate_content_sha256: handle.root_digest().to_hex(),
        tokenizer_sha256: asset_meta.tokenizer_sha256,
        chat_template_sha256: asset_meta.chat_template_sha256,
        declared_tensor_count: tensors.len(),
        tensors,
        metadata,
        missing_reasons,
    })
}

/// Strictly binds a `TVQPACK` v1.0 directory after full offline 4 MiB shard and Engram small-page
/// Merkle verification (`Q19`).
pub(crate) fn bind_tvqpack_strict(
    binder: &StrictArtifactBinder,
    dir: &Path,
) -> CoreResult<BoundArtifact> {
    let caps = default_tvqpack_capabilities();
    let trusted = BTreeMap::new();
    let handle = VerifiedPackageHandle::open_and_verify(dir, &caps, &trusted, false)?;
    handle.verify_all_shards_full(None)?;

    let manifest = handle.manifest();
    let (family, is_exec_family) = classify_tvqpack_family(&manifest.model_family);
    if binder.require_executable_family && !is_exec_family {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "StrictArtifactBinder::bind_tvqpack_strict",
            format!(
                "TVQPACK model_family `{}` is not executable under require_executable_family=true",
                manifest.model_family
            ),
        ));
    }
    if manifest.shards.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "StrictArtifactBinder::bind_tvqpack_strict",
            "TVQPACK package contains zero weight/table shards",
        ));
    }

    let asset_meta = load_tvqpack_assets(dir, &handle)?;
    let tokenizer_sha256 = asset_meta.tokenizer_sha256.clone().unwrap_or_default();
    if let Some(ref expected) = binder.expected_tokenizer_sha256
        && (tokenizer_sha256.is_empty() || !ct_eq(tokenizer_sha256.as_bytes(), expected.as_bytes()))
    {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "StrictArtifactBinder::bind_tvqpack_strict",
            "TVQPACK expected_tokenizer_sha256 missing or mismatch",
        ));
    }

    let shard_lookup: BTreeMap<u64, (usize, String)> = manifest
        .shards
        .iter()
        .enumerate()
        .map(|(i, s)| (s.shard_id, (i, s.relative_path.clone())))
        .collect();

    let mut per_shard_counts: BTreeMap<u64, usize> = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut weight_bindings = Vec::with_capacity(handle.qidx().records().len());

    for rec in handle.qidx().records() {
        let (shard_idx, rel_path) = shard_lookup.get(&rec.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "StrictArtifactBinder::bind_tvqpack_strict",
                format!("segment references unknown shard_id {}", rec.shard_id),
            )
        })?;
        *per_shard_counts.entry(rec.shard_id).or_insert(0) += 1;
        let name = format!("{}#{}", rec.param_key_id, rec.part);
        let bound_rec = BoundTensorRecord {
            name: name.clone(),
            shard_idx: *shard_idx,
            shard_path: dir.join(rel_path),
            byte_offset: rec.offset_bytes,
            byte_len: rec.payload_bytes,
            dtype: DType::INT8,
            layout_id: format!("tvqpack:{:?}:s{}", rec.role, rec.stage),
            dims: vec![rec.payload_bytes as usize],
            content_sha256: rec.content_sha256.to_hex(),
        };
        weight_bindings.push(bound_rec.to_weight_byte_binding());
        tensors.insert(name, bound_rec);
    }

    let mut shards = Vec::with_capacity(manifest.shards.len());
    for (idx, shard) in manifest.shards.iter().enumerate() {
        shards.push(BoundShardInfo {
            shard_idx: idx,
            relative_name: shard.relative_path.clone(),
            path: dir.join(&shard.relative_path),
            byte_len: shard.byte_len,
            sha256_hex: shard.merkle_root_4m.to_hex(),
            tensor_count: per_shard_counts.get(&shard.shard_id).copied().unwrap_or(0),
        });
    }

    let readiness = if is_exec_family {
        ArtifactReadiness::Executable
    } else {
        ArtifactReadiness::TensorsBound
    };

    let mut metadata = BTreeMap::new();
    metadata.insert("model_family".to_string(), manifest.model_family.clone());
    metadata.insert("graph_ref".to_string(), manifest.graph_ref.to_hex());
    metadata.insert("binding_id".to_string(), manifest.binding_id.to_hex());
    metadata.insert("root_digest".to_string(), handle.root_digest().to_hex());
    metadata.insert(
        "artifact_readiness".to_string(),
        readiness.as_str().to_string(),
    );
    metadata.insert(
        "excluded_branches".to_string(),
        manifest.excluded_branches.join(","),
    );

    Ok(BoundArtifact {
        root_path: dir.to_path_buf(),
        format: "tvqpack".to_string(),
        family,
        model_name: manifest.model_family.clone(),
        readiness,
        hidden_dim: asset_meta.hidden_dim.unwrap_or(0),
        num_layers: asset_meta.num_layers.unwrap_or(0),
        vocab_size: asset_meta.vocab_size.unwrap_or(0),
        declared_context_len: asset_meta.declared_context_len,
        runtime_context_budget: binder.runtime_context_budget,
        shards,
        aggregate_content_sha256: handle.root_digest().to_hex(),
        tokenizer_sha256,
        tokenizer_vocab_size: asset_meta.tokenizer_vocab_size,
        chat_template_sha256: asset_meta.chat_template_sha256,
        tensors,
        weight_bindings,
        metadata,
    })
}
