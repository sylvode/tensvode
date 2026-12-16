//! `TVQPACK` v1.0 (`quant.manifest.json`) strict inspection, full Merkle-verified binding,
//! and ambiguous mixed-directory refusal (`Q19`, §7.1, §7.2).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use tensvode_backend_core::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_model_config::loop_models::GenericModelFamily;
use tensvode_model_ir::{ArtifactTensorInfo, ComposeFamilyId, ct_eq};
use tensvode_quant_pack::{ENGRAM_PAGES_CAPABILITY, MANIFEST_REL_PATH, VerifiedPackageHandle};

use crate::artifact_binder::{
    ArtifactInspectionReport, ArtifactReadiness, BoundArtifact, BoundShardInfo, BoundTensorRecord,
    StrictArtifactBinder,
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
    if lower.contains("deepseek-v4.1")
        || lower.contains("deepseek_v41")
        || lower.contains("deepseekv41")
    {
        return (
            ComposeFamilyId::ExternalOpaque("deepseek_v41_flash".to_string()),
            true,
        );
    }
    if lower.contains("deepseek_v4") || lower.contains("deepseek-v4") {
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

    Ok(ArtifactInspectionReport {
        root_path: dir.to_path_buf(),
        format: "tvqpack".to_string(),
        family,
        model_name: manifest.model_family.clone(),
        readiness,
        hidden_dim: None,
        num_layers: None,
        vocab_size: None,
        declared_context_len: None,
        runtime_context_budget: binder.runtime_context_budget,
        shard_count: shards.len(),
        shards,
        aggregate_content_sha256: handle.root_digest().to_hex(),
        tokenizer_sha256: Some(manifest.binding_id.to_hex()),
        chat_template_sha256: None,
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

    let tokenizer_sha256 = manifest.binding_id.to_hex();
    if let Some(ref expected) = binder.expected_tokenizer_sha256
        && !ct_eq(tokenizer_sha256.as_bytes(), expected.as_bytes())
    {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "StrictArtifactBinder::bind_tvqpack_strict",
            "TVQPACK expected_tokenizer_sha256 mismatch",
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
        hidden_dim: 0,
        num_layers: 0,
        vocab_size: 0,
        declared_context_len: None,
        runtime_context_budget: binder.runtime_context_budget,
        shards,
        aggregate_content_sha256: handle.root_digest().to_hex(),
        tokenizer_sha256,
        tokenizer_vocab_size: 0,
        chat_template_sha256: None,
        tensors,
        weight_bindings,
        metadata,
    })
}
