//! Materialized component bundle companion verification, independent inverse-patch completeness
//! derivation, parent payload/padding tracking, and strict reconstructed-parent reload checks
//! (`TV-01`, `TV-05`, `TV-15`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_engine_builder::{
    Qwen4ExpGgufEngine, Qwen4MemoryMode, StrictArtifactBinder, is_inkling2_loop_gguf,
    preflight_qwen4_gguf_strict,
};
use tensvode_model_ir::{canonical_doc_sha256, content_sha256_with_sidecar, sha256_hex};

use crate::component_cli::write_json_file;
use crate::component_gguf_rewrite::{
    ComponentInverseMode, ParsedGgufShard, parse_gguf_shard_header, parse_moe_expert_tensor_layer,
    read_gguf_kv_str, read_gguf_kv_usize,
};
use crate::component_safety::{
    OutputAliasGuard, ValidatedParentSelection, parse_expected_routed_layers_array,
    parse_unique_expert_ids, require_production_observed_provenance,
    verify_component_manifest_binding, verify_old_to_new_bijection,
};

/// Exact parent shard byte-size, trailing padding, file digest, and canonical tensor-payload
/// digest recorded during `materialize` for lossless `TV-15` reconstruction verification.
#[derive(Clone, Debug)]
pub(crate) struct ParentShardRecord {
    pub(crate) filename: String,
    pub(crate) parent_file_bytes: u64,
    pub(crate) parent_trailing_pad_bytes: u64,
    pub(crate) parent_trailing_bytes_hex: Option<String>,
    pub(crate) parent_file_sha256: String,
    pub(crate) parent_tensor_payload_sha256: String,
}

impl ParentShardRecord {
    pub(crate) fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert("filename".to_string(), DocValue::Str(self.filename.clone()));
        m.insert(
            "parent_file_bytes".to_string(),
            DocValue::Int(self.parent_file_bytes as i64),
        );
        m.insert(
            "parent_file_sha256".to_string(),
            DocValue::Str(self.parent_file_sha256.clone()),
        );
        m.insert(
            "parent_tensor_payload_sha256".to_string(),
            DocValue::Str(self.parent_tensor_payload_sha256.clone()),
        );
        m.insert(
            "parent_trailing_bytes_hex".to_string(),
            self.parent_trailing_bytes_hex
                .as_ref()
                .map_or(DocValue::Null, |h| DocValue::Str(h.clone())),
        );
        m.insert(
            "parent_trailing_pad_bytes".to_string(),
            DocValue::Int(self.parent_trailing_pad_bytes as i64),
        );
        DocValue::Table(m)
    }
}

/// Computes a deterministic canonical SHA-256 over a GGUF shard's effective tensor descriptors,
/// key MoE architecture metadata, and exact raw tensor bytes, independent of trailing file padding.
pub(crate) fn compute_gguf_tensor_payload_sha256(shard_path: &Path) -> CoreResult<String> {
    let parsed = parse_gguf_shard_header(shard_path)?;
    let mut f = File::open(shard_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", shard_path.display())))?;
    let mut tensor_entries = Vec::with_capacity(parsed.tensors.len());
    let mut chunk_buf = vec![0_u8; 4 * 1024 * 1024];

    for t in &parsed.tensors {
        let start = parsed
            .data_offset
            .checked_add(t.rel_offset)
            .ok_or(CoreError::InvalidLayout("GGUF tensor offset overflow"))?;
        f.seek(SeekFrom::Start(start))
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let mut remaining = t.byte_len;
        let mut chunk_digests = Vec::new();
        while remaining > 0 {
            let take = remaining.min(chunk_buf.len());
            f.read_exact(&mut chunk_buf[..take]).map_err(|_| {
                CoreError::ArtifactCorrupted("truncated GGUF tensor payload while hashing")
            })?;
            chunk_digests.push(DocValue::Str(sha256_hex(&chunk_buf[..take])));
            remaining -= take;
        }
        let mut tdoc = BTreeMap::new();
        tdoc.insert("byte_len".to_string(), DocValue::Int(t.byte_len as i64));
        tdoc.insert("chunks".to_string(), DocValue::Array(chunk_digests));
        tdoc.insert(
            "dims".to_string(),
            DocValue::Array(t.dims.iter().map(|&d| DocValue::Int(d as i64)).collect()),
        );
        tdoc.insert(
            "ggml_type".to_string(),
            DocValue::Int(i64::from(t.ggml_type)),
        );
        tdoc.insert("name".to_string(), DocValue::Str(t.name.clone()));
        tensor_entries.push(DocValue::Table(tdoc));
    }

    let arch = read_gguf_kv_str(&parsed.kvs, "general.architecture").unwrap_or_default();
    let expert_count = if arch.is_empty() {
        None
    } else {
        read_gguf_kv_usize(&parsed.kvs, &format!("{arch}.expert_count"))
    };
    let expert_used = if arch.is_empty() {
        None
    } else {
        read_gguf_kv_usize(&parsed.kvs, &format!("{arch}.expert_used_count"))
    };

    let mut doc = BTreeMap::new();
    doc.insert("architecture".to_string(), DocValue::Str(arch));
    doc.insert(
        "expert_count".to_string(),
        expert_count.map_or(DocValue::Null, |v| DocValue::Int(v as i64)),
    );
    doc.insert(
        "expert_used_count".to_string(),
        expert_used.map_or(DocValue::Null, |v| DocValue::Int(v as i64)),
    );
    doc.insert(
        "schema".to_string(),
        DocValue::Str("tv-gguf-tensor-payload/v1".to_string()),
    );
    doc.insert("tensors".to_string(), DocValue::Array(tensor_entries));
    Ok(canonical_doc_sha256(&DocValue::Table(doc)))
}

/// Aggregates per-shard canonical tensor payload SHA-256s in filename order.
#[must_use]
pub(crate) fn aggregate_tensor_payload_sha256(shard_payload_shas: &[(String, String)]) -> String {
    let mut m = BTreeMap::new();
    for (fname, sha) in shard_payload_shas {
        m.insert(fname.clone(), DocValue::Str(sha.clone()));
    }
    canonical_doc_sha256(&DocValue::Table(m))
}

/// Inspects a parent GGUF shard for exact byte length, trailing padding bytes, full-file SHA-256,
/// and canonical tensor-payload SHA-256 (`TV-15`).
pub(crate) fn inspect_parent_shard_record(
    shard: &ParsedGgufShard,
    filename: &str,
) -> CoreResult<ParentShardRecord> {
    let (parent_file_bytes, parent_file_sha256) = content_sha256_with_sidecar(&shard.path)?;
    let mut canonical_end = shard.data_offset;
    for t in &shard.tensors {
        let end = shard
            .data_offset
            .checked_add(t.rel_offset)
            .and_then(|v| v.checked_add(t.byte_len as u64))
            .ok_or(CoreError::InvalidLayout("GGUF tensor end offset overflow"))?;
        if end > canonical_end {
            canonical_end = end;
        }
    }
    if parent_file_bytes < canonical_end {
        return Err(CoreError::ArtifactCorrupted(
            "parent GGUF shard truncated before end of tensor payload",
        ));
    }
    let parent_trailing_pad_bytes = parent_file_bytes - canonical_end;
    let mut parent_trailing_bytes_hex = None;
    if parent_trailing_pad_bytes > 0 {
        let mut f = File::open(&shard.path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", shard.path.display())))?;
        f.seek(SeekFrom::Start(canonical_end))
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let mut remaining = parent_trailing_pad_bytes;
        let mut buf = vec![0_u8; 65_536];
        let mut all_zero = true;
        let mut captured = Vec::new();
        while remaining > 0 {
            let take = (remaining as usize).min(buf.len());
            f.read_exact(&mut buf[..take])
                .map_err(|e| CoreError::IoError(e.to_string()))?;
            if buf[..take].iter().any(|&b| b != 0) {
                all_zero = false;
            }
            if captured.len() + take <= 1024 * 1024 {
                captured.extend_from_slice(&buf[..take]);
            }
            remaining -= take as u64;
        }
        if !all_zero && captured.len() as u64 == parent_trailing_pad_bytes {
            parent_trailing_bytes_hex = Some(encode_lower_hex(&captured));
        }
    }
    let parent_tensor_payload_sha256 = compute_gguf_tensor_payload_sha256(&shard.path)?;
    Ok(ParentShardRecord {
        filename: filename.to_string(),
        parent_file_bytes,
        parent_trailing_pad_bytes,
        parent_trailing_bytes_hex,
        parent_file_sha256,
        parent_tensor_payload_sha256,
    })
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn decode_lower_hex(s: &str) -> CoreResult<Vec<u8>> {
    if s.len() % 2 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "odd-length hex string in parent_trailing_bytes_hex",
        ));
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i < bytes.len() {
        let hi = hex_nibble(bytes[i])?;
        let lo = hex_nibble(bytes[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> CoreResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CoreError::ArtifactCorrupted(
            "invalid hex character in parent_trailing_bytes_hex",
        )),
    }
}

/// Computes the deterministic sorted list of required bundle files for a given `inverse_mode`
/// (`TV-05`).
#[must_use]
pub(crate) fn required_bundle_files(
    shard_filenames: &[String],
    inverse_mode: ComponentInverseMode,
) -> Vec<String> {
    let mut set = BTreeSet::new();
    for s in shard_filenames {
        set.insert(s.clone());
    }
    set.insert("component_manifest.json".to_string());
    set.insert("rewrite_manifest.json".to_string());
    set.insert("surgery_map.json".to_string());
    match inverse_mode {
        ComponentInverseMode::SelfContained => {
            set.insert("inverse_patch.json".to_string());
            set.insert("inverse_removed_experts.bin".to_string());
        }
        ComponentInverseMode::ParentDependent => {
            set.insert("inverse_patch.json".to_string());
        }
        ComponentInverseMode::InferenceOnly => {}
    }
    set.into_iter().collect()
}

/// Verified companion files & parsed child GGUF headers for a materialized bundle (`TV-05`, `TV-15`).
pub(crate) struct VerifiedBundleCompanions {
    pub(crate) validated_selection: ValidatedParentSelection,
    pub(crate) surgery_map_sha256: String,
    pub(crate) component_manifest_sha256: String,
    pub(crate) required_files: Vec<String>,
    pub(crate) parsed_child_shards: Vec<(String, ParsedGgufShard)>,
}

fn check_safe_rel_name(name: &str, err_msg: &'static str) -> CoreResult<()> {
    if name.is_empty() || name.contains("..") || name.contains('/') || name.contains('\\') {
        return Err(CoreError::ArtifactVerify(err_msg));
    }
    Ok(())
}

/// Verifies shard digests, `required_files`, `surgery_map.json`, and `component_manifest.json`
/// (both SHA-256 and full internal semantic consistency) for a materialized bundle (`TV-05`).
pub(crate) fn verify_bundle_companions(
    bundle_dir: &Path,
    manifest_doc: &DocValue,
    inverse_mode: ComponentInverseMode,
    isolate_parent: bool,
) -> CoreResult<VerifiedBundleCompanions> {
    let shards = manifest_doc
        .get("shards")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing shards array",
        ))?;

    let mut shard_names = Vec::with_capacity(shards.len());
    let mut parsed_child_shards = Vec::with_capacity(shards.len());
    for s in shards {
        let fname = s
            .get("filename")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted("shard missing filename"))?;
        let expected_sha = s
            .get("sha256_hex")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted("shard missing sha256_hex"))?;
        check_safe_rel_name(
            fname,
            "PARENT_DEPENDENCY: unsafe shard filename in manifest",
        )?;
        let spath = bundle_dir.join(fname);
        if isolate_parent {
            let meta = fs::symlink_metadata(&spath).map_err(|_| {
                CoreError::ArtifactCorrupted("child GGUF shard missing or unreadable")
            })?;
            if meta.file_type().is_symlink() {
                return Err(CoreError::ArtifactVerify(
                    "PARENT_DEPENDENCY: symlink shard forbidden in --isolate-parent bundle",
                ));
            }
        }
        let (_, actual_sha) = content_sha256_with_sidecar(&spath)?;
        if actual_sha != expected_sha {
            return Err(CoreError::ArtifactCorrupted(
                "shard SHA-256 mismatch against rewrite_manifest.json",
            ));
        }
        let parsed = parse_gguf_shard_header(&spath)?;
        shard_names.push(fname.to_string());
        parsed_child_shards.push((fname.to_string(), parsed));
    }

    // Independently derive required files for this inverse_mode and verify manifest declaration
    // + on-disk presence.
    let expected_required = required_bundle_files(&shard_names, inverse_mode);
    let declared_required_arr = manifest_doc
        .get("required_files")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::ArtifactVerify(
            "REQUIRED_FILES_MISSING: rewrite_manifest.json missing required_files declaration",
        ))?;
    let mut declared_required_set = BTreeSet::new();
    for item in declared_required_arr {
        let rf = item.as_str().ok_or(CoreError::ArtifactVerify(
            "REQUIRED_FILES_INVALID: non-string entry in required_files",
        ))?;
        check_safe_rel_name(rf, "REQUIRED_FILES_INVALID: unsafe path in required_files")?;
        declared_required_set.insert(rf.to_string());
    }
    for req_file in &expected_required {
        if !declared_required_set.contains(req_file) {
            return Err(CoreError::ArtifactVerify(
                "REQUIRED_FILES_INCOMPLETE: rewrite_manifest.json required_files omits a mode-required companion file",
            ));
        }
    }
    for req_file in &declared_required_set {
        let p = bundle_dir.join(req_file);
        let meta = fs::symlink_metadata(&p).map_err(|_| {
            CoreError::ArtifactCorrupted(
                "REQUIRED_FILE_MISSING: declared required bundle file is missing",
            )
        })?;
        if isolate_parent && meta.file_type().is_symlink() {
            return Err(CoreError::ArtifactVerify(
                "PARENT_DEPENDENCY: required bundle file cannot be a symlink under --isolate-parent",
            ));
        }
        if !meta.file_type().is_file() {
            return Err(CoreError::ArtifactCorrupted(
                "REQUIRED_FILE_INVALID: declared required bundle entry is not a regular file",
            ));
        }
    }

    // Extract child GGUF architecture, new_expert_count, expert_used_count, and routed layers.
    let mut child_arch: Option<String> = None;
    for (_, ps) in &parsed_child_shards {
        if let Some(a) = read_gguf_kv_str(&ps.kvs, "general.architecture") {
            if !a.is_empty() {
                child_arch = Some(a);
                break;
            }
        }
    }
    let architecture = child_arch.ok_or(CoreError::ArtifactCorrupted(
        "child GGUF missing general.architecture",
    ))?;
    let manifest_arch = manifest_doc
        .get("architecture")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing architecture",
        ))?;
    if manifest_arch != architecture {
        return Err(CoreError::ArtifactVerify(
            "ARCHITECTURE_MISMATCH: rewrite_manifest architecture disagrees with child GGUF",
        ));
    }
    let mut child_new_e = None;
    let mut child_k = None;
    let mut child_routed_layers = BTreeSet::new();
    for (_, ps) in &parsed_child_shards {
        if child_new_e.is_none() {
            child_new_e = read_gguf_kv_usize(&ps.kvs, &format!("{architecture}.expert_count"));
        }
        if child_k.is_none() {
            child_k = read_gguf_kv_usize(&ps.kvs, &format!("{architecture}.expert_used_count"));
        }
        for t in &ps.tensors {
            if let Some((layer, _)) = parse_moe_expert_tensor_layer(&t.name) {
                child_routed_layers.insert(layer);
            }
        }
    }
    let child_new_e = child_new_e
        .filter(|&e| e > 0)
        .ok_or(CoreError::ArtifactCorrupted(
            "child GGUF missing positive expert_count",
        ))?;
    let child_k =
        child_k
            .filter(|&k| k > 0 && k <= child_new_e)
            .ok_or(CoreError::ArtifactCorrupted(
                "child GGUF missing valid expert_used_count",
            ))?;
    if child_routed_layers.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "child GGUF contains zero routed MoE layers",
        ));
    }

    let orig_expert_count = manifest_doc
        .get("orig_expert_count")
        .and_then(DocValue::as_usize)
        .filter(|&e| e >= child_new_e)
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing valid orig_expert_count",
        ))?;
    let new_expert_count = manifest_doc
        .get("new_expert_count")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing new_expert_count",
        ))?;
    if new_expert_count != child_new_e {
        return Err(CoreError::ArtifactVerify(
            "EXPERT_COUNT_MISMATCH: rewrite_manifest new_expert_count disagrees with child GGUF",
        ));
    }
    let parent_digest = manifest_doc
        .get("parent_digest")
        .and_then(DocValue::as_str)
        .map(str::trim)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or(CoreError::ArtifactVerify(
            "PARENT_DIGEST_MISSING: rewrite_manifest.json missing valid 64-hex parent_digest",
        ))?
        .to_ascii_lowercase();
    let manifest_selection_sha = manifest_doc
        .get("selection_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactVerify(
            "SELECTION_SHA_MISSING: rewrite_manifest.json missing selection_sha256",
        ))?;

    // 1. Verify `surgery_map.json` presence, SHA-256, and full semantic bijection consistency.
    let expected_sm_sha = manifest_doc
        .get("surgery_map_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactVerify(
            "SURGERY_MAP_DIGEST_MISSING: rewrite_manifest.json missing surgery_map_sha256",
        ))?;
    let sm_path = bundle_dir.join("surgery_map.json");
    let sm_bytes = fs::read(&sm_path).map_err(|_| {
        CoreError::ArtifactCorrupted(
            "SURGERY_MAP_MISSING: required companion file surgery_map.json is missing",
        )
    })?;
    let actual_sm_sha = sha256_hex(&sm_bytes);
    if !actual_sm_sha.eq_ignore_ascii_case(expected_sm_sha) {
        return Err(CoreError::ArtifactVerify(
            "SURGERY_MAP_CORRUPTED: surgery_map.json SHA-256 mismatch against rewrite_manifest.json",
        ));
    }
    let sm_str = std::str::from_utf8(&sm_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("surgery_map.json invalid UTF-8"))?;
    let sm_doc = parse_json_doc(sm_str)?;
    let validated_selection = validate_surgery_map_against_bundle(
        &sm_doc,
        manifest_doc,
        &architecture,
        &parent_digest,
        orig_expert_count,
        new_expert_count,
        child_k,
        &child_routed_layers,
        manifest_selection_sha,
    )?;

    // 2. Verify `component_manifest.json` presence, SHA-256, and full semantic binding.
    let expected_cm_sha = manifest_doc
        .get("component_manifest_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_DIGEST_MISSING: rewrite_manifest.json missing component_manifest_sha256",
        ))?;
    let cm_path = bundle_dir.join("component_manifest.json");
    let cm_bytes = fs::read(&cm_path).map_err(|_| {
        CoreError::ArtifactCorrupted(
            "COMPONENT_MANIFEST_MISSING: required companion file component_manifest.json is missing",
        )
    })?;
    let actual_cm_sha = sha256_hex(&cm_bytes);
    if !actual_cm_sha.eq_ignore_ascii_case(expected_cm_sha) {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_CORRUPTED: component_manifest.json SHA-256 mismatch against rewrite_manifest.json",
        ));
    }
    let cm_str = std::str::from_utf8(&cm_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("component_manifest.json invalid UTF-8"))?;
    let cm_doc = parse_json_doc(cm_str)?;
    verify_component_manifest_binding(&cm_doc, &validated_selection, Some(inverse_mode))?;

    Ok(VerifiedBundleCompanions {
        validated_selection,
        surgery_map_sha256: actual_sm_sha,
        component_manifest_sha256: actual_cm_sha,
        required_files: declared_required_set.into_iter().collect(),
        parsed_child_shards,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_surgery_map_against_bundle(
    sm_doc: &DocValue,
    manifest_doc: &DocValue,
    architecture: &str,
    parent_digest: &str,
    orig_expert_count: usize,
    new_expert_count: usize,
    child_k: usize,
    child_routed_layers: &BTreeSet<usize>,
    manifest_selection_sha: &str,
) -> CoreResult<ValidatedParentSelection> {
    require_production_observed_provenance(sm_doc, "selection")?;

    let sm_parent = sm_doc
        .get("parent_digest")
        .or_else(|| sm_doc.get("parent_sha256"))
        .and_then(DocValue::as_str)
        .map(str::trim)
        .ok_or(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map.json missing parent_digest",
        ))?;
    if !sm_parent.eq_ignore_ascii_case(parent_digest) {
        return Err(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map parent_digest disagrees with rewrite_manifest.json",
        ));
    }
    let sm_target = sm_doc
        .get("target_experts")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map.json missing target_experts",
        ))?;
    if sm_target != new_expert_count {
        return Err(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map target_experts disagrees with bundle expert count",
        ));
    }
    let sm_orig = sm_doc
        .get("e_original")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map.json missing e_original",
        ))?;
    if sm_orig != orig_expert_count {
        return Err(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map e_original disagrees with rewrite_manifest.json",
        ));
    }
    let sm_k = sm_doc
        .get("k")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map.json missing k",
        ))?;
    if sm_k != child_k {
        return Err(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map k disagrees with child GGUF expert_used_count",
        ));
    }

    let expected_layers_vec: Vec<usize> = child_routed_layers.iter().copied().collect();
    let sm_exp_val = sm_doc
        .get("expected_routed_layers")
        .ok_or(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map.json missing expected_routed_layers",
        ))?;
    let sm_exp_layers = parse_expected_routed_layers_array(sm_exp_val)?;
    if sm_exp_layers != expected_layers_vec {
        return Err(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map expected_routed_layers disagrees with child GGUF routed layers",
        ));
    }

    let manifest_lmaps = manifest_doc
        .get("layer_maps")
        .and_then(DocValue::as_table)
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing layer_maps",
        ))?;
    let sm_layers_tbl =
        sm_doc
            .get("layers")
            .and_then(DocValue::as_table)
            .ok_or(CoreError::ArtifactVerify(
                "SURGERY_MAP_MISMATCH: surgery_map.json missing layers table",
            ))?;
    if sm_layers_tbl.len() != child_routed_layers.len()
        || manifest_lmaps.len() != child_routed_layers.len()
    {
        return Err(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map or rewrite_manifest layer count disagrees with child GGUF",
        ));
    }

    let has_top_protected = sm_doc.get("protected").is_some();
    let top_protected =
        parse_unique_expert_ids(sm_doc.get("protected"), orig_expert_count, "protected")?;
    let top_protected_set: BTreeSet<usize> = top_protected.iter().copied().collect();

    let mut layer_maps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut old_to_new_maps: BTreeMap<usize, BTreeMap<usize, usize>> = BTreeMap::new();
    let mut layer_protected: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for &layer_idx in child_routed_layers {
        let lk = layer_idx.to_string();
        let lv = sm_layers_tbl.get(&lk).ok_or(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: child routed layer missing from surgery_map.json",
        ))?;
        let arr =
            lv.get("new_to_old")
                .and_then(DocValue::as_array)
                .ok_or(CoreError::ArtifactVerify(
                    "SURGERY_MAP_MISMATCH: surgery_map layer missing new_to_old",
                ))?;
        if arr.len() != new_expert_count {
            return Err(CoreError::ArtifactVerify(
                "SURGERY_MAP_MISMATCH: surgery_map new_to_old length disagrees with target_experts",
            ));
        }
        let mut new_to_old = Vec::with_capacity(arr.len());
        let mut expected_inv = BTreeMap::new();
        for (new_id, item) in arr.iter().enumerate() {
            let old_id = item.as_usize().ok_or(CoreError::ArtifactVerify(
                "SURGERY_MAP_MISMATCH: invalid expert ID in surgery_map new_to_old",
            ))?;
            if old_id >= orig_expert_count || expected_inv.insert(old_id, new_id).is_some() {
                return Err(CoreError::ArtifactVerify(
                    "SURGERY_MAP_MISMATCH: surgery_map new_to_old is not a valid bijection",
                ));
            }
            new_to_old.push(old_id);
        }

        // Cross-check against rewrite_manifest.json layer_maps!
        let man_arr = manifest_lmaps.get(&lk).and_then(DocValue::as_array).ok_or(
            CoreError::ArtifactVerify(
                "SURGERY_MAP_MISMATCH: layer missing from rewrite_manifest.json layer_maps",
            ),
        )?;
        let man_ids: Vec<usize> = man_arr
            .iter()
            .map(|v| {
                v.as_usize().ok_or(CoreError::ArtifactCorrupted(
                    "invalid expert id in rewrite_manifest layer_maps",
                ))
            })
            .collect::<CoreResult<Vec<_>>>()?;
        if man_ids != new_to_old {
            return Err(CoreError::ArtifactVerify(
                "SURGERY_MAP_MISMATCH: surgery_map layer mapping disagrees with rewrite_manifest layer_maps",
            ));
        }

        let old_to_new_val = lv.get("old_to_new").ok_or(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: surgery_map layer missing old_to_new",
        ))?;
        verify_old_to_new_bijection(old_to_new_val, &expected_inv, orig_expert_count)?;

        let layer_prot_opt = lv.get("protected");
        let layer_prot =
            parse_unique_expert_ids(layer_prot_opt, orig_expert_count, "layer.protected")?;
        let layer_prot_set: BTreeSet<usize> = layer_prot.iter().copied().collect();
        if has_top_protected && layer_prot_opt.is_some() && layer_prot_set != top_protected_set {
            return Err(CoreError::ArtifactVerify(
                "SURGERY_MAP_MISMATCH: per-layer protected set disagrees with top-level protected",
            ));
        }
        let effective_prot = if layer_prot_opt.is_some() {
            layer_prot
        } else {
            top_protected.clone()
        };
        for &pid in &effective_prot {
            if !expected_inv.contains_key(&pid) {
                return Err(CoreError::ArtifactVerify(
                    "SURGERY_MAP_MISMATCH: protected expert missing from surgery_map new_to_old",
                ));
            }
        }

        layer_maps.insert(layer_idx, new_to_old);
        old_to_new_maps.insert(layer_idx, expected_inv);
        layer_protected.insert(layer_idx, effective_prot);
    }

    let mut validated = ValidatedParentSelection {
        parent_digest: parent_digest.to_string(),
        architecture: architecture.to_string(),
        orig_expert_count,
        expert_used_count: child_k,
        target_experts: new_expert_count,
        protected: top_protected,
        layer_maps,
        old_to_new_maps,
        layer_protected,
        selection_sha256: String::new(),
    };
    let mut sel_canonical = BTreeMap::new();
    sel_canonical.insert(
        "e_original".to_string(),
        DocValue::Int(validated.orig_expert_count as i64),
    );
    sel_canonical.insert(
        "k".to_string(),
        DocValue::Int(validated.expert_used_count as i64),
    );
    sel_canonical.insert("layers".to_string(), validated.layer_selection_doc());
    sel_canonical.insert(
        "parent_digest".to_string(),
        DocValue::Str(validated.parent_digest.clone()),
    );
    sel_canonical.insert(
        "protected".to_string(),
        DocValue::Array(
            validated
                .protected
                .iter()
                .map(|&id| DocValue::Int(id as i64))
                .collect(),
        ),
    );
    sel_canonical.insert(
        "target_experts".to_string(),
        DocValue::Int(validated.target_experts as i64),
    );
    validated.selection_sha256 = sha256_hex(
        DocValue::Table(sel_canonical)
            .to_canonical_json()
            .as_bytes(),
    );
    if !validated
        .selection_sha256
        .eq_ignore_ascii_case(manifest_selection_sha)
    {
        return Err(CoreError::ArtifactVerify(
            "SURGERY_MAP_MISMATCH: recomputed surgery_map selection_sha256 disagrees with rewrite_manifest.json",
        ));
    }
    Ok(validated)
}

/// Independently derives from the child GGUF headers + `orig_expert_count` + `surgery_map.json`
/// the complete expected set of routed MoE tensors and deleted expert slabs, rejecting any
/// omission, duplication, or tampered digest even when `inverse_patch_sha256` was recomputed
/// (`TV-15`).
pub(crate) fn verify_inverse_patch_completeness(
    bundle_dir: &Path,
    inverse_mode: ComponentInverseMode,
    companions: &VerifiedBundleCompanions,
    inv_doc: &DocValue,
    declared_removed_sha: Option<&str>,
) -> CoreResult<Option<String>> {
    let val = &companions.validated_selection;
    let inv_mode_str = inv_doc
        .get("inverse_mode")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse_patch.json missing inverse_mode",
        ))?;
    if inv_mode_str != inverse_mode.as_str() {
        return Err(CoreError::ArtifactCorrupted(
            "inverse_patch.json inverse_mode disagrees with rewrite_manifest.json",
        ));
    }
    let inv_arch = inv_doc
        .get("architecture")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse_patch.json missing architecture",
        ))?;
    if inv_arch != val.architecture {
        return Err(CoreError::ArtifactCorrupted(
            "inverse_patch.json architecture disagrees with bundle",
        ));
    }
    let inv_orig = inv_doc
        .get("orig_expert_count")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse_patch.json missing orig_expert_count",
        ))?;
    if inv_orig != val.orig_expert_count {
        return Err(CoreError::ArtifactCorrupted(
            "inverse_patch.json orig_expert_count disagrees with bundle",
        ));
    }
    let inv_new = inv_doc
        .get("new_expert_count")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse_patch.json missing new_expert_count",
        ))?;
    if inv_new != val.target_experts {
        return Err(CoreError::ArtifactCorrupted(
            "inverse_patch.json new_expert_count disagrees with bundle",
        ));
    }
    let inv_parent = inv_doc
        .get("parent_digest")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse_patch.json missing parent_digest",
        ))?;
    if !inv_parent.eq_ignore_ascii_case(&val.parent_digest) {
        return Err(CoreError::ArtifactCorrupted(
            "inverse_patch.json parent_digest disagrees with bundle",
        ));
    }

    // Independently derive EVERY expected routed tensor & deleted expert set from child GGUF headers!
    struct ExpectedRoutedTensor {
        slab_bytes: usize,
        expected_new_to_old: Vec<usize>,
        expected_deleted_ids: BTreeSet<usize>,
    }
    let mut expected_tensors: BTreeMap<(String, String), ExpectedRoutedTensor> = BTreeMap::new();
    for (fname, parsed) in &companions.parsed_child_shards {
        for t in &parsed.tensors {
            if let Some((layer, _suffix)) = parse_moe_expert_tensor_layer(&t.name) {
                let last_dim = *t.dims.last().ok_or(CoreError::ArtifactCorrupted(
                    "child routed tensor has 0 dims",
                ))? as usize;
                if last_dim != val.target_experts
                    || last_dim == 0
                    || t.byte_len % val.target_experts != 0
                {
                    return Err(CoreError::ArtifactCorrupted(
                        "child routed tensor expert dimension or byte_len mismatch",
                    ));
                }
                let slab_bytes = t.byte_len / val.target_experts;
                let keep = val.layer_maps.get(&layer).ok_or(CoreError::ArtifactVerify(
                    "SURGERY_MAP_MISMATCH: child routed tensor layer missing from surgery_map",
                ))?;
                let keep_set: BTreeSet<usize> = keep.iter().copied().collect();
                let deleted_ids: BTreeSet<usize> = (0..val.orig_expert_count)
                    .filter(|id| !keep_set.contains(id))
                    .collect();
                if expected_tensors
                    .insert(
                        (fname.clone(), t.name.clone()),
                        ExpectedRoutedTensor {
                            slab_bytes,
                            expected_new_to_old: keep.clone(),
                            expected_deleted_ids: deleted_ids,
                        },
                    )
                    .is_some()
                {
                    return Err(CoreError::ArtifactCorrupted(
                        "duplicate routed tensor name inside child GGUF shard",
                    ));
                }
            }
        }
    }
    if expected_tensors.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "child GGUF has zero routed MoE tensors to verify",
        ));
    }

    let mut removed_file_opt: Option<(File, u64, String)> = None;
    if inverse_mode == ComponentInverseMode::SelfContained {
        let removed_name = inv_doc
            .get("removed_weights_file")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "self_contained inverse_patch.json missing removed_weights_file",
            ))?;
        check_safe_rel_name(
            removed_name,
            "unsafe removed_weights_file path in inverse_patch.json",
        )?;
        let exp_removed_sha = inv_doc
            .get("removed_weights_sha256")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "self_contained inverse_patch.json missing removed_weights_sha256",
            ))?;
        if let Some(man_rsha) = declared_removed_sha {
            if man_rsha != exp_removed_sha {
                return Err(CoreError::ArtifactCorrupted(
                    "manifest removed_weights_sha256 disagrees with inverse_patch.json",
                ));
            }
        }
        let removed_path = bundle_dir.join(removed_name);
        let (removed_bytes, actual_removed_sha) = content_sha256_with_sidecar(&removed_path)
            .map_err(|_| {
                CoreError::ArtifactCorrupted(
                    "INVERSE_PAYLOAD_MISSING: inverse_removed_experts.bin missing or unreadable",
                )
            })?;
        if actual_removed_sha != exp_removed_sha {
            return Err(CoreError::ArtifactCorrupted(
                "INVERSE_PAYLOAD_CORRUPTED: inverse_removed_experts.bin SHA-256 mismatch",
            ));
        }
        if let Some(exp_len) = inv_doc
            .get("removed_weights_bytes")
            .and_then(DocValue::as_usize)
        {
            if exp_len as u64 != removed_bytes {
                return Err(CoreError::ArtifactCorrupted(
                    "inverse_removed_experts.bin byte length mismatch",
                ));
            }
        }
        let rf = File::open(&removed_path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", removed_path.display())))?;
        removed_file_opt = Some((rf, removed_bytes, actual_removed_sha));
    }

    let del_slabs = inv_doc
        .get("deleted_slabs")
        .and_then(DocValue::as_array)
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse_patch.json missing deleted_slabs",
        ))?;

    let mut seen_tensors = BTreeSet::new();
    for rec in del_slabs {
        let sname = rec.get("shard_filename").and_then(DocValue::as_str).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing shard_filename"),
        )?;
        let tname =
            rec.get("tensor")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "deleted_slabs entry missing tensor",
                ))?;
        let key = (sname.to_string(), tname.to_string());
        if !seen_tensors.insert(key.clone()) {
            return Err(CoreError::ArtifactCorrupted(
                "INVERSE_PATCH_DUPLICATE_TENSOR: duplicate routed tensor entry in inverse_patch.json",
            ));
        }
        let expected = expected_tensors
            .get(&key)
            .ok_or(CoreError::ArtifactCorrupted(
                "INVERSE_PATCH_UNKNOWN_TENSOR: inverse_patch.json references unexpected tensor not in child GGUF",
            ))?;

        let rec_orig = rec.get("orig_experts").and_then(DocValue::as_usize).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing orig_experts"),
        )?;
        if rec_orig != val.orig_expert_count {
            return Err(CoreError::ArtifactCorrupted(
                "deleted_slabs entry orig_experts disagrees with bundle orig_expert_count",
            ));
        }
        let slab_bytes = rec.get("slab_bytes").and_then(DocValue::as_usize).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs missing slab_bytes"),
        )?;
        if slab_bytes != expected.slab_bytes {
            return Err(CoreError::ArtifactCorrupted(
                "deleted_slabs slab_bytes disagrees with child GGUF tensor geometry",
            ));
        }
        let keep_arr = rec.get("new_to_old").and_then(DocValue::as_array).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing new_to_old"),
        )?;
        let keep_ids: Vec<usize> = keep_arr
            .iter()
            .map(|v| {
                v.as_usize()
                    .ok_or(CoreError::ArtifactCorrupted("invalid new_to_old entry"))
            })
            .collect::<CoreResult<Vec<_>>>()?;
        if keep_ids != expected.expected_new_to_old {
            return Err(CoreError::ArtifactCorrupted(
                "deleted_slabs new_to_old disagrees with surgery_map.json",
            ));
        }

        let del_digests_tbl = rec.get("deleted_slab_sha256").and_then(DocValue::as_table);
        let entries = rec
            .get("deleted_experts")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::ArtifactCorrupted(
                "deleted_slabs missing deleted_experts",
            ))?;
        let mut seen_deleted_ids = BTreeSet::new();
        let mut buf = if removed_file_opt.is_some() {
            vec![0_u8; slab_bytes]
        } else {
            Vec::new()
        };

        for de in entries {
            let old_id = de.get("old_id").and_then(DocValue::as_usize).ok_or(
                CoreError::ArtifactCorrupted("deleted_experts missing old_id"),
            )?;
            if old_id >= val.orig_expert_count {
                return Err(CoreError::ArtifactCorrupted(
                    "deleted_experts old_id out of range",
                ));
            }
            if !seen_deleted_ids.insert(old_id) {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_DUPLICATE_EXPERT: duplicate deleted expert ID in inverse_patch.json",
                ));
            }
            if !expected.expected_deleted_ids.contains(&old_id) {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_EXPERT_CONFLICT: deleted_experts includes retained expert ID",
                ));
            }
            if let Some(de_sb) = de.get("slab_bytes").and_then(DocValue::as_usize) {
                if de_sb != slab_bytes {
                    return Err(CoreError::ArtifactCorrupted(
                        "deleted_experts slab_bytes disagrees with tensor slab_bytes",
                    ));
                }
            }
            let sha = de.get("sha256_hex").and_then(DocValue::as_str).ok_or(
                CoreError::ArtifactCorrupted("deleted_experts missing sha256_hex"),
            )?;
            if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(CoreError::ArtifactCorrupted(
                    "deleted_experts invalid sha256_hex",
                ));
            }
            if let Some(tbl) = del_digests_tbl {
                if let Some(map_sha) = tbl.get(&old_id.to_string()).and_then(DocValue::as_str) {
                    if !map_sha.eq_ignore_ascii_case(sha) {
                        return Err(CoreError::ArtifactCorrupted(
                            "deleted_slab_sha256 disagrees with deleted_experts sha256_hex",
                        ));
                    }
                }
            }
            if let Some((ref mut rf, removed_bytes, _)) = removed_file_opt {
                let off = de
                    .get("payload_offset")
                    .and_then(DocValue::as_usize)
                    .ok_or(CoreError::ArtifactCorrupted(
                        "deleted_experts missing payload_offset",
                    ))? as u64;
                let end = off
                    .checked_add(slab_bytes as u64)
                    .ok_or(CoreError::InvalidLayout("deleted slab offset overflow"))?;
                if end > removed_bytes {
                    return Err(CoreError::ArtifactCorrupted(
                        "deleted slab extends past inverse_removed_experts.bin",
                    ));
                }
                rf.seek(SeekFrom::Start(off))
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                rf.read_exact(&mut buf)
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                if sha256_hex(&buf) != sha {
                    return Err(CoreError::ArtifactCorrupted(
                        "deleted slab payload SHA-256 mismatch in inverse_removed_experts.bin",
                    ));
                }
            }
        }

        if seen_deleted_ids != expected.expected_deleted_ids {
            return Err(CoreError::ArtifactCorrupted(
                "INVERSE_PATCH_INCOMPLETE_EXPERTS: inverse_patch.json omits one or more deleted expert slabs",
            ));
        }
    }

    if seen_tensors.len() != expected_tensors.len() {
        return Err(CoreError::ArtifactCorrupted(
            "INVERSE_PATCH_INCOMPLETE_TENSORS: inverse_patch.json omits one or more routed MoE tensors",
        ));
    }

    Ok(removed_file_opt.map(|(_, _, sha)| sha))
}

struct InversePatchVerification {
    inverse_patch_sha256: Option<String>,
    removed_weights_sha256: Option<String>,
    reversible: bool,
    reversibility_verified: bool,
    reversibility_status: &'static str,
}

fn verify_inverse_patch_integrity(
    bundle_dir: &Path,
    inverse_mode: ComponentInverseMode,
    companions: &VerifiedBundleCompanions,
    declared_inv_sha: Option<&str>,
    declared_removed_sha: Option<&str>,
    isolate_parent: bool,
) -> CoreResult<InversePatchVerification> {
    match inverse_mode {
        ComponentInverseMode::InferenceOnly => Ok(InversePatchVerification {
            inverse_patch_sha256: None,
            removed_weights_sha256: None,
            reversible: false,
            reversibility_verified: false,
            reversibility_status: "irreversible_inference_only",
        }),
        ComponentInverseMode::ParentDependent => {
            let expected_sha = declared_inv_sha.ok_or(CoreError::ArtifactCorrupted(
                "parent_dependent manifest missing inverse_patch_sha256",
            ))?;
            let inv_path = bundle_dir.join("inverse_patch.json");
            let inv_bytes = fs::read(&inv_path).map_err(|_| {
                CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_MISSING: rewrite_manifest declares inverse_patch.json but file is missing",
                )
            })?;
            let actual_sha = sha256_hex(&inv_bytes);
            if actual_sha != expected_sha {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_CORRUPTED: inverse_patch.json SHA-256 mismatch",
                ));
            }
            let inv_str = std::str::from_utf8(&inv_bytes)
                .map_err(|_| CoreError::ArtifactCorrupted("inverse_patch.json invalid UTF-8"))?;
            let inv_doc = parse_json_doc(inv_str)?;
            let _ = verify_inverse_patch_completeness(
                bundle_dir,
                ComponentInverseMode::ParentDependent,
                companions,
                &inv_doc,
                None,
            )?;
            let status = if isolate_parent {
                "unrecoverable_parent_inaccessible"
            } else {
                "parent_dependent_requires_parent"
            };
            Ok(InversePatchVerification {
                inverse_patch_sha256: Some(actual_sha),
                removed_weights_sha256: None,
                reversible: false,
                reversibility_verified: false,
                reversibility_status: status,
            })
        }
        ComponentInverseMode::SelfContained => {
            let expected_sha = declared_inv_sha.ok_or(CoreError::ArtifactCorrupted(
                "self_contained manifest missing inverse_patch_sha256",
            ))?;
            let inv_path = bundle_dir.join("inverse_patch.json");
            let inv_bytes = fs::read(&inv_path).map_err(|_| {
                CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_MISSING: rewrite_manifest declares self_contained inverse_patch.json but file is missing",
                )
            })?;
            let actual_sha = sha256_hex(&inv_bytes);
            if actual_sha != expected_sha {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_CORRUPTED: inverse_patch.json SHA-256 mismatch",
                ));
            }
            let inv_str = std::str::from_utf8(&inv_bytes)
                .map_err(|_| CoreError::ArtifactCorrupted("inverse_patch.json invalid UTF-8"))?;
            let inv_doc = parse_json_doc(inv_str)?;
            let actual_removed_sha = verify_inverse_patch_completeness(
                bundle_dir,
                ComponentInverseMode::SelfContained,
                companions,
                &inv_doc,
                declared_removed_sha,
            )?;
            Ok(InversePatchVerification {
                inverse_patch_sha256: Some(actual_sha),
                removed_weights_sha256: actual_removed_sha,
                reversible: true,
                reversibility_verified: true,
                reversibility_status: "verified_self_contained",
            })
        }
    }
}

/// Independently verifies a materialized component bundle with `--isolate-parent` and optional
/// `--receipt` / `--out`, strictly checking shard hashes, companion manifests (`surgery_map.json`
/// and `component_manifest.json`), `required_files`, `inverse_patch.json` completeness, and
/// isolated strict Qwen4 reload (`TV-01`, `TV-05`, `TV-15`).
pub fn verify_materialized_component_bundle(
    bundle_dir: &Path,
    isolate_parent: bool,
    receipt_path: Option<&str>,
    out_path: Option<&str>,
) -> CoreResult<String> {
    // TV-01: Guard receipt/out paths against overwriting bundle files or aliases.
    let mut out_guard = OutputAliasGuard::new();
    out_guard.add_input_path(bundle_dir)?;
    if let Some(rp) = receipt_path {
        out_guard.guard_output_file(Path::new(rp))?;
    }
    if let Some(op) = out_path {
        out_guard.guard_output_file(Path::new(op))?;
    }

    let manifest_path = bundle_dir.join("rewrite_manifest.json");
    let manifest_bytes = fs::read(&manifest_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
    let manifest_file_sha = sha256_hex(&manifest_bytes);
    let raw_manifest = std::str::from_utf8(&manifest_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("rewrite_manifest.json invalid UTF-8"))?;
    let manifest_doc = parse_json_doc(raw_manifest)?;

    // Reject symlinks or path traversal pointing outside bundle_dir when --isolate-parent is set.
    for entry in fs::read_dir(bundle_dir)
        .map_err(|e| CoreError::IoError(format!("readdir {}: {e}", bundle_dir.display())))?
    {
        let entry = entry.map_err(|e| CoreError::IoError(e.to_string()))?;
        let meta =
            fs::symlink_metadata(entry.path()).map_err(|e| CoreError::IoError(e.to_string()))?;
        if isolate_parent && meta.file_type().is_symlink() {
            return Err(CoreError::ArtifactVerify(
                "PARENT_DEPENDENCY: symlink forbidden in --isolate-parent bundle",
            ));
        }
    }

    let declared_inv_sha = manifest_doc
        .get("inverse_patch_sha256")
        .and_then(DocValue::as_str)
        .map(ToOwned::to_owned);
    let inverse_mode = if let Some(m) = manifest_doc.get("inverse_mode").and_then(DocValue::as_str)
    {
        ComponentInverseMode::parse(m)?
    } else if declared_inv_sha.is_some() {
        ComponentInverseMode::ParentDependent
    } else {
        ComponentInverseMode::InferenceOnly
    };

    // TV-05: Strictly verify shards, required_files, surgery_map.json, and component_manifest.json.
    let companions =
        verify_bundle_companions(bundle_dir, &manifest_doc, inverse_mode, isolate_parent)?;
    let verified_shards = companions.parsed_child_shards.len();

    // TV-15: Strictly verify inverse_patch.json completeness & removed-weights payload!
    let inv_ver = verify_inverse_patch_integrity(
        bundle_dir,
        inverse_mode,
        &companions,
        declared_inv_sha.as_deref(),
        manifest_doc
            .get("removed_weights_sha256")
            .and_then(DocValue::as_str),
        isolate_parent,
    )?;

    // Strict independent artifact bind + Qwen4/Inkling2 reload verification.
    let bound = StrictArtifactBinder::new().bind_artifact_strict(bundle_dir)?;
    let verified_expert_count = if is_inkling2_loop_gguf(bundle_dir) {
        crate::component_inkling2::verify_inkling2_bundle_reload(
            bundle_dir,
            companions.validated_selection.target_experts,
        )?
    } else {
        let preflight = preflight_qwen4_gguf_strict(bundle_dir)?;
        if preflight.expert_count != companions.validated_selection.target_experts {
            return Err(CoreError::ArtifactCorrupted(
                "isolated reload expert_count disagrees with companion manifests",
            ));
        }
        let engine = Qwen4ExpGgufEngine::open_with_mode_strict_cpu(
            bundle_dir,
            Qwen4MemoryMode::FullResident,
        )?;
        let mut sess = engine.new_stateful_cpu_session()?;
        let probe_tok = TokenId(if preflight.vocab_size > 1 { 1 } else { 0 });
        let step = sess.step_token_observed(probe_tok, 0, true)?;
        let logits = step
            .lm_logits
            .as_deref()
            .ok_or(CoreError::ArtifactCorrupted(
                "isolated reload missing logits",
            ))?;
        if logits.is_empty()
            || !logits.iter().all(|v| v.is_finite())
            || step.final_hidden.is_empty()
            || !step.final_hidden.iter().all(|v| v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "isolated reload produced empty or non-finite outputs",
            ));
        }
        preflight.expert_count
    };

    // Bind weights + rewrite_manifest.json + surgery_map.json + component_manifest.json +
    // required_files + inverse_patch.json + removed_weights payload into `bundle_sha256` (`TV-05`).
    let req_files_doc: Vec<DocValue> = companions
        .required_files
        .iter()
        .cloned()
        .map(DocValue::Str)
        .collect();
    let mut bundle_digest_doc = BTreeMap::new();
    bundle_digest_doc.insert(
        "component_manifest_sha256".to_string(),
        DocValue::Str(companions.component_manifest_sha256.clone()),
    );
    bundle_digest_doc.insert(
        "inverse_mode".to_string(),
        DocValue::Str(inverse_mode.as_str().to_string()),
    );
    bundle_digest_doc.insert(
        "inverse_patch_sha256".to_string(),
        inv_ver
            .inverse_patch_sha256
            .as_ref()
            .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
    );
    bundle_digest_doc.insert(
        "manifest_sha256".to_string(),
        DocValue::Str(manifest_file_sha),
    );
    bundle_digest_doc.insert(
        "removed_weights_sha256".to_string(),
        inv_ver
            .removed_weights_sha256
            .as_ref()
            .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
    );
    bundle_digest_doc.insert(
        "required_files".to_string(),
        DocValue::Array(req_files_doc.clone()),
    );
    bundle_digest_doc.insert(
        "surgery_map_sha256".to_string(),
        DocValue::Str(companions.surgery_map_sha256.clone()),
    );
    bundle_digest_doc.insert(
        "weights_sha256".to_string(),
        DocValue::Str(bound.aggregate_content_sha256.clone()),
    );
    let bundle_sha256 = canonical_doc_sha256(&DocValue::Table(bundle_digest_doc));

    let mut rep = BTreeMap::new();
    rep.insert("bundle_sha256".to_string(), DocValue::Str(bundle_sha256));
    rep.insert(
        "component_manifest_sha256".to_string(),
        DocValue::Str(companions.component_manifest_sha256),
    );
    rep.insert(
        "expert_count".to_string(),
        DocValue::Int(verified_expert_count as i64),
    );
    rep.insert(
        "inverse_mode".to_string(),
        DocValue::Str(inverse_mode.as_str().to_string()),
    );
    rep.insert(
        "inverse_patch_sha256".to_string(),
        inv_ver
            .inverse_patch_sha256
            .map_or(DocValue::Null, DocValue::Str),
    );
    rep.insert("isolate_parent".to_string(), DocValue::Bool(isolate_parent));
    rep.insert("parent_reads".to_string(), DocValue::Int(0));
    rep.insert(
        "removed_weights_sha256".to_string(),
        inv_ver
            .removed_weights_sha256
            .map_or(DocValue::Null, DocValue::Str),
    );
    rep.insert("required_files".to_string(), DocValue::Array(req_files_doc));
    rep.insert(
        "reversibility_status".to_string(),
        DocValue::Str(inv_ver.reversibility_status.to_string()),
    );
    rep.insert(
        "reversibility_verified".to_string(),
        DocValue::Bool(inv_ver.reversibility_verified),
    );
    rep.insert("reversible".to_string(), DocValue::Bool(inv_ver.reversible));
    rep.insert("standalone".to_string(), DocValue::Bool(true));
    rep.insert("status".to_string(), DocValue::Str("verified".to_string()));
    rep.insert(
        "surgery_map_sha256".to_string(),
        DocValue::Str(companions.surgery_map_sha256),
    );
    rep.insert(
        "verified_shards".to_string(),
        DocValue::Int(verified_shards as i64),
    );
    rep.insert(
        "weights_sha256".to_string(),
        DocValue::Str(bound.aggregate_content_sha256),
    );
    let json = DocValue::Table(rep).to_canonical_json();
    if let Some(rp) = receipt_path {
        write_json_file(Path::new(rp), &json)?;
    }
    if let Some(op) = out_path {
        write_json_file(Path::new(op), &json)?;
    }
    Ok(json)
}

/// Result of strict pre-publish reload & parent-digest verification for reconstructed GGUFs (`TV-15`).
pub(crate) struct ReconstructedReloadVerification {
    pub(crate) file_bytes_exact_match: bool,
    pub(crate) tensor_payload_exact_match: bool,
    pub(crate) reconstructed_parent_digest: String,
    pub(crate) reconstructed_tensor_payload_sha256: String,
}

/// Strictly reloads a staged reconstructed parent GGUF directory BEFORE publishing, checks
/// `expert_count == orig_expert_count`, runs a real stateful probe token, and verifies both
/// canonical tensor-payload parity and exact file-byte parity (`TV-15`).
pub(crate) fn verify_staged_reconstructed_parent(
    stage_dir: &Path,
    orig_expert_count: usize,
    recorded_parent_digest: &str,
    recorded_parent_tensor_payload_sha256: Option<&str>,
    shard_file_match_all: bool,
    shard_payload_shas: &[(String, String)],
) -> CoreResult<ReconstructedReloadVerification> {
    if is_inkling2_loop_gguf(stage_dir) {
        let _ = crate::component_inkling2::verify_inkling2_bundle_reload(
            stage_dir,
            orig_expert_count,
        )?;
    } else {
        let preflight = preflight_qwen4_gguf_strict(stage_dir)?;
        if preflight.expert_count != orig_expert_count {
            return Err(CoreError::ArtifactCorrupted(
                "RECONSTRUCT_EXPERT_COUNT_MISMATCH: reloaded reconstructed GGUF expert_count != orig_expert_count",
            ));
        }
        let engine = Qwen4ExpGgufEngine::open_with_mode_strict_cpu(
            stage_dir,
            Qwen4MemoryMode::FullResident,
        )?;
        let mut sess = engine.new_stateful_cpu_session()?;
        let probe_tok = TokenId(if preflight.vocab_size > 1 { 1 } else { 0 });
        let step = sess.step_token_observed(probe_tok, 0, true)?;
        let logits = step
            .lm_logits
            .as_deref()
            .ok_or(CoreError::ArtifactCorrupted(
                "reconstructed parent reload missing lm_logits",
            ))?;
        if logits.is_empty()
            || !logits.iter().all(|v| v.is_finite())
            || step.final_hidden.is_empty()
            || !step.final_hidden.iter().all(|v| v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "reconstructed parent reload produced empty or non-finite outputs",
            ));
        }
    }

    let bound = StrictArtifactBinder::new().bind_artifact_strict(stage_dir)?;
    let recon_parent_digest = bound.aggregate_content_sha256;
    let recon_payload_sha = aggregate_tensor_payload_sha256(shard_payload_shas);

    let file_bytes_exact_match =
        shard_file_match_all && recon_parent_digest.eq_ignore_ascii_case(recorded_parent_digest);
    let tensor_payload_exact_match = if let Some(exp_payload) =
        recorded_parent_tensor_payload_sha256
    {
        if !recon_payload_sha.eq_ignore_ascii_case(exp_payload) {
            return Err(CoreError::ArtifactCorrupted(
                "RECONSTRUCT_PAYLOAD_DIGEST_MISMATCH: reconstructed GGUF tensor payload SHA-256 disagrees with recorded parent payload",
            ));
        }
        true
    } else {
        if !file_bytes_exact_match {
            return Err(CoreError::ArtifactCorrupted(
                "RECONSTRUCT_PARENT_DIGEST_MISMATCH: reconstructed GGUF digest disagrees with recorded parent_digest",
            ));
        }
        true
    };

    Ok(ReconstructedReloadVerification {
        file_bytes_exact_match,
        tensor_payload_exact_match,
        reconstructed_parent_digest: recon_parent_digest,
        reconstructed_tensor_payload_sha256: recon_payload_sha,
    })
}
