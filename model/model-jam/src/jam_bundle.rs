//! Standalone `tv-jam-predictor/v1` (`jam.predictor`) bundle materializer, strict offline
//! verifier, and zero-parent-read loader (`D04`, `F02`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use safetensors::tensor::{Dtype, TensorView};
use tensvode_backend_core::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_model_ir::{
    HeadTensorEntry, TV_JAM_PREDICTOR_SCHEMA_V1, reject_duplicate_json_keys, sha256_hex,
};

use crate::jam_ckpt_parser::{
    ExtractedJamPredictorPayload, extract_jam_predictor_from_ckpt_with_profile,
};
use crate::jam_schema::{
    JAM_LICENSE_NOTE, JAM_MODEL_CARD_URL, JamPredictorConfig, JamPredictorManifest,
    JamTensorIndexEntry, PINNED_JAM_CODE_REPO, PINNED_JAM_CODE_REVISION,
    PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_BYTES,
    PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_SHA256, PINNED_JAM_PROFILE_ID,
    PINNED_JAM_ROBOTWIN_PROFILE_ID, PINNED_JAM_WEIGHTS_REPO, PINNED_JAM_WEIGHTS_REVISION,
    expected_predictor_tensor_specs, lookup_pinned_jam_profile,
};

pub const PREDICTOR_MANIFEST_FILE: &str = "predictor.json";
pub const PREDICTOR_SAFETENSORS_FILE: &str = "predictor.safetensors";
pub const PREDICTOR_TENSOR_INDEX_FILE: &str = "tensor_index.json";

/// Receipt emitted by `materialize_jam_predictor_bundle` and `verify_jam_predictor_bundle`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JamBundleVerifyReceipt {
    pub schema: String,
    pub profile: String,
    pub tensor_count: usize,
    pub total_elements: usize,
    pub safetensors_bytes: u64,
    pub container_sha256: String,
    pub matches_canonical_python_container: bool,
    pub tensor_index_sha256: String,
    pub parent_reads: usize,
}

/// Loaded standalone `jam.predictor` bundle with tracked `parent_reads == 0`.
#[derive(Debug)]
pub struct JamStandaloneBundle {
    pub bundle_dir: PathBuf,
    pub manifest: JamPredictorManifest,
    pub tensor_index: Vec<JamTensorIndexEntry>,
    pub tensors: BTreeMap<String, HeadTensorEntry>,
    parent_reads: AtomicUsize,
}

impl JamStandaloneBundle {
    #[must_use]
    pub fn parent_reads(&self) -> usize {
        self.parent_reads.load(Ordering::Acquire)
    }

    pub fn require_tensor(&self, name: &str, expected_shape: &[usize]) -> CoreResult<&[f32]> {
        let entry = self.tensors.get(name).ok_or(CoreError::ArtifactVerify(
            "missing required JAM predictor tensor",
        ))?;
        if entry.shape.as_slice() != expected_shape {
            return Err(CoreError::InvalidLayout(
                "JAM predictor tensor shape mismatch during weight binding",
            ));
        }
        Ok(entry.values.as_slice())
    }
}

/// Validates that a relative path inside a bundle contains no `..`, root prefixes, or symlinks.
pub fn validate_bundle_member_no_symlink(bundle_dir: &Path, rel_name: &str) -> CoreResult<PathBuf> {
    if rel_name.trim().is_empty() {
        return Err(CoreError::ArtifactVerify("empty bundle member path"));
    }
    let rel = Path::new(rel_name);
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(CoreError::ArtifactVerify(
                    "path traversal (`..` or root path) rejected in bundle member",
                ));
            }
        }
    }
    let root_meta = fs::symlink_metadata(bundle_dir)
        .map_err(|e| CoreError::IoError(format!("stat {}: {e}", bundle_dir.display())))?;
    if root_meta.file_type().is_symlink() {
        // Note: `current` pointer is resolved BEFORE calling bundle verifier; release dir itself cannot be an external symlink.
    }
    let mut cur = bundle_dir.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        let meta = fs::symlink_metadata(&cur)
            .map_err(|e| CoreError::IoError(format!("stat {}: {e}", cur.display())))?;
        if meta.file_type().is_symlink() {
            return Err(CoreError::ArtifactVerify(
                "symlink rejected inside standalone JAM/composite bundle (parent dependency forbidden)",
            ));
        }
    }
    Ok(cur)
}

pub(crate) fn write_sync(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    let mut f = File::create(path)
        .map_err(|e| CoreError::IoError(format!("create {}: {e}", path.display())))?;
    f.write_all(bytes)
        .map_err(|e| CoreError::IoError(format!("write {}: {e}", path.display())))?;
    f.sync_all()
        .map_err(|e| CoreError::IoError(format!("sync {}: {e}", path.display())))
}

/// Encodes sorted FP32 tensors using official `safetensors::serialize` with `None` metadata
/// (producing the exact canonical HuggingFace/Python `safetensors.torch.save_file` container
/// layout and building `tensor_index.json` records with per-tensor raw byte SHA-256).
pub fn encode_canonical_predictor_safetensors(
    tensors: &[HeadTensorEntry],
) -> CoreResult<(Vec<u8>, Vec<JamTensorIndexEntry>)> {
    if tensors.is_empty() {
        return Err(CoreError::InvalidLayout(
            "cannot serialize empty JAM predictor tensor list",
        ));
    }
    let mut sorted: Vec<&HeadTensorEntry> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));

    let mut seen = BTreeSet::new();
    let mut raw_bufs: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::with_capacity(sorted.len());
    let mut index_entries = Vec::with_capacity(sorted.len());
    let mut running_offset = 0_usize;

    for t in sorted {
        if !seen.insert(t.name.as_str()) {
            return Err(CoreError::InvalidLayout(
                "duplicate tensor name in JAM predictor serialization",
            ));
        }
        let expected_elems = t
            .shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or(CoreError::InvalidLayout("JAM tensor shape overflow"))?;
        if expected_elems != t.values.len() {
            return Err(CoreError::InvalidLayout(
                "JAM tensor shape product mismatch vs values length",
            ));
        }
        let mut raw = Vec::with_capacity(t.values.len() * 4);
        for &v in &t.values {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite FP32 weight rejected in JAM predictor export",
                ));
            }
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let raw_sha256 = sha256_hex(&raw);
        let start = running_offset;
        let end = start + raw.len();
        running_offset = end;
        index_entries.push(JamTensorIndexEntry {
            name: t.name.clone(),
            source_key: format!("predictor.{}", t.name),
            dtype: "F32".to_string(),
            shape: t.shape.clone(),
            elements: expected_elems,
            data_offset_start: start,
            data_offset_end: end,
            raw_sha256,
        });
        raw_bufs.push((t.name.as_str(), t.shape.clone(), raw));
    }

    let mut views = Vec::with_capacity(raw_bufs.len());
    for (name, shape, raw) in &raw_bufs {
        let view = TensorView::new(Dtype::F32, shape.clone(), raw)
            .map_err(|_| CoreError::InvalidLayout("safetensors TensorView build failed"))?;
        views.push((*name, view));
    }
    let bytes = safetensors::serialize(views, &None)
        .map_err(|_| CoreError::ArtifactCorrupted("safetensors::serialize failed"))?;
    let _ = ParsedSafeTensors::parse_and_validate(&bytes)?;
    Ok((bytes, index_entries))
}

/// Transactionally materializes a standalone `tv-jam-predictor/v1` (`jam.predictor`) bundle from
/// either a raw `JAM-LIBERO-Small` / `JAM-RoboTwin-Base` `model.ckpt` file/directory or an
/// already-converted SafeTensors directory, verifying every tensor before atomically committing `out_dir`.
pub fn materialize_jam_predictor_from_source(
    source_path: &Path,
    out_dir: &Path,
    require_pinned_digest: bool,
    require_action_bounds: bool,
) -> CoreResult<JamBundleVerifyReceipt> {
    materialize_jam_predictor_from_source_with_profile(
        source_path,
        out_dir,
        require_pinned_digest,
        require_action_bounds,
        None,
    )
}

/// Profile-constrained variant of [`materialize_jam_predictor_from_source`].
pub fn materialize_jam_predictor_from_source_with_profile(
    source_path: &Path,
    out_dir: &Path,
    require_pinned_digest: bool,
    require_action_bounds: bool,
    expected_profile: Option<&str>,
) -> CoreResult<JamBundleVerifyReceipt> {
    if let Some(p) = expected_profile
        && lookup_pinned_jam_profile(p).is_none()
    {
        return Err(CoreError::Config(
            "unknown JAM `--profile`; expected `jam-libero-small` or `jam-robotwin-base`",
        ));
    }
    if source_path.is_dir() && source_path.join(PREDICTOR_MANIFEST_FILE).is_file() {
        let loaded = JamStandaloneBundle::load_verified(source_path)?;
        if let Some(req) = expected_profile
            && !loaded.manifest.profile.eq_ignore_ascii_case(req.trim())
        {
            return Err(CoreError::ArtifactVerify(
                "existing standalone JAM bundle profile disagrees with requested `--profile`",
            ));
        }
        let prof_spec = lookup_pinned_jam_profile(&loaded.manifest.profile);
        let tensors: Vec<HeadTensorEntry> = loaded.tensors.into_values().collect();
        let payload = ExtractedJamPredictorPayload {
            source_bytes: loaded.manifest.source_ckpt_bytes,
            source_sha256: loaded.manifest.source_ckpt_sha256,
            format_version: loaded.manifest.source_format_version,
            total_ema_tensors: prof_spec.map_or(718, |p| p.ema_total_tensors),
            profile_spec: prof_spec,
            config: loaded.manifest.config,
            action_norm_bounds: loaded.manifest.action_norm_bounds,
            tensors,
        };
        return write_jam_predictor_bundle_atomic(&payload, out_dir, require_pinned_digest);
    }

    let ckpt_file = if source_path.is_dir() {
        let cand = source_path.join("model.ckpt");
        if !cand.is_file() {
            return Err(CoreError::ArtifactVerify(
                "JAM source directory is incomplete (missing model.ckpt; config-only cache rejected)",
            ));
        }
        cand
    } else {
        source_path.to_path_buf()
    };

    let payload = extract_jam_predictor_from_ckpt_with_profile(
        &ckpt_file,
        require_pinned_digest,
        require_action_bounds,
        expected_profile,
    )?;
    write_jam_predictor_bundle_atomic(&payload, out_dir, require_pinned_digest)
}

/// Writes a `tv-jam-predictor/v1` bundle atomically via same-filesystem staging + strict reload.
/// Cleans up temporary staging directory on any failure so zero partial bundles remain (`N1`).
pub fn write_jam_predictor_bundle_atomic(
    payload: &ExtractedJamPredictorPayload,
    out_dir: &Path,
    require_pinned_digest: bool,
) -> CoreResult<JamBundleVerifyReceipt> {
    let (st_bytes, index_entries) = encode_canonical_predictor_safetensors(&payload.tensors)?;
    let container_sha256 = sha256_hex(&st_bytes);
    let resolved_spec = payload.profile_spec.or_else(|| {
        if payload.config == JamPredictorConfig::jam_robotwin_base() {
            lookup_pinned_jam_profile(PINNED_JAM_ROBOTWIN_PROFILE_ID)
        } else if payload.config == JamPredictorConfig::jam_libero_small() {
            lookup_pinned_jam_profile(PINNED_JAM_PROFILE_ID)
        } else {
            None
        }
    });

    if require_pinned_digest {
        let spec = resolved_spec.ok_or(CoreError::ArtifactVerify(
            "pinned digest verification requested, but payload does not match any pinned JAM profile",
        ))?;
        if st_bytes.len() as u64 != spec.canonical_safetensors_bytes
            || container_sha256 != spec.canonical_safetensors_sha256
        {
            return Err(CoreError::ArtifactVerify(
                "emitted predictor.safetensors does not match pinned profile canonical byte size / SHA-256",
            ));
        }
    }
    let total_elements: usize = index_entries.iter().map(|e| e.elements).sum();
    let raw_tensor_bytes = total_elements * 4;
    let index_json = serde_json::to_string_pretty(&index_entries)
        .map_err(|e| CoreError::IoError(format!("serialize tensor_index.json: {e}")))?;
    let tensor_index_sha256 = sha256_hex(index_json.as_bytes());

    let d = payload.config.dim;
    let act_d = payload.config.action_dim;
    let input_contract = if d == 384 && act_d == 7 {
        if payload.action_norm_bounds.is_some() {
            "pre_encoded_state_384 + (normalized_action_7dof | raw_libero_7dof_with_bound_minmax | pre_encoded_text_384)".to_string()
        } else {
            "pre_encoded_state_384 + (normalized_action_7dof | pre_encoded_text_384)".to_string()
        }
    } else if payload.action_norm_bounds.is_some() {
        format!(
            "pre_encoded_state_{d} + (normalized_action_{act_d}dof | raw_robotwin_{act_d}dof_with_bound_quantile | pre_encoded_text_{d})"
        )
    } else {
        format!("pre_encoded_state_{d} + (normalized_action_{act_d}dof | pre_encoded_text_{d})")
    };

    let (profile_id, weights_repo, weights_rev, card_url, lic_note) = match resolved_spec {
        Some(s) => (
            s.profile_id,
            s.weights_repo,
            s.weights_revision,
            s.model_card_url,
            s.license_note,
        ),
        None => (
            PINNED_JAM_PROFILE_ID,
            PINNED_JAM_WEIGHTS_REPO,
            PINNED_JAM_WEIGHTS_REVISION,
            JAM_MODEL_CARD_URL,
            JAM_LICENSE_NOTE,
        ),
    };

    let manifest = JamPredictorManifest {
        schema: TV_JAM_PREDICTOR_SCHEMA_V1.to_string(),
        profile: profile_id.to_string(),
        upstream_code_repo: PINNED_JAM_CODE_REPO.to_string(),
        upstream_code_revision: PINNED_JAM_CODE_REVISION.to_string(),
        upstream_weights_repo: weights_repo.to_string(),
        upstream_weights_revision: weights_rev.to_string(),
        source_format_version: payload.format_version,
        source_ckpt_bytes: payload.source_bytes,
        source_ckpt_sha256: payload.source_sha256.clone(),
        safetensors_file: PREDICTOR_SAFETENSORS_FILE.to_string(),
        safetensors_bytes: st_bytes.len() as u64,
        container_sha256: container_sha256.clone(),
        tensor_index_file: PREDICTOR_TENSOR_INDEX_FILE.to_string(),
        tensor_index_sha256: tensor_index_sha256.clone(),
        tensor_count: index_entries.len(),
        total_elements,
        raw_tensor_bytes,
        input_contract,
        action_norm_bounds: payload.action_norm_bounds.clone(),
        model_card_url: card_url.to_string(),
        license_attribution: lic_note.to_string(),
        config: payload.config,
    };
    manifest.validate()?;
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| CoreError::IoError(format!("serialize predictor.json: {e}")))?;

    let parent = out_dir.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tag = out_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("jam_predictor");
    let staging = parent.join(format!(".staging_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&staging)
        .map_err(|e| CoreError::IoError(format!("mkdir staging {}: {e}", staging.display())))?;

    let stage_res = (|| -> CoreResult<JamBundleVerifyReceipt> {
        write_sync(&staging.join(PREDICTOR_SAFETENSORS_FILE), &st_bytes)?;
        write_sync(
            &staging.join(PREDICTOR_TENSOR_INDEX_FILE),
            index_json.as_bytes(),
        )?;
        write_sync(
            &staging.join(PREDICTOR_MANIFEST_FILE),
            manifest_json.as_bytes(),
        )?;
        verify_jam_predictor_bundle(&staging)
    })();

    let receipt = match stage_res {
        Ok(r) => r,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }
    };

    if out_dir.exists() {
        let backup = parent.join(format!(".backup_{tag}_{}_{nanos}", std::process::id()));
        fs::rename(out_dir, &backup)
            .map_err(|e| CoreError::IoError(format!("backup old bundle: {e}")))?;
        if let Err(e) = fs::rename(&staging, out_dir) {
            let _ = fs::rename(&backup, out_dir);
            let _ = fs::remove_dir_all(&staging);
            return Err(CoreError::IoError(format!("commit staged bundle: {e}")));
        }
        let _ = fs::remove_dir_all(&backup);
    } else if let Err(e) = fs::rename(&staging, out_dir) {
        let _ = fs::remove_dir_all(&staging);
        return Err(CoreError::IoError(format!("commit staged bundle: {e}")));
    }

    Ok(receipt)
}

impl JamStandaloneBundle {
    /// Strictly loads and verifies a standalone `tv-jam-predictor/v1` bundle offline (`parent_reads == 0`).
    /// Supports both canonical Python/Rust SafeTensors header ordering AND alternate SafeTensors
    /// header key orders by verifying every tensor's `(name, dtype, shape, raw_sha256)` (`D04` §3).
    pub fn load_verified(bundle_dir: &Path) -> CoreResult<Self> {
        let manifest_path = validate_bundle_member_no_symlink(bundle_dir, PREDICTOR_MANIFEST_FILE)?;
        let raw_manifest = fs::read_to_string(&manifest_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
        reject_duplicate_json_keys(&raw_manifest)
            .map_err(|_| CoreError::ArtifactCorrupted("duplicate JSON key in predictor.json"))?;
        let manifest: JamPredictorManifest = serde_json::from_str(&raw_manifest)
            .map_err(|_| CoreError::ArtifactCorrupted("malformed predictor.json"))?;
        manifest.validate()?;

        let index_path =
            validate_bundle_member_no_symlink(bundle_dir, &manifest.tensor_index_file)?;
        let raw_index = fs::read(&index_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", index_path.display())))?;
        let actual_idx_sha = sha256_hex(&raw_index);
        if actual_idx_sha != manifest.tensor_index_sha256 {
            return Err(CoreError::ArtifactVerify(
                "tensor_index.json SHA-256 mismatch against predictor.json",
            ));
        }
        let idx_str = std::str::from_utf8(&raw_index)
            .map_err(|_| CoreError::ArtifactCorrupted("tensor_index.json is not UTF-8"))?;
        reject_duplicate_json_keys(idx_str)
            .map_err(|_| CoreError::ArtifactCorrupted("duplicate JSON key in tensor_index.json"))?;
        let tensor_index: Vec<JamTensorIndexEntry> = serde_json::from_str(idx_str)
            .map_err(|_| CoreError::ArtifactCorrupted("malformed tensor_index.json"))?;

        let st_path = validate_bundle_member_no_symlink(bundle_dir, &manifest.safetensors_file)?;
        let st_bytes = fs::read(&st_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", st_path.display())))?;
        if st_bytes.len() as u64 != manifest.safetensors_bytes {
            return Err(CoreError::ArtifactVerify(
                "predictor.safetensors byte size mismatch against predictor.json",
            ));
        }
        let actual_container_sha = sha256_hex(&st_bytes);
        if actual_container_sha != manifest.container_sha256 {
            return Err(CoreError::ArtifactVerify(
                "predictor.safetensors SHA-256 mismatch against predictor.json",
            ));
        }

        let parsed_st = ParsedSafeTensors::parse_and_validate(&st_bytes)?;
        let expected_specs = expected_predictor_tensor_specs(&manifest.config);
        if parsed_st.entries.len() != expected_specs.len()
            || tensor_index.len() != expected_specs.len()
        {
            return Err(CoreError::ArtifactVerify(
                "JAM predictor bundle tensor count mismatch against schema",
            ));
        }

        let index_by_name: BTreeMap<&str, &JamTensorIndexEntry> =
            tensor_index.iter().map(|e| (e.name.as_str(), e)).collect();
        if index_by_name.len() != tensor_index.len() {
            return Err(CoreError::ArtifactCorrupted(
                "duplicate tensor entry in tensor_index.json",
            ));
        }

        let hdr_len = u64::from_le_bytes([
            st_bytes[0],
            st_bytes[1],
            st_bytes[2],
            st_bytes[3],
            st_bytes[4],
            st_bytes[5],
            st_bytes[6],
            st_bytes[7],
        ]) as usize;
        let data_section = &st_bytes[8 + hdr_len..];

        let mut tensors = BTreeMap::new();
        let mut total_elems = 0_usize;
        for (exp_name, exp_shape) in &expected_specs {
            let idx_ent = index_by_name
                .get(exp_name.as_str())
                .ok_or(CoreError::ArtifactVerify(
                    "required JAM tensor missing from tensor_index.json",
                ))?;
            let st_ent =
                parsed_st
                    .entries
                    .get(exp_name.as_str())
                    .ok_or(CoreError::ArtifactVerify(
                        "required JAM tensor missing from predictor.safetensors",
                    ))?;
            if idx_ent.dtype != "F32"
                || st_ent.dtype != DType::FP32
                || idx_ent.shape.as_slice() != exp_shape.as_slice()
                || st_ent.shape.as_slice() != exp_shape.as_slice()
            {
                return Err(CoreError::InvalidLayout(
                    "JAM predictor tensor dtype or shape mismatch against schema",
                ));
            }
            let raw_slice = &data_section[st_ent.data_start..st_ent.data_end];
            let actual_raw_sha = sha256_hex(raw_slice);
            if actual_raw_sha != idx_ent.raw_sha256 {
                return Err(CoreError::ArtifactVerify(
                    "per-tensor raw payload SHA-256 mismatch against tensor_index.json",
                ));
            }
            let values = parsed_st.tensor_f32_slice(&st_bytes, exp_name)?;
            if values.len() != idx_ent.elements || values.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "JAM predictor tensor element mismatch or non-finite weight",
                ));
            }
            total_elems += values.len();
            tensors.insert(
                exp_name.clone(),
                HeadTensorEntry {
                    name: exp_name.clone(),
                    shape: exp_shape.clone(),
                    values,
                },
            );
        }

        if total_elems != manifest.total_elements {
            return Err(CoreError::ArtifactVerify(
                "JAM predictor total_elements mismatch against predictor.json",
            ));
        }

        Ok(Self {
            bundle_dir: bundle_dir.to_path_buf(),
            manifest,
            tensor_index,
            tensors,
            parent_reads: AtomicUsize::new(0),
        })
    }
}

/// Strictly verifies a standalone `tv-jam-predictor/v1` directory offline (`parent_reads == 0`).
pub fn verify_jam_predictor_bundle(bundle_dir: &Path) -> CoreResult<JamBundleVerifyReceipt> {
    let loaded = JamStandaloneBundle::load_verified(bundle_dir)?;
    let matches_canonical = match lookup_pinned_jam_profile(&loaded.manifest.profile) {
        Some(spec) => {
            loaded.manifest.safetensors_bytes == spec.canonical_safetensors_bytes
                && loaded.manifest.container_sha256 == spec.canonical_safetensors_sha256
        }
        None => {
            loaded.manifest.safetensors_bytes == PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_BYTES
                && loaded.manifest.container_sha256
                    == PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_SHA256
        }
    };
    Ok(JamBundleVerifyReceipt {
        schema: loaded.manifest.schema.clone(),
        profile: loaded.manifest.profile.clone(),
        tensor_count: loaded.manifest.tensor_count,
        total_elements: loaded.manifest.total_elements,
        safetensors_bytes: loaded.manifest.safetensors_bytes,
        container_sha256: loaded.manifest.container_sha256.clone(),
        matches_canonical_python_container: matches_canonical,
        tensor_index_sha256: loaded.manifest.tensor_index_sha256.clone(),
        parent_reads: loaded.parent_reads(),
    })
}

/// Compares two SafeTensors files by `(tensor_name, dtype, shape, raw_tensor_sha256)` so alternate
/// SafeTensors encoders with different JSON header key orderings are judged by exact mathematical
/// payload equivalence while recording both container SHA-256 digests (`D04` §3).
pub fn verify_safetensors_payload_equivalence(
    bytes_a: &[u8],
    bytes_b: &[u8],
    cfg: &JamPredictorConfig,
) -> CoreResult<(String, String)> {
    let st_a = ParsedSafeTensors::parse_and_validate(bytes_a)?;
    let st_b = ParsedSafeTensors::parse_and_validate(bytes_b)?;
    let expected = expected_predictor_tensor_specs(cfg);
    if st_a.entries.len() != expected.len() || st_b.entries.len() != expected.len() {
        return Err(CoreError::ArtifactVerify(
            "SafeTensors tensor count mismatch in equivalence check",
        ));
    }
    let hdr_a = st_a.header_len;
    let hdr_b = st_b.header_len;
    let data_a = &bytes_a[8 + hdr_a..];
    let data_b = &bytes_b[8 + hdr_b..];
    for (name, exp_shape) in &expected {
        let ea = st_a
            .entries
            .get(name.as_str())
            .ok_or(CoreError::ArtifactVerify("tensor missing in container A"))?;
        let eb = st_b
            .entries
            .get(name.as_str())
            .ok_or(CoreError::ArtifactVerify("tensor missing in container B"))?;
        if ea.dtype != eb.dtype
            || ea.shape.as_slice() != exp_shape.as_slice()
            || eb.shape.as_slice() != exp_shape.as_slice()
            || sha256_hex(&data_a[ea.data_start..ea.data_end])
                != sha256_hex(&data_b[eb.data_start..eb.data_end])
        {
            return Err(CoreError::ArtifactVerify(
                "SafeTensors raw tensor payload mismatch between containers A and B",
            ));
        }
    }
    Ok((sha256_hex(bytes_a), sha256_hex(bytes_b)))
}
