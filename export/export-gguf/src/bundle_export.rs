//! Standalone bundle export, self-contained vs parent-required inverse patches,
//! exact payload/file byte accounting, reverse-map validation, cross-generation
//! cache-bust digests, and isolated reload verification (`A2.10`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{
    GgufV3Writer, GgufValue, MoeRewritePlan, ShardedGgufReader, checked_expert_slab_span,
    parse_moe_expert_tensor_layer, rewrite_gguf_moe_sharded, sha256_file_hex, sha256_hex,
};

/// Bundle isolation class per specification section 5.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BundleKind {
    StandaloneModel,
    StandaloneLayer,
    Overlay,
    AnalysisOnly,
}

/// Inverse patch recoverability class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InversePatchKind {
    /// Carries removed expert slab bytes and original metadata so parent can be
    /// byte-exact restored even when the original parent directory is deleted.
    SelfContained,
    /// References parent digest + surgery map without storing removed slabs;
    /// fails closed with an unrecoverable error when parent is inaccessible.
    ParentRequired,
}

/// Removed expert slabs captured from one rewritten MoE tensor for [`InversePatchKind::SelfContained`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemovedTensorSlabs {
    pub tensor_name: String,
    pub layer: usize,
    pub ggml_type: u32,
    pub orig_dims: Vec<usize>,
    pub slab_bytes: usize,
    /// `(orig_expert_id, raw_slab_bytes)` in ascending `orig_expert_id` order.
    pub removed_entries: Vec<(usize, Vec<u8>)>,
}

/// Original shard layout metadata required to reconstruct parent GGUF shards faithfully.
#[derive(Clone, Debug, PartialEq)]
pub struct ShardRestoreSpec {
    pub split_no: usize,
    pub split_count: usize,
    pub filename: String,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensor_names: Vec<String>,
}

/// Inverse patch artifact enabling exact restoration or explicit fail-closed rejection.
#[derive(Clone, Debug, PartialEq)]
pub struct InversePatchBundle {
    pub schema_version: String,
    pub kind: InversePatchKind,
    pub parent_digest: String,
    pub child_digest: String,
    pub architecture: String,
    pub orig_expert_count: usize,
    pub new_expert_count: usize,
    pub layer_new_to_old: BTreeMap<usize, Vec<usize>>,
    pub layer_old_to_new: BTreeMap<usize, Vec<Option<usize>>>,
    pub original_shard_layout: Vec<ShardRestoreSpec>,
    pub removed_slabs: Vec<RemovedTensorSlabs>,
    pub patch_digest: String,
}

impl InversePatchBundle {
    fn compute_patch_digest(&self) -> String {
        let mut acc = String::new();
        acc.push_str(&self.schema_version);
        acc.push('|');
        acc.push_str(match self.kind {
            InversePatchKind::SelfContained => "self_contained",
            InversePatchKind::ParentRequired => "parent_required",
        });
        acc.push('|');
        acc.push_str(&self.parent_digest);
        acc.push('|');
        acc.push_str(&self.child_digest);
        acc.push('|');
        acc.push_str(&self.architecture);
        acc.push_str(&format!(
            "|{}->{}|",
            self.orig_expert_count, self.new_expert_count
        ));
        for (l, map) in &self.layer_new_to_old {
            acc.push_str(&format!("L{l}:{map:?};"));
        }
        for rem in &self.removed_slabs {
            acc.push_str(&rem.tensor_name);
            acc.push(':');
            for (eid, bytes) in &rem.removed_entries {
                acc.push_str(&format!("{eid}={},", sha256_hex(bytes)));
            }
        }
        sha256_hex(acc.as_bytes())
    }
}

/// Standalone exported child bundle manifest containing zero parent filesystem paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StandaloneBundleManifest {
    pub schema_version: String,
    pub bundle_kind: BundleKind,
    pub generation: u64,
    pub architecture: String,
    pub parent_digest: String,
    pub content_digest: String,
    pub cache_bust_digest: String,
    pub payload_bytes: u64,
    pub file_bytes: u64,
    pub shard_files: Vec<String>,
    pub shard_digests: BTreeMap<String, String>,
    pub layer_new_to_old: BTreeMap<usize, Vec<usize>>,
    pub layer_old_to_new: BTreeMap<usize, Vec<Option<usize>>>,
    pub inverse_patch_kind: InversePatchKind,
    pub inverse_patch_digest: String,
}

impl StandaloneBundleManifest {
    /// Deterministic cache-bust digest binding content, generation, and reverse mappings so
    /// cross-generation caches never collide even for identically shaped child models.
    #[must_use]
    pub fn compute_cache_bust_digest(
        content_digest: &str,
        generation: u64,
        layer_new_to_old: &BTreeMap<usize, Vec<usize>>,
    ) -> String {
        let mut s = format!("gen={generation}|content={content_digest}|maps=");
        for (l, ids) in layer_new_to_old {
            s.push_str(&format!("{l}:{ids:?};"));
        }
        sha256_hex(s.as_bytes())
    }

    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push('{');
        out.push_str("\"architecture\":");
        push_json_str(&mut out, &self.architecture);
        out.push_str(",\"bundle_kind\":");
        push_json_str(
            &mut out,
            match self.bundle_kind {
                BundleKind::StandaloneModel => "standalone_model",
                BundleKind::StandaloneLayer => "standalone_layer",
                BundleKind::Overlay => "overlay",
                BundleKind::AnalysisOnly => "analysis_only",
            },
        );
        out.push_str(",\"cache_bust_digest\":");
        push_json_str(&mut out, &self.cache_bust_digest);
        out.push_str(",\"content_digest\":");
        push_json_str(&mut out, &self.content_digest);
        out.push_str(",\"file_bytes\":");
        out.push_str(&self.file_bytes.to_string());
        out.push_str(",\"generation\":");
        out.push_str(&self.generation.to_string());
        out.push_str(",\"inverse_patch_digest\":");
        push_json_str(&mut out, &self.inverse_patch_digest);
        out.push_str(",\"inverse_patch_kind\":");
        push_json_str(
            &mut out,
            match self.inverse_patch_kind {
                InversePatchKind::SelfContained => "self_contained",
                InversePatchKind::ParentRequired => "parent_required",
            },
        );
        out.push_str(",\"parent_digest\":");
        push_json_str(&mut out, &self.parent_digest);
        out.push_str(",\"payload_bytes\":");
        out.push_str(&self.payload_bytes.to_string());
        out.push_str(",\"schema_version\":");
        push_json_str(&mut out, &self.schema_version);
        out.push_str(",\"shard_files\":[");
        for (i, f) in self.shard_files.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, f);
        }
        out.push_str("]}");
        out
    }
}

/// Receipt produced by [`verify_isolated_bundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolatedVerificationReceipt {
    pub shard_count: usize,
    pub tensor_count: usize,
    pub verified_payload_bytes: u64,
    pub verified_file_bytes: u64,
    pub verified_content_digest: String,
    pub verified_cache_bust_digest: String,
}

/// Receipt produced by [`apply_inverse_patch_to_restore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoreReceipt {
    pub restored_shards: Vec<PathBuf>,
    pub restored_digest: String,
    pub restored_expert_count: usize,
    pub restored_tensor_count: usize,
}

/// Exports a standalone pruned GGUF child bundle plus an [`InversePatchBundle`]
/// (`SelfContained` or `ParentRequired`) from parent shard files.
pub fn export_standalone_bundle(
    parent_shards: &[PathBuf],
    child_out_dir: &Path,
    plan: &MoeRewritePlan,
    inverse_kind: InversePatchKind,
    generation: u64,
) -> CoreResult<(StandaloneBundleManifest, InversePatchBundle)> {
    if parent_shards.is_empty() {
        return Err(CoreError::Config(
            "export_standalone_bundle requires >= 1 parent shard",
        ));
    }

    // Snapshot parent shard metadata, tensor ordering, digest, and (if SelfContained) removed slabs
    // BEFORE running child rewrite.
    let mut parent_specs = Vec::with_capacity(parent_shards.len());
    let mut parent_digest_input = String::new();
    let mut shard_readers = Vec::with_capacity(parent_shards.len());
    for (idx, p) in parent_shards.iter().enumerate() {
        let reader = ShardedGgufReader::open(p)?;
        let fname = p
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or(CoreError::Config("invalid parent shard filename"))?
            .to_string();
        let meta = reader.metadata().clone();
        let split_no = match meta.get("split.no") {
            Some(GgufValue::U16(v)) => usize::from(*v),
            Some(GgufValue::U32(v)) => *v as usize,
            _ => idx,
        };
        let split_count = match meta.get("split.count") {
            Some(GgufValue::U16(v)) => usize::from(*v),
            Some(GgufValue::U32(v)) => *v as usize,
            _ => parent_shards.len(),
        };
        let mut tnames: Vec<(u64, String)> = reader
            .tensor_names()
            .filter_map(|n| {
                reader
                    .tensor_info(n)
                    .map(|loc| (loc.file_byte_offset, n.to_string()))
            })
            .collect();
        tnames.sort_unstable_by_key(|(off, _)| *off);
        let ordered_names: Vec<String> = tnames.into_iter().map(|(_, n)| n).collect();
        let digest = sha256_file_hex(p)?;
        parent_digest_input.push_str(&format!("{fname}:{digest}\n"));
        parent_specs.push(ShardRestoreSpec {
            split_no,
            split_count,
            filename: fname,
            metadata: meta,
            tensor_names: ordered_names,
        });
        shard_readers.push(reader);
    }
    let parent_digest = sha256_hex(parent_digest_input.as_bytes());

    // Materialize child shards via streaming 2-pass physical rewriter.
    let rewrite_manifest = rewrite_gguf_moe_sharded(parent_shards, child_out_dir, plan)?;

    let orig_e = rewrite_manifest.orig_expert_count;
    let new_e = rewrite_manifest.new_expert_count;

    // Build exact bijective forward/reverse layer maps.
    let mut layer_new_to_old = BTreeMap::new();
    let mut layer_old_to_new = BTreeMap::new();
    for (&layer, spec) in &plan.layer_specs {
        let old_to_new = build_bijective_old_to_new(orig_e, &spec.new_to_old)?;
        layer_new_to_old.insert(layer, spec.new_to_old.clone());
        layer_old_to_new.insert(layer, old_to_new);
    }

    // Collect removed expert slab bytes for SelfContained inverse patch.
    let mut removed_slabs = Vec::new();
    if inverse_kind == InversePatchKind::SelfContained {
        for (shard_idx, spec) in parent_specs.iter().enumerate() {
            let reader = &shard_readers[shard_idx];
            for name in &spec.tensor_names {
                let Some((layer, _)) = parse_moe_expert_tensor_layer(name) else {
                    continue;
                };
                let Some(old_to_new) = layer_old_to_new.get(&layer) else {
                    continue;
                };
                let loc = reader
                    .tensor_info(name)
                    .ok_or(CoreError::ArtifactCorrupted(
                        "parent tensor missing while building SelfContained inverse patch",
                    ))?;
                let mut entries = Vec::new();
                let mut slab_bytes_val = 0_usize;
                for (orig_id, mapped) in old_to_new.iter().enumerate() {
                    if mapped.is_none() {
                        let (slab_len, slab_off) = checked_expert_slab_span(
                            &loc.dims,
                            loc.ggml_type,
                            loc.byte_len,
                            orig_e,
                            orig_id,
                        )?;
                        slab_bytes_val = slab_len;
                        let raw = reader.read_tensor_subrange(name, slab_off, slab_len)?;
                        entries.push((orig_id, raw));
                    }
                }
                if !entries.is_empty() {
                    removed_slabs.push(RemovedTensorSlabs {
                        tensor_name: name.clone(),
                        layer,
                        ggml_type: loc.ggml_type,
                        orig_dims: loc.dims.clone(),
                        slab_bytes: slab_bytes_val,
                        removed_entries: entries,
                    });
                }
            }
        }
    }

    let mut shard_files = Vec::with_capacity(rewrite_manifest.shards.len());
    let mut shard_digests = BTreeMap::new();
    let mut child_digest_input = String::new();
    for s in &rewrite_manifest.shards {
        shard_files.push(s.filename.clone());
        shard_digests.insert(s.filename.clone(), s.sha256_hex.clone());
        child_digest_input.push_str(&format!("{}:{}\n", s.filename, s.sha256_hex));
    }
    let content_digest = sha256_hex(child_digest_input.as_bytes());
    let cache_bust_digest = StandaloneBundleManifest::compute_cache_bust_digest(
        &content_digest,
        generation,
        &layer_new_to_old,
    );

    let mut inverse = InversePatchBundle {
        schema_version: "tv-inverse-patch/v1".to_string(),
        kind: inverse_kind,
        parent_digest: parent_digest.clone(),
        child_digest: content_digest.clone(),
        architecture: rewrite_manifest.architecture.clone(),
        orig_expert_count: orig_e,
        new_expert_count: new_e,
        layer_new_to_old: layer_new_to_old.clone(),
        layer_old_to_new: layer_old_to_new.clone(),
        original_shard_layout: parent_specs,
        removed_slabs,
        patch_digest: String::new(),
    };
    inverse.patch_digest = inverse.compute_patch_digest();

    let manifest = StandaloneBundleManifest {
        schema_version: "tv-standalone-bundle/v1".to_string(),
        bundle_kind: BundleKind::StandaloneModel,
        generation,
        architecture: rewrite_manifest.architecture,
        parent_digest,
        content_digest,
        cache_bust_digest,
        payload_bytes: rewrite_manifest.total_payload_bytes,
        file_bytes: rewrite_manifest.total_file_bytes,
        shard_files,
        shard_digests,
        layer_new_to_old,
        layer_old_to_new,
        inverse_patch_kind: inverse_kind,
        inverse_patch_digest: inverse.patch_digest.clone(),
    };

    // Persist standalone manifest JSON (strictly relative filenames, zero parent paths).
    let manifest_path = child_out_dir.join("bundle_manifest.json");
    let mut mf = File::create(&manifest_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed writing bundle_manifest.json {}: {e}",
            manifest_path.display()
        ))
    })?;
    mf.write_all(manifest.to_canonical_json().as_bytes())
        .map_err(|e| CoreError::IoError(format!("failed writing bundle_manifest.json: {e}")))?;
    mf.sync_all()
        .map_err(|e| CoreError::IoError(format!("failed fsyncing bundle_manifest.json: {e}")))?;

    Ok((manifest, inverse))
}

/// Verifies a standalone child bundle in complete isolation:
/// - Rejects non-standalone bundle kinds (`Overlay` / `AnalysisOnly`).
/// - Verifies ZERO absolute or parent filesystem paths appear in `shard_files` or manifest JSON.
/// - Re-opens the bundle via `ShardedGgufReader::open` and checks exact `payload_bytes` vs `file_bytes`.
/// - Verifies bijectivity of every layer's `new_to_old` <-> `old_to_new` reverse map.
/// - Recomputes and verifies `content_digest` and `cache_bust_digest`.
pub fn verify_isolated_bundle(
    bundle_dir: &Path,
    manifest: &StandaloneBundleManifest,
    forbidden_parent_path: Option<&Path>,
) -> CoreResult<IsolatedVerificationReceipt> {
    if !matches!(
        manifest.bundle_kind,
        BundleKind::StandaloneModel | BundleKind::StandaloneLayer
    ) {
        return Err(CoreError::ArtifactVerify(
            "non-standalone bundle kind cannot pass isolated standalone verification",
        ));
    }
    if manifest.shard_files.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "StandaloneBundleManifest lists zero shard files",
        ));
    }

    // 1. Verify zero parent or absolute filesystem paths in shard_files & persisted JSON.
    for fname in &manifest.shard_files {
        if Path::new(fname).is_absolute()
            || fname.contains("..")
            || fname.contains('/')
            || fname.contains('\\')
        {
            return Err(CoreError::ArtifactVerify(
                "StandaloneBundleManifest contains forbidden non-relative shard path",
            ));
        }
    }
    let manifest_json_path = bundle_dir.join("bundle_manifest.json");
    if manifest_json_path.is_file() {
        let raw_json = fs::read_to_string(&manifest_json_path)
            .map_err(|e| CoreError::IoError(format!("failed reading bundle_manifest.json: {e}")))?;
        if let Some(parent_p) = forbidden_parent_path {
            let parent_str = parent_p.to_string_lossy();
            if !parent_str.is_empty() && raw_json.contains(parent_str.as_ref()) {
                return Err(CoreError::ArtifactVerify(
                    "bundle_manifest.json leaks forbidden parent directory path",
                ));
            }
        }
    }

    // 2. Verify reverse map bijectivity for every layer.
    if manifest.layer_new_to_old.len() != manifest.layer_old_to_new.len() {
        return Err(CoreError::ArtifactVerify(
            "layer_new_to_old and layer_old_to_new key mismatch",
        ));
    }
    for (&layer, new_to_old) in &manifest.layer_new_to_old {
        let old_to_new = manifest
            .layer_old_to_new
            .get(&layer)
            .ok_or(CoreError::ArtifactVerify(
                "missing layer in layer_old_to_new",
            ))?;
        verify_bijective_maps(new_to_old, old_to_new)?;
    }

    // 3. Recompute shard SHA-256 digests and exact on-disk file bytes.
    let mut actual_file_bytes = 0_u64;
    let mut digest_input = String::new();
    for fname in &manifest.shard_files {
        let sp = bundle_dir.join(fname);
        if !sp.is_file() {
            return Err(CoreError::ArtifactVerify(
                "missing shard file in isolated bundle",
            ));
        }
        let f_len = fs::metadata(&sp)
            .map_err(|e| CoreError::IoError(format!("failed stating shard {}: {e}", sp.display())))?
            .len();
        actual_file_bytes = actual_file_bytes
            .checked_add(f_len)
            .ok_or(CoreError::ArtifactCorrupted("bundle file_bytes overflow"))?;
        let digest = sha256_file_hex(&sp)?;
        if manifest.shard_digests.get(fname) != Some(&digest) {
            return Err(CoreError::ArtifactVerify("bundle shard SHA-256 mismatch"));
        }
        digest_input.push_str(&format!("{fname}:{digest}\n"));
    }
    let verified_content_digest = sha256_hex(digest_input.as_bytes());
    if verified_content_digest != manifest.content_digest {
        return Err(CoreError::ArtifactVerify("bundle content_digest mismatch"));
    }
    let verified_cache_bust_digest = StandaloneBundleManifest::compute_cache_bust_digest(
        &verified_content_digest,
        manifest.generation,
        &manifest.layer_new_to_old,
    );
    if verified_cache_bust_digest != manifest.cache_bust_digest {
        return Err(CoreError::ArtifactVerify(
            "bundle cache_bust_digest mismatch",
        ));
    }

    // 4. Reload cleanly with ShardedGgufReader and verify exact payload_bytes vs file_bytes.
    let reader = ShardedGgufReader::open(bundle_dir)?;
    if reader.shard_count() != manifest.shard_files.len() {
        return Err(CoreError::ArtifactVerify(
            "isolated reload shard_count mismatch",
        ));
    }
    let mut actual_payload_bytes = 0_u64;
    for name in reader.tensor_names() {
        let loc = reader
            .tensor_info(name)
            .ok_or(CoreError::ArtifactCorrupted(
                "missing tensor during isolated verify",
            ))?;
        actual_payload_bytes = actual_payload_bytes
            .checked_add(loc.byte_len as u64)
            .ok_or(CoreError::ArtifactCorrupted(
                "bundle payload_bytes overflow",
            ))?;
    }
    if actual_payload_bytes != manifest.payload_bytes || actual_file_bytes != manifest.file_bytes {
        return Err(CoreError::ArtifactVerify(
            "isolated bundle payload_bytes or file_bytes accounting mismatch",
        ));
    }
    if actual_file_bytes < actual_payload_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "file_bytes cannot be smaller than payload_bytes",
        ));
    }

    Ok(IsolatedVerificationReceipt {
        shard_count: reader.shard_count(),
        tensor_count: reader.tensor_count(),
        verified_payload_bytes: actual_payload_bytes,
        verified_file_bytes: actual_file_bytes,
        verified_content_digest,
        verified_cache_bust_digest,
    })
}

/// Applies an [`InversePatchBundle`] to restore the original parent GGUF shards into `restored_out_dir`.
///
/// - For [`InversePatchKind::SelfContained`]: interleaves surviving child expert slabs with
///   archived removed slabs in exact original expert ID order without needing the parent directory.
/// - For [`InversePatchKind::ParentRequired`]: verifies parent accessibility and exact digest;
///   when parent is missing, deleted, or digest-mismatched, fails closed with an explicit
///   unrecoverable error and publishes nothing.
pub fn apply_inverse_patch_to_restore(
    child_dir: &Path,
    inverse: &InversePatchBundle,
    parent_fallback_dir: Option<&Path>,
    restored_out_dir: &Path,
) -> CoreResult<RestoreReceipt> {
    if inverse.compute_patch_digest() != inverse.patch_digest {
        return Err(CoreError::ArtifactVerify(
            "InversePatchBundle patch_digest verification failed",
        ));
    }
    for (&layer, new_to_old) in &inverse.layer_new_to_old {
        let old_to_new = inverse
            .layer_old_to_new
            .get(&layer)
            .ok_or(CoreError::ArtifactVerify(
                "missing layer_old_to_new in inverse patch",
            ))?;
        verify_bijective_maps(new_to_old, old_to_new)?;
    }

    let child_reader = ShardedGgufReader::open(child_dir)?;

    match inverse.kind {
        InversePatchKind::ParentRequired => {
            let Some(parent_dir) = parent_fallback_dir else {
                return Err(CoreError::ArtifactVerify(
                    "unrecoverable ParentRequired inverse patch: parent artifact not supplied",
                ));
            };
            if !parent_dir.is_dir() {
                return Err(CoreError::ArtifactVerify(
                    "unrecoverable ParentRequired inverse patch: parent directory missing or inaccessible",
                ));
            }
            // Verify all original parent shards exist and match recorded parent_digest!
            let mut digest_input = String::new();
            for spec in &inverse.original_shard_layout {
                let p = parent_dir.join(&spec.filename);
                if !p.is_file() {
                    return Err(CoreError::ArtifactVerify(
                        "unrecoverable ParentRequired inverse patch: parent shard missing",
                    ));
                }
                let d = sha256_file_hex(&p)?;
                digest_input.push_str(&format!("{}:{d}\n", spec.filename));
            }
            let actual_parent_digest = sha256_hex(digest_input.as_bytes());
            if actual_parent_digest != inverse.parent_digest {
                return Err(CoreError::ArtifactVerify(
                    "unrecoverable ParentRequired inverse patch: parent digest mismatch",
                ));
            }
            fs::create_dir_all(restored_out_dir).map_err(|e| {
                CoreError::IoError(format!(
                    "failed creating restored_out_dir {}: {e}",
                    restored_out_dir.display()
                ))
            })?;
            let mut restored_shards = Vec::with_capacity(inverse.original_shard_layout.len());
            for spec in &inverse.original_shard_layout {
                let dst = restored_out_dir.join(&spec.filename);
                fs::copy(parent_dir.join(&spec.filename), &dst).map_err(|e| {
                    CoreError::IoError(format!("failed copying parent shard to restore: {e}"))
                })?;
                restored_shards.push(dst);
            }
            let verify_r = ShardedGgufReader::open(restored_out_dir)?;
            Ok(RestoreReceipt {
                restored_shards,
                restored_digest: actual_parent_digest,
                restored_expert_count: inverse.orig_expert_count,
                restored_tensor_count: verify_r.tensor_count(),
            })
        }
        InversePatchKind::SelfContained => {
            let removed_map: BTreeMap<&str, &RemovedTensorSlabs> = inverse
                .removed_slabs
                .iter()
                .map(|r| (r.tensor_name.as_str(), r))
                .collect();

            fs::create_dir_all(restored_out_dir).map_err(|e| {
                CoreError::IoError(format!(
                    "failed creating restored_out_dir {}: {e}",
                    restored_out_dir.display()
                ))
            })?;

            let mut restored_shards = Vec::with_capacity(inverse.original_shard_layout.len());
            let mut digest_input = String::new();
            let mut total_tensors = 0_usize;

            for spec in &inverse.original_shard_layout {
                let mut writer = GgufV3Writer::new();
                for (k, v) in &spec.metadata {
                    writer.add_metadata(k.clone(), v.clone());
                }

                for name in &spec.tensor_names {
                    let child_loc =
                        child_reader
                            .tensor_info(name)
                            .ok_or(CoreError::ArtifactCorrupted(
                                "child bundle missing expected tensor during inverse restore",
                            ))?;
                    if let Some(removed_info) = removed_map.get(name.as_str()) {
                        let old_to_new = inverse.layer_old_to_new.get(&removed_info.layer).ok_or(
                            CoreError::ArtifactCorrupted(
                                "missing layer reverse map during restore",
                            ),
                        )?;
                        let removed_by_id: BTreeMap<usize, &[u8]> = removed_info
                            .removed_entries
                            .iter()
                            .map(|(eid, bytes)| (*eid, bytes.as_slice()))
                            .collect();
                        let child_raw = child_reader.read_tensor_raw_bytes(name)?;
                        let slab_len = removed_info.slab_bytes;
                        let mut restored_raw =
                            Vec::with_capacity(inverse.orig_expert_count * slab_len);
                        for (orig_id, &mapped_slot) in old_to_new
                            .iter()
                            .enumerate()
                            .take(inverse.orig_expert_count)
                        {
                            if let Some(child_slot) = mapped_slot {
                                let start = child_slot * slab_len;
                                let end = start + slab_len;
                                if end > child_raw.len() {
                                    return Err(CoreError::ArtifactCorrupted(
                                        "child slab slice out of bounds during restore",
                                    ));
                                }
                                restored_raw.extend_from_slice(&child_raw[start..end]);
                            } else {
                                let rem = removed_by_id.get(&orig_id).ok_or(
                                    CoreError::ArtifactCorrupted(
                                        "SelfContained inverse patch missing removed expert slab",
                                    ),
                                )?;
                                if rem.len() != slab_len {
                                    return Err(CoreError::ArtifactCorrupted(
                                        "removed expert slab byte length mismatch",
                                    ));
                                }
                                restored_raw.extend_from_slice(rem);
                            }
                        }
                        writer.add_raw_tensor(
                            name.clone(),
                            removed_info.orig_dims.clone(),
                            removed_info.ggml_type,
                            restored_raw,
                        )?;
                    } else {
                        let raw = child_reader.read_tensor_raw_bytes(name)?;
                        writer.add_raw_tensor(
                            name.clone(),
                            child_loc.dims.clone(),
                            child_loc.ggml_type,
                            raw,
                        )?;
                    }
                    total_tensors += 1;
                }

                let dst_path = restored_out_dir.join(&spec.filename);
                let bytes = writer.serialize()?;
                let mut f = File::create(&dst_path).map_err(|e| {
                    CoreError::IoError(format!(
                        "failed writing restored GGUF shard {}: {e}",
                        dst_path.display()
                    ))
                })?;
                f.write_all(&bytes).map_err(|e| {
                    CoreError::IoError(format!("failed writing restored shard: {e}"))
                })?;
                f.sync_all().map_err(|e| {
                    CoreError::IoError(format!("failed fsyncing restored shard: {e}"))
                })?;
                let d = sha256_file_hex(&dst_path)?;
                digest_input.push_str(&format!("{}:{d}\n", spec.filename));
                restored_shards.push(dst_path);
            }

            // Reload restored directory to confirm structural & hyperparameter integrity!
            let verify_r = ShardedGgufReader::open(restored_out_dir)?;
            let hp = verify_r.extract_model_hyperparams()?;
            if hp.expert_count != Some(inverse.orig_expert_count) {
                return Err(CoreError::ArtifactCorrupted(
                    "restored GGUF expert_count does not match orig_expert_count",
                ));
            }
            let restored_digest = sha256_hex(digest_input.as_bytes());
            Ok(RestoreReceipt {
                restored_shards,
                restored_digest,
                restored_expert_count: inverse.orig_expert_count,
                restored_tensor_count: total_tensors,
            })
        }
    }
}

fn build_bijective_old_to_new(
    orig_e: usize,
    new_to_old: &[usize],
) -> CoreResult<Vec<Option<usize>>> {
    let mut old_to_new = vec![None; orig_e];
    for (slot, &old_id) in new_to_old.iter().enumerate() {
        if old_id >= orig_e || old_to_new[old_id].is_some() {
            return Err(CoreError::Config(
                "invalid or duplicate new_to_old expert ID",
            ));
        }
        old_to_new[old_id] = Some(slot);
    }
    Ok(old_to_new)
}

fn verify_bijective_maps(new_to_old: &[usize], old_to_new: &[Option<usize>]) -> CoreResult<()> {
    let mut seen = BTreeSet::new();
    for (slot, &old_id) in new_to_old.iter().enumerate() {
        if old_id >= old_to_new.len() || !seen.insert(old_id) {
            return Err(CoreError::ArtifactVerify(
                "invalid or duplicate ID in new_to_old",
            ));
        }
        if old_to_new[old_id] != Some(slot) {
            return Err(CoreError::ArtifactVerify(
                "old_to_new is not bijective inverse",
            ));
        }
    }
    let some_cnt = old_to_new.iter().filter(|x| x.is_some()).count();
    if some_cnt != new_to_old.len() {
        return Err(CoreError::ArtifactVerify(
            "old_to_new contains extra entries",
        ));
    }
    Ok(())
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensvode_loader_gguf::{
        LayerExpertRetainSpec, SyntheticQwen4Config, build_synthetic_sharded_qwen4_gguf,
    };

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn unique_tmp(label: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tensvode_bundle_export_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_plan() -> MoeRewritePlan {
        let mut specs = BTreeMap::new();
        for l in 0..3 {
            specs.insert(
                l,
                LayerExpertRetainSpec {
                    layer: l,
                    new_to_old: vec![0, 2, 4, 7],
                    protected: vec![2],
                },
            );
        }
        let mut p = MoeRewritePlan::new(4, specs);
        p.mtp_layer = Some(2);
        p
    }

    #[test]
    fn t_a2_10_pos() {
        let root = unique_tmp("a2_10_pos");
        let parent_dir = root.join("parent");
        let child_dir = root.join("child");
        let restored_dir = root.join("restored");

        let cfg = SyntheticQwen4Config::default();
        let parent_shards = build_synthetic_sharded_qwen4_gguf(&parent_dir, &cfg).unwrap();

        // Snapshot all parent tensor bytes and decoded values before removing parent.
        let parent_reader = ShardedGgufReader::open(&parent_dir).unwrap();
        let mut orig_tensors_raw = BTreeMap::new();
        let mut orig_tensors_f32 = BTreeMap::new();
        for name in parent_reader.tensor_names() {
            orig_tensors_raw.insert(
                name.to_string(),
                parent_reader.read_tensor_raw_bytes(name).unwrap(),
            );
            orig_tensors_f32.insert(
                name.to_string(),
                parent_reader.read_tensor_f32(name).unwrap(),
            );
        }
        drop(parent_reader);

        let plan = make_plan();
        let (manifest, inverse) = export_standalone_bundle(
            &parent_shards,
            &child_dir,
            &plan,
            InversePatchKind::SelfContained,
            1,
        )
        .unwrap();
        assert!(manifest.file_bytes > manifest.payload_bytes);
        assert_eq!(manifest.generation, 1);

        // Cross-generation cache bust digest MUST differ when generation increments.
        let gen2_bust = StandaloneBundleManifest::compute_cache_bust_digest(
            &manifest.content_digest,
            2,
            &manifest.layer_new_to_old,
        );
        assert_ne!(gen2_bust, manifest.cache_bust_digest);

        // Delete parent directory completely!
        fs::remove_dir_all(&parent_dir).unwrap();
        assert!(!parent_dir.exists());

        // Verify isolated child bundle loads independently with zero parent paths.
        let receipt = verify_isolated_bundle(&child_dir, &manifest, Some(&parent_dir)).unwrap();
        assert_eq!(receipt.shard_count, 2);
        assert_eq!(receipt.verified_payload_bytes, manifest.payload_bytes);
        assert_eq!(receipt.verified_file_bytes, manifest.file_bytes);

        // Apply self-contained inverse patch WITHOUT parent directory to restore original parent!
        let restore_receipt =
            apply_inverse_patch_to_restore(&child_dir, &inverse, None, &restored_dir).unwrap();
        assert_eq!(restore_receipt.restored_expert_count, 8);
        assert_eq!(
            restore_receipt.restored_tensor_count,
            orig_tensors_raw.len()
        );

        // Reload restored GGUF and verify EVERY tensor matches original parent byte-for-byte & f32!
        let restored_reader = ShardedGgufReader::open(&restored_dir).unwrap();
        assert_eq!(restored_reader.tensor_count(), orig_tensors_raw.len());
        for (name, expected_raw) in &orig_tensors_raw {
            let actual_raw = restored_reader.read_tensor_raw_bytes(name).unwrap();
            assert_eq!(
                &actual_raw, expected_raw,
                "restored raw bytes mismatch for {name}"
            );
            let actual_f32 = restored_reader.read_tensor_f32(name).unwrap();
            assert_eq!(
                actual_f32, orig_tensors_f32[name],
                "restored f32 mismatch for {name}"
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn t_a2_10_neg() {
        let root = unique_tmp("a2_10_neg");
        let parent_dir = root.join("parent");
        let child_dir = root.join("child");
        let restored_dir = root.join("restored");

        let cfg = SyntheticQwen4Config::default();
        let parent_shards = build_synthetic_sharded_qwen4_gguf(&parent_dir, &cfg).unwrap();
        let plan = make_plan();

        let (manifest, inverse_parent_req) = export_standalone_bundle(
            &parent_shards,
            &child_dir,
            &plan,
            InversePatchKind::ParentRequired,
            1,
        )
        .unwrap();
        assert!(inverse_parent_req.removed_slabs.is_empty());

        // Delete parent directory so ParentRequired inverse patch is unrecoverable.
        fs::remove_dir_all(&parent_dir).unwrap();

        // Both None and pointing at deleted parent dir MUST fail with explicit unrecoverable error!
        let err_none =
            apply_inverse_patch_to_restore(&child_dir, &inverse_parent_req, None, &restored_dir);
        assert!(matches!(err_none, Err(CoreError::ArtifactVerify(_))));
        assert!(!restored_dir.exists());

        let err_missing = apply_inverse_patch_to_restore(
            &child_dir,
            &inverse_parent_req,
            Some(&parent_dir),
            &restored_dir,
        );
        assert!(matches!(err_missing, Err(CoreError::ArtifactVerify(_))));
        assert!(!restored_dir.exists());

        // Tampered manifest with non-relative path or broken reverse map MUST be rejected.
        let mut bad_path_manifest = manifest.clone();
        bad_path_manifest.shard_files[0] = "../parent/model-00001-of-00002.gguf".to_string();
        assert!(verify_isolated_bundle(&child_dir, &bad_path_manifest, None).is_err());

        let mut bad_rev_manifest = manifest;
        bad_rev_manifest.layer_old_to_new.get_mut(&0).unwrap()[1] = Some(0);
        assert!(verify_isolated_bundle(&child_dir, &bad_rev_manifest, None).is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
