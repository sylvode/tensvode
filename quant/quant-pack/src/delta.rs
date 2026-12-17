//! Delta package sealing (`--delta-from`) and parent-free `Standalone` materialization
//! (DS.7, Q74, A2-C4, A2-C5).

use ed25519_dalek::SigningKey;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{CancelToken, Digest, StreamingDigest};

use crate::container::{
    EngramShardSource, PackageBuilder, SealedPackageSummary, SegmentInput, SegmentPayload,
    SegmentSource, VerifiedPackageHandle,
};
use crate::manifest::{AlignmentTier, EngramPageTableRef, ParentDependency, SegmentRole};
use crate::qidx::{SegmentKey, SegmentRecord};

/// Stable CLI exit code mapped by CLI wrappers when a Delta parent is missing or mismatched (DS.7, Q74).
pub const DELTA_PARENT_VERIFY_EXIT_CODE: u8 = 31;

/// Internal cryptographically-authenticated tombstone segment key carried inside Delta packages
/// whenever parent segments are pruned/deleted (`A2-C5`). Stripped upon Standalone materialization.
const DELTA_TOMBSTONES_PARAM_ID: &str = "__tvqpack.delta.tombstones.v1";

fn tombstone_segment_key(parent_root_digest: Digest) -> SegmentKey {
    SegmentKey::new(
        DELTA_TOMBSTONES_PARAM_ID,
        parent_root_digest,
        SegmentRole::SlotLayout,
        0,
        0,
    )
}

fn is_tombstone_key(key: &SegmentKey) -> bool {
    key.param_key_id == DELTA_TOMBSTONES_PARAM_ID && key.role == SegmentRole::SlotLayout
}

/// Seals a `Delta` `TVQPACK` containing only segments new or modified relative to `parent_dir`,
/// plus a cryptographically signed deletion tombstone segment when parent segments are pruned,
/// binding `parent_dependency` to the parent's `root_digest` and `binding_id` (DS.7, Q74, A2-C5).
#[allow(clippy::too_many_arguments)]
pub fn seal_delta_from_parent(
    parent_dir: &Path,
    delta_out_dir: &Path,
    model_family: impl Into<String>,
    source_model_rev: impl Into<String>,
    graph_ref: Digest,
    target_binding_id: Digest,
    target_segments: Vec<SegmentInput>,
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
    signing: Option<(String, SigningKey)>,
    cancel: Option<&CancelToken>,
) -> CoreResult<SealedPackageSummary> {
    let sources: Vec<SegmentSource> = target_segments
        .into_iter()
        .map(SegmentSource::from)
        .collect();
    seal_delta_from_parent_sources(
        parent_dir,
        delta_out_dir,
        model_family,
        source_model_rev,
        graph_ref,
        target_binding_id,
        sources,
        supported_caps,
        trusted_pubkeys,
        signing,
        cancel,
    )
}

fn hash_file_slice_for_delta(path: &Path, offset: u64, byte_len: u64) -> CoreResult<Digest> {
    let mut f = File::open(path)
        .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", path.display())))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|err| CoreError::IoError(format!("seek `{}`: {err}", path.display())))?;
    let mut buf = vec![0_u8; 64 * 1024];
    let mut hasher = StreamingDigest::new();
    let mut rem = byte_len;
    while rem > 0 {
        let want = (rem as usize).min(buf.len());
        f.read_exact(&mut buf[..want]).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "seal_delta_from_parent_sources",
                format!("short read hashing delta slice: {err}"),
            )
        })?;
        hasher.update(&buf[..want]);
        rem -= want as u64;
    }
    Ok(hasher.finalize())
}

/// Bounded-RAM streaming variant of [`seal_delta_from_parent`] accepting [`SegmentSource`] payloads.
#[allow(clippy::too_many_arguments)]
pub fn seal_delta_from_parent_sources(
    parent_dir: &Path,
    delta_out_dir: &Path,
    model_family: impl Into<String>,
    source_model_rev: impl Into<String>,
    graph_ref: Digest,
    target_binding_id: Digest,
    target_segments: Vec<SegmentSource>,
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
    signing: Option<(String, SigningKey)>,
    cancel: Option<&CancelToken>,
) -> CoreResult<SealedPackageSummary> {
    let require_sig = !trusted_pubkeys.is_empty();
    let parent = VerifiedPackageHandle::open_and_verify(
        parent_dir,
        supported_caps,
        trusted_pubkeys,
        require_sig,
    )
    .map_err(|_| CoreError::ArtifactVerify("delta parent package missing or invalid"))?;

    let mut builder =
        PackageBuilder::new(model_family, source_model_rev, graph_ref, target_binding_id);
    builder.with_parent_dependency(ParentDependency {
        parent_root_digest: parent.root_digest(),
        parent_binding_id: parent.manifest().binding_id,
    });
    for cap in &parent.manifest().required_capabilities {
        builder.with_capability(cap.clone());
    }
    for branch in &parent.manifest().excluded_branches {
        builder.with_excluded_branch(branch.clone());
    }
    if let Some((kid, key)) = signing {
        builder.with_signing_key(kid, key);
    }

    let mut target_keys = BTreeSet::new();
    for seg in target_segments {
        if is_tombstone_key(&seg.key) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "seal_delta_from_parent",
                "caller segment collides with reserved delta tombstone key",
            ));
        }
        target_keys.insert(seg.key.clone());
        let prev_opt = parent.qidx().lookup(&seg.key)?;
        match seg.payload {
            SegmentPayload::InMemory(bytes) => {
                let sha = Digest::hash_raw(&bytes);
                let unchanged = prev_opt.is_some_and(|prev| {
                    prev.content_sha256 == sha && prev.payload_bytes == bytes.len() as u64
                });
                if !unchanged {
                    builder.add_segment(seg.key, seg.alignment, bytes);
                }
            }
            SegmentPayload::FileSlice {
                path,
                offset,
                byte_len,
            } => {
                let unchanged = match prev_opt {
                    Some(prev) if prev.payload_bytes == byte_len => {
                        let sha = hash_file_slice_for_delta(&path, offset, byte_len)?;
                        prev.content_sha256 == sha
                    }
                    _ => false,
                };
                if !unchanged {
                    builder.add_segment_source(SegmentSource {
                        key: seg.key,
                        alignment: seg.alignment,
                        payload: SegmentPayload::FileSlice {
                            path,
                            offset,
                            byte_len,
                        },
                    });
                }
            }
            SegmentPayload::Lazy { producer, .. } => {
                let bytes = producer()?;
                let sha = Digest::hash_raw(&bytes);
                let unchanged = prev_opt.is_some_and(|prev| {
                    prev.content_sha256 == sha && prev.payload_bytes == bytes.len() as u64
                });
                if !unchanged {
                    builder.add_segment(seg.key, seg.alignment, bytes);
                }
            }
        }
    }

    // Record cryptographically authenticated deletion tombstones for any parent segment absent from target_segments (A2-C5).
    let mut deleted: Vec<SegmentKey> = parent
        .qidx()
        .records()
        .iter()
        .map(|r| r.key())
        .filter(|k| !is_tombstone_key(k) && !target_keys.contains(k))
        .collect();
    deleted.sort();
    deleted.dedup();
    if !deleted.is_empty() {
        let tomb_bytes = serde_json::to_vec(&deleted).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "seal_delta_from_parent",
                format!("failed serializing delta deletion tombstones: {err}"),
            )
        })?;
        builder.add_segment(
            tombstone_segment_key(parent.root_digest()),
            AlignmentTier::Regular64,
            tomb_bytes,
        );
    }

    builder.seal(delta_out_dir, cancel)
}

/// Materializes a single-hop `Delta` package together with its verified Standalone `parent_dir`
/// into a 100% parent-free `Standalone` `TVQPACK` at `out_dir` (DS.7, Q74, A2-C4, A2-C5).
///
/// Missing, corrupt, unmaterialized-Delta, or mismatched parent packages fail closed with
/// [`CoreError::ArtifactVerify`] (CLI exit `31`). Engram shards are streamed page-by-page in
/// O(`page_bytes`) RAM without materializing tables in memory.
#[allow(clippy::too_many_arguments)]
pub fn materialize_standalone(
    delta_dir: &Path,
    parent_dir: &Path,
    out_dir: &Path,
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
    signing: Option<(String, SigningKey)>,
    deduplicate_segments: bool,
    cancel: Option<&CancelToken>,
) -> CoreResult<SealedPackageSummary> {
    materialize_standalone_chain(
        &[parent_dir, delta_dir],
        out_dir,
        supported_caps,
        trusted_pubkeys,
        signing,
        deduplicate_segments,
        cancel,
    )
}

/// Materializes an arbitrary-depth chain `[standalone_base, delta_1, ..., delta_k]` into a
/// 100% parent-free `Standalone` `TVQPACK` at `out_dir` (`A2-C4`, `A2-C5`).
///
/// Enforces:
/// - `chain_root_to_leaf[0]` MUST be a Standalone package (`parent_dependency.is_none()`).
/// - Each subsequent `delta_i` MUST carry `parent_dependency` matching `chain_root_to_leaf[i - 1]`'s
///   verified `root_digest` and `binding_id`.
/// - Pruned segments listed in authenticated tombstone segments are deleted and never resurrected.
/// - Engram tables are streamed page-by-page in O(`page_bytes`) RAM from the latest package carrying
///   each layer.
#[allow(clippy::too_many_arguments)]
pub fn materialize_standalone_chain(
    chain_root_to_leaf: &[&Path],
    out_dir: &Path,
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
    signing: Option<(String, SigningKey)>,
    deduplicate_segments: bool,
    cancel: Option<&CancelToken>,
) -> CoreResult<SealedPackageSummary> {
    if chain_root_to_leaf.len() < 2 {
        return Err(CoreError::ArtifactVerify(
            "delta materialization chain requires at least [standalone_parent, delta]",
        ));
    }
    let require_sig = !trusted_pubkeys.is_empty();

    let base = VerifiedPackageHandle::open_and_verify(
        chain_root_to_leaf[0],
        supported_caps,
        trusted_pubkeys,
        require_sig,
    )
    .map_err(|_| CoreError::ArtifactVerify("missing or invalid delta parent package"))?;
    if base.manifest().parent_dependency.is_some() {
        return Err(CoreError::ArtifactVerify(
            "delta parent package is itself an unmaterialized Delta; provide full chain starting from Standalone base",
        ));
    }

    // Stream segment payloads lazily via verified package handles so 510 GB materialization runs
    // in O(single tensor) RAM rather than loading all shards into heap memory.
    let mut merged: BTreeMap<
        SegmentKey,
        (
            AlignmentTier,
            Arc<Mutex<VerifiedPackageHandle>>,
            SegmentRecord,
        ),
    > = BTreeMap::new();
    let mut engram_sources: BTreeMap<u32, (PathBuf, EngramPageTableRef)> = BTreeMap::new();
    let mut prev_root_digest = base.root_digest();
    let mut prev_binding_id = base.manifest().binding_id;
    let mut leaf_manifest = base.manifest().clone();
    for tbl in &base.manifest().engram_page_tables {
        engram_sources.insert(
            tbl.layer_id,
            (base.package_dir().to_path_buf(), tbl.clone()),
        );
    }
    let base_records = base.qidx().records().to_vec();
    let mut base_tiers = Vec::with_capacity(base_records.len());
    for rec in &base_records {
        base_tiers.push(base.shard_alignment(rec.shard_id)?);
    }
    let base_arc = Arc::new(Mutex::new(base));
    for (rec, tier) in base_records.into_iter().zip(base_tiers) {
        let key = rec.key();
        if is_tombstone_key(&key) {
            continue;
        }
        merged.insert(key, (tier, Arc::clone(&base_arc), rec));
    }

    for delta_path in &chain_root_to_leaf[1..] {
        let mut delta = VerifiedPackageHandle::open_and_verify(
            delta_path,
            supported_caps,
            trusted_pubkeys,
            require_sig,
        )?;
        let dep = delta
            .manifest()
            .parent_dependency
            .clone()
            .ok_or(CoreError::ArtifactVerify(
                "package has no parent_dependency to materialize",
            ))?;
        if prev_root_digest != dep.parent_root_digest || prev_binding_id != dep.parent_binding_id {
            return Err(CoreError::ArtifactVerify(
                "delta parent root_digest or binding_id mismatch",
            ));
        }

        let delta_records = delta.qidx().records().to_vec();
        let expected_tomb_key = tombstone_segment_key(dep.parent_root_digest);
        for rec in &delta_records {
            let key = rec.key();
            if is_tombstone_key(&key) {
                if key != expected_tomb_key {
                    return Err(CoreError::ArtifactVerify(
                        "delta tombstone segment key does not match parent_root_digest",
                    ));
                }
                let raw = delta.read_verified_record(rec, cancel)?;
                let deleted: Vec<SegmentKey> = serde_json::from_slice(&raw).map_err(|_| {
                    CoreError::ArtifactVerify("malformed delta deletion tombstone payload")
                })?;
                for del_key in deleted {
                    merged.remove(&del_key);
                }
            }
        }
        let mut delta_tiers = Vec::with_capacity(delta_records.len());
        for rec in &delta_records {
            delta_tiers.push(delta.shard_alignment(rec.shard_id)?);
        }
        for tbl in &delta.manifest().engram_page_tables {
            engram_sources.insert(
                tbl.layer_id,
                (delta.package_dir().to_path_buf(), tbl.clone()),
            );
        }
        prev_root_digest = delta.root_digest();
        prev_binding_id = delta.manifest().binding_id;
        leaf_manifest = delta.manifest().clone();

        let delta_arc = Arc::new(Mutex::new(delta));
        for (rec, tier) in delta_records.into_iter().zip(delta_tiers) {
            let key = rec.key();
            if is_tombstone_key(&key) {
                continue;
            }
            merged.insert(key, (tier, Arc::clone(&delta_arc), rec));
        }
    }

    let mut builder = PackageBuilder::new(
        leaf_manifest.model_family,
        leaf_manifest.source_model_rev,
        leaf_manifest.graph_ref,
        leaf_manifest.binding_id,
    );
    builder.with_deduplicate_segments(deduplicate_segments);
    for cap in leaf_manifest.required_capabilities {
        builder.with_capability(cap);
    }
    for branch in leaf_manifest.excluded_branches {
        builder.with_excluded_branch(branch);
    }
    if let Some((kid, key)) = signing {
        builder.with_signing_key(kid, key);
    }
    for (key, (alignment, handle_arc, rec)) in merged {
        let est = rec.payload_bytes;
        builder.add_segment_source(SegmentSource {
            key,
            alignment,
            payload: SegmentPayload::Lazy {
                estimated_bytes: est,
                producer: Box::new(move || {
                    let mut guard = handle_arc.lock().map_err(|_| {
                        CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "materialize_standalone_chain",
                            "package handle lock poisoned",
                        )
                    })?;
                    guard.read_verified_record(&rec, None)
                }),
            },
        });
    }
    // Stream Engram shards page-by-page in O(page_bytes) RAM instead of gathering into heap (A2-C4).
    for (_layer, (src_pkg_dir, tbl)) in engram_sources {
        builder.add_engram_source(EngramShardSource::PagedTvpFile {
            layer_id: tbl.layer_id,
            row_count: tbl.row_count,
            page_bytes: tbl.page_bytes,
            source_package_dir: src_pkg_dir,
            source_rel_path: tbl.relative_path,
            source_shard_id: tbl.shard_id,
            expected_small_page_root: tbl.small_page_root,
        });
    }

    builder.seal(out_dir, cancel)
}
