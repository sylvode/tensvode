//! Delta package sealing (`--delta-from`) and parent-free `Standalone` materialization
//! (DS.7, Q74).

use ed25519_dalek::SigningKey;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_quant_core::{CancelToken, Digest};

use crate::container::{
    EngramShardInput, PackageBuilder, SealedPackageSummary, SegmentInput, VerifiedPackageHandle,
};
use crate::manifest::{AlignmentTier, EngramPageTableRef, ParentDependency};
use crate::merkle::{ENGRAM_ROW_BYTES, ENGRAM_WEIGHT_ROW_BYTES};
use crate::qidx::SegmentKey;

/// Stable CLI exit code mapped by CLI wrappers when a Delta parent is missing or mismatched (DS.7, Q74).
pub const DELTA_PARENT_VERIFY_EXIT_CODE: u8 = 31;

/// Seals a `Delta` `TVQPACK` containing only segments new or modified relative to `parent_dir`,
/// binding `parent_dependency` to the parent's `root_digest` and `binding_id` (DS.7, Q74).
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
    let parent =
        VerifiedPackageHandle::open_and_verify(parent_dir, supported_caps, trusted_pubkeys, false)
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

    for seg in target_segments {
        let sha = Digest::hash_raw(&seg.payload);
        let unchanged = match parent.qidx().lookup(&seg.key)? {
            Some(prev) => {
                prev.content_sha256 == sha && prev.payload_bytes == seg.payload.len() as u64
            }
            None => false,
        };
        if !unchanged {
            builder.add_segment(seg.key, seg.alignment, seg.payload);
        }
    }

    builder.seal(delta_out_dir, cancel)
}

/// Materializes a `Delta` package together with its verified `parent_dir` into a 100% parent-free
/// `Standalone` `TVQPACK` at `out_dir` (DS.7, Q74).
///
/// Missing, corrupt, or mismatched parent packages fail closed with [`CoreError::ArtifactVerify`]
/// (CLI exit `31`).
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
    let mut delta =
        VerifiedPackageHandle::open_and_verify(delta_dir, supported_caps, trusted_pubkeys, false)?;
    let dep = delta
        .manifest()
        .parent_dependency
        .clone()
        .ok_or(CoreError::ArtifactVerify(
            "package has no parent_dependency to materialize",
        ))?;

    let mut parent =
        VerifiedPackageHandle::open_and_verify(parent_dir, supported_caps, trusted_pubkeys, false)
            .map_err(|_| CoreError::ArtifactVerify("missing or invalid delta parent package"))?;

    if parent.root_digest() != dep.parent_root_digest
        || parent.manifest().binding_id != dep.parent_binding_id
    {
        return Err(CoreError::ArtifactVerify(
            "delta parent root_digest or binding_id mismatch",
        ));
    }

    let mut merged: BTreeMap<SegmentKey, (AlignmentTier, Vec<u8>)> = BTreeMap::new();
    let parent_records = parent.qidx().records().to_vec();
    for rec in parent_records {
        let tier = parent.shard_alignment(rec.shard_id)?;
        let payload = parent.read_verified_record(&rec, cancel)?;
        merged.insert(rec.key(), (tier, payload));
    }

    let delta_records = delta.qidx().records().to_vec();
    for rec in delta_records {
        let tier = delta.shard_alignment(rec.shard_id)?;
        let payload = delta.read_verified_record(&rec, cancel)?;
        merged.insert(rec.key(), (tier, payload));
    }

    let dm = delta.manifest().clone();
    let mut builder = PackageBuilder::new(
        dm.model_family,
        dm.source_model_rev,
        dm.graph_ref,
        dm.binding_id,
    );
    builder.with_deduplicate_segments(deduplicate_segments);
    for cap in dm.required_capabilities {
        builder.with_capability(cap);
    }
    for branch in dm.excluded_branches {
        builder.with_excluded_branch(branch);
    }
    if let Some((kid, key)) = signing {
        builder.with_signing_key(kid, key);
    }
    for (key, (alignment, payload)) in merged {
        builder.add_segment(key, alignment, payload);
    }

    let mut engram_layers: BTreeMap<u32, (&VerifiedPackageHandle, EngramPageTableRef)> =
        BTreeMap::new();
    for tbl in &parent.manifest().engram_page_tables {
        engram_layers.insert(tbl.layer_id, (&parent, tbl.clone()));
    }
    for tbl in &delta.manifest().engram_page_tables {
        engram_layers.insert(tbl.layer_id, (&delta, tbl.clone()));
    }
    for (_layer, (src_pkg, tbl)) in engram_layers {
        let row_ids: Vec<u64> = (0..tbl.row_count).collect();
        let gathered = src_pkg.gather_verified_engram_rows(tbl.layer_id, &row_ids)?;
        let mut weight_bytes =
            Vec::with_capacity((tbl.row_count * ENGRAM_WEIGHT_ROW_BYTES) as usize);
        let mut scale_bytes = Vec::with_capacity((tbl.row_count * 8) as usize);
        for row in gathered.rows.as_chunks::<{ ENGRAM_ROW_BYTES as usize }>().0 {
            weight_bytes.extend_from_slice(&row[..ENGRAM_WEIGHT_ROW_BYTES as usize]);
            scale_bytes.extend_from_slice(&row[ENGRAM_WEIGHT_ROW_BYTES as usize..]);
        }
        builder.add_engram_table(EngramShardInput {
            layer_id: tbl.layer_id,
            row_count: tbl.row_count,
            page_bytes: tbl.page_bytes,
            weight_bytes,
            scale_bytes,
        });
    }

    builder.seal(out_dir, cancel)
}
