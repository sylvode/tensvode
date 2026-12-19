//! Real tensor extraction, immutable content-addressed donor snapshots, and cross-process
//! workspace commit locking for DeepSeek-V4.1 transactional surgery (`Q01`, `Q04`, `Q05`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::{Ds41EditOp, Ds41EditPatch, EditProjectionRole};
use tensvode_quant_pack::{Digest, validate_safe_rel_path};

use crate::component_safety::OutputAliasGuard;
use crate::quant_cli::LogicalDiffSummary;

use super::{
    PersistedDonorRecord, PersistedDs41Workspace, encode_hex_bytes, load_persisted_workspace,
    replay_workspace_at_revision,
};

/// Persisted real tensor payload (weights or scales) carried in DS4.1 donor/composed records (`Q01`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PersistedRealTensorBlob {
    pub(crate) wire_dtype: String,
    pub(crate) shape: Vec<u64>,
    pub(crate) bytes_hex: String,
    pub(crate) content_sha256: Digest,
}

/// Cross-process RAII workspace lockfile guard preventing concurrent lost updates (`Q05`).
pub(crate) struct WorkspaceCommitLock {
    lock_path: PathBuf,
}

impl WorkspaceCommitLock {
    pub(crate) fn acquire(ws_dir: &Path) -> CoreResult<Self> {
        let lock_path = ws_dir.join(".workspace.commit.lock");
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut f) => {
                    let _ = writeln!(f, "pid={}", std::process::id());
                    return Ok(Self { lock_path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if Instant::now() >= deadline {
                        return Err(CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "quant_cli_ds41::WorkspaceCommitLock",
                            "timed out waiting for workspace commit lock",
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    return Err(CoreError::IoError(format!(
                        "acquire workspace lock {}: {e}",
                        lock_path.display()
                    )));
                }
            }
        }
    }
}

impl Drop for WorkspaceCommitLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

pub(crate) fn read_real_expert_tensors_from_index(
    ws_dir: &Path,
    layer: usize,
    expert_id: u32,
) -> CoreResult<BTreeMap<String, PersistedRealTensorBlob>> {
    let Some(idx) = crate::quant_cli::stream::load_tensor_index_if_present(ws_dir)? else {
        return Ok(BTreeMap::new());
    };
    let src_root = PathBuf::from(&idx.source_dir);
    let prefix = format!("layers.{layer}.ffn.experts.{expert_id}.");
    let mut out = BTreeMap::new();
    for t in &idx.tensors {
        if let Some(proj) = t.canonical_name.strip_prefix(&prefix) {
            let shard_abs = src_root.join(&t.shard_rel_path);
            let mut f = fs::File::open(&shard_abs).map_err(|e| {
                CoreError::IoError(format!("open source shard `{}`: {e}", shard_abs.display()))
            })?;
            f.seek(SeekFrom::Start(t.file_offset)).map_err(|e| {
                CoreError::IoError(format!("seek source shard `{}`: {e}", shard_abs.display()))
            })?;
            let mut raw = vec![0_u8; t.byte_len as usize];
            f.read_exact(&mut raw).map_err(|e| {
                CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "quant_cli_ds41::read_real_expert_tensors_from_index",
                    format!("short read `{}`: {e}", shard_abs.display()),
                )
            })?;
            let content_sha256 = Digest::hash_raw(&raw);
            out.insert(
                proj.to_string(),
                PersistedRealTensorBlob {
                    wire_dtype: t.wire_dtype.clone(),
                    shape: t.shape.clone(),
                    bytes_hex: encode_hex_bytes(&raw),
                    content_sha256,
                },
            );
        }
    }
    Ok(out)
}

pub(crate) fn snapshot_key(rev_after: u64, donor_ref: &str) -> String {
    format!("rev{rev_after}:{donor_ref}")
}

pub(crate) fn collect_active_real_tensor_replacements(
    persisted: &PersistedDs41Workspace,
    target_rev: u64,
) -> BTreeMap<(usize, u32), BTreeMap<String, PersistedRealTensorBlob>> {
    let mut active: BTreeMap<(usize, u32), BTreeMap<String, PersistedRealTensorBlob>> =
        BTreeMap::new();
    for (idx, patch) in persisted
        .committed_patches
        .iter()
        .take(target_rev as usize)
        .enumerate()
    {
        let rev_after = (idx as u64) + 1;
        for op in &patch.operations {
            match op {
                Ds41EditOp::ReplaceExpert {
                    layer,
                    origin_id,
                    donor,
                    ..
                } => {
                    let rec = persisted
                        .revision_donor_snapshots
                        .get(&snapshot_key(rev_after, donor))
                        .or_else(|| persisted.registered_donors.get(donor));
                    if let Some(drec) = rec
                        && !drec.real_tensors.is_empty()
                    {
                        active.insert((*layer, *origin_id), drec.real_tensors.clone());
                    }
                }
                Ds41EditOp::ReplaceProjection {
                    layer,
                    origin_id,
                    projection,
                    donor,
                    ..
                } => {
                    let rec = persisted
                        .revision_donor_snapshots
                        .get(&snapshot_key(rev_after, donor))
                        .or_else(|| persisted.registered_donors.get(donor));
                    if let Some(drec) = rec
                        && !drec.real_tensors.is_empty()
                    {
                        let entry = active.entry((*layer, *origin_id)).or_default();
                        let proj_prefix = match projection {
                            EditProjectionRole::Gate => "w1.",
                            EditProjectionRole::Up => "w3.",
                            EditProjectionRole::Down => "w2.",
                        };
                        for (k, v) in &drec.real_tensors {
                            if k.starts_with(proj_prefix) {
                                entry.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
                Ds41EditOp::Prune {
                    layer, origin_ids, ..
                } => {
                    for &origin_id in origin_ids {
                        active.remove(&(*layer, origin_id));
                    }
                }
                _ => {}
            }
        }
    }
    active
}

pub(crate) fn load_donor_record_for_patch(
    ws_dir: &Path,
    persisted: &PersistedDs41Workspace,
    rev_after: u64,
    rel: &str,
) -> CoreResult<Option<PersistedDonorRecord>> {
    // Q04: Prefer immutable content-addressed donor snapshot bound at commit time!
    if let Some(snap) = persisted
        .revision_donor_snapshots
        .get(&snapshot_key(rev_after, rel))
    {
        return Ok(Some(snap.clone()));
    }
    if let Some(reg) = persisted.registered_donors.get(rel) {
        return Ok(Some(reg.clone()));
    }
    validate_safe_rel_path(rel)?;
    let candidate = ws_dir.join(rel);
    if candidate.is_file() {
        let raw = fs::read_to_string(&candidate)
            .map_err(|err| CoreError::IoError(format!("failed reading donor `{rel}`: {err}")))?;
        let mut rec: PersistedDonorRecord = serde_json::from_str(&raw).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_cli_ds41::load_donor_record_for_patch",
                format!("invalid donor JSON `{rel}`: {err}"),
            )
        })?;
        rec.donor_ref = rel.to_string();
        return Ok(Some(rec));
    }
    Ok(None)
}

pub(crate) fn register_referenced_donors_for_replay(
    ws_dir: &Path,
    persisted: &PersistedDs41Workspace,
    rev_after: u64,
    patch: &Ds41EditPatch,
    live: &mut tensvode_engine_builder::Ds41EditWorkspace,
) -> CoreResult<Vec<(String, PersistedDonorRecord)>> {
    let mut loaded = Vec::new();
    for op in &patch.operations {
        let donor_ref = match op {
            Ds41EditOp::ReplaceExpert { donor, .. }
            | Ds41EditOp::ReplaceProjection { donor, .. } => Some(donor.as_str()),
            _ => None,
        };
        if let Some(rel) = donor_ref
            && let Some(rec) = load_donor_record_for_patch(ws_dir, persisted, rev_after, rel)?
        {
            live.register_donor(rec.to_donor_payload()?);
            loaded.push((rel.to_string(), rec));
        }
    }
    Ok(loaded)
}

pub(crate) fn compare_workspaces_logical(
    left: &Path,
    right: &Path,
) -> CoreResult<LogicalDiffSummary> {
    let lp = load_persisted_workspace(left)?;
    let rp = load_persisted_workspace(right)?;
    let ll = replay_workspace_at_revision(left, &lp, None)?;
    let rl = replay_workspace_at_revision(right, &rp, None)?;

    let mut l_map = BTreeMap::new();
    let mut r_map = BTreeMap::new();
    for lid in 0..lp.num_backbone_layers {
        if let Some(layer) = ll.layer(lid) {
            for (&oid, exp) in &layer.experts {
                l_map.insert(format!("L{lid}.origin_{oid}"), exp.logical_content_digest());
            }
        }
    }
    for lid in 0..rp.num_backbone_layers {
        if let Some(layer) = rl.layer(lid) {
            for (&oid, exp) in &layer.experts {
                r_map.insert(format!("L{lid}.origin_{oid}"), exp.logical_content_digest());
            }
        }
    }

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified = Vec::new();
    for (k, rv) in &r_map {
        match l_map.get(k) {
            None => added.push(k.clone()),
            Some(lv) if lv != rv => modified.push(k.clone()),
            Some(_) => {}
        }
    }
    for k in l_map.keys() {
        if !r_map.contains_key(k) {
            removed.push(k.clone());
        }
    }

    let l_eng: BTreeMap<u32, (Digest, Digest)> = lp
        .engram_tables
        .iter()
        .map(|e| (e.layer_id, (e.weight_sha256, e.scale_sha256)))
        .collect();
    let r_eng: BTreeMap<u32, (Digest, Digest)> = rp
        .engram_tables
        .iter()
        .map(|e| (e.layer_id, (e.weight_sha256, e.scale_sha256)))
        .collect();
    let eng_layers: BTreeSet<u32> = l_eng.keys().chain(r_eng.keys()).copied().collect();
    let modified_engram: Vec<u32> = eng_layers
        .into_iter()
        .filter(|lid| l_eng.get(lid) != r_eng.get(lid))
        .collect();

    Ok(LogicalDiffSummary {
        logical_equal: added.is_empty()
            && removed.is_empty()
            && modified.is_empty()
            && modified_engram.is_empty(),
        added_logical_keys: added,
        removed_logical_keys: removed,
        modified_logical_keys: modified,
        modified_engram_layers: modified_engram,
    })
}

pub(crate) fn guard_non_overlapping_dir(out_dir: &Path, inputs: &[&Path]) -> CoreResult<()> {
    let mut guard = OutputAliasGuard::new();
    for inp in inputs {
        if inp.exists() {
            guard.add_input_path(inp)?;
            if let Ok(inp_canon) = fs::canonicalize(inp) {
                let out_check = if out_dir.exists() {
                    fs::canonicalize(out_dir).ok()
                } else {
                    out_dir
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .and_then(|p| fs::canonicalize(p).ok())
                        .map(|cp| cp.join(out_dir.file_name().unwrap_or_default()))
                };
                if let Some(oc) = out_check
                    && (oc == inp_canon || oc.starts_with(&inp_canon) || inp_canon.starts_with(&oc))
                {
                    return Err(CoreError::quant(
                        QuantErrorCode::SnapshotLeaseConflict,
                        "quant_cli_ds41::guard_non_overlapping_dir",
                        "output path overlaps or nests inside a read-only source path; refusing destructive write",
                    ));
                }
            }
        }
    }
    guard.guard_output_dir(out_dir, &[])?;
    if out_dir.exists() {
        let mut iter = fs::read_dir(out_dir).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "quant_cli_ds41::guard_non_overlapping_dir",
                format!("output directory exists and is unreadable: {err}"),
            )
        })?;
        if iter.next().is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "quant_cli_ds41::guard_non_overlapping_dir",
                "output directory already exists and is non-empty; refusing overwrite",
            ));
        }
    }
    Ok(())
}
