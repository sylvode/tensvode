//! Symlink-safe path confinement, `fsync`ed shard writers, independent reopen re-verifiers,
//! RAII staging/lock guards, and atomic non-overwriting directory publication (§7.2, Q18).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{CancelToken, Digest, checked_align_up};

use crate::container::{EngramShardInput, SegmentInput};
use crate::manifest::{EngramPageTableRef, ShardRecord, validate_safe_rel_path};
use crate::merkle::{
    EngramPageGeometry, EngramSmallPageTree, MerkleTree4M, build_4m_merkle_tree,
    build_engram_paged_shard_interleaved, engram_small_page_leaf_hash,
};
use crate::qidx::SegmentRecord;

/// Resolves `rel` strictly inside `root`, rejecting traversal, host paths, and symlinks
/// along every path component (`QuantErrorCode::ClosureIncomplete`, exit 58).
pub fn open_safe_path_under(root: &Path, rel: &str) -> CoreResult<PathBuf> {
    validate_safe_rel_path(rel)?;
    let root_meta = fs::symlink_metadata(root).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "open_safe_path_under",
            format!("package root unavailable: {err}"),
        )
    })?;
    if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "open_safe_path_under",
            "package root must be a real directory (symlinks are forbidden)",
        ));
    }

    let mut cur = root.to_path_buf();
    for comp in rel.split('/') {
        cur.push(comp);
        let meta = fs::symlink_metadata(&cur).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "open_safe_path_under",
                format!("required package entry `{rel}` missing or unreadable: {err}"),
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "open_safe_path_under",
                format!("symlink escape rejected at `{rel}`"),
            ));
        }
    }
    Ok(cur)
}

pub(crate) fn write_aligned_shard(
    path: &Path,
    shard_id: u64,
    alignment: u64,
    segments: &[SegmentInput],
    deduplicate: bool,
    cancel: Option<&CancelToken>,
) -> CoreResult<(u64, Vec<SegmentRecord>)> {
    let mut file = File::create(path)
        .map_err(|err| CoreError::IoError(format!("failed creating shard file: {err}")))?;
    let mut offset: u64 = 0;
    let mut records = Vec::with_capacity(segments.len());
    let mut dedup_map: BTreeMap<(Digest, u64), (u64, u64)> = BTreeMap::new();

    for seg in segments {
        check_cancel(cancel, "package.seal.v1")?;
        let payload_len = seg.payload.len() as u64;
        let content_sha256 = Digest::hash_raw(&seg.payload);

        if deduplicate
            && let Some(&(prev_off, prev_aligned)) = dedup_map.get(&(content_sha256, payload_len))
        {
            records.push(SegmentRecord {
                param_key_id: seg.key.param_key_id.clone(),
                variant_id: seg.key.variant_id,
                role: seg.key.role,
                stage: seg.key.stage,
                part: seg.key.part,
                shard_id,
                offset_bytes: prev_off,
                payload_bytes: payload_len,
                aligned_bytes: prev_aligned,
                content_sha256,
            });
            continue;
        }

        let aligned_len = if payload_len == 0 {
            alignment
        } else {
            checked_align_up(payload_len, alignment)?
        };
        let pad_len = (aligned_len - payload_len) as usize;
        file.write_all(&seg.payload)
            .map_err(|err| CoreError::IoError(format!("shard payload write failed: {err}")))?;
        if pad_len > 0 {
            let zeros = vec![0_u8; pad_len];
            file.write_all(&zeros)
                .map_err(|err| CoreError::IoError(format!("shard pad write failed: {err}")))?;
        }
        if deduplicate && content_sha256 != Digest::zero() {
            dedup_map.insert((content_sha256, payload_len), (offset, aligned_len));
        }
        records.push(SegmentRecord {
            param_key_id: seg.key.param_key_id.clone(),
            variant_id: seg.key.variant_id,
            role: seg.key.role,
            stage: seg.key.stage,
            part: seg.key.part,
            shard_id,
            offset_bytes: offset,
            payload_bytes: payload_len,
            aligned_bytes: aligned_len,
            content_sha256,
        });
        offset = offset.checked_add(aligned_len).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "write_aligned_shard",
                "shard offset u64 overflow",
            )
        })?;
    }

    file.sync_all()
        .map_err(|err| CoreError::IoError(format!("shard fsync failed: {err}")))?;
    Ok((offset, records))
}

pub(crate) fn write_and_verify_engram_shard(
    stage_root: &Path,
    shard_id: u64,
    tbl: &EngramShardInput,
    cancel: Option<&CancelToken>,
) -> CoreResult<(ShardRecord, EngramPageTableRef)> {
    let rel_path = format!("tables/engram_l{}.tvp", tbl.layer_id);
    let abs_path = stage_root.join(&rel_path);
    let mut w_cur = Cursor::new(&tbl.weight_bytes);
    let mut s_cur = Cursor::new(&tbl.scale_bytes);
    let build_out = {
        let mut out_f = File::create(&abs_path).map_err(|err| {
            CoreError::IoError(format!("failed creating Engram shard `{rel_path}`: {err}"))
        })?;
        let out = build_engram_paged_shard_interleaved(
            &mut w_cur,
            &mut s_cur,
            tbl.row_count,
            shard_id,
            tbl.layer_id,
            tbl.page_bytes,
            &mut out_f,
        )?;
        out_f
            .sync_all()
            .map_err(|err| CoreError::IoError(format!("fsync failed for `{rel_path}`: {err}")))?;
        out
    };

    let reopened_4m = reopen_and_verify_shard_4m(
        &abs_path,
        shard_id,
        build_out.geometry.total_shard_bytes,
        cancel,
    )?;
    if reopened_4m.root() != build_out.shard_tree_4m.root() {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "package.seal.v1",
            "reopened Engram shard 4 MiB Merkle root mismatch",
        ));
    }
    reopen_and_verify_engram_small_pages(
        &abs_path,
        shard_id,
        tbl.layer_id,
        build_out.geometry,
        build_out.small_page_tree.root(),
    )?;

    write_file_fsync(
        &stage_root.join(format!("integrity/shard_{shard_id:04}.mrkl")),
        &reopened_4m.to_mrkl_bytes(),
    )?;
    write_file_fsync(
        &stage_root.join(format!("integrity/engram_l{}.pmrk", tbl.layer_id)),
        &build_out.small_page_tree.to_pmrk_bytes(),
    )?;

    let shard_rec = ShardRecord {
        shard_id,
        relative_path: rel_path.clone(),
        byte_len: build_out.geometry.total_shard_bytes,
        merkle_root_4m: reopened_4m.root(),
        alignment: tbl.page_bytes,
    };
    Ok((shard_rec, build_out.page_table_ref(rel_path)))
}

pub(crate) fn reopen_and_verify_shard_4m(
    path: &Path,
    shard_id: u64,
    expected_len: u64,
    cancel: Option<&CancelToken>,
) -> CoreResult<MerkleTree4M> {
    let mut reopen = File::open(path)
        .map_err(|err| CoreError::IoError(format!("failed reopening shard for verify: {err}")))?;
    let tree = build_4m_merkle_tree(shard_id, &mut reopen, cancel)?;
    if tree.byte_len() != expected_len {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "reopen_and_verify_shard_4m",
            format!(
                "reopened shard {shard_id} length {} != expected {expected_len}",
                tree.byte_len()
            ),
        ));
    }
    Ok(tree)
}

pub(crate) fn reopen_and_verify_engram_small_pages(
    path: &Path,
    shard_id: u64,
    layer_id: u32,
    geometry: EngramPageGeometry,
    expected_root: Digest,
) -> CoreResult<()> {
    let mut file = File::open(path)
        .map_err(|err| CoreError::IoError(format!("failed reopening Engram shard: {err}")))?;
    let page_len = geometry.page_bytes as usize;
    let row_len = geometry.row_bytes as usize;
    let mut buf = vec![0_u8; page_len];
    let mut leaves = Vec::with_capacity(geometry.page_count as usize);

    for page_idx in 0..geometry.page_count {
        file.read_exact(&mut buf).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "reopen_and_verify_engram_small_pages",
                format!("short read on Engram page {page_idx}: {err}"),
            )
        })?;
        let valid_rows = geometry.valid_rows_in_page(page_idx)?;
        if buf[(valid_rows as usize) * row_len..]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "reopen_and_verify_engram_small_pages",
                format!("non-zero tail padding on Engram page {page_idx}"),
            ));
        }
        leaves.push(engram_small_page_leaf_hash(
            shard_id,
            u64::from(layer_id),
            page_idx,
            valid_rows,
            &buf,
        ));
    }
    let tree = EngramSmallPageTree::from_leaves(shard_id, layer_id, geometry, leaves)?;
    if tree.root() != expected_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "reopen_and_verify_engram_small_pages",
            format!(
                "reopened Engram small_page_root {} != expected {expected_root}",
                tree.root()
            ),
        ));
    }
    Ok(())
}

/// Publishes `stage_root` to `out_dir` atomically without ever overwriting an existing destination.
///
/// Uses an `O_CREAT | O_EXCL` sibling publish lock (`create_new(true)`) + existence verification
/// + atomic `rename`, failing closed with [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64).
pub(crate) fn publish_directory_exclusive(
    stage_root: &Path,
    out_dir: &Path,
    parent_dir: &Path,
    dest_name: &str,
) -> CoreResult<()> {
    let lock_path = parent_dir.join(format!(".tvqpack-publish-{dest_name}.lock"));
    let _lock = LockFileGuard::acquire(lock_path)?;

    if fs::symlink_metadata(out_dir).is_ok() {
        return Err(CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "package.seal.v1",
            "destination package directory already exists; refusing overwrite",
        ));
    }

    fs::rename(stage_root, out_dir).map_err(|err| match err.kind() {
        ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty | ErrorKind::NotADirectory => {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "package.seal.v1",
                format!("atomic non-overwriting publish collision: {err}"),
            )
        }
        _ => CoreError::IoError(format!("atomic directory publish rename failed: {err}")),
    })
}

pub(crate) fn write_file_fsync(path: &Path, data: &[u8]) -> CoreResult<()> {
    let mut file = File::create(path)
        .map_err(|err| CoreError::IoError(format!("failed creating file: {err}")))?;
    file.write_all(data)
        .map_err(|err| CoreError::IoError(format!("failed writing file: {err}")))?;
    file.sync_all()
        .map_err(|err| CoreError::IoError(format!("failed fsyncing file: {err}")))?;
    Ok(())
}

pub(crate) fn read_bounded_file(path: &Path, max_bytes: usize) -> CoreResult<Vec<u8>> {
    let file = File::open(path)
        .map_err(|err| CoreError::IoError(format!("failed opening file: {err}")))?;
    let mut out = Vec::new();
    file.take(max_bytes as u64)
        .read_to_end(&mut out)
        .map_err(|err| CoreError::IoError(format!("failed reading bounded file: {err}")))?;
    Ok(out)
}

pub(crate) fn sync_directory(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

pub(crate) fn check_cancel(cancel: Option<&CancelToken>, context: &'static str) -> CoreResult<()> {
    if let Some(tok) = cancel {
        tok.check(context)?;
    }
    Ok(())
}

pub(crate) struct StagingDirGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingDirGuard {
    pub(crate) fn create(path: PathBuf) -> CoreResult<Self> {
        fs::create_dir(&path)
            .map_err(|err| CoreError::IoError(format!("failed creating staging dir: {err}")))?;
        Ok(Self { path, armed: true })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

struct LockFileGuard {
    path: PathBuf,
}

impl LockFileGuard {
    fn acquire(path: PathBuf) -> CoreResult<Self> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|err| match err.kind() {
                ErrorKind::AlreadyExists => CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "package.seal.v1",
                    "concurrent publish lock conflict on destination package",
                ),
                _ => CoreError::IoError(format!("failed acquiring publish lock: {err}")),
            })?;
        Ok(Self { path })
    }
}

impl Drop for LockFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
