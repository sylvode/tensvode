//! Symlink-safe path confinement, `fsync`ed shard writers, independent reopen re-verifiers,
//! RAII staging/lock guards, and atomic non-overwriting directory publication (§7.2, Q18).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{CancelToken, Digest, StreamingDigest, checked_align_up};

use crate::container::{EngramShardSource, SegmentPayload, SegmentSource};
use crate::engram_pages::{
    ENGRAM_SCALE_ROW_BYTES, ENGRAM_WEIGHT_ROW_BYTES, stream_copy_and_verify_engram_tvp,
};
use crate::manifest::{EngramPageTableRef, ShardRecord, validate_safe_rel_path};
use crate::merkle::{
    EngramPageGeometry, MerkleTree4M, build_4m_merkle_tree, build_engram_paged_shard_interleaved,
    compute_merkle_root, engram_small_page_internal_hash, engram_small_page_leaf_hash,
};
use crate::qidx::SegmentRecord;

#[cfg(unix)]
#[allow(unsafe_code)]
mod posix_fs {
    use std::ffi::{CString, c_char, c_int};
    use std::fs::File;
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{FromRawFd, RawFd};
    use std::path::Path;
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_RDONLY: c_int = 0x0000;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_DIRECTORY: c_int = 0x0010_0000;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_CLOEXEC: c_int = 0x0100_0000;
    #[cfg(target_os = "macos")]
    const RENAME_EXCL: u32 = 0x0000_0004;

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "x86_64"
    ))]
    const O_RDONLY: c_int = 0x0000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "x86_64"
    ))]
    const O_NOFOLLOW: c_int = 0x0002_0000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "x86_64"
    ))]
    const O_DIRECTORY: c_int = 0x0001_0000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "x86_64"
    ))]
    const O_CLOEXEC: c_int = 0x0008_0000;

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    const O_RDONLY: c_int = 0x0000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    const O_NOFOLLOW: c_int = 0x0001_0000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    const O_DIRECTORY: c_int = 0x0000_4000;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    const O_CLOEXEC: c_int = 0x0008_0000;

    #[cfg(target_os = "linux")]
    const AT_FDCWD: c_int = -100;
    #[cfg(target_os = "linux")]
    const RENAME_NOREPLACE: u32 = 1;

    unsafe extern "C" {
        fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        fn openat(dirfd: c_int, path: *const c_char, oflag: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        #[cfg(target_os = "macos")]
        fn renamex_np(from: *const c_char, to: *const c_char, flags: u32) -> c_int;
        #[cfg(target_os = "linux")]
        fn renameat2(
            olddirfd: c_int,
            oldpath: *const c_char,
            newdirfd: c_int,
            newpath: *const c_char,
            flags: u32,
        ) -> c_int;
    }

    struct RawFdGuard(RawFd);

    impl Drop for RawFdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                // SAFETY: `self.0` is an exclusively owned open file descriptor.
                unsafe {
                    let _ = close(self.0);
                }
            }
        }
    }

    fn path_to_cstring(p: &Path, ctx: &'static str) -> CoreResult<CString> {
        CString::new(p.as_os_str().as_bytes()).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                ctx,
                "path contains interior NUL byte",
            )
        })
    }

    fn comp_to_cstring(comp: &str, ctx: &'static str) -> CoreResult<CString> {
        CString::new(comp.as_bytes()).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                ctx,
                "path component contains interior NUL byte",
            )
        })
    }

    /// Opens `rel` beneath `root` strictly via step-by-step `openat(..., O_NOFOLLOW | O_CLOEXEC)`
    /// without ever re-resolving a returned path string (eliminates symlink TOCTOU races, §7.2).
    pub(super) fn open_safe_file_at(root: &Path, rel: &str) -> CoreResult<File> {
        let root_c = path_to_cstring(root, "open_safe_file_under")?;
        // SAFETY: `root_c` is a valid NUL-terminated path; `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC`
        // atomically rejects symlinked or non-directory roots.
        let root_fd = unsafe {
            open(
                root_c.as_ptr(),
                O_RDONLY | O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC,
            )
        };
        if root_fd < 0 {
            let err = io::Error::last_os_error();
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "open_safe_file_under",
                format!("package root must be a real directory (symlinks are forbidden): {err}"),
            ));
        }
        let mut cur_dir = RawFdGuard(root_fd);
        let comps: Vec<&str> = rel.split('/').collect();
        for (idx, comp) in comps.iter().enumerate() {
            let comp_c = comp_to_cstring(comp, "open_safe_file_under")?;
            let is_last = idx + 1 == comps.len();
            let flags = if is_last {
                O_RDONLY | O_NOFOLLOW | O_CLOEXEC
            } else {
                O_RDONLY | O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC
            };
            // SAFETY: `cur_dir.0` is a valid directory fd and `comp_c` is NUL-terminated.
            let next_fd = unsafe { openat(cur_dir.0, comp_c.as_ptr(), flags) };
            if next_fd < 0 {
                let err = io::Error::last_os_error();
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "open_safe_file_under",
                    format!("symlink or path open failed at `{rel}`: {err}"),
                ));
            }
            if is_last {
                // SAFETY: `next_fd` is newly opened and exclusively owned by `File`.
                let file = unsafe { File::from_raw_fd(next_fd) };
                let meta = file.metadata().map_err(|err| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "open_safe_file_under",
                        format!("fstat failed for `{rel}`: {err}"),
                    )
                })?;
                if !meta.is_file() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "open_safe_file_under",
                        format!("package entry `{rel}` is not a regular file"),
                    ));
                }
                return Ok(file);
            }
            cur_dir = RawFdGuard(next_fd);
        }
        Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "open_safe_file_under",
            "empty relative path",
        ))
    }

    /// Kernel-atomic non-overwriting directory publication (`renamex_np(RENAME_EXCL)` on macOS,
    /// `renameat2(RENAME_NOREPLACE)` on Linux; zero check-then-rename TOCTOU and zero lock files).
    pub(super) fn rename_no_replace(src: &Path, dst: &Path) -> io::Result<()> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let (src_c, dst_c) = (
            CString::new(src.as_os_str().as_bytes())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in src path"))?,
            CString::new(dst.as_os_str().as_bytes())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in dst path"))?,
        );
        #[cfg(target_os = "macos")]
        let rc = {
            // SAFETY: Both pointers are valid NUL-terminated C strings.
            unsafe { renamex_np(src_c.as_ptr(), dst_c.as_ptr(), RENAME_EXCL) }
        };
        #[cfg(target_os = "linux")]
        let rc = {
            // SAFETY: Both pointers are valid NUL-terminated C strings.
            unsafe {
                renameat2(
                    AT_FDCWD,
                    src_c.as_ptr(),
                    AT_FDCWD,
                    dst_c.as_ptr(),
                    RENAME_NOREPLACE,
                )
            }
        };
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let rc = {
            if std::fs::symlink_metadata(dst).is_ok() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "destination already exists",
                ));
            }
            std::fs::rename(src, dst)?;
            0
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

/// Opens `rel` strictly inside `root` via fd-anchored `openat(..., O_NOFOLLOW | O_CLOEXEC)`,
/// preventing TOCTOU symlink escape races on every path component (§7.2, exit 58).
pub fn open_safe_file_under(root: &Path, rel: &str) -> CoreResult<File> {
    validate_safe_rel_path(rel)?;
    #[cfg(unix)]
    {
        posix_fs::open_safe_file_at(root, rel)
    }
    #[cfg(not(unix))]
    {
        let p = open_safe_path_under(root, rel)?;
        File::open(&p).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "open_safe_file_under",
                format!("failed opening `{rel}`: {err}"),
            )
        })
    }
}

/// Reads up to `max_bytes` from an `openat(O_NOFOLLOW)`-opened file under `root`.
pub(crate) fn read_safe_file_bounded(
    root: &Path,
    rel: &str,
    max_bytes: usize,
) -> CoreResult<Vec<u8>> {
    let file = open_safe_file_under(root, rel)?;
    let mut out = Vec::new();
    file.take(max_bytes as u64)
        .read_to_end(&mut out)
        .map_err(|err| CoreError::IoError(format!("failed reading `{rel}`: {err}")))?;
    Ok(out)
}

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

fn get_or_open_source_file<'a>(
    cache: &'a mut BTreeMap<PathBuf, File>,
    path: &Path,
) -> CoreResult<&'a mut File> {
    if !cache.contains_key(path) {
        if cache.len() >= 16 {
            cache.clear();
        }
        let f = File::open(path).map_err(|err| {
            CoreError::IoError(format!(
                "failed opening source file `{}`: {err}",
                path.display()
            ))
        })?;
        cache.insert(path.to_path_buf(), f);
    }
    cache.get_mut(path).ok_or_else(|| {
        CoreError::IoError(format!(
            "source file cache lookup failed for `{}`",
            path.display()
        ))
    })
}

fn hash_file_slice_streaming(
    src: &mut File,
    offset: u64,
    byte_len: u64,
    buf: &mut [u8],
) -> CoreResult<Digest> {
    src.seek(SeekFrom::Start(offset))
        .map_err(|err| CoreError::IoError(format!("source seek failed: {err}")))?;
    let mut hasher = StreamingDigest::new();
    let mut remaining = byte_len;
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        src.read_exact(&mut buf[..want]).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "write_aligned_shard",
                format!("short read hashing source slice: {err}"),
            )
        })?;
        hasher.update(&buf[..want]);
        remaining -= want as u64;
    }
    Ok(hasher.finalize())
}

fn copy_and_hash_file_slice(
    src: &mut File,
    offset: u64,
    byte_len: u64,
    dst: &mut File,
    buf: &mut [u8],
) -> CoreResult<Digest> {
    src.seek(SeekFrom::Start(offset))
        .map_err(|err| CoreError::IoError(format!("source seek failed: {err}")))?;
    let mut hasher = StreamingDigest::new();
    let mut remaining = byte_len;
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        src.read_exact(&mut buf[..want]).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "write_aligned_shard",
                format!("short read streaming source slice: {err}"),
            )
        })?;
        dst.write_all(&buf[..want])
            .map_err(|err| CoreError::IoError(format!("shard payload write failed: {err}")))?;
        hasher.update(&buf[..want]);
        remaining -= want as u64;
    }
    Ok(hasher.finalize())
}

pub(crate) fn write_aligned_shard(
    path: &Path,
    shard_id: u64,
    alignment: u64,
    segments: Vec<SegmentSource>,
    deduplicate: bool,
    cancel: Option<&CancelToken>,
) -> CoreResult<(u64, Vec<SegmentRecord>)> {
    let mut file = File::create(path)
        .map_err(|err| CoreError::IoError(format!("failed creating shard file: {err}")))?;
    let mut offset: u64 = 0;
    let mut records = Vec::with_capacity(segments.len());
    let mut dedup_map: BTreeMap<(Digest, u64), (u64, u64)> = BTreeMap::new();
    let mut src_cache: BTreeMap<PathBuf, File> = BTreeMap::new();
    let mut stream_buf = vec![0_u8; 64 * 1024];

    for seg in segments {
        check_cancel(cancel, "package.seal.v1")?;

        let (payload_len, content_sha256, aligned_len) = match seg.payload {
            SegmentPayload::InMemory(bytes) => {
                let payload_len = bytes.len() as u64;
                let content_sha256 = Digest::hash_raw(&bytes);
                if deduplicate
                    && let Some(&(prev_off, prev_aligned)) =
                        dedup_map.get(&(content_sha256, payload_len))
                {
                    records.push(SegmentRecord {
                        param_key_id: seg.key.param_key_id,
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
                file.write_all(&bytes).map_err(|err| {
                    CoreError::IoError(format!("shard payload write failed: {err}"))
                })?;
                (payload_len, content_sha256, aligned_len)
            }
            SegmentPayload::Lazy { producer, .. } => {
                let bytes = producer()?;
                let payload_len = bytes.len() as u64;
                let content_sha256 = Digest::hash_raw(&bytes);
                if deduplicate
                    && let Some(&(prev_off, prev_aligned)) =
                        dedup_map.get(&(content_sha256, payload_len))
                {
                    records.push(SegmentRecord {
                        param_key_id: seg.key.param_key_id,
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
                file.write_all(&bytes).map_err(|err| {
                    CoreError::IoError(format!("shard payload write failed: {err}"))
                })?;
                (payload_len, content_sha256, aligned_len)
            }
            SegmentPayload::FileSlice {
                path: src_path,
                offset: src_off,
                byte_len,
            } => {
                let src = get_or_open_source_file(&mut src_cache, &src_path)?;
                if deduplicate {
                    let pre_sha =
                        hash_file_slice_streaming(src, src_off, byte_len, &mut stream_buf)?;
                    if let Some(&(prev_off, prev_aligned)) = dedup_map.get(&(pre_sha, byte_len)) {
                        records.push(SegmentRecord {
                            param_key_id: seg.key.param_key_id,
                            variant_id: seg.key.variant_id,
                            role: seg.key.role,
                            stage: seg.key.stage,
                            part: seg.key.part,
                            shard_id,
                            offset_bytes: prev_off,
                            payload_bytes: byte_len,
                            aligned_bytes: prev_aligned,
                            content_sha256: pre_sha,
                        });
                        continue;
                    }
                }
                let aligned_len = if byte_len == 0 {
                    alignment
                } else {
                    checked_align_up(byte_len, alignment)?
                };
                let content_sha256 =
                    copy_and_hash_file_slice(src, src_off, byte_len, &mut file, &mut stream_buf)?;
                (byte_len, content_sha256, aligned_len)
            }
        };

        let pad_len = (aligned_len - payload_len) as usize;
        if pad_len > 0 {
            let zeros = vec![0_u8; pad_len];
            file.write_all(&zeros)
                .map_err(|err| CoreError::IoError(format!("shard pad write failed: {err}")))?;
        }
        if deduplicate && content_sha256 != Digest::zero() {
            dedup_map.insert((content_sha256, payload_len), (offset, aligned_len));
        }
        records.push(SegmentRecord {
            param_key_id: seg.key.param_key_id,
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
    src: &EngramShardSource,
    cancel: Option<&CancelToken>,
) -> CoreResult<(ShardRecord, EngramPageTableRef)> {
    let layer_id = src.layer_id();
    let page_bytes = src.page_bytes();
    let rel_path = format!("tables/engram_l{layer_id}.tvp");
    let abs_path = stage_root.join(&rel_path);
    let build_out = {
        let mut out_f = File::create(&abs_path).map_err(|err| {
            CoreError::IoError(format!("failed creating Engram shard `{rel_path}`: {err}"))
        })?;
        let out = match src {
            EngramShardSource::InMemory(tbl) => {
                let expected_w = tbl
                    .row_count
                    .checked_mul(ENGRAM_WEIGHT_ROW_BYTES)
                    .ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::BlockGeometry,
                            "package.seal.v1",
                            "Engram weight byte count overflow",
                        )
                    })?;
                let expected_s = tbl
                    .row_count
                    .checked_mul(ENGRAM_SCALE_ROW_BYTES)
                    .ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::BlockGeometry,
                            "package.seal.v1",
                            "Engram scale byte count overflow",
                        )
                    })?;
                if tbl.weight_bytes.len() as u64 != expected_w
                    || tbl.scale_bytes.len() as u64 != expected_s
                {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "package.seal.v1",
                        format!(
                            "Engram layer {layer_id} buffer mismatch: weights={} (exp {expected_w}), scales={} (exp {expected_s})",
                            tbl.weight_bytes.len(),
                            tbl.scale_bytes.len()
                        ),
                    ));
                }
                let mut w_cur = Cursor::new(&tbl.weight_bytes);
                let mut s_cur = Cursor::new(&tbl.scale_bytes);
                build_engram_paged_shard_interleaved(
                    &mut w_cur,
                    &mut s_cur,
                    tbl.row_count,
                    shard_id,
                    layer_id,
                    page_bytes,
                    &mut out_f,
                )?
            }
            EngramShardSource::DualFile {
                row_count,
                weight_path,
                weight_offset,
                scale_path,
                scale_offset,
                ..
            } => {
                let expected_w =
                    row_count
                        .checked_mul(ENGRAM_WEIGHT_ROW_BYTES)
                        .ok_or_else(|| {
                            CoreError::quant(
                                QuantErrorCode::BlockGeometry,
                                "package.seal.v1",
                                "Engram weight byte count overflow",
                            )
                        })?;
                let expected_s =
                    row_count
                        .checked_mul(ENGRAM_SCALE_ROW_BYTES)
                        .ok_or_else(|| {
                            CoreError::quant(
                                QuantErrorCode::BlockGeometry,
                                "package.seal.v1",
                                "Engram scale byte count overflow",
                            )
                        })?;
                let mut wf = File::open(weight_path).map_err(|err| {
                    CoreError::IoError(format!("failed opening Engram weight file: {err}"))
                })?;
                let mut sf = File::open(scale_path).map_err(|err| {
                    CoreError::IoError(format!("failed opening Engram scale file: {err}"))
                })?;
                let w_end = weight_offset.checked_add(expected_w).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "package.seal.v1",
                        "Engram weight offset overflow",
                    )
                })?;
                let s_end = scale_offset.checked_add(expected_s).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "package.seal.v1",
                        "Engram scale offset overflow",
                    )
                })?;
                let w_file_len = wf
                    .metadata()
                    .map_err(|err| CoreError::IoError(format!("weight metadata failed: {err}")))?
                    .len();
                let s_file_len = sf
                    .metadata()
                    .map_err(|err| CoreError::IoError(format!("scale metadata failed: {err}")))?
                    .len();
                if w_end > w_file_len || s_end > s_file_len {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "package.seal.v1",
                        format!(
                            "Engram DualFile span out of bounds (w_end={w_end}/{w_file_len}, s_end={s_end}/{s_file_len})"
                        ),
                    ));
                }
                wf.seek(SeekFrom::Start(*weight_offset))
                    .map_err(|err| CoreError::IoError(format!("weight seek failed: {err}")))?;
                sf.seek(SeekFrom::Start(*scale_offset))
                    .map_err(|err| CoreError::IoError(format!("scale seek failed: {err}")))?;
                let mut w_limited = BufReader::with_capacity(4 * 1024 * 1024, wf.take(expected_w));
                let mut s_limited = BufReader::with_capacity(1024 * 1024, sf.take(expected_s));
                let mut out_buf = BufWriter::with_capacity(4 * 1024 * 1024, &mut out_f);
                let out = build_engram_paged_shard_interleaved(
                    &mut w_limited,
                    &mut s_limited,
                    *row_count,
                    shard_id,
                    layer_id,
                    page_bytes,
                    &mut out_buf,
                )?;
                out_buf
                    .flush()
                    .map_err(|err| CoreError::IoError(format!("Engram flush failed: {err}")))?;
                out
            }
            EngramShardSource::PagedTvpFile {
                row_count,
                source_package_dir,
                source_rel_path,
                source_shard_id,
                expected_small_page_root,
                ..
            } => {
                let mut src_f = open_safe_file_under(source_package_dir, source_rel_path)?;
                stream_copy_and_verify_engram_tvp(
                    &mut src_f,
                    *source_shard_id,
                    *expected_small_page_root,
                    shard_id,
                    layer_id,
                    *row_count,
                    page_bytes,
                    &mut out_f,
                )?
            }
        };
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
        layer_id,
        build_out.geometry,
        build_out.small_page_tree.root(),
    )?;

    write_file_fsync(
        &stage_root.join(format!("integrity/shard_{shard_id:04}.mrkl")),
        &reopened_4m.to_mrkl_bytes(),
    )?;
    write_file_fsync(
        &stage_root.join(format!("integrity/engram_l{layer_id}.pmrk")),
        &build_out.small_page_tree.to_pmrk_bytes(),
    )?;

    let shard_rec = ShardRecord {
        shard_id,
        relative_path: rel_path.clone(),
        byte_len: build_out.geometry.total_shard_bytes,
        merkle_root_4m: reopened_4m.root(),
        alignment: page_bytes,
    };
    Ok((shard_rec, build_out.page_table_ref(rel_path)))
}

pub(crate) fn reopen_and_verify_shard_4m_file(
    file: &mut File,
    shard_id: u64,
    expected_len: u64,
    cancel: Option<&CancelToken>,
) -> CoreResult<MerkleTree4M> {
    let tree = build_4m_merkle_tree(shard_id, file, cancel)?;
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

pub(crate) fn reopen_and_verify_shard_4m(
    path: &Path,
    shard_id: u64,
    expected_len: u64,
    cancel: Option<&CancelToken>,
) -> CoreResult<MerkleTree4M> {
    let mut reopen = File::open(path)
        .map_err(|err| CoreError::IoError(format!("failed reopening shard for verify: {err}")))?;
    reopen_and_verify_shard_4m_file(&mut reopen, shard_id, expected_len, cancel)
}

pub(crate) fn reopen_and_verify_engram_small_pages_file(
    file: &mut File,
    shard_id: u64,
    layer_id: u32,
    geometry: EngramPageGeometry,
    expected_root: Digest,
) -> CoreResult<()> {
    let page_len = geometry.page_bytes as usize;
    let row_len = geometry.row_bytes as usize;
    let mut buf = vec![0_u8; page_len];
    let mut leaves = Vec::with_capacity(geometry.page_count as usize);

    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    for page_idx in 0..geometry.page_count {
        reader.read_exact(&mut buf).map_err(|err| {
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
    let root = compute_merkle_root(&leaves, engram_small_page_internal_hash);
    if root != expected_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "reopen_and_verify_engram_small_pages",
            format!("reopened Engram small_page_root {root} != expected {expected_root}"),
        ));
    }
    Ok(())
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
    reopen_and_verify_engram_small_pages_file(
        &mut file,
        shard_id,
        layer_id,
        geometry,
        expected_root,
    )
}

/// Publishes `stage_root` to `out_dir` atomically without ever overwriting an existing destination.
///
/// Uses platform atomic no-replace syscalls (`renamex_np(RENAME_EXCL)` on macOS,
/// `renameat2(RENAME_NOREPLACE)` on Linux) per §7.2 — zero check-then-rename TOCTOU and zero
/// stale lock files — failing closed with [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64).
pub(crate) fn publish_directory_exclusive(
    stage_root: &Path,
    out_dir: &Path,
    _parent_dir: &Path,
    _dest_name: &str,
) -> CoreResult<()> {
    #[cfg(unix)]
    let res = posix_fs::rename_no_replace(stage_root, out_dir);
    #[cfg(not(unix))]
    let res = if fs::symlink_metadata(out_dir).is_ok() {
        Err(std::io::Error::new(
            ErrorKind::AlreadyExists,
            "destination package directory already exists",
        ))
    } else {
        fs::rename(stage_root, out_dir)
    };
    res.map_err(|err| match err.kind() {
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

pub(crate) fn sync_directory(dir: &Path) -> CoreResult<()> {
    let d = File::open(dir)
        .map_err(|err| CoreError::IoError(format!("failed opening directory for fsync: {err}")))?;
    d.sync_all()
        .map_err(|err| CoreError::IoError(format!("directory fsync failed: {err}")))?;
    Ok(())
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
