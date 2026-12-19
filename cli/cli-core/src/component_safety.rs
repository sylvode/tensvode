//! File-identity overlap guards, atomic staging/publish with non-empty dir protection, real
//! source license extraction, strict parent-to-selection binding, and per-(family, format)
//! capability matrix (`TV-01`, `TV-05`, `TV-20`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::SupportedModelFamily;
use tensvode_model_ir::{canonical_doc_sha256, sha256_hex};

use crate::component_gguf_rewrite::{
    ComponentInverseMode, ParsedGgufShard, discover_gguf_shards, parse_gguf_shard_header,
    parse_moe_expert_tensor_layer, read_gguf_kv_str, read_gguf_kv_usize,
};

static STAGE_NONCE: AtomicU64 = AtomicU64::new(1);

/// Unix `(dev, ino)` file identity used to detect hardlink and symlink aliases (`TV-01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FileIdentity {
    dev: u64,
    ino: u64,
}

#[cfg(unix)]
fn file_identity(path: &Path) -> Option<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(path).ok().map(|m| FileIdentity {
        dev: m.dev(),
        ino: m.ino(),
    })
}

#[cfg(not(unix))]
fn file_identity(_path: &Path) -> Option<FileIdentity> {
    None
}

#[cfg(unix)]
fn symlink_file_identity(path: &Path) -> Option<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    fs::symlink_metadata(path).ok().map(|m| FileIdentity {
        dev: m.dev(),
        ino: m.ino(),
    })
}

#[cfg(not(unix))]
fn symlink_file_identity(_path: &Path) -> Option<FileIdentity> {
    None
}

/// Resolves a path by canonicalizing its deepest existing ancestor and appending any remaining
/// normalized tail components, catching relative traversal (`..`) and directory symlinks (`TV-01`).
pub(crate) fn resolve_path_preserving_tail(path: &Path) -> CoreResult<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| CoreError::IoError(format!("cwd: {e}")))?
            .join(path)
    };
    if abs.exists() {
        return fs::canonicalize(&abs)
            .map_err(|e| CoreError::IoError(format!("canonicalize {}: {e}", abs.display())));
    }
    // Walk ancestors until we find an existing directory/path, while collecting trailing parts.
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = abs.as_path();
    loop {
        if cursor.exists() {
            let mut base = fs::canonicalize(cursor).map_err(|e| {
                CoreError::IoError(format!("canonicalize {}: {e}", cursor.display()))
            })?;
            for part in tail.into_iter().rev() {
                base.push(part);
            }
            return Ok(base);
        }
        let Some(name) = cursor.file_name() else {
            return Ok(normalize_lexical(&abs));
        };
        if name == ".." {
            // Normalize lexical `..` before descending so `a/nonexistent/..` resolves to `a`.
            let lex = normalize_lexical(&abs);
            if lex != abs {
                return resolve_path_preserving_tail(&lex);
            }
        }
        tail.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            return Ok(normalize_lexical(&abs));
        };
        cursor = parent;
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Shared canonical-path and Unix `(dev, ino)` file-identity alias guard (`TV-01`).
///
/// Protects every registered input file and input directory (including discovered sibling GGUF
/// shards and files inside input directories) against same-path overwrites, symlink aliases,
/// hardlink aliases, and writing outputs inside any input directory.
#[derive(Clone, Debug, Default)]
pub(crate) struct OutputAliasGuard {
    pub(crate) protected_dirs_canon: BTreeSet<PathBuf>,
    pub(crate) protected_dir_ids: BTreeSet<FileIdentity>,
    pub(crate) protected_files_canon: BTreeSet<PathBuf>,
    pub(crate) protected_file_ids: BTreeSet<FileIdentity>,
}

impl OutputAliasGuard {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Registers an input file or directory path for protection. Silently skips non-existent
    /// virtual identifiers (e.g. `"tier0"`) when absent on disk.
    pub(crate) fn add_input_path(&mut self, input: &Path) -> CoreResult<()> {
        if input.as_os_str().is_empty() {
            return Ok(());
        }
        let Ok(lmeta) = fs::symlink_metadata(input) else {
            return Ok(());
        };
        if let Some(lid) = symlink_file_identity(input) {
            if lmeta.file_type().is_dir() {
                self.protected_dir_ids.insert(lid);
            } else {
                self.protected_file_ids.insert(lid);
            }
        }
        let canon = match fs::canonicalize(input) {
            Ok(c) => c,
            Err(_) => {
                // Dangling symlink or unreadable target: still protect resolved path.
                let resolved = resolve_path_preserving_tail(input)?;
                self.protected_files_canon.insert(resolved);
                return Ok(());
            }
        };
        if canon.is_dir() {
            self.protected_dirs_canon.insert(canon.clone());
            if let Some(did) = file_identity(&canon) {
                self.protected_dir_ids.insert(did);
            }
            self.collect_dir_contents(&canon, 0);
        } else {
            self.protected_files_canon.insert(canon.clone());
            if let Some(fid) = file_identity(&canon) {
                self.protected_file_ids.insert(fid);
            }
            // If this file is a split GGUF shard, protect all discovered sibling shards too.
            if let Ok(shards) = discover_gguf_shards(input) {
                for sp in shards {
                    if let Ok(sc) = fs::canonicalize(&sp) {
                        self.protected_files_canon.insert(sc);
                    }
                    if let Some(fid) = file_identity(&sp) {
                        self.protected_file_ids.insert(fid);
                    }
                }
            }
        }
        Ok(())
    }

    fn collect_dir_contents(&mut self, dir: &Path, depth: usize) {
        if depth > 4 {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            let ep = ent.path();
            let Ok(lmeta) = fs::symlink_metadata(&ep) else {
                continue;
            };
            if let Some(lid) = symlink_file_identity(&ep) {
                if lmeta.file_type().is_dir() {
                    self.protected_dir_ids.insert(lid);
                } else {
                    self.protected_file_ids.insert(lid);
                }
            }
            if let Some(fid) = file_identity(&ep) {
                if ep.is_dir() {
                    self.protected_dir_ids.insert(fid);
                } else {
                    self.protected_file_ids.insert(fid);
                }
            }
            if let Ok(ec) = fs::canonicalize(&ep) {
                if ec.is_dir() {
                    self.protected_dirs_canon.insert(ec.clone());
                    if !lmeta.file_type().is_symlink() {
                        self.collect_dir_contents(&ec, depth + 1);
                    }
                } else {
                    self.protected_files_canon.insert(ec);
                }
            }
        }
    }

    /// Rejects any output file path that matches, symlinks, hardlinks, or resolves inside any
    /// protected input file or directory BEFORE opening or creating any file (`TV-01`).
    pub(crate) fn guard_output_file(&self, out_file: &Path) -> CoreResult<()> {
        if out_file.as_os_str().is_empty() {
            return Err(CoreError::Config("output file path cannot be empty"));
        }
        if let Ok(lmeta) = fs::symlink_metadata(out_file) {
            if lmeta.file_type().is_dir() {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_OVERLAP_REJECTED: output file path points to an existing directory",
                ));
            }
            if let Some(fid) = file_identity(out_file) {
                if self.protected_file_ids.contains(&fid) || self.protected_dir_ids.contains(&fid) {
                    return Err(CoreError::ArtifactVerify(
                        "OUTPUT_OVERLAP_REJECTED: output file aliases an input file or directory via same path, symlink, or hardlink",
                    ));
                }
            }
            if let Some(lid) = symlink_file_identity(out_file) {
                if self.protected_file_ids.contains(&lid) || self.protected_dir_ids.contains(&lid) {
                    return Err(CoreError::ArtifactVerify(
                        "OUTPUT_OVERLAP_REJECTED: output file inode aliases a protected input",
                    ));
                }
            }
            if lmeta.file_type().is_symlink() {
                if let Ok(target) = fs::read_link(out_file) {
                    let target_path = if target.is_absolute() {
                        target
                    } else {
                        out_file
                            .parent()
                            .unwrap_or_else(|| Path::new("."))
                            .join(target)
                    };
                    if let Ok(tc) = resolve_path_preserving_tail(&target_path) {
                        if self.path_hits_protected(&tc) {
                            return Err(CoreError::ArtifactVerify(
                                "OUTPUT_OVERLAP_REJECTED: output symlink points to a protected input",
                            ));
                        }
                    }
                }
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_OVERLAP_REJECTED: refusing to write output over an existing symlink",
                ));
            }
        }

        let out_canon = resolve_path_preserving_tail(out_file)?;
        if self.path_hits_protected(&out_canon) {
            return Err(CoreError::ArtifactVerify(
                "OUTPUT_OVERLAP_REJECTED: output file overlaps or resides inside a protected input path",
            ));
        }
        if let Some(parent) = out_canon.parent() {
            if let Some(pid) = file_identity(parent) {
                if self.protected_dir_ids.contains(&pid) {
                    return Err(CoreError::ArtifactVerify(
                        "OUTPUT_OVERLAP_REJECTED: output file parent directory aliases an input directory",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Rejects any output directory that overlaps, nests, symlinks, hardlinks any protected input,
    /// OR already exists and is non-empty (`OUTPUT_DIR_NOT_EMPTY`, `TV-01`).
    pub(crate) fn guard_output_dir(
        &self,
        out_dir: &Path,
        planned_filenames: &[String],
    ) -> CoreResult<()> {
        if out_dir.as_os_str().is_empty() {
            return Err(CoreError::Config("output directory path cannot be empty"));
        }

        // Check symlink_metadata on out_dir itself first.
        if let Ok(lmeta) = fs::symlink_metadata(out_dir) {
            if lmeta.file_type().is_file() {
                return Err(CoreError::Config(
                    "OUTPUT_OVERLAP_REJECTED: output path points to an existing regular file",
                ));
            }
            if let Some(oid) = file_identity(out_dir) {
                if self.protected_dir_ids.contains(&oid) || self.protected_file_ids.contains(&oid) {
                    return Err(CoreError::ArtifactVerify(
                        "OUTPUT_OVERLAP_REJECTED: output directory aliases input model directory or shard",
                    ));
                }
            }
            if lmeta.file_type().is_symlink() {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_OVERLAP_REJECTED: output directory path is a symlink",
                ));
            }
        }

        let out_canon = resolve_path_preserving_tail(out_dir)?;
        for pdir in &self.protected_dirs_canon {
            if out_canon == *pdir || pdir.starts_with(&out_canon) || out_canon.starts_with(pdir) {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_OVERLAP_REJECTED: output directory overlaps or nests input model directory",
                ));
            }
        }
        for pfile in &self.protected_files_canon {
            if out_canon == *pfile || pfile.starts_with(&out_canon) {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_OVERLAP_REJECTED: output directory overlaps or contains an input file",
                ));
            }
        }

        // Check every planned output file path (resolving symlinks and checking (dev, ino)).
        for fname in planned_filenames {
            if fname.contains("..") || fname.contains('/') || fname.contains('\\') {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_OVERLAP_REJECTED: unsafe planned output filename",
                ));
            }
            let target_file = out_dir.join(fname);
            if fs::symlink_metadata(&target_file).is_ok() {
                if let Some(fid) = file_identity(&target_file) {
                    if self.protected_file_ids.contains(&fid)
                        || self.protected_dir_ids.contains(&fid)
                    {
                        return Err(CoreError::ArtifactVerify(
                            "OUTPUT_OVERLAP_REJECTED: planned output file hardlinks or aliases an input shard",
                        ));
                    }
                }
                if let Ok(fc) = fs::canonicalize(&target_file) {
                    if self.path_hits_protected(&fc) {
                        return Err(CoreError::ArtifactVerify(
                            "OUTPUT_OVERLAP_REJECTED: planned output file resolves inside input model directory",
                        ));
                    }
                }
            }
        }

        // If out_dir already exists as a directory, first scan entries for aliases (so overlap
        // errors report OUTPUT_OVERLAP_REJECTED), then reject any non-empty target directory!
        if out_dir.is_dir() {
            let mut has_any_entry = false;
            for ent in fs::read_dir(out_dir)
                .map_err(|e| CoreError::IoError(format!("readdir {}: {e}", out_dir.display())))?
            {
                let ep = ent.map_err(|e| CoreError::IoError(e.to_string()))?.path();
                has_any_entry = true;
                if let Some(fid) = file_identity(&ep) {
                    if self.protected_file_ids.contains(&fid)
                        || self.protected_dir_ids.contains(&fid)
                    {
                        return Err(CoreError::ArtifactVerify(
                            "OUTPUT_OVERLAP_REJECTED: existing file in target directory aliases an input shard via hardlink or symlink",
                        ));
                    }
                }
                if let Ok(ec) = fs::canonicalize(&ep) {
                    if self.path_hits_protected(&ec) {
                        return Err(CoreError::ArtifactVerify(
                            "OUTPUT_OVERLAP_REJECTED: existing entry in target directory resolves into input model directory",
                        ));
                    }
                }
            }
            if has_any_entry {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_DIR_NOT_EMPTY: refusing to overwrite existing non-empty target directory",
                ));
            }
        }

        Ok(())
    }

    fn path_hits_protected(&self, canon: &Path) -> bool {
        if self.protected_files_canon.contains(canon) || self.protected_dirs_canon.contains(canon) {
            return true;
        }
        for pdir in &self.protected_dirs_canon {
            if canon.starts_with(pdir) {
                return true;
            }
        }
        false
    }
}

/// Complete canonical path + `(dev, ino)` inventory of an input artifact (`TV-01`).
#[derive(Clone, Debug)]
pub(crate) struct InputArtifactIdentity {
    guard: OutputAliasGuard,
}

impl InputArtifactIdentity {
    pub(crate) fn collect(input: &Path) -> CoreResult<Self> {
        let _ = fs::canonicalize(input).map_err(|e| {
            CoreError::IoError(format!("canonicalize input {}: {e}", input.display()))
        })?;
        let mut guard = OutputAliasGuard::new();
        guard.add_input_path(input)?;
        Ok(Self { guard })
    }

    pub(crate) fn add_input_path(&mut self, extra: &Path) -> CoreResult<()> {
        self.guard.add_input_path(extra)
    }

    /// Rejects ANY output directory or planned output file that overlaps, symlinks, hardlinks
    /// any input model directory or input artifact file, or is non-empty (`TV-01`).
    pub(crate) fn guard_output_dir(
        &self,
        out_dir: &Path,
        planned_filenames: &[String],
    ) -> CoreResult<()> {
        self.guard.guard_output_dir(out_dir, planned_filenames)
    }
}

/// RAII sibling staging directory guard that guarantees complete cleanup on ANY error
/// and atomic publish (with backup+rollback preservation of existing target) on success (`TV-01`).
pub(crate) struct StagedDirGuard {
    stage_dir: PathBuf,
    committed: bool,
}

impl StagedDirGuard {
    pub(crate) fn create_sibling(target_dir: &Path) -> CoreResult<Self> {
        let abs_target = if target_dir.is_absolute() {
            target_dir.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|e| CoreError::IoError(format!("cwd: {e}")))?
                .join(target_dir)
        };
        let parent = abs_target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or(CoreError::Config("target output directory has no parent"))?;
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::IoError(format!("mkdir parent {}: {e}", parent.display())))?;
        let pid = std::process::id();
        let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
        let stage_dir = parent.join(format!(".tv_stage_{pid}_{nonce}"));
        fs::create_dir(&stage_dir)
            .map_err(|e| CoreError::IoError(format!("mkdir stage {}: {e}", stage_dir.display())))?;
        Ok(Self {
            stage_dir,
            committed: false,
        })
    }

    #[must_use]
    pub(crate) fn path(&self) -> &Path {
        &self.stage_dir
    }

    /// Atomically publishes the verified staging directory to `target_dir` (`TV-01`).
    ///
    /// Strictly refuses existing symlinks, regular files, and ANY existing non-empty directory
    /// (`OUTPUT_DIR_NOT_EMPTY`) so unrelated user files are NEVER wiped or replaced.
    /// Publishes only into a non-existent or strictly empty target directory via direct atomic
    /// `rename`.
    pub(crate) fn publish_atomic(mut self, target_dir: &Path) -> CoreResult<()> {
        let abs_target = if target_dir.is_absolute() {
            target_dir.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|e| CoreError::IoError(format!("cwd: {e}")))?
                .join(target_dir)
        };
        if let Ok(lmeta) = fs::symlink_metadata(&abs_target) {
            if lmeta.file_type().is_symlink() || !lmeta.file_type().is_dir() {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_OVERLAP_REJECTED: refusing to clobber symlink or file at output target",
                ));
            }
            let mut entries = fs::read_dir(&abs_target).map_err(|e| {
                CoreError::IoError(format!("readdir {}: {e}", abs_target.display()))
            })?;
            if entries.next().is_some() {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_DIR_NOT_EMPTY: refusing to overwrite existing non-empty target directory",
                ));
            }
        }

        fs::rename(&self.stage_dir, &abs_target).map_err(|e| {
            if e.kind() == std::io::ErrorKind::DirectoryNotEmpty
                || e.kind() == std::io::ErrorKind::AlreadyExists
            {
                CoreError::ArtifactVerify(
                    "OUTPUT_DIR_NOT_EMPTY: target directory became non-empty before atomic publish",
                )
            } else {
                CoreError::IoError(format!(
                    "atomic publish rename {} -> {}: {e}",
                    self.stage_dir.display(),
                    abs_target.display()
                ))
            }
        })?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedDirGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_dir_all(&self.stage_dir);
        }
    }
}

/// Atomically writes `bytes` to `path` via a unique sibling temp file (`create_new(true)`),
/// `sync_all()`, and atomic `rename` (`TV-01`).
///
/// Never opens `path` directly with `File::create`, and refuses existing symlinks or directories
/// so no symlink or hardlink alias can ever be overwritten in place.
pub(crate) fn write_bytes_synced(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    use std::io::Write;
    if path.as_os_str().is_empty() {
        return Err(CoreError::Config("output file path cannot be empty"));
    }
    if let Ok(lmeta) = fs::symlink_metadata(path) {
        if lmeta.file_type().is_dir() {
            return Err(CoreError::ArtifactVerify(
                "OUTPUT_OVERLAP_REJECTED: refusing to write file over existing directory",
            ));
        }
        if lmeta.file_type().is_symlink() {
            return Err(CoreError::ArtifactVerify(
                "OUTPUT_OVERLAP_REJECTED: refusing to write file over existing symlink",
            ));
        }
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if parent != Path::new(".") {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
    }

    let pid = std::process::id();
    let mut created: Option<(PathBuf, File)> = None;
    for _ in 0..64 {
        let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".tv_tmp_{pid}_{nonce}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => {
                created = Some((tmp_path, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(CoreError::IoError(format!(
                    "create temp {}: {e}",
                    tmp_path.display()
                )));
            }
        }
    }
    let (tmp_path, mut f) = created.ok_or_else(|| {
        CoreError::IoError(format!(
            "failed to allocate unique temp file in {}",
            parent.display()
        ))
    })?;

    let write_res = (|| -> CoreResult<()> {
        f.write_all(bytes)
            .map_err(|e| CoreError::IoError(format!("write {}: {e}", tmp_path.display())))?;
        f.sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync {}: {e}", tmp_path.display())))?;
        Ok(())
    })();
    drop(f);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CoreError::IoError(format!(
            "atomic rename {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        )));
    }
    if let Ok(dir_file) = File::open(parent) {
        let _ = dir_file.sync_all();
    }
    Ok(())
}

/// Real license metadata extracted strictly from source artifact metadata / LICENSE files (`TV-05`).
/// Never fabricates `"Apache-2.0"` or permission-granted flags when absent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SourceLicenseInfo {
    pub(crate) license_id: String,
    pub(crate) license_verified: bool,
    pub(crate) allow_training: bool,
    pub(crate) allow_redistribution: bool,
}

impl SourceLicenseInfo {
    fn unknown() -> Self {
        Self {
            license_id: "unknown".to_string(),
            license_verified: false,
            allow_training: false,
            allow_redistribution: false,
        }
    }

    fn from_verified_label(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unknown") {
            return Self::unknown();
        }
        let lower = trimmed.to_ascii_lowercase();
        let permissive = matches!(
            lower.as_str(),
            "apache-2.0"
                | "apache 2.0"
                | "mit"
                | "bsd-2-clause"
                | "bsd-3-clause"
                | "isc"
                | "cc0-1.0"
                | "cc-by-4.0"
        );
        Self {
            license_id: trimmed.to_string(),
            license_verified: true,
            allow_training: permissive,
            allow_redistribution: permissive,
        }
    }
}

/// Extracts real source license metadata from GGUF `general.license`, SafeTensors `config.json` /
/// `__metadata__`, or sibling `LICENSE` file; returns `"unknown"` (`license_verified: false`)
/// if none is declared (`TV-05`).
pub(crate) fn extract_real_source_license(input: &Path) -> SourceLicenseInfo {
    // 1. GGUF metadata `general.license` / `general.license.name`.
    if let Ok(shards) = discover_gguf_shards(input) {
        for sp in &shards {
            if let Ok(parsed) = parse_gguf_shard_header(sp) {
                for key in ["general.license", "general.license.name"] {
                    if let Some(val) = read_gguf_kv_str(&parsed.kvs, key) {
                        if !val.trim().is_empty() {
                            return SourceLicenseInfo::from_verified_label(&val);
                        }
                    }
                }
            }
        }
    }

    let model_dir = if input.is_dir() {
        input.to_path_buf()
    } else {
        input.parent().map(Path::to_path_buf).unwrap_or_default()
    };

    // 2. HuggingFace `config.json` `"license"` field.
    let cfg_path = model_dir.join("config.json");
    if cfg_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&cfg_path) {
            if let Ok(doc) = parse_json_doc(&raw) {
                if let Some(lic) = doc.get("license").and_then(DocValue::as_str) {
                    if !lic.trim().is_empty() {
                        return SourceLicenseInfo::from_verified_label(lic);
                    }
                }
            }
        }
    }

    // 3. SafeTensors header `__metadata__.license`.
    if let Ok(rd) = fs::read_dir(&model_dir) {
        let mut st_files: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        st_files.sort();
        for sf in st_files {
            if let Some(lic) = read_safetensors_metadata_license(&sf) {
                return SourceLicenseInfo::from_verified_label(&lic);
            }
        }
    }

    // 4. Sibling LICENSE file.
    for candidate in ["LICENSE", "LICENSE.txt", "LICENSE.md"] {
        let lp = model_dir.join(candidate);
        if lp.is_file() {
            if let Ok(raw) = fs::read_to_string(&lp) {
                let detected = detect_license_text(&raw);
                if let Some(label) = detected {
                    return SourceLicenseInfo::from_verified_label(&label);
                }
            }
        }
    }

    SourceLicenseInfo::unknown()
}

fn read_safetensors_metadata_license(path: &Path) -> Option<String> {
    use std::io::Read;
    let mut f = File::open(path).ok()?;
    let mut len_buf = [0_u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let hdr_len = usize::try_from(u64::from_le_bytes(len_buf)).ok()?;
    if hdr_len == 0 || hdr_len > 16 * 1024 * 1024 {
        return None;
    }
    let mut hdr = vec![0_u8; hdr_len];
    f.read_exact(&mut hdr).ok()?;
    let hdr_str = std::str::from_utf8(&hdr).ok()?;
    let doc = parse_json_doc(hdr_str).ok()?;
    doc.get("__metadata__")
        .and_then(|m| m.get("license"))
        .and_then(DocValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn detect_license_text(raw: &str) -> Option<String> {
    let head: String = raw.chars().take(1024).collect();
    let lower = head.to_ascii_lowercase();
    if lower.contains("apache license") && lower.contains("version 2.0") {
        return Some("Apache-2.0".to_string());
    }
    if lower.contains("mit license")
        || lower.contains("permission is hereby granted, free of charge")
    {
        return Some("MIT".to_string());
    }
    if lower.contains("bsd 3-clause") {
        return Some("BSD-3-Clause".to_string());
    }
    if lower.contains("bsd 2-clause") {
        return Some("BSD-2-Clause".to_string());
    }
    raw.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|l| l.chars().take(64).collect())
}

/// Strictly validated MoE expert selection bound to a specific parent GGUF (`TV-05`).
#[derive(Clone, Debug)]
pub(crate) struct ValidatedParentSelection {
    pub(crate) parent_digest: String,
    pub(crate) architecture: String,
    pub(crate) orig_expert_count: usize,
    pub(crate) expert_used_count: usize,
    pub(crate) target_experts: usize,
    pub(crate) protected: Vec<usize>,
    pub(crate) layer_maps: BTreeMap<usize, Vec<usize>>,
    pub(crate) old_to_new_maps: BTreeMap<usize, BTreeMap<usize, usize>>,
    pub(crate) layer_protected: BTreeMap<usize, Vec<usize>>,
    pub(crate) selection_sha256: String,
}

impl ValidatedParentSelection {
    /// Canonical JSON representation of every routed layer's explicit selection bijection.
    #[must_use]
    pub(crate) fn layer_selection_doc(&self) -> DocValue {
        let mut out = BTreeMap::new();
        for (&layer, new_to_old) in &self.layer_maps {
            let mut old_to_new_arr = vec![-1_i64; self.orig_expert_count];
            if let Some(inv) = self.old_to_new_maps.get(&layer) {
                for (&old_id, &new_id) in inv {
                    if old_id < old_to_new_arr.len() {
                        old_to_new_arr[old_id] = new_id as i64;
                    }
                }
            }
            let prot = self
                .layer_protected
                .get(&layer)
                .cloned()
                .unwrap_or_default();
            let mut lm = BTreeMap::new();
            lm.insert(
                "new_to_old".to_string(),
                DocValue::Array(
                    new_to_old
                        .iter()
                        .map(|&id| DocValue::Int(id as i64))
                        .collect(),
                ),
            );
            lm.insert(
                "old_to_new".to_string(),
                DocValue::Array(old_to_new_arr.iter().map(|&v| DocValue::Int(v)).collect()),
            );
            lm.insert(
                "protected".to_string(),
                DocValue::Array(prot.iter().map(|&id| DocValue::Int(id as i64)).collect()),
            );
            out.insert(layer.to_string(), DocValue::Table(lm));
        }
        DocValue::Table(out)
    }

    /// Computes a unique deterministic cut digest binding parent SHA-256, graph digest, EVERY main
    /// + MTP layer's `new_to_old` & `old_to_new`, `protected`, `selection_sha256`, and real license.
    #[must_use]
    pub(crate) fn compute_cut_digest(
        &self,
        parent_graph_digest: &str,
        license: &SourceLicenseInfo,
        inverse_mode_label: &str,
    ) -> String {
        let mut m = BTreeMap::new();
        m.insert(
            "allow_redistribution".to_string(),
            DocValue::Bool(license.allow_redistribution),
        );
        m.insert(
            "allow_training".to_string(),
            DocValue::Bool(license.allow_training),
        );
        m.insert(
            "architecture".to_string(),
            DocValue::Str(self.architecture.clone()),
        );
        m.insert(
            "e_original".to_string(),
            DocValue::Int(self.orig_expert_count as i64),
        );
        m.insert(
            "inverse_mode".to_string(),
            DocValue::Str(inverse_mode_label.to_string()),
        );
        m.insert(
            "k".to_string(),
            DocValue::Int(self.expert_used_count as i64),
        );
        m.insert("layers".to_string(), self.layer_selection_doc());
        m.insert(
            "license".to_string(),
            DocValue::Str(license.license_id.clone()),
        );
        m.insert(
            "license_verified".to_string(),
            DocValue::Bool(license.license_verified),
        );
        m.insert(
            "parent_artifact_sha256".to_string(),
            DocValue::Str(self.parent_digest.clone()),
        );
        m.insert(
            "parent_graph_digest".to_string(),
            DocValue::Str(parent_graph_digest.to_string()),
        );
        m.insert(
            "protected".to_string(),
            DocValue::Array(
                self.protected
                    .iter()
                    .map(|&id| DocValue::Int(id as i64))
                    .collect(),
            ),
        );
        m.insert(
            "selection_sha256".to_string(),
            DocValue::Str(self.selection_sha256.clone()),
        );
        m.insert(
            "target_experts".to_string(),
            DocValue::Int(self.target_experts as i64),
        );
        canonical_doc_sha256(&DocValue::Table(m))
    }
}

/// Strictly enforces verified `observed_stateful_forward` provenance & `production_eligible=true`
/// for production `select` / `extract` / `materialize` (`TV-20`).
///
/// Legacy profiles/selections missing `provenance` or `production_eligible` default to read-only
/// (`production_eligible = false`) and are explicitly rejected.
pub(crate) fn require_production_observed_provenance(
    doc: &DocValue,
    artifact_label: &str,
) -> CoreResult<()> {
    let synthetic = doc.get("synthetic").and_then(DocValue::as_bool);
    let provenance = doc.get("provenance").and_then(DocValue::as_str);
    let status = doc.get("status").and_then(DocValue::as_str);
    let production_eligible = doc
        .get("production_eligible")
        .and_then(DocValue::as_bool)
        .unwrap_or(false);

    if synthetic == Some(true)
        || provenance == Some("synthetic_demo")
        || status == Some("synthetic_unverified")
    {
        return Err(CoreError::ArtifactVerify(if artifact_label == "profile" {
            "SYNTHETIC_PROFILE_REJECTED: synthetic_demo profile cannot be used for production expert selection"
        } else {
            "SYNTHETIC_SELECTION_REJECTED: synthetic_demo selection cannot be extracted or materialized"
        }));
    }
    if provenance != Some("observed_stateful_forward")
        || !production_eligible
        || synthetic != Some(false)
    {
        return Err(CoreError::ArtifactVerify(if artifact_label == "profile" {
            "LEGACY_PROFILE_READ_ONLY: profile missing verified observed_stateful_forward provenance or production_eligible=true (defaults to read-only); re-profile parent model before production select"
        } else {
            "LEGACY_SELECTION_READ_ONLY: selection missing verified observed_stateful_forward provenance or production_eligible=true (defaults to read-only); re-select from verified profile"
        }));
    }
    Ok(())
}

/// Discovers the sorted list of all routed MoE layer indices from parent GGUF headers (`TV-20`).
pub(crate) fn discover_routed_moe_layers(input: &Path) -> CoreResult<Vec<usize>> {
    let src_paths = discover_gguf_shards(input)?;
    let mut layers = BTreeSet::new();
    for sp in &src_paths {
        let parsed = parse_gguf_shard_header(sp)?;
        for t in &parsed.tensors {
            if let Some((layer, _)) = parse_moe_expert_tensor_layer(&t.name) {
                layers.insert(layer);
            }
        }
    }
    if layers.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "parent GGUF contains zero routed MoE layers",
        ));
    }
    Ok(layers.into_iter().collect())
}

/// Parses an `expected_routed_layers` JSON array, enforcing non-empty unique layer indices (`TV-20`).
pub(crate) fn parse_expected_routed_layers_array(val: &DocValue) -> CoreResult<Vec<usize>> {
    let arr = val.as_array().ok_or(CoreError::ArtifactVerify(
        "EXPECTED_ROUTED_LAYERS_INVALID: expected_routed_layers must be an integer array",
    ))?;
    if arr.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "EXPECTED_ROUTED_LAYERS_INVALID: expected_routed_layers cannot be empty",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = BTreeSet::new();
    for item in arr {
        let l = item.as_usize().ok_or(CoreError::ArtifactVerify(
            "EXPECTED_ROUTED_LAYERS_INVALID: non-integer layer index in expected_routed_layers",
        ))?;
        if !seen.insert(l) {
            return Err(CoreError::ArtifactVerify(
                "EXPECTED_ROUTED_LAYERS_INVALID: duplicate layer index in expected_routed_layers",
            ));
        }
        out.push(l);
    }
    out.sort_unstable();
    Ok(out)
}

/// Validates a selection document strictly against the actual parent GGUF shards BEFORE any
/// extract or materialize writes occur (`TV-05`, `TV-20`).
pub(crate) fn validate_selection_against_parent_gguf(
    input: &Path,
    actual_parent_digest: &str,
    sel_doc: &DocValue,
) -> CoreResult<ValidatedParentSelection> {
    // Reject any synthetic, legacy, or unverified selection immediately (`TV-20`).
    require_production_observed_provenance(sel_doc, "selection")?;

    // 1. Verify parent digest binding (`parent_digest` / `parent_sha256`).
    let sel_parent_digest = sel_doc
        .get("parent_digest")
        .and_then(DocValue::as_str)
        .map(str::trim);
    let sel_parent_sha = sel_doc
        .get("parent_sha256")
        .and_then(DocValue::as_str)
        .map(str::trim);
    let declared_parent = match (sel_parent_digest, sel_parent_sha) {
        (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() => {
            if !a.eq_ignore_ascii_case(b) {
                return Err(CoreError::ArtifactVerify(
                    "PARENT_DIGEST_MISMATCH: selection parent_digest and parent_sha256 disagree",
                ));
            }
            a
        }
        (Some(a), _) if !a.is_empty() => a,
        (_, Some(b)) if !b.is_empty() => b,
        _ => {
            return Err(CoreError::ArtifactVerify(
                "PARENT_DIGEST_MISSING: selection must bind explicit parent_digest matching input parent",
            ));
        }
    };
    if declared_parent.len() != 64
        || !declared_parent.bytes().all(|b| b.is_ascii_hexdigit())
        || !declared_parent.eq_ignore_ascii_case(actual_parent_digest)
    {
        return Err(CoreError::ArtifactVerify(
            "PARENT_DIGEST_MISMATCH: selection parent_digest does not match input model SHA-256",
        ));
    }

    // 2. Inspect actual parent GGUF headers to discover architecture, E, k, and EVERY routed MoE layer.
    let src_paths = discover_gguf_shards(input)?;
    let mut parsed_shards: Vec<ParsedGgufShard> = Vec::with_capacity(src_paths.len());
    for sp in &src_paths {
        parsed_shards.push(parse_gguf_shard_header(sp)?);
    }
    let mut architecture: Option<String> = None;
    for s in &parsed_shards {
        if let Some(arch) = read_gguf_kv_str(&s.kvs, "general.architecture") {
            if !arch.is_empty() {
                architecture = Some(arch);
                break;
            }
        }
    }
    let architecture = architecture.ok_or(CoreError::ArtifactCorrupted(
        "parent GGUF missing general.architecture",
    ))?;
    let expert_count_key = format!("{architecture}.expert_count");
    let expert_used_key = format!("{architecture}.expert_used_count");

    let mut orig_expert_count: Option<usize> = None;
    let mut expert_used_count: Option<usize> = None;
    for s in &parsed_shards {
        if orig_expert_count.is_none() {
            orig_expert_count = read_gguf_kv_usize(&s.kvs, &expert_count_key);
        }
        if expert_used_count.is_none() {
            expert_used_count = read_gguf_kv_usize(&s.kvs, &expert_used_key);
        }
    }
    let orig_expert_count =
        orig_expert_count
            .filter(|&e| e > 0)
            .ok_or(CoreError::ArtifactCorrupted(
                "parent GGUF missing positive expert_count",
            ))?;
    let expert_used_count =
        expert_used_count
            .filter(|&k| k > 0)
            .ok_or(CoreError::ArtifactCorrupted(
                "parent GGUF missing positive expert_used_count",
            ))?;

    let mut discovered_moe_layers = BTreeSet::new();
    for s in &parsed_shards {
        for t in &s.tensors {
            if let Some((layer, _suffix)) = parse_moe_expert_tensor_layer(&t.name) {
                discovered_moe_layers.insert(layer);
            }
        }
    }
    if discovered_moe_layers.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "parent GGUF contains zero routed MoE layers",
        ));
    }

    // 3. Validate global target_experts, e_original, k, protected.
    let target_experts = sel_doc
        .get("target_experts")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::Config("selection missing target_experts"))?;
    if target_experts == 0
        || target_experts < expert_used_count
        || target_experts > orig_expert_count
    {
        return Err(CoreError::InvalidLayout(
            "MAP_NOT_BIJECTIVE: target_experts must satisfy expert_used_count <= target_experts <= orig_expert_count",
        ));
    }
    if let Some(sel_e_orig) = sel_doc.get("e_original").and_then(DocValue::as_usize) {
        if sel_e_orig != orig_expert_count {
            return Err(CoreError::ArtifactVerify(
                "PARENT_EXPERT_COUNT_MISMATCH: selection e_original does not match parent GGUF expert_count",
            ));
        }
    }
    if let Some(sel_k) = sel_doc.get("k").and_then(DocValue::as_usize) {
        if sel_k != expert_used_count || sel_k > target_experts {
            return Err(CoreError::InvalidLayout(
                "EXPERT_USED_COUNT_MISMATCH: selection k does not match parent expert_used_count or exceeds target_experts",
            ));
        }
    }

    let has_top_protected = sel_doc.get("protected").is_some();
    let top_protected =
        parse_unique_expert_ids(sel_doc.get("protected"), orig_expert_count, "protected")?;
    let top_protected_set: BTreeSet<usize> = top_protected.iter().copied().collect();

    // 4. Validate EVERY routed MoE layer (main + MTP) is covered with NO missing or extra layers.
    let expected_vec: Vec<usize> = discovered_moe_layers.iter().copied().collect();
    let declared_expected_val =
        sel_doc
            .get("expected_routed_layers")
            .ok_or(CoreError::ArtifactVerify(
                "EXPECTED_ROUTED_LAYERS_MISSING: selection must declare expected_routed_layers matching parent GGUF",
            ))?;
    let declared_expected = parse_expected_routed_layers_array(declared_expected_val)?;
    if declared_expected != expected_vec {
        return Err(CoreError::InvalidLayout(
            "SELECTION_LAYER_MISMATCH: selection expected_routed_layers disagrees with parent GGUF routed layers",
        ));
    }
    let layers_tbl = sel_doc
        .get("layers")
        .and_then(DocValue::as_table)
        .ok_or(CoreError::Config("selection missing `layers` table"))?;
    let mut declared_layers = BTreeSet::new();
    for lk in layers_tbl.keys() {
        let layer_idx = lk
            .parse::<usize>()
            .map_err(|_| CoreError::Config("invalid non-integer layer key in selection"))?;
        if !declared_layers.insert(layer_idx) {
            return Err(CoreError::InvalidLayout(
                "SELECTION_LAYER_DUPLICATE: duplicate routed layer key in selection",
            ));
        }
    }
    for &req_layer in &discovered_moe_layers {
        if !declared_layers.contains(&req_layer) {
            return Err(CoreError::InvalidLayout(
                "SELECTION_LAYER_MISSING: routed MoE layer present in parent GGUF is missing from selection",
            ));
        }
    }
    for &decl_layer in &declared_layers {
        if !discovered_moe_layers.contains(&decl_layer) {
            return Err(CoreError::InvalidLayout(
                "SELECTION_LAYER_UNKNOWN: selection contains layer index not present as a routed MoE layer in parent GGUF",
            ));
        }
    }

    // 5. Validate per-layer `new_to_old`, exact bijective `old_to_new`, and `protected` consistency.
    let mut layer_maps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut old_to_new_maps: BTreeMap<usize, BTreeMap<usize, usize>> = BTreeMap::new();
    let mut layer_protected: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for &layer_idx in &discovered_moe_layers {
        let lv = layers_tbl
            .get(&layer_idx.to_string())
            .ok_or(CoreError::InvalidLayout("missing layer entry in selection"))?;
        let arr = lv
            .get("new_to_old")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::Config("selection layer missing new_to_old"))?;
        if arr.len() != target_experts {
            return Err(CoreError::InvalidLayout(
                "MAP_NOT_BIJECTIVE: new_to_old length != target_experts",
            ));
        }
        let mut new_to_old = Vec::with_capacity(arr.len());
        let mut expected_inv = BTreeMap::new();
        for (new_idx, item) in arr.iter().enumerate() {
            let old_id = item
                .as_usize()
                .ok_or(CoreError::Config("invalid expert id in new_to_old"))?;
            if old_id >= orig_expert_count {
                return Err(CoreError::InvalidLayout(
                    "MAP_NOT_BIJECTIVE: new_to_old expert ID exceeds parent expert_count",
                ));
            }
            if expected_inv.insert(old_id, new_idx).is_some() {
                return Err(CoreError::InvalidLayout(
                    "MAP_NOT_BIJECTIVE: duplicate expert ID in new_to_old",
                ));
            }
            new_to_old.push(old_id);
        }

        // Strict gate/up/down projection synchronization guard (`DIY03`, exit code 55).
        for proj_key in [
            "gate_experts",
            "up_experts",
            "down_experts",
            "gate_up_experts",
        ] {
            if let Some(proj_val) = lv.get(proj_key) {
                let proj_arr = proj_val.as_array().ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ProjectionDesync,
                        "component_safety.validate_selection",
                        format!("layer {layer_idx} `{proj_key}` must be an expert ID array"),
                    )
                })?;
                let mut proj_ids = Vec::with_capacity(proj_arr.len());
                for item in proj_arr {
                    let eid = item.as_usize().ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ProjectionDesync,
                            "component_safety.validate_selection",
                            format!("layer {layer_idx} `{proj_key}` contains invalid expert ID"),
                        )
                    })?;
                    proj_ids.push(eid);
                }
                if proj_ids != new_to_old {
                    return Err(CoreError::quant(
                        QuantErrorCode::ProjectionDesync,
                        "component_safety.validate_selection",
                        format!(
                            "layer {layer_idx} `{proj_key}` channel sequence disagrees with `new_to_old` (gate/up/down projection desync)"
                        ),
                    ));
                }
            }
        }

        // Strict verification of explicit `old_to_new` inverse bijection!
        let old_to_new_val = lv.get("old_to_new").ok_or(CoreError::InvalidLayout(
            "MAP_NOT_BIJECTIVE: selection layer missing explicit old_to_new inverse mapping",
        ))?;
        verify_old_to_new_bijection(old_to_new_val, &expected_inv, orig_expert_count)?;

        // Strict verification of `protected` set consistency!
        let layer_prot_opt = lv.get("protected");
        let layer_prot =
            parse_unique_expert_ids(layer_prot_opt, orig_expert_count, "layer.protected")?;
        let layer_prot_set: BTreeSet<usize> = layer_prot.iter().copied().collect();
        if has_top_protected && layer_prot_opt.is_some() && layer_prot_set != top_protected_set {
            return Err(CoreError::InvalidLayout(
                "PROTECTED_SET_MISMATCH: per-layer protected set disagrees with top-level protected set",
            ));
        }
        let effective_prot: Vec<usize> = if layer_prot_opt.is_some() {
            layer_prot
        } else {
            top_protected.clone()
        };
        for &pid in &effective_prot {
            if !expected_inv.contains_key(&pid) {
                return Err(CoreError::InvalidLayout(
                    "PROTECTED_EXPERT_PRUNED: protected expert ID is missing from layer new_to_old",
                ));
            }
        }

        layer_maps.insert(layer_idx, new_to_old);
        old_to_new_maps.insert(layer_idx, expected_inv);
        layer_protected.insert(layer_idx, effective_prot);
    }

    let mut validated = ValidatedParentSelection {
        parent_digest: actual_parent_digest.to_ascii_lowercase(),
        architecture,
        orig_expert_count,
        expert_used_count,
        target_experts,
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
    Ok(validated)
}

pub(crate) fn parse_unique_expert_ids(
    val: Option<&DocValue>,
    orig_expert_count: usize,
    _field: &str,
) -> CoreResult<Vec<usize>> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    let arr = v.as_array().ok_or(CoreError::Config(
        "protected field must be an array of expert IDs",
    ))?;
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = BTreeSet::new();
    for item in arr {
        let id = item
            .as_usize()
            .ok_or(CoreError::InvalidLayout("invalid protected expert ID"))?;
        if id >= orig_expert_count || !seen.insert(id) {
            return Err(CoreError::InvalidLayout(
                "PROTECTED_SET_INVALID: duplicate or out-of-range protected expert ID",
            ));
        }
        out.push(id);
    }
    Ok(out)
}

pub(crate) fn verify_old_to_new_bijection(
    val: &DocValue,
    expected_inv: &BTreeMap<usize, usize>,
    orig_expert_count: usize,
) -> CoreResult<()> {
    if let Some(arr) = val.as_array() {
        if arr.len() != orig_expert_count {
            return Err(CoreError::InvalidLayout(
                "MAP_NOT_BIJECTIVE: old_to_new array length != orig_expert_count",
            ));
        }
        for (old_id, item) in arr.iter().enumerate() {
            let observed = item.as_i64().ok_or(CoreError::InvalidLayout(
                "MAP_NOT_BIJECTIVE: non-integer old_to_new entry",
            ))?;
            let expected = expected_inv
                .get(&old_id)
                .map_or(-1_i64, |&new_id| new_id as i64);
            if observed != expected {
                return Err(CoreError::InvalidLayout(
                    "MAP_NOT_BIJECTIVE: old_to_new inverse does not match new_to_old",
                ));
            }
        }
        return Ok(());
    }
    if let Some(tbl) = val.as_table() {
        if tbl.len() != expected_inv.len() {
            return Err(CoreError::InvalidLayout(
                "MAP_NOT_BIJECTIVE: old_to_new table length mismatch",
            ));
        }
        for (k, v) in tbl {
            let old_id = k.parse::<usize>().map_err(|_| {
                CoreError::InvalidLayout("MAP_NOT_BIJECTIVE: non-integer old_to_new key")
            })?;
            let new_id = v.as_usize().ok_or(CoreError::InvalidLayout(
                "MAP_NOT_BIJECTIVE: invalid old_to_new value",
            ))?;
            if expected_inv.get(&old_id) != Some(&new_id) {
                return Err(CoreError::InvalidLayout(
                    "MAP_NOT_BIJECTIVE: old_to_new table entry does not invert new_to_old",
                ));
            }
        }
        return Ok(());
    }
    Err(CoreError::InvalidLayout(
        "MAP_NOT_BIJECTIVE: old_to_new must be an integer array or mapping table",
    ))
}

/// Strictly validates `component_manifest.json` against the actual parent, selection, layer
/// bijection, rights/license metadata, and optional expected inverse mode (`TV-05`).
pub(crate) fn verify_component_manifest_binding(
    manifest_doc: &DocValue,
    validated: &ValidatedParentSelection,
    expected_inverse_mode: Option<ComponentInverseMode>,
) -> CoreResult<()> {
    let top_p_sha = manifest_doc
        .get("parent_artifact_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest.json missing parent_artifact_sha256",
        ))?;
    if !top_p_sha.eq_ignore_ascii_case(&validated.parent_digest) {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest parent_artifact_sha256 disagrees with input parent",
        ));
    }

    let rights = manifest_doc
        .get("rights")
        .and_then(DocValue::as_table)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest.json missing rights table",
        ))?;
    let rights_parent = rights
        .get("parent_artifact_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest rights missing parent_artifact_sha256",
        ))?;
    if !rights_parent.eq_ignore_ascii_case(&validated.parent_digest) {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest rights.parent_artifact_sha256 disagrees with parent",
        ));
    }
    let rights_lic = rights
        .get("license_id")
        .and_then(DocValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest rights missing license_id",
        ))?;
    let top_lic = manifest_doc
        .get("license")
        .and_then(DocValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest missing license",
        ))?;
    if rights_lic != top_lic {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest license disagrees with rights.license_id",
        ));
    }
    let lic_verified = manifest_doc
        .get("license_verified")
        .and_then(DocValue::as_bool)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest missing license_verified",
        ))?;
    let allow_training = rights
        .get("allow_training")
        .and_then(DocValue::as_bool)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest rights missing allow_training",
        ))?;
    let allow_redistribution = rights
        .get("allow_redistribution")
        .and_then(DocValue::as_bool)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest rights missing allow_redistribution",
        ))?;
    if (!lic_verified || rights_lic.eq_ignore_ascii_case("unknown"))
        && (allow_training || allow_redistribution)
    {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: unverified or unknown license cannot assert allow_training or allow_redistribution",
        ));
    }

    let sel_sha = manifest_doc
        .get("selection_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest missing selection_sha256",
        ))?;
    if !sel_sha.eq_ignore_ascii_case(&validated.selection_sha256) {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest selection_sha256 disagrees with surgery_map.json",
        ));
    }
    let te = manifest_doc
        .get("target_experts")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest missing target_experts",
        ))?;
    if te != validated.target_experts {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest target_experts disagrees with surgery_map.json",
        ));
    }
    let orig_e = manifest_doc
        .get("orig_expert_count")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest missing orig_expert_count",
        ))?;
    if orig_e != validated.orig_expert_count {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest orig_expert_count disagrees with parent",
        ));
    }
    let k = manifest_doc
        .get("expert_used_count")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest missing expert_used_count",
        ))?;
    if k != validated.expert_used_count {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest expert_used_count disagrees with selection",
        ));
    }
    let layer_sel = manifest_doc
        .get("layer_selection")
        .ok_or(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest missing layer_selection",
        ))?;
    if layer_sel.to_canonical_json() != validated.layer_selection_doc().to_canonical_json() {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest layer_selection disagrees with surgery_map.json",
        ));
    }
    let cm_prot = parse_unique_expert_ids(
        manifest_doc.get("protected"),
        validated.orig_expert_count,
        "component_manifest.protected",
    )?;
    let cm_prot_set: BTreeSet<usize> = cm_prot.into_iter().collect();
    let val_prot_set: BTreeSet<usize> = validated.protected.iter().copied().collect();
    if cm_prot_set != val_prot_set {
        return Err(CoreError::ArtifactVerify(
            "COMPONENT_MANIFEST_MISMATCH: component_manifest protected set disagrees with surgery_map.json",
        ));
    }
    if let Some(exp_mode) = expected_inverse_mode {
        let cm_mode = manifest_doc
            .get("inverse_mode")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactVerify(
                "COMPONENT_MANIFEST_MISMATCH: component_manifest missing inverse_mode",
            ))?;
        if cm_mode != exp_mode.as_str() {
            return Err(CoreError::ArtifactVerify(
                "COMPONENT_MANIFEST_MISMATCH: component_manifest inverse_mode disagrees with bundle inverse_mode",
            ));
        }
    }
    Ok(())
}

/// Explicit per-`(family, format)` capability matrix for `tv component` operations (`TV-20`).
/// Prevents any family lacking a real stateful forward router hook from emitting fake `"observed"`
/// routing profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FamilyFormatCapabilities {
    pub(crate) profile_real_forward: bool,
    pub(crate) select: bool,
    pub(crate) materialize: bool,
    pub(crate) unsupported_reason: Option<&'static str>,
}

#[must_use]
pub(crate) fn capabilities_for_family_format(
    family: SupportedModelFamily,
    format: &str,
) -> FamilyFormatCapabilities {
    let fmt = format.to_ascii_lowercase();
    if matches!(
        family,
        SupportedModelFamily::Qwen4Exp | SupportedModelFamily::Inkling2
    ) && fmt == "gguf"
    {
        return FamilyFormatCapabilities {
            profile_real_forward: true,
            select: true,
            materialize: true,
            unsupported_reason: None,
        };
    }
    let reason = match (family, fmt.as_str()) {
        (SupportedModelFamily::Qwen3MoE, "safetensors") => {
            "real stateful router hook not implemented for qwen3_moe/safetensors"
        }
        (SupportedModelFamily::Qwen3MoE, _) => {
            "real stateful router hook not implemented for qwen3_moe/gguf"
        }
        (SupportedModelFamily::DeepSeekV3, "safetensors") => {
            "real stateful router hook not implemented for deepseek_v3/safetensors"
        }
        (SupportedModelFamily::DeepSeekV3, _) => {
            "real stateful router hook not implemented for deepseek_v3/gguf"
        }
        (SupportedModelFamily::Mixtral, "safetensors") => {
            "real stateful router hook not implemented for mixtral/safetensors"
        }
        (SupportedModelFamily::Mixtral, _) => {
            "real stateful router hook not implemented for mixtral/gguf"
        }
        (SupportedModelFamily::Inkling2, "safetensors") => {
            "real stateful router hook not implemented for inkling2/safetensors"
        }
        (SupportedModelFamily::Inkling2, _) => {
            "real stateful router hook not implemented for inkling2/gguf"
        }
        (SupportedModelFamily::NemotronH, "safetensors") => {
            "real stateful router hook not implemented for nemotron_h/safetensors"
        }
        (SupportedModelFamily::NemotronH, _) => {
            "real stateful router hook not implemented for nemotron_h/gguf"
        }
        (SupportedModelFamily::Qwen4Exp, _) => {
            "real stateful router hook not implemented for qwen4exp/safetensors"
        }
        _ => "model family does not support MoE expert profiling or surgery",
    };
    FamilyFormatCapabilities {
        profile_real_forward: false,
        select: false,
        materialize: false,
        unsupported_reason: Some(reason),
    }
}
