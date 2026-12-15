//! File-identity overlap guards, atomic staging/publish with rollback, real source license
//! extraction, strict parent-to-selection binding, and per-(family, format) capability matrix
//! (`TV-01`, `TV-05`, `TV-20`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::SupportedModelFamily;
use tensvode_model_ir::{canonical_doc_sha256, sha256_hex};

use crate::component_gguf_rewrite::{
    ParsedGgufShard, discover_gguf_shards, parse_gguf_shard_header, parse_moe_expert_tensor_layer,
    read_gguf_kv_str, read_gguf_kv_usize,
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

/// Complete canonical path + `(dev, ino)` inventory of an input artifact (`TV-01`).
#[derive(Clone, Debug)]
pub(crate) struct InputArtifactIdentity {
    pub(crate) input_root_canon: PathBuf,
    pub(crate) input_dir_canon: PathBuf,
    pub(crate) shard_paths_canon: BTreeSet<PathBuf>,
    pub(crate) dir_identities: BTreeSet<FileIdentity>,
    pub(crate) shard_identities: BTreeSet<FileIdentity>,
}

impl InputArtifactIdentity {
    pub(crate) fn collect(input: &Path) -> CoreResult<Self> {
        let input_root_canon = fs::canonicalize(input).map_err(|e| {
            CoreError::IoError(format!("canonicalize input {}: {e}", input.display()))
        })?;
        let input_dir_canon = if input_root_canon.is_dir() {
            input_root_canon.clone()
        } else {
            input_root_canon
                .parent()
                .map(Path::to_path_buf)
                .ok_or(CoreError::Config(
                    "input model path has no parent directory",
                ))?
        };
        let mut dir_identities = BTreeSet::new();
        if let Some(id) = file_identity(&input_dir_canon) {
            dir_identities.insert(id);
        }
        if let Some(id) = file_identity(&input_root_canon) {
            if input_root_canon.is_dir() {
                dir_identities.insert(id);
            }
        }

        let mut shard_paths_canon = BTreeSet::new();
        let mut shard_identities = BTreeSet::new();
        if let Ok(shards) = discover_gguf_shards(input) {
            for sp in shards {
                if let Ok(canon) = fs::canonicalize(&sp) {
                    if let Some(p) = canon.parent() {
                        if let Some(did) = file_identity(p) {
                            dir_identities.insert(did);
                        }
                    }
                    shard_paths_canon.insert(canon);
                }
                if let Some(fid) = file_identity(&sp) {
                    shard_identities.insert(fid);
                }
            }
        } else if input_root_canon.is_file() {
            shard_paths_canon.insert(input_root_canon.clone());
            if let Some(fid) = file_identity(&input_root_canon) {
                shard_identities.insert(fid);
            }
        }
        // Also record all regular files directly inside `input_dir_canon` (e.g. SafeTensors shards,
        // config.json, tokenizer.json) so no input artifact file can be aliased via hardlink.
        if let Ok(rd) = fs::read_dir(&input_dir_canon) {
            for ent in rd.flatten() {
                let ep = ent.path();
                if ep.is_file() {
                    if let Ok(c) = fs::canonicalize(&ep) {
                        shard_paths_canon.insert(c);
                    }
                    if let Some(fid) = file_identity(&ep) {
                        shard_identities.insert(fid);
                    }
                }
            }
        }

        Ok(Self {
            input_root_canon,
            input_dir_canon,
            shard_paths_canon,
            dir_identities,
            shard_identities,
        })
    }

    /// Rejects ANY output directory or planned output file that overlaps, symlinks, or hardlinks
    /// any input model directory or input artifact file BEFORE opening any file for write (`TV-01`).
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
                if self.dir_identities.contains(&oid) || self.shard_identities.contains(&oid) {
                    return Err(CoreError::ArtifactVerify(
                        "OUTPUT_OVERLAP_REJECTED: output directory aliases input model directory or shard",
                    ));
                }
            }
        }

        let out_canon = resolve_path_preserving_tail(out_dir)?;
        if out_canon == self.input_dir_canon
            || out_canon == self.input_root_canon
            || self.input_dir_canon.starts_with(&out_canon)
            || out_canon.starts_with(&self.input_dir_canon)
        {
            return Err(CoreError::ArtifactVerify(
                "OUTPUT_OVERLAP_REJECTED: output directory overlaps or nests input model directory",
            ));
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
                    if self.shard_identities.contains(&fid) || self.dir_identities.contains(&fid) {
                        return Err(CoreError::ArtifactVerify(
                            "OUTPUT_OVERLAP_REJECTED: planned output file hardlinks or aliases an input shard",
                        ));
                    }
                }
                if let Ok(fc) = fs::canonicalize(&target_file) {
                    if self.shard_paths_canon.contains(&fc)
                        || fc == self.input_dir_canon
                        || fc.starts_with(&self.input_dir_canon)
                    {
                        return Err(CoreError::ArtifactVerify(
                            "OUTPUT_OVERLAP_REJECTED: planned output file resolves inside input model directory",
                        ));
                    }
                }
            }
        }

        // If out_dir already exists, scan every entry inside it for hardlink/symlink aliases
        // to ANY input shard or input directory (even under a different filename!).
        if out_dir.is_dir() {
            for ent in fs::read_dir(out_dir)
                .map_err(|e| CoreError::IoError(format!("readdir {}: {e}", out_dir.display())))?
            {
                let ep = ent.map_err(|e| CoreError::IoError(e.to_string()))?.path();
                if let Some(fid) = file_identity(&ep) {
                    if self.shard_identities.contains(&fid) || self.dir_identities.contains(&fid) {
                        return Err(CoreError::ArtifactVerify(
                            "OUTPUT_OVERLAP_REJECTED: existing file in target directory aliases an input shard via hardlink or symlink",
                        ));
                    }
                }
                if let Ok(ec) = fs::canonicalize(&ep) {
                    if self.shard_paths_canon.contains(&ec)
                        || ec == self.input_dir_canon
                        || ec.starts_with(&self.input_dir_canon)
                    {
                        return Err(CoreError::ArtifactVerify(
                            "OUTPUT_OVERLAP_REJECTED: existing entry in target directory resolves into input model directory",
                        ));
                    }
                }
            }
        }

        Ok(())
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

    /// Atomically publishes the verified staging directory to `target_dir`.
    /// Never overwrites `target_dir` in place: if `target_dir` already exists, swaps through a
    /// sibling backup directory and restores `target_dir` intact if rename fails (`TV-01`).
    pub(crate) fn publish_atomic(mut self, target_dir: &Path) -> CoreResult<()> {
        let abs_target = if target_dir.is_absolute() {
            target_dir.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|e| CoreError::IoError(format!("cwd: {e}")))?
                .join(target_dir)
        };
        if let Ok(lmeta) = fs::symlink_metadata(&abs_target) {
            if lmeta.file_type().is_symlink() || lmeta.file_type().is_file() {
                return Err(CoreError::ArtifactVerify(
                    "OUTPUT_OVERLAP_REJECTED: refusing to clobber symlink or file at output target",
                ));
            }
            let parent = abs_target
                .parent()
                .ok_or(CoreError::Config("target output directory has no parent"))?;
            let pid = std::process::id();
            let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
            let backup_dir = parent.join(format!(".tv_backup_{pid}_{nonce}"));
            fs::rename(&abs_target, &backup_dir).map_err(|e| {
                CoreError::IoError(format!(
                    "stage backup rename {} -> {}: {e}",
                    abs_target.display(),
                    backup_dir.display()
                ))
            })?;
            if let Err(err) = fs::rename(&self.stage_dir, &abs_target) {
                // Roll back prior target completely intact.
                let _ = fs::rename(&backup_dir, &abs_target);
                return Err(CoreError::IoError(format!(
                    "atomic publish rename {} -> {}: {err}",
                    self.stage_dir.display(),
                    abs_target.display()
                )));
            }
            self.committed = true;
            let _ = fs::remove_dir_all(&backup_dir);
            return Ok(());
        }

        fs::rename(&self.stage_dir, &abs_target).map_err(|e| {
            CoreError::IoError(format!(
                "atomic publish rename {} -> {}: {e}",
                self.stage_dir.display(),
                abs_target.display()
            ))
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

/// Writes bytes to `path` and calls `sync_all()` so staged files are durable before publish.
pub(crate) fn write_bytes_synced(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
        }
    }
    let mut f = File::create(path)
        .map_err(|e| CoreError::IoError(format!("create {}: {e}", path.display())))?;
    f.write_all(bytes)
        .map_err(|e| CoreError::IoError(format!("write {}: {e}", path.display())))?;
    f.sync_all()
        .map_err(|e| CoreError::IoError(format!("fsync {}: {e}", path.display())))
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

/// Validates a selection document strictly against the actual parent GGUF shards BEFORE any
/// extract or materialize writes occur (`TV-05`, `TV-20`).
pub(crate) fn validate_selection_against_parent_gguf(
    input: &Path,
    actual_parent_digest: &str,
    sel_doc: &DocValue,
) -> CoreResult<ValidatedParentSelection> {
    // Reject any synthetic/non-production selection immediately (`TV-20`).
    if sel_doc.get("synthetic").and_then(DocValue::as_bool) == Some(true)
        || sel_doc
            .get("production_eligible")
            .and_then(DocValue::as_bool)
            == Some(false)
        || sel_doc.get("provenance").and_then(DocValue::as_str) == Some("synthetic_demo")
    {
        return Err(CoreError::ArtifactVerify(
            "SYNTHETIC_SELECTION_REJECTED: synthetic_demo profile/selection cannot be extracted or materialized",
        ));
    }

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
    let layers_tbl = sel_doc
        .get("layers")
        .and_then(DocValue::as_table)
        .ok_or(CoreError::Config("selection missing `layers` table"))?;
    let mut declared_layers = BTreeSet::new();
    for lk in layers_tbl.keys() {
        let layer_idx = lk
            .parse::<usize>()
            .map_err(|_| CoreError::Config("invalid non-integer layer key in selection"))?;
        declared_layers.insert(layer_idx);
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

fn parse_unique_expert_ids(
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

fn verify_old_to_new_bijection(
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

/// Validates an optional `component_manifest.json` against the actual parent & selection (`TV-05`).
pub(crate) fn verify_component_manifest_binding(
    manifest_doc: &DocValue,
    validated: &ValidatedParentSelection,
) -> CoreResult<()> {
    if let Some(p_sha) = manifest_doc
        .get("parent_artifact_sha256")
        .or_else(|| {
            manifest_doc
                .get("rights")
                .and_then(|r| r.get("parent_artifact_sha256"))
        })
        .and_then(DocValue::as_str)
    {
        if !p_sha.eq_ignore_ascii_case(&validated.parent_digest) {
            return Err(CoreError::ArtifactVerify(
                "COMPONENT_MANIFEST_MISMATCH: component_manifest parent_artifact_sha256 disagrees with input parent",
            ));
        }
    }
    if let Some(sel_sha) = manifest_doc
        .get("selection_sha256")
        .and_then(DocValue::as_str)
    {
        if !sel_sha.eq_ignore_ascii_case(&validated.selection_sha256) {
            return Err(CoreError::ArtifactVerify(
                "COMPONENT_MANIFEST_MISMATCH: component_manifest selection_sha256 disagrees with surgery_map.json",
            ));
        }
    }
    if let Some(te) = manifest_doc
        .get("target_experts")
        .and_then(DocValue::as_usize)
    {
        if te != validated.target_experts {
            return Err(CoreError::ArtifactVerify(
                "COMPONENT_MANIFEST_MISMATCH: component_manifest target_experts disagrees with surgery_map.json",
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
    if family == SupportedModelFamily::Qwen4Exp && fmt == "gguf" {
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
