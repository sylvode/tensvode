//! Standard `sd.model-load-plan/1` emission and pre-load `sd.model-load-compare/1` verification
//! across model import, cache hit, live hot-swap, and rollback (`UX03` / `M5-01`..`M5-05` / `R2-07`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::ShardedGgufReader;
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, sha256_file};

/// Canonical schema identifier for a runtime model load plan (`UX03` / `M5-01`..`M5-05`).
pub const SD_MODEL_LOAD_PLAN_SCHEMA: &str = "sd.model-load-plan/1";

/// Canonical schema identifier for a static-report vs load-plan comparison receipt (`UX03`).
pub const SD_MODEL_LOAD_COMPARE_SCHEMA: &str = "sd.model-load-compare/1";

/// Maximum SafeTensors JSON header bytes parsed during zero-payload tensor inventory (`64 MiB`).
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Lifecycle transition emitting an [`SdModelLoadPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SdLoadPlanLifecycle {
    Import,
    CacheHit,
    HotSwap,
    Rollback,
}

impl SdLoadPlanLifecycle {
    /// Canonical `source` wire value stored inside `sd.model-load-plan/1`.
    #[must_use]
    pub const fn source_tag(self) -> &'static str {
        match self {
            Self::Import => "tv.import",
            Self::CacheHit => "tv.cache_hit",
            Self::HotSwap => "tv.hot_swap",
            Self::Rollback => "tv.rollback",
        }
    }

    /// Parses a CLI `--stage` or wire source string fail-closed.
    pub fn parse_strict(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "import" | "tv.import" => Ok(Self::Import),
            "cache_hit" | "cache-hit" | "cache" | "tv.cache_hit" => Ok(Self::CacheHit),
            "hot_swap" | "hot-swap" | "hotswap" | "activate" | "tv.hot_swap" => Ok(Self::HotSwap),
            "rollback" | "fallback" | "tv.rollback" => Ok(Self::Rollback),
            _ => Err(CoreError::Config(
                "invalid load-plan stage; expected `import`, `cache_hit`, `hot_swap`, or `rollback`",
            )),
        }
    }
}

/// One file object selected by Tensvode for actual model loading (`sd.model-load-plan/1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdLoadPlanObject {
    pub relative_path: String,
    pub size_bytes: Option<u64>,
    pub sha256: Option<String>,
    #[serde(default)]
    pub tensors: Vec<String>,
    pub role: Option<String>,
}

/// Cryptographic digest record for a runtime-compiled or prebuilt GPU kernel module
/// (e.g., HIPRTC code object or locked HSACO), tracked separately from model weight objects
/// so `sd.model-load-plan/1` object comparisons remain 100% compatible with `sd model compare`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdKernelModuleDigest {
    pub module_id: String,
    pub backend: String,
    pub arch_tag: String,
    pub code_object_sha256: String,
    pub source_or_hsaco_sha256: String,
}

/// Runtime model load plan emitted before import, cache hit, hot swap, or rollback (`sd.model-load-plan/1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdModelLoadPlan {
    pub schema: String,
    pub plan_id: String,
    pub source: String,
    pub digest_mode: String,
    pub objects: Vec<SdLoadPlanObject>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernel_modules: Vec<SdKernelModuleDigest>,
}

impl SdModelLoadPlan {
    /// Attaches verified GPU kernel module digests (e.g., HIPRTC / HSACO) without altering model object comparison.
    #[must_use]
    pub fn with_kernel_modules(mut self, modules: Vec<SdKernelModuleDigest>) -> Self {
        self.kernel_modules = modules;
        self
    }

    /// Parses an `sd.model-load-plan/1` JSON string fail-closed.
    pub fn from_json_str(raw: &str) -> CoreResult<Self> {
        let parsed: Self = serde_json::from_str(raw)
            .map_err(|_| CoreError::Config("invalid `sd.model-load-plan/1` JSON payload"))?;
        if parsed.schema != SD_MODEL_LOAD_PLAN_SCHEMA {
            return Err(CoreError::Config(
                "expected `sd.model-load-plan/1` schema in model load plan",
            ));
        }
        Ok(parsed)
    }

    /// Serializes this plan to canonical compact JSON.
    pub fn to_json_string(&self) -> CoreResult<String> {
        serde_json::to_string(self)
            .map_err(|e| CoreError::IoError(format!("failed to serialize SdModelLoadPlan: {e}")))
    }

    /// Serializes this plan to pretty-printed JSON (`tv model load-plan`).
    pub fn to_json_string_pretty(&self) -> CoreResult<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| CoreError::IoError(format!("failed to serialize SdModelLoadPlan: {e}")))
    }
}

/// Deterministic comparison receipt matching SD's `sd.model-load-compare/1` wire format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdLoadPlanComparison {
    pub schema: String,
    pub plan_id: String,
    pub decision: String,
    pub reason: String,
    pub scanned_objects: Vec<String>,
    pub planned_objects: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_from_scan: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_from_plan: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub digest_mismatches: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub structure_warnings: Vec<String>,
}

impl SdLoadPlanComparison {
    /// Returns `true` iff `decision == "eligible"` and `reason == "match"`.
    #[must_use]
    pub fn is_eligible(&self) -> bool {
        self.decision == "eligible" && self.reason == "match"
    }

    pub fn to_json_string(&self) -> CoreResult<String> {
        serde_json::to_string(self).map_err(|e| {
            CoreError::IoError(format!("failed to serialize SdLoadPlanComparison: {e}"))
        })
    }

    pub fn to_json_string_pretty(&self) -> CoreResult<String> {
        serde_json::to_string_pretty(self).map_err(|e| {
            CoreError::IoError(format!("failed to serialize SdLoadPlanComparison: {e}"))
        })
    }
}

/// Subset of SD's `sd.model-report/1` consumed during pre-load verification.
#[derive(Debug, Clone, Deserialize)]
struct SdModelReportWire {
    #[serde(default)]
    schema: String,
    #[serde(default)]
    target: String,
    #[serde(default)]
    checked: Vec<String>,
    #[serde(default)]
    discovery_scope: Option<String>,
    #[serde(default)]
    unscanned_subdirs: Vec<String>,
    #[serde(default)]
    coverage: String,
    #[serde(default)]
    full_sha256: Option<String>,
    #[serde(default)]
    shard_sha256: BTreeMap<String, String>,
    #[serde(default)]
    undeclared_tensors: Vec<String>,
    #[serde(default)]
    findings: Vec<SdReportFindingWire>,
}

#[derive(Debug, Clone, Deserialize)]
struct SdReportFindingWire {
    #[serde(default)]
    rule_id: String,
    #[serde(default)]
    message: String,
}

/// Normalizes a plan/report relative path identically to SD's `normalize_plan_path`.
#[must_use]
pub fn normalize_sd_plan_path(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_string()
}

/// Detects whether `target_path` resides in Tensvode's local model cache (`tv.cache_hit`)
/// or is an external direct model import (`tv.import`).
#[must_use]
pub fn detect_initial_load_plan_lifecycle(target_path: &Path) -> SdLoadPlanLifecycle {
    let dir_to_check = if target_path.is_file() {
        target_path.parent().unwrap_or(target_path)
    } else {
        target_path
    };
    if dir_to_check.join("tensvode-pull.meta").is_file() {
        return SdLoadPlanLifecycle::CacheHit;
    }
    let cache_root = if let Ok(raw) = std::env::var("TV_MODELS_DIR")
        && !raw.trim().is_empty()
    {
        Some(std::path::PathBuf::from(raw.trim()))
    } else if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        Some(
            std::path::PathBuf::from(home.trim())
                .join(".cache")
                .join("tensvode")
                .join("models"),
        )
    } else {
        None
    };
    if let Some(root) = cache_root {
        if target_path.starts_with(&root) {
            return SdLoadPlanLifecycle::CacheHit;
        }
        if let (Ok(c_target), Ok(c_root)) = (target_path.canonicalize(), root.canonicalize())
            && c_target.starts_with(&c_root)
        {
            return SdLoadPlanLifecycle::CacheHit;
        }
    }
    SdLoadPlanLifecycle::Import
}

/// Extracts sorted tensor names from a `.safetensors` file header without reading payload weights.
pub fn extract_safetensors_header_tensors(path: &Path) -> CoreResult<Vec<String>> {
    let mut file = File::open(path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to open SafeTensors shard {}: {e}",
            path.display()
        ))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| CoreError::IoError(format!("failed to stat {}: {e}", path.display())))?
        .len();
    if file_len < 8 {
        return Err(CoreError::ArtifactCorrupted(
            "SafeTensors file shorter than 8-byte header length",
        ));
    }
    let mut len_buf = [0_u8; 8];
    file.read_exact(&mut len_buf).map_err(|e| {
        CoreError::IoError(format!(
            "failed reading SafeTensors header length from {}: {e}",
            path.display()
        ))
    })?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0
        || hdr_len > MAX_SAFETENSORS_HEADER_BYTES
        || 8_u64.saturating_add(hdr_len) > file_len
    {
        return Err(CoreError::ArtifactCorrupted(
            "SafeTensors header length is zero, exceeds 64 MiB cap, or overflows file bounds",
        ));
    }
    let mut hdr_bytes = vec![0_u8; hdr_len as usize];
    file.read_exact(&mut hdr_bytes).map_err(|e| {
        CoreError::IoError(format!(
            "failed reading SafeTensors JSON header from {}: {e}",
            path.display()
        ))
    })?;
    let parsed: serde_json::Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("SafeTensors header is not valid UTF-8 JSON"))?;
    let obj = parsed.as_object().ok_or(CoreError::ArtifactCorrupted(
        "SafeTensors header must be a JSON object",
    ))?;
    let mut tensors = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let Some(meta) = v.as_object() else {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors tensor entry must be a JSON object",
            ));
        };
        if !meta.contains_key("dtype")
            || !meta.contains_key("shape")
            || !meta.contains_key("data_offsets")
        {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors tensor entry missing dtype, shape, or data_offsets",
            ));
        }
        tensors.push(k.clone());
    }
    tensors.sort();
    Ok(tensors)
}

fn extract_gguf_header_tensors(path: &Path) -> CoreResult<Vec<String>> {
    let reader = ShardedGgufReader::open_header_only(path)?;
    let mut names: Vec<String> = reader.tensor_names().map(ToOwned::to_owned).collect();
    names.sort();
    Ok(names)
}

fn extract_tvqpack_manifest_tensors(manifest_path: &Path) -> Vec<String> {
    let Ok(raw) = std::fs::read(manifest_path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return Vec::new();
    };
    let mut names = BTreeSet::new();
    if let Some(arr) = val.get("tensors").and_then(serde_json::Value::as_array) {
        for item in arr {
            if let Some(n) = item
                .get("name")
                .or_else(|| item.get("tensor_name"))
                .and_then(serde_json::Value::as_str)
            {
                names.insert(n.to_string());
            }
        }
    }
    names.into_iter().collect()
}

fn build_file_object(
    relative_path: String,
    abs_path: &Path,
    role: &str,
    tensors: Vec<String>,
) -> CoreResult<SdLoadPlanObject> {
    let (size_bytes, dig) = sha256_file(abs_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed hashing load-plan object {}: {e}",
            abs_path.display()
        ))
    })?;
    Ok(SdLoadPlanObject {
        relative_path: normalize_sd_plan_path(&relative_path),
        size_bytes: Some(size_bytes),
        sha256: Some(hex_lower(&dig)),
        tensors,
        role: Some(role.to_string()),
    })
}

fn classify_unindexed_dir_role(file_name: &str) -> Option<&'static str> {
    let lower = file_name.to_ascii_lowercase();
    if lower.ends_with(".safetensors") || lower.ends_with(".gguf") || lower == "payload.tvq" {
        return Some("weights");
    }
    if matches!(
        lower.as_str(),
        "config.json" | "generation_config.json" | "preprocessor_config.json"
    ) {
        return Some("config");
    }
    if matches!(
        lower.as_str(),
        "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "vocab.json"
            | "merges.txt"
            | "tokenizer.model"
            | "chat_template.jinja"
    ) {
        return Some("tokenizer");
    }
    if matches!(
        lower.as_str(),
        "quant.manifest.json"
            | "tv-manifest.json"
            | "tv-adapter-manifest.json"
            | "tv-lora-v2-manifest.json"
            | "head_bundle.json"
    ) {
        return Some("manifest");
    }
    if lower == "merkle.mrkl" || lower.ends_with(".mrkl") || lower.ends_with(".qidx") {
        return Some("integrity_sidecar");
    }
    None
}

fn extract_weight_tensors_for_file(
    abs_path: &Path,
    parent_dir: Option<&Path>,
) -> CoreResult<Vec<String>> {
    let name = abs_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if name.ends_with(".safetensors") {
        extract_safetensors_header_tensors(abs_path)
    } else if name.ends_with(".gguf") {
        extract_gguf_header_tensors(abs_path)
    } else if name == "payload.tvq" {
        Ok(parent_dir
            .map(|d| extract_tvqpack_manifest_tensors(&d.join("quant.manifest.json")))
            .unwrap_or_default())
    } else {
        Ok(Vec::new())
    }
}

fn collect_adapter_objects(
    base_target: &Path,
    adapter_dir: &Path,
    objects: &mut Vec<SdLoadPlanObject>,
) -> CoreResult<()> {
    if !adapter_dir.exists() {
        return Err(CoreError::IoError(format!(
            "adapter path does not exist: {}",
            adapter_dir.display()
        )));
    }
    let base_canon = base_target.canonicalize().ok();
    let adp_canon = adapter_dir.canonicalize().ok();
    let rel_prefix = match (&base_canon, &adp_canon) {
        (Some(b), Some(a)) if b.is_dir() && a.starts_with(b) => a
            .strip_prefix(b)
            .ok()
            .map(|p| normalize_sd_plan_path(&p.to_string_lossy()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "adapter".to_string()),
        _ => {
            let tail = adapter_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("overlay");
            format!("adapter/{tail}")
        }
    };

    if adapter_dir.is_file() {
        let fname = adapter_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("adapter.bin");
        let tensors =
            extract_weight_tensors_for_file(adapter_dir, adapter_dir.parent()).unwrap_or_default();
        objects.push(build_file_object(
            format!("{rel_prefix}/{fname}"),
            adapter_dir,
            "adapter",
            tensors,
        )?);
        return Ok(());
    }

    let rd = std::fs::read_dir(adapter_dir).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read adapter directory {}: {e}",
            adapter_dir.display()
        ))
    })?;
    let mut entries: Vec<(String, std::path::PathBuf)> = Vec::new();
    for entry_res in rd {
        let entry = entry_res.map_err(|e| CoreError::IoError(e.to_string()))?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let fname = entry.file_name().to_string_lossy().into_owned();
        if fname.starts_with('.') {
            continue;
        }
        entries.push((fname, p));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    if entries.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "adapter directory contains no loadable files",
        ));
    }
    for (fname, p) in entries {
        let tensors = extract_weight_tensors_for_file(&p, Some(adapter_dir)).unwrap_or_default();
        objects.push(build_file_object(
            format!("{rel_prefix}/{fname}"),
            &p,
            "adapter",
            tensors,
        )?);
    }
    Ok(())
}

fn compute_deterministic_plan_id(
    source: &str,
    digest_mode: &str,
    objects: &[SdLoadPlanObject],
) -> String {
    let mut canonical: Vec<(&str, u64, &str, &str)> = objects
        .iter()
        .map(|o| {
            (
                o.relative_path.as_str(),
                o.size_bytes.unwrap_or(0),
                o.sha256.as_deref().unwrap_or(""),
                o.role.as_deref().unwrap_or(""),
            )
        })
        .collect();
    canonical.sort_by(|a, b| a.0.cmp(b.0));

    let mut h = Sha256Stream::new();
    h.update(SD_MODEL_LOAD_PLAN_SCHEMA.as_bytes());
    h.update(&[0]);
    h.update(source.as_bytes());
    h.update(&[0]);
    h.update(digest_mode.as_bytes());
    h.update(&[0]);
    for (rel, sz, sha, role) in canonical {
        h.update(rel.as_bytes());
        h.update(&[0]);
        h.update(&sz.to_le_bytes());
        h.update(sha.as_bytes());
        h.update(&[0]);
        h.update(role.as_bytes());
        h.update(&[0]);
    }
    let hex = h.finalize_hex();
    format!("tvplan-{}", &hex[..16])
}

/// Builds a canonical `sd.model-load-plan/1` reflecting the exact files Tensvode selects for
/// loading on `target_path` (and optional `adapter_dir`) at the given [`SdLoadPlanLifecycle`].
///
/// Selection semantics align directly with Tensvode's actual file discovery and SD `UX03`
/// (`M5-01`..`M5-05` & `R2-07`):
/// - Single file (`s1.safetensors` / `model.gguf`): selects the weight file (`role = "weights"`)
///   plus sibling `config.json` (`role = "config"`) when present in the parent directory (`M5-01`).
/// - Directory with `*.safetensors.index.json`: selects all top-level `.safetensors` shards
///   discovered by Tensvode's directory shard loader (`M5-02` / `M5-03` / `M5-05`).
/// - Unindexed directory (`HF`, `GGUF`, `TVQPACK`): selects all loadable weight, config,
///   tokenizer, and manifest files (`R2-07` `directory_with_config`).
pub fn build_sd_model_load_plan(
    target_path: &Path,
    adapter_dir: Option<&Path>,
    lifecycle: SdLoadPlanLifecycle,
    plan_id_override: Option<&str>,
) -> CoreResult<SdModelLoadPlan> {
    if !target_path.exists() {
        return Err(CoreError::IoError(format!(
            "model target path does not exist: {}",
            target_path.display()
        )));
    }

    let mut objects = Vec::new();
    if target_path.is_file() {
        let fname = target_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or(CoreError::InvalidLayout(
                "model file path missing UTF-8 filename",
            ))?
            .to_string();
        let ext = target_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "safetensors" | "gguf") {
            return Err(CoreError::Unsupported(
                "single-file load plan requires a .safetensors or .gguf weight file",
            ));
        }
        let tensors = extract_weight_tensors_for_file(target_path, target_path.parent())?;
        objects.push(build_file_object(fname, target_path, "weights", tensors)?);

        // Single-file discovery in `discover_model_shards` sets `config_dir = parent` and reads
        // sibling `config.json` when present (`M5-01` / `R2-07` `single_with_config`).
        if let Some(parent) = target_path.parent() {
            let sibling_cfg = parent.join("config.json");
            if sibling_cfg.is_file() {
                objects.push(build_file_object(
                    "config.json".to_string(),
                    &sibling_cfg,
                    "config",
                    Vec::new(),
                )?);
            }
        }
    } else if target_path.is_dir() {
        let rd = std::fs::read_dir(target_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read model directory {}: {e}",
                target_path.display()
            ))
        })?;
        let mut regular_files: BTreeMap<String, std::path::PathBuf> = BTreeMap::new();
        for entry_res in rd {
            let entry = entry_res.map_err(|e| CoreError::IoError(e.to_string()))?;
            let ft = entry
                .file_type()
                .map_err(|e| CoreError::IoError(e.to_string()))?;
            if ft.is_file()
                && let Some(name) = entry.file_name().to_str()
            {
                regular_files.insert(name.to_string(), entry.path());
            }
        }

        let has_safetensors_index = regular_files
            .keys()
            .any(|name| name.ends_with(".safetensors.index.json"));

        if has_safetensors_index {
            let mut weight_count = 0_usize;
            for (name, p) in &regular_files {
                if name.to_ascii_lowercase().ends_with(".safetensors") {
                    let tensors = extract_safetensors_header_tensors(p)?;
                    objects.push(build_file_object(name.clone(), p, "weights", tensors)?);
                    weight_count += 1;
                }
            }
            if weight_count == 0 {
                return Err(CoreError::ArtifactCorrupted(
                    "indexed SafeTensors directory contains no .safetensors weight shards",
                ));
            }
        } else {
            let mut weight_count = 0_usize;
            for (name, p) in &regular_files {
                if let Some(role) = classify_unindexed_dir_role(name) {
                    let tensors = if role == "weights" {
                        weight_count += 1;
                        extract_weight_tensors_for_file(p, Some(target_path))?
                    } else {
                        Vec::new()
                    };
                    objects.push(build_file_object(name.clone(), p, role, tensors)?);
                }
            }
            // For sharded TVQPACK v1.0 packages (`quant.manifest.json` + `shards/*.tvq`, `engram/*.tvq`,
            // `index/*.qidx`, `assets/*`), enumerate regular files in canonical TVQPACK subdirectories.
            if regular_files.contains_key("quant.manifest.json") {
                for (subdir, ext_filter, forced_role) in [
                    ("shards", Some("tvq"), Some("weights")),
                    ("engram", Some("tvq"), Some("weights")),
                    ("index", Some("qidx"), Some("integrity_sidecar")),
                    ("assets", None, None),
                ] {
                    let sub_path = target_path.join(subdir);
                    if !sub_path.is_dir() {
                        continue;
                    }
                    let sub_rd = std::fs::read_dir(&sub_path).map_err(|e| {
                        CoreError::IoError(format!(
                            "failed to read TVQPACK subdirectory {}: {e}",
                            sub_path.display()
                        ))
                    })?;
                    let mut sub_files: BTreeMap<String, std::path::PathBuf> = BTreeMap::new();
                    for ent_res in sub_rd {
                        let ent = ent_res.map_err(|e| CoreError::IoError(e.to_string()))?;
                        let ft = ent
                            .file_type()
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        if ft.is_file()
                            && let Some(fname) = ent.file_name().to_str()
                        {
                            sub_files.insert(fname.to_string(), ent.path());
                        }
                    }
                    for (fname, fpath) in sub_files {
                        if let Some(req_ext) = ext_filter {
                            let ok_ext = fpath
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case(req_ext));
                            if !ok_ext {
                                continue;
                            }
                        }
                        let Some(role) =
                            forced_role.or_else(|| classify_unindexed_dir_role(&fname))
                        else {
                            continue;
                        };
                        if role == "weights" {
                            weight_count += 1;
                        }
                        objects.push(build_file_object(
                            format!("{subdir}/{fname}"),
                            &fpath,
                            role,
                            Vec::new(),
                        )?);
                    }
                }
            }
            if weight_count == 0 {
                return Err(CoreError::ArtifactCorrupted(
                    "model directory contains no verifiable weight files (.safetensors, .gguf, or payload.tvq)",
                ));
            }
        }
    } else {
        return Err(CoreError::Unsupported(
            "model target path must be a regular file or directory",
        ));
    }

    if let Some(adp) = adapter_dir {
        collect_adapter_objects(target_path, adp, &mut objects)?;
    }

    let source = lifecycle.source_tag().to_string();
    let digest_mode = "sha256".to_string();
    let plan_id = match plan_id_override.map(str::trim).filter(|s| !s.is_empty()) {
        Some(explicit) => explicit.to_string(),
        None => compute_deterministic_plan_id(&source, &digest_mode, &objects),
    };

    let plan = SdModelLoadPlan {
        schema: SD_MODEL_LOAD_PLAN_SCHEMA.to_string(),
        plan_id,
        source,
        digest_mode,
        objects,
        kernel_modules: Vec::new(),
    };
    maybe_emit_sd_load_plan_sink(&plan);
    Ok(plan)
}

/// Optional sink writing every emitted `sd.model-load-plan/1` to `TV_SD_LOAD_PLAN_OUT` (file or directory).
pub fn maybe_emit_sd_load_plan_sink(plan: &SdModelLoadPlan) {
    let Ok(raw_out) = std::env::var("TV_SD_LOAD_PLAN_OUT") else {
        return;
    };
    let trimmed = raw_out.trim();
    if trimmed.is_empty() {
        return;
    }
    let Ok(pretty) = plan.to_json_string_pretty() else {
        return;
    };
    let out_path = Path::new(trimmed);
    if out_path.is_dir() || trimmed.ends_with('/') {
        let _ = std::fs::create_dir_all(out_path);
        let _ = std::fs::write(out_path.join(format!("{}.json", plan.plan_id)), &pretty);
        let _ = std::fs::write(out_path.join("latest.sd.model-load-plan.json"), &pretty);
    } else {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(out_path, &pretty);
    }
}

/// Compares a freshly regenerated [`SdModelLoadPlan`] against an approved [`SdModelLoadPlan`]
/// right before import, cache hit, hot-swap activation, or rollback (`UX03`).
///
/// Order-independent over `objects`; fails closed (`decision = "review"`) on empty object sets,
/// duplicate paths, unsupported digest modes, added/removed objects (`object_set`), or any
/// byte-level SHA-256 / size drift (`digest_mismatch`).
#[must_use]
pub fn verify_regenerated_against_approved_plan(
    approved: &SdModelLoadPlan,
    regenerated: &SdModelLoadPlan,
) -> SdLoadPlanComparison {
    let mut approved_set: BTreeSet<String> = BTreeSet::new();
    let mut approved_digests: BTreeMap<String, (Option<String>, Option<u64>)> = BTreeMap::new();
    let mut dup = false;
    for obj in &approved.objects {
        let norm = normalize_sd_plan_path(&obj.relative_path);
        if !approved_set.insert(norm.clone()) {
            dup = true;
        }
        approved_digests.insert(
            norm,
            (
                obj.sha256.as_ref().map(|s| s.to_ascii_lowercase()),
                obj.size_bytes,
            ),
        );
    }

    let mut planned_set: BTreeSet<String> = BTreeSet::new();
    let mut planned_digests: BTreeMap<String, (Option<String>, Option<u64>)> = BTreeMap::new();
    for obj in &regenerated.objects {
        let norm = normalize_sd_plan_path(&obj.relative_path);
        if !planned_set.insert(norm.clone()) {
            dup = true;
        }
        planned_digests.insert(
            norm,
            (
                obj.sha256.as_ref().map(|s| s.to_ascii_lowercase()),
                obj.size_bytes,
            ),
        );
    }

    let scanned_objects: Vec<String> = approved_set.iter().cloned().collect();
    let planned_objects: Vec<String> = planned_set.iter().cloned().collect();
    let missing_from_scan: Vec<String> = planned_set.difference(&approved_set).cloned().collect();
    let missing_from_plan: Vec<String> = approved_set.difference(&planned_set).cloned().collect();

    let mut digest_mismatches = Vec::new();
    for (path, (plan_sha, plan_sz)) in &planned_digests {
        if let Some((app_sha, app_sz)) = approved_digests.get(path) {
            let sha_bad = match (app_sha, plan_sha) {
                (Some(a), Some(b)) => a != b,
                (Some(_), None) | (None, Some(_)) => true,
                (None, None) => true,
            };
            let sz_bad = match (app_sz, plan_sz) {
                (Some(a), Some(b)) => a != b,
                _ => false,
            };
            if sha_bad || sz_bad {
                digest_mismatches.push(path.clone());
            }
        }
    }

    let bad_schema = approved.schema != SD_MODEL_LOAD_PLAN_SCHEMA
        || regenerated.schema != SD_MODEL_LOAD_PLAN_SCHEMA;
    let bad_digest_mode = !matches!(
        approved.digest_mode.to_ascii_lowercase().as_str(),
        "sha256" | ""
    ) || !matches!(
        regenerated.digest_mode.to_ascii_lowercase().as_str(),
        "sha256" | ""
    );

    let (decision, reason) = if bad_schema
        || bad_digest_mode
        || scanned_objects.is_empty()
        || planned_objects.is_empty()
    {
        ("review".to_string(), "partial".to_string())
    } else if dup || !missing_from_scan.is_empty() || !missing_from_plan.is_empty() {
        ("review".to_string(), "object_set".to_string())
    } else if !digest_mismatches.is_empty() {
        ("review".to_string(), "digest_mismatch".to_string())
    } else {
        ("eligible".to_string(), "match".to_string())
    };

    SdLoadPlanComparison {
        schema: SD_MODEL_LOAD_COMPARE_SCHEMA.to_string(),
        plan_id: regenerated.plan_id.clone(),
        decision,
        reason,
        scanned_objects,
        planned_objects,
        missing_from_scan,
        missing_from_plan,
        digest_mismatches,
        structure_warnings: Vec::new(),
    }
}

/// Compares an SD `sd.model-report/1` JSON payload against a runtime [`SdModelLoadPlan`]
/// using the exact order-independent `sd.model-load-compare/1` rules (`M5-01`..`M5-05`).
pub fn compare_sd_report_json_with_load_plan(
    report_json: &str,
    plan: &SdModelLoadPlan,
) -> CoreResult<SdLoadPlanComparison> {
    let report: SdModelReportWire = serde_json::from_str(report_json).map_err(|e| {
        CoreError::Config("invalid sd.model-report/1 JSON payload")
            .with_detail_if_needed(e.to_string())
    })?;
    if !report.schema.is_empty() && report.schema != "sd.model-report/1" {
        return Err(CoreError::Config(
            "expected `sd.model-report/1` schema in SD model report",
        ));
    }

    let mut scanned_set: BTreeSet<String> = report
        .checked
        .iter()
        .map(|p| normalize_sd_plan_path(p))
        .collect();
    if scanned_set.is_empty()
        && report.discovery_scope.as_deref() == Some("single_file")
        && let Some(name) = Path::new(&report.target)
            .file_name()
            .and_then(|n| n.to_str())
    {
        scanned_set.insert(normalize_sd_plan_path(name));
    }

    let mut planned_set: BTreeSet<String> = BTreeSet::new();
    let mut duplicate_plan_paths: Vec<String> = Vec::new();
    let mut planned_digests: BTreeMap<String, String> = BTreeMap::new();
    for obj in &plan.objects {
        let norm = normalize_sd_plan_path(&obj.relative_path);
        if !planned_set.insert(norm.clone()) {
            duplicate_plan_paths.push(norm.clone());
        }
        if let Some(ref d) = obj.sha256 {
            planned_digests.insert(norm, d.to_ascii_lowercase());
        }
    }

    let scanned_objects: Vec<String> = scanned_set.iter().cloned().collect();
    let planned_objects: Vec<String> = planned_set.iter().cloned().collect();
    let missing_from_scan: Vec<String> = planned_set.difference(&scanned_set).cloned().collect();
    let missing_from_plan: Vec<String> = scanned_set.difference(&planned_set).cloned().collect();

    let mut digest_mismatches = Vec::new();
    for (path, plan_sha) in &planned_digests {
        let scanned_sha = report.shard_sha256.get(path).or_else(|| {
            report
                .full_sha256
                .as_ref()
                .filter(|_| scanned_set.len() == 1)
        });
        if let Some(actual) = scanned_sha
            && actual.to_ascii_lowercase() != *plan_sha
        {
            digest_mismatches.push(path.clone());
        }
    }

    let mut structure_warnings: Vec<String> = report
        .findings
        .iter()
        .map(|f| format!("{}: {}", f.rule_id, f.message))
        .collect();
    for t in &report.undeclared_tensors {
        structure_warnings.push(format!("undeclared_tensor:{t}"));
    }

    let unsupported_digest = !matches!(
        plan.digest_mode.to_ascii_lowercase().as_str(),
        "sha256" | ""
    );
    let is_partial = report.coverage != "complete"
        || !report.unscanned_subdirs.is_empty()
        || scanned_objects.is_empty()
        || planned_objects.is_empty()
        || unsupported_digest;

    let (decision, reason) = if is_partial {
        ("review".to_string(), "partial".to_string())
    } else if !duplicate_plan_paths.is_empty()
        || !missing_from_scan.is_empty()
        || !missing_from_plan.is_empty()
    {
        ("review".to_string(), "object_set".to_string())
    } else if !digest_mismatches.is_empty() {
        ("review".to_string(), "digest_mismatch".to_string())
    } else if !structure_warnings.is_empty() {
        ("review".to_string(), "structure".to_string())
    } else {
        ("eligible".to_string(), "match".to_string())
    };

    Ok(SdLoadPlanComparison {
        schema: SD_MODEL_LOAD_COMPARE_SCHEMA.to_string(),
        plan_id: plan.plan_id.clone(),
        decision,
        reason,
        scanned_objects,
        planned_objects,
        missing_from_scan,
        missing_from_plan,
        digest_mismatches,
        structure_warnings,
    })
}

trait CoreErrorDetailExt {
    fn with_detail_if_needed(self, _detail: String) -> Self;
}

impl CoreErrorDetailExt for CoreError {
    fn with_detail_if_needed(self, _detail: String) -> Self {
        self
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn minimal_safetensors(tensors: &[&str], seed_byte: u8) -> Vec<u8> {
        let mut entries = Vec::new();
        let mut off = 0_usize;
        for name in tensors {
            entries.push(format!(
                r#""{name}":{{"dtype":"F32","shape":[1],"data_offsets":[{off},{}]}}"#,
                off + 4
            ));
            off += 4;
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend(std::iter::repeat_n(seed_byte, off));
        out
    }

    #[test]
    fn load_plan_covers_single_indexed_unindexed_stages_and_m5_01_to_05_comparisons() {
        let tmp = std::env::temp_dir().join(format!("tv_sd_load_plan_ut_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);

        // 1. M5-01: single file with sibling config.json selects both weights + config.
        let single_cfg_dir = tmp.join("m5_01");
        std::fs::create_dir_all(&single_cfg_dir).unwrap();
        let s1_path = single_cfg_dir.join("s1.safetensors");
        std::fs::write(&s1_path, minimal_safetensors(&["a"], 1)).unwrap();
        std::fs::write(
            single_cfg_dir.join("config.json"),
            br#"{"model_type":"qwen2"}"#,
        )
        .unwrap();
        let plan_m5_01 =
            build_sd_model_load_plan(&s1_path, None, SdLoadPlanLifecycle::Import, None).unwrap();
        assert_eq!(plan_m5_01.schema, SD_MODEL_LOAD_PLAN_SCHEMA);
        assert_eq!(plan_m5_01.source, "tv.import");
        assert_eq!(plan_m5_01.digest_mode, "sha256");
        assert_eq!(plan_m5_01.objects.len(), 2);
        let single_report = serde_json::json!({
            "schema": "sd.model-report/1",
            "target": s1_path.to_string_lossy(),
            "checked": ["s1.safetensors"],
            "discovery_scope": "single_file",
            "coverage": "complete",
            "shard_sha256": {
                "s1.safetensors": plan_m5_01.objects[0].sha256.clone().unwrap()
            }
        })
        .to_string();
        let cmp_01 = compare_sd_report_json_with_load_plan(&single_report, &plan_m5_01).unwrap();
        assert_eq!(cmp_01.decision, "review");
        assert_eq!(cmp_01.reason, "object_set");
        assert_eq!(cmp_01.missing_from_scan, vec!["config.json".to_string()]);

        // 2. M5-05 & M5-02: clean 2-shard indexed dir -> eligible/match; adding unindexed 3rd shard -> review/object_set.
        let idx_dir = tmp.join("m5_05");
        std::fs::create_dir_all(&idx_dir).unwrap();
        std::fs::write(
            idx_dir.join("part1.safetensors"),
            minimal_safetensors(&["a"], 2),
        )
        .unwrap();
        std::fs::write(
            idx_dir.join("part2.safetensors"),
            minimal_safetensors(&["b"], 3),
        )
        .unwrap();
        std::fs::write(
            idx_dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"part1.safetensors","b":"part2.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(idx_dir.join("config.json"), br#"{"model_type":"qwen2"}"#).unwrap();

        let plan_ok =
            build_sd_model_load_plan(&idx_dir, None, SdLoadPlanLifecycle::CacheHit, None).unwrap();
        assert_eq!(plan_ok.source, "tv.cache_hit");
        assert_eq!(plan_ok.objects.len(), 2);
        assert_eq!(plan_ok.objects[0].tensors, vec!["a".to_string()]);
        assert_eq!(plan_ok.objects[1].tensors, vec!["b".to_string()]);

        let clean_report = serde_json::json!({
            "schema": "sd.model-report/1",
            "target": idx_dir.to_string_lossy(),
            "checked": ["part2.safetensors", "part1.safetensors"],
            "coverage": "complete",
            "shard_sha256": {
                "part1.safetensors": plan_ok.objects[0].sha256.clone().unwrap(),
                "part2.safetensors": plan_ok.objects[1].sha256.clone().unwrap(),
            }
        })
        .to_string();
        let cmp_05 = compare_sd_report_json_with_load_plan(&clean_report, &plan_ok).unwrap();
        assert!(cmp_05.is_eligible());

        // M5-02: drop undeclared 3rd shard into indexed directory -> regenerated hot-swap plan catches object_set!
        std::fs::write(
            idx_dir.join("part3.safetensors"),
            minimal_safetensors(&["c"], 4),
        )
        .unwrap();
        let plan_m5_02 =
            build_sd_model_load_plan(&idx_dir, None, SdLoadPlanLifecycle::HotSwap, None).unwrap();
        let cmp_02 = compare_sd_report_json_with_load_plan(&clean_report, &plan_m5_02).unwrap();
        assert_eq!(cmp_02.decision, "review");
        assert_eq!(cmp_02.reason, "object_set");
        assert_eq!(
            cmp_02.missing_from_scan,
            vec!["part3.safetensors".to_string()]
        );
        let cmp_vs_approved = verify_regenerated_against_approved_plan(&plan_ok, &plan_m5_02);
        assert_eq!(cmp_vs_approved.decision, "review");
        assert_eq!(cmp_vs_approved.reason, "object_set");

        // Remove 3rd shard, tamper 1 byte in part2.safetensors -> rollback verification catches digest_mismatch!
        std::fs::remove_file(idx_dir.join("part3.safetensors")).unwrap();
        std::fs::write(
            idx_dir.join("part2.safetensors"),
            minimal_safetensors(&["b"], 99),
        )
        .unwrap();
        let plan_tampered =
            build_sd_model_load_plan(&idx_dir, None, SdLoadPlanLifecycle::Rollback, None).unwrap();
        let cmp_tampered = verify_regenerated_against_approved_plan(&plan_ok, &plan_tampered);
        assert_eq!(cmp_tampered.decision, "review");
        assert_eq!(cmp_tampered.reason, "digest_mismatch");
        assert_eq!(
            cmp_tampered.digest_mismatches,
            vec!["part2.safetensors".to_string()]
        );

        // 3. D08/F10/F11: TVQPACK directory load plan includes `merkle.mrkl` (`integrity_sidecar`),
        //    mutating or deleting `merkle.mrkl` alters `plan_id` and fails approved-plan verification,
        //    and `kernel_modules` omits cleanly on empty while round-tripping HIPRTC/HSACO digests.
        let tvq_dir = tmp.join("tvq_v5_sidecar");
        std::fs::create_dir_all(&tvq_dir).unwrap();
        std::fs::write(tvq_dir.join("payload.tvq"), b"TVQINK2F\x05\x00\x00\x00stub").unwrap();
        std::fs::write(
            tvq_dir.join("quant.manifest.json"),
            br#"{"schema":"tv-tvqpack-inkling2/v1"}"#,
        )
        .unwrap();
        std::fs::write(
            tvq_dir.join("merkle.mrkl"),
            format!("[\"{}\"]", "ab".repeat(32)),
        )
        .unwrap();
        std::fs::write(tvq_dir.join("tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();

        let tvq_approved =
            build_sd_model_load_plan(&tvq_dir, None, SdLoadPlanLifecycle::Import, None).unwrap();
        assert_eq!(tvq_approved.objects.len(), 4);
        assert!(
            !tvq_approved
                .to_json_string()
                .unwrap()
                .contains("kernel_modules"),
            "empty kernel_modules must skip serialization for wire parity"
        );
        let merkle_obj = tvq_approved
            .objects
            .iter()
            .find(|o| o.relative_path == "merkle.mrkl")
            .unwrap();
        assert_eq!(merkle_obj.role.as_deref(), Some("integrity_sidecar"));
        assert!(merkle_obj.sha256.as_ref().is_some_and(|s| s.len() == 64));

        // Mutate 1 byte in `merkle.mrkl` -> changes `plan_id` and fails `digest_mismatch`!
        std::fs::write(
            tvq_dir.join("merkle.mrkl"),
            format!("[\"{}\"]", "cd".repeat(32)),
        )
        .unwrap();
        let tvq_mutated =
            build_sd_model_load_plan(&tvq_dir, None, SdLoadPlanLifecycle::HotSwap, None).unwrap();
        assert_ne!(tvq_mutated.plan_id, tvq_approved.plan_id);
        let cmp_merkle_mut = verify_regenerated_against_approved_plan(&tvq_approved, &tvq_mutated);
        assert_eq!(cmp_merkle_mut.decision, "review");
        assert_eq!(cmp_merkle_mut.reason, "digest_mismatch");
        assert_eq!(
            cmp_merkle_mut.digest_mismatches,
            vec!["merkle.mrkl".to_string()]
        );

        // Delete `merkle.mrkl` -> fails `object_set`!
        std::fs::remove_file(tvq_dir.join("merkle.mrkl")).unwrap();
        let tvq_deleted =
            build_sd_model_load_plan(&tvq_dir, None, SdLoadPlanLifecycle::HotSwap, None).unwrap();
        let cmp_merkle_del = verify_regenerated_against_approved_plan(&tvq_approved, &tvq_deleted);
        assert_eq!(cmp_merkle_del.decision, "review");
        assert_eq!(cmp_merkle_del.reason, "object_set");
        assert_eq!(
            cmp_merkle_del.missing_from_plan,
            vec!["merkle.mrkl".to_string()]
        );

        // Separate HIPRTC/HSACO kernel module digest tracking preserves `is_eligible()` object comparison.
        let with_hip_mod = tvq_approved
            .clone()
            .with_kernel_modules(vec![SdKernelModuleDigest {
                module_id: "ink2_g32_q4_situ_v1".to_string(),
                backend: "rocm".to_string(),
                arch_tag: "gfx942".to_string(),
                code_object_sha256: "11".repeat(32),
                source_or_hsaco_sha256: "22".repeat(32),
            }]);
        let roundtrip =
            SdModelLoadPlan::from_json_str(&with_hip_mod.to_json_string().unwrap()).unwrap();
        assert_eq!(roundtrip.kernel_modules.len(), 1);
        assert!(verify_regenerated_against_approved_plan(&tvq_approved, &roundtrip).is_eligible());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
