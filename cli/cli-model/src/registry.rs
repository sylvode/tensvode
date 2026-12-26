//! Local model cache management (`tv pull`, `tv list`, `tv rm`) and curated HuggingFace
//! model alias resolution with resumable downloads and `HF_ENDPOINT` mirror support.

use std::path::{Path, PathBuf};
use std::process::Command;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::{hex_lower, sha256_file};
use tensvode_model_jam::{
    PINNED_JAM_CODE_REPO, PINNED_JAM_CODE_REVISION, PINNED_JAM_FORMAT_VERSION,
    PINNED_JAM_ROBOTWIN_WEIGHTS_REPO, PINNED_JAM_WEIGHTS_REPO, PinnedJamProfileSpec,
    inspect_jam_pytorch_ckpt, lookup_pinned_jam_profile, lookup_pinned_jam_profile_by_ckpt,
};

/// Curated model catalog entry supporting short-name `tv pull <alias>`.
#[derive(Clone, Debug)]
pub struct CuratedModelSpec {
    pub alias: &'static str,
    pub repo_id: &'static str,
    pub files: &'static [&'static str],
    pub approx_gib: f32,
    pub min_ram_gb: usize,
    pub summary: &'static str,
}

/// Built-in catalog of verified models optimized for Tensvode.
pub const CURATED_MODELS: &[CuratedModelSpec] = &[
    CuratedModelSpec {
        alias: "inkling2-mini",
        repo_id: "unsloth/Inkling-2-Mini-GGUF",
        files: &["Inkling-2-Mini-UD-Q4_K_M.gguf", "config.json"],
        approx_gib: 15.5,
        min_ram_gb: 24,
        summary: "Looped 24->48-layer NVFP4 MoE (1M ctx, fits 32 GB Apple Silicon)",
    },
    CuratedModelSpec {
        alias: "qwen4-35b",
        repo_id: "unsloth/Qwen4-35B-A3B-GGUF",
        files: &[
            "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        ],
        approx_gib: 32.8,
        min_ram_gb: 32,
        summary: "Hybrid DeltaNet+GQA 256-expert MoE (154-212 tok/s on M5 Max; 32 GB via TV_LOW_MEM_32G=1)",
    },
    CuratedModelSpec {
        alias: "swift-qwen4-35b",
        repo_id: "bartowski/ukisai_Swift-Qwen4-35B-A3B-GGUF",
        files: &["ukisai_Swift-Qwen4-35B-A3B-Q4_K_M.gguf"],
        approx_gib: 33.6,
        min_ram_gb: 32,
        summary: "Reasoning-efficient Qwen4-35B-A3B (~50% fewer thinking tokens, native blk.40 MTP)",
    },
    CuratedModelSpec {
        alias: "clef-2",
        repo_id: "Cloudflare/clef-2",
        files: &[
            "config.json",
            "generation_config.json",
            "joint_head_config.json",
            "joint_head.safetensors",
            "model.safetensors.index.json",
            "tokenizer_config.json",
            "tiktoken.model",
        ],
        approx_gib: 70.0,
        min_ram_gb: 96,
        summary: "Cloudflare Clef-2 multimodal decision model (Qwen4-35B-A3B BF16 backbone + single-pass joint schema head)",
    },
    CuratedModelSpec {
        alias: "qwen2.5-0.5b",
        repo_id: "Qwen/Qwen2.5-0.5B-Instruct",
        files: &["config.json", "tokenizer.json", "model.safetensors"],
        approx_gib: 1.0,
        min_ram_gb: 4,
        summary: "Compact dense Qwen2.5 0.5B Instruct (503 tok/s resident Metal)",
    },
    CuratedModelSpec {
        alias: "smollm2-135m",
        repo_id: "HuggingFaceTB/SmolLM2-135M-Instruct",
        files: &["config.json", "tokenizer.json", "model.safetensors"],
        approx_gib: 0.3,
        min_ram_gb: 2,
        summary: "Ultra-fast 135M smoke-test model (674 tok/s resident Metal)",
    },
    CuratedModelSpec {
        alias: "jam-libero-small",
        repo_id: PINNED_JAM_WEIGHTS_REPO,
        files: &["checkpoint_manifest.json", "config.json", "model.ckpt"],
        approx_gib: 0.74,
        min_ram_gb: 4,
        summary: "Pinned JAM-LIBERO-Small EMA snapshot (b85d02a, 718 EMA tensors, 39.01M 384-D 6-layer standalone causal predictor)",
    },
    CuratedModelSpec {
        alias: "jam-robotwin-base",
        repo_id: PINNED_JAM_ROBOTWIN_WEIGHTS_REPO,
        files: &["checkpoint_manifest.json", "config.json", "model.ckpt"],
        approx_gib: 1.80,
        min_ram_gb: 6,
        summary: "Pinned JAM-RoboTwin-Base EMA snapshot (558a7f2, 875 EMA tensors, 155.94M 768-D 12-layer standalone causal predictor)",
    },
];

/// Four-state readiness diagnostic for JAM source snapshots & standalone components (`D03`, `F01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JamCacheReadiness {
    pub cache_key: String,
    pub cache_ready: bool,
    pub parseable: bool,
    pub bindable: bool,
    pub executable: bool,
    pub missing_files: Vec<String>,
    pub ckpt_bytes: Option<u64>,
    pub ckpt_sha256: Option<String>,
}

/// Computes the deterministic immutable cache directory slug `(repo, revision, profile, format_version)` (`D03`).
pub fn compute_jam_immutable_cache_slug(
    repo_id: &str,
    immutable_revision: &str,
    profile: &str,
    format_version: u32,
) -> CoreResult<String> {
    let rev = immutable_revision.trim().to_ascii_lowercase();
    if rev.len() != 40 || !rev.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(CoreError::Config(
            "JAM pull requires an immutable 40-hex commit revision (floating branch names are rejected)",
        ));
    }
    let repo_slug = normalize_cache_slug(repo_id)?;
    let prof_slug = normalize_cache_slug(profile)?;
    Ok(format!(
        "{repo_slug}--rev-{}--prof-{prof_slug}--fmt-v{format_version}",
        &rev[..12]
    ))
}

fn is_jam_repo_or_alias(spec: &str) -> bool {
    lookup_pinned_jam_profile(spec).is_some()
}

/// Inspects a local JAM cache or source directory, verifying `config.json`, `checkpoint_manifest.json`,
/// and full-file `model.ckpt` size + SHA-256 against pinned `JAM-LIBERO-Small` / `JAM-RoboTwin-Base`,
/// and separating `cache_ready`, `parseable`, `bindable`, and `executable` (`D03`, `F01`).
pub fn inspect_jam_cache_dir(dir: &Path, cache_key: &str) -> JamCacheReadiness {
    // Check if this is already a materialized standalone `tv-jam-predictor/v1` bundle.
    if dir.join("predictor.json").is_file() {
        let ok = tensvode_model_jam::verify_jam_predictor_bundle(dir).is_ok();
        let mut missing = Vec::new();
        for f in [
            "predictor.json",
            "predictor.safetensors",
            "tensor_index.json",
        ] {
            if !dir.join(f).is_file() {
                missing.push(f.to_string());
            }
        }
        return JamCacheReadiness {
            cache_key: cache_key.to_string(),
            cache_ready: missing.is_empty() && ok,
            parseable: dir.join("predictor.json").is_file(),
            bindable: ok,
            executable: ok,
            missing_files: missing,
            ckpt_bytes: None,
            ckpt_sha256: None,
        };
    }

    let required = ["config.json", "checkpoint_manifest.json", "model.ckpt"];
    let mut missing = Vec::new();
    for rel in required {
        let p = dir.join(rel);
        if !p.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
            missing.push(rel.to_string());
        }
    }
    let cfg_parseable = dir.join("config.json").is_file()
        && std::fs::read_to_string(dir.join("config.json"))
            .is_ok_and(|s| s.contains("\"JAM\"") || s.contains("\"jam\""));

    if !missing.is_empty() {
        return JamCacheReadiness {
            cache_key: cache_key.to_string(),
            cache_ready: false,
            parseable: cfg_parseable,
            bindable: false,
            executable: false,
            missing_files: missing,
            ckpt_bytes: None,
            ckpt_sha256: None,
        };
    }

    let ckpt_path = dir.join("model.ckpt");
    let Ok((ckpt_len, digest_bytes)) = sha256_file(&ckpt_path) else {
        return JamCacheReadiness {
            cache_key: cache_key.to_string(),
            cache_ready: false,
            parseable: cfg_parseable,
            bindable: false,
            executable: false,
            missing_files: vec!["model.ckpt (unreadable)".to_string()],
            ckpt_bytes: None,
            ckpt_sha256: None,
        };
    };
    let ckpt_hex = hex_lower(&digest_bytes);
    let matched_profile = lookup_pinned_jam_profile_by_ckpt(ckpt_len, &ckpt_hex);
    let exact_source_ok = matched_profile.is_some();
    let parsed_ckpt = if exact_source_ok {
        inspect_jam_pytorch_ckpt(&ckpt_path, true).ok()
    } else {
        None
    };
    let bindable = match (&parsed_ckpt, matched_profile) {
        (Some(p), Some(spec)) => {
            p.format_version == spec.format_version
                && p.ema_tensors
                    .keys()
                    .filter(|k| k.starts_with("predictor."))
                    .count()
                    == spec.predictor_tensor_count
        }
        _ => false,
    };
    let mut bad = Vec::new();
    if !exact_source_ok {
        bad.push(format!(
            "model.ckpt digest/size mismatch (got {ckpt_len} B sha256={ckpt_hex})"
        ));
    }
    JamCacheReadiness {
        cache_key: cache_key.to_string(),
        cache_ready: exact_source_ok && bindable,
        parseable: cfg_parseable && parsed_ckpt.is_some(),
        bindable,
        executable: false,
        missing_files: bad,
        ckpt_bytes: Some(ckpt_len),
        ckpt_sha256: Some(ckpt_hex),
    }
}

/// Returns the root local cache directory for pulled models (`$TV_MODELS_DIR` or
/// `~/.cache/tensvode/models`).
#[must_use]
pub fn models_cache_dir() -> PathBuf {
    if let Ok(raw) = std::env::var("TV_MODELS_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".cache")
                .join("tensvode")
                .join("models");
        }
    }
    std::env::temp_dir().join("tensvode-models")
}

/// Normalizes a user model reference (`inkling2-mini` or `org/repo:Q4_K_M`) into a safe
/// single-directory cache slug with no path traversal characters.
pub fn normalize_cache_slug(spec: &str) -> CoreResult<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(CoreError::Config("model reference must not be empty"));
    }
    let mut slug = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            slug.push(ch.to_ascii_lowercase());
        } else if ch == '/' || ch == ':' {
            slug.push('-');
        } else {
            return Err(CoreError::Config(
                "model reference contains unsupported characters",
            ));
        }
    }
    if slug.is_empty() || slug == "." || slug == ".." || slug.contains("..") {
        return Err(CoreError::Config("invalid model cache identifier"));
    }
    Ok(slug)
}

/// Resolves a CLI `--model` argument: returns an existing filesystem path directly, or looks
/// up a previously pulled model by alias or normalized slug inside `models_cache_dir()`.
#[must_use]
pub fn resolve_model_path(spec: &str) -> PathBuf {
    let direct = PathBuf::from(spec);
    if direct.exists() {
        return direct;
    }
    if let Some(jam_spec) = lookup_pinned_jam_profile(spec)
        && let Ok(jam_slug) = compute_jam_immutable_cache_slug(
            jam_spec.weights_repo,
            jam_spec.weights_revision,
            jam_spec.profile_id,
            jam_spec.format_version,
        )
    {
        let jam_dir = models_cache_dir().join(&jam_slug);
        if jam_dir.exists() {
            return jam_dir;
        }
    }
    if let Ok(slug) = normalize_cache_slug(spec) {
        let cached_dir = models_cache_dir().join(&slug);
        if cached_dir.exists() {
            return pick_model_entry(&cached_dir);
        }
    }
    direct
}

/// Resolves `spec` (direct path or cached alias/slug) and emits the corresponding
/// `sd.model-load-plan/1` (`tv.cache_hit` on cache hit, `tv.import` on direct import path).
pub fn resolve_model_with_sd_load_plan(
    spec: &str,
) -> CoreResult<(PathBuf, tensvode_engine_sdk::SdModelLoadPlan)> {
    let direct = PathBuf::from(spec);
    if direct.exists() {
        let stage = tensvode_engine_sdk::detect_initial_load_plan_lifecycle(&direct);
        let plan = tensvode_engine_sdk::build_sd_model_load_plan(&direct, None, stage, None)?;
        return Ok((direct, plan));
    }
    let slug = normalize_cache_slug(spec)?;
    let cached_dir = models_cache_dir().join(&slug);
    if !cached_dir.exists() {
        return Err(CoreError::IoError(format!(
            "model `{spec}` not found on disk or in local cache {}",
            cached_dir.display()
        )));
    }
    let entry = pick_model_entry(&cached_dir);
    let plan = tensvode_engine_sdk::build_sd_model_load_plan(
        &entry,
        None,
        tensvode_engine_sdk::SdLoadPlanLifecycle::CacheHit,
        None,
    )?;
    if let Ok(pretty) = plan.to_json_string_pretty() {
        let _ = std::fs::write(cached_dir.join("sd.model-load-plan.json"), pretty);
    }
    Ok((entry, plan))
}

fn pick_model_entry(dir: &Path) -> PathBuf {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return dir.to_path_buf();
    };
    let mut ggufs = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !name.starts_with("mmproj") && !name.starts_with("dspark") {
                ggufs.push(p);
            }
        }
    }
    if ggufs.len() == 1 {
        return ggufs.remove(0);
    }
    dir.to_path_buf()
}

/// Looks up a built-in curated alias (case-insensitive).
#[must_use]
pub fn find_curated_model(alias: &str) -> Option<&'static CuratedModelSpec> {
    let key = alias.trim().to_ascii_lowercase();
    CURATED_MODELS.iter().find(|m| m.alias == key)
}

/// Base HuggingFace endpoint (`$HF_ENDPOINT` or `https://huggingface.co`).
#[must_use]
pub fn hf_base_endpoint() -> String {
    if let Ok(ep) = std::env::var("HF_ENDPOINT") {
        let trimmed = ep.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    "https://huggingface.co".to_string()
}

/// Parses a HuggingFace `org/repo` or `org/repo:filter` spec into `(repo_id, optional_filter)`.
pub fn parse_hf_repo_spec(spec: &str) -> CoreResult<(String, Option<String>)> {
    let trimmed = spec.trim();
    let (repo_part, filter) = match trimmed.split_once(':') {
        Some((r, f)) if !f.trim().is_empty() => (r.trim(), Some(f.trim().to_string())),
        Some((r, _)) => (r.trim(), None),
        None => (trimmed, None),
    };
    let parts: Vec<&str> = repo_part.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(CoreError::Config(
            "expected a curated alias (e.g. `inkling2-mini`, `qwen4-35b`) or `org/repo[:quant]`",
        ));
    }
    Ok((format!("{}/{}", parts[0], parts[1]), filter))
}

/// Extracts `"path":"..."` entries from a HuggingFace `/api/models/<repo>/tree/main` JSON payload
/// without requiring external JSON crates.
pub fn extract_hf_tree_paths(json: &str) -> Vec<String> {
    let mut paths = Vec::new();
    let needle = "\"path\":\"";
    let mut cursor = 0_usize;
    while let Some(found) = json[cursor..].find(needle) {
        let start = cursor + found + needle.len();
        if let Some(end_rel) = json[start..].find('"') {
            let candidate = &json[start..start + end_rel];
            if !candidate.is_empty() && !candidate.contains("..") {
                paths.push(candidate.to_string());
            }
            cursor = start + end_rel + 1;
        } else {
            break;
        }
    }
    paths
}

/// Selects matching GGUF or SafeTensors files from a HuggingFace repository file listing.
pub fn select_repo_files(all_paths: &[String], filter: Option<&str>) -> CoreResult<Vec<String>> {
    let mut ggufs: Vec<String> = all_paths
        .iter()
        .filter(|p| {
            let low = p.to_ascii_lowercase();
            low.ends_with(".gguf") && !low.contains("mmproj") && !low.contains("dspark")
        })
        .cloned()
        .collect();

    if !ggufs.is_empty() {
        if let Some(f) = filter {
            let f_low = f.to_ascii_lowercase();
            ggufs.retain(|p| p.to_ascii_lowercase().contains(&f_low));
        } else {
            // Prefer UD-Q4_K_M or Q4_K_M when no explicit quantization filter is given.
            let q4: Vec<String> = ggufs
                .iter()
                .filter(|p| {
                    let low = p.to_ascii_lowercase();
                    low.contains("ud-q4_k_m") || low.contains("q4_k_m")
                })
                .cloned()
                .collect();
            if !q4.is_empty() {
                ggufs = q4;
            }
        }
        ggufs.sort();
        if ggufs.is_empty() {
            return Err(CoreError::Config(
                "no GGUF files in repository matched the requested quantization filter",
            ));
        }
        // Include root config.json if present for architecture metadata.
        if all_paths.iter().any(|p| p == "config.json") {
            ggufs.push("config.json".to_string());
        }
        return Ok(ggufs);
    }

    let has_safetensors = all_paths
        .iter()
        .any(|p| p.ends_with(".safetensors") || p.ends_with(".safetensors.index.json"));
    if has_safetensors {
        let mut hf_files: Vec<String> = all_paths
            .iter()
            .filter(|p| {
                p == &"config.json"
                    || p == &"tokenizer.json"
                    || p == &"tokenizer_config.json"
                    || p.ends_with(".safetensors")
                    || p.ends_with(".safetensors.index.json")
            })
            .cloned()
            .collect();
        hf_files.sort();
        return Ok(hf_files);
    }

    // D03 / F01: Support JAM PyTorch checkpoint snapshots (`config.json` + `checkpoint_manifest.json`
    // + `model.ckpt`), while strictly rejecting `config.json`-only metadata listings!
    let has_jam_ckpt = all_paths.iter().any(|p| p == "model.ckpt")
        && all_paths.iter().any(|p| p == "checkpoint_manifest.json")
        && all_paths.iter().any(|p| p == "config.json");
    if has_jam_ckpt {
        return Ok(vec![
            "checkpoint_manifest.json".to_string(),
            "config.json".to_string(),
            "model.ckpt".to_string(),
        ]);
    }

    Err(CoreError::Config(
        "repository does not contain supported GGUF, SafeTensors, or complete JAM checkpoint weight files",
    ))
}

fn fetch_hf_tree_paths(base_url: &str, repo_id: &str) -> CoreResult<Vec<String>> {
    let api_url = format!("{base_url}/api/models/{repo_id}/tree/main");
    let mut cmd = Command::new("curl");
    cmd.args(["-fsSL", "--max-time", "30", &api_url]);
    if let Ok(tok) = std::env::var("HF_TOKEN") {
        let t = tok.trim();
        if !t.is_empty() {
            cmd.args(["-H", &format!("Authorization: Bearer {t}")]);
        }
    }
    let output = cmd.output().map_err(|e| {
        CoreError::IoError(format!("failed to invoke curl for HuggingFace API: {e}"))
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(CoreError::IoError(format!(
            "HuggingFace API request failed for {repo_id}: {}",
            stderr.trim()
        )));
    }
    let body = String::from_utf8_lossy(&output.stdout);
    Ok(extract_hf_tree_paths(&body))
}

fn download_resumable_file(url: &str, dest_path: &Path) -> CoreResult<u64> {
    if dest_path.is_file() {
        let meta = std::fs::metadata(dest_path).map_err(|e| CoreError::IoError(e.to_string()))?;
        if meta.len() > 0 {
            return Ok(meta.len());
        }
    }
    if let Some(parent) = dest_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| CoreError::IoError(e.to_string()))?;
    }
    let part_path = PathBuf::from(format!("{}.part", dest_path.display()));
    let mut cmd = Command::new("curl");
    cmd.args([
        "-fL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-C",
        "-",
        "--progress-bar",
        "-o",
    ]);
    cmd.arg(&part_path);
    if let Ok(tok) = std::env::var("HF_TOKEN") {
        let t = tok.trim();
        if !t.is_empty() {
            cmd.args(["-H", &format!("Authorization: Bearer {t}")]);
        }
    }
    cmd.arg(url);

    let status = cmd
        .status()
        .map_err(|e| CoreError::IoError(format!("failed to invoke curl: {e}")))?;
    if !status.success() {
        return Err(CoreError::IoError(format!(
            "download failed for {url} (exit status {status})"
        )));
    }
    std::fs::rename(&part_path, dest_path).map_err(|e| CoreError::IoError(e.to_string()))?;
    let meta = std::fs::metadata(dest_path).map_err(|e| CoreError::IoError(e.to_string()))?;
    Ok(meta.len())
}

/// Pulls a curated alias (e.g., `inkling2-mini`, `qwen4-35b`, `jam-libero-small`) or HuggingFace
/// `org/repo[:quant]` into the local Tensvode model cache with resumable transfers.
pub fn run_cli_pull(spec: &str, with_extras: bool) -> CoreResult<String> {
    run_cli_pull_with_options(spec, with_extras, None, None)
}

/// Pulls a model with optional immutable `--revision <sha>` and `--profile <id>` (`D03`).
pub fn run_cli_pull_with_options(
    spec: &str,
    with_extras: bool,
    revision: Option<&str>,
    profile: Option<&str>,
) -> CoreResult<String> {
    if is_jam_repo_or_alias(spec) || profile.is_some_and(|p| lookup_pinned_jam_profile(p).is_some())
    {
        return run_cli_pull_jam_pinned(spec, revision, profile);
    }
    if let Some(rev) = revision
        && (rev.trim().len() != 40 || !rev.trim().chars().all(|c| c.is_ascii_hexdigit()))
    {
        return Err(CoreError::Config(
            "`--revision` must be an immutable 40-hex commit SHA",
        ));
    }
    let resolved_rev = revision.map(str::trim).unwrap_or("main");
    let base_url = hf_base_endpoint();
    let (mut slug, repo_id, mut files): (String, String, Vec<String>) =
        if let Some(curated) = find_curated_model(spec) {
            let mut list: Vec<String> = curated.files.iter().map(|s| (*s).to_string()).collect();
            if with_extras && curated.alias == "inkling2-mini" {
                list.push("dspark-Inkling-2-Mini-Q8_0.gguf".to_string());
                list.push("mmproj-F16.gguf".to_string());
            }
            (curated.alias.to_string(), curated.repo_id.to_string(), list)
        } else {
            let (repo, filter) = parse_hf_repo_spec(spec)?;
            let slug = normalize_cache_slug(spec)?;
            let tree = fetch_hf_tree_paths(&base_url, &repo)?;
            let selected = select_repo_files(&tree, filter.as_deref())?;
            (slug, repo, selected)
        };
    if let Some(rev) = revision {
        slug = format!("{slug}--rev-{}", &rev.trim().to_ascii_lowercase()[..12]);
    }
    if let Some(prof) = profile {
        let p_slug = normalize_cache_slug(prof)?;
        slug = format!("{slug}--prof-{p_slug}");
    }

    files.sort();
    files.dedup();
    let dest_dir = models_cache_dir().join(&slug);
    std::fs::create_dir_all(&dest_dir).map_err(|e| CoreError::IoError(e.to_string()))?;

    let all_cached = !files.is_empty()
        && files.iter().all(|rel| {
            dest_dir
                .join(rel)
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() > 0)
        });
    if all_cached {
        let total_cached: u64 = files
            .iter()
            .filter_map(|rel| dest_dir.join(rel).metadata().ok().map(|m| m.len()))
            .sum();
        let entry = pick_model_entry(&dest_dir);
        let plan_note = tensvode_engine_sdk::build_sd_model_load_plan(
            &entry,
            None,
            tensvode_engine_sdk::SdLoadPlanLifecycle::CacheHit,
            None,
        )
        .ok()
        .map(|plan| {
            if let Ok(pretty) = plan.to_json_string_pretty() {
                let _ = std::fs::write(dest_dir.join("sd.model-load-plan.json"), pretty);
            }
            format!(" plan_id={}", plan.plan_id)
        })
        .unwrap_or_default();
        let gib = (total_cached as f64) / (1024.0 * 1024.0 * 1024.0);
        return Ok(format!(
            "cache_hit={slug} repo={repo_id} files={} size_gib={gib:.2} path={}{plan_note}",
            files.len(),
            dest_dir.display()
        ));
    }

    let mut total_bytes = 0_u64;
    for rel_file in &files {
        let url = format!("{base_url}/{repo_id}/resolve/{resolved_rev}/{rel_file}");
        let target = dest_dir.join(rel_file);
        eprintln!("[tv pull] {repo_id}@{resolved_rev} -> {rel_file}");
        let sz = download_resumable_file(&url, &target)?;
        total_bytes = total_bytes.saturating_add(sz);
    }

    let manifest_body = format!(
        "slug={slug}\nrepo={repo_id}\nfiles={}\ntotal_bytes={total_bytes}\n",
        files.join(",")
    );
    let _ = std::fs::write(dest_dir.join("tensvode-pull.meta"), manifest_body);

    let entry = pick_model_entry(&dest_dir);
    let plan_note = tensvode_engine_sdk::build_sd_model_load_plan(
        &entry,
        None,
        tensvode_engine_sdk::SdLoadPlanLifecycle::Import,
        None,
    )
    .ok()
    .map(|plan| {
        if let Ok(pretty) = plan.to_json_string_pretty() {
            let _ = std::fs::write(dest_dir.join("sd.model-load-plan.json"), pretty);
        }
        format!(" plan_id={}", plan.plan_id)
    })
    .unwrap_or_default();

    let gib = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    Ok(format!(
        "pulled={slug} repo={repo_id} files={} size_gib={gib:.2} path={}{plan_note}",
        files.len(),
        dest_dir.display()
    ))
}

fn run_cli_pull_jam_pinned(
    spec: &str,
    revision: Option<&str>,
    profile: Option<&str>,
) -> CoreResult<String> {
    let target_spec: &PinnedJamProfileSpec = lookup_pinned_jam_profile(spec).ok_or(
        CoreError::Config(
            "JAM `--profile` is only valid for `Mengmouxu/JAM-LIBERO-Small` (`jam-libero-small`) or `Mengmouxu/JAM-RoboTwin-Base` (`jam-robotwin-base`)",
        ),
    )?;
    if let Some(prof) = profile
        && !prof.trim().eq_ignore_ascii_case(target_spec.profile_id)
    {
        return Err(CoreError::Config(
            "JAM `--profile` does not match requested JAM repository/alias",
        ));
    }
    let rev = revision
        .map(str::trim)
        .unwrap_or(target_spec.weights_revision);
    if !rev.eq_ignore_ascii_case(target_spec.weights_revision) {
        return Err(CoreError::Config(
            "unsupported JAM revision; only the pinned 40-hex snapshot revision for the selected JAM profile is accepted",
        ));
    }
    let slug = compute_jam_immutable_cache_slug(
        target_spec.weights_repo,
        target_spec.weights_revision,
        target_spec.profile_id,
        target_spec.format_version,
    )?;
    let root = models_cache_dir();
    let dest_dir = root.join(&slug);
    std::fs::create_dir_all(&dest_dir).map_err(|e| CoreError::IoError(e.to_string()))?;

    if target_spec.profile_id == "jam-libero-small" {
        let legacy_dir = root.join("mengmouxu-jam-libero-small");
        if legacy_dir.is_dir() && !dest_dir.join("config.json").is_file() {
            let leg_cfg = legacy_dir.join("config.json");
            if leg_cfg.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
                let _ = std::fs::copy(&leg_cfg, dest_dir.join("config.json"));
            }
        }
    }

    let check = inspect_jam_cache_dir(&dest_dir, &slug);
    if check.cache_ready {
        let total_cached: u64 = ["checkpoint_manifest.json", "config.json", "model.ckpt"]
            .iter()
            .filter_map(|rel| dest_dir.join(rel).metadata().ok().map(|m| m.len()))
            .sum();
        let gib = (total_cached as f64) / (1024.0 * 1024.0 * 1024.0);
        return Ok(format!(
            "cache_hit={slug} repo={} revision={} profile={} format_version={} files=3 size_gib={gib:.2} cache_ready=true parseable={} bindable={} executable={} path={}",
            target_spec.weights_repo,
            target_spec.weights_revision,
            target_spec.profile_id,
            target_spec.format_version,
            check.parseable,
            check.bindable,
            check.executable,
            dest_dir.display()
        ));
    }

    if !check.missing_files.is_empty() {
        eprintln!(
            "[tv pull] JAM cache incomplete for `{slug}`; repairing missing/unverified items: {}",
            check.missing_files.join(", ")
        );
    }

    let base_url = hf_base_endpoint();
    let files = ["checkpoint_manifest.json", "config.json", "model.ckpt"];
    for rel_file in files {
        let target = dest_dir.join(rel_file);
        let need_fetch = if rel_file == "model.ckpt" {
            !target.is_file()
                || sha256_file(&target)
                    .map(|(len, dig)| {
                        len != target_spec.ckpt_bytes || hex_lower(&dig) != target_spec.ckpt_sha256
                    })
                    .unwrap_or(true)
        } else {
            !target.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
        };
        if need_fetch {
            if target.is_file() {
                let _ = std::fs::remove_file(&target);
            }
            let url = format!(
                "{base_url}/{}/resolve/{}/{rel_file}",
                target_spec.weights_repo, target_spec.weights_revision
            );
            eprintln!(
                "[tv pull] {}@{} -> {rel_file}",
                target_spec.weights_repo, target_spec.weights_revision
            );
            let _ = download_resumable_file(&url, &target)?;
        }
    }

    let post = inspect_jam_cache_dir(&dest_dir, &slug);
    if !post.cache_ready || !post.bindable {
        return Err(CoreError::ArtifactVerify(
            "pulled JAM snapshot failed full-file byte/SHA-256 or predictor tensor binding check",
        ));
    }
    let total_bytes: u64 = files
        .iter()
        .filter_map(|rel| dest_dir.join(rel).metadata().ok().map(|m| m.len()))
        .sum();
    let prov = format!(
        "{{\n  \"cache_key\": \"{slug}\",\n  \"upstream_code_repo\": \"{PINNED_JAM_CODE_REPO}\",\n  \"upstream_code_revision\": \"{PINNED_JAM_CODE_REVISION}\",\n  \"upstream_weights_repo\": \"{}\",\n  \"upstream_weights_revision\": \"{}\",\n  \"profile\": \"{}\",\n  \"format_version\": {},\n  \"ckpt_bytes\": {},\n  \"ckpt_sha256\": \"{}\",\n  \"model_card_url\": \"{}\",\n  \"license_attribution\": \"{}\"\n}}\n",
        target_spec.weights_repo,
        target_spec.weights_revision,
        target_spec.profile_id,
        target_spec.format_version,
        target_spec.ckpt_bytes,
        target_spec.ckpt_sha256,
        target_spec.model_card_url,
        target_spec.license_note
    );
    let _ = std::fs::write(dest_dir.join("jam_source_provenance.json"), prov);
    let manifest_body = format!(
        "slug={slug}\nrepo={}\nrevision={}\nprofile={}\nformat_version={}\nfiles={}\ntotal_bytes={total_bytes}\nckpt_sha256={}\n",
        target_spec.weights_repo,
        target_spec.weights_revision,
        target_spec.profile_id,
        target_spec.format_version,
        files.join(","),
        target_spec.ckpt_sha256
    );
    let _ = std::fs::write(dest_dir.join("tensvode-pull.meta"), manifest_body);

    let gib = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    Ok(format!(
        "pulled={slug} repo={} revision={} profile={} format_version={PINNED_JAM_FORMAT_VERSION} files=3 size_gib={gib:.2} cache_ready=true parseable={} bindable={} executable={} path={}",
        target_spec.weights_repo,
        target_spec.weights_revision,
        target_spec.profile_id,
        post.parseable,
        post.bindable,
        post.executable,
        dest_dir.display()
    ))
}

fn dir_size_and_kind(dir: &Path) -> (u64, &'static str) {
    let mut bytes = 0_u64;
    let mut gguf_count = 0_usize;
    let mut st_count = 0_usize;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Ok(m) = entry.metadata() {
                    bytes = bytes.saturating_add(m.len());
                }
                match p.extension().and_then(|e| e.to_str()) {
                    Some("gguf") => gguf_count += 1,
                    Some("safetensors") => st_count += 1,
                    _ => {}
                }
            } else if p.is_dir() {
                let (sub_b, _) = dir_size_and_kind(&p);
                bytes = bytes.saturating_add(sub_b);
            }
        }
    }
    let kind = if gguf_count > 1 {
        "gguf-sharded"
    } else if gguf_count == 1 {
        "gguf"
    } else if st_count > 0 {
        "safetensors"
    } else {
        "directory"
    };
    (bytes, kind)
}

/// Lists all locally cached models and the built-in curated pull catalog.
pub fn run_cli_list() -> CoreResult<String> {
    let root = models_cache_dir();
    let mut out = String::new();
    out.push_str(&format!("Model cache: {}\n\n", root.display()));
    out.push_str("Local Models:\n");

    let mut local_entries: Vec<(String, u64, &'static str)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&root) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    let (bytes, kind) = dir_size_and_kind(&p);
                    local_entries.push((name.to_string(), bytes, kind));
                }
            }
        }
    }
    local_entries.sort_by(|a, b| a.0.cmp(&b.0));

    if local_entries.is_empty() {
        out.push_str("  (none — run `tv pull inkling2-mini` or `tv pull qwen4-35b`)\n");
    } else {
        for (name, bytes, kind) in local_entries {
            let gib = (bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            out.push_str(&format!("  - {name:<28} {gib:>6.2} GiB  [{kind}]\n"));
        }
    }

    out.push_str("\nCurated Aliases (`tv pull <alias>`):\n");
    for m in CURATED_MODELS {
        out.push_str(&format!(
            "  - {:<16} {:>5.1} GiB  (>= {:>2} GB RAM)  {} — {}\n",
            m.alias, m.approx_gib, m.min_ram_gb, m.repo_id, m.summary
        ));
    }
    Ok(out)
}

/// Removes a locally cached model directory by alias or cache slug.
pub fn run_cli_rm(spec: &str) -> CoreResult<String> {
    let slug = normalize_cache_slug(spec)?;
    let target = models_cache_dir().join(&slug);
    if !target.exists() {
        return Err(CoreError::Config("model not found in local cache"));
    }
    let (bytes, _) = dir_size_and_kind(&target);
    std::fs::remove_dir_all(&target).map_err(|e| CoreError::IoError(e.to_string()))?;
    let gib = (bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    Ok(format!("removed={slug} freed_gib={gib:.2}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_model_jam::{PINNED_JAM_PROFILE_ID, PINNED_JAM_WEIGHTS_REVISION};

    #[test]
    fn curated_aliases_and_slug_normalization_reject_traversal() {
        assert!(find_curated_model("inkling2-mini").is_some());
        assert!(find_curated_model("QWEN4-35B").is_some());
        assert_eq!(
            normalize_cache_slug("unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M").unwrap(),
            "unsloth-inkling-2-mini-gguf-ud-q4_k_m"
        );
        assert!(normalize_cache_slug("../etc/passwd").is_err());
        assert!(normalize_cache_slug("").is_err());
    }

    #[test]
    fn hf_tree_parser_and_quant_filter_select_expected_files() {
        let sample = r#"[{"type":"file","path":"README.md"},{"type":"file","path":"Inkling-2-Mini-UD-Q4_K_M.gguf"},{"type":"file","path":"Inkling-2-Mini-Q8_0.gguf"},{"type":"file","path":"mmproj-F16.gguf"},{"type":"file","path":"config.json"}]"#;
        let paths = extract_hf_tree_paths(sample);
        assert_eq!(paths.len(), 5);

        let default_sel = select_repo_files(&paths, None).unwrap();
        assert_eq!(
            default_sel,
            vec![
                "Inkling-2-Mini-UD-Q4_K_M.gguf".to_string(),
                "config.json".to_string()
            ]
        );

        let q8_sel = select_repo_files(&paths, Some("Q8_0")).unwrap();
        assert_eq!(
            q8_sel,
            vec![
                "Inkling-2-Mini-Q8_0.gguf".to_string(),
                "config.json".to_string()
            ]
        );
    }

    #[test]
    fn list_and_rm_operate_cleanly_on_isolated_cache_dir() {
        let tmp = std::env::temp_dir().join("tensvode_cli_model_registry_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let sample_dir = tmp.join("demo-model");
        std::fs::create_dir_all(&sample_dir).unwrap();
        std::fs::write(sample_dir.join("model.gguf"), vec![0_u8; 4096]).unwrap();

        let (sz, kind) = dir_size_and_kind(&sample_dir);
        assert_eq!(sz, 4096);
        assert_eq!(kind, "gguf");
        assert_eq!(pick_model_entry(&sample_dir), sample_dir.join("model.gguf"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn d03_rejects_config_only_repo_and_incomplete_jam_cache_and_floating_revisions() {
        // 1. F01 root-cause regression: a HuggingFace repo tree with ONLY `config.json` and no
        //    supported weights MUST fail closed instead of returning `files=1`!
        let config_only = vec!["README.md".to_string(), "config.json".to_string()];
        assert!(select_repo_files(&config_only, None).is_err());

        // 2. Complete JAM tree selects all 3 required files.
        let jam_tree = vec![
            "README.md".to_string(),
            "LICENSE-DINOv3.md".to_string(),
            "config.json".to_string(),
            "checkpoint_manifest.json".to_string(),
            "model.ckpt".to_string(),
        ];
        assert_eq!(
            select_repo_files(&jam_tree, None).unwrap(),
            vec![
                "checkpoint_manifest.json".to_string(),
                "config.json".to_string(),
                "model.ckpt".to_string(),
            ]
        );

        // 3. Immutable cache key rejects floating branch names (`main`) and accepts 40-hex SHA.
        assert!(
            compute_jam_immutable_cache_slug(
                PINNED_JAM_WEIGHTS_REPO,
                "main",
                PINNED_JAM_PROFILE_ID,
                2
            )
            .is_err()
        );
        let slug = compute_jam_immutable_cache_slug(
            PINNED_JAM_WEIGHTS_REPO,
            PINNED_JAM_WEIGHTS_REVISION,
            PINNED_JAM_PROFILE_ID,
            2,
        )
        .unwrap();
        assert!(slug.contains("--rev-b85d02a585c7--prof-jam-libero-small--fmt-v2"));

        // 4. Historical `config.json`-only directory reports `cache_ready = false` with explicit
        //    missing files (`checkpoint_manifest.json`, `model.ckpt`), NEVER a cache hit!
        let tmp = std::env::temp_dir().join(format!("tv_d03_jam_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("config.json"), r#"{"architecture":"JAM"}"#).unwrap();
        let st = inspect_jam_cache_dir(&tmp, &slug);
        assert!(!st.cache_ready);
        assert!(st.parseable);
        assert!(!st.bindable);
        assert!(!st.executable);
        assert_eq!(
            st.missing_files,
            vec![
                "checkpoint_manifest.json".to_string(),
                "model.ckpt".to_string()
            ]
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
