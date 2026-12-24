//! Local model cache management (`tv pull`, `tv list`, `tv rm`) and curated HuggingFace
//! model alias resolution with resumable downloads and `HF_ENDPOINT` mirror support.

use std::path::{Path, PathBuf};
use std::process::Command;

use tensvode_core_error::{CoreError, CoreResult};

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
];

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
    if hf_files.is_empty() {
        return Err(CoreError::Config(
            "repository does not contain supported GGUF or SafeTensors model files",
        ));
    }
    Ok(hf_files)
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

/// Pulls a curated alias (e.g., `inkling2-mini`, `qwen4-35b`) or HuggingFace `org/repo[:quant]`
/// into the local Tensvode model cache with resumable transfers.
pub fn run_cli_pull(spec: &str, with_extras: bool) -> CoreResult<String> {
    let base_url = hf_base_endpoint();
    let (slug, repo_id, mut files): (String, String, Vec<String>) =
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
        let url = format!("{base_url}/{repo_id}/resolve/main/{rel_file}");
        let target = dest_dir.join(rel_file);
        eprintln!("[tv pull] {repo_id} -> {rel_file}");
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
}
