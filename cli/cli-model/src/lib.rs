//! `tensvode-cli-model` -- `tv model`, `tv pull`, `tv list`, `tv rm`, `tv connect`,
//! zero-copy Ollama discovery, manifest signature audit, and SafeTensors layout verification.

pub mod connect_clients;
pub mod ollama_discovery;
pub mod registry;

pub use connect_clients::{SUPPORTED_CONNECT_CLIENTS, format_connect_config};
pub use ollama_discovery::{
    DiscoveredOllamaModel, OLLAMA_MODEL_LAYER_MEDIA_TYPE, default_ollama_models_dir,
    discover_default_ollama_models, discover_ollama_models_in, resolve_ollama_manifest_gguf,
    resolve_ollama_ref_in,
};
pub use registry::{
    CURATED_MODELS, CuratedModelSpec, JamCacheReadiness, compute_jam_immutable_cache_slug,
    find_curated_model, inspect_jam_cache_dir, models_cache_dir, resolve_model_path,
    resolve_model_with_sd_load_plan, run_cli_list, run_cli_pull, run_cli_pull_with_options,
    run_cli_rm,
};

use std::path::{Path, PathBuf};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{
    RequestedMobileBackend, SdLoadPlanLifecycle, SdModelLoadPlan, build_sd_model_load_plan,
    compare_sd_report_json_with_load_plan, create_tier0_engine, detect_initial_load_plan_lifecycle,
    probe_local_model, probe_safetensors_dir, verify_regenerated_against_approved_plan,
};
use tensvode_loader_safetensors::ParsedSafeTensors;

#[must_use]
pub fn run_cli_model_info() -> String {
    let engine = create_tier0_engine();
    let cfg = engine.model_config();
    format!(
        "arch={} vocab={} hidden={} gqa_layers={} recurrent_layers={} max_window={} embedding_space={}",
        cfg.arch_id,
        cfg.vocab_size,
        cfg.hidden_dim,
        cfg.num_gqa_layers,
        cfg.num_recurrent_layers,
        cfg.max_context_window,
        cfg.embedding_space_id
    )
}

/// Verifies that an on-disk or in-memory SafeTensors byte buffer satisfies Tensvode
/// zero-hole contiguous data layout (`[0..data_len]` packed without unindexed padding holes).
pub fn verify_safetensors_bytes_cli(raw: &[u8]) -> CoreResult<String> {
    let parsed = ParsedSafeTensors::parse_and_validate(raw)?;
    Ok(format!(
        "safetensors_ok=true tensors={} data_offset={}",
        parsed.entries.len(),
        8_usize.saturating_add(parsed.header_len)
    ))
}

pub fn verify_safetensors_file_cli(path: &Path) -> CoreResult<String> {
    if path.is_dir() {
        let probe = probe_safetensors_dir(path)?;
        return Ok(format!(
            "safetensors_dir_ok=true shards={} total_bytes={} has_config={} mlx_quantized={} model_type={}",
            probe.shard_count,
            probe.total_disk_bytes,
            probe.has_config_json,
            probe.is_mlx_quantized,
            probe.detected_model_type
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| CoreError::IoError(e.to_string()))?;
    verify_safetensors_bytes_cli(&bytes)
}

/// Probes any local GGUF file, sharded GGUF directory, HuggingFace directory, or native MLX
/// 4-bit/8-bit Safetensors directory without materializing weight tensors.
pub fn probe_model_dir_cli(path: &Path) -> CoreResult<String> {
    if path.is_dir() {
        if let Ok(st) = probe_safetensors_dir(path) {
            if st.shard_count > 0 {
                return Ok(format!(
                    "format=safetensors mlx_quantized={} model_type={} shards={} disk_bytes={} has_config={}",
                    st.is_mlx_quantized,
                    st.detected_model_type,
                    st.shard_count,
                    st.total_disk_bytes,
                    st.has_config_json
                ));
            }
        }
    }
    let report = probe_local_model(path, RequestedMobileBackend::Auto, 0)?;
    Ok(format!(
        "format=gguf family={} arch={} shards={} tensor_bytes={} vocab={} layers={} experts={} active_backend={}",
        report.model_family.as_str(),
        report.architecture,
        report.shard_count,
        report.total_tensor_bytes,
        report.vocab_size,
        report.layer_count,
        report.expert_count,
        report.effective_backend.as_str()
    ))
}

/// CLI handler for `tv model load-plan <PATH_OR_ALIAS> [--stage import|cache_hit|hot_swap|rollback] [--adapter <DIR>] [--plan-id <ID>] [--out <FILE>]`.
pub fn run_cli_model_load_plan(args: &[String]) -> CoreResult<String> {
    let mut target_spec: Option<String> = None;
    let mut stage_opt: Option<SdLoadPlanLifecycle> = None;
    let mut adapter_opt: Option<PathBuf> = None;
    let mut plan_id_opt: Option<String> = None;
    let mut out_opt: Option<PathBuf> = None;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--stage" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or(CoreError::Config("expected stage name after `--stage`"))?;
                stage_opt = Some(SdLoadPlanLifecycle::parse_strict(raw)?);
            }
            "--adapter" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or(CoreError::Config("expected directory after `--adapter`"))?;
                adapter_opt = Some(PathBuf::from(raw));
            }
            "--plan-id" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or(CoreError::Config("expected string after `--plan-id`"))?;
                plan_id_opt = Some(raw.clone());
            }
            "--out" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or(CoreError::Config("expected file path after `--out`"))?;
                out_opt = Some(PathBuf::from(raw));
            }
            flag if flag.starts_with('-') => {
                return Err(CoreError::Config(
                    "unknown flag for `tv model load-plan`; expected `--stage`, `--adapter`, `--plan-id`, or `--out`",
                ));
            }
            pos => {
                if target_spec.is_some() {
                    return Err(CoreError::Config(
                        "unexpected extra positional argument for `tv model load-plan`",
                    ));
                }
                target_spec = Some(pos.to_string());
            }
        }
        i += 1;
    }

    let spec = target_spec.ok_or(CoreError::Config(
        "expected model path or cached alias after `tv model load-plan`",
    ))?;
    let direct = PathBuf::from(&spec);
    let (resolved_path, auto_stage) = if direct.exists() {
        let st = detect_initial_load_plan_lifecycle(&direct);
        (direct, st)
    } else {
        let p = resolve_model_path(&spec);
        if !p.exists() {
            return Err(CoreError::IoError(format!(
                "model target `{spec}` does not exist on disk or in local cache"
            )));
        }
        (p, SdLoadPlanLifecycle::CacheHit)
    };
    let stage = stage_opt.unwrap_or(auto_stage);
    let plan = build_sd_model_load_plan(
        &resolved_path,
        adapter_opt.as_deref(),
        stage,
        plan_id_opt.as_deref(),
    )?;
    let pretty = plan.to_json_string_pretty()?;
    if let Some(out_file) = out_opt {
        if let Some(parent) = out_file.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| CoreError::IoError(e.to_string()))?;
        }
        std::fs::write(&out_file, &pretty).map_err(|e| CoreError::IoError(e.to_string()))?;
    }
    Ok(pretty)
}

/// CLI handler for `tv model check-load-plan <PATH_OR_ALIAS> [--sd-report <REPORT.json>] [--approved-plan <PLAN.json>] [--stage ...] [--adapter <DIR>] [--enforce]`.
pub fn run_cli_model_check_load_plan(args: &[String]) -> CoreResult<String> {
    let mut target_spec: Option<String> = None;
    let mut stage_opt: Option<SdLoadPlanLifecycle> = None;
    let mut adapter_opt: Option<PathBuf> = None;
    let mut report_opt: Option<PathBuf> = None;
    let mut approved_opt: Option<PathBuf> = None;
    let mut enforce = false;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--stage" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or(CoreError::Config("expected stage name after `--stage`"))?;
                stage_opt = Some(SdLoadPlanLifecycle::parse_strict(raw)?);
            }
            "--adapter" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or(CoreError::Config("expected directory after `--adapter`"))?;
                adapter_opt = Some(PathBuf::from(raw));
            }
            "--sd-report" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or(CoreError::Config("expected path after `--sd-report`"))?;
                report_opt = Some(PathBuf::from(raw));
            }
            "--approved-plan" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or(CoreError::Config("expected path after `--approved-plan`"))?;
                approved_opt = Some(PathBuf::from(raw));
            }
            "--enforce" => {
                enforce = true;
            }
            flag if flag.starts_with('-') => {
                return Err(CoreError::Config(
                    "unknown flag for `tv model check-load-plan`; expected `--sd-report`, `--approved-plan`, `--stage`, `--adapter`, or `--enforce`",
                ));
            }
            pos => {
                if target_spec.is_some() {
                    return Err(CoreError::Config(
                        "unexpected extra positional argument for `tv model check-load-plan`",
                    ));
                }
                target_spec = Some(pos.to_string());
            }
        }
        i += 1;
    }

    if report_opt.is_none() && approved_opt.is_none() {
        return Err(CoreError::Config(
            "`tv model check-load-plan` requires `--sd-report <REPORT.json>` or `--approved-plan <PLAN.json>`",
        ));
    }
    let spec = target_spec.ok_or(CoreError::Config(
        "expected model path or alias after `tv model check-load-plan`",
    ))?;
    let direct = PathBuf::from(&spec);
    let (resolved_path, auto_stage) = if direct.exists() {
        let st = detect_initial_load_plan_lifecycle(&direct);
        (direct, st)
    } else {
        let p = resolve_model_path(&spec);
        if !p.exists() {
            return Err(CoreError::IoError(format!(
                "model target `{spec}` does not exist on disk or in local cache"
            )));
        }
        (p, SdLoadPlanLifecycle::CacheHit)
    };
    let stage = stage_opt.unwrap_or(auto_stage);
    let regenerated =
        build_sd_model_load_plan(&resolved_path, adapter_opt.as_deref(), stage, None)?;

    let cmp = if let Some(rep_path) = report_opt {
        let rep_raw =
            std::fs::read_to_string(&rep_path).map_err(|e| CoreError::IoError(e.to_string()))?;
        compare_sd_report_json_with_load_plan(&rep_raw, &regenerated)?
    } else {
        let app_path = approved_opt.ok_or(CoreError::Config("missing `--approved-plan` path"))?;
        let app_raw =
            std::fs::read_to_string(&app_path).map_err(|e| CoreError::IoError(e.to_string()))?;
        let approved = SdModelLoadPlan::from_json_str(&app_raw)?;
        verify_regenerated_against_approved_plan(&approved, &regenerated)
    };

    let pretty = cmp.to_json_string_pretty()?;
    if enforce && !cmp.is_eligible() {
        return Err(CoreError::ArtifactVerify(
            "model load plan rejected by pre-load verification (decision != eligible)",
        ));
    }
    Ok(pretty)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn model_cli_reports_tier0_architecture_and_verifies_contiguous_safetensors() {
        let info = run_cli_model_info();
        assert!(info.contains("arch=tv-micro-sec-hybrid"));

        let hdr = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut st = Vec::new();
        st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st.extend_from_slice(hdr);
        st.extend_from_slice(&1.0_f32.to_le_bytes());
        st.extend_from_slice(&2.0_f32.to_le_bytes());
        let res = verify_safetensors_bytes_cli(&st).unwrap();
        assert!(res.contains("tensors=1"));

        let tmp = std::env::temp_dir().join(format!(
            "tv_cli_mlx_probe_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("config.json"),
            r#"{"model_type":"qwen4","quantization":{"group_size":64,"bits":4}}"#,
        )
        .unwrap();
        std::fs::write(tmp.join("model.safetensors"), &st).unwrap();
        let probe_out = probe_model_dir_cli(&tmp).unwrap();
        assert!(probe_out.contains("format=safetensors"));
        assert!(probe_out.contains("mlx_quantized=true"));
        assert!(probe_out.contains("model_type=qwen4"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn reexported_ollama_discovery_and_connect_configs_work() {
        let cfg =
            format_connect_config("all", "http://127.0.0.1:8080", "local-qwen4", None).unwrap();
        assert!(cfg.contains("ANTHROPIC_BASE_URL"));
        assert!(cfg.contains("wire_api = \"responses\""));
        assert!(cfg.contains("@ai-sdk/openai-compatible"));
        assert!(
            cfg.contains(
                "tv serve --model <gguf> --alias local-qwen4 --host 127.0.0.1 --port 8080"
            )
        );
        assert!(format_connect_config("invalid", "http://127.0.0.1:8080", "m", None).is_err());

        let missing_root = std::env::temp_dir().join("tv_nonexistent_ollama_store_root_check");
        assert!(discover_ollama_models_in(&missing_root).is_empty());
        assert!(resolve_ollama_manifest_gguf(&missing_root.join("missing")).is_err());
    }
}
