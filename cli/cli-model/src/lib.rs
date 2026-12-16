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
    CURATED_MODELS, CuratedModelSpec, find_curated_model, models_cache_dir, resolve_model_path,
    run_cli_list, run_cli_pull, run_cli_rm,
};

use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{
    RequestedMobileBackend, create_tier0_engine, probe_local_model, probe_safetensors_dir,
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
