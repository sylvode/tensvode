//! `tensvode-cli-model` — `tv model`, `tv pull`, `tv list`, and `tv rm` model cache
//! management, manifest signature audit, and SafeTensors layout verification.

pub mod registry;
pub use registry::{
    CURATED_MODELS, CuratedModelSpec, find_curated_model, models_cache_dir, resolve_model_path,
    run_cli_list, run_cli_pull, run_cli_rm,
};

use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::create_tier0_engine;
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
    let bytes = std::fs::read(path).map_err(|e| CoreError::IoError(e.to_string()))?;
    verify_safetensors_bytes_cli(&bytes)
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
    }
}
