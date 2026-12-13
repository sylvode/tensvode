//! `tensvode-export-core` — Read-only atomic export orchestrator writing contiguous
//! `model.safetensors`, optional `model.gguf` & `model.tvpk` prepacked variants, `tv-manifest.json`,
//! and detached Ed25519 `tv-manifest.json.sig` without mutating training state.

use std::fs;
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_export_gguf::GgufV3Builder;
use tensvode_export_layout::{PrepackTargetSpec, build_prepacked_tvpk_variant};
use tensvode_export_manifest::{SignedManifestBundle, build_and_sign_manifest};
use tensvode_export_safetensors::serialize_contiguous_safetensors_f32;
use tensvode_export_strip::strip_and_audit_readonly;
use tensvode_finetune_merge::{LoraBranch, merge_lora_readonly};

#[derive(Clone, Debug)]
pub struct ExportRequest {
    pub model_family: String,
    pub key_id: String,
    pub embedding_space_id: String,
    pub classify_temperature: f32,
    pub anomaly_threshold: f32,
    pub signing_seed: [u8; 32],
}

/// Exports named tensors in read-only mode (never mutating `named_tensors`!) via atomic `.tmp` rename to `output_dir`.
pub fn export_signed_safetensors_directory(
    named_tensors: &[(String, Vec<usize>, Vec<f32>)],
    req: &ExportRequest,
    output_dir: &Path,
) -> CoreResult<SignedManifestBundle> {
    fs::create_dir_all(output_dir).map_err(|e| CoreError::IoError(e.to_string()))?;
    let (stripped, _audit) = strip_and_audit_readonly(named_tensors)?;
    let tuples: Vec<(String, Vec<usize>, Vec<f32>)> = stripped
        .into_iter()
        .map(|e| (e.name, e.shape, e.data_f32))
        .collect();
    let shard_bytes = serialize_contiguous_safetensors_f32(&tuples)?;
    let shard_name = "model.safetensors";
    let signed = build_and_sign_manifest(
        &req.model_family,
        &req.key_id,
        &req.embedding_space_id,
        req.classify_temperature,
        req.anomaly_threshold,
        shard_name,
        &shard_bytes,
        &req.signing_seed,
    );
    signed.self_verify_signature()?;

    write_atomic(&output_dir.join(shard_name), &shard_bytes)?;
    write_atomic(
        &output_dir.join("tv-manifest.json"),
        signed.canonical_json.as_bytes(),
    )?;
    write_atomic(
        &output_dir.join("tv-manifest.json.sig"),
        signed.detached_sig_hex.as_bytes(),
    )?;

    Ok(signed)
}

/// Complete multi-format read-only export: folds optional LoRA branch onto a target matrix without
/// mutating base tensors, writes signed `model.safetensors` + GGUF v3 `model.gguf` + hardware-prepacked `.tvpk`!
pub fn export_complete_multi_format_bundle(
    named_tensors: &[(String, Vec<usize>, Vec<f32>)],
    optional_lora: Option<(&str, usize, usize, &LoraBranch)>,
    prepack_spec: Option<&PrepackTargetSpec>,
    req: &ExportRequest,
    output_dir: &Path,
) -> CoreResult<SignedManifestBundle> {
    let mut folded_tensors: Vec<(String, Vec<usize>, Vec<f32>)> =
        Vec::with_capacity(named_tensors.len());
    for (name, shape, data) in named_tensors {
        if let Some((target_name, in_f, out_f, branch)) = optional_lora {
            if name == target_name {
                let merged = merge_lora_readonly(data, in_f, out_f, branch)?;
                folded_tensors.push((name.clone(), shape.clone(), merged));
                continue;
            }
        }
        folded_tensors.push((name.clone(), shape.clone(), data.clone()));
    }

    let signed = export_signed_safetensors_directory(&folded_tensors, req, output_dir)?;

    let (clean, _) = strip_and_audit_readonly(&folded_tensors)?;
    let mut gguf = GgufV3Builder::new();
    gguf.add_arch_and_vocab(&req.model_family, 4096, 128, 2, &[]);
    for entry in &clean {
        gguf.add_f32_tensor(&entry.name, entry.shape.clone(), &entry.data_f32)?;
    }
    let gguf_bytes = gguf.serialize()?;
    write_atomic(&output_dir.join("model.gguf"), &gguf_bytes)?;

    if let Some(spec) = prepack_spec {
        if let Some(mat) = clean.iter().find(|e| e.shape.len() == 2) {
            let tvpk =
                build_prepacked_tvpk_variant(&mat.data_f32, mat.shape[0], mat.shape[1], spec)?;
            write_atomic(&output_dir.join("model.tvpk"), &tvpk)?;
        }
    }

    Ok(signed)
}

fn write_atomic(dst: &Path, bytes: &[u8]) -> CoreResult<()> {
    let tmp = dst.with_extension("export.tmp");
    fs::write(&tmp, bytes).map_err(|e| CoreError::IoError(e.to_string()))?;
    fs::rename(&tmp, dst).map_err(|e| CoreError::IoError(e.to_string()))?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn exports_readonly_lora_merged_safetensors_gguf_and_16k_tvpk_atomically() {
        let dir = std::env::temp_dir().join("tensvode_export_core_multiformat_test");
        let _ = fs::remove_dir_all(&dir);

        let src = vec![
            (
                "blk.0.linear".to_string(),
                vec![2, 2],
                vec![1.0_f32, 0.0, 0.0, 1.0],
            ),
            ("optim.step".to_string(), vec![1], vec![10.0]),
        ];
        let src_snapshot = src.clone();
        let lora = LoraBranch::new("sec-lora", 1, 1.0, vec![0.5, -0.5], vec![1.0, 2.0]);
        let req = ExportRequest {
            model_family: "tv-micro-sec-hybrid".to_string(),
            key_id: "test-k1".to_string(),
            embedding_space_id: "sec-emb-v1".to_string(),
            classify_temperature: 1.0,
            anomaly_threshold: 0.7,
            signing_seed: [0x33_u8; 32],
        };
        let spec = PrepackTargetSpec::apple_silicon_16k();

        let bundle = export_complete_multi_format_bundle(
            &src,
            Some(("blk.0.linear", 2, 2, &lora)),
            Some(&spec),
            &req,
            &dir,
        )
        .unwrap();
        assert_eq!(src, src_snapshot);
        bundle.self_verify_signature().unwrap();
        assert!(dir.join("model.safetensors").exists());
        assert!(dir.join("model.gguf").exists());
        assert!(dir.join("model.tvpk").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
