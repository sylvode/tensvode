//! TV-06 artifact-consuming `export` and `verify`: binds parent model, run_id, tensor specs,
//! pre-export candidate probe outputs, and reloads strictly from disk (never falls back to Tier-0).

use std::fmt::Write as _;
use std::path::Path;

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_engine_sdk::{
    LoadedLoraAdapter, LoraAdapterBundle, MultiLoraAdapterBundle, compute_model_identity_receipt,
    compute_model_identity_receipt_with_any_lora, load_hf_engine_with_any_lora,
    load_local_model_engine,
};
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, sha256};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_state::MaterializedModelState;

use crate::rsi_json::{RsiJson, parse_json, write_escaped_str};
use crate::rsi_sft::{VersionedResumeCheckpoint, weights_sha256_hex};

pub const CANDIDATE_EXPORT_SCHEMA_V1: &str = "tv-candidate-export-v1";
pub const MAX_EXTERNAL_LORA_TOLERANCE: f64 = 1e-4;
pub const MAX_EXTERNAL_HEAD_TOLERANCE: f64 = 1e-5;
pub const MAX_EXTERNAL_MICRO_TOLERANCE: f64 = 1e-6;

#[derive(Clone, Debug)]
pub struct CandidateExportReport {
    pub artifact_id: String,
    pub artifact_kind: String,
    pub run_id: String,
    pub parent_base_sha256: String,
    pub candidate_sha256: String,
    pub out_dir: String,
    pub tolerance: f64,
}

#[derive(Clone, Debug)]
pub struct CandidateVerifyReport {
    pub artifact_id: String,
    pub artifact_kind: String,
    pub max_abs_diff: f64,
    pub tolerance: f64,
    pub probe_exact_match: bool,
    pub candidate_sha256: String,
}

/// Exports a trained candidate (`tv-lora-v1` adapter dir OR `TVCKPT17` checkpoint file) into a
/// self-contained deployable artifact directory with explicit tensor manifest and pre-export
/// probe outputs for independent-process verification.
pub fn export_candidate_artifact(
    candidate_path: &Path,
    base_model_dir: Option<&Path>,
    out_dir: &Path,
    run_id: &str,
    probe_prompt: &str,
) -> CoreResult<CandidateExportReport> {
    if !candidate_path.exists() {
        return Err(CoreError::IoError(format!(
            "candidate input does not exist: {}",
            candidate_path.display()
        )));
    }
    std::fs::create_dir_all(out_dir).map_err(|e| {
        CoreError::IoError(format!(
            "failed to create export dir {}: {e}",
            out_dir.display()
        ))
    })?;

    if candidate_path.is_dir() && candidate_path.join("tv-adapter-manifest.json").is_file() {
        let base_dir = base_model_dir.ok_or(CoreError::Config(
            "exporting a LoRA adapter candidate requires --base-model <hf-dir>",
        ))?;
        let mut adapter = LoraAdapterBundle::load_from_dir(candidate_path)?;
        let model_id = base_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("hf-model");
        let base_receipt = compute_model_identity_receipt(
            Some(base_dir),
            model_id,
            "hf-safetensors",
            Some(&adapter),
            Some(run_id),
        )?;

        // Compute pre-export probe logits directly on the adapted model.
        let probe_logits = compute_hf_probe_logits(base_dir, Some(candidate_path), probe_prompt)?;

        // Copy verified adapter into export directory.
        let adp_out = out_dir.join("adapter");
        adapter.save_to_dir(&adp_out)?;

        let a_sha = weights_sha256_hex(&adapter.lora_a);
        let b_sha = weights_sha256_hex(&adapter.lora_b);
        let probe_sha = weights_sha256_hex(&probe_logits);
        let tolerance = 1e-4_f64;

        let manifest = build_export_manifest_json(
            &adapter.artifact_id,
            "lora-adapter",
            run_id,
            model_id,
            &base_receipt.base_sha256,
            &adapter.adapter_sha256,
            &[
                (
                    format!("{}.lora_a", adapter.target_layer),
                    vec![adapter.in_features, adapter.rank],
                    "f32",
                    a_sha,
                ),
                (
                    format!("{}.lora_b", adapter.target_layer),
                    vec![adapter.rank, adapter.out_features],
                    "f32",
                    b_sha,
                ),
            ],
            probe_prompt,
            &probe_logits,
            &probe_sha,
            tolerance,
        );
        std::fs::write(
            out_dir.join("tv-candidate-manifest.json"),
            manifest.as_bytes(),
        )
        .map_err(|e| CoreError::IoError(e.to_string()))?;

        return Ok(CandidateExportReport {
            artifact_id: adapter.artifact_id,
            artifact_kind: "lora-adapter".to_string(),
            run_id: run_id.to_string(),
            parent_base_sha256: base_receipt.base_sha256,
            candidate_sha256: adapter.adapter_sha256,
            out_dir: out_dir.display().to_string(),
            tolerance,
        });
    }

    if candidate_path.is_dir() && candidate_path.join("tv-lora-v2-manifest.json").is_file() {
        let base_dir = base_model_dir.ok_or(CoreError::Config(
            "exporting a tv-lora-v2 adapter candidate requires --base-model <hf-dir>",
        ))?;
        let mut adapter = MultiLoraAdapterBundle::load_from_dir(candidate_path)?;
        let model_id = base_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("hf-model");
        let loaded_enum = LoadedLoraAdapter::V2(adapter.clone());
        let base_receipt = compute_model_identity_receipt_with_any_lora(
            Some(base_dir),
            model_id,
            "hf-safetensors",
            Some(&loaded_enum),
            Some(run_id),
        )?;

        let probe_logits = compute_hf_probe_logits(base_dir, Some(candidate_path), probe_prompt)?;

        let adp_out = out_dir.join("adapter");
        adapter.save_to_dir(&adp_out)?;

        let mut tensor_specs = Vec::with_capacity(adapter.targets.len() * 2);
        for t in &adapter.targets {
            tensor_specs.push((
                format!("{}.lora_a", t.canonical_key),
                vec![t.in_features, t.rank],
                "f32",
                weights_sha256_hex(&t.lora_a),
            ));
            tensor_specs.push((
                format!("{}.lora_b", t.canonical_key),
                vec![t.rank, t.out_features],
                "f32",
                weights_sha256_hex(&t.lora_b),
            ));
        }
        let probe_sha = weights_sha256_hex(&probe_logits);
        let tolerance = MAX_EXTERNAL_LORA_TOLERANCE;

        let manifest = build_export_manifest_json(
            &adapter.artifact_id,
            "lora-adapter-v2",
            run_id,
            model_id,
            &base_receipt.base_sha256,
            &adapter.bundle_sha256,
            &tensor_specs,
            probe_prompt,
            &probe_logits,
            &probe_sha,
            tolerance,
        );
        std::fs::write(
            out_dir.join("tv-candidate-manifest.json"),
            manifest.as_bytes(),
        )
        .map_err(|e| CoreError::IoError(e.to_string()))?;

        return Ok(CandidateExportReport {
            artifact_id: adapter.artifact_id,
            artifact_kind: "lora-adapter-v2".to_string(),
            run_id: run_id.to_string(),
            parent_base_sha256: base_receipt.base_sha256,
            candidate_sha256: adapter.bundle_sha256,
            out_dir: out_dir.display().to_string(),
            tolerance,
        });
    }

    // Otherwise treat candidate_path as a TVCKPT17/16 checkpoint file.
    // R13: Real SFT checkpoints (bound to a 64-hex base model SHA-256 or exported with --base-model)
    // MUST NEVER be labeled `micro-candidate`; export them under the dedicated `tv-head-v1` schema.
    let ckpt = VersionedResumeCheckpoint::load_verified(candidate_path, None, None)?;
    let raw_ckpt = std::fs::read(candidate_path).map_err(|e| CoreError::IoError(e.to_string()))?;
    let ckpt_sha = hex_lower(&sha256(&raw_ckpt));

    let micro_model_sha = hex_lower(&sha256(b"tensvode-micro-driver:v32-h8"));
    let is_real_sft_ckpt = base_model_dir.is_some()
        || (!ckpt.model_sha256.is_empty()
            && ckpt.model_sha256 != micro_model_sha
            && ckpt.schema_version >= 2);
    if is_real_sft_ckpt {
        let (parent_model_id, verified_base_sha) = if let Some(base_dir) = base_model_dir {
            let model_id = base_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("hf-model")
                .to_string();
            let base_receipt = compute_model_identity_receipt(
                Some(base_dir),
                &model_id,
                "hf-safetensors",
                None,
                Some(run_id),
            )?;
            if !ckpt.model_sha256.is_empty() && base_receipt.base_sha256 != ckpt.model_sha256 {
                return Err(CoreError::ArtifactVerify(
                    "SFT checkpoint model_sha256 does not match --base-model; refusing export",
                ));
            }
            (model_id, base_receipt.base_sha256)
        } else {
            ("hf-sft-base".to_string(), ckpt.model_sha256.clone())
        };

        // Write raw head-only tensor weights (no optimizer states or sampler cursor!).
        let mut head_bytes = Vec::new();
        let mut tensor_specs = Vec::new();
        let mut probe_vec = Vec::new();
        for (&pid, w) in &ckpt.inner.master_weights {
            let mut tb = Vec::with_capacity(w.len() * 4);
            for &val in w {
                if !val.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite SFT head weight; refusing export",
                    ));
                }
                tb.extend_from_slice(&val.to_bits().to_le_bytes());
            }
            head_bytes.extend_from_slice(&tb);
            tensor_specs.push((
                format!("lm_head.param_{}", pid.0),
                vec![w.len()],
                "f32",
                weights_sha256_hex(w),
            ));
            probe_vec.extend_from_slice(&deterministic_tensor_probe(w, probe_prompt));
        }
        if tensor_specs.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "SFT checkpoint contains zero parameter tensors",
            ));
        }
        let head_sha = hex_lower(&sha256(&head_bytes));
        std::fs::write(out_dir.join("head_weights.bin"), &head_bytes)
            .map_err(|e| CoreError::IoError(e.to_string()))?;

        let mut art_h = Sha256Stream::new();
        art_h.update(b"tv-head-v1:");
        art_h.update(head_sha.as_bytes());
        let artifact_id = format!("head-{}", &art_h.finalize_hex()[..12]);
        let probe_sha = weights_sha256_hex(&probe_vec);
        let tolerance = MAX_EXTERNAL_HEAD_TOLERANCE;

        let manifest = build_export_manifest_json(
            &artifact_id,
            "tv-head-v1",
            run_id,
            &parent_model_id,
            &verified_base_sha,
            &head_sha,
            &tensor_specs,
            probe_prompt,
            &probe_vec,
            &probe_sha,
            tolerance,
        );
        std::fs::write(
            out_dir.join("tv-candidate-manifest.json"),
            manifest.as_bytes(),
        )
        .map_err(|e| CoreError::IoError(e.to_string()))?;

        return Ok(CandidateExportReport {
            artifact_id,
            artifact_kind: "tv-head-v1".to_string(),
            run_id: run_id.to_string(),
            parent_base_sha256: verified_base_sha,
            candidate_sha256: head_sha,
            out_dir: out_dir.display().to_string(),
            tolerance,
        });
    }

    std::fs::write(out_dir.join("candidate.ckpt"), &raw_ckpt)
        .map_err(|e| CoreError::IoError(e.to_string()))?;

    let mut tensor_specs = Vec::new();
    let mut probe_vec = Vec::new();
    for (&pid, w) in &ckpt.inner.master_weights {
        tensor_specs.push((
            format!("param_{}", pid.0),
            vec![w.len()],
            "f32",
            weights_sha256_hex(w),
        ));
        // Deterministic linear probe projection over every parameter tensor.
        let proj = deterministic_tensor_probe(w, probe_prompt);
        probe_vec.extend_from_slice(&proj);
    }
    if tensor_specs.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "candidate checkpoint contains zero parameter tensors",
        ));
    }

    let mut art_h = Sha256Stream::new();
    art_h.update(b"micro-candidate:");
    art_h.update(ckpt_sha.as_bytes());
    let artifact_id = format!("cand-{}", &art_h.finalize_hex()[..12]);
    let probe_sha = weights_sha256_hex(&probe_vec);
    let tolerance = MAX_EXTERNAL_MICRO_TOLERANCE;

    let manifest = build_export_manifest_json(
        &artifact_id,
        "micro-candidate",
        run_id,
        "micro-driver",
        &ckpt.model_sha256,
        &ckpt_sha,
        &tensor_specs,
        probe_prompt,
        &probe_vec,
        &probe_sha,
        tolerance,
    );
    std::fs::write(
        out_dir.join("tv-candidate-manifest.json"),
        manifest.as_bytes(),
    )
    .map_err(|e| CoreError::IoError(e.to_string()))?;

    Ok(CandidateExportReport {
        artifact_id,
        artifact_kind: "micro-candidate".to_string(),
        run_id: run_id.to_string(),
        parent_base_sha256: ckpt.model_sha256,
        candidate_sha256: ckpt_sha,
        out_dir: out_dir.display().to_string(),
        tolerance,
    })
}

/// Strictly reloads an exported candidate artifact directory from disk and verifies tensor names,
/// shapes, SHA-256 digests, optional expected candidate reference match (A->A pass, A->B fail!),
/// and pre-export vs reloaded probe outputs within declared numerical tolerance.
///
/// NEVER falls back to `create_tier0_engine()`.
pub fn verify_exported_candidate(
    artifact_dir: &Path,
    base_model_dir: Option<&Path>,
    reference_candidate: Option<&Path>,
) -> CoreResult<CandidateVerifyReport> {
    let manifest_path = artifact_dir.join("tv-candidate-manifest.json");
    if !manifest_path.is_file() {
        return Err(CoreError::ArtifactVerify(
            "missing tv-candidate-manifest.json in artifact directory",
        ));
    }
    let raw = std::fs::read_to_string(&manifest_path)
        .map_err(|e| CoreError::IoError(format!("failed to read manifest: {e}")))?;
    let val = parse_json(&raw)?;

    let schema = val
        .get("schema_version")
        .and_then(RsiJson::as_str)
        .unwrap_or("");
    if schema != CANDIDATE_EXPORT_SCHEMA_V1 {
        return Err(CoreError::ArtifactVerify(
            "unsupported candidate export schema_version",
        ));
    }
    let artifact_id = val
        .get("artifact_id")
        .and_then(RsiJson::as_str)
        .ok_or(CoreError::ArtifactVerify("missing artifact_id"))?
        .to_string();
    let artifact_kind = val
        .get("artifact_kind")
        .and_then(RsiJson::as_str)
        .ok_or(CoreError::ArtifactVerify("missing artifact_kind"))?
        .to_string();
    let expected_base_sha = val
        .get("parent_base_sha256")
        .and_then(RsiJson::as_str)
        .unwrap_or("")
        .to_string();
    let expected_cand_sha = val
        .get("candidate_sha256")
        .and_then(RsiJson::as_str)
        .ok_or(CoreError::ArtifactVerify("missing candidate_sha256"))?
        .to_string();
    let tolerance = val
        .get("tolerance")
        .and_then(RsiJson::as_f64)
        .ok_or(CoreError::ArtifactVerify("missing numerical tolerance"))?;
    let probe_prompt = val
        .get("probe_prompt")
        .and_then(RsiJson::as_str)
        .ok_or(CoreError::ArtifactVerify("missing probe_prompt"))?;
    let expected_probe: Vec<f32> = val
        .get("probe_reference_outputs")
        .and_then(RsiJson::as_array)
        .ok_or(CoreError::ArtifactVerify("missing probe_reference_outputs"))?
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|x| x as f32)
                .ok_or(CoreError::ArtifactCorrupted("non-numeric probe output"))
        })
        .collect::<CoreResult<Vec<f32>>>()?;
    let tensor_arr = val
        .get("tensors")
        .and_then(RsiJson::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::ArtifactVerify("manifest contains zero tensors"))?;

    match artifact_kind.as_str() {
        "lora-adapter" => {
            if !tolerance.is_finite() || tolerance < 0.0 || tolerance > MAX_EXTERNAL_LORA_TOLERANCE
            {
                return Err(CoreError::ArtifactVerify(
                    "manifest tolerance exceeds external verifier ceiling for lora-adapter",
                ));
            }
            if tensor_arr.len() != 2 {
                return Err(CoreError::ArtifactVerify(
                    "unexpected tensor count in lora-adapter export manifest",
                ));
            }
            let base_dir = base_model_dir.ok_or(CoreError::Config(
                "verifying a lora-adapter artifact requires --base-model <hf-dir>",
            ))?;
            let adp_dir = artifact_dir.join("adapter");
            let adapter = LoraAdapterBundle::load_from_dir(&adp_dir)?;
            if adapter.adapter_sha256 != expected_cand_sha {
                return Err(CoreError::ArtifactVerify(
                    "reloaded LoRA adapter_sha256 does not match export manifest",
                ));
            }
            if let Some(ref_cand) = reference_candidate {
                let ref_adp = LoraAdapterBundle::load_from_dir(ref_cand)?;
                if ref_adp.adapter_sha256 != adapter.adapter_sha256 {
                    return Err(CoreError::ArtifactVerify(
                        "candidate mismatch: exported LoRA adapter differs from reference candidate",
                    ));
                }
            }
            verify_tensor_spec_entry(
                tensor_arr,
                &format!("{}.lora_a", adapter.target_layer),
                &[adapter.in_features, adapter.rank],
                &weights_sha256_hex(&adapter.lora_a),
            )?;
            verify_tensor_spec_entry(
                tensor_arr,
                &format!("{}.lora_b", adapter.target_layer),
                &[adapter.rank, adapter.out_features],
                &weights_sha256_hex(&adapter.lora_b),
            )?;

            let model_id = base_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("hf-model");
            let base_receipt = compute_model_identity_receipt(
                Some(base_dir),
                model_id,
                "hf-safetensors",
                Some(&adapter),
                None,
            )?;
            if base_receipt.base_sha256 != expected_base_sha {
                return Err(CoreError::ArtifactVerify(
                    "base model SHA-256 does not match exported parent_base_sha256",
                ));
            }

            let actual_probe = compute_hf_probe_logits(base_dir, Some(&adp_dir), probe_prompt)?;
            let max_diff = max_abs_diff(&expected_probe, &actual_probe)?;
            if max_diff > tolerance {
                return Err(CoreError::ArtifactVerify(
                    "reloaded LoRA candidate probe outputs diverged beyond tolerance",
                ));
            }
            Ok(CandidateVerifyReport {
                artifact_id,
                artifact_kind,
                max_abs_diff: max_diff,
                tolerance,
                probe_exact_match: max_diff <= 1e-6,
                candidate_sha256: adapter.adapter_sha256,
            })
        }
        "lora-adapter-v2" => {
            if !tolerance.is_finite() || tolerance < 0.0 || tolerance > MAX_EXTERNAL_LORA_TOLERANCE
            {
                return Err(CoreError::ArtifactVerify(
                    "manifest tolerance exceeds external verifier ceiling for lora-adapter-v2",
                ));
            }
            let base_dir = base_model_dir.ok_or(CoreError::Config(
                "verifying a lora-adapter-v2 artifact requires --base-model <hf-dir>",
            ))?;
            let adp_dir = artifact_dir.join("adapter");
            let adapter = MultiLoraAdapterBundle::load_from_dir(&adp_dir)?;
            if adapter.bundle_sha256 != expected_cand_sha {
                return Err(CoreError::ArtifactVerify(
                    "reloaded tv-lora-v2 bundle_sha256 does not match export manifest",
                ));
            }
            if tensor_arr.len() != adapter.targets.len() * 2 {
                return Err(CoreError::ArtifactVerify(
                    "unexpected tensor count in lora-adapter-v2 export manifest",
                ));
            }
            if let Some(ref_cand) = reference_candidate {
                let ref_adp = MultiLoraAdapterBundle::load_from_dir(ref_cand)?;
                if ref_adp.weights_sha256 != adapter.weights_sha256
                    || ref_adp.targets.len() != adapter.targets.len()
                {
                    return Err(CoreError::ArtifactVerify(
                        "candidate mismatch: exported tv-lora-v2 adapter differs from reference candidate",
                    ));
                }
            }
            for t in &adapter.targets {
                verify_tensor_spec_entry(
                    tensor_arr,
                    &format!("{}.lora_a", t.canonical_key),
                    &[t.in_features, t.rank],
                    &weights_sha256_hex(&t.lora_a),
                )?;
                verify_tensor_spec_entry(
                    tensor_arr,
                    &format!("{}.lora_b", t.canonical_key),
                    &[t.rank, t.out_features],
                    &weights_sha256_hex(&t.lora_b),
                )?;
            }

            let model_id = base_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("hf-model");
            let loaded_enum = LoadedLoraAdapter::V2(adapter.clone());
            let base_receipt = compute_model_identity_receipt_with_any_lora(
                Some(base_dir),
                model_id,
                "hf-safetensors",
                Some(&loaded_enum),
                None,
            )?;
            if base_receipt.base_sha256 != expected_base_sha {
                return Err(CoreError::ArtifactVerify(
                    "base model SHA-256 does not match exported parent_base_sha256",
                ));
            }

            let actual_probe = compute_hf_probe_logits(base_dir, Some(&adp_dir), probe_prompt)?;
            let max_diff = max_abs_diff(&expected_probe, &actual_probe)?;
            if max_diff > tolerance {
                return Err(CoreError::ArtifactVerify(
                    "reloaded tv-lora-v2 candidate probe outputs diverged beyond tolerance",
                ));
            }
            Ok(CandidateVerifyReport {
                artifact_id,
                artifact_kind,
                max_abs_diff: max_diff,
                tolerance,
                probe_exact_match: max_diff <= 1e-6,
                candidate_sha256: adapter.bundle_sha256,
            })
        }
        "tv-head-v1" => {
            if !tolerance.is_finite() || tolerance < 0.0 || tolerance > MAX_EXTERNAL_HEAD_TOLERANCE
            {
                return Err(CoreError::ArtifactVerify(
                    "manifest tolerance exceeds external verifier ceiling for tv-head-v1",
                ));
            }
            let head_path = artifact_dir.join("head_weights.bin");
            let raw_head = std::fs::read(&head_path)
                .map_err(|e| CoreError::IoError(format!("missing head_weights.bin: {e}")))?;
            let actual_sha = hex_lower(&sha256(&raw_head));
            if actual_sha != expected_cand_sha {
                return Err(CoreError::ArtifactCorrupted(
                    "head_weights.bin SHA-256 mismatch (tampered artifact)",
                ));
            }
            if let Some(base_dir) = base_model_dir {
                let model_id = base_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("hf-model");
                let base_receipt = compute_model_identity_receipt(
                    Some(base_dir),
                    model_id,
                    "hf-safetensors",
                    None,
                    None,
                )?;
                if !expected_base_sha.is_empty() && base_receipt.base_sha256 != expected_base_sha {
                    return Err(CoreError::ArtifactVerify(
                        "base model SHA-256 does not match exported tv-head-v1 parent_base_sha256",
                    ));
                }
            }
            let mut offset = 0_usize;
            let mut actual_probe = Vec::new();
            for t in tensor_arr {
                let shape = t
                    .get("shape")
                    .and_then(RsiJson::as_array)
                    .ok_or(CoreError::ArtifactVerify("missing tensor shape"))?;
                let dtype = t.get("dtype").and_then(RsiJson::as_str).unwrap_or("");
                if dtype != "f32" {
                    return Err(CoreError::ArtifactVerify(
                        "unsupported tensor dtype in tv-head-v1 manifest",
                    ));
                }
                let n_elems: usize = shape.iter().try_fold(1_usize, |acc, v| {
                    v.as_usize()
                        .and_then(|d| acc.checked_mul(d))
                        .ok_or(CoreError::ArtifactCorrupted("invalid tensor shape"))
                })?;
                let byte_len = n_elems
                    .checked_mul(4)
                    .ok_or(CoreError::ArtifactCorrupted("tensor byte size overflow"))?;
                let slice = raw_head
                    .get(offset..offset + byte_len)
                    .ok_or(CoreError::ArtifactCorrupted("truncated head_weights.bin"))?;
                offset += byte_len;
                let mut w = Vec::with_capacity(n_elems);
                for chunk in slice.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(CoreError::ArtifactCorrupted(
                            "non-finite float in head_weights.bin",
                        ));
                    }
                    w.push(v);
                }
                let exp_sha = t.get("sha256").and_then(RsiJson::as_str).unwrap_or("");
                if exp_sha != weights_sha256_hex(&w) {
                    return Err(CoreError::ArtifactCorrupted(
                        "reloaded tv-head-v1 tensor SHA-256 mismatch",
                    ));
                }
                actual_probe.extend_from_slice(&deterministic_tensor_probe(&w, probe_prompt));
            }
            if offset != raw_head.len() {
                return Err(CoreError::ArtifactCorrupted(
                    "unexpected trailing bytes in head_weights.bin",
                ));
            }
            let max_diff = max_abs_diff(&expected_probe, &actual_probe)?;
            if max_diff > tolerance {
                return Err(CoreError::ArtifactVerify(
                    "reloaded tv-head-v1 probe outputs diverged beyond tolerance",
                ));
            }
            Ok(CandidateVerifyReport {
                artifact_id,
                artifact_kind,
                max_abs_diff: max_diff,
                tolerance,
                probe_exact_match: max_diff <= 1e-6,
                candidate_sha256: actual_sha,
            })
        }
        "micro-candidate" => {
            if !tolerance.is_finite() || tolerance < 0.0 || tolerance > MAX_EXTERNAL_MICRO_TOLERANCE
            {
                return Err(CoreError::ArtifactVerify(
                    "manifest tolerance exceeds external verifier ceiling for micro-candidate",
                ));
            }
            let ckpt_path = artifact_dir.join("candidate.ckpt");
            let raw_ckpt = std::fs::read(&ckpt_path)
                .map_err(|e| CoreError::IoError(format!("missing candidate.ckpt: {e}")))?;
            let actual_sha = hex_lower(&sha256(&raw_ckpt));
            if actual_sha != expected_cand_sha {
                return Err(CoreError::ArtifactCorrupted(
                    "candidate.ckpt SHA-256 mismatch (tampered artifact)",
                ));
            }
            let ckpt = VersionedResumeCheckpoint::load_verified(&ckpt_path, None, None)?;
            if let Some(ref_cand) = reference_candidate {
                let ref_raw = std::fs::read(ref_cand).map_err(|e| {
                    CoreError::IoError(format!("failed to read reference candidate: {e}"))
                })?;
                let ref_sha = hex_lower(&sha256(&ref_raw));
                if ref_sha != actual_sha {
                    return Err(CoreError::ArtifactVerify(
                        "candidate mismatch: exported artifact differs from reference candidate",
                    ));
                }
            }
            let mut actual_probe = Vec::new();
            for (&pid, w) in &ckpt.inner.master_weights {
                verify_tensor_spec_entry(
                    tensor_arr,
                    &format!("param_{}", pid.0),
                    &[w.len()],
                    &weights_sha256_hex(w),
                )?;
                actual_probe.extend_from_slice(&deterministic_tensor_probe(w, probe_prompt));
            }
            if tensor_arr.len() != ckpt.inner.master_weights.len() {
                return Err(CoreError::ArtifactVerify(
                    "missing or extra tensors relative to export manifest",
                ));
            }
            let max_diff = max_abs_diff(&expected_probe, &actual_probe)?;
            if max_diff > tolerance {
                return Err(CoreError::ArtifactVerify(
                    "reloaded candidate probe outputs diverged beyond tolerance",
                ));
            }
            Ok(CandidateVerifyReport {
                artifact_id,
                artifact_kind,
                max_abs_diff: max_diff,
                tolerance,
                probe_exact_match: max_diff <= 1e-6,
                candidate_sha256: actual_sha,
            })
        }
        _ => Err(CoreError::ArtifactVerify("unknown candidate artifact_kind")),
    }
}

/// Computes top-32 deterministic last-token logits slice for a HuggingFace model (base or +LoRA).
pub fn compute_hf_probe_logits(
    base_dir: &Path,
    adapter_dir: Option<&Path>,
    probe_prompt: &str,
) -> CoreResult<Vec<f32>> {
    let engine = match adapter_dir {
        Some(adp) => load_hf_engine_with_any_lora(base_dir, adp)?.0,
        None => load_local_model_engine(base_dir)?,
    };
    let tok_bytes = std::fs::read(base_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let enc = tokenizer.encode_bytes(probe_prompt.as_bytes(), None)?;
    if enc.tokens.is_empty() {
        return Err(CoreError::Config("probe_prompt tokenized to zero tokens"));
    }
    let model = engine.model();
    let backend: Box<dyn ComputeBackend> = {
        #[cfg(feature = "cpu")]
        {
            Box::new(tensvode_cpu_core::CpuBackend::new(4))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Box::new(tensvode_engine_sdk::PortableScalarBackend::new())
        }
    };
    let mut ctx = ExecutionContext::eager();
    let empty_state = MaterializedModelState::empty(
        model.gqa_blocks.len(),
        model.recurrent_blocks.len(),
        model.config.hidden_dim,
    );
    let toks: Vec<TokenId> = enc.tokens;
    let fwd = model.forward_causal_staged(&toks, &empty_state, None, backend.as_ref(), &mut ctx)?;
    let vocab = fwd.vocab_size;
    let last_row = &fwd.lm_logits[(fwd.step_len - 1) * vocab..fwd.step_len * vocab];
    // R13: Cover both leading logits AND full-vocab deterministic projections so tampering ANY
    // vocab index (>= 64) invalidates the probe digest and verification check.
    let mut probe: Vec<f32> = last_row.iter().take(64).copied().collect();
    probe.extend_from_slice(&deterministic_tensor_probe(last_row, probe_prompt));
    Ok(probe)
}

fn deterministic_tensor_probe(w: &[f32], prompt: &str) -> Vec<f32> {
    let seed = sha256(prompt.as_bytes());
    let mut out = vec![0.0_f32; 8];
    for (o, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (i, &val) in w.iter().enumerate() {
            let b = seed[(i + o) % 32];
            let coeff = (f64::from(b) / 127.5) - 1.0;
            acc += f64::from(val) * coeff;
        }
        *slot = (acc / (w.len().max(1) as f64).sqrt()) as f32;
    }
    out
}

fn verify_tensor_spec_entry(
    tensor_arr: &[RsiJson],
    expected_name: &str,
    expected_shape: &[usize],
    actual_sha: &str,
) -> CoreResult<()> {
    let entry = tensor_arr
        .iter()
        .find(|t| t.get("name").and_then(RsiJson::as_str) == Some(expected_name))
        .ok_or(CoreError::ArtifactVerify(
            "expected tensor missing from export manifest",
        ))?;
    let shape_ok = entry
        .get("shape")
        .and_then(RsiJson::as_array)
        .is_some_and(|arr| {
            arr.len() == expected_shape.len()
                && arr
                    .iter()
                    .zip(expected_shape.iter())
                    .all(|(v, &d)| v.as_usize() == Some(d))
        });
    if !shape_ok {
        return Err(CoreError::ArtifactVerify(
            "tensor shape in export manifest does not match reloaded tensor",
        ));
    }
    let dtype = entry.get("dtype").and_then(RsiJson::as_str).unwrap_or("");
    if dtype != "f32" {
        return Err(CoreError::ArtifactVerify(
            "unexpected tensor dtype in export manifest",
        ));
    }
    let exp_sha = entry.get("sha256").and_then(RsiJson::as_str).unwrap_or("");
    if exp_sha != actual_sha {
        return Err(CoreError::ArtifactCorrupted(
            "reloaded tensor SHA-256 does not match export manifest",
        ));
    }
    Ok(())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> CoreResult<f64> {
    if a.len() != b.len() {
        return Err(CoreError::ArtifactVerify(
            "probe output vector length mismatch",
        ));
    }
    Ok(a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
        .fold(0.0_f64, f64::max))
}

#[allow(clippy::too_many_arguments)]
fn build_export_manifest_json(
    artifact_id: &str,
    artifact_kind: &str,
    run_id: &str,
    parent_model_id: &str,
    parent_base_sha256: &str,
    candidate_sha256: &str,
    tensors: &[(String, Vec<usize>, &str, String)],
    probe_prompt: &str,
    probe_outputs: &[f32],
    probe_sha256: &str,
    tolerance: f64,
) -> String {
    let mut out = String::with_capacity(1024);
    out.push('{');
    push_s(&mut out, "schema_version", CANDIDATE_EXPORT_SCHEMA_V1, true);
    push_s(&mut out, "artifact_id", artifact_id, false);
    push_s(&mut out, "artifact_kind", artifact_kind, false);
    let loadable_by: &[&str] = match artifact_kind {
        "lora-adapter" | "lora-adapter-v2" | "tv-head-v1" => &[
            "tv serve --adapter",
            "tv-train eval --adapter",
            "tv-train verify",
        ],
        _ => &["tv-train verify"],
    };
    out.push_str(",\"loadable_by\":[");
    for (i, consumer) in loadable_by.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_escaped_str(&mut out, consumer);
    }
    out.push(']');
    push_s(&mut out, "run_id", run_id, false);
    push_s(&mut out, "parent_model_id", parent_model_id, false);
    push_s(&mut out, "parent_base_sha256", parent_base_sha256, false);
    push_s(&mut out, "candidate_sha256", candidate_sha256, false);
    let _ = write!(out, ",\"tolerance\":{tolerance}");
    push_s(&mut out, "probe_prompt", probe_prompt, false);
    push_s(&mut out, "probe_sha256", probe_sha256, false);
    out.push_str(",\"probe_reference_outputs\":[");
    for (i, &v) in probe_outputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push_str("],\"tensors\":[");
    for (i, (name, shape, dtype, sha)) in tensors.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        push_s(&mut out, "name", name, true);
        out.push_str(",\"shape\":[");
        for (j, d) in shape.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(out, "{d}");
        }
        out.push(']');
        push_s(&mut out, "dtype", dtype, false);
        push_s(&mut out, "sha256", sha, false);
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn push_s(out: &mut String, k: &str, v: &str, first: bool) {
    if !first {
        out.push(',');
    }
    write_escaped_str(out, k);
    out.push(':');
    write_escaped_str(out, v);
}
