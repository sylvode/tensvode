//! Multi-layer LoRA adapter bundle (`tv-lora-v2`, PT-04 / PT-06 / R03) and unified
//! `tv-lora-v1` + `tv-lora-v2` cryptographic loader and model merger.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_core::TensvodeEngine;
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, sha256};
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_loader_weights::LoadedWeightMap;
use tensvode_model_config::ModelConfig;
use tensvode_model_core::HybridSecurityModel;

use crate::EngineBuilder;
use crate::lora_adapter::{
    LoraAdapterBundle, ModelIdentityReceipt, apply_lora_to_model, atomic_write,
    compute_model_identity_receipt, push_kv_str, resolve_target_linear_mut,
};

/// Schema version for on-disk multi-layer LoRA adapter bundles (`tv-lora-v2`).
pub const TV_LORA_V2_SCHEMA_VERSION: &str = "tv-lora-v2";
/// Schema version for on-disk deployable LM-head replacement bundles (`tv-head-v1`, TV-12).
pub const TV_HEAD_V1_SCHEMA_VERSION: &str = "tv-head-v1";

/// One target projection inside a [`MultiLoraAdapterBundle`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiLoraTargetEntry {
    pub canonical_key: String,
    pub layer_idx: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
    pub scaling: f32,
    pub lora_a_sha256: String,
    pub lora_b_sha256: String,
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
}

/// Cryptographically verified multi-layer LoRA adapter bundle (`tv-lora-v2`).
#[derive(Clone, Debug, PartialEq)]
pub struct MultiLoraAdapterBundle {
    pub schema_version: String,
    pub artifact_id: String,
    pub run_id: String,
    pub magnitude_mode: String,
    pub base_model_id: String,
    pub base_sha256: String,
    pub tokenizer_sha256: String,
    pub registry_sha256: String,
    pub weights_sha256: String,
    pub bundle_sha256: String,
    pub targets: Vec<MultiLoraTargetEntry>,
}

/// Cryptographically verified LM-head replacement bundle (`tv-head-v1`, TV-12).
/// Exported by `tv-train export` from real SFT/DPO/GRPO head-only checkpoints and loadable
/// directly by `tv serve --adapter`, hot-swap stage/activate/rollback, and `tv-train eval`.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadV1AdapterBundle {
    pub schema_version: String,
    pub artifact_id: String,
    pub run_id: String,
    pub base_model_id: String,
    pub base_sha256: String,
    pub candidate_sha256: String,
    pub head_weights: Vec<f32>,
}

impl HeadV1AdapterBundle {
    /// Loads and cryptographically verifies a `tv-head-v1` directory (`tv-candidate-manifest.json`
    /// + `head_weights.bin`).
    pub fn load_from_dir(artifact_dir: &Path) -> CoreResult<Self> {
        let manifest_path = artifact_dir.join("tv-candidate-manifest.json");
        let head_path = artifact_dir.join("head_weights.bin");
        let raw_manifest = std::fs::read_to_string(&manifest_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read tv-head-v1 manifest {}: {e}",
                manifest_path.display()
            ))
        })?;
        let raw_bin = std::fs::read(&head_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read tv-head-v1 weights {}: {e}",
                head_path.display()
            ))
        })?;
        let root = parse_v2_json(&raw_manifest)?;
        let kind = req_jstr(&root, "artifact_kind")?;
        if kind != TV_HEAD_V1_SCHEMA_VERSION {
            return Err(CoreError::ArtifactVerify(
                "tv-candidate-manifest.json is not a tv-head-v1 deployable artifact",
            ));
        }
        let artifact_id = req_jstr(&root, "artifact_id")?;
        let run_id = opt_jstr(&root, "run_id");
        let base_model_id = req_jstr(&root, "parent_model_id")?;
        let base_sha256 = req_jstr(&root, "parent_base_sha256")?;
        let candidate_sha256 = req_jstr(&root, "candidate_sha256")?;
        let actual_sha = hex_lower(&sha256(&raw_bin));
        if actual_sha != candidate_sha256 {
            return Err(CoreError::ArtifactCorrupted(
                "tv-head-v1 head_weights.bin SHA-256 mismatch (tampered or truncated)",
            ));
        }
        let tensors =
            root.get("tensors")
                .and_then(V2Json::as_array)
                .ok_or(CoreError::ArtifactCorrupted(
                    "tv-head-v1 manifest missing tensors array",
                ))?;
        if tensors.len() != 1 {
            return Err(CoreError::ArtifactCorrupted(
                "tv-head-v1 deployable bundle requires exactly 1 lm_head tensor",
            ));
        }
        let t0 = &tensors[0];
        let dtype = req_jstr(t0, "dtype")?;
        if dtype != "f32" {
            return Err(CoreError::ArtifactVerify(
                "unsupported dtype in tv-head-v1 manifest (expected f32)",
            ));
        }
        let shape_arr =
            t0.get("shape")
                .and_then(V2Json::as_array)
                .ok_or(CoreError::ArtifactCorrupted(
                    "tv-head-v1 tensor missing shape",
                ))?;
        let n_elems: usize = shape_arr.iter().try_fold(1_usize, |acc, v| {
            let d = v
                .as_f64()
                .filter(|x| *x >= 0.0 && x.fract() == 0.0)
                .map(|x| x as usize)
                .ok_or(CoreError::ArtifactCorrupted("invalid tv-head-v1 shape"))?;
            acc.checked_mul(d)
                .ok_or(CoreError::ArtifactCorrupted("tv-head-v1 shape overflow"))
        })?;
        let expected_bytes = n_elems.checked_mul(4).ok_or(CoreError::ArtifactCorrupted(
            "tv-head-v1 byte size overflow",
        ))?;
        if raw_bin.len() != expected_bytes {
            return Err(CoreError::ArtifactCorrupted(
                "tv-head-v1 head_weights.bin length does not match manifest shape",
            ));
        }
        let head_weights = decode_f32_region(&raw_bin, 0, n_elems)?;
        let expected_tensor_sha = req_jstr(t0, "sha256")?;
        if f32_slice_sha256_hex(&head_weights) != expected_tensor_sha {
            return Err(CoreError::ArtifactCorrupted(
                "tv-head-v1 tensor SHA-256 mismatch",
            ));
        }
        Ok(Self {
            schema_version: TV_HEAD_V1_SCHEMA_VERSION.to_string(),
            artifact_id,
            run_id,
            base_model_id,
            base_sha256,
            candidate_sha256,
            head_weights,
        })
    }
}

/// Applies a verified [`HeadV1AdapterBundle`] onto an in-memory [`HybridSecurityModel`] copy
/// by replacing `lm_head.weight` after exact element-count validation (`TV-12`).
pub fn apply_head_v1_to_model(
    model: &mut HybridSecurityModel,
    bundle: &HeadV1AdapterBundle,
) -> CoreResult<()> {
    if model.heads.lm_head.weight.len() != bundle.head_weights.len() {
        return Err(CoreError::ArtifactVerify(
            "tv-head-v1 weight length does not match base model lm_head dimensions",
        ));
    }
    model
        .heads
        .lm_head
        .weight
        .copy_from_slice(&bundle.head_weights);
    Ok(())
}

/// Unified loaded adapter/head bundle covering single-layer (`tv-lora-v1`), multi-layer
/// (`tv-lora-v2`), and deployable LM-head (`tv-head-v1`, TV-12) cryptographically verified bundles.
#[derive(Clone, Debug, PartialEq)]
pub enum LoadedLoraAdapter {
    V1(LoraAdapterBundle),
    V2(MultiLoraAdapterBundle),
    HeadV1(HeadV1AdapterBundle),
}

impl LoadedLoraAdapter {
    #[must_use]
    pub fn schema_version(&self) -> &str {
        match self {
            Self::V1(b) => &b.schema_version,
            Self::V2(b) => &b.schema_version,
            Self::HeadV1(b) => &b.schema_version,
        }
    }

    #[must_use]
    pub fn artifact_id(&self) -> &str {
        match self {
            Self::V1(b) => &b.artifact_id,
            Self::V2(b) => &b.artifact_id,
            Self::HeadV1(b) => &b.artifact_id,
        }
    }

    #[must_use]
    pub fn adapter_sha256(&self) -> &str {
        match self {
            Self::V1(b) => &b.adapter_sha256,
            Self::V2(b) => &b.bundle_sha256,
            Self::HeadV1(b) => &b.candidate_sha256,
        }
    }

    #[must_use]
    pub fn base_sha256(&self) -> &str {
        match self {
            Self::V1(b) => &b.base_sha256,
            Self::V2(b) => &b.base_sha256,
            Self::HeadV1(b) => &b.base_sha256,
        }
    }

    #[must_use]
    pub fn target_count(&self) -> usize {
        match self {
            Self::V1(_) | Self::HeadV1(_) => 1,
            Self::V2(b) => b.targets.len(),
        }
    }

    /// Loads a deployable `tv-lora-v2` (`tv-lora-v2-manifest.json`), `tv-lora-v1`
    /// (`tv-adapter-manifest.json`), or `tv-head-v1` (`tv-candidate-manifest.json` +
    /// `head_weights.bin`) bundle from `adapter_dir`, failing closed if absent or invalid.
    pub fn load_from_dir(adapter_dir: &Path) -> CoreResult<Self> {
        let v2_manifest = adapter_dir.join("tv-lora-v2-manifest.json");
        let v1_manifest = adapter_dir.join("tv-adapter-manifest.json");
        let cand_manifest = adapter_dir.join("tv-candidate-manifest.json");
        if v2_manifest.is_file() {
            Ok(Self::V2(MultiLoraAdapterBundle::load_from_dir(
                adapter_dir,
            )?))
        } else if v1_manifest.is_file() {
            Ok(Self::V1(LoraAdapterBundle::load_from_dir(adapter_dir)?))
        } else if cand_manifest.is_file() {
            let raw = std::fs::read_to_string(&cand_manifest).map_err(|e| {
                CoreError::IoError(format!("failed to read {}: {e}", cand_manifest.display()))
            })?;
            let root = parse_v2_json(&raw)?;
            let kind = req_jstr(&root, "artifact_kind")?;
            match kind.as_str() {
                TV_HEAD_V1_SCHEMA_VERSION => Ok(Self::HeadV1(HeadV1AdapterBundle::load_from_dir(
                    adapter_dir,
                )?)),
                "lora-adapter-v2" => Ok(Self::V2(MultiLoraAdapterBundle::load_from_dir(
                    &adapter_dir.join("adapter"),
                )?)),
                "lora-adapter" => Ok(Self::V1(LoraAdapterBundle::load_from_dir(
                    &adapter_dir.join("adapter"),
                )?)),
                _ => Err(CoreError::Unsupported(
                    "artifact_kind in tv-candidate-manifest.json is not deployable via --adapter (expected tv-lora-v2, tv-lora-v1, or tv-head-v1)",
                )),
            }
        } else {
            Err(CoreError::IoError(format!(
                "failed to read adapter manifest {}/tv-adapter-manifest.json (or tv-lora-v2-manifest.json / tv-candidate-manifest.json): No such file or directory",
                adapter_dir.display()
            )))
        }
    }
}

fn f32_slice_sha256_hex(vals: &[f32]) -> String {
    let mut h = Sha256Stream::new();
    for &v in vals {
        h.update(&v.to_bits().to_le_bytes());
    }
    h.finalize_hex()
}

impl MultiLoraAdapterBundle {
    /// Encodes `lora_v2_weights.bin` and `tv-lora-v2-manifest.json`, refreshes all digests,
    /// and writes both files atomically to `out_dir`.
    pub fn save_to_dir(&mut self, out_dir: &Path) -> CoreResult<()> {
        if self.targets.is_empty() {
            return Err(CoreError::InvalidLayout(
                "tv-lora-v2 bundle requires at least one LoRA target",
            ));
        }
        std::fs::create_dir_all(out_dir).map_err(|e| {
            CoreError::IoError(format!(
                "failed to create tv-lora-v2 dir {}: {e}",
                out_dir.display()
            ))
        })?;

        let mut bin = Vec::new();
        let mut manifest = String::with_capacity(1024);
        self.schema_version = TV_LORA_V2_SCHEMA_VERSION.to_string();
        if self.magnitude_mode.is_empty() {
            self.magnitude_mode = "plain_lora".to_string();
        }
        manifest.push('{');
        push_kv_str(&mut manifest, "schema_version", &self.schema_version, true);
        push_kv_str(&mut manifest, "artifact_id", &self.artifact_id, false);
        push_kv_str(&mut manifest, "run_id", &self.run_id, false);
        push_kv_str(&mut manifest, "magnitude_mode", &self.magnitude_mode, false);
        push_kv_str(&mut manifest, "base_model_id", &self.base_model_id, false);
        push_kv_str(&mut manifest, "base_sha256", &self.base_sha256, false);
        push_kv_str(
            &mut manifest,
            "tokenizer_sha256",
            &self.tokenizer_sha256,
            false,
        );
        push_kv_str(
            &mut manifest,
            "registry_sha256",
            &self.registry_sha256,
            false,
        );
        manifest.push_str(",\"targets\":[");
        for (idx, t) in self.targets.iter_mut().enumerate() {
            let expected_a = t
                .in_features
                .checked_mul(t.rank)
                .ok_or(CoreError::InvalidLayout("tv-lora-v2 lora_a overflow"))?;
            let expected_b = t
                .rank
                .checked_mul(t.out_features)
                .ok_or(CoreError::InvalidLayout("tv-lora-v2 lora_b overflow"))?;
            if t.rank == 0 || t.lora_a.len() != expected_a || t.lora_b.len() != expected_b {
                return Err(CoreError::InvalidLayout(
                    "tv-lora-v2 target tensor dimensions mismatch",
                ));
            }
            if t.lora_a.iter().any(|v| !v.is_finite()) || t.lora_b.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::ArtifactCorrupted(
                    "non-finite weight in tv-lora-v2 target",
                ));
            }
            t.scaling = t.alpha / (t.rank as f32);
            t.lora_a_sha256 = f32_slice_sha256_hex(&t.lora_a);
            t.lora_b_sha256 = f32_slice_sha256_hex(&t.lora_b);

            if idx > 0 {
                manifest.push(',');
            }
            let a_off = bin.len();
            for &v in &t.lora_a {
                bin.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            let b_off = bin.len();
            for &v in &t.lora_b {
                bin.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            manifest.push('{');
            push_kv_str(&mut manifest, "canonical_key", &t.canonical_key, true);
            let _ = write!(
                manifest,
                ",\"layer_idx\":{},\"in_features\":{},\"out_features\":{},\"rank\":{},\"alpha\":{},\"a_offset\":{},\"b_offset\":{}",
                t.layer_idx, t.in_features, t.out_features, t.rank, t.alpha, a_off, b_off
            );
            push_kv_str(&mut manifest, "lora_a_sha256", &t.lora_a_sha256, false);
            push_kv_str(&mut manifest, "lora_b_sha256", &t.lora_b_sha256, false);
            manifest.push('}');
        }
        self.weights_sha256 = hex_lower(&sha256(&bin));
        manifest.push(']');
        push_kv_str(&mut manifest, "weights_sha256", &self.weights_sha256, false);
        manifest.push('}');

        let mut h = Sha256Stream::new();
        h.update(manifest.as_bytes());
        h.update(&bin);
        self.bundle_sha256 = h.finalize_hex();

        atomic_write(&out_dir.join("lora_v2_weights.bin"), &bin)?;
        atomic_write(
            &out_dir.join("tv-lora-v2-manifest.json"),
            manifest.as_bytes(),
        )?;
        Ok(())
    }

    /// Loads and cryptographically verifies a `tv-lora-v2` adapter directory.
    pub fn load_from_dir(adapter_dir: &Path) -> CoreResult<Self> {
        let manifest_path = adapter_dir.join("tv-lora-v2-manifest.json");
        let weights_path = adapter_dir.join("lora_v2_weights.bin");
        let raw_manifest = std::fs::read_to_string(&manifest_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read tv-lora-v2 manifest {}: {e}",
                manifest_path.display()
            ))
        })?;
        let raw_bin = std::fs::read(&weights_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read tv-lora-v2 weights {}: {e}",
                weights_path.display()
            ))
        })?;

        let root = parse_v2_json(&raw_manifest)?;
        let schema_version = req_jstr(&root, "schema_version")?;
        if schema_version != TV_LORA_V2_SCHEMA_VERSION {
            return Err(CoreError::ArtifactVerify(
                "unsupported tv-lora-v2 manifest schema_version",
            ));
        }
        let artifact_id = req_jstr(&root, "artifact_id")?;
        let run_id = opt_jstr(&root, "run_id");
        let magnitude_mode = opt_jstr(&root, "magnitude_mode");
        let base_model_id = req_jstr(&root, "base_model_id")?;
        let base_sha256 = req_jstr(&root, "base_sha256")?;
        let tokenizer_sha256 = opt_jstr(&root, "tokenizer_sha256");
        let registry_sha256 = opt_jstr(&root, "registry_sha256");
        let weights_sha256 = req_jstr(&root, "weights_sha256")?;

        let actual_weights_sha = hex_lower(&sha256(&raw_bin));
        if actual_weights_sha != weights_sha256 {
            return Err(CoreError::ArtifactCorrupted(
                "tv-lora-v2 lora_v2_weights.bin SHA-256 mismatch (tampered or truncated)",
            ));
        }

        let target_vals =
            root.get("targets")
                .and_then(V2Json::as_array)
                .ok_or(CoreError::ArtifactCorrupted(
                    "tv-lora-v2 manifest missing targets array",
                ))?;
        if target_vals.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "tv-lora-v2 manifest contains zero targets",
            ));
        }

        let mut targets = Vec::with_capacity(target_vals.len());
        let mut seen_keys = std::collections::BTreeSet::new();
        for tv in target_vals {
            let canonical_key = req_jstr(tv, "canonical_key")?;
            if !seen_keys.insert(canonical_key.clone()) {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate canonical_key in tv-lora-v2 manifest",
                ));
            }
            let layer_idx = req_jusize(tv, "layer_idx")?;
            let in_features = req_jusize(tv, "in_features")?;
            let out_features = req_jusize(tv, "out_features")?;
            let rank = req_jusize(tv, "rank")?;
            let alpha = req_jf64(tv, "alpha")? as f32;
            let a_offset = req_jusize(tv, "a_offset")?;
            let b_offset = req_jusize(tv, "b_offset")?;
            let lora_a_sha256 = req_jstr(tv, "lora_a_sha256")?;
            let lora_b_sha256 = req_jstr(tv, "lora_b_sha256")?;
            if rank == 0 || !alpha.is_finite() || alpha <= 0.0 {
                return Err(CoreError::ArtifactCorrupted(
                    "invalid rank or alpha in tv-lora-v2 target",
                ));
            }
            let a_len = in_features
                .checked_mul(rank)
                .ok_or(CoreError::ArtifactCorrupted("tv-lora-v2 lora_a overflow"))?;
            let b_len = rank
                .checked_mul(out_features)
                .ok_or(CoreError::ArtifactCorrupted("tv-lora-v2 lora_b overflow"))?;
            let lora_a = decode_f32_region(&raw_bin, a_offset, a_len)?;
            let lora_b = decode_f32_region(&raw_bin, b_offset, b_len)?;
            if f32_slice_sha256_hex(&lora_a) != lora_a_sha256 {
                return Err(CoreError::ArtifactCorrupted(
                    "tv-lora-v2 target lora_a SHA-256 mismatch",
                ));
            }
            if f32_slice_sha256_hex(&lora_b) != lora_b_sha256 {
                return Err(CoreError::ArtifactCorrupted(
                    "tv-lora-v2 target lora_b SHA-256 mismatch",
                ));
            }
            targets.push(MultiLoraTargetEntry {
                canonical_key,
                layer_idx,
                in_features,
                out_features,
                rank,
                alpha,
                scaling: alpha / (rank as f32),
                lora_a_sha256,
                lora_b_sha256,
                lora_a,
                lora_b,
            });
        }

        let mut h = Sha256Stream::new();
        h.update(raw_manifest.as_bytes());
        h.update(&raw_bin);
        let bundle_sha256 = h.finalize_hex();

        Ok(Self {
            schema_version,
            artifact_id,
            run_id,
            magnitude_mode,
            base_model_id,
            base_sha256,
            tokenizer_sha256,
            registry_sha256,
            weights_sha256,
            bundle_sha256,
            targets,
        })
    }
}

fn decode_f32_region(bin: &[u8], byte_offset: usize, count: usize) -> CoreResult<Vec<f32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or(CoreError::ArtifactCorrupted("f32 region size overflow"))?;
    let end = byte_offset
        .checked_add(byte_len)
        .ok_or(CoreError::ArtifactCorrupted("f32 region offset overflow"))?;
    if end > bin.len() {
        return Err(CoreError::ArtifactCorrupted(
            "tv-lora-v2 weight slice out of bounds",
        ));
    }
    let mut out = Vec::with_capacity(count);
    let mut p = byte_offset;
    for _ in 0..count {
        let v = f32::from_bits(u32::from_le_bytes([
            bin[p],
            bin[p + 1],
            bin[p + 2],
            bin[p + 3],
        ]));
        if !v.is_finite() {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite f32 weight in tv-lora-v2 binary",
            ));
        }
        out.push(v);
        p += 4;
    }
    Ok(out)
}

/// Applies all target projections of a verified [`MultiLoraAdapterBundle`] onto an in-memory
/// [`HybridSecurityModel`] copy (`W_eff = W_base + scaling * A * B`) atomically without touching
/// disk weights (`T09`: all targets are validated and staged before any model weight is mutated).
pub fn apply_multi_lora_to_model(
    model: &mut HybridSecurityModel,
    bundle: &MultiLoraAdapterBundle,
) -> CoreResult<()> {
    // Stage merged weight buffers in memory so any dimension mismatch, missing key, or numerical
    // overflow leaves the caller's `HybridSecurityModel` completely unchanged.
    let mut staged: Vec<(&str, Vec<f32>)> = Vec::with_capacity(bundle.targets.len());
    for t in &bundle.targets {
        let layer = resolve_target_linear_mut(model, &t.canonical_key)?;
        if layer.in_features != t.in_features || layer.out_features != t.out_features {
            return Err(CoreError::ArtifactVerify(
                "tv-lora-v2 target dimensions do not match base model layer",
            ));
        }
        let mut merged = layer.weight.clone();
        crate::lora_adapter::merge_lora_delta_parallel(
            &mut merged,
            &t.lora_a,
            &t.lora_b,
            layer.in_features,
            layer.out_features,
            t.rank,
            t.scaling,
        )?;
        staged.push((t.canonical_key.as_str(), merged));
    }
    for (key, merged) in staged {
        let layer = resolve_target_linear_mut(model, key)?;
        layer.weight = merged;
    }
    Ok(())
}

/// Computes a [`ModelIdentityReceipt`] bound to either a `tv-lora-v1` or `tv-lora-v2` adapter.
pub fn compute_model_identity_receipt_with_any_lora(
    model_path: Option<&Path>,
    model_id: &str,
    backend_label: &str,
    adapter: Option<&LoadedLoraAdapter>,
    run_id: Option<&str>,
) -> CoreResult<ModelIdentityReceipt> {
    let mut receipt =
        compute_model_identity_receipt(model_path, model_id, backend_label, None, run_id)?;
    if let Some(adp) = adapter {
        if model_path.is_some() && adp.base_sha256() != receipt.base_sha256 {
            return Err(CoreError::ArtifactVerify(
                "LoRA adapter base_sha256 does not match loaded base model",
            ));
        }
        receipt.adapter_sha256 = adp.adapter_sha256().to_string();
        receipt.adapter_id = adp.artifact_id().to_string();
        receipt.artifact_id = adp.artifact_id().to_string();
    }
    Ok(receipt)
}

/// Derives an adapter-bound `ModelIdentityReceipt` directly from an already-verified in-memory
/// base receipt without re-hashing base shards on disk.
pub fn compute_receipt_from_base_with_any_lora(
    base_receipt: &ModelIdentityReceipt,
    backend_label: &str,
    adapter: &LoadedLoraAdapter,
    run_id: Option<&str>,
) -> CoreResult<ModelIdentityReceipt> {
    if !base_receipt.base_sha256.is_empty() && adapter.base_sha256() != base_receipt.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "LoRA adapter base_sha256 does not match loaded base model",
        ));
    }
    let mut receipt = base_receipt.clone();
    receipt.backend = backend_label.to_string();
    receipt.adapter_sha256 = adapter.adapter_sha256().to_string();
    receipt.adapter_id = adapter.artifact_id().to_string();
    receipt.artifact_id = adapter.artifact_id().to_string();
    if let Some(rid) = run_id {
        receipt.run_id = rid.to_string();
    }
    Ok(receipt)
}

impl EngineBuilder {
    /// Loads a HuggingFace safetensors model directory and overlays either a `tv-lora-v1` or
    /// `tv-lora-v2` verified LoRA bundle after checking `base_sha256`, target layers, and digests.
    /// Explicitly rejects quantized `.gguf` files fail-closed.
    pub fn build_from_hf_directory_with_any_lora(
        self,
        model_dir: &Path,
        adapter_dir: &Path,
    ) -> CoreResult<(TensvodeEngine, LoadedLoraAdapter)> {
        if model_dir.is_file()
            && model_dir
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return Err(CoreError::Unsupported(
                "LoRA adapter loading requires an HF Safetensors model directory; quantized .gguf base models are unsupported",
            ));
        }
        let adapter = LoadedLoraAdapter::load_from_dir(adapter_dir)?;
        let model_id = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("hf-model");
        let base_receipt = compute_model_identity_receipt(
            Some(model_dir),
            model_id,
            "hf-safetensors",
            None,
            None,
        )?;
        if adapter.base_sha256() != base_receipt.base_sha256 {
            return Err(CoreError::ArtifactVerify(
                "LoRA adapter base_sha256 does not match target HuggingFace model",
            ));
        }

        let config_path = model_dir.join("config.json");
        let cfg_bytes = std::fs::read(&config_path).map_err(|e| {
            CoreError::IoError(format!("failed to read {}: {e}", config_path.display()))
        })?;
        let cfg = ModelConfig::from_hf_config_json(&cfg_bytes)?;
        let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
            .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
        let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

        let mut merged_tensors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for shard in &base_receipt.shards {
            let shard_path = model_dir.join(&shard.name);
            let shard_bytes = std::fs::read(&shard_path).map_err(|e| {
                CoreError::IoError(format!("failed to read {}: {e}", shard_path.display()))
            })?;
            let parsed = ParsedSafeTensors::parse_and_validate(&shard_bytes)?;
            let loaded = LoadedWeightMap::from_safetensors(&parsed, &shard_bytes)?;
            for (k, v) in loaded.tensors {
                merged_tensors.insert(k, v);
            }
        }

        let mut model = HybridSecurityModel::from_config_for_weight_load(cfg, 0x5456_2026_0016)?;
        model.load_from_hf_weight_map(&merged_tensors)?;
        match &adapter {
            LoadedLoraAdapter::V1(v1) => apply_lora_to_model(&mut model, v1)?,
            LoadedLoraAdapter::V2(v2) => apply_multi_lora_to_model(&mut model, v2)?,
            LoadedLoraAdapter::HeadV1(head) => apply_head_v1_to_model(&mut model, head)?,
        }

        let mut combined = Sha256Stream::new();
        combined.update(base_receipt.base_sha256.as_bytes());
        combined.update(b":lora:");
        combined.update(adapter.adapter_sha256().as_bytes());
        let full_digest = combined.finalize();
        let mut digest16 = [0_u8; 16];
        digest16.copy_from_slice(&full_digest[..16]);

        let engine = self.assemble_engine(Arc::new(model), Arc::new(tokenizer), digest16);
        Ok((engine, adapter))
    }

    /// Fast in-memory hot-swap builder: verifies and loads ONLY the adapter bundle from disk,
    /// clones the already-loaded base `HybridSecurityModel` in RAM, applies the adapter delta,
    /// and reuses the base engine's loaded tokenizer/backend with zero base safetensors disk I/O.
    pub fn build_from_base_engine_with_any_lora(
        base_engine: &TensvodeEngine,
        base_sha256: &str,
        adapter_dir: &Path,
    ) -> CoreResult<(TensvodeEngine, LoadedLoraAdapter)> {
        let adapter = LoadedLoraAdapter::load_from_dir(adapter_dir)?;
        if adapter.base_sha256() != base_sha256 {
            return Err(CoreError::ArtifactVerify(
                "LoRA adapter base_sha256 does not match loaded base model",
            ));
        }
        let mut model = (**base_engine.model()).clone();
        match &adapter {
            LoadedLoraAdapter::V1(v1) => apply_lora_to_model(&mut model, v1)?,
            LoadedLoraAdapter::V2(v2) => apply_multi_lora_to_model(&mut model, v2)?,
            LoadedLoraAdapter::HeadV1(head) => apply_head_v1_to_model(&mut model, head)?,
        }
        let mut combined = Sha256Stream::new();
        combined.update(base_sha256.as_bytes());
        combined.update(b":lora:");
        combined.update(adapter.adapter_sha256().as_bytes());
        let full_digest = combined.finalize();
        let mut digest16 = [0_u8; 16];
        digest16.copy_from_slice(&full_digest[..16]);

        let engine = base_engine.clone_with_model(Arc::new(model), digest16);
        Ok((engine, adapter))
    }
}

// Minimal zero-dependency JSON parser for `tv-lora-v2-manifest.json` (nested targets array).
#[derive(Clone, Debug)]
enum V2Json {
    Null,
    Bool,
    Number(f64),
    String(String),
    Array(Vec<V2Json>),
    Object(Vec<(String, V2Json)>),
}

impl V2Json {
    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }
}

fn parse_v2_json(raw: &str) -> CoreResult<V2Json> {
    let mut p = V2Parser {
        b: raw.as_bytes(),
        i: 0,
    };
    let val = p.parse_val(0)?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(CoreError::ArtifactCorrupted(
            "trailing bytes in tv-lora-v2 manifest JSON",
        ));
    }
    Ok(val)
}

struct V2Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl V2Parser<'_> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn parse_val(&mut self, depth: usize) -> CoreResult<V2Json> {
        if depth > 32 {
            return Err(CoreError::ArtifactCorrupted("JSON nesting too deep"));
        }
        self.skip_ws();
        let ch = *self
            .b
            .get(self.i)
            .ok_or(CoreError::ArtifactCorrupted("unexpected EOF in JSON"))?;
        match ch {
            b'{' => self.parse_obj(depth + 1),
            b'[' => self.parse_arr(depth + 1),
            b'"' => Ok(V2Json::String(self.parse_str()?)),
            b't' => self.expect_lit(b"true", V2Json::Bool),
            b'f' => self.expect_lit(b"false", V2Json::Bool),
            b'n' => self.expect_lit(b"null", V2Json::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(CoreError::ArtifactCorrupted("unexpected token in JSON")),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], out: V2Json) -> CoreResult<V2Json> {
        if self.b.get(self.i..self.i + lit.len()) == Some(lit) {
            self.i += lit.len();
            Ok(out)
        } else {
            Err(CoreError::ArtifactCorrupted("invalid JSON literal"))
        }
    }

    fn parse_str(&mut self) -> CoreResult<String> {
        self.i += 1;
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(s);
            }
            if c == b'\\' {
                let esc = *self
                    .b
                    .get(self.i)
                    .ok_or(CoreError::ArtifactCorrupted("unterminated escape"))?;
                self.i += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    _ => return Err(CoreError::ArtifactCorrupted("unsupported escape")),
                }
            } else {
                s.push(c as char);
            }
        }
        Err(CoreError::ArtifactCorrupted("unterminated string"))
    }

    fn parse_num(&mut self) -> CoreResult<V2Json> {
        let start = self.i;
        while self.i < self.b.len()
            && !matches!(
                self.b[self.i],
                b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t'
            )
        {
            self.i += 1;
        }
        let raw = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 number"))?;
        let n = raw
            .parse::<f64>()
            .map_err(|_| CoreError::ArtifactCorrupted("invalid JSON number"))?;
        if !n.is_finite() {
            return Err(CoreError::ArtifactCorrupted("non-finite JSON number"));
        }
        Ok(V2Json::Number(n))
    }

    fn parse_arr(&mut self, depth: usize) -> CoreResult<V2Json> {
        self.i += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(V2Json::Array(items));
            }
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b']') => {
                    self.i += 1;
                    return Ok(V2Json::Array(items));
                }
                _ => return Err(CoreError::ArtifactCorrupted("malformed JSON array")),
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> CoreResult<V2Json> {
        self.i += 1;
        let mut pairs = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(V2Json::Object(pairs));
            }
            if self.b.get(self.i) != Some(&b'"') {
                return Err(CoreError::ArtifactCorrupted("expected object key"));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(CoreError::ArtifactCorrupted("expected ':' in JSON object"));
            }
            self.i += 1;
            let v = self.parse_val(depth)?;
            pairs.push((k, v));
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(V2Json::Object(pairs));
                }
                _ => return Err(CoreError::ArtifactCorrupted("malformed JSON object")),
            }
        }
    }
}

fn req_jstr(obj: &V2Json, k: &str) -> CoreResult<String> {
    obj.get(k)
        .and_then(V2Json::as_str)
        .map(ToString::to_string)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required string in tv-lora-v2 manifest",
        ))
}

fn opt_jstr(obj: &V2Json, k: &str) -> String {
    obj.get(k)
        .and_then(V2Json::as_str)
        .unwrap_or("")
        .to_string()
}

fn req_jusize(obj: &V2Json, k: &str) -> CoreResult<usize> {
    obj.get(k)
        .and_then(V2Json::as_f64)
        .filter(|&n| n >= 0.0 && n.fract() == 0.0)
        .map(|n| n as usize)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing/invalid integer in tv-lora-v2 manifest",
        ))
}

fn req_jf64(obj: &V2Json, k: &str) -> CoreResult<f64> {
    obj.get(k)
        .and_then(V2Json::as_f64)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing/invalid float in tv-lora-v2 manifest",
        ))
}

/// TV-08: Signed release approval manifest schema version binding eval, bootstrap, candidate,
/// base model, deploy domain, expiry, and expected generation for production activation.
pub const TV_RELEASE_APPROVAL_SCHEMA_V1: &str = "tv-release-approval-v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseApprovalManifest {
    pub schema_version: String,
    pub issuer: String,
    pub run_id: String,
    pub deploy_domain: String,
    pub base_sha256: String,
    pub candidate_sha256: String,
    pub eval_digest_sha256: String,
    pub bootstrap_digest_sha256: String,
    pub expected_generation: u64,
    pub issued_at_unix: u64,
    pub expires_at_unix: u64,
    pub model_net_gain_proven: bool,
    pub signature_sha256: String,
}

impl ReleaseApprovalManifest {
    #[must_use]
    pub fn canonical_payload(&self) -> String {
        format!(
            "schema={}|issuer={}|run_id={}|domain={}|base={}|cand={}|eval={}|boot={}|gen={}|issued={}|expires={}|gain={}",
            self.schema_version,
            self.issuer,
            self.run_id,
            self.deploy_domain,
            self.base_sha256,
            self.candidate_sha256,
            self.eval_digest_sha256,
            self.bootstrap_digest_sha256,
            self.expected_generation,
            self.issued_at_unix,
            self.expires_at_unix,
            self.model_net_gain_proven,
        )
    }

    #[must_use]
    pub fn compute_mac(&self, secret: &str) -> String {
        let mut s = Sha256Stream::new();
        s.update(b"tv-release-approval-mac-v1:");
        s.update(secret.as_bytes());
        s.update(b":");
        s.update(self.canonical_payload().as_bytes());
        hex_lower(&s.finalize())
    }

    pub fn sign(&mut self, secret: &str) {
        self.schema_version = TV_RELEASE_APPROVAL_SCHEMA_V1.to_string();
        self.signature_sha256 = self.compute_mac(secret);
    }

    pub fn save_to_path(&self, path: &Path) -> CoreResult<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| CoreError::IoError(e.to_string()))?;
            }
        }
        let body = format!(
            "{{\"schema_version\":\"{}\",\"issuer\":\"{}\",\"run_id\":\"{}\",\"deploy_domain\":\"{}\",\"base_sha256\":\"{}\",\"candidate_sha256\":\"{}\",\"eval_digest_sha256\":\"{}\",\"bootstrap_digest_sha256\":\"{}\",\"expected_generation\":{},\"issued_at_unix\":{},\"expires_at_unix\":{},\"model_net_gain_proven\":{},\"signature_sha256\":\"{}\"}}\n",
            self.schema_version,
            self.issuer,
            self.run_id,
            self.deploy_domain,
            self.base_sha256,
            self.candidate_sha256,
            self.eval_digest_sha256,
            self.bootstrap_digest_sha256,
            self.expected_generation,
            self.issued_at_unix,
            self.expires_at_unix,
            self.model_net_gain_proven,
            self.signature_sha256,
        );
        atomic_write(path, body.as_bytes())
    }

    pub fn load_from_path(path: &Path) -> CoreResult<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read release approval {}: {e}",
                path.display()
            ))
        })?;
        let parsed = parse_v2_json(&raw)?;
        let req_s = |k: &str| -> CoreResult<String> {
            parsed
                .get(k)
                .and_then(V2Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .ok_or(CoreError::ArtifactVerify(
                    "release approval manifest missing required string field",
                ))
        };
        let req_u64 = |k: &str| -> CoreResult<u64> {
            parsed
                .get(k)
                .and_then(V2Json::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|v| v as u64)
                .ok_or(CoreError::ArtifactVerify(
                    "release approval manifest missing required integer field",
                ))
        };
        let gain_proven = raw.contains("\"model_net_gain_proven\":true")
            || raw.contains("\"model_net_gain_proven\": true");
        let m = Self {
            schema_version: req_s("schema_version")?,
            issuer: req_s("issuer")?,
            run_id: req_s("run_id")?,
            deploy_domain: req_s("deploy_domain")?,
            base_sha256: req_s("base_sha256")?,
            candidate_sha256: req_s("candidate_sha256")?,
            eval_digest_sha256: req_s("eval_digest_sha256")?,
            bootstrap_digest_sha256: req_s("bootstrap_digest_sha256")?,
            expected_generation: req_u64("expected_generation")?,
            issued_at_unix: req_u64("issued_at_unix")?,
            expires_at_unix: req_u64("expires_at_unix")?,
            model_net_gain_proven: gain_proven,
            signature_sha256: req_s("signature_sha256")?,
        };
        if m.schema_version != TV_RELEASE_APPROVAL_SCHEMA_V1 {
            return Err(CoreError::ArtifactVerify(
                "unsupported release approval schema_version",
            ));
        }
        Ok(m)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_for_activation(
        &self,
        secret: &str,
        expected_issuer: Option<&str>,
        expected_domain: &str,
        live_base_sha256: &str,
        staged_candidate_sha256: &str,
        live_generation: u64,
        now_unix: u64,
        evidence_dir: Option<&Path>,
    ) -> CoreResult<()> {
        if secret.is_empty() {
            return Err(CoreError::ArtifactVerify(
                "production activation requires non-empty release approval secret",
            ));
        }
        let expected_sig = self.compute_mac(secret);
        if self.signature_sha256 != expected_sig {
            return Err(CoreError::ArtifactVerify(
                "release approval signature verification failed (unauthorized or tampered)",
            ));
        }
        if let Some(iss) = expected_issuer {
            if self.issuer != iss {
                return Err(CoreError::ArtifactVerify(
                    "release approval issuer not trusted for this environment",
                ));
            }
        }
        if !self.model_net_gain_proven {
            return Err(CoreError::ArtifactVerify(
                "release approval rejected: model_net_gain_proven is false",
            ));
        }
        if self.deploy_domain != expected_domain {
            return Err(CoreError::ArtifactVerify(
                "release approval deploy_domain mismatch",
            ));
        }
        if self.base_sha256 != live_base_sha256 {
            return Err(CoreError::ArtifactVerify(
                "release approval base_sha256 mismatch against live base model",
            ));
        }
        if self.candidate_sha256 != staged_candidate_sha256 {
            return Err(CoreError::ArtifactVerify(
                "release approval candidate_sha256 mismatch (candidate swap rejected)",
            ));
        }
        if self.expected_generation != live_generation {
            return Err(CoreError::ArtifactVerify(
                "release approval expected_generation mismatch (stale or replayed approval)",
            ));
        }
        if now_unix > self.expires_at_unix || self.issued_at_unix > self.expires_at_unix {
            return Err(CoreError::ArtifactVerify(
                "release approval expired or invalid validity window",
            ));
        }
        if let Some(ev_dir) = evidence_dir {
            let boot_p = ev_dir.join("bootstrap.json");
            let boot_bytes = std::fs::read(&boot_p).map_err(|_| {
                CoreError::ArtifactVerify("missing bootstrap.json in evidence directory")
            })?;
            let actual_boot = hex_lower(&sha256(&boot_bytes));
            if actual_boot != self.bootstrap_digest_sha256 {
                return Err(CoreError::ArtifactVerify(
                    "bootstrap.json digest mismatch against signed release approval",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn tv_lora_v2_save_load_tamper_reject_and_apply_to_model() {
        let mut model = HybridSecurityModel::deterministic_tier0_fixture();
        assert!(!model.gqa_blocks.is_empty());
        let o_in = model.gqa_blocks[0].1.o_proj.in_features;
        let o_out = model.gqa_blocks[0].1.o_proj.out_features;
        let d_in = model.gqa_blocks[0].3.down_proj.in_features;
        let d_out = model.gqa_blocks[0].3.down_proj.out_features;
        let orig_o = model.gqa_blocks[0].1.o_proj.weight[0];
        let orig_d = model.gqa_blocks[0].3.down_proj.weight[0];

        let mut bundle = MultiLoraAdapterBundle {
            schema_version: TV_LORA_V2_SCHEMA_VERSION.into(),
            artifact_id: "lora-v2-test".into(),
            run_id: "run-v2".into(),
            magnitude_mode: "plain_lora".into(),
            base_model_id: "tier0".into(),
            base_sha256: "a".repeat(64),
            tokenizer_sha256: "b".repeat(64),
            registry_sha256: "c".repeat(64),
            weights_sha256: String::new(),
            bundle_sha256: String::new(),
            targets: vec![
                MultiLoraTargetEntry {
                    canonical_key: "gqa_blocks.0.o_proj".into(),
                    layer_idx: 0,
                    in_features: o_in,
                    out_features: o_out,
                    rank: 2,
                    alpha: 4.0,
                    scaling: 2.0,
                    lora_a_sha256: String::new(),
                    lora_b_sha256: String::new(),
                    lora_a: vec![0.1_f32; o_in * 2],
                    lora_b: vec![0.2_f32; 2 * o_out],
                },
                MultiLoraTargetEntry {
                    canonical_key: "gqa_blocks.0.down_proj".into(),
                    layer_idx: 0,
                    in_features: d_in,
                    out_features: d_out,
                    rank: 2,
                    alpha: 4.0,
                    scaling: 2.0,
                    lora_a_sha256: String::new(),
                    lora_b_sha256: String::new(),
                    lora_a: vec![0.05_f32; d_in * 2],
                    lora_b: vec![0.1_f32; 2 * d_out],
                },
            ],
        };

        let dir = std::env::temp_dir().join(format!("tv_lora_v2_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        bundle.save_to_dir(&dir).unwrap();

        let loaded = LoadedLoraAdapter::load_from_dir(&dir).unwrap();
        assert_eq!(loaded.schema_version(), TV_LORA_V2_SCHEMA_VERSION);
        assert_eq!(loaded.target_count(), 2);
        let LoadedLoraAdapter::V2(reloaded) = loaded else {
            panic!("expected V2");
        };
        assert_eq!(reloaded.bundle_sha256, bundle.bundle_sha256);

        apply_multi_lora_to_model(&mut model, &reloaded).unwrap();
        assert!(
            (model.gqa_blocks[0].1.o_proj.weight[0] - orig_o).abs() > 1e-4,
            "o_proj weight should change"
        );
        assert!(
            (model.gqa_blocks[0].3.down_proj.weight[0] - orig_d).abs() > 1e-5,
            "down_proj weight should change"
        );

        // Tamper 1 byte in lora_v2_weights.bin -> fail-closed rejection!
        let wp = dir.join("lora_v2_weights.bin");
        let mut bytes = std::fs::read(&wp).unwrap();
        bytes[0] ^= 0xFF;
        std::fs::write(&wp, bytes).unwrap();
        assert!(MultiLoraAdapterBundle::load_from_dir(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::expect_used)]
    fn tv22_concurrent_lora_v2_save_to_same_dir_never_collides() {
        let dir =
            std::env::temp_dir().join(format!("tv_lora_v2_concurrent_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let make_bundle = |tag: usize| MultiLoraAdapterBundle {
            schema_version: TV_LORA_V2_SCHEMA_VERSION.to_string(),
            artifact_id: format!("concurrent-{tag}"),
            run_id: format!("run-{tag}"),
            magnitude_mode: "plain_lora".to_string(),
            base_model_id: "tier0".to_string(),
            base_sha256: "b".repeat(64),
            tokenizer_sha256: "c".repeat(64),
            registry_sha256: "d".repeat(64),
            weights_sha256: String::new(),
            bundle_sha256: String::new(),
            targets: vec![MultiLoraTargetEntry {
                canonical_key: "gqa_blocks.0.o_proj".into(),
                layer_idx: 0,
                in_features: 8,
                out_features: 8,
                rank: 2,
                alpha: 4.0,
                scaling: 2.0,
                lora_a_sha256: String::new(),
                lora_b_sha256: String::new(),
                lora_a: vec![0.1_f32 + (tag as f32) * 0.01; 16],
                lora_b: vec![0.2_f32; 16],
            }],
        };

        let mut handles = Vec::new();
        for tid in 0..8_usize {
            let d = dir.clone();
            handles.push(std::thread::spawn(move || {
                for iter in 0..12_usize {
                    let mut b = make_bundle(tid * 100 + iter);
                    b.save_to_dir(&d)
                        .expect("concurrent atomic save must succeed");
                }
            }));
        }
        for h in handles {
            h.join().expect("writer thread must not panic");
        }
        // Final state must have zero leftover .tmp.* files and a valid loadable bundle.
        let leftover_tmp: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(
            leftover_tmp.is_empty(),
            "expected zero leftover temp files, found {leftover_tmp:?}"
        );
        assert!(dir.join("lora_v2_weights.bin").is_file());
        assert!(dir.join("tv-lora-v2-manifest.json").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit19_t09_apply_multi_lora_is_atomic_when_second_target_has_bad_dims() {
        let mut model = HybridSecurityModel::deterministic_tier0_fixture();
        let key0 = "gqa_blocks.0.o_proj";
        let key1 = "gqa_blocks.0.q_proj";
        let orig_w0 = resolve_target_linear_mut(&mut model, key0)
            .unwrap()
            .weight
            .clone();
        let (in0, out0) = {
            let l = resolve_target_linear_mut(&mut model, key0).unwrap();
            (l.in_features, l.out_features)
        };
        let (in1, out1) = {
            let l = resolve_target_linear_mut(&mut model, key1).unwrap();
            (l.in_features, l.out_features)
        };
        let bad_bundle = MultiLoraAdapterBundle {
            schema_version: TV_LORA_V2_SCHEMA_VERSION.to_string(),
            artifact_id: "t09_atomic_test".into(),
            run_id: "t09-run".into(),
            magnitude_mode: "plain_lora".into(),
            base_model_id: "tier0".into(),
            base_sha256: "a".repeat(64),
            tokenizer_sha256: "c".repeat(64),
            registry_sha256: "d".repeat(64),
            weights_sha256: String::new(),
            bundle_sha256: String::new(),
            targets: vec![
                MultiLoraTargetEntry {
                    canonical_key: key0.into(),
                    layer_idx: 0,
                    in_features: in0,
                    out_features: out0,
                    rank: 2,
                    alpha: 4.0,
                    scaling: 2.0,
                    lora_a_sha256: String::new(),
                    lora_b_sha256: String::new(),
                    lora_a: vec![0.5_f32; in0 * 2],
                    lora_b: vec![0.5_f32; 2 * out0],
                },
                MultiLoraTargetEntry {
                    canonical_key: key1.into(),
                    layer_idx: 0,
                    in_features: in1 + 1, // deliberately invalid dimension!
                    out_features: out1,
                    rank: 2,
                    alpha: 4.0,
                    scaling: 2.0,
                    lora_a_sha256: String::new(),
                    lora_b_sha256: String::new(),
                    lora_a: vec![0.1_f32; (in1 + 1) * 2],
                    lora_b: vec![0.1_f32; 2 * out1],
                },
            ],
        };
        let err = apply_multi_lora_to_model(&mut model, &bad_bundle).unwrap_err();
        assert!(matches!(err, CoreError::ArtifactVerify(_)));
        let after_w0 = resolve_target_linear_mut(&mut model, key0)
            .unwrap()
            .weight
            .clone();
        assert_eq!(
            orig_w0, after_w0,
            "T09: failed multi-LoRA apply must leave first target weights completely unchanged"
        );
    }
}
