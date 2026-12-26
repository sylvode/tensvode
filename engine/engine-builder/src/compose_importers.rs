//! Authoritative `FamilyImporter` implementations for all Tensvode model families (`C06`, `F27`).
//!
//! Covers:
//! - `MicroSecHybrid` (`tv-micro-sec-hybrid` / `HybridSecurityModel`)
//! - `DenseHf` (HuggingFace SafeTensors directories — binding real dims & full content SHA-256)
//! - `Inkling2Fixed` & `Inkling2VarLoop` (GGUF with 6 explicit state kinds per slot & 4 stable sites)
//! - `Qwen4Production` (`qwen4exp` GGUF exposing `[H]` `epilogue.post_mix_norm` & `epilogue.hc_streams_raw`)
//! - `Qwen4Reference` (`Qwen4HybridModel` with 4-stream HC)
//! - Truthful `UnsupportedFamilyImporter` for `DenseGgufDirect`, `SenseNovaLoop`, `Gemma3`, `Mistral`,
//!   `Qwen3MoE`, `DeepSeekMla`, and `ModernBert` (exports `inspect` with explicit `unsupported_reason`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use tensvode_backend_core::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::ShardedGgufReader;
use tensvode_model_config::ModelConfig;
use tensvode_model_ir::{
    ArtifactIndex, ArtifactTensorInfo, ComposeFamilyId, DEFAULT_CONTEXT_BASELINE_1M, DimExpr,
    EnvSnapshot, FamilyImporter, GraphSpec, NodeSpec, NormStage, PortSpec, PosEncodingSpec,
    RegionKind, RegionSpec, RollbackStrategy, SemanticTag, StateKind, StateSpec,
    TV_COMPOSE_SCHEMA_V1, WeightProvenance, WeightRef, content_sha256_with_sidecar, sha256_hex,
};

use crate::artifact_binder::{
    ArtifactReadiness, discover_all_gguf_shards, extract_gguf_embedded_tokenizer_full_sha256,
    hash_all_shards_streaming, inspect_artifact_strict, parse_hf_config_fields,
};
use crate::inkling2_gguf::is_inkling2_loop_gguf;
use crate::qwen4_gguf::is_qwen4exp_gguf;

/// Family importer dispatching across all registered Tensvode model families.
#[derive(Clone, Debug)]
pub struct UniversalFamilyImporter {
    family: ComposeFamilyId,
}

impl UniversalFamilyImporter {
    #[must_use]
    pub const fn for_family(family: ComposeFamilyId) -> Self {
        Self { family }
    }
}

impl FamilyImporter for UniversalFamilyImporter {
    fn family(&self) -> ComposeFamilyId {
        self.family.clone()
    }

    fn inspect(&self, source: &ArtifactIndex, env: &EnvSnapshot) -> CoreResult<GraphSpec> {
        build_graph_spec_for_artifact(source, &self.family, env)
    }
}

/// Auto-detects a local model path (GGUF file/dir, HF SafeTensors dir, or `"tier0"` built-in
/// micro fixture) and builds its [`ArtifactIndex`] and canonical [`GraphSpec`] (`tv compose inspect`).
pub fn inspect_model_path(
    path_str: &str,
    env: &EnvSnapshot,
) -> CoreResult<(ArtifactIndex, GraphSpec)> {
    if path_str.eq_ignore_ascii_case("tier0")
        || path_str.eq_ignore_ascii_case("micro")
        || path_str.eq_ignore_ascii_case("tv-micro-sec-hybrid")
    {
        let cfg = ModelConfig::tier0_micro_sec_hybrid();
        let idx = ArtifactIndex {
            root_path: PathBuf::from("builtin://tier0"),
            format: "builtin_tier0".to_string(),
            family_hint: ComposeFamilyId::MicroSecHybrid,
            model_name: "tv-micro-sec-hybrid".to_string(),
            hidden_dim: cfg.hidden_dim,
            num_layers: cfg.num_gqa_layers + cfg.num_recurrent_layers,
            vocab_size: cfg.vocab_size,
            max_context_len: DEFAULT_CONTEXT_BASELINE_1M,
            content_sha256: sha256_hex(b"tv-micro-sec-hybrid-tier0-v1"),
            tokenizer_sha256: sha256_hex(b"byte-security-tokenizer-v1"),
            metadata: BTreeMap::from([("tier".to_string(), "0".to_string())]),
            tensors: Vec::new(),
        };
        let importer = UniversalFamilyImporter::for_family(ComposeFamilyId::MicroSecHybrid);
        let graph = importer.inspect(&idx, env)?;
        return Ok((idx, graph));
    }

    let path = Path::new(path_str);
    if !path.exists() {
        return Err(CoreError::IoError(format!(
            "model path does not exist: {}",
            path.display()
        )));
    }

    if crate::jam_artifact_binder::is_jam_artifact_path(path) {
        return inspect_jam_artifact(path, env);
    }
    if is_inkling2_loop_gguf(path) {
        return inspect_inkling2_gguf(path, env);
    }
    if is_qwen4exp_gguf(path) {
        return inspect_qwen4_gguf(path, env);
    }
    if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return inspect_generic_gguf(path, env);
    }
    if path.is_dir() && path.join("config.json").is_file() {
        return inspect_hf_directory(path, env);
    }
    // Directory containing GGUF shards
    if path.is_dir() {
        if let Ok(rd) = fs::read_dir(path) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                {
                    if is_inkling2_loop_gguf(&p) {
                        return inspect_inkling2_gguf(&p, env);
                    }
                    if is_qwen4exp_gguf(&p) {
                        return inspect_qwen4_gguf(&p, env);
                    }
                    return inspect_generic_gguf(&p, env);
                }
            }
        }
    }

    Err(CoreError::Config(
        "unrecognized model artifact format (expected GGUF, HF directory, or `tier0`)",
    ))
}

fn inspect_inkling2_gguf(path: &Path, env: &EnvSnapshot) -> CoreResult<(ArtifactIndex, GraphSpec)> {
    let reader = ShardedGgufReader::open(path)?;
    let meta = reader.inkling2_loop_metadata()?;
    let family = if meta.loop_varying {
        ComposeFamilyId::Inkling2VarLoop
    } else {
        ComposeFamilyId::Inkling2Fixed
    };
    let shard_paths = discover_all_gguf_shards(path)?;
    let (_shards, content_sha256) = hash_all_shards_streaming(&shard_paths, &reader)?;
    let tok_sha = extract_gguf_embedded_tokenizer_full_sha256(reader.metadata())
        .map(|(digest, _)| digest)
        .ok_or(CoreError::ArtifactCorrupted(
            "inkling2_loop GGUF missing real embedded tokenizer.ggml.tokens",
        ))?;

    let mut md = BTreeMap::new();
    md.insert("loop_start".to_string(), meta.loop_start.to_string());
    md.insert("loop_end".to_string(), meta.loop_end.to_string());
    md.insert("loop_count".to_string(), meta.loop_count.to_string());
    md.insert("loop_varying".to_string(), meta.loop_varying.to_string());
    md.insert(
        "sliding_window".to_string(),
        meta.sliding_window.to_string(),
    );
    md.insert(
        "shortconv_l_cache".to_string(),
        meta.shortconv_l_cache.to_string(),
    );
    md.insert(
        "declared_context_len".to_string(),
        meta.context_length.to_string(),
    );
    md.insert(
        "runtime_context_budget".to_string(),
        DEFAULT_CONTEXT_BASELINE_1M.to_string(),
    );
    let tensors: Vec<ArtifactTensorInfo> = reader
        .tensor_names()
        .filter_map(|name| {
            reader.tensor_info(name).map(|loc| ArtifactTensorInfo {
                name: name.to_string(),
                shape: loc.dims.clone(),
                dtype_label: crate::qwen4_expert_pool::ggml_type_name(loc.ggml_type).to_string(),
                byte_len: loc.byte_len as u64,
            })
        })
        .collect();
    md.insert(
        "artifact_readiness".to_string(),
        if tensors.is_empty() {
            ArtifactReadiness::MetadataOnly.as_str().to_string()
        } else {
            ArtifactReadiness::Executable.as_str().to_string()
        },
    );

    let idx = ArtifactIndex {
        root_path: path.to_path_buf(),
        format: "gguf".to_string(),
        family_hint: family.clone(),
        model_name: path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("inkling2")
            .to_string(),
        hidden_dim: meta.embedding_length,
        num_layers: meta.block_count,
        vocab_size: meta.vocab_size,
        max_context_len: meta.context_length.max(DEFAULT_CONTEXT_BASELINE_1M),
        content_sha256,
        tokenizer_sha256: tok_sha,
        metadata: md,
        tensors,
    };
    let importer = UniversalFamilyImporter::for_family(family);
    let graph = importer.inspect(&idx, env)?;
    Ok((idx, graph))
}

fn inspect_qwen4_gguf(path: &Path, env: &EnvSnapshot) -> CoreResult<(ArtifactIndex, GraphSpec)> {
    let reader = ShardedGgufReader::open(path)?;
    let shard_paths = discover_all_gguf_shards(path)?;
    let (_shards, content_sha256) = hash_all_shards_streaming(&shard_paths, &reader)?;
    let hp = reader.extract_model_hyperparams()?;
    let hidden_dim = hp.embedding_length;
    let num_layers = hp.block_count;
    let vocab_size = hp
        .vocab_size
        .or_else(|| {
            reader
                .tensor_info("token_embd.weight")
                .and_then(|t| t.dims.last().copied())
        })
        .ok_or(CoreError::Config(
            "qwen4exp GGUF missing vocab_size in metadata and token_embd.weight",
        ))?;

    let tok_sha = extract_gguf_embedded_tokenizer_full_sha256(reader.metadata())
        .map(|(digest, _)| digest)
        .or_else(|| {
            let parent = if path.is_dir() {
                Some(path)
            } else {
                path.parent()
            };
            parent
                .map(|d| d.join("tokenizer.json"))
                .filter(|p| p.is_file())
                .and_then(|p| content_sha256_with_sidecar(&p).ok().map(|(_, h)| h))
        })
        .ok_or(CoreError::ArtifactCorrupted(
            "qwen4exp GGUF missing real embedded or sibling tokenizer",
        ))?;

    let tensors: Vec<ArtifactTensorInfo> = reader
        .tensor_names()
        .filter_map(|name| {
            reader.tensor_info(name).map(|loc| ArtifactTensorInfo {
                name: name.to_string(),
                shape: loc.dims.clone(),
                dtype_label: crate::qwen4_expert_pool::ggml_type_name(loc.ggml_type).to_string(),
                byte_len: loc.byte_len as u64,
            })
        })
        .collect();
    let declared_ctx = reader
        .metadata()
        .get("qwen4exp.context_length")
        .and_then(|v| match v {
            tensvode_loader_gguf::GgufValue::U32(n) => Some(*n as usize),
            tensvode_loader_gguf::GgufValue::U64(n) => usize::try_from(*n).ok(),
            _ => None,
        });
    let mut md = BTreeMap::from([
        ("architecture".to_string(), "qwen4exp".to_string()),
        (
            "artifact_readiness".to_string(),
            if tensors.is_empty() {
                ArtifactReadiness::MetadataOnly.as_str().to_string()
            } else {
                ArtifactReadiness::Executable.as_str().to_string()
            },
        ),
        (
            "runtime_context_budget".to_string(),
            DEFAULT_CONTEXT_BASELINE_1M.to_string(),
        ),
    ]);
    if let Some(ctx) = declared_ctx {
        md.insert("declared_context_len".to_string(), ctx.to_string());
    }

    let idx = ArtifactIndex {
        root_path: path.to_path_buf(),
        format: "gguf".to_string(),
        family_hint: ComposeFamilyId::Qwen4Production,
        model_name: path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("qwen4exp")
            .to_string(),
        hidden_dim,
        num_layers,
        vocab_size,
        max_context_len: DEFAULT_CONTEXT_BASELINE_1M,
        content_sha256,
        tokenizer_sha256: tok_sha,
        metadata: md,
        tensors,
    };
    let importer = UniversalFamilyImporter::for_family(ComposeFamilyId::Qwen4Production);
    let graph = importer.inspect(&idx, env)?;
    Ok((idx, graph))
}

fn inspect_generic_gguf(path: &Path, env: &EnvSnapshot) -> CoreResult<(ArtifactIndex, GraphSpec)> {
    let reader = ShardedGgufReader::open(path)?;
    let shard_paths = discover_all_gguf_shards(path)?;
    let (_shards, content_sha256) = hash_all_shards_streaming(&shard_paths, &reader)?;
    let arch = reader
        .metadata()
        .get("general.architecture")
        .and_then(|v| match v {
            tensvode_loader_gguf::GgufValue::Str(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "unknown".to_string());
    let family = match arch.as_str() {
        "sensenova_loop" | "qwen3_5_text" => ComposeFamilyId::Generic(
            tensvode_model_config::loop_models::GenericModelFamily::SenseNovaLoop,
        ),
        "gemma3" => {
            ComposeFamilyId::Generic(tensvode_model_config::loop_models::GenericModelFamily::Gemma3)
        }
        "mistral" => ComposeFamilyId::Generic(
            tensvode_model_config::loop_models::GenericModelFamily::Mistral,
        ),
        "qwen3moe" => ComposeFamilyId::Generic(
            tensvode_model_config::loop_models::GenericModelFamily::Qwen3MoE,
        ),
        _ => ComposeFamilyId::DenseGgufDirect,
    };
    let hp_opt = reader.extract_model_hyperparams().ok();
    let hidden_dim = hp_opt.as_ref().map_or(0, |h| h.embedding_length);
    let num_layers = hp_opt.as_ref().map_or(0, |h| h.block_count);
    let vocab_size = hp_opt.as_ref().and_then(|h| h.vocab_size).unwrap_or(0);
    let tok_sha = extract_gguf_embedded_tokenizer_full_sha256(reader.metadata())
        .map(|(digest, _)| digest)
        .unwrap_or_default();
    let tensors: Vec<ArtifactTensorInfo> = reader
        .tensor_names()
        .filter_map(|name| {
            reader.tensor_info(name).map(|loc| ArtifactTensorInfo {
                name: name.to_string(),
                shape: loc.dims.clone(),
                dtype_label: crate::qwen4_expert_pool::ggml_type_name(loc.ggml_type).to_string(),
                byte_len: loc.byte_len as u64,
            })
        })
        .collect();
    let mut md = BTreeMap::from([
        ("architecture".to_string(), arch),
        (
            "artifact_readiness".to_string(),
            if tensors.is_empty() || tok_sha.is_empty() {
                ArtifactReadiness::MetadataOnly.as_str().to_string()
            } else {
                ArtifactReadiness::TensorsBound.as_str().to_string()
            },
        ),
        (
            "runtime_context_budget".to_string(),
            DEFAULT_CONTEXT_BASELINE_1M.to_string(),
        ),
    ]);
    if let Some(hp) = hp_opt {
        md.insert(
            "declared_context_len".to_string(),
            hp.context_length.to_string(),
        );
    }
    let idx = ArtifactIndex {
        root_path: path.to_path_buf(),
        format: "gguf".to_string(),
        family_hint: family.clone(),
        model_name: path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("gguf")
            .to_string(),
        hidden_dim,
        num_layers,
        vocab_size,
        max_context_len: DEFAULT_CONTEXT_BASELINE_1M,
        content_sha256,
        tokenizer_sha256: tok_sha,
        metadata: md,
        tensors,
    };
    let importer = UniversalFamilyImporter::for_family(family);
    let graph = importer.inspect(&idx, env)?;
    Ok((idx, graph))
}

fn inspect_hf_directory(dir: &Path, env: &EnvSnapshot) -> CoreResult<(ArtifactIndex, GraphSpec)> {
    let cfg_text = fs::read_to_string(dir.join("config.json"))
        .map_err(|e| CoreError::IoError(format!("read config.json: {e}")))?;
    let doc = tensvode_core_config::parse_json_doc(&cfg_text)?;
    let parsed = parse_hf_config_fields(&doc);
    let report = inspect_artifact_strict(dir)?;

    let hidden_dim = parsed.hidden_dim.unwrap_or(0);
    let num_layers = parsed.num_layers.unwrap_or(0);
    let vocab_size = parsed.vocab_size.unwrap_or(0);

    let mut md = BTreeMap::from([
        ("model_type".to_string(), parsed.model_type.clone()),
        ("hidden_dim".to_string(), hidden_dim.to_string()),
        ("num_layers".to_string(), num_layers.to_string()),
        (
            "artifact_readiness".to_string(),
            report.readiness.as_str().to_string(),
        ),
        (
            "runtime_context_budget".to_string(),
            report.runtime_context_budget.to_string(),
        ),
    ]);
    if let Some(decl_ctx) = report.declared_context_len {
        md.insert("declared_context_len".to_string(), decl_ctx.to_string());
    }
    if let Some(ref tmpl) = report.chat_template_sha256 {
        md.insert("chat_template_sha256".to_string(), tmpl.clone());
    }

    let idx = ArtifactIndex {
        root_path: dir.to_path_buf(),
        format: "safetensors_hf".to_string(),
        family_hint: parsed.family.clone(),
        model_name: dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&parsed.model_type)
            .to_string(),
        hidden_dim,
        num_layers,
        vocab_size,
        max_context_len: report.runtime_context_budget,
        content_sha256: report.aggregate_content_sha256,
        tokenizer_sha256: report.tokenizer_sha256.unwrap_or_default(),
        metadata: md,
        tensors: report.tensors,
    };
    let importer = UniversalFamilyImporter::for_family(parsed.family);
    let graph = importer.inspect(&idx, env)?;
    Ok((idx, graph))
}

fn inspect_jam_artifact(path: &Path, env: &EnvSnapshot) -> CoreResult<(ArtifactIndex, GraphSpec)> {
    let report = inspect_artifact_strict(path)?;
    let hidden_dim = report.hidden_dim.unwrap_or(384);
    let num_layers = report.num_layers.unwrap_or(6);
    let idx = ArtifactIndex {
        root_path: path.to_path_buf(),
        format: report.format.clone(),
        family_hint: ComposeFamilyId::JamWorldPredictor,
        model_name: report.model_name.clone(),
        hidden_dim,
        num_layers,
        vocab_size: 0,
        max_context_len: report.runtime_context_budget,
        content_sha256: report.aggregate_content_sha256,
        tokenizer_sha256: sha256_hex(b"tv-jam-continuous-latent-384-v1"),
        metadata: report.metadata,
        tensors: report.tensors,
    };
    let importer = UniversalFamilyImporter::for_family(ComposeFamilyId::JamWorldPredictor);
    let graph = importer.inspect(&idx, env)?;
    Ok((idx, graph))
}

/// Pure structural `GraphSpec` builder shared by all `FamilyImporter`s.
pub fn build_graph_spec_for_artifact(
    source: &ArtifactIndex,
    family: &ComposeFamilyId,
    env: &EnvSnapshot,
) -> CoreResult<GraphSpec> {
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "token_ids".to_string(),
        PortSpec {
            dtype: DType::INT32,
            shape: vec![DimExpr::Symbolic {
                symbol: "T".to_string(),
                min: 1,
                max: Some(source.max_context_len.max(DEFAULT_CONTEXT_BASELINE_1M)),
            }],
            layout: "row_major".to_string(),
            device: "host_or_native".to_string(),
            semantic_tag: SemanticTag::TokenIds,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: NormStage::Unnormalized,
            quant_scale: None,
        },
    );

    let hidden_port = |stage: NormStage| PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(source.hidden_dim)],
        layout: "row_major".to_string(),
        device: "host_or_native".to_string(),
        semantic_tag: SemanticTag::Hidden,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: stage,
        quant_scale: None,
    };

    let mut outputs = BTreeMap::new();
    outputs.insert(
        "epilogue.post_mix_norm".to_string(),
        hidden_port(NormStage::PostMixNorm),
    );
    outputs.insert(
        "lm_logits".to_string(),
        PortSpec {
            dtype: DType::FP32,
            shape: vec![DimExpr::Static(source.vocab_size)],
            layout: "row_major".to_string(),
            device: "host_or_native".to_string(),
            semantic_tag: SemanticTag::Logits,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: NormStage::Unnormalized,
            quant_scale: None,
        },
    );

    let mut nodes = Vec::new();
    let mut regions = Vec::new();
    let mut states = Vec::new();
    let mut weights = Vec::new();

    match family {
        ComposeFamilyId::Inkling2Fixed | ComposeFamilyId::Inkling2VarLoop => {
            let loop_start = source
                .metadata
                .get("loop_start")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6);
            let loop_end = source
                .metadata
                .get("loop_end")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(18.min(source.num_layers));
            let loop_count = source
                .metadata
                .get("loop_count")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3);
            let varying = matches!(family, ComposeFamilyId::Inkling2VarLoop);
            let swa_window = source
                .metadata
                .get("sliding_window")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4096);
            let conv_taps = source
                .metadata
                .get("shortconv_l_cache")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);

            // Prelude node
            nodes.push(NodeSpec {
                stable_id: "prelude".to_string(),
                op: "Inkling2Prelude".to_string(),
                op_version: 1,
                region_id: "prelude_region".to_string(),
                physical_layer: Some(0),
                attrs: BTreeMap::from([("layers".to_string(), format!("0..{loop_start}"))]),
                inputs: vec!["token_ids".to_string()],
                outputs: vec!["prelude.out".to_string()],
                output_ports: BTreeMap::from([(
                    "prelude.out".to_string(),
                    hidden_port(NormStage::PostNorm),
                )]),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: vec!["kv_write".to_string(), "shortconv_write".to_string()],
            });
            // Looped core node
            nodes.push(NodeSpec {
                stable_id: "loop_core".to_string(),
                op: "Inkling2LoopCore".to_string(),
                op_version: 1,
                region_id: "loop_region".to_string(),
                physical_layer: Some(loop_start),
                attrs: BTreeMap::from([
                    ("layers".to_string(), format!("{loop_start}..{loop_end}")),
                    ("controllers".to_string(), "q,k,v,ffn".to_string()),
                ]),
                inputs: vec!["prelude.out".to_string()],
                outputs: vec!["loop.pass_end".to_string(), "loop.msg".to_string()],
                output_ports: BTreeMap::from([
                    (
                        "loop.pass_end".to_string(),
                        hidden_port(NormStage::PostNorm),
                    ),
                    (
                        "loop.msg".to_string(),
                        PortSpec {
                            dtype: DType::FP32,
                            shape: vec![DimExpr::Static(source.hidden_dim.saturating_mul(4))],
                            layout: "row_major".to_string(),
                            device: "host_or_native".to_string(),
                            semantic_tag: SemanticTag::LoopMessage {
                                channel: "q,k,v,ffn".to_string(),
                            },
                            pos_encoding: PosEncodingSpec::None,
                            norm_stage: NormStage::Unnormalized,
                            quant_scale: None,
                        },
                    ),
                ]),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: vec!["kv_write".to_string(), "shortconv_write".to_string()],
            });
            // Epilogue & LM head
            nodes.push(NodeSpec {
                stable_id: "epilogue".to_string(),
                op: "Inkling2Epilogue".to_string(),
                op_version: 1,
                region_id: "coda_region".to_string(),
                physical_layer: Some(loop_end),
                attrs: BTreeMap::from([(
                    "layers".to_string(),
                    format!("{loop_end}..{}", source.num_layers),
                )]),
                inputs: vec!["loop.pass_end".to_string()],
                outputs: vec![
                    "epilogue.post_mix_norm".to_string(),
                    "lm_logits".to_string(),
                ],
                output_ports: BTreeMap::from([(
                    "epilogue.post_mix_norm".to_string(),
                    hidden_port(NormStage::PostMixNorm),
                )]),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: vec!["kv_write".to_string()],
            });

            regions.push(RegionSpec {
                region_id: "prelude_region".to_string(),
                kind: RegionKind::Sequence,
                node_ids: vec!["prelude".to_string()],
                state_ids: vec!["prelude.kv".to_string(), "prelude.sconv".to_string()],
            });
            regions.push(RegionSpec {
                region_id: "loop_region".to_string(),
                kind: RegionKind::Repeat {
                    min_passes: if varying { 1 } else { loop_count },
                    max_passes: if varying { 5 } else { loop_count },
                    default_passes: loop_count,
                    allowed_passes: if varying {
                        vec![1, 2, 3, 4, 5]
                    } else {
                        vec![loop_count]
                    },
                    varying,
                },
                node_ids: vec!["loop_core".to_string()],
                state_ids: vec![
                    "slot.0.kv".to_string(),
                    "slot.0.pos".to_string(),
                    "slot.0.sconv_q".to_string(),
                    "slot.0.sconv_k".to_string(),
                    "slot.0.sconv_v".to_string(),
                    "slot.0.sconv_o".to_string(),
                ],
            });
            regions.push(RegionSpec {
                region_id: "coda_region".to_string(),
                kind: RegionKind::Sequence,
                node_ids: vec!["epilogue".to_string()],
                state_ids: vec!["coda.kv".to_string()],
            });

            // Explicit per-slot state members (`F17`: prelude, loop_core, coda KV + short-convs)
            states.push(StateSpec {
                state_id: "prelude.kv".to_string(),
                kind: StateKind::SlidingRingKv { window: swa_window },
                slot_index: 0,
                readers: vec!["prelude".to_string()],
                writers: vec!["prelude".to_string()],
                rollback_strategy: RollbackStrategy::TwoPhaseShadowBuffer,
            });
            states.push(StateSpec {
                state_id: "prelude.sconv".to_string(),
                kind: StateKind::ShortConv { taps: conv_taps },
                slot_index: 1,
                readers: vec!["prelude".to_string()],
                writers: vec!["prelude".to_string()],
                rollback_strategy: RollbackStrategy::TwoPhaseShadowBuffer,
            });
            states.push(StateSpec {
                state_id: "slot.0.kv".to_string(),
                kind: StateKind::SlidingRingKv { window: swa_window },
                slot_index: 2,
                readers: vec!["loop_core".to_string()],
                writers: vec!["loop_core".to_string()],
                rollback_strategy: RollbackStrategy::TwoPhaseShadowBuffer,
            });
            states.push(StateSpec {
                state_id: "slot.0.pos".to_string(),
                kind: StateKind::PosTable,
                slot_index: 3,
                readers: vec!["loop_core".to_string()],
                writers: vec!["loop_core".to_string()],
                rollback_strategy: RollbackStrategy::TwoPhaseShadowBuffer,
            });
            for (c_idx, ch) in ["q", "k", "v", "o"].iter().enumerate() {
                states.push(StateSpec {
                    state_id: format!("slot.0.sconv_{ch}"),
                    kind: StateKind::ShortConv { taps: conv_taps },
                    slot_index: 4 + c_idx,
                    readers: vec!["loop_core".to_string()],
                    writers: vec!["loop_core".to_string()],
                    rollback_strategy: RollbackStrategy::TwoPhaseShadowBuffer,
                });
            }
            states.push(StateSpec {
                state_id: "coda.kv".to_string(),
                kind: StateKind::SlidingRingKv { window: swa_window },
                slot_index: 8,
                readers: vec!["epilogue".to_string()],
                writers: vec!["epilogue".to_string()],
                rollback_strategy: RollbackStrategy::TwoPhaseShadowBuffer,
            });
        }
        ComposeFamilyId::Qwen4Production => {
            outputs.insert(
                "epilogue.hc_streams_raw".to_string(),
                PortSpec {
                    dtype: DType::FP32,
                    shape: vec![DimExpr::Static(source.hidden_dim.saturating_mul(4))],
                    layout: "row_major".to_string(),
                    device: "host_or_native".to_string(),
                    semantic_tag: SemanticTag::HcStreamsRaw,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::Unnormalized,
                    quant_scale: None,
                },
            );
            nodes.push(NodeSpec {
                stable_id: "qwen4_native_backbone".to_string(),
                op: "Qwen4ExpNativeBackbone".to_string(),
                op_version: 1,
                region_id: "qwen4_native".to_string(),
                physical_layer: Some(0),
                attrs: BTreeMap::from([("layers".to_string(), source.num_layers.to_string())]),
                inputs: vec!["token_ids".to_string()],
                outputs: vec![
                    "epilogue.post_mix_norm".to_string(),
                    "epilogue.hc_streams_raw".to_string(),
                    "lm_logits".to_string(),
                ],
                output_ports: BTreeMap::from([(
                    "epilogue.post_mix_norm".to_string(),
                    hidden_port(NormStage::PostMixNorm),
                )]),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: vec!["deltanet_state".to_string(), "kv_write".to_string()],
            });
            regions.push(RegionSpec {
                region_id: "qwen4_native".to_string(),
                kind: RegionKind::OpaqueNativeRegion {
                    backend_hint: "qwen4exp".to_string(),
                    supported_sites: vec![
                        "epilogue.post_mix_norm".to_string(),
                        "epilogue.hc_streams_raw".to_string(),
                    ],
                    unsupported_reason: None,
                },
                node_ids: vec!["qwen4_native_backbone".to_string()],
                state_ids: vec!["qwen4.deltanet".to_string(), "qwen4.kv".to_string()],
            });
            states.push(StateSpec {
                state_id: "qwen4.deltanet".to_string(),
                kind: StateKind::DeltaNetRecurrent,
                slot_index: 0,
                readers: vec!["qwen4_native_backbone".to_string()],
                writers: vec!["qwen4_native_backbone".to_string()],
                rollback_strategy: RollbackStrategy::SnapshotRestore,
            });
            states.push(StateSpec {
                state_id: "qwen4.kv".to_string(),
                kind: StateKind::FullKv,
                slot_index: 1,
                readers: vec!["qwen4_native_backbone".to_string()],
                writers: vec!["qwen4_native_backbone".to_string()],
                rollback_strategy: RollbackStrategy::SnapshotRestore,
            });
        }
        ComposeFamilyId::MicroSecHybrid
        | ComposeFamilyId::DenseHf
        | ComposeFamilyId::Qwen4Reference
            if source
                .metadata
                .get("artifact_readiness")
                .map(String::as_str)
                == Some(ArtifactReadiness::MetadataOnly.as_str()) =>
        {
            nodes.push(NodeSpec {
                stable_id: "metadata_only_unbound".to_string(),
                op: "OpaqueUnsupported".to_string(),
                op_version: 1,
                region_id: "opaque".to_string(),
                physical_layer: None,
                attrs: BTreeMap::from([(
                    "unsupported_reason".to_string(),
                    "artifact is MetadataOnly (no bound weight shards); cannot compile or execute"
                        .to_string(),
                )]),
                inputs: vec!["token_ids".to_string()],
                outputs: vec![
                    "epilogue.post_mix_norm".to_string(),
                    "lm_logits".to_string(),
                ],
                output_ports: BTreeMap::new(),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: Vec::new(),
            });
            regions.push(RegionSpec {
                region_id: "opaque".to_string(),
                kind: RegionKind::OpaqueNativeRegion {
                    backend_hint: family.as_str(),
                    supported_sites: Vec::new(),
                    unsupported_reason: Some(
                        "artifact is MetadataOnly (no bound weight shards); bind real tensors before execution"
                            .to_string(),
                    ),
                },
                node_ids: vec!["metadata_only_unbound".to_string()],
                state_ids: Vec::new(),
            });
        }
        ComposeFamilyId::MicroSecHybrid
        | ComposeFamilyId::DenseHf
        | ComposeFamilyId::Qwen4Reference => {
            let mut prev = "token_ids".to_string();
            let mut layer_node_ids = Vec::with_capacity(source.num_layers.max(1));
            for l in 0..source.num_layers.max(1) {
                let nid = format!("layer.{l}");
                let out = format!("layer.{l}.out");
                nodes.push(NodeSpec {
                    stable_id: nid.clone(),
                    op: "TransformerLayer".to_string(),
                    op_version: 1,
                    region_id: "backbone".to_string(),
                    physical_layer: Some(l),
                    attrs: BTreeMap::new(),
                    inputs: vec![prev],
                    outputs: vec![out.clone()],
                    output_ports: BTreeMap::from([(out.clone(), hidden_port(NormStage::PostNorm))]),
                    input_ports: BTreeMap::new(),
                    params: vec![format!("layer.{l}.weights")],
                    effects: vec!["kv_write".to_string()],
                });
                weights.push(WeightRef {
                    param_id: format!("layer.{l}.weights"),
                    artifact_sha256: source.content_sha256.clone(),
                    tensor_key: format!("model.layers.{l}"),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: true,
                });
                states.push(StateSpec {
                    state_id: format!("layer.{l}.kv"),
                    kind: StateKind::FullKv,
                    slot_index: l,
                    readers: vec![nid.clone()],
                    writers: vec![nid.clone()],
                    rollback_strategy: RollbackStrategy::SnapshotRestore,
                });
                layer_node_ids.push(nid);
                prev = out;
            }
            nodes.push(NodeSpec {
                stable_id: "final_norm_and_head".to_string(),
                op: "FinalNormLmHead".to_string(),
                op_version: 1,
                region_id: "epilogue".to_string(),
                physical_layer: None,
                attrs: BTreeMap::new(),
                inputs: vec![prev],
                outputs: vec![
                    "epilogue.post_mix_norm".to_string(),
                    "lm_logits".to_string(),
                ],
                output_ports: BTreeMap::from([(
                    "epilogue.post_mix_norm".to_string(),
                    hidden_port(NormStage::PostMixNorm),
                )]),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: Vec::new(),
            });
            regions.push(RegionSpec {
                region_id: "backbone".to_string(),
                kind: RegionKind::Sequence,
                node_ids: layer_node_ids,
                state_ids: (0..source.num_layers.max(1))
                    .map(|l| format!("layer.{l}.kv"))
                    .collect(),
            });
        }
        ComposeFamilyId::JamWorldPredictor => {
            inputs.clear();
            outputs.clear();
            let sym_t = DimExpr::Symbolic {
                symbol: "T".to_string(),
                min: 1,
                max: Some(source.max_context_len.max(DEFAULT_CONTEXT_BASELINE_1M)),
            };
            inputs.insert(
                "world_state".to_string(),
                PortSpec {
                    dtype: DType::FP32,
                    shape: vec![sym_t.clone(), DimExpr::Static(source.hidden_dim)],
                    layout: "row_major".to_string(),
                    device: "host_or_native".to_string(),
                    semantic_tag: SemanticTag::Hidden,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::Unnormalized,
                    quant_scale: None,
                },
            );
            inputs.insert(
                "condition_tokens".to_string(),
                PortSpec {
                    dtype: DType::FP32,
                    shape: vec![sym_t, DimExpr::Static(source.hidden_dim)],
                    layout: "row_major".to_string(),
                    device: "host_or_native".to_string(),
                    semantic_tag: SemanticTag::Hidden,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::Unnormalized,
                    quant_scale: None,
                },
            );
            outputs.insert(
                "predictor.hidden".to_string(),
                hidden_port(NormStage::PostNorm),
            );
            outputs.insert(
                "predictor.delta".to_string(),
                hidden_port(NormStage::Unnormalized),
            );
            outputs.insert(
                "predictor.successor".to_string(),
                hidden_port(NormStage::Unnormalized),
            );

            let bindable = source
                .metadata
                .get("bindable")
                .map_or(!source.tensors.is_empty(), |v| v == "true");
            if !bindable {
                nodes.push(NodeSpec {
                    stable_id: "jam_unbound_incomplete".to_string(),
                    op: "OpaqueUnsupported".to_string(),
                    op_version: 1,
                    region_id: "opaque".to_string(),
                    physical_layer: None,
                    attrs: BTreeMap::from([(
                        "unsupported_reason".to_string(),
                        "JAM artifact is incomplete (cache_ready=false or bindable=false); cannot bind predictor graph"
                            .to_string(),
                    )]),
                    inputs: vec!["world_state".to_string(), "condition_tokens".to_string()],
                    outputs: vec![
                        "predictor.hidden".to_string(),
                        "predictor.delta".to_string(),
                        "predictor.successor".to_string(),
                    ],
                    output_ports: BTreeMap::new(),
                    input_ports: BTreeMap::new(),
                    params: Vec::new(),
                    effects: Vec::new(),
                });
                regions.push(RegionSpec {
                    region_id: "opaque".to_string(),
                    kind: RegionKind::OpaqueNativeRegion {
                        backend_hint: "jam_world_predictor".to_string(),
                        supported_sites: Vec::new(),
                        unsupported_reason: Some(
                            "incomplete JAM directory (missing checkpoint_manifest.json or model.ckpt)"
                                .to_string(),
                        ),
                    },
                    node_ids: vec!["jam_unbound_incomplete".to_string()],
                    state_ids: Vec::new(),
                });
            } else {
                let cfg = if let Some(prof) = source
                    .metadata
                    .get("profile")
                    .and_then(|p| tensvode_model_jam::lookup_pinned_jam_profile(p))
                {
                    prof.config
                } else if source.hidden_dim == 768 && source.num_layers == 12 {
                    tensvode_model_jam::JamPredictorConfig::jam_robotwin_base()
                } else if source.root_path.is_dir()
                    && source
                        .root_path
                        .join(tensvode_model_jam::PREDICTOR_MANIFEST_FILE)
                        .is_file()
                    && let Ok(loaded) =
                        tensvode_model_jam::JamStandaloneBundle::load_verified(&source.root_path)
                {
                    loaded.manifest.config
                } else {
                    tensvode_model_jam::JamPredictorConfig::jam_libero_small()
                };
                let tensor_specs = tensvode_model_jam::expected_predictor_tensor_specs(&cfg);
                let mut shared_params = Vec::new();
                let mut layer_params: Vec<Vec<String>> = vec![Vec::new(); source.num_layers.max(1)];
                for (tname, _shape) in tensor_specs {
                    let pid = format!("predictor.{tname}");
                    if let Some(rest) = tname.strip_prefix("layers.")
                        && let Some((l_str, _)) = rest.split_once('.')
                        && let Ok(l_idx) = l_str.parse::<usize>()
                        && l_idx < layer_params.len()
                    {
                        layer_params[l_idx].push(pid.clone());
                    } else {
                        shared_params.push(pid.clone());
                    }
                    weights.push(WeightRef {
                        param_id: pid,
                        artifact_sha256: source.content_sha256.clone(),
                        tensor_key: tname,
                        slice_bounds: None,
                        shard_axis: None,
                        transpose: false,
                        ggml_or_nf4_layout: "F32".to_string(),
                        block_elems: 1,
                        alias_group: None,
                        provenance: WeightProvenance::Artifact,
                        trainable: true,
                    });
                }

                let mut prev = "world_state".to_string();
                let mut predictor_nodes = Vec::with_capacity(source.num_layers.max(1) + 1);
                let mut predictor_states = Vec::with_capacity(source.num_layers.max(1));
                for (l, l_params) in layer_params.into_iter().enumerate() {
                    let nid = format!("predictor.layer.{l}");
                    let out = format!("predictor.layer.{l}.out");
                    nodes.push(NodeSpec {
                        stable_id: nid.clone(),
                        op: "TransformerLayer".to_string(),
                        op_version: 1,
                        region_id: "predictor".to_string(),
                        physical_layer: Some(l),
                        attrs: BTreeMap::from([
                            (
                                "attn_rope".to_string(),
                                "interleaved_before_qk_rms".to_string(),
                            ),
                            ("qk_rms_eps".to_string(), "1e-6".to_string()),
                            ("ln_eps".to_string(), "1e-5".to_string()),
                        ]),
                        inputs: vec![prev, "condition_tokens".to_string()],
                        outputs: vec![out.clone()],
                        output_ports: BTreeMap::from([(
                            out.clone(),
                            hidden_port(NormStage::PostNorm),
                        )]),
                        input_ports: BTreeMap::new(),
                        params: l_params,
                        effects: vec!["kv_write".to_string()],
                    });
                    let sid = format!("predictor.layer.{l}.kv");
                    states.push(StateSpec {
                        state_id: sid.clone(),
                        kind: StateKind::SlidingRingKv { window: 12 },
                        slot_index: l,
                        readers: vec![nid.clone()],
                        writers: vec![nid.clone()],
                        rollback_strategy: RollbackStrategy::SnapshotRestore,
                    });
                    predictor_nodes.push(nid);
                    predictor_states.push(sid);
                    prev = out;
                }
                let head_nid = "predictor.latent_rate_head".to_string();
                nodes.push(NodeSpec {
                    stable_id: head_nid.clone(),
                    op: "ActionHead".to_string(),
                    op_version: 1,
                    region_id: "predictor".to_string(),
                    physical_layer: None,
                    attrs: BTreeMap::from([
                        ("reference_dt".to_string(), "0.05".to_string()),
                        (
                            "successor_rule".to_string(),
                            "z_plus_rate_times_dt".to_string(),
                        ),
                    ]),
                    inputs: vec![prev, "world_state".to_string()],
                    outputs: vec![
                        "predictor.hidden".to_string(),
                        "predictor.delta".to_string(),
                        "predictor.successor".to_string(),
                    ],
                    output_ports: BTreeMap::from([
                        (
                            "predictor.hidden".to_string(),
                            hidden_port(NormStage::PostNorm),
                        ),
                        (
                            "predictor.delta".to_string(),
                            hidden_port(NormStage::Unnormalized),
                        ),
                        (
                            "predictor.successor".to_string(),
                            hidden_port(NormStage::Unnormalized),
                        ),
                    ]),
                    input_ports: BTreeMap::new(),
                    params: shared_params,
                    effects: Vec::new(),
                });
                predictor_nodes.push(head_nid);
                regions.push(RegionSpec {
                    region_id: "predictor".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: predictor_nodes,
                    state_ids: predictor_states,
                });
            }
        }
        other => {
            nodes.push(NodeSpec {
                stable_id: "opaque_unsupported".to_string(),
                op: "OpaqueUnsupported".to_string(),
                op_version: 1,
                region_id: "opaque".to_string(),
                physical_layer: None,
                attrs: BTreeMap::from([(
                    "unsupported_reason".to_string(),
                    format!("family `{}` supports inspect only in v0.3", other.as_str()),
                )]),
                inputs: vec!["token_ids".to_string()],
                outputs: vec![
                    "epilogue.post_mix_norm".to_string(),
                    "lm_logits".to_string(),
                ],
                output_ports: BTreeMap::new(),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: Vec::new(),
            });
            regions.push(RegionSpec {
                region_id: "opaque".to_string(),
                kind: RegionKind::OpaqueNativeRegion {
                    backend_hint: other.as_str(),
                    supported_sites: Vec::new(),
                    unsupported_reason: Some(format!(
                        "family `{}` is inspect-only in v0.3; recomposition fails closed with E_FAMILY_UNSUPPORTED",
                        other.as_str()
                    )),
                },
                node_ids: vec!["opaque_unsupported".to_string()],
                state_ids: Vec::new(),
            });
        }
    }

    let mut source_digests = BTreeMap::new();
    source_digests.insert(
        "base_content_sha256".to_string(),
        source.content_sha256.clone(),
    );
    source_digests.insert(
        "tokenizer_sha256".to_string(),
        source.tokenizer_sha256.clone(),
    );
    source_digests.insert("env_snapshot_digest".to_string(), env.digest.clone());

    Ok(GraphSpec {
        schema: TV_COMPOSE_SCHEMA_V1.to_string(),
        opset: 1,
        family: family.clone(),
        model_name: source.model_name.clone(),
        hidden_dim: source.hidden_dim,
        vocab_size: source.vocab_size,
        max_context_len: source.max_context_len.max(DEFAULT_CONTEXT_BASELINE_1M),
        inputs,
        outputs,
        nodes,
        regions,
        states,
        weights,
        observers: Vec::new(),
        source_digests,
    })
}
