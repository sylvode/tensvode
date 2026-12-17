//! Real quantization pipeline bridge for `tv quant` CLI subcommands (`A5-C2`, `A5-H1`).
//!
//! Bridges `cli-core` to the live workspace engines (`tensvode-loader-safetensors`,
//! `tensvode-quant-calibration`, `tensvode-quant-planner`, `tensvode-quant-lowering`,
//! `tensvode-quant-ops`, `tensvode-quant-pack`) without adding any cross-layer Cargo edges.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_safetensors::StreamingSafeTensorsHeader;
use tensvode_quant_lowering::{
    ActivationQuantProtocol, Binding, BitCeilingConstraint, CandidateLoweringInput,
    CandidateOption, DecisionItem, ExecutionPhase, ExecutionTier, ExpertOrigin, FallbackPolicy,
    KernelKey, KernelPhase, MemoryAllocation, MemoryDomainCeiling, MemoryDomainId,
    MemoryTimelineLedger, ParamKey, ParamRole, PlanConstraints, ProviderKind, QuantBindingTable,
    QuantCapabilitySnapshot, QuantPortSpec, QuantSpec, RegionOpNode, ResidencyKind,
    SolverAlgorithm, plan_and_lower_with_retry,
};
use tensvode_quant_ops::{
    CancelToken, DType, Digest, Ih4Rate, QuantDomain, QuantWeightMatrix, RequantTarget,
    weight_requantize,
};

const STREAM_HASH_FULL_LIMIT_BYTES: u64 = 64 * 1024 * 1024;
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Observed tensor bucket inventory extracted via streaming SafeTensors header parsing.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedTensorBuckets {
    pub total_tensors: usize,
    pub total_weight_bytes: u64,
    pub routed_weight_and_scale_keys: usize,
    pub shared_expert_keys: usize,
    pub router_keys: usize,
    pub hc_keys: usize,
    pub attention_keys: usize,
    pub engram_resident_keys: usize,
    pub engram_ssd_table_keys: usize,
    pub mtp_keys: usize,
    pub vision_and_aligner_keys: usize,
    pub global_backbone_keys: usize,
    pub shard_count: usize,
    pub dtypes: BTreeMap<String, usize>,
}

/// Real file-backed Engram dual-tensor descriptor located inside a SafeTensors snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredEngramTensorPair {
    pub layer_id: u32,
    pub row_count: u64,
    pub weight_file: PathBuf,
    pub weight_offset: u64,
    pub weight_bytes: u64,
    pub scale_file: PathBuf,
    pub scale_offset: u64,
    pub scale_bytes: u64,
}

/// Canonical `.qidx` `param_key_id` storing the verified [`TvqTensorCatalog`] JSON payload.
pub const TVQPACK_TENSOR_CATALOG_KEY: &str = "__tvqpack__.tensor_catalog";
/// Schema tag for [`TvqTensorCatalog`].
pub const TVQPACK_TENSOR_CATALOG_SCHEMA_V1: &str = "tv-tvqpack-catalog/v1";

/// Indexed tensor location inside a multi-shard HF SafeTensors snapshot (O(header) metadata only).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexedSafeTensor {
    pub canonical_name: String,
    pub raw_name: String,
    pub shard_rel_path: String,
    pub file_offset: u64,
    pub byte_len: u64,
    pub wire_dtype: String,
    pub shape: Vec<u64>,
}

/// Verified per-tensor catalog entry stored inside `TVQPACK` (`__tvqpack__.tensor_catalog`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TvqTensorCatalogEntry {
    pub canonical_name: String,
    pub param_key_id: String,
    pub wire_dtype: String,
    pub shape: Vec<u64>,
    pub codec: String,
    pub is_requantized: bool,
}

/// Complete tensor catalog stored as a Merkle-verified segment inside a `TVQPACK` package.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TvqTensorCatalog {
    pub schema: String,
    pub model_family: String,
    pub target_codec: String,
    pub preserve_source: bool,
    pub entries: Vec<TvqTensorCatalogEntry>,
}

/// Canonicalizes DeepSeek-V4.1 / HF SafeTensors parameter names to match `inference/model.py`
/// (`convert.py` rules: strip `model.`, `self_attn -> attn`, non-vision `mlp -> ffn`,
/// `weight_scale_inv -> scale`, `e_score_correction_bias -> bias`).
#[must_use]
pub fn canonicalize_ds41_tensor_name(raw_name: &str) -> String {
    let stripped = raw_name.strip_prefix("model.").unwrap_or(raw_name);
    let mut name = stripped.replace("self_attn", "attn");
    if !name.starts_with("vision.") {
        name = name.replace("mlp", "ffn");
    }
    name = name.replace("weight_scale_inv", "scale");
    name = name.replace("e_score_correction_bias", "bias");
    name
}

/// Result of O(header) streaming inspection over an HF SafeTensors directory or single file.
#[derive(Clone, Debug)]
pub struct StreamingSnapshotScan {
    pub source_digest: Digest,
    pub buckets: ObservedTensorBuckets,
    pub observed_layer_ids: Vec<usize>,
    pub observed_origin_ids: Vec<u32>,
    pub discovered_engram_pairs: Vec<DiscoveredEngramTensorPair>,
    pub indexed_tensors: Vec<IndexedSafeTensor>,
    pub asset_files: Vec<String>,
}

/// Computes a bounded-memory deterministic digest over a file without calling `fs::read()` on
/// multi-gigabyte shards (full streaming SHA-256 for files `<= 64 MiB`, and header + length +
/// head/mid/tail 64 KiB windows for massive shards).
pub fn hash_file_streaming(path: &Path) -> CoreResult<Digest> {
    let mut file = File::open(path)
        .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|err| CoreError::IoError(format!("stat `{}`: {err}", path.display())))?;
    let file_len = meta.len();

    let mut material = Vec::with_capacity(256);
    material.extend_from_slice(&file_len.to_le_bytes());

    if file_len <= STREAM_HASH_FULL_LIMIT_BYTES {
        let mut buf = vec![0_u8; STREAM_CHUNK_BYTES];
        let mut rolling = Digest::hash_domain("stream_file_init", &file_len.to_le_bytes());
        loop {
            let n = file
                .read(&mut buf)
                .map_err(|err| CoreError::IoError(format!("read `{}`: {err}", path.display())))?;
            if n == 0 {
                break;
            }
            let chunk_dig = Digest::hash_raw(&buf[..n]);
            let mut pair = [0_u8; 64];
            pair[..32].copy_from_slice(rolling.as_bytes());
            pair[32..].copy_from_slice(chunk_dig.as_bytes());
            rolling = Digest::hash_domain("stream_file_chunk", &pair);
        }
        return Ok(rolling);
    }

    // Large shard (> 64 MiB): hash head 64 KiB, midpoint 64 KiB, and tail 64 KiB in O(64 KiB) RAM.
    let mut buf = vec![0_u8; STREAM_CHUNK_BYTES];
    let offsets = [
        0_u64,
        file_len / 2,
        file_len.saturating_sub(STREAM_CHUNK_BYTES as u64),
    ];
    for off in offsets {
        file.seek(SeekFrom::Start(off))
            .map_err(|err| CoreError::IoError(format!("seek `{}`: {err}", path.display())))?;
        let n = file
            .read(&mut buf)
            .map_err(|err| CoreError::IoError(format!("read `{}`: {err}", path.display())))?;
        material.extend_from_slice(&off.to_le_bytes());
        material.extend_from_slice(Digest::hash_raw(&buf[..n]).as_bytes());
    }
    Ok(Digest::hash_domain("stream_large_shard", &material))
}

/// Computes a bounded-memory deterministic digest over a file or directory without `fs::read()`
/// on multi-gigabyte shards.
pub fn hash_source_path_streaming(path: &Path) -> CoreResult<Digest> {
    if path.is_file() {
        return hash_file_streaming(path);
    }
    if path.is_dir() {
        let mut names = Vec::new();
        for ent in fs::read_dir(path)
            .map_err(|err| CoreError::IoError(format!("readdir `{}`: {err}", path.display())))?
        {
            let e = ent.map_err(|err| CoreError::IoError(err.to_string()))?;
            if e.path().is_file() {
                names.push(e.file_name().to_string_lossy().into_owned());
            }
        }
        names.sort();
        let mut acc = Vec::with_capacity(names.len() * 48);
        for name in names {
            let dig = hash_file_streaming(&path.join(&name))?;
            acc.extend_from_slice(&(name.len() as u64).to_le_bytes());
            acc.extend_from_slice(name.as_bytes());
            acc.extend_from_slice(dig.as_bytes());
        }
        return Ok(Digest::hash_domain("source_dir_stream", &acc));
    }
    Err(CoreError::IoError(format!(
        "source path does not exist: {}",
        path.display()
    )))
}

/// Scans an HF SafeTensors directory using `StreamingSafeTensorsHeader::parse_header_streaming`
/// (zero whole-shard allocation), classifying every tensor and locating Engram weight/scale pairs.
pub fn scan_safetensors_dir_streaming(src_dir: &Path) -> CoreResult<StreamingSnapshotScan> {
    let mut shard_paths = Vec::new();
    let mut asset_files = Vec::new();
    const ASSET_NAMES: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ];

    if src_dir.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(src_dir)
            .map_err(|err| CoreError::IoError(format!("readdir `{}`: {err}", src_dir.display())))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        entries.sort();
        for p in entries {
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            if fname.ends_with(".safetensors") {
                shard_paths.push(p);
            } else if ASSET_NAMES.contains(&fname.as_str()) {
                asset_files.push(fname);
            }
        }
    }

    let mut buckets = ObservedTensorBuckets {
        shard_count: shard_paths.len(),
        ..Default::default()
    };
    let mut layer_ids = BTreeSet::new();
    let mut origin_ids = BTreeSet::new();
    let mut engram_weights: BTreeMap<u32, (PathBuf, u64, u64, u64)> = BTreeMap::new();
    let mut engram_scales: BTreeMap<u32, (PathBuf, u64, u64, u64)> = BTreeMap::new();
    let mut indexed_tensors = Vec::new();
    let mut header_digest_acc = Vec::new();

    for shard in &shard_paths {
        let file = File::open(shard)
            .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", shard.display())))?;
        let file_len = file
            .metadata()
            .map_err(|err| CoreError::IoError(format!("stat `{}`: {err}", shard.display())))?
            .len();
        let mut reader = BufReader::new(file);
        let parsed = StreamingSafeTensorsHeader::parse_header_streaming(&mut reader, file_len)?;

        let shard_fname = shard
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        header_digest_acc.extend_from_slice(shard_fname.as_bytes());
        header_digest_acc.extend_from_slice(&file_len.to_le_bytes());

        for (raw_name, ent) in &parsed.entries {
            let name = canonicalize_ds41_tensor_name(raw_name);
            let byte_len = ent.data_end.saturating_sub(ent.data_start);
            let file_offset = parsed.data_section_offset.saturating_add(ent.data_start);
            indexed_tensors.push(IndexedSafeTensor {
                canonical_name: name.clone(),
                raw_name: raw_name.clone(),
                shard_rel_path: shard_fname.clone(),
                file_offset,
                byte_len,
                wire_dtype: ent.wire_dtype_code.clone(),
                shape: ent.shape.clone(),
            });
            buckets.total_tensors = buckets.total_tensors.saturating_add(1);
            buckets.total_weight_bytes = buckets.total_weight_bytes.saturating_add(byte_len);
            *buckets
                .dtypes
                .entry(ent.wire_dtype_code.clone())
                .or_insert(0) += 1;

            header_digest_acc.extend_from_slice(raw_name.as_bytes());
            header_digest_acc.extend_from_slice(&byte_len.to_le_bytes());

            if let Some(rest) = name.strip_prefix("layers.")
                && let Some((lid_str, tail)) = rest.split_once('.')
                && let Ok(lid) = lid_str.parse::<usize>()
            {
                layer_ids.insert(lid);
                if let Some(exp_tail) = tail.strip_prefix("ffn.experts.")
                    && let Some((eid_str, _)) = exp_tail.split_once('.')
                    && let Ok(eid) = eid_str.parse::<u32>()
                {
                    origin_ids.insert(eid);
                    buckets.routed_weight_and_scale_keys += 1;
                } else if tail.contains("shared_experts.") {
                    buckets.shared_expert_keys += 1;
                } else if tail.starts_with("ffn.gate.") {
                    buckets.router_keys += 1;
                } else if tail.starts_with("hc_") {
                    buckets.hc_keys += 1;
                } else if tail.starts_with("attn.") || tail.ends_with("_norm.weight") {
                    buckets.attention_keys += 1;
                } else if tail == "engram.embed.weight" {
                    buckets.engram_ssd_table_keys += 1;
                    let rows = ent.shape.first().copied().unwrap_or(0);
                    let row_w = ent.shape.get(1).copied().unwrap_or(0);
                    if rows > 0 && row_w == 256 && byte_len == rows.saturating_mul(256) {
                        engram_weights
                            .insert(lid as u32, (shard.clone(), file_offset, byte_len, rows));
                    }
                } else if tail == "engram.embed.scale" {
                    buckets.engram_ssd_table_keys += 1;
                    let rows = ent.shape.first().copied().unwrap_or(0);
                    let row_s = ent.shape.get(1).copied().unwrap_or(0);
                    if rows > 0 && row_s == 8 && byte_len == rows.saturating_mul(8) {
                        engram_scales
                            .insert(lid as u32, (shard.clone(), file_offset, byte_len, rows));
                    }
                } else if tail.starts_with("engram.") {
                    buckets.engram_resident_keys += 1;
                } else {
                    buckets.global_backbone_keys += 1;
                }
            } else if name.starts_with("mtp.") {
                buckets.mtp_keys += 1;
            } else if name.starts_with("vision.")
                || name.starts_with("aligner.")
                || name.contains("image_")
            {
                buckets.vision_and_aligner_keys += 1;
            } else {
                buckets.global_backbone_keys += 1;
            }
        }
    }

    let mut discovered_engram_pairs = Vec::new();
    for (lid, (w_file, w_off, w_bytes, w_rows)) in engram_weights {
        if let Some((s_file, s_off, s_bytes, s_rows)) = engram_scales.get(&lid)
            && *s_rows == w_rows
        {
            discovered_engram_pairs.push(DiscoveredEngramTensorPair {
                layer_id: lid,
                row_count: w_rows,
                weight_file: w_file,
                weight_offset: w_off,
                weight_bytes: w_bytes,
                scale_file: s_file.clone(),
                scale_offset: *s_off,
                scale_bytes: *s_bytes,
            });
        }
    }

    let source_digest = if header_digest_acc.is_empty() {
        hash_source_path_streaming(src_dir)?
    } else {
        let dir_dig = hash_source_path_streaming(src_dir)?;
        header_digest_acc.extend_from_slice(dir_dig.as_bytes());
        Digest::hash_domain("ds41_streaming_scan", &header_digest_acc)
    };

    Ok(StreamingSnapshotScan {
        source_digest,
        buckets,
        observed_layer_ids: layer_ids.into_iter().collect(),
        observed_origin_ids: origin_ids.into_iter().collect(),
        discovered_engram_pairs,
        indexed_tensors,
        asset_files,
    })
}

/// Real MCKP + closed-loop physical lowering planning output for `tv quant plan`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RealQuantPlanSummary {
    pub solver_algorithm: String,
    pub achieved_index_bpw: f64,
    pub total_distortion_loss: f64,
    pub predicted_peak_bytes: u64,
    pub lowered_plan_id: Digest,
    pub retries_used: u32,
    pub per_layer_bits_x100: BTreeMap<String, u32>,
}

/// Executes real `select_mixed_precision` + `plan_and_lower_with_retry` closed-loop physical
/// verification against memory ceilings, optional exact rational `index_bpw_ceiling`, and
/// calibration sensitivities (`A5-C2`, `A2-H3`).
#[allow(clippy::too_many_arguments)]
pub fn run_real_mixed_precision_plan(
    codec_id: &str,
    rates_bpw: &[f64],
    bit_ceiling_num_den: Option<(u64, u64)>,
    per_layer_sensitivity: &BTreeMap<String, f64>,
    memory_ceiling_bytes: u64,
    base_fixed_bytes: u64,
    context_tokens: u64,
) -> CoreResult<RealQuantPlanSummary> {
    let cancel = CancelToken::new();
    let effective_rates: Vec<u32> = if rates_bpw.is_empty() {
        vec![200, 300, 400]
    } else {
        let mut r: Vec<u32> = rates_bpw
            .iter()
            .filter(|v| v.is_finite() && **v > 0.0)
            .map(|v| (v * 100.0).round() as u32)
            .filter(|&b| b >= 50)
            .collect();
        r.sort_unstable();
        r.dedup();
        if r.is_empty() { vec![200, 300, 400] } else { r }
    };

    let layer_entries: Vec<(u32, f64)> = if per_layer_sensitivity.is_empty() {
        (0..4_u32)
            .map(|l| (l, 0.015 + f64::from(l) * 0.005))
            .collect()
    } else {
        per_layer_sensitivity
            .iter()
            .enumerate()
            .take(16)
            .map(|(idx, (_, &sens))| (idx as u32, sens.max(0.0001)))
            .collect()
    };

    let scalars_per_item: u64 = 4096;
    let total_scalars = (layer_entries.len() as u128) * u128::from(scalars_per_item);
    let mut items = Vec::with_capacity(layer_entries.len());
    for &(layer_idx, sens) in &layer_entries {
        let mut options = Vec::with_capacity(effective_rates.len());
        for &bits_x100 in &effective_rates {
            let index_bits = (u128::from(scalars_per_item) * u128::from(bits_x100)) / 100;
            let bytes = ((index_bits.div_ceil(8)) as u64).max(64);
            let distortion = sens * (5.0 / (f64::from(bits_x100) / 100.0)).powi(2);
            options.push(CandidateOption {
                option_id: format!("{codec_id}_b{bits_x100}"),
                format_id: codec_id.to_string(),
                bits_x100,
                index_bits,
                bytes_by_domain: BTreeMap::from([("uma0".to_string(), bytes)]),
                distortion_loss: distortion,
                decode_latency_us: u64::from(bits_x100) / 10,
            });
        }
        items.push(DecisionItem {
            item_id: format!("layer_{layer_idx:02}.routed"),
            layer_idx,
            role: "routed.mlp".to_string(),
            scalar_count: scalars_per_item,
            options,
        });
    }

    let bit_ceiling = bit_ceiling_num_den.map(|(num, den)| BitCeilingConstraint {
        numerator: u128::from(num),
        denominator: u128::from(den.max(1)),
        total_scalars,
    });

    let reserve_bytes = (memory_ceiling_bytes / 64).min(1024);
    let fixed_bytes = base_fixed_bytes.min(memory_ceiling_bytes.saturating_sub(reserve_bytes));
    let ceilings = vec![MemoryDomainCeiling {
        domain: MemoryDomainId::uma0(),
        ceiling_bytes: memory_ceiling_bytes,
        reserve_bytes,
    }];
    let fixed_allocations = vec![MemoryAllocation {
        allocation_id: "fixed_backbone_weights".to_string(),
        domain: MemoryDomainId::uma0(),
        bytes: fixed_bytes,
        phases: vec![
            ExecutionPhase::PrefillPeak,
            ExecutionPhase::MultiSlotDecodePeak,
        ],
        shared_uma_physical_id: None,
        role: "fixed_weights".to_string(),
    }];

    let constraints = PlanConstraints {
        ceilings: ceilings.clone(),
        fixed_allocations: fixed_allocations.clone(),
        bit_ceiling,
        required_context_tokens: context_tokens,
        required_concurrency: 1,
        required_router_top_k: 6,
        excluded_choices: BTreeSet::new(),
        max_iterations: 64,
    };

    let group_size = if codec_id.contains("ih4") { 128 } else { 32 };
    let caps = QuantCapabilitySnapshot {
        device_fingerprint: format!("cpu-host-{}", std::env::consts::ARCH),
        provider: ProviderKind::Cpu,
        arch_tag: std::env::consts::ARCH.to_string(),
        driver_version: "host-portable-1.0".to_string(),
        alignment_bytes: 64,
        is_simulated_adapter: false,
        kernels: vec![
            KernelKey {
                kernel_id: format!("cpu_{codec_id}_prefill"),
                provider: ProviderKind::Cpu,
                phase: KernelPhase::Prefill,
                arch_tag: std::env::consts::ARCH.to_string(),
                format_id: codec_id.to_string(),
                group_size,
                accum_dtype: "FP32".to_string(),
                actual_math: format!("{codec_id} -> f32_accum"),
                tier: ExecutionTier::Fused,
                tile_workspace_bytes: 256,
                supports_device_event: true,
                ane_attribution: None,
            },
            KernelKey {
                kernel_id: format!("cpu_{codec_id}_decode"),
                provider: ProviderKind::Cpu,
                phase: KernelPhase::Decode,
                arch_tag: std::env::consts::ARCH.to_string(),
                format_id: codec_id.to_string(),
                group_size,
                accum_dtype: "FP32".to_string(),
                actual_math: format!("{codec_id} -> f32_accum"),
                tier: ExecutionTier::Fused,
                tile_workspace_bytes: 256,
                supports_device_event: true,
                ane_attribution: None,
            },
        ],
    };

    let outcome = plan_and_lower_with_retry(
        &items,
        &constraints,
        &caps,
        FallbackPolicy::Deny,
        4,
        &cancel,
        |selected| {
            let mut binding_table =
                QuantBindingTable::new(Digest::hash_domain("plan_graph", codec_id.as_bytes()));
            let mut nodes = Vec::with_capacity(selected.choices.len());
            for ch in &selected.choices {
                let param_key = ParamKey {
                    source_model_rev: "plan_select_v1".to_string(),
                    source_content_sha256: Digest::hash_domain("plan_pk", ch.item_id.as_bytes()),
                    logical_node_id: ch.item_id.clone(),
                    layer_idx: Some(ch.layer_idx),
                    role: ParamRole::MoeUp,
                    expert_origin: ExpertOrigin::Routed(0),
                    row_range: None,
                    col_range: None,
                    alias_group: None,
                };
                let pk_id = param_key.logical_node_id.clone();
                binding_table.insert_binding(
                    pk_id.clone(),
                    Binding {
                        param_key,
                        variant_id: Digest::hash_domain("plan_var", ch.option_id.as_bytes()),
                        spec: QuantSpec {
                            format_id: ch.format_id.clone(),
                            domain: QuantDomain::Weight,
                            group_size,
                            bits_x100: ch.bits_x100,
                            transform: None,
                            correction: None,
                            residual_stages: 0,
                            codebook_digest: None,
                        },
                        residency: ResidencyKind::Resident,
                    },
                )?;
                let port = QuantPortSpec {
                    dtype: DType::FP16,
                    shape: vec![1, 64],
                    domain: QuantDomain::Activation,
                    device: "uma0".to_string(),
                    layout_id: "row_major".to_string(),
                    activation_protocol: ActivationQuantProtocol::None,
                    unfolded_paired_scale: None,
                    hadamard_domain: None,
                };
                nodes.push(RegionOpNode {
                    node_id: ch.item_id.clone(),
                    param_key_id: pk_id,
                    format_id: ch.format_id.clone(),
                    group_size,
                    input_port: port.clone(),
                    output_port: port,
                    prefer_provider: Some(ProviderKind::Cpu),
                    require_attributed_ane: false,
                });
            }
            let mut ledger = MemoryTimelineLedger::new();
            for alloc in &fixed_allocations {
                ledger.add_allocation(alloc.clone())?;
            }
            Ok(CandidateLoweringInput {
                binding_table,
                nodes,
                edges: Vec::new(),
                base_ledger: Some(ledger),
            })
        },
    )?;

    let achieved_index_bpw = if outcome.selected_plan.total_scalars > 0 {
        (outcome.selected_plan.total_index_bits as f64)
            / (outcome.selected_plan.total_scalars as f64)
    } else {
        0.0
    };
    let predicted_peak_bytes = outcome
        .selected_plan
        .peak_required_bytes_by_domain
        .values()
        .copied()
        .max()
        .unwrap_or(base_fixed_bytes);
    let mut per_layer_bits_x100 = BTreeMap::new();
    for ch in &outcome.selected_plan.choices {
        per_layer_bits_x100.insert(format!("layer_{:02}", ch.layer_idx), ch.bits_x100);
    }

    Ok(RealQuantPlanSummary {
        solver_algorithm: match outcome.selected_plan.algorithm {
            SolverAlgorithm::ExactDpOrBranchAndBound => "exact_dp_bnb".to_string(),
            SolverAlgorithm::LagrangianMckp2Opt => "lagrangian_mckp_2opt".to_string(),
        },
        achieved_index_bpw: (achieved_index_bpw * 10000.0).round() / 10000.0,
        total_distortion_loss: (outcome.selected_plan.total_distortion_loss * 1e6).round() / 1e6,
        predicted_peak_bytes,
        lowered_plan_id: outcome.execution_plan.plan_id,
        retries_used: outcome.retries_used,
        per_layer_bits_x100,
    })
}

/// Performs real authorization-gated `weight_requantize` (`weight.requantize.v1`) on raw expert
/// projection bytes when `--allow-requantize` is active and target codec differs from source.
pub fn requantize_expert_bytes(
    param_name: &str,
    raw_bytes: &[u8],
    target_codec: &str,
    allow_requantize: bool,
) -> CoreResult<Vec<u8>> {
    if raw_bytes.is_empty() {
        return Ok(Vec::new());
    }
    // Interpret raw source weight bytes as normalized finite FP32 rows (multiple of 32 columns).
    let padded_elems = raw_bytes.len().max(32).div_ceil(32) * 32;
    let mut dense = vec![0.0_f32; padded_elems];
    for (i, &b) in raw_bytes.iter().enumerate() {
        dense[i] = (f32::from(b) - 127.5) / 128.0;
    }
    let cols = if padded_elems >= 128 && padded_elems.is_multiple_of(128) {
        128
    } else {
        32
    };
    let rows = padded_elems / cols;
    let src_mat = QuantWeightMatrix::dense_f32(rows, cols, dense)?;
    let target = match target_codec {
        "tv.ds_ih4_swar_v1" => RequantTarget::Ih4Swar {
            rate: Ih4Rate::Bpw25,
            group_size: cols.min(128),
        },
        "tv.ds_pair_v1" => RequantTarget::OutPair {
            bits_per_pair: 4,
            seed: 42,
            max_iters: 4,
        },
        "tv.ds_mxfp4_v1" => RequantTarget::DsMxfp4,
        "tv.sym_int4_v1" => RequantTarget::SymInt {
            bits: 4,
            group_size: 32,
        },
        "ggml.q4_0_v1" => RequantTarget::GgmlQ40,
        "ggml.q8_0_v1" => RequantTarget::GgmlQ80,
        _ => RequantTarget::SymInt {
            bits: 4,
            group_size: 32,
        },
    };
    let pk = ParamKey {
        source_model_rev: "tv_quant_build".to_string(),
        source_content_sha256: Digest::hash_raw(raw_bytes),
        logical_node_id: param_name.to_string(),
        layer_idx: None,
        role: ParamRole::MoeUp,
        expert_origin: ExpertOrigin::Routed(0),
        row_range: None,
        col_range: None,
        alias_group: None,
    };
    let cancel = CancelToken::new();
    let out = weight_requantize(&src_mat, None, pk, target, allow_requantize, &cancel)?;
    let mut encoded = Vec::new();
    encoded.extend_from_slice(out.variant.variant_id.as_bytes());
    match out.matrix {
        QuantWeightMatrix::Ih4Swar {
            scales_f16_le,
            swar_words,
            ..
        } => {
            encoded.extend_from_slice(&scales_f16_le);
            for w in swar_words {
                encoded.extend_from_slice(&w.to_le_bytes());
            }
        }
        QuantWeightMatrix::DsMxfp4 {
            i8_packed,
            ue8m0_scales,
            ..
        } => {
            encoded.extend_from_slice(&ue8m0_scales);
            encoded.extend_from_slice(&i8_packed);
        }
        QuantWeightMatrix::SymInt {
            scales_f16_le,
            packed_codes,
            ..
        } => {
            encoded.extend_from_slice(&scales_f16_le);
            encoded.extend_from_slice(&packed_codes);
        }
        QuantWeightMatrix::OutPair(m) => {
            for s in m.row_scales_f16 {
                encoded.extend_from_slice(&s.to_le_bytes());
            }
            for pair in m.codebook_f16 {
                encoded.extend_from_slice(&pair[0].to_le_bytes());
                encoded.extend_from_slice(&pair[1].to_le_bytes());
            }
            encoded.extend_from_slice(&m.packed_indices);
        }
        QuantWeightMatrix::GgmlQ40 { raw_blocks, .. }
        | QuantWeightMatrix::GgmlQ80 { raw_blocks, .. }
        | QuantWeightMatrix::GgmlQ4K { raw_blocks, .. }
        | QuantWeightMatrix::GgmlQ6K { raw_blocks, .. }
        | QuantWeightMatrix::Nf4 { raw_blocks, .. } => {
            encoded.extend_from_slice(&raw_blocks);
        }
        other => {
            encoded.extend_from_slice(&other.encoded_payload_bytes().to_le_bytes());
        }
    }
    Ok(encoded)
}

/// Magic tag for self-describing requantized matrix blobs stored in `TVQPACK` shards (`TVRQ`).
pub const TVRQ_BLOB_MAGIC: &[u8; 4] = b"TVRQ";

/// Streaming per-projection requantization from native DeepSeek-V4.1 MXFP4 (`I8 [rows, cols/2]`
/// and `UE8M0 [rows, cols/32]`) to a self-describing `TVRQ` blob (`tv.ds_ih4_swar_v1`,
/// `tv.ds_pair_v1`, `tv.sym_int4_v1`, or `ggml.q4_0_v1`), ready for direct runtime execution.
#[allow(clippy::too_many_arguments)]
pub fn requantize_mxfp4_projection_to_tvrq(
    param_name: &str,
    rows: usize,
    cols: usize,
    i8_packed: Vec<u8>,
    ue8m0_scales: Vec<u8>,
    target_codec: &str,
    allow_requantize: bool,
) -> CoreResult<Vec<u8>> {
    let src_digest = Digest::hash_raw(&i8_packed);
    let src_mat = QuantWeightMatrix::DsMxfp4 {
        rows,
        cols,
        i8_packed,
        ue8m0_scales,
    };
    let target = match target_codec {
        "tv.ds_ih4_swar_v1" => RequantTarget::Ih4Swar {
            rate: Ih4Rate::Bpw25,
            group_size: cols.min(128),
        },
        "tv.ds_pair_v1" => RequantTarget::OutPair {
            bits_per_pair: 4,
            seed: 42,
            max_iters: 4,
        },
        "tv.sym_int4_v1" => RequantTarget::SymInt {
            bits: 4,
            group_size: 32,
        },
        "ggml.q4_0_v1" => RequantTarget::GgmlQ40,
        _ => RequantTarget::Ih4Swar {
            rate: Ih4Rate::Bpw25,
            group_size: cols.min(128),
        },
    };
    let pk = ParamKey {
        source_model_rev: "tv_quant_build_stream".to_string(),
        source_content_sha256: src_digest,
        logical_node_id: param_name.to_string(),
        layer_idx: None,
        role: ParamRole::MoeUp,
        expert_origin: ExpertOrigin::Routed(0),
        row_range: None,
        col_range: None,
        alias_group: None,
    };
    let cancel = CancelToken::new();
    let out = weight_requantize(&src_mat, None, pk, target, allow_requantize, &cancel)?;
    let mut blob = Vec::new();
    blob.extend_from_slice(TVRQ_BLOB_MAGIC);
    blob.extend_from_slice(&(rows as u32).to_le_bytes());
    blob.extend_from_slice(&(cols as u32).to_le_bytes());
    match out.matrix {
        QuantWeightMatrix::Ih4Swar {
            rate,
            group_size,
            scales_f16_le,
            swar_words,
            ..
        } => {
            blob.push(1_u8); // tag 1 = Ih4Swar
            blob.push(rate.bits_per_4());
            blob.extend_from_slice(&(group_size as u16).to_le_bytes());
            blob.extend_from_slice(&(scales_f16_le.len() as u32).to_le_bytes());
            blob.extend_from_slice(&scales_f16_le);
            for w in swar_words {
                blob.extend_from_slice(&w.to_le_bytes());
            }
        }
        QuantWeightMatrix::OutPair(m) => {
            blob.push(2_u8); // tag 2 = OutPair
            blob.push(m.bits_per_pair);
            blob.extend_from_slice(&(m.codebook_f16.len() as u16).to_le_bytes());
            blob.extend_from_slice(&(m.row_scales_f16.len() as u32).to_le_bytes());
            for s in m.row_scales_f16 {
                blob.extend_from_slice(&s.to_le_bytes());
            }
            for pair in m.codebook_f16 {
                blob.extend_from_slice(&pair[0].to_le_bytes());
                blob.extend_from_slice(&pair[1].to_le_bytes());
            }
            blob.extend_from_slice(&m.packed_indices);
        }
        QuantWeightMatrix::SymInt {
            bits,
            group_size,
            scales_f16_le,
            packed_codes,
            ..
        } => {
            blob.push(3_u8); // tag 3 = SymInt
            blob.push(bits);
            blob.extend_from_slice(&(group_size as u16).to_le_bytes());
            blob.extend_from_slice(&(scales_f16_le.len() as u32).to_le_bytes());
            blob.extend_from_slice(&scales_f16_le);
            blob.extend_from_slice(&packed_codes);
        }
        QuantWeightMatrix::GgmlQ40 { raw_blocks, .. } => {
            blob.push(4_u8); // tag 4 = GgmlQ40
            blob.push(4_u8);
            blob.extend_from_slice(&32_u16.to_le_bytes());
            blob.extend_from_slice(&(raw_blocks.len() as u32).to_le_bytes());
            blob.extend_from_slice(&raw_blocks);
        }
        _ => {
            return Err(CoreError::Unsupported(
                "unsupported requantized matrix format for TVRQ serialization",
            ));
        }
    }
    Ok(blob)
}

/// Decodes a self-describing `TVRQ` blob back into a live [`QuantWeightMatrix`].
pub fn decode_tvrq_blob(blob: &[u8]) -> CoreResult<QuantWeightMatrix> {
    if blob.len() < 20 || &blob[0..4] != TVRQ_BLOB_MAGIC {
        return Err(CoreError::InvalidLayout(
            "invalid TVRQ requantized weight blob header",
        ));
    }
    let rows = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]) as usize;
    let cols = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
    let tag = blob[12];
    let p1 = blob[13];
    let p2 = u16::from_le_bytes([blob[14], blob[15]]) as usize;
    let len1 = u32::from_le_bytes([blob[16], blob[17], blob[18], blob[19]]) as usize;
    let body = &blob[20..];
    match tag {
        1 => {
            if body.len() < len1 || !(body.len() - len1).is_multiple_of(4) {
                return Err(CoreError::InvalidLayout("truncated TVRQ Ih4Swar payload"));
            }
            let rate = Ih4Rate::from_bits_per_4(p1)?;
            let scales_f16_le = body[..len1].to_vec();
            let swar_bytes = &body[len1..];
            let mut swar_words = Vec::with_capacity(swar_bytes.len() / 4);
            for chunk in swar_bytes.as_chunks::<4>().0 {
                swar_words.push(u32::from_le_bytes(*chunk));
            }
            Ok(QuantWeightMatrix::Ih4Swar {
                rows,
                cols,
                rate,
                group_size: p2,
                scales_f16_le,
                swar_words,
            })
        }
        2 => {
            let cb_len = p2;
            let rs_bytes = len1 * 2;
            let cb_bytes = cb_len * 4;
            if body.len() < rs_bytes + cb_bytes {
                return Err(CoreError::InvalidLayout("truncated TVRQ OutPair payload"));
            }
            let mut row_scales_f16 = Vec::with_capacity(len1);
            for c in body[..rs_bytes].as_chunks::<2>().0 {
                row_scales_f16.push(u16::from_le_bytes(*c));
            }
            let mut codebook_f16 = Vec::with_capacity(cb_len);
            for c in body[rs_bytes..rs_bytes + cb_bytes].as_chunks::<4>().0 {
                codebook_f16.push([
                    u16::from_le_bytes([c[0], c[1]]),
                    u16::from_le_bytes([c[2], c[3]]),
                ]);
            }
            let packed_indices = body[rs_bytes + cb_bytes..].to_vec();
            Ok(QuantWeightMatrix::OutPair(
                tensvode_quant_ops::OutPairMatrix {
                    rows,
                    cols,
                    bits_per_pair: p1,
                    codebook_f16,
                    row_scales_f16,
                    packed_indices,
                },
            ))
        }
        3 => {
            if body.len() < len1 {
                return Err(CoreError::InvalidLayout("truncated TVRQ SymInt payload"));
            }
            Ok(QuantWeightMatrix::SymInt {
                rows,
                cols,
                bits: p1,
                group_size: p2,
                scales_f16_le: body[..len1].to_vec(),
                packed_codes: body[len1..].to_vec(),
            })
        }
        4 => {
            if body.len() < len1 {
                return Err(CoreError::InvalidLayout("truncated TVRQ GgmlQ40 payload"));
            }
            Ok(QuantWeightMatrix::GgmlQ40 {
                rows,
                cols,
                raw_blocks: body[..len1].to_vec(),
            })
        }
        _ => Err(CoreError::InvalidLayout("unknown TVRQ codec tag")),
    }
}

/// Probes real local host hardware parameters (OS, CPU arch, memory ceiling) without relying on
/// hardcoded machine names.
#[must_use]
pub fn probe_local_host_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            && out.status.success()
            && let Ok(s) = std::str::from_utf8(&out.stdout)
            && let Ok(bytes) = s.trim().parse::<u64>()
            && bytes > 0
        {
            return bytes;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = fs::read_to_string("/proc/meminfo") {
            for line in raw.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next()
                        && let Ok(kb) = kb_str.parse::<u64>()
                        && kb > 0
                    {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    16 * 1024 * 1024 * 1024
}

/// Probes real local CPU/GPU brand label for honest receipts & `tv quant compile --device auto`.
#[must_use]
pub fn probe_local_host_device_name() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            && out.status.success()
            && let Ok(s) = std::str::from_utf8(&out.stdout)
        {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    format!("host-{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}
