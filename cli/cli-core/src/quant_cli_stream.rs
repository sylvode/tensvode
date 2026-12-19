//! Bounded-RAM streaming tensor index & `TVQPACK` builder bridge for real multi-hundred-GB
//! HuggingFace SafeTensors snapshots (e.g. 510 GB `DeepSeek-V4.1-Flash-1214`) without
//! hex-encoding weight payloads into JSON or allocating full shards in memory.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_core_config::DocValue;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::quant_pipeline_bridge::{
    DiscoveredEngramTensorPair, IndexedSafeTensor, TVQPACK_TENSOR_CATALOG_KEY,
    TVQPACK_TENSOR_CATALOG_SCHEMA_V1, TvqTensorCatalog, TvqTensorCatalogEntry,
    requantize_mxfp4_projection_to_tvrq, scan_safetensors_dir_streaming,
};
use tensvode_quant_pack::{
    AlignmentTier, Digest, ENGRAM_SCALE_ROW_BYTES, ENGRAM_WEIGHT_ROW_BYTES, EngramShardSource,
    SegmentKey, SegmentPayload, SegmentRole, SegmentSource,
};

use crate::component_safety::write_bytes_synced;
use crate::quant_cli::canonical_json_string;
use crate::quant_cli::ds41::{
    ComposedQuantSpec, PersistedEngramSpec, PersistedRealTensorBlob, decode_hex_bytes,
};

/// Persisted streaming tensor index written alongside `workspace.json` / `composed.spec.json`.
pub(crate) const TENSOR_INDEX_FILE_NAME: &str = "tensor_index.json";
pub(crate) const TENSOR_INDEX_SCHEMA_V1: &str = "tv-ds-tensor-index/v1";
/// Threshold above which Engram tables are referenced in place rather than copied during decompose/compose.
pub(crate) const INLINE_ENGRAM_COPY_LIMIT_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PersistedDirectEngramRef {
    pub(crate) layer_id: u32,
    pub(crate) row_count: u64,
    pub(crate) weight_shard_rel: String,
    pub(crate) weight_offset: u64,
    pub(crate) weight_bytes: u64,
    pub(crate) scale_shard_rel: String,
    pub(crate) scale_offset: u64,
    pub(crate) scale_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PersistedTensorIndex {
    pub(crate) schema: String,
    pub(crate) source_dir: String,
    pub(crate) tensors: Vec<IndexedSafeTensor>,
    pub(crate) engram_pairs: Vec<PersistedDirectEngramRef>,
}

/// Extracts model geometry from either flat synthetic `config.json` or official nested
/// `text_config` DeepSeek-V4.1 `config.json`.
pub(crate) fn extract_ds41_config_dims(
    doc: &DocValue,
) -> (Option<usize>, Option<usize>, Option<usize>, Option<usize>) {
    let text_cfg = doc.get("text_config").unwrap_or(doc);
    let num_layers = text_cfg
        .get("num_hidden_layers")
        .or_else(|| doc.get("num_hidden_layers"))
        .and_then(DocValue::as_usize);
    let hidden_size = text_cfg
        .get("hidden_size")
        .or_else(|| doc.get("hidden_size"))
        .and_then(DocValue::as_usize);
    let inter_size = text_cfg
        .get("moe_intermediate_size")
        .or_else(|| text_cfg.get("intermediate_size"))
        .or_else(|| doc.get("moe_intermediate_size"))
        .or_else(|| doc.get("intermediate_size"))
        .and_then(DocValue::as_usize);
    let n_experts = text_cfg
        .get("n_routed_experts")
        .or_else(|| doc.get("n_routed_experts"))
        .and_then(DocValue::as_usize);
    (num_layers, hidden_size, inter_size, n_experts)
}

pub(crate) fn build_tensor_index(
    src_dir: &Path,
    indexed_tensors: Vec<IndexedSafeTensor>,
    engram_pairs: &[DiscoveredEngramTensorPair],
) -> CoreResult<PersistedTensorIndex> {
    let canon_src = fs::canonicalize(src_dir).unwrap_or_else(|_| src_dir.to_path_buf());
    let mut direct_engram = Vec::with_capacity(engram_pairs.len());
    for pair in engram_pairs {
        let w_rel = pair
            .weight_file
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let s_rel = pair
            .scale_file
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        direct_engram.push(PersistedDirectEngramRef {
            layer_id: pair.layer_id,
            row_count: pair.row_count,
            weight_shard_rel: w_rel,
            weight_offset: pair.weight_offset,
            weight_bytes: pair.weight_bytes,
            scale_shard_rel: s_rel,
            scale_offset: pair.scale_offset,
            scale_bytes: pair.scale_bytes,
        });
    }
    Ok(PersistedTensorIndex {
        schema: TENSOR_INDEX_SCHEMA_V1.to_string(),
        source_dir: canon_src.to_string_lossy().into_owned(),
        tensors: indexed_tensors,
        engram_pairs: direct_engram,
    })
}

pub(crate) fn write_tensor_index(dir: &Path, index: &PersistedTensorIndex) -> CoreResult<()> {
    let json = serde_json::to_string(index).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_cli_stream::write_tensor_index",
            format!("failed serializing tensor_index.json: {err}"),
        )
    })?;
    write_bytes_synced(&dir.join(TENSOR_INDEX_FILE_NAME), json.as_bytes())
}

pub(crate) fn load_tensor_index_if_present(dir: &Path) -> CoreResult<Option<PersistedTensorIndex>> {
    let path = dir.join(TENSOR_INDEX_FILE_NAME);
    if !path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)
        .map_err(|err| CoreError::IoError(format!("read tensor_index.json: {err}")))?;
    let idx: PersistedTensorIndex = serde_json::from_str(&raw).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_cli_stream::load_tensor_index",
            format!("invalid tensor_index.json: {err}"),
        )
    })?;
    if idx.schema != TENSOR_INDEX_SCHEMA_V1 {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "quant_cli_stream::load_tensor_index",
            format!("unsupported tensor_index schema `{}`", idx.schema),
        ));
    }
    Ok(Some(idx))
}

/// Scans an HF SafeTensors directory directly into a [`PersistedTensorIndex`] when `tv quant build`
/// is invoked directly against a model snapshot directory without intermediate `decompose`/`compose`.
pub(crate) fn scan_direct_hf_tensor_index(
    src_dir: &Path,
) -> CoreResult<Option<(PersistedTensorIndex, Vec<String>)>> {
    if !src_dir.is_dir() {
        return Ok(None);
    }
    let scan = scan_safetensors_dir_streaming(src_dir)?;
    if scan.indexed_tensors.is_empty() {
        return Ok(None);
    }
    let index = build_tensor_index(src_dir, scan.indexed_tensors, &scan.discovered_engram_pairs)?;
    Ok(Some((index, scan.asset_files)))
}

fn parse_routed_expert_coord(canonical_name: &str) -> Option<(usize, u32, &str)> {
    let rest = canonical_name.strip_prefix("layers.")?;
    let (lid_s, tail) = rest.split_once('.')?;
    let lid = lid_s.parse::<usize>().ok()?;
    let exp_tail = tail.strip_prefix("ffn.experts.")?;
    let (eid_s, proj) = exp_tail.split_once('.')?;
    let eid = eid_s.parse::<u32>().ok()?;
    Some((lid, eid, proj))
}

fn is_engram_ssd_table_tensor(canonical_name: &str) -> bool {
    canonical_name.ends_with(".engram.embed.weight")
        || canonical_name.ends_with(".engram.embed.scale")
}

fn read_file_slice_exact(path: &Path, offset: u64, byte_len: u64) -> CoreResult<Vec<u8>> {
    let mut f = File::open(path)
        .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", path.display())))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|err| CoreError::IoError(format!("seek `{}`: {err}", path.display())))?;
    let mut out = vec![0_u8; byte_len as usize];
    f.read_exact(&mut out).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "quant_cli_stream::read_file_slice_exact",
            format!("short read `{}`: {err}", path.display()),
        )
    })?;
    Ok(out)
}

/// Builds bounded-RAM streaming [`SegmentSource`] and [`EngramShardSource`] lists from a real
/// SafeTensors [`PersistedTensorIndex`], honoring committed edit pruning/reordering and optional
/// per-projection streaming requantization (`--allow-requantize`).
pub(crate) fn build_streaming_sources_from_tensor_index(
    index: &PersistedTensorIndex,
    composed: &ComposedQuantSpec,
    engram_base_dir: &Path,
    target_codec: &str,
    engram_page_size: u64,
    perform_requantize: bool,
) -> CoreResult<(Vec<SegmentSource>, Vec<EngramShardSource>)> {
    let src_root = PathBuf::from(&index.source_dir);
    let variant_id = Digest::hash_domain("tv_quant_variant", target_codec.as_bytes());

    let mut pruned_experts: BTreeSet<(usize, u32)> = BTreeSet::new();
    let mut replaced_expert_tensors: BTreeMap<(usize, u32, String), &PersistedRealTensorBlob> =
        BTreeMap::new();
    for layer in &composed.layers {
        let mut alive_cnt = 0_usize;
        for exp in &layer.experts {
            if exp.pruned {
                pruned_experts.insert((layer.layer_id, exp.origin_id));
            } else {
                alive_cnt += 1;
                for (proj_key, blob) in &exp.real_tensors {
                    replaced_expert_tensors
                        .insert((layer.layer_id, exp.origin_id, proj_key.clone()), blob);
                }
            }
        }
        if !layer.experts.is_empty() && alive_cnt == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "quant_cli_stream::build_streaming_sources_from_tensor_index",
                format!(
                    "layer {} has zero alive routed experts after pruning",
                    layer.layer_id
                ),
            ));
        }
    }

    let by_name: BTreeMap<&str, &IndexedSafeTensor> = index
        .tensors
        .iter()
        .map(|t| (t.canonical_name.as_str(), t))
        .collect();

    let mut consumed_scales: BTreeSet<String> = BTreeSet::new();
    let mut segments: Vec<SegmentSource> = Vec::with_capacity(index.tensors.len() + 64);
    let mut catalog_entries: Vec<TvqTensorCatalogEntry> = Vec::with_capacity(index.tensors.len());

    // Emit physical slot layout segments (ignored by `--logical` diff) AND logical `origin_id`-keyed
    // surgery state digests (invariant to physical reorder, sensitive to replace/prune/router edits,
    // bit-exact restored by `--undo`).
    for layer in &composed.layers {
        if !layer.physical_order.is_empty() {
            let mut order_bytes = Vec::with_capacity(layer.physical_order.len() * 4);
            for &oid in &layer.physical_order {
                order_bytes.extend_from_slice(&oid.to_le_bytes());
            }
            segments.push(SegmentSource {
                key: SegmentKey::new(
                    format!("layers.{}.physical_order", layer.layer_id),
                    variant_id,
                    SegmentRole::SlotLayout,
                    0,
                    0,
                ),
                alignment: AlignmentTier::Regular64,
                payload: SegmentPayload::InMemory(order_bytes),
            });
        }
        if !layer.experts.is_empty() {
            let mut sorted_exps: Vec<&crate::quant_cli::ds41::ComposedExpertEntry> =
                layer.experts.iter().collect();
            sorted_exps.sort_by_key(|e| e.origin_id);
            let mut surgery_bytes = Vec::with_capacity(sorted_exps.len() * 38);
            for exp in sorted_exps {
                surgery_bytes.extend_from_slice(&exp.origin_id.to_le_bytes());
                surgery_bytes.push(u8::from(exp.alive));
                surgery_bytes.push(u8::from(exp.pruned));
                surgery_bytes.extend_from_slice(exp.logical_content_digest.as_bytes());
            }
            segments.push(SegmentSource {
                key: SegmentKey::new(
                    format!("layers.{}.surgery_map", layer.layer_id),
                    variant_id,
                    SegmentRole::SurgeryMap,
                    0,
                    0,
                ),
                alignment: AlignmentTier::Regular64,
                payload: SegmentPayload::InMemory(surgery_bytes),
            });
        }
    }

    let do_routed_requant = perform_requantize && target_codec != "tv.ds_mxfp4_v1";
    let engram_pair_layers: BTreeSet<u32> = index.engram_pairs.iter().map(|p| p.layer_id).collect();

    for tensor in &index.tensors {
        if is_engram_ssd_table_tensor(&tensor.canonical_name)
            && let Some(lid) = tensor
                .canonical_name
                .strip_prefix("layers.")
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse::<u32>().ok())
            && engram_pair_layers.contains(&lid)
        {
            continue;
        }
        if consumed_scales.contains(&tensor.canonical_name) {
            continue;
        }

        if let Some((lid, eid, proj)) = parse_routed_expert_coord(&tensor.canonical_name) {
            if pruned_experts.contains(&(lid, eid)) {
                continue;
            }
            // Q01: Write REAL replaced donor tensor weights AND scales directly into TVQPACK!
            if let Some(rep_blob) =
                replaced_expert_tensors.get(&(lid, eid, proj.to_string()))
            {
                let rep_bytes = decode_hex_bytes(&rep_blob.bytes_hex)?;
                let role = if tensor.canonical_name.ends_with(".scale") {
                    SegmentRole::Scales
                } else {
                    SegmentRole::Codes
                };
                segments.push(SegmentSource {
                    key: SegmentKey::new(tensor.canonical_name.clone(), variant_id, role, 0, 0),
                    alignment: AlignmentTier::Regular64,
                    payload: SegmentPayload::InMemory(rep_bytes),
                });
                catalog_entries.push(TvqTensorCatalogEntry {
                    canonical_name: tensor.canonical_name.clone(),
                    param_key_id: tensor.canonical_name.clone(),
                    wire_dtype: rep_blob.wire_dtype.clone(),
                    shape: rep_blob.shape.clone(),
                    codec: "donor_replaced".to_string(),
                    is_requantized: false,
                });
                continue;
            }
            // Optional streaming requantization of routed MXFP4 expert weights (`I8` + `F8_E8M0`).
            if do_routed_requant
                && tensor.wire_dtype == "I8"
                && proj.ends_with(".weight")
                && tensor.shape.len() == 2
            {
                let scale_name = tensor.canonical_name.replace(".weight", ".scale");
                if let Some(scale_t) = by_name.get(scale_name.as_str())
                    && scale_t.wire_dtype == "F8_E8M0"
                {
                    consumed_scales.insert(scale_name);
                    let rows = tensor.shape[0] as usize;
                    let cols = (tensor.shape[1] as usize) * 2;
                    let w_path = src_root.join(&tensor.shard_rel_path);
                    let w_off = tensor.file_offset;
                    let w_len = tensor.byte_len;
                    let s_path = src_root.join(&scale_t.shard_rel_path);
                    let s_off = scale_t.file_offset;
                    let s_len = scale_t.byte_len;
                    let cname = tensor.canonical_name.clone();
                    let codec_owned = target_codec.to_string();
                    let est = w_len.saturating_add(s_len);
                    segments.push(SegmentSource {
                        key: SegmentKey::new(cname.clone(), variant_id, SegmentRole::Codes, 0, 0),
                        alignment: AlignmentTier::Regular64,
                        payload: SegmentPayload::Lazy {
                            estimated_bytes: est,
                            producer: Box::new(move || {
                                let w_bytes = read_file_slice_exact(&w_path, w_off, w_len)?;
                                let s_bytes = read_file_slice_exact(&s_path, s_off, s_len)?;
                                requantize_mxfp4_projection_to_tvrq(
                                    &cname,
                                    rows,
                                    cols,
                                    w_bytes,
                                    s_bytes,
                                    &codec_owned,
                                    true,
                                )
                            }),
                        },
                    });
                    catalog_entries.push(TvqTensorCatalogEntry {
                        canonical_name: tensor.canonical_name.clone(),
                        param_key_id: tensor.canonical_name.clone(),
                        wire_dtype: "TVRQ".to_string(),
                        shape: vec![rows as u64, cols as u64],
                        codec: target_codec.to_string(),
                        is_requantized: true,
                    });
                    continue;
                }
            }
        }

        let role = if tensor.canonical_name.ends_with(".scale") {
            SegmentRole::Scales
        } else {
            SegmentRole::Codes
        };
        let shard_abs = src_root.join(&tensor.shard_rel_path);
        segments.push(SegmentSource {
            key: SegmentKey::new(tensor.canonical_name.clone(), variant_id, role, 0, 0),
            alignment: AlignmentTier::Regular64,
            payload: SegmentPayload::FileSlice {
                path: shard_abs,
                offset: tensor.file_offset,
                byte_len: tensor.byte_len,
            },
        });
        catalog_entries.push(TvqTensorCatalogEntry {
            canonical_name: tensor.canonical_name.clone(),
            param_key_id: tensor.canonical_name.clone(),
            wire_dtype: tensor.wire_dtype.clone(),
            shape: tensor.shape.clone(),
            codec: "preserve_source".to_string(),
            is_requantized: false,
        });
    }

    // Embed verified tensor catalog inside the Merkle-authenticated shard stream.
    let catalog = TvqTensorCatalog {
        schema: TVQPACK_TENSOR_CATALOG_SCHEMA_V1.to_string(),
        model_family: composed.model_family.clone(),
        target_codec: target_codec.to_string(),
        preserve_source: !do_routed_requant,
        entries: catalog_entries,
    };
    let catalog_json = canonical_json_string(&catalog)?;
    segments.push(SegmentSource {
        key: SegmentKey::new(
            TVQPACK_TENSOR_CATALOG_KEY,
            variant_id,
            SegmentRole::SlotLayout,
            0,
            0,
        ),
        alignment: AlignmentTier::Regular64,
        payload: SegmentPayload::InMemory(catalog_json.into_bytes()),
    });

    // Stream Engram dual-tensor tables directly from source SafeTensors shards (or local copies).
    let mut engram_sources = Vec::new();
    let mut added_layers = BTreeSet::new();
    for pair in &index.engram_pairs {
        let w_path = src_root.join(&pair.weight_shard_rel);
        let s_path = src_root.join(&pair.scale_shard_rel);
        if w_path.is_file() && s_path.is_file() {
            added_layers.insert(pair.layer_id);
            engram_sources.push(EngramShardSource::DualFile {
                layer_id: pair.layer_id,
                row_count: pair.row_count,
                page_bytes: engram_page_size,
                weight_path: w_path,
                weight_offset: pair.weight_offset,
                scale_path: s_path,
                scale_offset: pair.scale_offset,
            });
        }
    }
    for tbl in &composed.engram_tables {
        if added_layers.contains(&tbl.layer_id) {
            continue;
        }
        let w_path = engram_base_dir.join(&tbl.weight_rel_path);
        let s_path = engram_base_dir.join(&tbl.scale_rel_path);
        if w_path.is_file() && s_path.is_file() {
            engram_sources.push(EngramShardSource::DualFile {
                layer_id: tbl.layer_id,
                row_count: tbl.row_count,
                page_bytes: engram_page_size,
                weight_path: w_path,
                weight_offset: 0,
                scale_path: s_path,
                scale_offset: 0,
            });
        }
    }

    Ok((segments, engram_sources))
}

/// Copies `tensor_index.json` when present (O(15 MB) metadata only, never copying 510 GB weights).
pub(crate) fn copy_tensor_index_if_present(src_dir: &Path, dst_dir: &Path) -> CoreResult<bool> {
    let src = src_dir.join(TENSOR_INDEX_FILE_NAME);
    if !src.is_file() {
        return Ok(false);
    }
    let bytes = fs::read(&src)
        .map_err(|err| CoreError::IoError(format!("read tensor_index.json: {err}")))?;
    write_bytes_synced(&dst_dir.join(TENSOR_INDEX_FILE_NAME), &bytes)?;
    Ok(true)
}

/// Decides whether an Engram pair is small enough to copy into `workspace/engram/` inline.
#[must_use]
pub(crate) fn should_copy_engram_inline(spec: &PersistedEngramSpec, base_dir: &Path) -> bool {
    let w = base_dir.join(&spec.weight_rel_path);
    let s = base_dir.join(&spec.scale_rel_path);
    w.is_file() && s.is_file()
}

/// Streams a byte slice `[offset..offset+byte_len]` from `src_path` to `dst_path` in O(64 KiB) RAM.
pub(crate) fn copy_file_slice_streaming(
    src_path: &Path,
    offset: u64,
    byte_len: u64,
    dst_path: &Path,
) -> CoreResult<Digest> {
    let mut src = File::open(src_path)
        .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", src_path.display())))?;
    src.seek(SeekFrom::Start(offset))
        .map_err(|err| CoreError::IoError(format!("seek `{}`: {err}", src_path.display())))?;
    let mut dst = File::create(dst_path)
        .map_err(|err| CoreError::IoError(format!("create `{}`: {err}", dst_path.display())))?;
    let mut buf = vec![0_u8; 64 * 1024];
    let mut remaining = byte_len;
    let mut rolling = Digest::hash_domain("engram_copy_init", &byte_len.to_le_bytes());
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        let n = src
            .read(&mut buf[..want])
            .map_err(|err| CoreError::IoError(format!("read `{}`: {err}", src_path.display())))?;
        if n == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "copy_file_slice_streaming",
                format!(
                    "short read copying Engram slice from `{}`",
                    src_path.display()
                ),
            ));
        }
        dst.write_all(&buf[..n])
            .map_err(|err| CoreError::IoError(format!("write `{}`: {err}", dst_path.display())))?;
        let chunk_dig = Digest::hash_raw(&buf[..n]);
        let mut pair = [0_u8; 64];
        pair[..32].copy_from_slice(rolling.as_bytes());
        pair[32..].copy_from_slice(chunk_dig.as_bytes());
        rolling = Digest::hash_domain("engram_copy_chunk", &pair);
        remaining -= n as u64;
    }
    dst.sync_all()
        .map_err(|err| CoreError::IoError(format!("fsync `{}`: {err}", dst_path.display())))?;
    Ok(rolling)
}

/// Builds deterministic offline compact Engram tables for synthetic workspaces lacking SafeTensors Engram shards.
pub(crate) fn build_synthetic_engram_specs(
    source_digest: Digest,
    page_bytes: u64,
) -> Vec<(PersistedEngramSpec, Vec<u8>, Vec<u8>)> {
    let mut out = Vec::new();
    let row_count: u64 = 16;
    for layer_id in [1_u32, 14_u32] {
        let mut weights = vec![0_u8; (row_count * ENGRAM_WEIGHT_ROW_BYTES) as usize];
        let mut scales = vec![127_u8; (row_count * ENGRAM_SCALE_ROW_BYTES) as usize];
        let seed = source_digest.as_bytes();
        for (i, w) in weights.iter_mut().enumerate() {
            *w = seed[i % 32]
                .wrapping_add((layer_id as u8).wrapping_mul(17))
                .wrapping_add((i % 251) as u8);
        }
        for (i, s) in scales.iter_mut().enumerate() {
            *s = 120 + ((seed[i % 32] as usize + i + layer_id as usize) % 16) as u8;
        }
        let weight_sha256 = Digest::hash_raw(&weights);
        let scale_sha256 = Digest::hash_raw(&scales);
        let spec = PersistedEngramSpec {
            layer_id,
            row_count,
            page_bytes,
            weight_rel_path: format!("engram/layer_{layer_id}_weights.bin"),
            scale_rel_path: format!("engram/layer_{layer_id}_scales.bin"),
            weight_sha256,
            scale_sha256,
        };
        out.push((spec, weights, scales));
    }
    out
}
