//! Streaming 2-pass physical GGUF v3 sharded MoE projection and shard rewriter.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use tensvode_core_error::{CoreError, CoreResult};

use crate::digest::{Sha256, sha256_hex};
use crate::sharded::ShardedGgufReader;
use crate::{GgufValue, gguf_value_as_usize, write_gguf_str, write_gguf_value_typed};

use super::{
    MoeRewritePlan, RewriteManifest, RewriteShardRecord, RewriteTensorRecord, STAGING_NONCE,
    build_old_to_new_map, checked_expert_slab_span, parse_moe_expert_tensor_layer,
    verify_expected_parent_digest,
};

#[derive(Clone, Debug)]
struct SourceShardSummary {
    path: PathBuf,
    split_no: usize,
    alignment: usize,
    metadata: BTreeMap<String, GgufValue>,
    tensor_names: Vec<String>,
}

#[derive(Clone, Debug)]
enum TensorCopySpec {
    Full {
        src_shard_idx: usize,
        src_abs_offset: u64,
        byte_len: usize,
    },
    ExpertSlabs {
        src_shard_idx: usize,
        src_tensor_abs_offset: u64,
        slab_bytes: usize,
        old_expert_ids: Vec<usize>,
    },
}

#[derive(Clone, Debug)]
struct PlannedTensorWrite {
    name: String,
    orig_dims: Vec<usize>,
    new_dims: Vec<usize>,
    ggml_type: u32,
    rel_offset: u64,
    byte_len: usize,
    rewritten_expert_axis: bool,
    copy_spec: TensorCopySpec,
}

#[derive(Clone, Debug)]
struct PlannedOutputShard {
    split_no: usize,
    split_count: usize,
    filename: String,
    alignment: usize,
    header_bytes: Vec<u8>,
    data_section_offset: u64,
    expected_file_bytes: u64,
    payload_bytes: u64,
    tensors: Vec<PlannedTensorWrite>,
}

/// Executes a real streaming 2-pass physical GGUF v3 sharded MoE rewrite from
/// `input_shards` into `out_dir`, staging privately and atomically publishing
/// ONLY after fsync and fresh `ShardedGgufReader` verification succeed.
pub fn rewrite_gguf_moe_sharded(
    input_shards: &[PathBuf],
    out_dir: &Path,
    plan: &MoeRewritePlan,
) -> CoreResult<RewriteManifest> {
    rewrite_gguf_moe_sharded_internal(input_shards, out_dir, plan, None)
}

/// Internal entry supporting deterministic truncated-write fault injection in negative tests.
pub(crate) fn rewrite_gguf_moe_sharded_internal(
    input_shards: &[PathBuf],
    out_dir: &Path,
    plan: &MoeRewritePlan,
    write_byte_fault_limit: Option<u64>,
) -> CoreResult<RewriteManifest> {
    if input_shards.is_empty() {
        return Err(CoreError::Config(
            "rewrite_gguf_moe_sharded requires >= 1 input shard",
        ));
    }
    if plan.chunk_bytes == 0 || plan.output_prefix.trim().is_empty() {
        return Err(CoreError::Config(
            "MoeRewritePlan requires chunk_bytes > 0 and non-empty output_prefix",
        ));
    }

    // Validate every individual input shard header & file bounds before touching disk.
    let mut shard_summaries = Vec::with_capacity(input_shards.len());
    let mut declared_split_count: Option<usize> = None;
    for path in input_shards {
        if !path.is_file() {
            return Err(CoreError::IoError(format!(
                "missing GGUF input shard: {}",
                path.display()
            )));
        }
        let single = ShardedGgufReader::open(path)?;
        let meta = single.metadata().clone();
        let split_no = meta
            .get("split.no")
            .and_then(gguf_value_as_usize)
            .unwrap_or(0);
        if let Some(sc) = meta.get("split.count").and_then(gguf_value_as_usize) {
            if sc == 0 {
                return Err(CoreError::ArtifactCorrupted("invalid split.count == 0"));
            }
            if let Some(prev) = declared_split_count {
                if prev != sc {
                    return Err(CoreError::ArtifactCorrupted(
                        "inconsistent split.count across input GGUF shards",
                    ));
                }
            } else {
                declared_split_count = Some(sc);
            }
        }
        let alignment = match meta.get("general.alignment") {
            Some(GgufValue::U32(a)) => *a as usize,
            _ => 32_usize,
        };
        let mut tnames: Vec<(u64, String)> = single
            .tensor_names()
            .filter_map(|n| {
                single
                    .tensor_info(n)
                    .map(|loc| (loc.file_byte_offset, n.to_string()))
            })
            .collect();
        tnames.sort_unstable_by_key(|(off, _)| *off);
        shard_summaries.push(SourceShardSummary {
            path: path.clone(),
            split_no,
            alignment,
            metadata: meta,
            tensor_names: tnames.into_iter().map(|(_, n)| n).collect(),
        });
    }

    shard_summaries.sort_by(|a, b| {
        a.split_no
            .cmp(&b.split_no)
            .then_with(|| a.path.cmp(&b.path))
    });
    let expected_splits = declared_split_count.unwrap_or(shard_summaries.len());
    if shard_summaries.len() != expected_splits {
        return Err(CoreError::ArtifactCorrupted(
            "missing GGUF shard: input shard count does not match split.count",
        ));
    }
    for (idx, s) in shard_summaries.iter().enumerate() {
        if expected_splits > 1 && s.split_no != idx {
            return Err(CoreError::ArtifactCorrupted(
                "missing or non-contiguous split.no across GGUF input shards",
            ));
        }
    }

    // Build unified merged metadata and per-shard positioned-read handles.
    let mut merged_metadata = BTreeMap::new();
    let mut single_readers = Vec::with_capacity(shard_summaries.len());
    let mut all_tensor_names = BTreeSet::new();
    for (idx, summary) in shard_summaries.iter().enumerate() {
        let reader = ShardedGgufReader::open(&summary.path)?;
        if idx == 0 {
            merged_metadata = summary.metadata.clone();
        } else {
            for (k, v) in &summary.metadata {
                if !k.starts_with("split.") {
                    merged_metadata
                        .entry(k.clone())
                        .or_insert_with(|| v.clone());
                }
            }
        }
        for name in &summary.tensor_names {
            if !all_tensor_names.insert(name.clone()) {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate tensor name across input GGUF shards",
                ));
            }
        }
        single_readers.push(reader);
    }

    // Extract & validate architecture MoE hyperparameters.
    let architecture = match merged_metadata.get("general.architecture") {
        Some(GgufValue::Str(s)) if !s.is_empty() => s.clone(),
        _ => {
            return Err(CoreError::Config(
                "missing general.architecture in GGUF metadata",
            ));
        }
    };
    let expert_count_key = format!("{architecture}.expert_count");
    let expert_used_key = format!("{architecture}.expert_used_count");
    let block_count_key = format!("{architecture}.block_count");
    let nextn_key = format!("{architecture}.nextn_predict_layers");

    let orig_expert_count = merged_metadata
        .get(&expert_count_key)
        .and_then(gguf_value_as_usize)
        .filter(|&v| v > 0)
        .ok_or(CoreError::Config(
            "missing positive <arch>.expert_count in GGUF",
        ))?;
    let expert_used_count = merged_metadata
        .get(&expert_used_key)
        .and_then(gguf_value_as_usize)
        .filter(|&v| v > 0)
        .ok_or(CoreError::Config(
            "missing positive <arch>.expert_used_count in GGUF",
        ))?;
    let new_expert_count = plan.target_expert_count;
    if new_expert_count == 0
        || expert_used_count > new_expert_count
        || new_expert_count > orig_expert_count
    {
        return Err(CoreError::Config(
            "MoeRewritePlan violates 1 <= expert_used_count <= target_expert_count <= orig_expert_count",
        ));
    }

    // Validate expected parent digest BEFORE touching out_dir or writing any bytes (`TV-05`).
    if let Some(ref expected_digest) = plan.expected_parent_digest_hex {
        let ordered_paths: Vec<&PathBuf> = shard_summaries.iter().map(|s| &s.path).collect();
        verify_expected_parent_digest(&ordered_paths, expected_digest)?;
    }

    // Discover EVERY routed MoE layer present in the input GGUF (main + MTP if present) (`TV-05`).
    let mut discovered_moe_layers = BTreeSet::new();
    for name in &all_tensor_names {
        if let Some((layer, _suffix)) = parse_moe_expert_tensor_layer(name) {
            discovered_moe_layers.insert(layer);
        }
    }
    if discovered_moe_layers.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "input GGUF contains zero routed MoE layers to rewrite",
        ));
    }
    for &layer in &discovered_moe_layers {
        if !plan.layer_specs.contains_key(&layer) {
            return Err(CoreError::Config(
                "MoeRewritePlan missing layer_spec for routed MoE layer present in input GGUF",
            ));
        }
    }
    for &layer in plan.layer_specs.keys() {
        if !discovered_moe_layers.contains(&layer) {
            return Err(CoreError::Config(
                "MoeRewritePlan specifies unknown layer index not present as a routed MoE layer in input GGUF",
            ));
        }
    }

    // Validate all layer retain specs, protected sets, and optional explicit inverse maps (`TV-05`).
    if !plan.old_to_new_maps.is_empty() {
        for &layer in &discovered_moe_layers {
            if !plan.old_to_new_maps.contains_key(&layer) {
                return Err(CoreError::Config(
                    "MoeRewritePlan old_to_new_maps missing entry for routed MoE layer",
                ));
            }
        }
        for &layer in plan.old_to_new_maps.keys() {
            if !discovered_moe_layers.contains(&layer) {
                return Err(CoreError::Config(
                    "MoeRewritePlan old_to_new_maps contains unknown layer index",
                ));
            }
        }
    }
    for (&layer, spec) in &plan.layer_specs {
        if spec.layer != layer
            || spec.new_to_old.len() != new_expert_count
            || spec.new_to_old.len() < expert_used_count
        {
            return Err(CoreError::Config(
                "LayerExpertRetainSpec layer index or new_to_old length mismatch",
            ));
        }
        let expected_inv = build_old_to_new_map(&spec.new_to_old, orig_expert_count)?;
        if let Some(provided_inv) = plan.old_to_new_maps.get(&layer) {
            if provided_inv != &expected_inv {
                return Err(CoreError::Config(
                    "LayerExpertRetainSpec old_to_new map is not an exact bijection with new_to_old",
                ));
            }
        }
        let mut seen_protected = BTreeSet::new();
        for &pid in &spec.protected {
            if pid >= orig_expert_count
                || !expected_inv.contains_key(&pid)
                || !seen_protected.insert(pid)
            {
                return Err(CoreError::Config(
                    "LayerExpertRetainSpec missing, duplicate, or invalid protected expert ID",
                ));
            }
        }
    }

    // Validate MTP draft layer contract when nextn_predict_layers > 0.
    let nextn = merged_metadata
        .get(&nextn_key)
        .and_then(gguf_value_as_usize)
        .unwrap_or(0);
    if nextn > 0 {
        let block_count = merged_metadata
            .get(&block_count_key)
            .and_then(gguf_value_as_usize)
            .ok_or(CoreError::Config(
                "missing <arch>.block_count for nextn MTP check",
            ))?;
        if block_count <= nextn {
            return Err(CoreError::Config(
                "block_count must exceed nextn_predict_layers",
            ));
        }
        let mtp_idx = plan.mtp_layer.unwrap_or(block_count - nextn);
        let eh_proj = format!("blk.{mtp_idx}.nextn.eh_proj.weight");
        if !all_tensor_names.contains(&eh_proj) {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF declares nextn_predict_layers > 0 but is missing blk.M.nextn.eh_proj.weight",
            ));
        }
        let has_sparse_mtp = all_tensor_names
            .contains(&format!("blk.{mtp_idx}.ffn_gate_exps.weight"))
            || all_tensor_names.contains(&format!("blk.{mtp_idx}.ffn_gate_up_exps.weight"));
        if has_sparse_mtp && !plan.layer_specs.contains_key(&mtp_idx) {
            return Err(CoreError::Config(
                "sparse MTP layer detected in GGUF but missing from MoeRewritePlan layer_specs",
            ));
        }
    }

    // =========================================================================
    // PASS 1: Compute rewritten tensor descriptors, shard assignments & headers
    // =========================================================================
    let mut updated_base_meta = merged_metadata.clone();
    updated_base_meta.insert(expert_count_key, GgufValue::U32(new_expert_count as u32));
    // Preserve exact expert_used_count & all non-split metadata.
    let alignment = shard_summaries[0].alignment;

    // Build flat ordered list of rewritten tensor specs grouped by original shard index.
    let mut per_src_shard_tensors: Vec<Vec<PlannedTensorWrite>> =
        Vec::with_capacity(shard_summaries.len());
    for (src_shard_idx, summary) in shard_summaries.iter().enumerate() {
        let reader = &single_readers[src_shard_idx];
        let mut list = Vec::with_capacity(summary.tensor_names.len());
        for name in &summary.tensor_names {
            let loc = reader
                .tensor_info(name)
                .ok_or(CoreError::ArtifactCorrupted(
                    "tensor disappeared from shard index",
                ))?;
            if let Some((layer, _suffix)) = parse_moe_expert_tensor_layer(name) {
                let spec = plan.layer_specs.get(&layer).ok_or(CoreError::Config(
                    "routed MoE tensor layer missing from MoeRewritePlan layer_specs",
                ))?;
                let (slab_bytes, _) = checked_expert_slab_span(
                    &loc.dims,
                    loc.ggml_type,
                    loc.byte_len,
                    orig_expert_count,
                    0,
                )?;
                // Validate every retained expert offset with checked arithmetic.
                for &old_id in &spec.new_to_old {
                    let _ = checked_expert_slab_span(
                        &loc.dims,
                        loc.ggml_type,
                        loc.byte_len,
                        orig_expert_count,
                        old_id,
                    )?;
                }
                let mut new_dims = loc.dims.clone();
                if let Some(last) = new_dims.last_mut() {
                    *last = new_expert_count;
                }
                let new_byte_len = slab_bytes
                    .checked_mul(new_expert_count)
                    .ok_or(CoreError::InvalidLayout("rewritten tensor byte overflow"))?;
                list.push(PlannedTensorWrite {
                    name: name.clone(),
                    orig_dims: loc.dims.clone(),
                    new_dims,
                    ggml_type: loc.ggml_type,
                    rel_offset: 0,
                    byte_len: new_byte_len,
                    rewritten_expert_axis: true,
                    copy_spec: TensorCopySpec::ExpertSlabs {
                        src_shard_idx,
                        src_tensor_abs_offset: loc.file_byte_offset,
                        slab_bytes,
                        old_expert_ids: spec.new_to_old.clone(),
                    },
                });
                continue;
            }
            list.push(PlannedTensorWrite {
                name: name.clone(),
                orig_dims: loc.dims.clone(),
                new_dims: loc.dims.clone(),
                ggml_type: loc.ggml_type,
                rel_offset: 0,
                byte_len: loc.byte_len,
                rewritten_expert_axis: false,
                copy_spec: TensorCopySpec::Full {
                    src_shard_idx,
                    src_abs_offset: loc.file_byte_offset,
                    byte_len: loc.byte_len,
                },
            });
        }
        per_src_shard_tensors.push(list);
    }

    // Partition into output shards (either preserving source shards or packing by max_shard_payload_bytes).
    let output_shard_buckets: Vec<Vec<PlannedTensorWrite>> =
        if let Some(max_bytes) = plan.max_shard_payload_bytes {
            let cap = max_bytes.max(1);
            let mut buckets: Vec<Vec<PlannedTensorWrite>> = Vec::new();
            let mut cur = Vec::new();
            let mut cur_bytes = 0_u64;
            for shard_list in per_src_shard_tensors {
                for t in shard_list {
                    let t_len = t.byte_len as u64;
                    if !cur.is_empty() && cur_bytes.saturating_add(t_len) > cap {
                        buckets.push(cur);
                        cur = Vec::new();
                        cur_bytes = 0;
                    }
                    cur_bytes = cur_bytes.saturating_add(t_len);
                    cur.push(t);
                }
            }
            if !cur.is_empty() {
                buckets.push(cur);
            }
            buckets
        } else {
            per_src_shard_tensors
        };

    let out_split_count = output_shard_buckets.len();
    let total_tensor_count: usize = output_shard_buckets.iter().map(Vec::len).sum();
    let mut planned_shards = Vec::with_capacity(out_split_count);

    for (split_no, mut tensors) in output_shard_buckets.into_iter().enumerate() {
        let filename = if out_split_count == 1 {
            format!("{}.gguf", plan.output_prefix)
        } else {
            format!(
                "{}-{:05}-of-{:05}.gguf",
                plan.output_prefix,
                split_no + 1,
                out_split_count
            )
        };
        let mut shard_meta = BTreeMap::new();
        if split_no == 0 {
            for (k, v) in &updated_base_meta {
                if !k.starts_with("split.") {
                    shard_meta.insert(k.clone(), v.clone());
                }
            }
        } else {
            shard_meta.insert(
                "general.alignment".to_string(),
                GgufValue::U32(alignment as u32),
            );
        }
        if out_split_count > 1 {
            shard_meta.insert("split.no".to_string(), GgufValue::U16(split_no as u16));
            shard_meta.insert(
                "split.count".to_string(),
                GgufValue::U16(out_split_count as u16),
            );
            shard_meta.insert(
                "split.tensors.count".to_string(),
                GgufValue::I32(total_tensor_count as i32),
            );
        }

        // Compute aligned relative offsets inside this output shard.
        let align_u64 = alignment as u64;
        let mut cur_rel = 0_u64;
        let mut payload_bytes = 0_u64;
        for t in &mut tensors {
            cur_rel = cur_rel
                .div_ceil(align_u64)
                .checked_mul(align_u64)
                .ok_or(CoreError::InvalidLayout("output shard rel_offset overflow"))?;
            t.rel_offset = cur_rel;
            let len_u64 = t.byte_len as u64;
            cur_rel = cur_rel
                .checked_add(len_u64)
                .ok_or(CoreError::InvalidLayout(
                    "output shard data section overflow",
                ))?;
            payload_bytes = payload_bytes
                .checked_add(len_u64)
                .ok_or(CoreError::InvalidLayout(
                    "output shard payload_bytes overflow",
                ))?;
        }

        let header_bytes = serialize_shard_header(&shard_meta, &tensors, alignment)?;
        let data_section_offset = header_bytes.len() as u64;
        let expected_file_bytes =
            data_section_offset
                .checked_add(cur_rel)
                .ok_or(CoreError::InvalidLayout(
                    "output shard total file size overflow",
                ))?;

        planned_shards.push(PlannedOutputShard {
            split_no,
            split_count: out_split_count,
            filename,
            alignment,
            header_bytes,
            data_section_offset,
            expected_file_bytes,
            payload_bytes,
            tensors,
        });
    }

    // =========================================================================
    // PASS 2: Stream slabs into staging dir, fsync, verify via ShardedGgufReader,
    //         then atomically rename into out_dir!
    // =========================================================================
    fs::create_dir_all(out_dir).map_err(|e| {
        CoreError::IoError(format!(
            "failed creating rewrite out_dir {}: {e}",
            out_dir.display()
        ))
    })?;
    let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
    let staging_dir = out_dir.join(format!(
        ".staging_moe_rewrite_{}_{}",
        std::process::id(),
        nonce
    ));
    fs::create_dir_all(&staging_dir).map_err(|e| {
        CoreError::IoError(format!(
            "failed creating staging dir {}: {e}",
            staging_dir.display()
        ))
    })?;

    let result = (|| -> CoreResult<RewriteManifest> {
        let mut src_handles = Vec::with_capacity(single_readers.len());
        for reader in &single_readers {
            src_handles.push(reader.clone_read_handle()?);
        }

        let mut copy_buf = vec![0_u8; plan.chunk_bytes];
        let mut written_budget = 0_u64;
        let mut shard_records = Vec::with_capacity(planned_shards.len());
        let mut tensor_records = BTreeMap::new();
        let mut total_payload_bytes = 0_u64;
        let mut total_file_bytes = 0_u64;

        for shard in &planned_shards {
            let staged_path = staging_dir.join(&shard.filename);
            let file = File::create(&staged_path).map_err(|e| {
                CoreError::IoError(format!(
                    "failed creating staged shard {}: {e}",
                    staged_path.display()
                ))
            })?;
            let mut writer = BufWriter::with_capacity(64 * 1024, file);
            let mut shard_hasher = Sha256::new();

            write_checked(
                &mut writer,
                &shard.header_bytes,
                &mut shard_hasher,
                &mut written_budget,
                write_byte_fault_limit,
            )?;
            let mut cur_data_pos = 0_u64;

            for t in &shard.tensors {
                if t.rel_offset < cur_data_pos {
                    return Err(CoreError::InvalidLayout(
                        "non-monotonic relative offset during Pass 2 streaming write",
                    ));
                }
                let pad_needed = (t.rel_offset - cur_data_pos) as usize;
                if pad_needed > 0 {
                    let zeros = vec![0_u8; pad_needed];
                    write_checked(
                        &mut writer,
                        &zeros,
                        &mut shard_hasher,
                        &mut written_budget,
                        write_byte_fault_limit,
                    )?;
                    cur_data_pos += pad_needed as u64;
                }

                let mut tensor_hasher = Sha256::new();
                match &t.copy_spec {
                    TensorCopySpec::Full {
                        src_shard_idx,
                        src_abs_offset,
                        byte_len,
                    } => {
                        stream_copy_range(
                            &src_handles[*src_shard_idx],
                            *src_abs_offset,
                            *byte_len,
                            &mut copy_buf,
                            &mut writer,
                            &mut shard_hasher,
                            &mut tensor_hasher,
                            &mut written_budget,
                            write_byte_fault_limit,
                        )?;
                        cur_data_pos += *byte_len as u64;
                    }
                    TensorCopySpec::ExpertSlabs {
                        src_shard_idx,
                        src_tensor_abs_offset,
                        slab_bytes,
                        old_expert_ids,
                    } => {
                        for &old_id in old_expert_ids {
                            let slab_rel = (old_id as u64)
                                .checked_mul(*slab_bytes as u64)
                                .ok_or(CoreError::InvalidLayout("slab rel offset overflow"))?;
                            let slab_abs = src_tensor_abs_offset
                                .checked_add(slab_rel)
                                .ok_or(CoreError::InvalidLayout("slab abs offset overflow"))?;
                            stream_copy_range(
                                &src_handles[*src_shard_idx],
                                slab_abs,
                                *slab_bytes,
                                &mut copy_buf,
                                &mut writer,
                                &mut shard_hasher,
                                &mut tensor_hasher,
                                &mut written_budget,
                                write_byte_fault_limit,
                            )?;
                            cur_data_pos += *slab_bytes as u64;
                        }
                    }
                }

                tensor_records.insert(
                    t.name.clone(),
                    RewriteTensorRecord {
                        name: t.name.clone(),
                        orig_dims: t.orig_dims.clone(),
                        new_dims: t.new_dims.clone(),
                        ggml_type: t.ggml_type,
                        shard_idx: shard.split_no,
                        byte_len: t.byte_len,
                        sha256_hex: tensor_hasher.finalize_hex(),
                        rewritten_expert_axis: t.rewritten_expert_axis,
                    },
                );
            }

            writer.flush().map_err(|e| {
                CoreError::IoError(format!("failed flushing staged GGUF shard: {e}"))
            })?;
            let inner_file = writer.into_inner().map_err(|e| {
                CoreError::IoError(format!("failed finalizing staged GGUF writer: {e}"))
            })?;
            inner_file.sync_all().map_err(|e| {
                CoreError::IoError(format!("failed fsyncing staged GGUF shard: {e}"))
            })?;

            let actual_len = fs::metadata(&staged_path)
                .map_err(|e| CoreError::IoError(format!("failed stating staged shard: {e}")))?
                .len();
            if actual_len != shard.expected_file_bytes {
                return Err(CoreError::ArtifactCorrupted(
                    "staged GGUF shard length mismatch after streaming write",
                ));
            }
            let _align_check = shard.alignment;
            let _data_off_check = shard.data_section_offset;

            total_payload_bytes = total_payload_bytes
                .checked_add(shard.payload_bytes)
                .ok_or(CoreError::InvalidLayout("total_payload_bytes overflow"))?;
            total_file_bytes = total_file_bytes
                .checked_add(actual_len)
                .ok_or(CoreError::InvalidLayout("total_file_bytes overflow"))?;

            shard_records.push(RewriteShardRecord {
                split_no: shard.split_no,
                split_count: shard.split_count,
                filename: shard.filename.clone(),
                file_bytes: actual_len,
                payload_bytes: shard.payload_bytes,
                tensor_count: shard.tensors.len(),
                sha256_hex: shard_hasher.finalize_hex(),
            });
        }

        // Pre-publish reload verification via ShardedGgufReader on staging directory!
        let verify_reader = ShardedGgufReader::open(&staging_dir)?;
        if verify_reader.shard_count() != planned_shards.len()
            || verify_reader.tensor_count() != tensor_records.len()
        {
            return Err(CoreError::ArtifactCorrupted(
                "staged GGUF verification count mismatch",
            ));
        }
        let verify_hp = verify_reader.extract_model_hyperparams()?;
        if verify_hp.expert_count != Some(new_expert_count)
            || verify_hp.expert_used_count != Some(expert_used_count)
        {
            return Err(CoreError::ArtifactCorrupted(
                "staged GGUF metadata expert_count or expert_used_count verification mismatch",
            ));
        }
        for (name, rec) in &tensor_records {
            let loc = verify_reader
                .tensor_info(name)
                .ok_or(CoreError::ArtifactCorrupted(
                    "staged GGUF missing rewritten tensor on reload",
                ))?;
            if loc.dims != rec.new_dims
                || loc.ggml_type != rec.ggml_type
                || loc.byte_len != rec.byte_len
            {
                return Err(CoreError::ArtifactCorrupted(
                    "staged GGUF tensor metadata mismatch on reload",
                ));
            }
            if parse_moe_expert_tensor_layer(name).is_some()
                && loc.dims.last().copied() != Some(new_expert_count)
            {
                return Err(CoreError::ArtifactCorrupted(
                    "staged GGUF routed MoE tensor expert axis does not match new_expert_count",
                ));
            }
        }
        drop(verify_reader);

        let layer_maps: BTreeMap<usize, Vec<usize>> = plan
            .layer_specs
            .iter()
            .map(|(&l, s)| (l, s.new_to_old.clone()))
            .collect();

        let mut manifest_digest_input = String::new();
        for sr in &shard_records {
            manifest_digest_input.push_str(&sr.filename);
            manifest_digest_input.push(':');
            manifest_digest_input.push_str(&sr.sha256_hex);
            manifest_digest_input.push('\n');
        }
        for (l, map) in &layer_maps {
            manifest_digest_input.push_str(&format!("layer={l}:{map:?}\n"));
        }
        let manifest_digest_hex = sha256_hex(manifest_digest_input.as_bytes());

        let manifest = RewriteManifest {
            schema_version: "tv-moe-rewrite/v1".to_string(),
            architecture,
            orig_expert_count,
            new_expert_count,
            expert_used_count,
            total_payload_bytes,
            total_file_bytes,
            shards: shard_records,
            tensors: tensor_records,
            layer_maps,
            manifest_digest_hex,
        };

        let manifest_json = manifest.to_canonical_json();
        let staged_manifest_path = staging_dir.join("rewrite_manifest.json");
        {
            let mut mf = File::create(&staged_manifest_path).map_err(|e| {
                CoreError::IoError(format!("failed creating staged rewrite_manifest.json: {e}"))
            })?;
            mf.write_all(manifest_json.as_bytes()).map_err(|e| {
                CoreError::IoError(format!("failed writing staged rewrite_manifest.json: {e}"))
            })?;
            mf.sync_all().map_err(|e| {
                CoreError::IoError(format!("failed fsyncing staged rewrite_manifest.json: {e}"))
            })?;
        }

        // Atomic publish: rename verified shards first, then manifest last!
        for sr in &manifest.shards {
            let src = staging_dir.join(&sr.filename);
            let dst = out_dir.join(&sr.filename);
            fs::rename(&src, &dst).map_err(|e| {
                CoreError::IoError(format!(
                    "failed publishing rewritten shard {}: {e}",
                    dst.display()
                ))
            })?;
        }
        fs::rename(&staged_manifest_path, out_dir.join("rewrite_manifest.json")).map_err(|e| {
            CoreError::IoError(format!("failed publishing rewrite_manifest.json: {e}"))
        })?;
        let _ = fs::remove_dir_all(&staging_dir);
        Ok(manifest)
    })();

    if result.is_err() {
        let _ = fs::remove_dir_all(&staging_dir);
    }
    result
}

fn serialize_shard_header(
    metadata: &BTreeMap<String, GgufValue>,
    tensors: &[PlannedTensorWrite],
    alignment: usize,
) -> CoreResult<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (k, v) in metadata {
        write_gguf_str(&mut out, k);
        write_gguf_value_typed(&mut out, v)?;
    }
    for t in tensors {
        write_gguf_str(&mut out, &t.name);
        out.extend_from_slice(&(t.new_dims.len() as u32).to_le_bytes());
        for &d in &t.new_dims {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.to_le_bytes());
        out.extend_from_slice(&t.rel_offset.to_le_bytes());
    }
    if !tensors.is_empty() {
        let padded = out.len().div_ceil(alignment) * alignment;
        out.resize(padded, 0);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn stream_copy_range(
    src_handle: &crate::sharded::ShardedReadHandle,
    src_abs_offset: u64,
    total_len: usize,
    chunk_buf: &mut [u8],
    writer: &mut BufWriter<File>,
    shard_hasher: &mut Sha256,
    tensor_hasher: &mut Sha256,
    written_budget: &mut u64,
    fault_limit: Option<u64>,
) -> CoreResult<()> {
    let mut copied = 0_usize;
    while copied < total_len {
        let take = (total_len - copied).min(chunk_buf.len());
        let slice = &mut chunk_buf[..take];
        let read_off = src_abs_offset
            .checked_add(copied as u64)
            .ok_or(CoreError::InvalidLayout("stream copy offset overflow"))?;
        src_handle.read_exact_at_shard(0, read_off, slice)?;
        tensor_hasher.update(slice);
        write_checked(writer, slice, shard_hasher, written_budget, fault_limit)?;
        copied += take;
    }
    Ok(())
}

fn write_checked(
    writer: &mut BufWriter<File>,
    bytes: &[u8],
    shard_hasher: &mut Sha256,
    written_budget: &mut u64,
    fault_limit: Option<u64>,
) -> CoreResult<()> {
    let next = written_budget
        .checked_add(bytes.len() as u64)
        .ok_or(CoreError::IoError(
            "write byte counter overflow".to_string(),
        ))?;
    if let Some(limit) = fault_limit {
        if next > limit {
            return Err(CoreError::IoError(
                "simulated truncated write fault limit exceeded".to_string(),
            ));
        }
    }
    writer
        .write_all(bytes)
        .map_err(|e| CoreError::IoError(format!("failed writing GGUF shard bytes: {e}")))?;
    shard_hasher.update(bytes);
    *written_budget = next;
    Ok(())
}
