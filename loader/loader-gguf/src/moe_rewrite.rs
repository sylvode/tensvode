//! Streaming 2-pass physical GGUF v3 sharded MoE rewriter (`A2.06`) and synthetic
//! multi-shard Qwen4-compatible GGUF v3 fixture generator.
//!
//! Pass 1 inspects source shard headers only (zero payload buffering), validates
//! block-aligned expert slab spans with checked arithmetic, builds updated GGUF v3
//! headers, shard splits, and aligned relative offsets.
//! Pass 2 streams surviving expert slabs and unchanged tensors in bounded chunks from
//! source shards into private staging files, fsyncs, validates by fresh `ShardedGgufReader`
//! open, and atomically publishes output shards + `rewrite_manifest.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tensvode_core_error::{CoreError, CoreResult};

use crate::digest::{Sha256, sha256_file_hex, sha256_hex};
use crate::kquants::{GGML_TYPE_F32, GGML_TYPE_Q4_0, ggml_tensor_byte_len, ggml_type_block_spec};
use crate::sharded::ShardedGgufReader;
use crate::{
    GgufV3Writer, GgufValue, encode_q4_0_blocks, gguf_value_as_usize, write_gguf_str,
    write_gguf_value_typed,
};

static STAGING_NONCE: AtomicU64 = AtomicU64::new(1);

/// Per-layer expert retain specification referencing original parent expert IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerExpertRetainSpec {
    pub layer: usize,
    /// Ordered retained original expert IDs (`len == target_expert_count`).
    pub new_to_old: Vec<usize>,
    /// Protected original expert IDs that MUST appear in `new_to_old`.
    pub protected: Vec<usize>,
}

/// Complete physical rewrite plan for [`rewrite_gguf_moe_sharded`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeRewritePlan {
    pub target_expert_count: usize,
    pub layer_specs: BTreeMap<usize, LayerExpertRetainSpec>,
    /// Optional explicit inverse (`old_id -> new_id`) mappings per layer; when non-empty,
    /// every routed MoE layer MUST have an exact bijective inverse matching `new_to_old` (`TV-05`).
    pub old_to_new_maps: BTreeMap<usize, BTreeMap<usize, usize>>,
    /// Optional expected SHA-256 digest of the input parent GGUF shard set (`TV-05`).
    pub expected_parent_digest_hex: Option<String>,
    /// Optional explicit sparse MTP layer index (`blk.M.*`).
    pub mtp_layer: Option<usize>,
    /// Bounded streaming copy chunk size in bytes (never buffers entire multi-GB models).
    pub chunk_bytes: usize,
    /// Output filename prefix (e.g. `"model"` -> `model-00001-of-00002.gguf`).
    pub output_prefix: String,
    /// Optional target maximum payload bytes per shard; `None` preserves source shard count.
    pub max_shard_payload_bytes: Option<u64>,
}

impl MoeRewritePlan {
    #[must_use]
    pub fn new(
        target_expert_count: usize,
        layer_specs: BTreeMap<usize, LayerExpertRetainSpec>,
    ) -> Self {
        Self {
            target_expert_count,
            layer_specs,
            old_to_new_maps: BTreeMap::new(),
            expected_parent_digest_hex: None,
            mtp_layer: None,
            chunk_bytes: 256 * 1024,
            output_prefix: "model".to_string(),
            max_shard_payload_bytes: None,
        }
    }

    /// Attaches an explicit expected parent GGUF digest that must match before writing any bytes.
    #[must_use]
    pub fn with_expected_parent_digest(mut self, digest_hex: impl Into<String>) -> Self {
        self.expected_parent_digest_hex = Some(digest_hex.into());
        self
    }

    /// Attaches explicit per-layer `old_to_new` inverse maps verified for exact bijection.
    #[must_use]
    pub fn with_old_to_new_maps(mut self, maps: BTreeMap<usize, BTreeMap<usize, usize>>) -> Self {
        self.old_to_new_maps = maps;
        self
    }
}

/// Computes the canonical `tensvode-artifact-content-v1` aggregate SHA-256 hex digest over
/// `input_shards` (matching `inspect_artifact_strict` / `bind_artifact_strict`).
pub fn compute_parent_shards_digest_hex(input_shards: &[PathBuf]) -> CoreResult<String> {
    if input_shards.is_empty() {
        return Err(CoreError::Config(
            "compute_parent_shards_digest_hex requires >= 1 input shard",
        ));
    }
    let mut ordered: Vec<(String, &PathBuf)> = input_shards
        .iter()
        .map(|p| {
            let rel = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("shard.gguf")
                .to_string();
            (rel, p)
        })
        .collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0));

    let mut agg = Sha256::new();
    agg.update(b"tensvode-artifact-content-v1\n");
    for (rel_name, path) in ordered {
        let len = fs::metadata(path)
            .map_err(|e| CoreError::IoError(format!("stat shard {}: {e}", path.display())))?
            .len();
        let hex = sha256_file_hex(path)?;
        agg.update(rel_name.as_bytes());
        agg.update(b"\0");
        agg.update(&len.to_le_bytes());
        agg.update(hex.as_bytes());
        agg.update(b"\n");
    }
    Ok(agg.finalize_hex())
}

/// Builds the exact bijective inverse map (`old_expert_id -> new_expert_id`) for `new_to_old`.
pub fn build_old_to_new_map(
    new_to_old: &[usize],
    orig_expert_count: usize,
) -> CoreResult<BTreeMap<usize, usize>> {
    let mut inv = BTreeMap::new();
    for (new_id, &old_id) in new_to_old.iter().enumerate() {
        if old_id >= orig_expert_count {
            return Err(CoreError::Config(
                "LayerExpertRetainSpec expert ID out of range for orig_expert_count",
            ));
        }
        if inv.insert(old_id, new_id).is_some() {
            return Err(CoreError::Config(
                "LayerExpertRetainSpec duplicate original expert ID in new_to_old",
            ));
        }
    }
    Ok(inv)
}

fn verify_expected_parent_digest(
    ordered_shards: &[&PathBuf],
    expected_hex: &str,
) -> CoreResult<()> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CoreError::ArtifactVerify(
            "MoeRewritePlan expected_parent_digest_hex must be a 64-character SHA-256 hex string",
        ));
    }
    let owned: Vec<PathBuf> = ordered_shards.iter().map(|p| (*p).clone()).collect();
    let canonical = compute_parent_shards_digest_hex(&owned)?;
    if canonical == expected {
        return Ok(());
    }
    // Also accept bundle-export `{filename}:{sha256}\n` aggregate or single-shard file SHA-256.
    let mut bundle_input = String::new();
    let mut single_hex: Option<String> = None;
    for p in ordered_shards {
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("shard.gguf");
        let fh = sha256_file_hex(p)?;
        if ordered_shards.len() == 1 {
            single_hex = Some(fh.clone());
        }
        bundle_input.push_str(&format!("{fname}:{fh}\n"));
    }
    if sha256_hex(bundle_input.as_bytes()) == expected
        || single_hex.as_deref() == Some(expected.as_str())
    {
        return Ok(());
    }
    Err(CoreError::ArtifactVerify(
        "MoeRewritePlan expected_parent_digest_hex mismatch against input GGUF shards",
    ))
}

/// Per-tensor audit entry recorded in [`RewriteManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteTensorRecord {
    pub name: String,
    pub orig_dims: Vec<usize>,
    pub new_dims: Vec<usize>,
    pub ggml_type: u32,
    pub shard_idx: usize,
    pub byte_len: usize,
    pub sha256_hex: String,
    pub rewritten_expert_axis: bool,
}

/// Per-shard audit entry recorded in [`RewriteManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteShardRecord {
    pub split_no: usize,
    pub split_count: usize,
    pub filename: String,
    pub file_bytes: u64,
    pub payload_bytes: u64,
    pub tensor_count: usize,
    pub sha256_hex: String,
}

/// Complete manifest emitted alongside rewritten GGUF shards (`rewrite_manifest.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteManifest {
    pub schema_version: String,
    pub architecture: String,
    pub orig_expert_count: usize,
    pub new_expert_count: usize,
    pub expert_used_count: usize,
    pub total_payload_bytes: u64,
    pub total_file_bytes: u64,
    pub shards: Vec<RewriteShardRecord>,
    pub tensors: BTreeMap<String, RewriteTensorRecord>,
    pub layer_maps: BTreeMap<usize, Vec<usize>>,
    pub manifest_digest_hex: String,
}

impl RewriteManifest {
    /// Serializes this manifest into deterministic canonical JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push('{');
        out.push_str("\"architecture\":");
        push_json_str(&mut out, &self.architecture);
        out.push_str(",\"expert_used_count\":");
        out.push_str(&self.expert_used_count.to_string());
        out.push_str(",\"layer_maps\":{");
        for (idx, (layer, map)) in self.layer_maps.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            push_json_str(&mut out, &layer.to_string());
            out.push_str(":[");
            for (mi, &id) in map.iter().enumerate() {
                if mi > 0 {
                    out.push(',');
                }
                out.push_str(&id.to_string());
            }
            out.push(']');
        }
        out.push_str("},\"manifest_digest_hex\":");
        push_json_str(&mut out, &self.manifest_digest_hex);
        out.push_str(",\"new_expert_count\":");
        out.push_str(&self.new_expert_count.to_string());
        out.push_str(",\"orig_expert_count\":");
        out.push_str(&self.orig_expert_count.to_string());
        out.push_str(",\"schema_version\":");
        push_json_str(&mut out, &self.schema_version);
        out.push_str(",\"shards\":[");
        for (i, s) in self.shards.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"file_bytes\":");
            out.push_str(&s.file_bytes.to_string());
            out.push_str(",\"filename\":");
            push_json_str(&mut out, &s.filename);
            out.push_str(",\"payload_bytes\":");
            out.push_str(&s.payload_bytes.to_string());
            out.push_str(",\"sha256_hex\":");
            push_json_str(&mut out, &s.sha256_hex);
            out.push_str(",\"split_count\":");
            out.push_str(&s.split_count.to_string());
            out.push_str(",\"split_no\":");
            out.push_str(&s.split_no.to_string());
            out.push_str(",\"tensor_count\":");
            out.push_str(&s.tensor_count.to_string());
            out.push('}');
        }
        out.push_str("],\"tensors\":{");
        for (i, (name, rec)) in self.tensors.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, name);
            out.push_str(":{\"byte_len\":");
            out.push_str(&rec.byte_len.to_string());
            out.push_str(",\"ggml_type\":");
            out.push_str(&rec.ggml_type.to_string());
            out.push_str(",\"new_dims\":[");
            for (di, &d) in rec.new_dims.iter().enumerate() {
                if di > 0 {
                    out.push(',');
                }
                out.push_str(&d.to_string());
            }
            out.push_str("],\"orig_dims\":[");
            for (di, &d) in rec.orig_dims.iter().enumerate() {
                if di > 0 {
                    out.push(',');
                }
                out.push_str(&d.to_string());
            }
            out.push_str("],\"rewritten_expert_axis\":");
            out.push_str(if rec.rewritten_expert_axis {
                "true"
            } else {
                "false"
            });
            out.push_str(",\"sha256_hex\":");
            push_json_str(&mut out, &rec.sha256_hex);
            out.push_str(",\"shard_idx\":");
            out.push_str(&rec.shard_idx.to_string());
            out.push('}');
        }
        out.push_str("},\"total_file_bytes\":");
        out.push_str(&self.total_file_bytes.to_string());
        out.push_str(",\"total_payload_bytes\":");
        out.push_str(&self.total_payload_bytes.to_string());
        out.push('}');
        out
    }
}

/// Checks whether a tensor name is a MoE expert-axis tensor belonging to `blk.<L>.*`.
#[must_use]
pub fn parse_moe_expert_tensor_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer = layer_str.parse::<usize>().ok()?;
    let is_expert_axis = matches!(
        suffix,
        "ffn_gate_inp.weight"
            | "ffn_gate_inp.bias"
            | "ffn_gate_exps.weight"
            | "ffn_gate_exps.bias"
            | "ffn_up_exps.weight"
            | "ffn_up_exps.bias"
            | "ffn_down_exps.weight"
            | "ffn_down_exps.bias"
            | "ffn_gate_up_exps.weight"
            | "ffn_gate_up_exps.bias"
            | "exp_probs_b.bias"
    );
    if is_expert_axis {
        Some((layer, suffix))
    } else {
        None
    }
}

/// Computes the exact byte span `(slab_bytes, expert_offset_bytes)` for expert `expert_id`
/// inside an expert-axis tensor with logical dimensions `dims` (last dim == `expert_count`).
pub fn checked_expert_slab_span(
    dims: &[usize],
    ggml_type: u32,
    total_byte_len: usize,
    expert_count: usize,
    expert_id: usize,
) -> CoreResult<(usize, u64)> {
    if dims.len() < 2 || dims.last().copied() != Some(expert_count) || expert_count == 0 {
        return Err(CoreError::InvalidLayout(
            "MoE expert tensor last dimension mismatch with expert_count",
        ));
    }
    if expert_id >= expert_count {
        return Err(CoreError::Config("expert_id out of range for slab span"));
    }
    let (blk_elems, _blk_bytes) = ggml_type_block_spec(ggml_type)?;
    if dims[0] % blk_elems != 0 {
        return Err(CoreError::InvalidLayout(
            "MoE expert tensor dim[0] is not aligned to GGML block_elements",
        ));
    }
    let inner_elems = dims[..dims.len() - 1]
        .iter()
        .copied()
        .try_fold(1_usize, usize::checked_mul)
        .ok_or(CoreError::InvalidLayout("MoE slab inner element overflow"))?;
    let slab_bytes = ggml_tensor_byte_len(ggml_type, inner_elems)?;
    let expected_total = slab_bytes
        .checked_mul(expert_count)
        .ok_or(CoreError::InvalidLayout("MoE tensor total byte overflow"))?;
    if expected_total != total_byte_len {
        return Err(CoreError::ArtifactCorrupted(
            "MoE expert tensor byte length does not match slab_bytes * expert_count",
        ));
    }
    let offset = (expert_id as u64)
        .checked_mul(slab_bytes as u64)
        .ok_or(CoreError::InvalidLayout("MoE expert slab offset overflow"))?;
    let end = offset
        .checked_add(slab_bytes as u64)
        .ok_or(CoreError::InvalidLayout("MoE expert slab end overflow"))?;
    if end > total_byte_len as u64 {
        return Err(CoreError::ArtifactCorrupted(
            "MoE expert slab extends past tensor bounds",
        ));
    }
    Ok((slab_bytes, offset))
}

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

/// Configuration for [`build_synthetic_sharded_qwen4_gguf`].
#[derive(Clone, Debug)]
pub struct SyntheticQwen4Config {
    pub main_layers: usize,
    pub nextn_predict_layers: usize,
    pub hidden_dim: usize,
    pub expert_ffn_dim: usize,
    pub shared_ffn_dim: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub vocab_size: usize,
    pub shard_count: usize,
    pub expert_ggml_type: u32,
}

impl Default for SyntheticQwen4Config {
    fn default() -> Self {
        Self {
            main_layers: 2,
            nextn_predict_layers: 1,
            hidden_dim: 64,
            expert_ffn_dim: 32,
            shared_ffn_dim: 32,
            expert_count: 8,
            expert_used_count: 2,
            vocab_size: 16,
            shard_count: 2,
            expert_ggml_type: GGML_TYPE_Q4_0,
        }
    }
}

/// Builds a real, valid, multi-shard Qwen4-compatible GGUF v3 model directory containing
/// distinct per-expert quantized/dense slabs, shared experts, 1M context metadata, and an
/// optional sparse MTP layer (`blk.M.nextn.eh_proj.weight` + `blk.M.ffn_*_exps.weight`).
pub fn build_synthetic_sharded_qwen4_gguf(
    out_dir: &Path,
    cfg: &SyntheticQwen4Config,
) -> CoreResult<Vec<PathBuf>> {
    if cfg.main_layers == 0
        || cfg.hidden_dim == 0
        || cfg.expert_ffn_dim == 0
        || cfg.shared_ffn_dim == 0
        || cfg.expert_count == 0
        || cfg.expert_used_count == 0
        || cfg.expert_used_count > cfg.expert_count
        || cfg.shard_count == 0
    {
        return Err(CoreError::Config("invalid SyntheticQwen4Config"));
    }
    fs::create_dir_all(out_dir).map_err(|e| {
        CoreError::IoError(format!(
            "failed creating synthetic GGUF dir {}: {e}",
            out_dir.display()
        ))
    })?;

    let total_layers = cfg.main_layers + cfg.nextn_predict_layers;
    let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();

    // Token embeddings & output norm.
    let emb: Vec<f32> = (0..cfg.hidden_dim * cfg.vocab_size)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    tensors.push((
        "token_embd.weight".to_string(),
        vec![cfg.hidden_dim, cfg.vocab_size],
        GGML_TYPE_F32,
        f32_slice_to_le(&emb),
    ));
    let out_norm = vec![1.0_f32; cfg.hidden_dim];
    tensors.push((
        "output_norm.weight".to_string(),
        vec![cfg.hidden_dim],
        GGML_TYPE_F32,
        f32_slice_to_le(&out_norm),
    ));

    for l in 0..total_layers {
        let is_mtp = l >= cfg.main_layers;
        if is_mtp {
            let eh: Vec<f32> = (0..cfg.hidden_dim * cfg.hidden_dim)
                .map(|i| ((i + l * 7) % 13) as f32 * 0.02 - 0.1)
                .collect();
            tensors.push((
                format!("blk.{l}.nextn.eh_proj.weight"),
                vec![cfg.hidden_dim, cfg.hidden_dim],
                GGML_TYPE_F32,
                f32_slice_to_le(&eh),
            ));
        }

        // Router gate [H, E] (F32, last dim == E).
        let mut router = Vec::with_capacity(cfg.hidden_dim * cfg.expert_count);
        for e in 0..cfg.expert_count {
            for h in 0..cfg.hidden_dim {
                let v =
                    ((e as f32 + 1.0) * 0.13) + ((h % 7) as f32 - 3.0) * 0.02 + (l as f32) * 0.05;
                router.push(v);
            }
        }
        tensors.push((
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![cfg.hidden_dim, cfg.expert_count],
            GGML_TYPE_F32,
            f32_slice_to_le(&router),
        ));

        // 3D routed expert slabs: gate [H, F, E], up [H, F, E], down [F, H, E].
        let gate_bytes = make_expert_3d_bytes(
            l,
            1,
            cfg.hidden_dim,
            cfg.expert_ffn_dim,
            cfg.expert_count,
            cfg.expert_ggml_type,
        )?;
        let up_bytes = make_expert_3d_bytes(
            l,
            2,
            cfg.hidden_dim,
            cfg.expert_ffn_dim,
            cfg.expert_count,
            cfg.expert_ggml_type,
        )?;
        let down_bytes = make_expert_3d_bytes(
            l,
            3,
            cfg.expert_ffn_dim,
            cfg.hidden_dim,
            cfg.expert_count,
            cfg.expert_ggml_type,
        )?;
        tensors.push((
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![cfg.hidden_dim, cfg.expert_ffn_dim, cfg.expert_count],
            cfg.expert_ggml_type,
            gate_bytes,
        ));
        tensors.push((
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![cfg.hidden_dim, cfg.expert_ffn_dim, cfg.expert_count],
            cfg.expert_ggml_type,
            up_bytes,
        ));
        tensors.push((
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![cfg.expert_ffn_dim, cfg.hidden_dim, cfg.expert_count],
            cfg.expert_ggml_type,
            down_bytes,
        ));

        // Shared expert branch (invariant under routed expert pruning).
        let sh_gate: Vec<f32> = (0..cfg.hidden_dim * cfg.shared_ffn_dim)
            .map(|i| (((i + l * 11) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let sh_up: Vec<f32> = (0..cfg.hidden_dim * cfg.shared_ffn_dim)
            .map(|i| (((i * 3 + l * 5) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let sh_down: Vec<f32> = (0..cfg.shared_ffn_dim * cfg.hidden_dim)
            .map(|i| (((i * 5 + l * 7) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let sh_inp: Vec<f32> = (0..cfg.hidden_dim)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.05)
            .collect();
        tensors.push((
            format!("blk.{l}.ffn_gate_shexp.weight"),
            vec![cfg.hidden_dim, cfg.shared_ffn_dim],
            GGML_TYPE_F32,
            f32_slice_to_le(&sh_gate),
        ));
        tensors.push((
            format!("blk.{l}.ffn_up_shexp.weight"),
            vec![cfg.hidden_dim, cfg.shared_ffn_dim],
            GGML_TYPE_F32,
            f32_slice_to_le(&sh_up),
        ));
        tensors.push((
            format!("blk.{l}.ffn_down_shexp.weight"),
            vec![cfg.shared_ffn_dim, cfg.hidden_dim],
            GGML_TYPE_F32,
            f32_slice_to_le(&sh_down),
        ));
        tensors.push((
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            vec![cfg.hidden_dim],
            GGML_TYPE_F32,
            f32_slice_to_le(&sh_inp),
        ));
    }

    let total_tensors = tensors.len();
    let per_shard = total_tensors.div_ceil(cfg.shard_count);
    let mut shard_paths = Vec::with_capacity(cfg.shard_count);

    for split_no in 0..cfg.shard_count {
        let mut writer = GgufV3Writer::new();
        if split_no == 0 {
            writer.add_metadata(
                "general.architecture",
                GgufValue::Str("qwen4exp".to_string()),
            );
            writer.add_metadata("general.alignment", GgufValue::U32(32));
            writer.add_metadata("qwen4exp.block_count", GgufValue::U32(total_layers as u32));
            writer.add_metadata(
                "qwen4exp.embedding_length",
                GgufValue::U32(cfg.hidden_dim as u32),
            );
            writer.add_metadata("qwen4exp.attention.head_count", GgufValue::U32(4));
            writer.add_metadata("qwen4exp.attention.head_count_kv", GgufValue::U32(2));
            writer.add_metadata(
                "qwen4exp.attention.key_length",
                GgufValue::U32((cfg.hidden_dim / 4).max(1) as u32),
            );
            writer.add_metadata(
                "qwen4exp.expert_feed_forward_length",
                GgufValue::U32(cfg.expert_ffn_dim as u32),
            );
            writer.add_metadata(
                "qwen4exp.expert_count",
                GgufValue::U32(cfg.expert_count as u32),
            );
            writer.add_metadata(
                "qwen4exp.expert_used_count",
                GgufValue::U32(cfg.expert_used_count as u32),
            );
            writer.add_metadata(
                "qwen4exp.nextn_predict_layers",
                GgufValue::U32(cfg.nextn_predict_layers as u32),
            );
            // 1M context baseline metadata.
            writer.add_metadata("qwen4exp.context_length", GgufValue::U32(1_048_576));
            let vocab: Vec<GgufValue> = (0..cfg.vocab_size)
                .map(|i| GgufValue::Str(format!("tok_{i}")))
                .collect();
            writer.add_metadata("tokenizer.ggml.tokens", GgufValue::Array(vocab));
        } else {
            writer.add_metadata("general.alignment", GgufValue::U32(32));
        }
        if cfg.shard_count > 1 {
            writer.add_metadata("split.no", GgufValue::U16(split_no as u16));
            writer.add_metadata("split.count", GgufValue::U16(cfg.shard_count as u16));
            writer.add_metadata("split.tensors.count", GgufValue::I32(total_tensors as i32));
        }

        let start = split_no * per_shard;
        let end = ((split_no + 1) * per_shard).min(total_tensors);
        for (name, dims, ggml_type, raw) in &tensors[start..end] {
            writer.add_raw_tensor(name.clone(), dims.clone(), *ggml_type, raw.clone())?;
        }

        let fname = if cfg.shard_count == 1 {
            "model.gguf".to_string()
        } else {
            format!("model-{:05}-of-{:05}.gguf", split_no + 1, cfg.shard_count)
        };
        let path = out_dir.join(fname);
        fs::write(&path, writer.serialize()?).map_err(|e| {
            CoreError::IoError(format!(
                "failed writing synthetic GGUF shard {}: {e}",
                path.display()
            ))
        })?;
        shard_paths.push(path);
    }

    Ok(shard_paths)
}

fn make_expert_3d_bytes(
    layer: usize,
    salt: usize,
    dim0: usize,
    dim1: usize,
    expert_count: usize,
    ggml_type: u32,
) -> CoreResult<Vec<u8>> {
    let inner = dim0
        .checked_mul(dim1)
        .ok_or(CoreError::InvalidLayout("synthetic expert inner overflow"))?;
    let mut all = Vec::new();
    for e in 0..expert_count {
        let vals: Vec<f32> = (0..inner)
            .map(|i| {
                // Distinct deterministic non-zero pattern per (layer, salt, expert_id, i)
                let code = ((i * 7 + e * 31 + layer * 13 + salt * 5) % 15) as f32 - 7.0;
                (code * 0.125) + ((e as f32 + 1.0) * 0.03)
            })
            .collect();
        match ggml_type {
            GGML_TYPE_F32 => all.extend_from_slice(&f32_slice_to_le(&vals)),
            GGML_TYPE_Q4_0 => all.extend_from_slice(&encode_q4_0_blocks(&vals)?),
            _ => {
                return Err(CoreError::Unsupported(
                    "synthetic Qwen4 builder supports F32 and Q4_0 expert tensors",
                ));
            }
        }
    }
    Ok(all)
}

fn f32_slice_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn unique_tmp(label: &str) -> PathBuf {
        let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "tensvode_moe_rewrite_{label}_{}_{}",
            std::process::id(),
            nonce
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn t_a2_06_pos() {
        let root = unique_tmp("a2_06_pos");
        let parent_dir = root.join("parent");
        let child_dir = root.join("child");

        let cfg = SyntheticQwen4Config::default(); // 2 shards, E=8, k=2, 2 main + 1 sparse MTP
        let shard_paths = build_synthetic_sharded_qwen4_gguf(&parent_dir, &cfg).unwrap();
        assert_eq!(shard_paths.len(), 2);

        // Snapshot exact original slabs for [0, 2, 4, 7] and removed [1, 3, 5, 6] + shared expert.
        let parent_reader = ShardedGgufReader::open(&parent_dir).unwrap();
        let keep = vec![0_usize, 2, 4, 7];
        let removed = vec![1_usize, 3, 5, 6];
        let mut expected_gate_l0 = Vec::new();
        let mut removed_gate_slabs = Vec::new();
        let loc_gate_l0 = parent_reader
            .tensor_info("blk.0.ffn_gate_exps.weight")
            .unwrap();
        for &e in &keep {
            let (slab_len, slab_off) = checked_expert_slab_span(
                &loc_gate_l0.dims,
                loc_gate_l0.ggml_type,
                loc_gate_l0.byte_len,
                8,
                e,
            )
            .unwrap();
            expected_gate_l0.extend_from_slice(
                &parent_reader
                    .read_tensor_subrange("blk.0.ffn_gate_exps.weight", slab_off, slab_len)
                    .unwrap(),
            );
        }
        for &e in &removed {
            let (slab_len, slab_off) = checked_expert_slab_span(
                &loc_gate_l0.dims,
                loc_gate_l0.ggml_type,
                loc_gate_l0.byte_len,
                8,
                e,
            )
            .unwrap();
            removed_gate_slabs.push(
                parent_reader
                    .read_tensor_subrange("blk.0.ffn_gate_exps.weight", slab_off, slab_len)
                    .unwrap(),
            );
        }
        let shared_orig = parent_reader
            .read_tensor_raw_bytes("blk.0.ffn_gate_shexp.weight")
            .unwrap();
        let mtp_eh_orig = parent_reader
            .read_tensor_raw_bytes("blk.2.nextn.eh_proj.weight")
            .unwrap();
        drop(parent_reader);

        let mut layer_specs = BTreeMap::new();
        for l in 0..3 {
            layer_specs.insert(
                l,
                LayerExpertRetainSpec {
                    layer: l,
                    new_to_old: keep.clone(),
                    protected: vec![2],
                },
            );
        }
        let mut plan = MoeRewritePlan::new(4, layer_specs);
        plan.mtp_layer = Some(2);
        plan.chunk_bytes = 512; // Small bounded chunks to verify multi-chunk streaming!

        let manifest = rewrite_gguf_moe_sharded(&shard_paths, &child_dir, &plan).unwrap();
        assert_eq!(manifest.orig_expert_count, 8);
        assert_eq!(manifest.new_expert_count, 4);
        assert_eq!(manifest.expert_used_count, 2);
        assert_eq!(manifest.shards.len(), 2);
        assert!(child_dir.join("rewrite_manifest.json").is_file());

        // Delete parent directory completely to prove standalone isolation!
        fs::remove_dir_all(&parent_dir).unwrap();
        assert!(!parent_dir.exists());

        // Reload rewritten GGUF via ShardedGgufReader.
        let child_reader = ShardedGgufReader::open(&child_dir).unwrap();
        assert_eq!(child_reader.shard_count(), 2);
        let hp = child_reader.extract_model_hyperparams().unwrap();
        assert_eq!(hp.expert_count, Some(4));
        assert_eq!(hp.expert_used_count, Some(2));
        assert_eq!(hp.context_length, 1_048_576);
        assert_eq!(hp.nextn_predict_layers, Some(1));

        // Verify exact tensor shapes & slab bytes for [0, 2, 4, 7].
        let child_gate_loc = child_reader
            .tensor_info("blk.0.ffn_gate_exps.weight")
            .unwrap();
        assert_eq!(child_gate_loc.dims, vec![64, 32, 4]);
        let child_gate_bytes = child_reader
            .read_tensor_raw_bytes("blk.0.ffn_gate_exps.weight")
            .unwrap();
        assert_eq!(child_gate_bytes, expected_gate_l0);
        // Zero reference to removed expert slabs [1, 3, 5, 6].
        for rem in &removed_gate_slabs {
            assert!(
                !child_gate_bytes
                    .windows(rem.len())
                    .any(|w| w == rem.as_slice()),
                "removed expert slab leaked into rewritten child GGUF"
            );
        }
        assert_eq!(
            child_reader
                .tensor_info("blk.2.ffn_down_exps.weight")
                .unwrap()
                .dims,
            vec![32, 64, 4]
        );
        assert_eq!(
            child_reader
                .read_tensor_raw_bytes("blk.0.ffn_gate_shexp.weight")
                .unwrap(),
            shared_orig
        );
        assert_eq!(
            child_reader
                .read_tensor_raw_bytes("blk.2.nextn.eh_proj.weight")
                .unwrap(),
            mtp_eh_orig
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn t_a2_06_neg() {
        let root = unique_tmp("a2_06_neg");
        let parent_dir = root.join("parent");
        let cfg = SyntheticQwen4Config::default();
        let shard_paths = build_synthetic_sharded_qwen4_gguf(&parent_dir, &cfg).unwrap();

        let mut layer_specs = BTreeMap::new();
        for l in 0..3 {
            layer_specs.insert(
                l,
                LayerExpertRetainSpec {
                    layer: l,
                    new_to_old: vec![0, 2, 4, 7],
                    protected: vec![2],
                },
            );
        }
        let plan = MoeRewritePlan::new(4, layer_specs);

        // 1. Missing shard (split.count == 2, only shard 0 supplied) fails cleanly with zero published files.
        let out_missing = root.join("out_missing");
        assert!(rewrite_gguf_moe_sharded(&shard_paths[..1], &out_missing, &plan).is_err());
        assert!(!out_missing.join("rewrite_manifest.json").exists());

        // 2. Truncated write fault during Pass 2 cleans up staging and publishes zero files.
        let out_trunc = root.join("out_trunc");
        assert!(
            rewrite_gguf_moe_sharded_internal(&shard_paths, &out_trunc, &plan, Some(1024)).is_err()
        );
        let published_count = fs::read_dir(&out_trunc).map(|rd| rd.count()).unwrap_or(0);
        assert_eq!(
            published_count, 0,
            "truncated write must publish zero files"
        );

        // 3. Truncated source shard (tensor payload exceeds file bounds) fails without publishing.
        let bad_dir = root.join("corrupt_src");
        fs::create_dir_all(&bad_dir).unwrap();
        let mut bad_bytes = fs::read(&shard_paths[0]).unwrap();
        // Truncate payload by 128 bytes so tensor bounds exceed file size.
        bad_bytes.truncate(bad_bytes.len().saturating_sub(128));
        let bad_p0 = bad_dir.join("model-00001-of-00002.gguf");
        let bad_p1 = bad_dir.join("model-00002-of-00002.gguf");
        fs::write(&bad_p0, &bad_bytes).unwrap();
        fs::copy(&shard_paths[1], &bad_p1).unwrap();
        let out_bad = root.join("out_bad");
        assert!(rewrite_gguf_moe_sharded(&[bad_p0, bad_p1], &out_bad, &plan).is_err());
        assert!(!out_bad.join("rewrite_manifest.json").exists());

        // 4. Corrupt misaligned rel_offset inside GGUF tensor directory fails without publishing.
        let misalign_dir = root.join("corrupt_offset");
        fs::create_dir_all(&misalign_dir).unwrap();
        let mut raw_s1 = fs::read(&shard_paths[1]).unwrap();
        // Find the first tensor name in shard 1 and corrupt its trailing u64 rel_offset to 7 (unaligned).
        let r1 = ShardedGgufReader::open(&shard_paths[1]).unwrap();
        let first_name = r1.tensor_names().next().unwrap().to_string();
        drop(r1);
        let needle = first_name.as_bytes();
        let pos = raw_s1
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap();
        let after_name = pos + needle.len();
        let ndims = u32::from_le_bytes([
            raw_s1[after_name],
            raw_s1[after_name + 1],
            raw_s1[after_name + 2],
            raw_s1[after_name + 3],
        ]) as usize;
        let rel_off_pos = after_name + 4 + ndims * 8 + 4;
        raw_s1[rel_off_pos..rel_off_pos + 8].copy_from_slice(&7_u64.to_le_bytes());
        let mis_p0 = misalign_dir.join("model-00001-of-00002.gguf");
        let mis_p1 = misalign_dir.join("model-00002-of-00002.gguf");
        fs::copy(&shard_paths[0], &mis_p0).unwrap();
        fs::write(&mis_p1, &raw_s1).unwrap();
        let out_mis = root.join("out_misalign");
        assert!(rewrite_gguf_moe_sharded(&[mis_p0, mis_p1], &out_mis, &plan).is_err());
        assert!(!out_mis.join("rewrite_manifest.json").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tv05_incomplete_or_invalid_surgery_plan_fails_with_zero_output_bytes() {
        let root = unique_tmp("tv05_strict_plan");
        let parent_dir = root.join("parent");
        let cfg = SyntheticQwen4Config::default(); // layers 0, 1 (main) + layer 2 (MTP)
        let shard_paths = build_synthetic_sharded_qwen4_gguf(&parent_dir, &cfg).unwrap();
        let valid_parent_digest = compute_parent_shards_digest_hex(&shard_paths).unwrap();

        let make_valid_specs = || {
            let mut specs = BTreeMap::new();
            for l in 0..3 {
                specs.insert(
                    l,
                    LayerExpertRetainSpec {
                        layer: l,
                        new_to_old: vec![0, 2, 4, 7],
                        protected: vec![2],
                    },
                );
            }
            specs
        };

        // 1. Missing main layer 1 in surgery map MUST fail BEFORE creating out_dir / writing bytes.
        let mut missing_l1 = make_valid_specs();
        missing_l1.remove(&1);
        let out_missing_l1 = root.join("out_missing_l1");
        assert!(
            rewrite_gguf_moe_sharded(
                &shard_paths,
                &out_missing_l1,
                &MoeRewritePlan::new(4, missing_l1)
            )
            .is_err()
        );
        assert!(
            !out_missing_l1.exists(),
            "missing layer 1 must fail before creating output directory or writing any bytes"
        );

        // 2. Duplicate expert ID in new_to_old -> rejected with zero bytes written.
        let mut dup_specs = make_valid_specs();
        dup_specs.get_mut(&0).unwrap().new_to_old = vec![0, 2, 2, 7];
        let out_dup = root.join("out_dup");
        assert!(
            rewrite_gguf_moe_sharded(&shard_paths, &out_dup, &MoeRewritePlan::new(4, dup_specs))
                .is_err()
        );
        assert!(!out_dup.exists());

        // 3. Out-of-range expert ID -> rejected with zero bytes written.
        let mut oor_specs = make_valid_specs();
        oor_specs.get_mut(&1).unwrap().new_to_old = vec![0, 2, 4, 99];
        let out_oor = root.join("out_oor");
        assert!(
            rewrite_gguf_moe_sharded(&shard_paths, &out_oor, &MoeRewritePlan::new(4, oor_specs))
                .is_err()
        );
        assert!(!out_oor.exists());

        // 4. Protected expert omitted from new_to_old -> rejected with zero bytes written.
        let mut bad_prot = make_valid_specs();
        bad_prot.get_mut(&0).unwrap().protected = vec![3];
        let out_prot = root.join("out_prot");
        assert!(
            rewrite_gguf_moe_sharded(&shard_paths, &out_prot, &MoeRewritePlan::new(4, bad_prot))
                .is_err()
        );
        assert!(!out_prot.exists());

        // 5. Wrong inverse old_to_new map -> rejected with zero bytes written.
        let mut bad_inv_maps = BTreeMap::new();
        for l in 0..3 {
            let mut inv = build_old_to_new_map(&[0, 2, 4, 7], 8).unwrap();
            if l == 1 {
                inv.insert(7, 0); // corrupt inverse bijection!
            }
            bad_inv_maps.insert(l, inv);
        }
        let plan_bad_inv =
            MoeRewritePlan::new(4, make_valid_specs()).with_old_to_new_maps(bad_inv_maps);
        let out_bad_inv = root.join("out_bad_inv");
        assert!(rewrite_gguf_moe_sharded(&shard_paths, &out_bad_inv, &plan_bad_inv).is_err());
        assert!(!out_bad_inv.exists());

        // 6. Wrong parent digest -> rejected with zero bytes written.
        let plan_bad_digest =
            MoeRewritePlan::new(4, make_valid_specs()).with_expected_parent_digest("0".repeat(64));
        let out_bad_digest = root.join("out_bad_digest");
        assert!(rewrite_gguf_moe_sharded(&shard_paths, &out_bad_digest, &plan_bad_digest).is_err());
        assert!(!out_bad_digest.exists());

        // 7. Valid digest + exact bijective old_to_new + full layer coverage succeeds.
        let mut good_inv_maps = BTreeMap::new();
        for l in 0..3 {
            good_inv_maps.insert(l, build_old_to_new_map(&[0, 2, 4, 7], 8).unwrap());
        }
        let good_plan = MoeRewritePlan::new(4, make_valid_specs())
            .with_expected_parent_digest(&valid_parent_digest)
            .with_old_to_new_maps(good_inv_maps);
        let out_good = root.join("out_good");
        let manifest = rewrite_gguf_moe_sharded(&shard_paths, &out_good, &good_plan).unwrap();
        assert_eq!(manifest.new_expert_count, 4);
        let r = ShardedGgufReader::open(&out_good).unwrap();
        for l in 0..3 {
            assert_eq!(
                r.tensor_info(&format!("blk.{l}.ffn_gate_exps.weight"))
                    .unwrap()
                    .dims
                    .last()
                    .copied(),
                Some(4)
            );
        }

        let _ = fs::remove_dir_all(&root);
    }
}
