//! Streaming 2-pass physical GGUF v3 sharded MoE rewriter (`A2.06`) and synthetic
//! multi-shard Qwen4-compatible GGUF v3 fixture generator.
//!
//! Pass 1 inspects source shard headers only (zero payload buffering), validates
//! block-aligned expert slab spans with checked arithmetic, builds updated GGUF v3
//! headers, shard splits, and aligned relative offsets.
//! Pass 2 streams surviving expert slabs and unchanged tensors in bounded chunks from
//! source shards into private staging files, fsyncs, validates by fresh `ShardedGgufReader`
//! open, and atomically publishes output shards + `rewrite_manifest.json`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use tensvode_core_error::{CoreError, CoreResult};

use crate::digest::{Sha256, sha256_file_hex, sha256_hex};
use crate::kquants::{ggml_tensor_byte_len, ggml_type_block_spec};

#[path = "moe_rewrite_fixtures.rs"]
mod moe_rewrite_fixtures;
#[path = "moe_rewrite_proj.rs"]
mod moe_rewrite_proj;

pub use moe_rewrite_fixtures::{SyntheticQwen4Config, build_synthetic_sharded_qwen4_gguf};
pub use moe_rewrite_proj::rewrite_gguf_moe_sharded;
#[cfg(test)]
use moe_rewrite_proj::rewrite_gguf_moe_sharded_internal;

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
            | "ffn_gate_exps.scale"
            | "ffn_up_exps.weight"
            | "ffn_up_exps.bias"
            | "ffn_up_exps.scale"
            | "ffn_down_exps.weight"
            | "ffn_down_exps.bias"
            | "ffn_down_exps.scale"
            | "ffn_gate_up_exps.weight"
            | "ffn_gate_up_exps.bias"
            | "ffn_gate_up_exps.scale"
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
    if dims.is_empty() || dims.last().copied() != Some(expert_count) || expert_count == 0 {
        return Err(CoreError::InvalidLayout(
            "MoE expert tensor last dimension mismatch with expert_count",
        ));
    }
    if expert_id >= expert_count {
        return Err(CoreError::Config("expert_id out of range for slab span"));
    }
    let (blk_elems, _blk_bytes) = ggml_type_block_spec(ggml_type)?;
    if dims.len() == 1 {
        if blk_elems != 1 {
            return Err(CoreError::InvalidLayout(
                "1D MoE expert tensor must use scalar element dtype",
            ));
        }
    } else if dims[0] % blk_elems != 0 {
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
    use std::sync::atomic::Ordering;

    use crate::sharded::ShardedGgufReader;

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
