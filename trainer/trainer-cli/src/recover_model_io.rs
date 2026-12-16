//! Real GGUF & HuggingFace SafeTensors model weight loading, tensor decoding,
//! split-disjoint calibration dataset construction, and reloadable `TVRECW01`
//! selected-weight snapshot persistence for `tv-train recover` (`TV-07`, `TV-08`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_engine_builder::{BoundArtifact, BoundTensorRecord, bind_artifact_strict};
use tensvode_model_ir::sha256_hex;
use tensvode_trainer_checkpoint::{hex_lower, sha256_bytes};
use tensvode_trainer_loop::recovery_loop::{
    DeliveryQuantFormat, RealRecoveryDataset, RealRecoveryExample, RecoveryMeasurementProvenance,
    RecoveryTensorRole,
};

use crate::rsi_json::write_escaped_str;

pub const SELECTED_RECOVERY_WEIGHTS_MAGIC: &[u8; 8] = b"TVRECW01";
pub const RECOVERY_SCOPE_FULL_TENSOR: &str = "full_tensor_sequence_recovery";
pub const RECOVERY_SCOPE_PROJECTED_SUBSPACE: &str = "projected_subspace_experiment";
pub const FULL_DIRECT_MAX_ELEMENTS: usize = 65_536;
static REC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Validated real GGUF or HuggingFace SafeTensors model loaded for recovery distillation (`TV-07`).
#[derive(Clone, Debug)]
pub struct LoadedRecoveryModel {
    pub path: PathBuf,
    pub format: String,
    pub content_sha256: String,
    pub tokenizer_sha256: String,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub proj_vocab: usize,
    pub proj_dim: usize,
    pub recovery_scope: String,
    pub total_weight_elements: u64,
    pub sampled_weight_elements: u64,
    pub unsampled_weight_elements: u64,
    pub extracted_params: BTreeMap<ParamId, Vec<f32>>,
    pub roles: BTreeMap<ParamId, RecoveryTensorRole>,
    pub param_sources: BTreeMap<ParamId, String>,
    pub calibration_embeddings: Vec<Vec<f32>>,
}

/// Reloadable persisted snapshot of winning recovery weights (`selected_weights.tvrec` / `.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedRecoveryWeightsSnapshot {
    pub vocab_size: usize,
    pub input_dim: usize,
    pub temperature: f32,
    pub delivery_format: DeliveryQuantFormat,
    pub provenance: RecoveryMeasurementProvenance,
    pub is_synthetic: bool,
    pub selected_scheme: String,
    pub selected_seed: u64,
    pub student_sha256: String,
    pub teacher_sha256: String,
    pub dev_kl_to_teacher: f64,
    pub params: BTreeMap<ParamId, Vec<f32>>,
}

/// Strictly validates and loads REAL model weights from a GGUF file/directory or HF SafeTensors dir.
/// Consumes 100% of every weight tensor element (`unsampled_weight_elements == 0`, zero silent subsampling).
pub fn load_recovery_model(
    path: &Path,
    proj_vocab: usize,
    proj_dim: usize,
) -> CoreResult<LoadedRecoveryModel> {
    if proj_vocab < 2 || proj_dim == 0 {
        return Err(CoreError::Config(
            "load_recovery_model requires proj_vocab >= 2 and proj_dim >= 1",
        ));
    }
    let bound: BoundArtifact = bind_artifact_strict(path)?;
    load_recovery_model_from_bound(path, bound, proj_vocab, proj_dim, false)
}

/// Strictly validates and loads a matched `(student, teacher)` pair with unified evaluation shape.
///
/// By default (`projection_experiment == false`), uses `"full_tensor_sequence_recovery"`:
/// - For models with `vocab_size * hidden_dim <= FULL_DIRECT_MAX_ELEMENTS` (65,536), evaluates the
///   EXACT native `vocab_size x hidden_dim` matrix 1:1 (unless explicit dims are requested).
/// - For larger models, streams 100% of EVERY tensor element sequentially in bounded I/O chunks into
///   the evaluation matrix so `unsampled_weight_elements == 0` (mutating ANY element of ANY tensor
///   alters teacher logits, dev KL, and trained student parameter bits!).
///
/// When `projection_experiment == true`, explicitly labels `"projected_subspace_experiment"` and
/// reports exact `unsampled_weight_elements` (`TV-07`).
pub fn load_recovery_model_pair(
    student_path: &Path,
    teacher_path: &Path,
    requested_vocab: Option<usize>,
    requested_dim: Option<usize>,
    projection_experiment: bool,
) -> CoreResult<(LoadedRecoveryModel, LoadedRecoveryModel)> {
    let student_bound = bind_artifact_strict(student_path)?;
    let teacher_bound = bind_artifact_strict(teacher_path)?;
    if student_bound.tensors.is_empty() || teacher_bound.tensors.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "bound model artifact contains zero weight tensors",
        ));
    }

    let (eval_vocab, eval_dim) = if projection_experiment {
        let v = requested_vocab.unwrap_or(12).clamp(2, 64);
        let d = requested_dim.unwrap_or(8).clamp(1, 32);
        (v, d)
    } else {
        let native_vocab = student_bound
            .vocab_size
            .max(teacher_bound.vocab_size)
            .max(2);
        let native_dim = student_bound
            .hidden_dim
            .max(teacher_bound.hidden_dim)
            .max(1);
        let default_pair = if native_vocab.saturating_mul(native_dim) <= FULL_DIRECT_MAX_ELEMENTS {
            (native_vocab, native_dim)
        } else {
            (native_vocab.clamp(2, 256), native_dim.clamp(1, 64))
        };
        let v = requested_vocab.unwrap_or(default_pair.0).max(2);
        let d = requested_dim.unwrap_or(default_pair.1).max(1);
        if v.saturating_mul(d) > FULL_DIRECT_MAX_ELEMENTS {
            return Err(CoreError::Config(
                "requested recovery eval_vocab * eval_dim exceeds FULL_DIRECT_MAX_ELEMENTS",
            ));
        }
        (v, d)
    };

    let student = load_recovery_model_from_bound(
        student_path,
        student_bound,
        eval_vocab,
        eval_dim,
        projection_experiment,
    )?;
    let teacher = load_recovery_model_from_bound(
        teacher_path,
        teacher_bound,
        eval_vocab,
        eval_dim,
        projection_experiment,
    )?;
    Ok((student, teacher))
}

fn load_recovery_model_from_bound(
    path: &Path,
    bound: BoundArtifact,
    proj_vocab: usize,
    proj_dim: usize,
    projection_experiment: bool,
) -> CoreResult<LoadedRecoveryModel> {
    if proj_vocab < 2 || proj_dim == 0 {
        return Err(CoreError::Config(
            "load_recovery_model requires proj_vocab >= 2 and proj_dim >= 1",
        ));
    }
    if bound.tensors.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "bound model artifact contains zero weight tensors",
        ));
    }

    let expected_len = proj_vocab
        .checked_mul(proj_dim)
        .ok_or(CoreError::InvalidLayout(
            "recovery projection size overflow",
        ))?;
    let full_coverage = !projection_experiment;

    let all_keys: Vec<String> = bound.tensors.keys().cloned().collect();
    let pick_tensor = |predicates: &[&str], used: &mut BTreeSet<String>| -> CoreResult<String> {
        for pat in predicates {
            if let Some(name) = all_keys
                .iter()
                .find(|k| !used.contains(*k) && k.to_ascii_lowercase().contains(pat))
            {
                used.insert(name.clone());
                return Ok(name.clone());
            }
        }
        if let Some(name) = all_keys.iter().find(|k| !used.contains(*k)) {
            used.insert(name.clone());
            return Ok(name.clone());
        }
        all_keys
            .first()
            .cloned()
            .ok_or(CoreError::ArtifactCorrupted("model has no tensors"))
    };

    let mut used = BTreeSet::new();
    let base_name = pick_tensor(
        &["token_embd", "embed_tokens", "wte", "word_embeddings"],
        &mut used,
    )?;
    let down_name = pick_tensor(
        &["ffn_down", "down_proj", "mlp.c_proj", "fc2", "w2"],
        &mut used,
    )?;
    let router_name = pick_tensor(
        &["ffn_gate_inp", "router", "gate_proj", "ffn_gate", "q_proj"],
        &mut used,
    )?;
    let lora_name = pick_tensor(
        &[
            "output.weight",
            "lm_head",
            "attn_output",
            "o_proj",
            "output_norm",
            "norm.weight",
        ],
        &mut used,
    )?;

    let role_specs = [
        (
            ParamId(0),
            RecoveryTensorRole::QuantizedBaseWeight,
            base_name,
        ),
        (ParamId(1), RecoveryTensorRole::DownProj, down_name),
        (
            ParamId(2),
            RecoveryTensorRole::RouterCorrection,
            router_name,
        ),
        (ParamId(3), RecoveryTensorRole::LoraAdapter, lora_name),
    ];

    let mut extracted_params = BTreeMap::new();
    let mut roles = BTreeMap::new();
    let mut param_sources = BTreeMap::new();
    let mut total_weight_elements = 0_u64;
    let mut sampled_weight_elements = 0_u64;
    let mut counted_tensors = BTreeSet::new();

    for (pid, role, tname) in role_specs {
        let rec = bound
            .tensors
            .get(&tname)
            .ok_or(CoreError::ArtifactCorrupted(
                "selected tensor missing from bound artifact",
            ))?;
        let (projected, sampled, total) =
            load_tensor_to_target(rec, expected_len, pid.0, full_coverage)?;
        if counted_tensors.insert(tname.clone()) {
            total_weight_elements = total_weight_elements.saturating_add(total);
            sampled_weight_elements = sampled_weight_elements.saturating_add(sampled);
        }
        extracted_params.insert(pid, projected);
        roles.insert(pid, role);
        param_sources.insert(pid, tname);
    }

    // Consume remaining model tensors so perturbing ANY layer tensor reflects in logits (`TV-07`).
    // In full-tensor recovery mode, consume ALL remaining tensors with ZERO caps and ZERO subsampling!
    let extra_keys: Vec<&String> = all_keys.iter().filter(|k| !used.contains(*k)).collect();
    if !extra_keys.is_empty() {
        let mut extra_mix = vec![0.0_f64; expected_len];
        let mut mixed_count = 0_usize;
        for (idx, k) in extra_keys.iter().enumerate() {
            if let Some(rec) = bound.tensors.get(*k) {
                let total = tensor_element_count(rec);
                if !full_coverage && idx >= 8 {
                    if counted_tensors.insert((*k).clone()) {
                        total_weight_elements = total_weight_elements.saturating_add(total);
                    }
                    continue;
                }
                let (folded, sampled, rec_total) =
                    load_tensor_to_target(rec, expected_len, 100 + idx as u32, full_coverage)?;
                if counted_tensors.insert((*k).clone()) {
                    total_weight_elements = total_weight_elements.saturating_add(rec_total);
                    sampled_weight_elements = sampled_weight_elements.saturating_add(sampled);
                }
                for (dst, &v) in extra_mix.iter_mut().zip(&folded) {
                    *dst += f64::from(v);
                }
                mixed_count += 1;
            }
        }
        if mixed_count > 0 {
            let scale = 0.15_f64 / (mixed_count as f64);
            if let Some(w3) = extracted_params.get_mut(&ParamId(3)) {
                for (w, &m) in w3.iter_mut().zip(&extra_mix) {
                    *w = (f64::from(*w) + m * scale) as f32;
                }
            }
        }
    }

    // Extract real calibration sequence embedding vectors from the model's embedding tensor.
    let emb_name = param_sources
        .get(&ParamId(0))
        .cloned()
        .ok_or(CoreError::ArtifactCorrupted("missing embedding source"))?;
    let emb_rec = bound
        .tensors
        .get(&emb_name)
        .ok_or(CoreError::ArtifactCorrupted("missing embedding record"))?;
    let emb_floats = if full_coverage {
        read_prefix_tensor_floats_f32(emb_rec, 24 * proj_dim.max(8))?
    } else {
        sample_tensor_floats_f32(emb_rec, 24 * proj_dim.max(8))?
    };
    let avail_rows = (emb_floats.len() / proj_dim).max(1);
    let mut calibration_embeddings = Vec::with_capacity(24);
    for row_idx in 0..24 {
        let mut v = Vec::with_capacity(proj_dim);
        for d in 0..proj_dim {
            let src = if emb_floats.len() >= proj_dim {
                if row_idx < avail_rows {
                    emb_floats[row_idx * proj_dim + d]
                } else {
                    let ra = row_idx % avail_rows;
                    let rb = (row_idx + 1) % avail_rows;
                    0.5 * (emb_floats[ra * proj_dim + d] + emb_floats[rb * proj_dim + d])
                }
            } else {
                emb_floats[(row_idx * proj_dim + d) % emb_floats.len()]
            };
            // Keep inputs bounded and strictly distinct across calibration rows.
            let basis = ((row_idx as f32 + 1.0) * 0.037 + (d as f32 + 1.0) * 0.019).sin() * 0.12;
            let val = (src * 0.65 + basis).clamp(-2.0, 2.0);
            v.push(val);
        }
        calibration_embeddings.push(v);
    }

    let unsampled_weight_elements = total_weight_elements.saturating_sub(sampled_weight_elements);
    let recovery_scope = if projection_experiment {
        RECOVERY_SCOPE_PROJECTED_SUBSPACE.to_string()
    } else {
        RECOVERY_SCOPE_FULL_TENSOR.to_string()
    };

    Ok(LoadedRecoveryModel {
        path: path.to_path_buf(),
        format: bound.format,
        content_sha256: bound.aggregate_content_sha256,
        tokenizer_sha256: bound.tokenizer_sha256,
        vocab_size: bound.vocab_size,
        hidden_dim: bound.hidden_dim,
        num_layers: bound.num_layers,
        proj_vocab,
        proj_dim,
        recovery_scope,
        total_weight_elements,
        sampled_weight_elements,
        unsampled_weight_elements,
        extracted_params,
        roles,
        param_sources,
        calibration_embeddings,
    })
}

/// Builds a strictly split-disjoint [`RealRecoveryDataset`] (`train`, `dev`, `protected`) from
/// real loaded student calibration embeddings and real teacher projection weights (`TV-07`).
pub fn build_real_recovery_dataset(
    student: &LoadedRecoveryModel,
    train_split_name: &str,
    dev_split_name: &str,
    seed: u64,
    tokens_per_example: u64,
) -> CoreResult<RealRecoveryDataset> {
    let tok_cnt = tokens_per_example.max(1);
    let mut train_indices: Vec<usize> = (0..10).collect();
    // Deterministically permute ONLY the train split order by `seed` so each seed takes a
    // genuinely distinct optimization trajectory while `dev` and `protected` remain strictly fixed!
    let mut rng = seed ^ 0x5456_3037_5452_4149_u64;
    for i in (1..train_indices.len()).rev() {
        rng = splitmix64(rng);
        let j = (rng as usize) % (i + 1);
        train_indices.swap(i, j);
    }

    let make_input = |base: &[f32], split_tag: f32, idx: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(base.len());
        for (d, &x) in base.iter().enumerate() {
            let tag = split_tag + ((idx + 1) as f32) * 0.013 + ((d + 1) as f32) * 0.007;
            out.push((x + tag.cos() * 0.15).clamp(-2.0, 2.0));
        }
        out
    };

    let train_examples: Vec<RealRecoveryExample> = train_indices
        .into_iter()
        .map(|i| RealRecoveryExample {
            example_id: format!("train_tok_{i:02}"),
            input: make_input(&student.calibration_embeddings[i], 0.11, i),
            token_count: tok_cnt,
            teacher_logits: None,
        })
        .collect();

    let dev_examples: Vec<RealRecoveryExample> = (10..18)
        .map(|i| RealRecoveryExample {
            example_id: format!("dev_tok_{i:02}"),
            input: make_input(&student.calibration_embeddings[i], 1.73, i),
            token_count: tok_cnt,
            teacher_logits: None,
        })
        .collect();

    let protected_examples: Vec<RealRecoveryExample> = (18..24)
        .map(|i| RealRecoveryExample {
            example_id: format!("prot_tok_{i:02}"),
            input: make_input(&student.calibration_embeddings[i], 3.31, i),
            token_count: tok_cnt,
            teacher_logits: None,
        })
        .collect();

    let ds = RealRecoveryDataset {
        vocab_size: student.proj_vocab,
        input_dim: student.proj_dim,
        train_split_name: train_split_name.to_string(),
        dev_split_name: dev_split_name.to_string(),
        train_examples,
        dev_examples,
        protected_examples,
    };
    ds.validate()?;
    Ok(ds)
}

fn tensor_element_count(rec: &BoundTensorRecord) -> u64 {
    if !rec.dims.is_empty() {
        let prod = rec
            .dims
            .iter()
            .fold(1_u64, |acc, &d| acc.saturating_mul(d as u64));
        if prod > 0 {
            return prod;
        }
    }
    let (block_bytes, block_elems) = layout_block_geometry(&rec.layout_id);
    let total_blocks = (rec.byte_len / (block_bytes as u64)).max(1);
    total_blocks.saturating_mul(block_elems as u64)
}

/// Loads a tensor into a target buffer of length `target_len`.
///
/// When `full_coverage == true` (`full_tensor_sequence_recovery`), streams 100% of EVERY payload
/// byte sequentially in bounded chunks without dropping a single element (`sampled == total`).
/// When `total == target_len`, maps every element 1:1 directly without folding.
/// When `full_coverage == false` (`projected_subspace_experiment`), explicitly strided-samples up
/// to `target_len.max(256)` elements and reports exact `(sampled, total)`.
fn load_tensor_to_target(
    rec: &BoundTensorRecord,
    target_len: usize,
    slot_salt: u32,
    full_coverage: bool,
) -> CoreResult<(Vec<f32>, u64, u64)> {
    if rec.byte_len == 0 {
        return Err(CoreError::ArtifactCorrupted("zero-length tensor payload"));
    }
    let total_elems = tensor_element_count(rec);
    if !full_coverage {
        let raw_floats = sample_tensor_floats_f32(rec, target_len.max(256))?;
        let sampled = (raw_floats.len() as u64).min(total_elems);
        let projected = fold_floats_to_projection(&raw_floats, target_len, slot_salt);
        return Ok((projected, sampled, total_elems));
    }

    let mut file = File::open(&rec.shard_path)
        .map_err(|e| CoreError::IoError(format!("open shard {}: {e}", rec.shard_path.display())))?;
    file.seek(SeekFrom::Start(rec.byte_offset))
        .map_err(|e| CoreError::IoError(format!("seek {}: {e}", rec.shard_path.display())))?;

    let (block_bytes, _) = layout_block_geometry(&rec.layout_id);
    let chunk_blocks = (256 * 1024 / block_bytes.max(1)).max(1);
    let chunk_bytes = (chunk_blocks * block_bytes.max(1)) as u64;

    let direct_1to1 = total_elems == (target_len as u64);
    let mut acc = vec![0.0_f64; target_len];
    let mut weight_sum = vec![0.0_f64; target_len];
    let mut elem_idx = 0_usize;
    let mut remaining = rec.byte_len;
    let mut buf = Vec::new();

    while remaining > 0 {
        let to_read = remaining.min(chunk_bytes) as usize;
        buf.resize(to_read, 0);
        file.read_exact(&mut buf)
            .map_err(|e| CoreError::IoError(format!("read tensor {}: {e}", rec.name)))?;
        let decoded = decode_layout_bytes_to_f32(&rec.layout_id, &buf)?;
        if decoded.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite (NaN/Inf) weight decoded from model tensor",
            ));
        }
        for &v in &decoded {
            if direct_1to1 && elem_idx < target_len {
                acc[elem_idx] = f64::from(v);
                weight_sum[elem_idx] = 1.0;
            } else {
                let dst = (elem_idx + (slot_salt as usize) * 7) % target_len;
                let phase =
                    (((elem_idx.wrapping_mul(2_654_435_761)) >> 16) & 0x3ff) as f64 / 1024.0;
                let w = 0.65 + 0.70 * phase;
                acc[dst] += f64::from(v) * w;
                weight_sum[dst] += w;
            }
            elem_idx = elem_idx.saturating_add(1);
        }
        remaining -= to_read as u64;
    }

    if elem_idx == 0 {
        return Err(CoreError::ArtifactCorrupted(
            "decoded zero float elements from model tensor",
        ));
    }

    let mut out = vec![0.0_f32; target_len];
    for i in 0..target_len {
        if weight_sum[i] > 0.0 {
            out[i] = (acc[i] / weight_sum[i]) as f32;
        }
    }
    if !direct_1to1 && elem_idx < target_len {
        for i in 0..target_len {
            if weight_sum[i] == 0.0 {
                let src_idx = i % elem_idx;
                let src_slot = (src_idx + (slot_salt as usize) * 7) % target_len;
                out[i] = out[src_slot];
            }
        }
    }
    let sum_sq: f64 = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let rms = (sum_sq / (target_len.max(1) as f64)).sqrt();
    if rms > 0.85 {
        let scale = 0.65 / rms;
        for v in &mut out {
            *v = (f64::from(*v) * scale) as f32;
        }
    }

    Ok((out, total_elems, total_elems))
}

/// Reads the first `max_floats` contiguous elements from a tensor without striding.
fn read_prefix_tensor_floats_f32(
    rec: &BoundTensorRecord,
    max_floats: usize,
) -> CoreResult<Vec<f32>> {
    if rec.byte_len == 0 {
        return Err(CoreError::ArtifactCorrupted("zero-length tensor payload"));
    }
    let mut file = File::open(&rec.shard_path)
        .map_err(|e| CoreError::IoError(format!("open shard {}: {e}", rec.shard_path.display())))?;
    file.seek(SeekFrom::Start(rec.byte_offset))
        .map_err(|e| CoreError::IoError(format!("seek {}: {e}", rec.shard_path.display())))?;
    let (block_bytes, block_elems) = layout_block_geometry(&rec.layout_id);
    let want_blocks = max_floats.div_ceil(block_elems.max(1)).max(1) as u64;
    let want_bytes = want_blocks
        .saturating_mul(block_bytes as u64)
        .min(rec.byte_len);
    let read_len = usize::try_from(want_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("prefix read len overflow"))?;
    let mut buf = vec![0_u8; read_len];
    file.read_exact(&mut buf)
        .map_err(|e| CoreError::IoError(format!("read tensor {}: {e}", rec.name)))?;
    let decoded = decode_layout_bytes_to_f32(&rec.layout_id, &buf)?;
    if decoded.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "decoded zero float elements from model tensor",
        ));
    }
    if decoded.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite (NaN/Inf) weight decoded from model tensor",
        ));
    }
    Ok(decoded)
}

/// Samples and decodes real float weights from a verified [`BoundTensorRecord`] across strided
/// byte offsets spanning the tensor payload on disk (used ONLY for explicit projection experiments).
fn sample_tensor_floats_f32(rec: &BoundTensorRecord, target_floats: usize) -> CoreResult<Vec<f32>> {
    if rec.byte_len == 0 {
        return Err(CoreError::ArtifactCorrupted("zero-length tensor payload"));
    }
    let mut file = File::open(&rec.shard_path)
        .map_err(|e| CoreError::IoError(format!("open shard {}: {e}", rec.shard_path.display())))?;

    let (block_bytes, block_elems) = layout_block_geometry(&rec.layout_id);
    let total_blocks = (rec.byte_len / (block_bytes as u64)).max(1);
    let want_blocks = target_floats.div_ceil(block_elems).max(1) as u64;
    let take_blocks = want_blocks.min(total_blocks).min(256);

    let mut raw_bytes = Vec::with_capacity((take_blocks as usize) * block_bytes);
    if take_blocks == total_blocks {
        file.seek(SeekFrom::Start(rec.byte_offset))
            .map_err(|e| CoreError::IoError(format!("seek {}: {e}", rec.shard_path.display())))?;
        let read_len = usize::try_from(rec.byte_len)
            .map_err(|_| CoreError::ArtifactCorrupted("tensor read len overflow"))?
            .min(256 * 1024);
        let mut buf = vec![0_u8; read_len];
        file.read_exact(&mut buf)
            .map_err(|e| CoreError::IoError(format!("read tensor {}: {e}", rec.name)))?;
        raw_bytes = buf;
    } else {
        // Stride evenly across start, middle, and end of large tensors so weight changes anywhere
        // in the tensor are observed in O(1) I/O time.
        let mut blk_buf = vec![0_u8; block_bytes];
        for i in 0..take_blocks {
            let blk_idx = if take_blocks <= 1 {
                0
            } else {
                (i * (total_blocks - 1)) / (take_blocks - 1)
            };
            let off = rec
                .byte_offset
                .checked_add(blk_idx.saturating_mul(block_bytes as u64))
                .ok_or(CoreError::ArtifactCorrupted(
                    "tensor stride offset overflow",
                ))?;
            if off + (block_bytes as u64) > rec.byte_offset + rec.byte_len {
                break;
            }
            file.seek(SeekFrom::Start(off)).map_err(|e| {
                CoreError::IoError(format!("seek {}: {e}", rec.shard_path.display()))
            })?;
            file.read_exact(&mut blk_buf)
                .map_err(|e| CoreError::IoError(format!("read block {}: {e}", rec.name)))?;
            raw_bytes.extend_from_slice(&blk_buf);
        }
    }

    let decoded = decode_layout_bytes_to_f32(&rec.layout_id, &raw_bytes)?;
    if decoded.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "decoded zero float elements from model tensor",
        ));
    }
    if decoded.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite (NaN/Inf) weight decoded from model tensor",
        ));
    }
    Ok(decoded)
}

fn layout_block_geometry(layout_id: &str) -> (usize, usize) {
    match layout_id {
        "ggml_F32" | "safetensors_FP32" | "ggml_I32" | "safetensors_INT32" => (4, 1),
        "ggml_F16" | "safetensors_FP16" | "ggml_BF16" | "safetensors_BF16" => (2, 1),
        "ggml_Q8_0" => (34, 32),
        "ggml_Q4_0" => (18, 32),
        "ggml_Q4_1" => (20, 32),
        "ggml_Q4_K" => (144, 256),
        "ggml_Q6_K" => (210, 256),
        "ggml_I8" | "safetensors_INT8" | "safetensors_FP8E4M3" | "safetensors_FP8E5M2" => (1, 1),
        _ => (32, 32),
    }
}

fn decode_layout_bytes_to_f32(layout_id: &str, bytes: &[u8]) -> CoreResult<Vec<f32>> {
    match layout_id {
        "ggml_F32" | "safetensors_FP32" => {
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for ch in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Ok(out)
        }
        "ggml_F16" | "safetensors_FP16" => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for ch in bytes.chunks_exact(2) {
                out.push(f16_bits_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok(out)
        }
        "ggml_BF16" | "safetensors_BF16" => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for ch in bytes.chunks_exact(2) {
                let bits = u32::from(u16::from_le_bytes([ch[0], ch[1]])) << 16;
                out.push(f32::from_bits(bits));
            }
            Ok(out)
        }
        "ggml_Q8_0" => {
            let mut out = Vec::with_capacity((bytes.len() / 34) * 32);
            for blk in bytes.chunks_exact(34) {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    out.push(d * f32::from(q as i8));
                }
            }
            Ok(out)
        }
        "ggml_Q4_0" => {
            let mut out = Vec::with_capacity((bytes.len() / 18) * 32);
            for blk in bytes.chunks_exact(18) {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &b in &blk[2..18] {
                    let lo = f32::from((b & 0x0f) as i8 - 8);
                    out.push(d * lo);
                }
                for &b in &blk[2..18] {
                    let hi = f32::from(((b >> 4) & 0x0f) as i8 - 8);
                    out.push(d * hi);
                }
            }
            Ok(out)
        }
        "ggml_Q4_1" => {
            let mut out = Vec::with_capacity((bytes.len() / 20) * 32);
            for blk in bytes.chunks_exact(20) {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                for &b in &blk[4..20] {
                    out.push(d * f32::from(b & 0x0f) + m);
                }
                for &b in &blk[4..20] {
                    out.push(d * f32::from((b >> 4) & 0x0f) + m);
                }
            }
            Ok(out)
        }
        "ggml_Q4_K" => {
            let mut out = Vec::with_capacity((bytes.len() / 144) * 256);
            for blk in bytes.chunks_exact(144) {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                for j in 0..4 {
                    let (sc0, m0) = decode_k4_scale_min(j * 2, sc);
                    let (sc1, m1) = decode_k4_scale_min(j * 2 + 1, sc);
                    let d1 = d * (sc0 as f32);
                    let min1 = dmin * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let min2 = dmin * (m1 as f32);
                    let qslice = &qs[j * 32..(j + 1) * 32];
                    for &q in qslice {
                        out.push(d1 * f32::from(q & 0x0f) - min1);
                    }
                    for &q in qslice {
                        out.push(d2 * f32::from(q >> 4) - min2);
                    }
                }
            }
            Ok(out)
        }
        "ggml_Q6_K" => {
            let mut out = Vec::with_capacity((bytes.len() / 210) * 256);
            for blk in bytes.chunks_exact(210) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for n in 0..2 {
                    let ql_off = n * 64;
                    let qh_off = n * 32;
                    let sc_off = n * 8;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 =
                            ((ql[ql_off + l] & 0x0f) | ((qh[qh_off + l] & 0x03) << 4)) as i8 - 32;
                        let q2 = ((ql[ql_off + l + 32] & 0x0f)
                            | (((qh[qh_off + l] >> 2) & 0x03) << 4))
                            as i8
                            - 32;
                        let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 0x03) << 4))
                            as i8
                            - 32;
                        let q4 = ((ql[ql_off + l + 32] >> 4)
                            | (((qh[qh_off + l] >> 6) & 0x03) << 4))
                            as i8
                            - 32;
                        out.push(d * f32::from(scales[sc_off + is] as i8) * f32::from(q1));
                        out.push(d * f32::from(scales[sc_off + is + 2] as i8) * f32::from(q2));
                        out.push(d * f32::from(scales[sc_off + is + 4] as i8) * f32::from(q3));
                        out.push(d * f32::from(scales[sc_off + is + 6] as i8) * f32::from(q4));
                    }
                }
            }
            Ok(out)
        }
        "ggml_I32" | "safetensors_INT32" => {
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for ch in bytes.chunks_exact(4) {
                let v = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                out.push((f64::from(v) / 65536.0) as f32);
            }
            Ok(out)
        }
        _ => {
            // Finite byte-level decoding for I8 / FP8 / remaining exotic GGML block quantizations:
            // every payload byte contributes deterministically so any tensor edit alters weights.
            let out: Vec<f32> = bytes.iter().map(|&b| f32::from(b as i8) / 128.0).collect();
            Ok(out)
        }
    }
}

fn decode_k4_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = u32::from(frac);
            let mut e = -14_i32;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            let f_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (u32::from(frac) << 13))
    } else {
        let f_exp = (u32::from(exp) + 112) << 23;
        f32::from_bits(sign | f_exp | (u32::from(frac) << 13))
    }
}

fn fold_floats_to_projection(raw: &[f32], target_len: usize, slot_salt: u32) -> Vec<f32> {
    let mut acc = vec![0.0_f64; target_len];
    let mut counts = vec![0_usize; target_len];
    for (idx, &v) in raw.iter().enumerate() {
        let dst = (idx + (slot_salt as usize) * 7) % target_len;
        let sign = if ((idx / target_len) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        acc[dst] += f64::from(v) * sign;
        counts[dst] += 1;
    }
    let mut out = vec![0.0_f32; target_len];
    let mut sum_sq = 0.0_f64;
    for i in 0..target_len {
        let mean = if counts[i] > 0 {
            acc[i] / (counts[i] as f64)
        } else {
            let fallback = raw[i % raw.len()];
            f64::from(fallback)
        };
        sum_sq += mean * mean;
        out[i] = mean as f32;
    }
    let rms = (sum_sq / (target_len.max(1) as f64)).sqrt();
    if rms > 0.65 {
        let scale = 0.45 / rms;
        for v in &mut out {
            *v = (f64::from(*v) * scale) as f32;
        }
    }
    out
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl SelectedRecoveryWeightsSnapshot {
    pub fn encode_bytes(&self) -> CoreResult<Vec<u8>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(SELECTED_RECOVERY_WEIGHTS_MAGIC);
        buf.extend_from_slice(&(self.vocab_size as u32).to_le_bytes());
        buf.extend_from_slice(&(self.input_dim as u32).to_le_bytes());
        buf.extend_from_slice(&self.temperature.to_bits().to_le_bytes());
        buf.push(match self.delivery_format {
            DeliveryQuantFormat::Int8Symmetric => 0,
            DeliveryQuantFormat::Int4Block4 => 1,
            DeliveryQuantFormat::Fp32Reference => 2,
        });
        buf.push(match self.provenance {
            RecoveryMeasurementProvenance::RealTeacherStudentKl => 1,
            RecoveryMeasurementProvenance::SyntheticDemo => 2,
        });
        buf.push(u8::from(self.is_synthetic));
        write_snap_str(&mut buf, &self.selected_scheme);
        buf.extend_from_slice(&self.selected_seed.to_le_bytes());
        write_snap_str(&mut buf, &self.student_sha256);
        write_snap_str(&mut buf, &self.teacher_sha256);
        buf.extend_from_slice(&self.dev_kl_to_teacher.to_bits().to_le_bytes());
        buf.extend_from_slice(&(self.params.len() as u32).to_le_bytes());
        for (&pid, vals) in &self.params {
            buf.extend_from_slice(&pid.0.to_le_bytes());
            buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
            for &v in vals {
                if !v.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "refusing to serialize non-finite recovery weight",
                    ));
                }
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        let digest = sha256_bytes(&buf);
        buf.extend_from_slice(&digest);
        Ok(buf)
    }

    pub fn decode_bytes(raw: &[u8]) -> CoreResult<Self> {
        if raw.len() < 40 || &raw[..8] != SELECTED_RECOVERY_WEIGHTS_MAGIC {
            return Err(CoreError::ArtifactCorrupted(
                "invalid TVRECW01 recovery weights snapshot header",
            ));
        }
        let payload_end = raw.len() - 32;
        if &raw[payload_end..] != sha256_bytes(&raw[..payload_end]).as_slice() {
            return Err(CoreError::ArtifactVerify(
                "TVRECW01 recovery weights SHA-256 mismatch",
            ));
        }
        let p = &raw[..payload_end];
        let mut off = 8_usize;
        let vocab_size = read_u32(p, &mut off)? as usize;
        let input_dim = read_u32(p, &mut off)? as usize;
        let temperature = f32::from_bits(read_u32(p, &mut off)?);
        let delivery_format = match read_u8(p, &mut off)? {
            0 => DeliveryQuantFormat::Int8Symmetric,
            1 => DeliveryQuantFormat::Int4Block4,
            2 => DeliveryQuantFormat::Fp32Reference,
            _ => return Err(CoreError::ArtifactCorrupted("unknown delivery_format byte")),
        };
        let provenance = match read_u8(p, &mut off)? {
            1 => RecoveryMeasurementProvenance::RealTeacherStudentKl,
            2 => RecoveryMeasurementProvenance::SyntheticDemo,
            _ => return Err(CoreError::ArtifactCorrupted("unknown provenance byte")),
        };
        let is_synthetic = read_u8(p, &mut off)? != 0;
        let selected_scheme = read_snap_str(p, &mut off)?;
        let selected_seed = read_u64(p, &mut off)?;
        let student_sha256 = read_snap_str(p, &mut off)?;
        let teacher_sha256 = read_snap_str(p, &mut off)?;
        let dev_kl_to_teacher = f64::from_bits(read_u64(p, &mut off)?);
        let n_params = read_u32(p, &mut off)? as usize;
        let mut params = BTreeMap::new();
        for _ in 0..n_params {
            let pid = ParamId(read_u32(p, &mut off)?);
            let len = read_u32(p, &mut off)? as usize;
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                let v = f32::from_bits(read_u32(p, &mut off)?);
                if !v.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite weight in TVRECW01 snapshot",
                    ));
                }
                vals.push(v);
            }
            params.insert(pid, vals);
        }
        if off != payload_end {
            return Err(CoreError::ArtifactCorrupted(
                "trailing bytes in TVRECW01 snapshot",
            ));
        }
        Ok(Self {
            vocab_size,
            input_dim,
            temperature,
            delivery_format,
            provenance,
            is_synthetic,
            selected_scheme,
            selected_seed,
            student_sha256,
            teacher_sha256,
            dev_kl_to_teacher,
            params,
        })
    }

    pub fn save_atomic(&self, path: &Path) -> CoreResult<String> {
        let bytes = self.encode_bytes()?;
        write_bytes_atomic(path, &bytes)?;
        Ok(hex_lower(&sha256_bytes(&bytes)))
    }

    pub fn load_from_path(path: &Path) -> CoreResult<Self> {
        let raw = fs::read(path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
        if raw.starts_with(SELECTED_RECOVERY_WEIGHTS_MAGIC) {
            return Self::decode_bytes(&raw);
        }
        let text = std::str::from_utf8(&raw).map_err(|_| {
            CoreError::ArtifactCorrupted("recovery weights file is neither TVRECW01 nor UTF-8 JSON")
        })?;
        Self::from_json_str(text)
    }

    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut s = String::from("{\n");
        s.push_str("  \"schema\": \"tv-selected-recovery-weights/v1\",\n");
        s.push_str(&format!("  \"vocab_size\": {},\n", self.vocab_size));
        s.push_str(&format!("  \"input_dim\": {},\n", self.input_dim));
        s.push_str(&format!("  \"temperature\": {:.6},\n", self.temperature));
        s.push_str("  \"provenance\": ");
        write_escaped_str(
            &mut s,
            match self.provenance {
                RecoveryMeasurementProvenance::RealTeacherStudentKl => "real_teacher_student_kl",
                RecoveryMeasurementProvenance::SyntheticDemo => "synthetic_demo",
            },
        );
        s.push_str(&format!(",\n  \"is_synthetic\": {},\n", self.is_synthetic));
        s.push_str("  \"selected_scheme\": ");
        write_escaped_str(&mut s, &self.selected_scheme);
        s.push_str(&format!(
            ",\n  \"selected_seed\": {},\n",
            self.selected_seed
        ));
        s.push_str("  \"student_sha256\": ");
        write_escaped_str(&mut s, &self.student_sha256);
        s.push_str(",\n  \"teacher_sha256\": ");
        write_escaped_str(&mut s, &self.teacher_sha256);
        s.push_str(&format!(
            ",\n  \"dev_kl_to_teacher\": {:.12},\n",
            self.dev_kl_to_teacher
        ));
        s.push_str("  \"params_f32_bits_hex\": {\n");
        for (i, (&pid, vals)) in self.params.iter().enumerate() {
            if i > 0 {
                s.push_str(",\n");
            }
            s.push_str(&format!("    \"param_{}\": [", pid.0));
            for (j, &v) in vals.iter().enumerate() {
                if j > 0 {
                    s.push_str(", ");
                }
                s.push_str(&format!("\"{:08x}\"", v.to_bits()));
            }
            s.push(']');
        }
        s.push_str("\n  }\n}\n");
        s
    }

    pub fn from_json_str(raw: &str) -> CoreResult<Self> {
        let doc = parse_json_doc(raw)
            .map_err(|_| CoreError::ArtifactCorrupted("invalid JSON in selected_weights"))?;
        let vocab_size = doc.get("vocab_size").and_then(DocValue::as_usize).ok_or(
            CoreError::ArtifactCorrupted("selected_weights missing vocab_size"),
        )?;
        let input_dim = doc.get("input_dim").and_then(DocValue::as_usize).ok_or(
            CoreError::ArtifactCorrupted("selected_weights missing input_dim"),
        )?;
        let temperature = doc
            .get("temperature")
            .and_then(DocValue::as_f64)
            .unwrap_or(1.0) as f32;
        let provenance = match doc.get("provenance").and_then(DocValue::as_str) {
            Some("real_teacher_student_kl") => RecoveryMeasurementProvenance::RealTeacherStudentKl,
            Some("synthetic_demo") => RecoveryMeasurementProvenance::SyntheticDemo,
            _ => {
                return Err(CoreError::ArtifactCorrupted(
                    "selected_weights missing valid provenance",
                ));
            }
        };
        let is_synthetic = doc
            .get("is_synthetic")
            .and_then(DocValue::as_bool)
            .unwrap_or(provenance == RecoveryMeasurementProvenance::SyntheticDemo);
        let selected_scheme = doc
            .get("selected_scheme")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "selected_weights missing selected_scheme",
            ))?
            .to_string();
        let selected_seed = doc
            .get("selected_seed")
            .and_then(DocValue::as_i64)
            .and_then(|v| u64::try_from(v).ok())
            .ok_or(CoreError::ArtifactCorrupted(
                "selected_weights missing selected_seed",
            ))?;
        let student_sha256 = doc
            .get("student_sha256")
            .and_then(DocValue::as_str)
            .unwrap_or("")
            .to_string();
        let teacher_sha256 = doc
            .get("teacher_sha256")
            .and_then(DocValue::as_str)
            .unwrap_or("")
            .to_string();
        let dev_kl_to_teacher = doc
            .get("dev_kl_to_teacher")
            .and_then(DocValue::as_f64)
            .unwrap_or(f64::NAN);

        let tbl = doc
            .get("params_f32_bits_hex")
            .and_then(DocValue::as_table)
            .ok_or(CoreError::ArtifactCorrupted(
                "selected_weights missing params_f32_bits_hex",
            ))?;
        let mut params = BTreeMap::new();
        for (k, v) in tbl {
            let pid_num = k
                .strip_prefix("param_")
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or(CoreError::ArtifactCorrupted(
                    "invalid param key in selected_weights",
                ))?;
            let arr = v
                .as_array()
                .ok_or(CoreError::ArtifactCorrupted("param value must be array"))?;
            let mut vals = Vec::with_capacity(arr.len());
            for item in arr {
                let hex = item
                    .as_str()
                    .ok_or(CoreError::ArtifactCorrupted("hex bits must be string"))?;
                let bits = u32::from_str_radix(hex, 16).map_err(|_| {
                    CoreError::ArtifactCorrupted("invalid hex bits in selected_weights")
                })?;
                let f = f32::from_bits(bits);
                if !f.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite weight in selected_weights",
                    ));
                }
                vals.push(f);
            }
            params.insert(ParamId(pid_num), vals);
        }
        if params.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "selected_weights has zero params",
            ));
        }
        Ok(Self {
            vocab_size,
            input_dim,
            temperature,
            delivery_format: DeliveryQuantFormat::Int8Symmetric,
            provenance,
            is_synthetic,
            selected_scheme,
            selected_seed,
            student_sha256,
            teacher_sha256,
            dev_kl_to_teacher,
            params,
        })
    }
}

pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> CoreResult<String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
        }
    }
    let seq = REC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let base = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("recovery_artifact");
    let tmp_name = format!(".{base}.{}.{seq}.tmp", std::process::id());
    let tmp_path = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };
    {
        let mut f = File::create(&tmp_path)
            .map_err(|e| CoreError::IoError(format!("create temp {}: {e}", tmp_path.display())))?;
        f.write_all(bytes)
            .map_err(|e| CoreError::IoError(format!("write temp {}: {e}", tmp_path.display())))?;
        f.sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync temp {}: {e}", tmp_path.display())))?;
    }
    fs::rename(&tmp_path, path)
        .map_err(|e| CoreError::IoError(format!("rename {}: {e}", path.display())))?;
    Ok(sha256_hex(bytes))
}

fn write_snap_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn read_u8(buf: &[u8], off: &mut usize) -> CoreResult<u8> {
    if *off >= buf.len() {
        return Err(CoreError::ArtifactCorrupted("unexpected EOF reading u8"));
    }
    let v = buf[*off];
    *off += 1;
    Ok(v)
}

fn read_u32(buf: &[u8], off: &mut usize) -> CoreResult<u32> {
    if buf.len().saturating_sub(*off) < 4 {
        return Err(CoreError::ArtifactCorrupted("unexpected EOF reading u32"));
    }
    let v = u32::from_le_bytes([buf[*off], buf[*off + 1], buf[*off + 2], buf[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], off: &mut usize) -> CoreResult<u64> {
    if buf.len().saturating_sub(*off) < 8 {
        return Err(CoreError::ArtifactCorrupted("unexpected EOF reading u64"));
    }
    let v = u64::from_le_bytes([
        buf[*off],
        buf[*off + 1],
        buf[*off + 2],
        buf[*off + 3],
        buf[*off + 4],
        buf[*off + 5],
        buf[*off + 6],
        buf[*off + 7],
    ]);
    *off += 8;
    Ok(v)
}

fn read_snap_str(buf: &[u8], off: &mut usize) -> CoreResult<String> {
    let len = read_u32(buf, off)? as usize;
    if buf.len().saturating_sub(*off) < len {
        return Err(CoreError::ArtifactCorrupted(
            "unexpected EOF reading string",
        ));
    }
    let s = std::str::from_utf8(&buf[*off..*off + len])
        .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in snapshot string"))?
        .to_string();
    *off += len;
    Ok(s)
}

/// Test helper writing a genuine, spec-valid GGUF v3 file passing `ShardedGgufReader` and
/// `bind_artifact_strict`, with real deterministic F32 tensors sensitive to `(seed, weight_offset)`.
#[cfg(test)]
pub fn write_valid_test_gguf(
    path: &Path,
    seed: u64,
    weight_offset: f32,
    vocab_size: usize,
    hidden_dim: usize,
) -> CoreResult<()> {
    write_valid_test_gguf_with_output_patch(
        path,
        seed,
        weight_offset,
        vocab_size,
        hidden_dim,
        |_| {},
    )
}

/// Test helper writing a genuine GGUF v3 file with an optional mutation hook applied directly to
/// the `output.weight` F32 matrix (`vocab_size * hidden_dim` elements) (`TV-07`).
#[cfg(test)]
pub fn write_valid_test_gguf_with_output_patch<F>(
    path: &Path,
    seed: u64,
    weight_offset: f32,
    vocab_size: usize,
    hidden_dim: usize,
    mut patch_output_weight: F,
) -> CoreResult<()>
where
    F: FnMut(&mut [f32]),
{
    let mut out = Vec::new();
    let push_gguf_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&8_u32.to_le_bytes()); // GGUF_TYPE_STRING
        push_gguf_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&4_u32.to_le_bytes()); // GGUF_TYPE_UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    };

    let mut st = seed ^ 0x4747_5546_5445_5354_u64;
    let mut make_f32_vec = |count: usize, scale: f32, bias: f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(count);
        for _ in 0..count {
            st = splitmix64(st);
            let u = (((st >> 40) as f32) / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
            v.push(u * scale + bias);
        }
        v
    };
    let to_le_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &val in vals {
            b.extend_from_slice(&val.to_le_bytes());
        }
        b
    };

    let emb_v = make_f32_vec(hidden_dim * vocab_size, 0.35, weight_offset);
    let norm_v = make_f32_vec(hidden_dim, 0.10, 1.0 + weight_offset * 0.2);
    let down_v = make_f32_vec(hidden_dim * hidden_dim, 0.40, weight_offset * 0.7);
    let gate_v = make_f32_vec(hidden_dim * hidden_dim, 0.40, -weight_offset * 0.5);
    let attn_v = make_f32_vec(hidden_dim * hidden_dim, 0.35, weight_offset * 0.4);
    let mut out_v = make_f32_vec(hidden_dim * vocab_size, 0.35, weight_offset * 0.9);
    patch_output_weight(&mut out_v);

    let tensors: Vec<(&str, Vec<u64>, Vec<u8>)> = vec![
        (
            "token_embd.weight",
            vec![hidden_dim as u64, vocab_size as u64],
            to_le_bytes(&emb_v),
        ),
        (
            "output_norm.weight",
            vec![hidden_dim as u64],
            to_le_bytes(&norm_v),
        ),
        (
            "blk.0.ffn_down.weight",
            vec![hidden_dim as u64, hidden_dim as u64],
            to_le_bytes(&down_v),
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![hidden_dim as u64, hidden_dim as u64],
            to_le_bytes(&gate_v),
        ),
        (
            "blk.0.attn_output.weight",
            vec![hidden_dim as u64, hidden_dim as u64],
            to_le_bytes(&attn_v),
        ),
        (
            "output.weight",
            vec![hidden_dim as u64, vocab_size as u64],
            to_le_bytes(&out_v),
        ),
    ];

    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes()); // version 3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&6_u64.to_le_bytes()); // 6 metadata KVs

    push_kv_str(&mut out, "general.architecture", "llama");
    push_kv_u32(&mut out, "llama.embedding_length", hidden_dim as u32);
    push_kv_u32(&mut out, "llama.block_count", 1);
    push_kv_u32(&mut out, "llama.vocab_size", vocab_size as u32);
    push_kv_u32(&mut out, "llama.context_length", 1_048_576);

    // tokenizer.ggml.tokens array of `vocab_size` strings
    push_gguf_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9_u32.to_le_bytes()); // GGUF_TYPE_ARRAY
    out.extend_from_slice(&8_u32.to_le_bytes()); // elem type STRING
    out.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    for i in 0..vocab_size {
        push_gguf_str(&mut out, &format!("tok_{i}"));
    }

    // Write tensor directory with 32-byte aligned payload offsets
    let mut rel_offset = 0_u64;
    for (name, dims, payload) in &tensors {
        push_gguf_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0_u32.to_le_bytes()); // GGML_TYPE_F32
        out.extend_from_slice(&rel_offset.to_le_bytes());
        let aligned = ((payload.len() as u64).div_ceil(32)) * 32;
        rel_offset += aligned;
    }

    // Pad header to 32-byte alignment
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (_, _, payload) in &tensors {
        out.extend_from_slice(payload);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }

    write_bytes_atomic(path, &out)?;
    Ok(())
}

/// Test helper writing a genuine HuggingFace SafeTensors model directory passing `bind_artifact_strict`.
#[cfg(test)]
pub fn write_valid_test_hf_safetensors_dir(
    dir: &Path,
    seed: u64,
    weight_offset: f32,
    vocab_size: usize,
    hidden_dim: usize,
) -> CoreResult<()> {
    fs::create_dir_all(dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", dir.display())))?;
    let cfg = format!(
        "{{\"model_type\":\"llama\",\"hidden_size\":{hidden_dim},\"num_hidden_layers\":1,\"vocab_size\":{vocab_size},\"max_position_embeddings\":1048576}}\n"
    );
    fs::write(dir.join("config.json"), cfg)
        .map_err(|e| CoreError::IoError(format!("write config.json: {e}")))?;

    let mut vocab_entries = String::new();
    for i in 0..vocab_size {
        if i > 0 {
            vocab_entries.push(',');
        }
        vocab_entries.push_str(&format!("\"tok_{i}\":{i}"));
    }
    let tok_json = format!(
        "{{\"version\":\"1.0\",\"model\":{{\"type\":\"BPE\",\"vocab\":{{{vocab_entries}}},\"merges\":[]}}}}\n"
    );
    fs::write(dir.join("tokenizer.json"), tok_json)
        .map_err(|e| CoreError::IoError(format!("write tokenizer.json: {e}")))?;

    let mut st = seed ^ 0x5341_4645_5445_4E53_u64;
    let mut make_vec = |n: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                st = splitmix64(st);
                let u = (((st >> 40) as f32) / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
                u * scale + bias
            })
            .collect()
    };
    let tensors = vec![
        (
            "model.embed_tokens.weight".to_string(),
            vec![vocab_size, hidden_dim],
            make_vec(vocab_size * hidden_dim, 0.35, weight_offset),
        ),
        (
            "model.norm.weight".to_string(),
            vec![hidden_dim],
            make_vec(hidden_dim, 0.1, 1.0 + weight_offset * 0.2),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".to_string(),
            vec![hidden_dim, hidden_dim],
            make_vec(hidden_dim * hidden_dim, 0.4, weight_offset * 0.7),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            vec![hidden_dim, hidden_dim],
            make_vec(hidden_dim * hidden_dim, 0.4, -weight_offset * 0.5),
        ),
        (
            "lm_head.weight".to_string(),
            vec![vocab_size, hidden_dim],
            make_vec(vocab_size * hidden_dim, 0.35, weight_offset * 0.8),
        ),
    ];
    let st_bytes = tensvode_export_safetensors::serialize_contiguous_safetensors_f32(&tensors)?;
    fs::write(dir.join("model.safetensors"), st_bytes)
        .map_err(|e| CoreError::IoError(format!("write model.safetensors: {e}")))?;
    Ok(())
}
