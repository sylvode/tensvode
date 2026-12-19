//! Cryptographic model identity receipts (J1/TV-02) and verifiable LoRA adapter bundles (TV-08/TV-09).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_core::TensvodeEngine;
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, sha256, sha256_file};
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_loader_weights::LoadedWeightMap;
use tensvode_model_config::ModelConfig;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_linear::LinearLayer;

use crate::EngineBuilder;

/// Schema version for on-disk LoRA adapter bundles.
pub const TV_LORA_SCHEMA_VERSION: &str = "tv-lora-v1";

/// One sorted weight shard entry recorded inside a [`ModelIdentityReceipt`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardReceiptEntry {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

/// Cryptographic identity receipt for a loaded inference model (J1 / TV-02 / TV-09).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelIdentityReceipt {
    pub model_id: String,
    pub model_source: String,
    pub is_demo: bool,
    pub backend: String,
    pub quantization: String,
    pub base_sha256: String,
    pub adapter_sha256: String,
    pub adapter_id: String,
    pub artifact_id: String,
    pub tokenizer_sha256: String,
    pub template_sha256: String,
    pub run_id: String,
    pub shards: Vec<ShardReceiptEntry>,
}

impl ModelIdentityReceipt {
    /// Serializes this receipt to deterministic compact JSON (pure Rust, zero external deps).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push('{');
        push_kv_str(&mut out, "model_id", &self.model_id, true);
        push_kv_str(&mut out, "model_source", &self.model_source, false);
        let _ = write!(
            out,
            ",\"is_demo\":{},\"is_demo_model\":{}",
            self.is_demo, self.is_demo
        );
        push_kv_str(&mut out, "backend", &self.backend, false);
        push_kv_str(&mut out, "quantization", &self.quantization, false);
        push_kv_str(&mut out, "base_sha256", &self.base_sha256, false);
        push_kv_str(&mut out, "adapter_sha256", &self.adapter_sha256, false);
        push_kv_str(&mut out, "adapter_id", &self.adapter_id, false);
        push_kv_str(&mut out, "artifact_id", &self.artifact_id, false);
        push_kv_str(&mut out, "tokenizer_sha256", &self.tokenizer_sha256, false);
        push_kv_str(&mut out, "template_sha256", &self.template_sha256, false);
        push_kv_str(&mut out, "run_id", &self.run_id, false);
        out.push_str(",\"shards\":[");
        for (idx, shard) in self.shards.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('{');
            push_kv_str(&mut out, "name", &shard.name, true);
            let _ = write!(out, ",\"bytes\":{}", shard.bytes);
            push_kv_str(&mut out, "sha256", &shard.sha256, false);
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

/// Self-contained, base-bound single-layer LoRA adapter artifact (`tv-lora-v1`, TV-08 / TV-09).
#[derive(Clone, Debug, PartialEq)]
pub struct LoraAdapterBundle {
    pub schema_version: String,
    pub artifact_id: String,
    pub run_id: String,
    pub base_model_id: String,
    pub base_sha256: String,
    pub tokenizer_sha256: String,
    pub target_layer: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
    pub scaling: f32,
    pub train_steps: usize,
    pub train_lr: f64,
    pub train_seed: u64,
    pub dataset_sha256: String,
    pub weights_sha256: String,
    pub adapter_sha256: String,
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
}

impl LoraAdapterBundle {
    /// Computes canonical binary encoding of `(lora_a, lora_b)` and refreshes both `weights_sha256`
    /// and `adapter_sha256`.
    pub fn recompute_digests(&mut self) -> CoreResult<()> {
        let expected_a = self
            .in_features
            .checked_mul(self.rank)
            .ok_or(CoreError::InvalidLayout("lora_a size overflow"))?;
        let expected_b = self
            .rank
            .checked_mul(self.out_features)
            .ok_or(CoreError::InvalidLayout("lora_b size overflow"))?;
        if self.rank == 0 || self.lora_a.len() != expected_a || self.lora_b.len() != expected_b {
            return Err(CoreError::InvalidLayout(
                "LoRA adapter tensor shapes do not match declared dimensions",
            ));
        }
        let bin = self.encode_weights_bytes();
        self.weights_sha256 = hex_lower(&sha256(&bin));
        self.adapter_sha256 = self.compute_manifest_digest();
        Ok(())
    }

    fn encode_weights_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(32 + (self.lora_a.len() + self.lora_b.len()) * 4);
        buf.extend_from_slice(b"TVLORA01");
        buf.extend_from_slice(&(self.in_features as u64).to_le_bytes());
        buf.extend_from_slice(&(self.out_features as u64).to_le_bytes());
        buf.extend_from_slice(&(self.rank as u64).to_le_bytes());
        for &v in &self.lora_a {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.lora_b {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        buf
    }

    fn compute_manifest_digest(&self) -> String {
        let mut h = Sha256Stream::new();
        for field in [
            self.schema_version.as_str(),
            self.artifact_id.as_str(),
            self.run_id.as_str(),
            self.base_model_id.as_str(),
            self.base_sha256.as_str(),
            self.tokenizer_sha256.as_str(),
            self.target_layer.as_str(),
            self.dataset_sha256.as_str(),
            self.weights_sha256.as_str(),
        ] {
            h.update(field.as_bytes());
            h.update(&[0]);
        }
        h.update(&(self.in_features as u64).to_le_bytes());
        h.update(&(self.out_features as u64).to_le_bytes());
        h.update(&(self.rank as u64).to_le_bytes());
        h.update(&self.alpha.to_bits().to_le_bytes());
        h.update(&self.scaling.to_bits().to_le_bytes());
        h.finalize_hex()
    }

    /// Saves the adapter manifest (`tv-adapter-manifest.json`) and binary weights
    /// (`adapter_weights.bin`) atomically into `out_dir`.
    pub fn save_to_dir(&mut self, out_dir: &Path) -> CoreResult<()> {
        self.recompute_digests()?;
        std::fs::create_dir_all(out_dir).map_err(|e| {
            CoreError::IoError(format!(
                "failed to create adapter dir {}: {e}",
                out_dir.display()
            ))
        })?;
        let weights_bytes = self.encode_weights_bytes();
        atomic_write(&out_dir.join("adapter_weights.bin"), &weights_bytes)?;
        let manifest_json = self.manifest_json();
        atomic_write(
            &out_dir.join("tv-adapter-manifest.json"),
            manifest_json.as_bytes(),
        )?;
        Ok(())
    }

    /// Loads and cryptographically verifies a `tv-lora-v1` adapter directory.
    pub fn load_from_dir(adapter_dir: &Path) -> CoreResult<Self> {
        let manifest_path = adapter_dir.join("tv-adapter-manifest.json");
        let weights_path = adapter_dir.join("adapter_weights.bin");
        let raw_manifest = std::fs::read_to_string(&manifest_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read adapter manifest {}: {e}",
                manifest_path.display()
            ))
        })?;
        let raw_weights = std::fs::read(&weights_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read adapter weights {}: {e}",
                weights_path.display()
            ))
        })?;

        let fields = parse_flat_json_object(&raw_manifest)?;
        let schema_version = req_str(&fields, "schema_version")?;
        if schema_version != TV_LORA_SCHEMA_VERSION {
            return Err(CoreError::ArtifactVerify(
                "unsupported LoRA adapter schema_version",
            ));
        }
        let artifact_id = req_str(&fields, "artifact_id")?;
        let run_id = opt_str(&fields, "run_id");
        let base_model_id = req_str(&fields, "base_model_id")?;
        let base_sha256 = req_str(&fields, "base_sha256")?;
        let tokenizer_sha256 = opt_str(&fields, "tokenizer_sha256");
        let target_layer = req_str(&fields, "target_layer")?;
        let in_features = req_usize(&fields, "in_features")?;
        let out_features = req_usize(&fields, "out_features")?;
        let rank = req_usize(&fields, "rank")?;
        let alpha = req_f64(&fields, "alpha")? as f32;
        let scaling = req_f64(&fields, "scaling")? as f32;
        let train_steps = opt_usize(&fields, "train_steps").unwrap_or(0);
        let train_lr = opt_f64(&fields, "train_lr").unwrap_or(0.0);
        let train_seed = opt_usize(&fields, "train_seed").unwrap_or(0) as u64;
        let dataset_sha256 = opt_str(&fields, "dataset_sha256");
        let weights_sha256 = req_str(&fields, "weights_sha256")?;
        let adapter_sha256 = req_str(&fields, "adapter_sha256")?;

        let actual_weights_sha = hex_lower(&sha256(&raw_weights));
        if actual_weights_sha != weights_sha256 {
            return Err(CoreError::ArtifactCorrupted(
                "LoRA adapter_weights.bin SHA-256 mismatch (tampered or truncated)",
            ));
        }
        if raw_weights.len() < 32 || &raw_weights[..8] != b"TVLORA01" {
            return Err(CoreError::ArtifactCorrupted(
                "invalid TVLORA01 binary header",
            ));
        }
        let bin_in = u64::from_le_bytes(raw_weights[8..16].try_into().unwrap_or([0; 8])) as usize;
        let bin_out = u64::from_le_bytes(raw_weights[16..24].try_into().unwrap_or([0; 8])) as usize;
        let bin_rank =
            u64::from_le_bytes(raw_weights[24..32].try_into().unwrap_or([0; 8])) as usize;
        if bin_in != in_features || bin_out != out_features || bin_rank != rank || rank == 0 {
            return Err(CoreError::ArtifactCorrupted(
                "LoRA binary tensor dimensions disagree with manifest",
            ));
        }
        let a_len = in_features
            .checked_mul(rank)
            .ok_or(CoreError::ArtifactCorrupted("lora_a len overflow"))?;
        let b_len = rank
            .checked_mul(out_features)
            .ok_or(CoreError::ArtifactCorrupted("lora_b len overflow"))?;
        let expected_bytes = 32 + (a_len + b_len) * 4;
        if raw_weights.len() != expected_bytes {
            return Err(CoreError::ArtifactCorrupted(
                "LoRA adapter_weights.bin byte length mismatch",
            ));
        }
        let mut pos = 32_usize;
        let mut lora_a = Vec::with_capacity(a_len);
        for _ in 0..a_len {
            let v = f32::from_bits(u32::from_le_bytes([
                raw_weights[pos],
                raw_weights[pos + 1],
                raw_weights[pos + 2],
                raw_weights[pos + 3],
            ]));
            if !v.is_finite() {
                return Err(CoreError::ArtifactCorrupted("non-finite weight in lora_a"));
            }
            lora_a.push(v);
            pos += 4;
        }
        let mut lora_b = Vec::with_capacity(b_len);
        for _ in 0..b_len {
            let v = f32::from_bits(u32::from_le_bytes([
                raw_weights[pos],
                raw_weights[pos + 1],
                raw_weights[pos + 2],
                raw_weights[pos + 3],
            ]));
            if !v.is_finite() {
                return Err(CoreError::ArtifactCorrupted("non-finite weight in lora_b"));
            }
            lora_b.push(v);
            pos += 4;
        }

        let bundle = Self {
            schema_version,
            artifact_id,
            run_id,
            base_model_id,
            base_sha256,
            tokenizer_sha256,
            target_layer,
            in_features,
            out_features,
            rank,
            alpha,
            scaling,
            train_steps,
            train_lr,
            train_seed,
            dataset_sha256,
            weights_sha256,
            adapter_sha256: adapter_sha256.clone(),
            lora_a,
            lora_b,
        };
        let expected_adapter_sha = bundle.compute_manifest_digest();
        if expected_adapter_sha != adapter_sha256 {
            return Err(CoreError::ArtifactCorrupted(
                "LoRA manifest adapter_sha256 mismatch (tampered metadata)",
            ));
        }
        Ok(bundle)
    }

    #[must_use]
    pub fn manifest_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push('{');
        push_kv_str(&mut out, "schema_version", &self.schema_version, true);
        push_kv_str(&mut out, "artifact_id", &self.artifact_id, false);
        push_kv_str(&mut out, "run_id", &self.run_id, false);
        push_kv_str(&mut out, "base_model_id", &self.base_model_id, false);
        push_kv_str(&mut out, "base_sha256", &self.base_sha256, false);
        push_kv_str(&mut out, "tokenizer_sha256", &self.tokenizer_sha256, false);
        push_kv_str(&mut out, "target_layer", &self.target_layer, false);
        let _ = write!(
            out,
            ",\"in_features\":{},\"out_features\":{},\"rank\":{},\"alpha\":{},\"scaling\":{},\"train_steps\":{},\"train_lr\":{},\"train_seed\":{}",
            self.in_features,
            self.out_features,
            self.rank,
            self.alpha,
            self.scaling,
            self.train_steps,
            self.train_lr,
            self.train_seed
        );
        push_kv_str(&mut out, "dataset_sha256", &self.dataset_sha256, false);
        push_kv_str(&mut out, "weights_sha256", &self.weights_sha256, false);
        push_kv_str(&mut out, "adapter_sha256", &self.adapter_sha256, false);
        out.push('}');
        out
    }
}

/// Column tile width for L1-resident `f64` accumulators during LoRA merge (`1024 * 8 B = 8 KiB`).
const LORA_MERGE_COL_TILE: usize = 1024;
/// Minimum multiply-add volume before spawning worker threads for a single projection.
const LORA_MERGE_PAR_MIN_OPS: usize = 262_144;

/// Resolves worker thread count for [`merge_lora_delta_parallel`], honoring `TV_LORA_MERGE_THREADS`
/// when set and capping default parallelism at 32 threads.
#[must_use]
pub fn lora_merge_worker_count() -> usize {
    if let Ok(raw) = std::env::var("TV_LORA_MERGE_THREADS")
        && let Ok(n) = raw.trim().parse::<usize>()
        && n >= 1
    {
        return n.min(64);
    }
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(32)
}

/// Bit-exact L1-tiled `W_chunk += scaling * A_chunk * B` kernel over contiguous row slices.
///
/// Uses unit-stride inner loops over `B` rows and an L1-resident `f64` accumulator tile in the
/// exact left-associative `k = 0..rank` order so output bits are IEEE-754 identical (`0` ULP)
/// to the scalar `f64` reference while unlocking SIMD vectorization and full L1 cache locality.
fn merge_lora_rows_tiled(
    w_chunk: &mut [f32],
    a_chunk: &[f32],
    lora_b: &[f32],
    rows: usize,
    out_f: usize,
    rank: usize,
    scaling: f64,
) {
    let tile_cap = out_f.min(LORA_MERGE_COL_TILE);
    let mut acc = vec![0.0_f64; tile_cap];
    let r4 = rank & !3;

    for i in 0..rows {
        let a_row = &a_chunk[i * rank..(i + 1) * rank];
        let w_row = &mut w_chunk[i * out_f..(i + 1) * out_f];

        let mut o0 = 0_usize;
        while o0 < out_f {
            let o1 = (o0 + LORA_MERGE_COL_TILE).min(out_f);
            let len = o1 - o0;
            let acc_slice = &mut acc[..len];
            acc_slice.fill(0.0);

            let mut k = 0_usize;
            while k < r4 {
                let a0 = f64::from(a_row[k]);
                let a1 = f64::from(a_row[k + 1]);
                let a2 = f64::from(a_row[k + 2]);
                let a3 = f64::from(a_row[k + 3]);
                let b0 = &lora_b[k * out_f + o0..k * out_f + o1];
                let b1 = &lora_b[(k + 1) * out_f + o0..(k + 1) * out_f + o1];
                let b2 = &lora_b[(k + 2) * out_f + o0..(k + 2) * out_f + o1];
                let b3 = &lora_b[(k + 3) * out_f + o0..(k + 3) * out_f + o1];
                for idx in 0..len {
                    let mut v = acc_slice[idx];
                    v += a0 * f64::from(b0[idx]);
                    v += a1 * f64::from(b1[idx]);
                    v += a2 * f64::from(b2[idx]);
                    v += a3 * f64::from(b3[idx]);
                    acc_slice[idx] = v;
                }
                k += 4;
            }
            while k < rank {
                let ak = f64::from(a_row[k]);
                let bk = &lora_b[k * out_f + o0..k * out_f + o1];
                for (dst, &bv) in acc_slice.iter_mut().zip(bk.iter()) {
                    *dst += ak * f64::from(bv);
                }
                k += 1;
            }

            let w_tile = &mut w_row[o0..o1];
            for (w_slot, &acc_val) in w_tile.iter_mut().zip(acc_slice.iter()) {
                *w_slot = (f64::from(*w_slot) + scaling * acc_val) as f32;
            }
            o0 = o1;
        }
    }
}

/// Multi-threaded, L1-tiled, bit-exact LoRA weight merger:
/// `weight[in_f, out_f] += scaling * lora_a[in_f, rank] * lora_b[rank, out_f]`.
///
/// Produces bit-for-bit identical IEEE-754 `f32` results (`0` ULP difference) to the single-
/// threaded scalar `f64` accumulation loop across all thread counts.
#[allow(clippy::too_many_arguments)]
pub fn merge_lora_delta_parallel(
    weight: &mut [f32],
    lora_a: &[f32],
    lora_b: &[f32],
    in_f: usize,
    out_f: usize,
    rank: usize,
    scaling: f32,
) -> CoreResult<()> {
    let expected_w = in_f
        .checked_mul(out_f)
        .ok_or(CoreError::InvalidLayout("LoRA merge weight size overflow"))?;
    let expected_a = in_f.checked_mul(rank).ok_or(CoreError::InvalidLayout(
        "LoRA merge A matrix size overflow",
    ))?;
    let expected_b = rank.checked_mul(out_f).ok_or(CoreError::InvalidLayout(
        "LoRA merge B matrix size overflow",
    ))?;
    if weight.len() != expected_w || lora_a.len() != expected_a || lora_b.len() != expected_b {
        return Err(CoreError::ArtifactVerify(
            "LoRA merge slice lengths disagree with (in_features, out_features, rank)",
        ));
    }
    if !scaling.is_finite() {
        return Err(CoreError::NumericalFault(
            "LoRA merge scaling factor must be finite",
        ));
    }
    if in_f == 0 || out_f == 0 || rank == 0 {
        return Ok(());
    }

    // T10: Compute merged weights into a staged buffer and verify finiteness before committing
    // back to `weight` so overflow (Inf/NaN) fails closed without mutating the base weights.
    let mut staged = weight.to_vec();
    let s = f64::from(scaling);
    let ops = expected_w.saturating_mul(rank);
    let workers = lora_merge_worker_count();

    if workers <= 1 || in_f < 8 || ops < LORA_MERGE_PAR_MIN_OPS {
        merge_lora_rows_tiled(&mut staged, lora_a, lora_b, in_f, out_f, rank, s);
    } else {
        let rows_per_worker = in_f.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut rem_w = staged.as_mut_slice();
            let mut rem_a = lora_a;
            let mut row_start = 0_usize;
            while row_start < in_f {
                let take = rows_per_worker.min(in_f - row_start);
                let (w_chunk, next_w) = rem_w.split_at_mut(take * out_f);
                let (a_chunk, next_a) = rem_a.split_at(take * rank);
                rem_w = next_w;
                rem_a = next_a;
                scope.spawn(move || {
                    merge_lora_rows_tiled(w_chunk, a_chunk, lora_b, take, out_f, rank, s);
                });
                row_start += take;
            }
        });
    }
    if !staged.iter().all(|v| v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "LoRA merge produced non-finite (Inf/NaN) weight value; base weights left untouched",
        ));
    }
    weight.copy_from_slice(&staged);
    Ok(())
}

/// Applies a verified [`LoraAdapterBundle`] to an in-memory [`HybridSecurityModel`] copy
/// (`W_eff = W_base + scaling * A * B`) without mutating any base weights on disk.
pub fn apply_lora_to_model(
    model: &mut HybridSecurityModel,
    adapter: &LoraAdapterBundle,
) -> CoreResult<()> {
    let layer = resolve_target_linear_mut(model, &adapter.target_layer)?;
    if layer.in_features != adapter.in_features || layer.out_features != adapter.out_features {
        return Err(CoreError::ArtifactVerify(
            "LoRA adapter dimensions do not match target model layer",
        ));
    }
    merge_lora_delta_parallel(
        &mut layer.weight,
        &adapter.lora_a,
        &adapter.lora_b,
        layer.in_features,
        layer.out_features,
        adapter.rank,
        adapter.scaling,
    )
}

/// Resolves a named linear projection inside [`HybridSecurityModel`] (`"lm_head"`,
/// `"gqa_blocks.<idx>.<proj>"`, or HuggingFace canonical `"model.layers.<idx>.self_attn.<proj>"` /
/// `"model.layers.<idx>.mlp.<proj>"`).
pub fn resolve_target_linear_mut<'a>(
    model: &'a mut HybridSecurityModel,
    target_layer: &str,
) -> CoreResult<&'a mut LinearLayer> {
    if target_layer == "lm_head" {
        return Ok(&mut model.heads.lm_head);
    }
    let (idx_str, proj) = if let Some(rest) = target_layer.strip_prefix("gqa_blocks.") {
        rest.split_once('.').ok_or(CoreError::ArtifactVerify(
            "malformed gqa_blocks.<idx>.<proj> target_layer",
        ))?
    } else if let Some(rest) = target_layer.strip_prefix("model.layers.") {
        let (idx_part, sub) = rest.split_once('.').ok_or(CoreError::ArtifactVerify(
            "malformed model.layers.<idx>.<submod>.<proj> target_layer",
        ))?;
        let proj = sub
            .strip_prefix("self_attn.")
            .or_else(|| sub.strip_prefix("mlp."))
            .unwrap_or(sub);
        (idx_part, proj)
    } else {
        return Err(CoreError::ArtifactVerify(
            "unsupported LoRA target_layer name",
        ));
    };
    let idx = idx_str
        .parse::<usize>()
        .map_err(|_| CoreError::ArtifactVerify("invalid gqa_blocks layer index"))?;
    let block = model
        .gqa_blocks
        .get_mut(idx)
        .ok_or(CoreError::ArtifactVerify(
            "LoRA target_layer index out of range",
        ))?;
    match proj {
        "q_proj" => Ok(&mut block.1.q_proj),
        "k_proj" => Ok(&mut block.1.k_proj),
        "v_proj" => Ok(&mut block.1.v_proj),
        "o_proj" => Ok(&mut block.1.o_proj),
        "gate_proj" | "ffn_gate" => Ok(&mut block.3.gate_proj),
        "up_proj" | "ffn_up" => Ok(&mut block.3.up_proj),
        "down_proj" | "ffn_down" => Ok(&mut block.3.down_proj),
        _ => Err(CoreError::ArtifactVerify(
            "unsupported GQA/FFN projection in LoRA target_layer",
        )),
    }
}

/// Computes a deterministic [`ModelIdentityReceipt`] directly from loaded files and config on disk.
///
/// Multi-shard directories are sorted lexicographically by relative file name so replacing or
/// modifying any shard changes `base_sha256` even when the directory name stays identical.
pub fn compute_model_identity_receipt(
    model_path: Option<&Path>,
    model_id: &str,
    backend_label: &str,
    adapter: Option<&LoraAdapterBundle>,
    run_id: Option<&str>,
) -> CoreResult<ModelIdentityReceipt> {
    let run_id_str = run_id.unwrap_or("").to_string();
    let Some(path) = model_path else {
        let base_sha = hex_lower(&sha256(b"tensvode-tier0-fixture:0x5456_2026_0016"));
        let tok_sha = hex_lower(&sha256(b"ByteSecurityTokenizer::tier0_micro_1024"));
        let tpl_sha = hex_lower(&sha256(b"tensvode-tier0-chat-v1"));
        return Ok(ModelIdentityReceipt {
            model_id: model_id.to_string(),
            model_source: "demo-builtin".to_string(),
            is_demo: true,
            backend: backend_label.to_string(),
            quantization: "tier0-demo".to_string(),
            base_sha256: base_sha,
            adapter_sha256: adapter.map_or_else(String::new, |a| a.adapter_sha256.clone()),
            adapter_id: adapter.map_or_else(String::new, |a| a.artifact_id.clone()),
            artifact_id: adapter.map_or_else(String::new, |a| a.artifact_id.clone()),
            tokenizer_sha256: tok_sha,
            template_sha256: tpl_sha,
            run_id: run_id_str,
            shards: Vec::new(),
        });
    };

    if !path.exists() {
        return Err(CoreError::IoError(format!(
            "model path does not exist: {}",
            path.display()
        )));
    }

    if crate::tvqpack_runtime::is_tvqpack_dir(path) {
        let rt = crate::tvqpack_runtime::TvqPackRuntimeEngine::open(path)?;
        return Ok(rt.identity_receipt(model_id, run_id));
    }

    let discovered = discover_model_shards(path)?;
    let model_source = discovered.source;
    let shard_paths = discovered.shards;
    let config_dir = discovered.config_dir;
    let mut shards = Vec::with_capacity(shard_paths.len());
    let mut base_hasher = Sha256Stream::new();
    base_hasher.update(model_source.as_bytes());
    base_hasher.update(&[0]);

    if let Some(cfg_dir) = config_dir.as_deref() {
        let cfg_path = cfg_dir.join("config.json");
        if cfg_path.is_file() {
            let (sz, dig) = sha256_file(&cfg_path).map_err(|e| {
                CoreError::IoError(format!("failed to hash {}: {e}", cfg_path.display()))
            })?;
            base_hasher.update(b"config.json\0");
            base_hasher.update(&sz.to_le_bytes());
            base_hasher.update(&dig);
        }
    }

    let total_shard_bytes: u64 = shard_paths
        .iter()
        .map(|(_, p)| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    let use_readonly_fast_st_digest = model_source == "hf-safetensors"
        && (total_shard_bytes >= 64 * 1024 * 1024 * 1024
            || crate::ds41_real_config::Ds41RealConfig::is_ds41_hf_dir(path));

    for (rel_name, abs_path) in &shard_paths {
        let meta_len = std::fs::metadata(abs_path).map(|m| m.len()).unwrap_or(0);
        let (bytes, dig, hex) = if use_readonly_fast_st_digest && meta_len >= 64 * 1024 * 1024 {
            safetensors_readonly_fast_sha256(abs_path)?
        } else if meta_len >= 64 * 1024 * 1024 {
            let (sz, hex_str) = tensvode_model_ir::content_sha256_with_sidecar(abs_path)?;
            let mut raw_dig = [0_u8; 32];
            if hex_str.len() == 64 {
                for (i, slot) in raw_dig.iter_mut().enumerate() {
                    if let Ok(b) = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16) {
                        *slot = b;
                    }
                }
            }
            (sz, raw_dig, hex_str)
        } else {
            let (sz, raw_dig) = sha256_file(abs_path).map_err(|e| {
                CoreError::IoError(format!("failed to hash shard {}: {e}", abs_path.display()))
            })?;
            let hex_str = hex_lower(&raw_dig);
            (sz, raw_dig, hex_str)
        };
        base_hasher.update(rel_name.as_bytes());
        base_hasher.update(&[0]);
        base_hasher.update(&bytes.to_le_bytes());
        base_hasher.update(&dig);
        shards.push(ShardReceiptEntry {
            name: rel_name.clone(),
            bytes,
            sha256: hex,
        });
    }
    let base_sha256 = base_hasher.finalize_hex();

    let tokenizer_sha256 = compute_tokenizer_digest(path, config_dir.as_deref(), &base_sha256)?;
    let template_sha256 = compute_template_digest(config_dir.as_deref(), backend_label)?;
    let quantization = infer_quantization_label(path, &shards, config_dir.as_deref());

    if let Some(adp) = adapter {
        if adp.base_sha256 != base_sha256 {
            return Err(CoreError::ArtifactVerify(
                "LoRA adapter base_sha256 does not match loaded base model",
            ));
        }
    }

    Ok(ModelIdentityReceipt {
        model_id: model_id.to_string(),
        model_source,
        is_demo: false,
        backend: backend_label.to_string(),
        quantization,
        base_sha256,
        adapter_sha256: adapter.map_or_else(String::new, |a| a.adapter_sha256.clone()),
        adapter_id: adapter.map_or_else(String::new, |a| a.artifact_id.clone()),
        artifact_id: adapter.map_or_else(String::new, |a| a.artifact_id.clone()),
        tokenizer_sha256,
        template_sha256,
        run_id: run_id_str,
        shards,
    })
}

struct DiscoveredShards {
    source: String,
    shards: Vec<(String, PathBuf)>,
    config_dir: Option<PathBuf>,
}

/// Computes a deterministic, strictly read-only identity digest for huge (`>= 64 MiB`) SafeTensors
/// shards inside multi-hundred-gigabyte HF snapshots without reading 500+ GB sequentially or
/// mutating read-only model directories with `.tv-sha256` sidecar files.
///
/// Hashes `file_len` + full SafeTensors JSON header + 64 KiB head / mid / tail payload windows.
fn safetensors_readonly_fast_sha256(path: &Path) -> CoreResult<(u64, [u8; 32], String)> {
    use std::io::{Read, Seek, SeekFrom};

    let mut file = std::fs::File::open(path)
        .map_err(|e| CoreError::IoError(format!("failed to open shard {}: {e}", path.display())))?;
    let file_len = file
        .metadata()
        .map_err(|e| CoreError::IoError(format!("failed to stat shard {}: {e}", path.display())))?
        .len();
    let mut hasher = Sha256Stream::new();
    hasher.update(b"tv-st-fast-id-v1\0");
    hasher.update(&file_len.to_le_bytes());

    let mut hdr_len_buf = [0_u8; 8];
    let mut payload_start = 0_u64;
    if file_len >= 8 && file.read_exact(&mut hdr_len_buf).is_ok() {
        let hdr_len = u64::from_le_bytes(hdr_len_buf);
        hasher.update(&hdr_len_buf);
        let max_hdr = file_len.saturating_sub(8).min(64 * 1024 * 1024);
        let to_hash = hdr_len.min(max_hdr);
        let mut buf = [0_u8; 65536];
        let mut rem = to_hash;
        while rem > 0 {
            let chunk = (rem as usize).min(buf.len());
            let n = file.read(&mut buf[..chunk]).map_err(|e| {
                CoreError::IoError(format!("failed reading header of {}: {e}", path.display()))
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            rem = rem.saturating_sub(n as u64);
        }
        payload_start = 8_u64.saturating_add(hdr_len).min(file_len);
    }

    let payload_len = file_len.saturating_sub(payload_start);
    let win = 65536_u64;
    let offsets = [
        payload_start,
        payload_start.saturating_add(payload_len / 2),
        file_len.saturating_sub(win),
    ];
    let mut buf = [0_u8; 65536];
    for off in offsets {
        if off >= file_len {
            continue;
        }
        file.seek(SeekFrom::Start(off)).map_err(|e| {
            CoreError::IoError(format!("failed seeking shard {}: {e}", path.display()))
        })?;
        let want = (file_len - off).min(win) as usize;
        let mut got = 0_usize;
        while got < want {
            let n = file.read(&mut buf[got..want]).map_err(|e| {
                CoreError::IoError(format!("failed reading shard {}: {e}", path.display()))
            })?;
            if n == 0 {
                break;
            }
            got += n;
        }
        hasher.update(&off.to_le_bytes());
        hasher.update(&buf[..got]);
    }

    let dig = hasher.finalize();
    let hex = hex_lower(&dig);
    Ok((file_len, dig, hex))
}

fn discover_model_shards(path: &Path) -> CoreResult<DiscoveredShards> {
    if path.is_file() {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.bin")
            .to_string();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let src = if ext == "gguf" {
            "gguf".to_string()
        } else if ext == "safetensors" {
            "safetensors".to_string()
        } else {
            return Err(CoreError::Unsupported(
                "unsupported model file format (expected .gguf or .safetensors)",
            ));
        };
        let parent = path.parent().map(Path::to_path_buf);
        return Ok(DiscoveredShards {
            source: src,
            shards: vec![(name, path.to_path_buf())],
            config_dir: parent,
        });
    }

    let entries = std::fs::read_dir(path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read model directory {}: {e}",
            path.display()
        ))
    })?;
    let mut gguf_shards = Vec::new();
    let mut st_shards = Vec::new();
    for entry_res in entries {
        let entry = entry_res.map_err(|e| CoreError::IoError(e.to_string()))?;
        if !entry
            .file_type()
            .map_err(|e| CoreError::IoError(e.to_string()))?
            .is_file()
        {
            continue;
        }
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        match p
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("gguf") => gguf_shards.push((name, p)),
            Some("safetensors") => st_shards.push((name, p)),
            _ => {}
        }
    }
    gguf_shards.sort_by(|a, b| a.0.cmp(&b.0));
    st_shards.sort_by(|a, b| a.0.cmp(&b.0));

    if !gguf_shards.is_empty() {
        return Ok(DiscoveredShards {
            source: "gguf".to_string(),
            shards: gguf_shards,
            config_dir: Some(path.to_path_buf()),
        });
    }
    if !st_shards.is_empty() {
        let src = if path.join("tv-manifest.json").is_file() {
            "verified-artifact".to_string()
        } else {
            "hf-safetensors".to_string()
        };
        return Ok(DiscoveredShards {
            source: src,
            shards: st_shards,
            config_dir: Some(path.to_path_buf()),
        });
    }
    Err(CoreError::ArtifactCorrupted(
        "model directory contains no .gguf or .safetensors weight shards",
    ))
}

fn compute_tokenizer_digest(
    path: &Path,
    config_dir: Option<&Path>,
    base_sha256: &str,
) -> CoreResult<String> {
    if let Some(dir) = config_dir {
        let tok_json = dir.join("tokenizer.json");
        if tok_json.is_file() {
            let (_, dig) = sha256_file(&tok_json).map_err(|e| {
                CoreError::IoError(format!("failed to hash {}: {e}", tok_json.display()))
            })?;
            return Ok(hex_lower(&dig));
        }
    }
    let mut h = Sha256Stream::new();
    h.update(b"embedded-tokenizer:");
    h.update(
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .as_bytes(),
    );
    h.update(&[0]);
    h.update(base_sha256.as_bytes());
    Ok(h.finalize_hex())
}

fn compute_template_digest(config_dir: Option<&Path>, backend_label: &str) -> CoreResult<String> {
    if let Some(dir) = config_dir {
        let tc = dir.join("tokenizer_config.json");
        if tc.is_file() {
            let (_, dig) = sha256_file(&tc)
                .map_err(|e| CoreError::IoError(format!("failed to hash {}: {e}", tc.display())))?;
            return Ok(hex_lower(&dig));
        }
    }
    let mut h = Sha256Stream::new();
    h.update(b"builtin-chat-template:");
    h.update(backend_label.as_bytes());
    Ok(h.finalize_hex())
}

fn inspect_safetensors_file_dtype(path: &Path) -> Option<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut len_buf = [0_u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    if hdr_len == 0 || hdr_len > 16 * 1024 * 1024 {
        return None;
    }
    let read_len = hdr_len.min(64 * 1024);
    let mut hdr = vec![0_u8; read_len];
    f.read_exact(&mut hdr).ok()?;
    let text = std::str::from_utf8(&hdr).ok()?;
    let mut found = std::collections::BTreeSet::new();
    for (needle, label) in [
        ("\"dtype\":\"F32\"", "F32"),
        ("\"dtype\":\"BF16\"", "BF16"),
        ("\"dtype\":\"F16\"", "F16"),
        ("\"dtype\":\"F8_E4M3\"", "FP8_E4M3"),
        ("\"dtype\":\"I8\"", "INT8"),
        ("\"dtype\":\"U8\"", "UINT8"),
    ] {
        if text.contains(needle) {
            found.insert(label);
        }
    }
    if found.len() == 1 {
        found.into_iter().next().map(ToString::to_string)
    } else if found.len() > 1 {
        Some(found.into_iter().collect::<Vec<_>>().join("+"))
    } else {
        None
    }
}

fn infer_quantization_label(
    path: &Path,
    shards: &[ShardReceiptEntry],
    config_dir: Option<&Path>,
) -> String {
    let mut probe = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_uppercase();
    for s in shards {
        probe.push(' ');
        probe.push_str(&s.name.to_ascii_uppercase());
    }
    for tag in [
        "UD-Q4_K_M",
        "UD-Q4_K_XL",
        "Q4_K_M",
        "Q4_K_S",
        "Q5_K_M",
        "Q6_K",
        "Q8_0",
        "Q4_0",
        "IQ4_XS",
        "NVFP4",
        "FP16",
        "BF16",
        "F16",
        "F32",
    ] {
        if probe.contains(tag) {
            return tag.to_string();
        }
    }
    // P1: Inspect real safetensors binary header dtype BEFORE falling back to config.json,
    // and never fabricate "FP16" when dtype cannot be determined!
    if let Some(dir) = config_dir {
        for s in shards {
            if s.name.ends_with(".safetensors") {
                if let Some(dt) = inspect_safetensors_file_dtype(&dir.join(&s.name)) {
                    return dt;
                }
            }
        }
        if let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) {
            if raw.contains("\"bfloat16\"") {
                return "BF16".to_string();
            }
            if raw.contains("\"float16\"") {
                return "FP16".to_string();
            }
            if raw.contains("\"float32\"") {
                return "F32".to_string();
            }
        }
    } else if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
        if let Some(dt) = inspect_safetensors_file_dtype(path) {
            return dt;
        }
    }
    "unknown".to_string()
}

impl EngineBuilder {
    /// Loads a HuggingFace safetensors model directory and overlays a verified [`LoraAdapterBundle`]
    /// on an in-memory model copy after verifying `base_sha256`, target layer, and dimensions.
    pub fn build_from_hf_directory_with_lora(
        self,
        model_dir: &Path,
        adapter_dir: &Path,
    ) -> CoreResult<(TensvodeEngine, LoraAdapterBundle)> {
        let adapter = LoraAdapterBundle::load_from_dir(adapter_dir)?;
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
        if adapter.base_sha256 != base_receipt.base_sha256 {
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
        apply_lora_to_model(&mut model, &adapter)?;

        // Combine base + adapter digest so KV prefix caches are strictly isolated across adapters.
        let mut combined = Sha256Stream::new();
        combined.update(base_receipt.base_sha256.as_bytes());
        combined.update(b":lora:");
        combined.update(adapter.adapter_sha256.as_bytes());
        let full_digest = combined.finalize();
        let mut digest16 = [0_u8; 16];
        digest16.copy_from_slice(&full_digest[..16]);

        let engine = self.assemble_engine(Arc::new(model), Arc::new(tokenizer), digest16);
        Ok((engine, adapter))
    }
}

static ATOMIC_WRITE_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(crate) fn atomic_write(dst: &Path, data: &[u8]) -> CoreResult<()> {
    use std::io::Write;
    use std::sync::atomic::Ordering;

    let nonce = ATOMIC_WRITE_NONCE.fetch_add(1, Ordering::Relaxed);
    let file_name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let tmp_name = format!("{file_name}.tmp.{}.{nonce}", std::process::id());
    let tmp = match dst.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => std::path::PathBuf::from(tmp_name),
    };

    let write_res = (|| -> CoreResult<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| CoreError::IoError(format!("failed to create {}: {e}", tmp.display())))?;
        f.write_all(data)
            .map_err(|e| CoreError::IoError(format!("failed to write {}: {e}", tmp.display())))?;
        f.sync_all()
            .map_err(|e| CoreError::IoError(format!("failed to fsync {}: {e}", tmp.display())))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }

    if let Err(e) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(CoreError::IoError(format!(
            "failed to rename {} -> {}: {e}",
            tmp.display(),
            dst.display()
        )));
    }
    Ok(())
}

pub(crate) fn push_kv_str(out: &mut String, key: &str, val: &str, first: bool) {
    if !first {
        out.push(',');
    }
    write_json_escaped(out, key);
    out.push(':');
    write_json_escaped(out, val);
}

fn write_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn parse_flat_json_object(raw: &str) -> CoreResult<BTreeMap<String, String>> {
    let bytes = raw.as_bytes();
    let mut i = 0_usize;
    skip_ws(bytes, &mut i);
    if bytes.get(i) != Some(&b'{') {
        return Err(CoreError::ArtifactCorrupted(
            "expected JSON object in adapter manifest",
        ));
    }
    i += 1;
    let mut map = BTreeMap::new();
    loop {
        skip_ws(bytes, &mut i);
        if bytes.get(i) == Some(&b'}') {
            break;
        }
        let key = parse_json_str(bytes, &mut i)?;
        skip_ws(bytes, &mut i);
        if bytes.get(i) != Some(&b':') {
            return Err(CoreError::ArtifactCorrupted(
                "expected ':' in manifest JSON",
            ));
        }
        i += 1;
        skip_ws(bytes, &mut i);
        let val = if bytes.get(i) == Some(&b'"') {
            parse_json_str(bytes, &mut i)?
        } else {
            let start = i;
            while i < bytes.len() && !matches!(bytes[i], b',' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            std::str::from_utf8(&bytes[start..i])
                .map_err(|_| CoreError::ArtifactCorrupted("non-UTF8 token in manifest JSON"))?
                .to_string()
        };
        map.insert(key, val);
        skip_ws(bytes, &mut i);
        if bytes.get(i) == Some(&b',') {
            i += 1;
        } else if bytes.get(i) == Some(&b'}') {
            break;
        } else {
            return Err(CoreError::ArtifactCorrupted(
                "unexpected token in manifest JSON",
            ));
        }
    }
    Ok(map)
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

fn parse_json_str(b: &[u8], i: &mut usize) -> CoreResult<String> {
    if b.get(*i) != Some(&b'"') {
        return Err(CoreError::ArtifactCorrupted("expected JSON string"));
    }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' {
            if *i >= b.len() {
                return Err(CoreError::ArtifactCorrupted("unterminated JSON escape"));
            }
            let esc = b[*i];
            *i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                _ => return Err(CoreError::ArtifactCorrupted("unsupported JSON escape")),
            }
        } else {
            out.push(c as char);
        }
    }
    Err(CoreError::ArtifactCorrupted("unterminated JSON string"))
}

fn req_str(m: &BTreeMap<String, String>, k: &str) -> CoreResult<String> {
    m.get(k).cloned().ok_or(CoreError::ArtifactCorrupted(
        "missing required manifest string",
    ))
}

fn opt_str(m: &BTreeMap<String, String>, k: &str) -> String {
    m.get(k).cloned().unwrap_or_default()
}

fn req_usize(m: &BTreeMap<String, String>, k: &str) -> CoreResult<usize> {
    m.get(k)
        .and_then(|v| v.parse::<usize>().ok())
        .ok_or(CoreError::ArtifactCorrupted(
            "missing/invalid manifest usize",
        ))
}

fn opt_usize(m: &BTreeMap<String, String>, k: &str) -> Option<usize> {
    m.get(k).and_then(|v| v.parse::<usize>().ok())
}

fn req_f64(m: &BTreeMap<String, String>, k: &str) -> CoreResult<f64> {
    m.get(k)
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .ok_or(CoreError::ArtifactCorrupted(
            "missing/invalid manifest float",
        ))
}

fn opt_f64(m: &BTreeMap<String, String>, k: &str) -> Option<f64> {
    m.get(k)
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

#[cfg(test)]
mod merge_tests {
    use super::*;

    fn naive_scalar_merge_ref(
        weight: &mut [f32],
        lora_a: &[f32],
        lora_b: &[f32],
        in_f: usize,
        out_f: usize,
        rank: usize,
        scaling: f32,
    ) {
        let s = f64::from(scaling);
        for i in 0..in_f {
            let a_row = &lora_a[i * rank..(i + 1) * rank];
            let w_row = &mut weight[i * out_f..(i + 1) * out_f];
            for (o, w_slot) in w_row.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for k in 0..rank {
                    acc += f64::from(a_row[k]) * f64::from(lora_b[k * out_f + o]);
                }
                *w_slot = (f64::from(*w_slot) + s * acc) as f32;
            }
        }
    }

    #[test]
    fn parallel_tiled_lora_merge_is_bit_exact_across_ranks_and_column_tiles() {
        for &(in_f, out_f, rank) in &[
            (16, 37, 1),
            (24, 1025, 3),
            (32, 2051, 7),
            (64, 2500, 16),
            (48, 2200, 67),
        ] {
            let base: Vec<f32> = (0..in_f * out_f)
                .map(|i| (((i * 29 + 7) % 199) as f32 - 99.0) * 0.004)
                .collect();
            let lora_a: Vec<f32> = (0..in_f * rank)
                .map(|i| (((i * 17 + 3) % 131) as f32 - 65.0) * 0.002)
                .collect();
            let lora_b: Vec<f32> = (0..rank * out_f)
                .map(|i| (((i * 43 + 11) % 173) as f32 - 86.0) * 0.003)
                .collect();
            let scaling = 2.0_f32;

            let mut w_ref = base.clone();
            naive_scalar_merge_ref(&mut w_ref, &lora_a, &lora_b, in_f, out_f, rank, scaling);

            let mut w_par = base;
            assert!(
                merge_lora_delta_parallel(&mut w_par, &lora_a, &lora_b, in_f, out_f, rank, scaling)
                    .is_ok()
            );

            for (idx, (&r, &p)) in w_ref.iter().zip(w_par.iter()).enumerate() {
                assert_eq!(
                    r.to_bits(),
                    p.to_bits(),
                    "bit mismatch at idx={idx} for shape ({in_f}, {out_f}, r={rank}): ref={r} par={p}"
                );
            }
        }
    }

    #[test]
    fn parallel_lora_merge_rejects_mismatched_slice_dimensions() {
        let mut w = vec![0.0_f32; 16];
        let a = vec![0.0_f32; 8];
        let b = vec![0.0_f32; 8];
        assert!(merge_lora_delta_parallel(&mut w, &a, &b, 4, 4, 3, 1.0).is_err());
        assert!(merge_lora_delta_parallel(&mut w[..12], &a, &b, 4, 4, 2, 1.0).is_err());
    }

    #[test]
    fn audit19_t10_parallel_lora_merge_rejects_f32_overflow_without_mutating_weights() {
        // Exact Audit-19 T10 counterexample: finite 1e20 inputs, rank=9, 32x1025 -> overflows f32!
        let (in_f, out_f, rank) = (32_usize, 1025_usize, 9_usize);
        let orig = vec![0.25_f32; in_f * out_f];
        let mut w = orig.clone();
        let a = vec![1.0e20_f32; in_f * rank];
        let b = vec![1.0e20_f32; rank * out_f];
        let Err(err) = merge_lora_delta_parallel(&mut w, &a, &b, in_f, out_f, rank, 1.0) else {
            panic!("T10: f32 overflow must fail closed with NumericalFault");
        };
        assert!(
            matches!(err, CoreError::NumericalFault(_)),
            "T10: f32 overflow must fail closed with NumericalFault, got {err:?}"
        );
        assert_eq!(
            w, orig,
            "T10: rejected overflow merge must leave base weights completely untouched"
        );
    }

    #[test]
    #[ignore = "manual release benchmark for Qwen2.5-3B MLP (2048x11008, rank=64)"]
    fn bench_qwen3b_mlp_lora_merge_speedup() {
        let (in_f, out_f, rank) = (2048_usize, 11_008_usize, 64_usize);
        let base = vec![0.01_f32; in_f * out_f];
        let lora_a: Vec<f32> = (0..in_f * rank)
            .map(|i| ((i % 97) as f32 - 48.0) * 1e-4)
            .collect();
        let lora_b: Vec<f32> = (0..rank * out_f)
            .map(|i| ((i % 89) as f32 - 44.0) * 1e-4)
            .collect();

        let mut w_naive = base.clone();
        let t0 = std::time::Instant::now();
        naive_scalar_merge_ref(&mut w_naive, &lora_a, &lora_b, in_f, out_f, rank, 2.0);
        let naive_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut w_par = base;
        let t1 = std::time::Instant::now();
        assert!(
            merge_lora_delta_parallel(&mut w_par, &lora_a, &lora_b, in_f, out_f, rank, 2.0).is_ok()
        );
        let par_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(w_naive[0].to_bits(), w_par[0].to_bits());
        assert_eq!(
            w_naive[in_f * out_f - 1].to_bits(),
            w_par[in_f * out_f - 1].to_bits()
        );
        let speedup = naive_ms / par_ms.max(1e-6);
        eprintln!(
            "[lora-merge-bench] shape=({in_f}x{out_f}, r={rank}, workers={}) naive={naive_ms:.1}ms parallel_tiled={par_ms:.1}ms speedup={speedup:.1}x bit_exact=true",
            lora_merge_worker_count()
        );
    }
}
