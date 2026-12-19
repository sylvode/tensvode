//! Unified lazy/streaming weight provider for DeepSeek-V4.1-Flash-1214 supporting both:
//! - `R0`: Direct multi-shard HuggingFace SafeTensors (direct `pread` into zero-copy UMA
//!   [`Ds41WeightBuf`] / `MTLBuffer`, zero whole-shard RAM and zero intermediate copies)
//! - `R1`/`R3`+: Sealed `TVQPACK` v1.0 packages (4 MiB shard Merkle proofs + `tv.engram.pages.v1`
//!   4 KiB / 16 KiB small-page Merkle-verified SSD Engram gathers + `TVRQ` requantized experts)
//!
//! Designed for 128 GB Apple Silicon UMA: fixed layer weights (~11.5 GB on 40L with native FP8
//! `wo_a`) stay resident in zero-copy UMA `MTLBuffer`s, routed experts (288.8 GB across 384
//! experts x 40 layers) stream through an auto-sized byte-budgeted LRU cache with parallel NVMe
//! batch loading on misses, and the 205 GB L1/L14 Engram tables stay strictly on SSD.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
pub use tensvode_quant_ops::Ih4Rate;
use tensvode_quant_ops::{
    HcLayerParams, QuantWeightMatrix, bf16_to_f32, f32_to_bf16, fp4_e2m1_to_f32, fp8_e4m3_to_f32,
    ue8m0_to_f32,
};
use tensvode_quant_pack::{
    ENGRAM_ROW_BYTES, EngramLockFreeVerifier, SegmentRecord, VerifiedPackageHandle,
};

use crate::artifact_tvqpack_binder::default_tvqpack_capabilities;
use crate::ds41_engram_io::{DirectIoEngramFile, read_engram_rows_direct_16k};
use crate::ds41_real_config::Ds41RealConfig;
pub use crate::ds41_real_metal::Ds41WeightBuf;
use crate::ds41_real_metal::recommended_expert_cache_bytes;
use crate::quant_pipeline_bridge::{
    IndexedSafeTensor, TVQPACK_TENSOR_CATALOG_KEY, TvqTensorCatalog, TvqTensorCatalogEntry,
    decode_tvrq_blob, scan_safetensors_dir_streaming,
};

/// Fallback routed-expert LRU cache budget (`32 GiB`; auto-scaled up to `68–80 GiB` on 128 GB UMA).
const DEFAULT_EXPERT_CACHE_BYTES: usize = 32 * 1024 * 1024 * 1024;
/// Default fixed-layer cache count (40 layers = ~11.5 GB on full DS4.1; configurable via env).
const DEFAULT_FIXED_LAYER_CACHE_COUNT: usize = 48;

/// Uniform linear projection weight representation decoded lazily into zero-copy UMA buffers.
#[derive(Clone, Debug)]
pub enum Ds41LinearWeight {
    /// DeepSeek-V4.1 native 2D `32x32` `FP8 E4M3FN` weights + `UE8M0` direct scales.
    Fp8Block32 {
        rows: usize,
        cols: usize,
        weights: Ds41WeightBuf,
        scales: Ds41WeightBuf,
    },
    /// DeepSeek-V4.1 native `MXFP4` (`I8 [rows, cols/2]` + `UE8M0 [rows, cols/32]`).
    Mxfp4 {
        rows: usize,
        cols: usize,
        i8_packed: Ds41WeightBuf,
        scales: Ds41WeightBuf,
    },
    /// Unquantized `BF16` row-major `[rows, cols]` stored as raw IEEE-754 LE BF16 bytes.
    Bf16 {
        rows: usize,
        cols: usize,
        data: Ds41WeightBuf,
    },
    /// Zero-copy UMA 4D implicit lattice zero-LUT SWAR (`tv.ds_ih4_swar_v1`, `0.5..=4.5 bpw`).
    Ih4Swar {
        rows: usize,
        cols: usize,
        group_size: usize,
        bits_per_4: u8,
        swar_words: Ds41WeightBuf,
        scales: Ds41WeightBuf,
    },
    /// Unquantized `F32` row-major `[rows, cols]`.
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    /// Requantized `TVRQ` weight matrix (`tv.ds_pair_v1`, etc.).
    QuantMatrix(QuantWeightMatrix),
}

impl Ds41LinearWeight {
    /// Reads one row `row` as FP32 values (for embedding tables such as `markov_head.embed`).
    pub fn read_row_f32(&self, row: usize) -> CoreResult<Vec<f32>> {
        let rows = self.rows();
        let cols = self.cols();
        if row >= rows {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41LinearWeight::read_row_f32",
                format!("row {row} out of range 0..{rows}"),
            ));
        }
        let mut out = vec![0.0_f32; cols];
        dequant_linear_rows_f32(self, row, row + 1, &mut out)?;
        Ok(out)
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::Fp8Block32 { rows, .. }
            | Self::Mxfp4 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Ih4Swar { rows, .. }
            | Self::F32 { rows, .. } => *rows,
            Self::QuantMatrix(m) => m.rows(),
        }
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::Fp8Block32 { cols, .. }
            | Self::Mxfp4 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Ih4Swar { cols, .. }
            | Self::F32 { cols, .. } => *cols,
            Self::QuantMatrix(m) => m.cols(),
        }
    }

    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Fp8Block32 {
                weights, scales, ..
            } => weights.len() + scales.len(),
            Self::Mxfp4 {
                i8_packed, scales, ..
            } => i8_packed.len() + scales.len(),
            Self::Bf16 { data, .. } => data.len(),
            Self::Ih4Swar {
                swar_words, scales, ..
            } => swar_words.len() + scales.len(),
            Self::F32 { data, .. } => data.len() * 4,
            Self::QuantMatrix(m) => m.encoded_payload_bytes() as usize,
        }
    }
}

/// Optional Compressor weights owned by `kv_source_layers` (`[2, 8, 14, 20]` on 40L).
#[derive(Clone, Debug)]
pub struct Ds41CompressorWeights {
    pub norm: Vec<f32>,
    pub wkv: Ds41LinearWeight,
    pub wgate: Option<Ds41LinearWeight>,
}

/// Optional Indexer weights owned by `index_source_layers`.
#[derive(Clone, Debug)]
pub struct Ds41IndexerWeights {
    pub wq_b: Ds41LinearWeight,
    pub weights_proj: Ds41LinearWeight,
    pub wk: Option<Ds41LinearWeight>,
    pub k_norm: Option<Vec<f32>>,
}

/// Resident Engram projection weights for an Engram layer (giant embedding table stays on SSD!).
#[derive(Clone, Debug)]
pub struct Ds41EngramResidentWeights {
    /// Flattened `[hc_mult, dim]` FP32 product `q_weight * k_weight`.
    pub qk_weight: Vec<f32>,
    pub wkv: Ds41LinearWeight,
}

/// All fixed (non-routed-expert) weights for one DeepSeek-V4.1 backbone layer.
#[derive(Clone, Debug)]
pub struct Ds41LayerFixedWeights {
    pub attn_norm: Vec<f32>,
    pub attn_norm_buf: Ds41WeightBuf,
    pub ffn_norm: Vec<f32>,
    pub ffn_norm_buf: Ds41WeightBuf,
    pub hc_attn: HcLayerParams,
    pub hc_attn_fn_buf: Ds41WeightBuf,
    pub hc_ffn: HcLayerParams,
    pub hc_ffn_fn_buf: Ds41WeightBuf,
    pub attn_sink: Vec<f32>,
    pub attn_sink_buf: Ds41WeightBuf,
    pub wq_a: Ds41LinearWeight,
    pub q_norm: Vec<f32>,
    pub q_norm_buf: Ds41WeightBuf,
    pub wq_b: Ds41LinearWeight,
    pub wkv: Ds41LinearWeight,
    pub kv_norm: Vec<f32>,
    pub kv_norm_buf: Ds41WeightBuf,
    /// Block-diagonal `wo_a` (`[o_groups * o_lora_rank, group_in]`), kept in native FP8 when
    /// available (with bit-exact `bf16(fp8 * scale)` on compute), IH-4 SWAR, or BF16.
    pub wo_a: Ds41LinearWeight,
    pub wo_a_group_in: usize,
    pub wo_b: Ds41LinearWeight,
    pub compressor: Option<Ds41CompressorWeights>,
    pub indexer: Option<Ds41IndexerWeights>,
    pub gate_weight: Ds41LinearWeight,
    pub gate_bias: Vec<f32>,
    pub gate_bias_buf: Ds41WeightBuf,
    pub gate_bias_vl: Option<Vec<f32>>,
    pub gate_bias_vl_buf: Option<Ds41WeightBuf>,
    pub shared_w1: Ds41LinearWeight,
    pub shared_w2: Ds41LinearWeight,
    pub shared_w3: Ds41LinearWeight,
    pub engram: Option<Ds41EngramResidentWeights>,
}

/// DSpark final-stage (`mtp.{last}`) output head weights matching `inference/model.py::DSparkBlock`.
#[derive(Clone, Debug)]
pub struct Ds41MtpHeadWeights {
    pub norm: Vec<f32>,
    pub markov_embed: Ds41LinearWeight,
    pub markov_head: Ds41LinearWeight,
    pub confidence_proj: Vec<f32>,
}

/// Complete fixed weights for one DSpark stage (`mtp.0`, `mtp.1`, `mtp.2`).
#[derive(Clone, Debug)]
pub struct Ds41MtpStageWeights {
    pub block: Ds41LayerFixedWeights,
    pub main_proj: Option<Ds41LinearWeight>,
    pub main_norm: Option<Vec<f32>>,
    pub head: Option<Ds41MtpHeadWeights>,
}

/// Routed expert SwiGLU projections (`w1` gate, `w3` up, `w2` down).
#[derive(Clone, Debug)]
pub struct Ds41ExpertWeights {
    pub w1: Ds41LinearWeight,
    pub w2: Ds41LinearWeight,
    pub w3: Ds41LinearWeight,
}

impl Ds41ExpertWeights {
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.w1.byte_len() + self.w2.byte_len() + self.w3.byte_len()
    }
}

struct HfBackendState {
    root_dir: PathBuf,
    tensors: HashMap<String, IndexedSafeTensor>,
    engram_tables: BTreeMap<u32, (PathBuf, u64, PathBuf, u64, u64)>,
    open_files: Mutex<HashMap<PathBuf, Arc<File>>>,
    /// Dedicated 16 KiB Direct-I/O handles (`F_NOCACHE` on macOS, `O_DIRECT` on Linux) for the
    /// 203 GB `00047`/`00048` Engram shards so random SSD reads never pollute GPU/UMA caches.
    engram_direct_files: Mutex<HashMap<PathBuf, Arc<DirectIoEngramFile>>>,
}

struct TvqBackendState {
    handle: Mutex<VerifiedPackageHandle>,
    /// Immutable lock-free Merkle verifiers cached per Engram layer (`L1`, `L14`) so Phase A
    /// background SSD reads + BLAKE3 verification run completely outside `handle.lock()`.
    engram_verifiers: BTreeMap<u32, EngramLockFreeVerifier>,
    catalog: HashMap<String, TvqTensorCatalogEntry>,
    records_by_key: HashMap<String, SegmentRecord>,
}

enum WeightStorage {
    Hf(Box<HfBackendState>),
    Tvq(Box<TvqBackendState>),
}

struct ExpertLruCache {
    budget_bytes: usize,
    used_bytes: usize,
    map: HashMap<(usize, usize), Arc<Ds41ExpertWeights>>,
    order: VecDeque<(usize, usize)>,
}

impl ExpertLruCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: (usize, usize)) -> Option<Arc<Ds41ExpertWeights>> {
        let val = self.map.get(&key).cloned()?;
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        Some(val)
    }

    fn insert(&mut self, key: (usize, usize), val: Arc<Ds41ExpertWeights>) {
        let bytes = val.byte_len();
        if let Some(old) = self.map.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.byte_len());
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        }
        while self.used_bytes.saturating_add(bytes) > self.budget_bytes
            && let Some(evict_key) = self.order.pop_front()
        {
            if let Some(evicted) = self.map.remove(&evict_key) {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.byte_len());
            }
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.map.insert(key, val);
        self.order.push_back(key);
    }
}

/// Unified streaming weight provider for DeepSeek-V4.1 (`R0` SafeTensors and `R1`/`R3`+ `TVQPACK`).
pub struct Ds41WeightProvider {
    storage: WeightStorage,
    cfg: Ds41RealConfig,
    layer_cache: Mutex<BTreeMap<usize, Arc<Ds41LayerFixedWeights>>>,
    layer_order: Mutex<VecDeque<usize>>,
    layer_cache_cap: usize,
    mtp_cache: Mutex<BTreeMap<usize, Arc<Ds41MtpStageWeights>>>,
    expert_cache: Mutex<ExpertLruCache>,
    final_norm: Mutex<Option<Arc<Vec<f32>>>>,
    final_norm_buf: Mutex<Option<Arc<Ds41WeightBuf>>>,
    lm_head: Mutex<Option<Arc<Ds41LinearWeight>>>,
    /// Bounded LRU-cleared cache of verified embedding rows (`token_id -> BF16-decoded f32`),
    /// avoiding repeated 4 MiB Merkle shard re-hashes on `TVQPACK` & DSpark noise tokens.
    embed_row_cache: Mutex<HashMap<u32, Arc<Vec<f32>>>>,
    /// Optional automatic on-load IH-4 SWAR mixed-precision policy `(routed_w13, routed_w2, dense, group_size)`
    /// set by [`Self::requantize_cached_to_ih4_mixed`] so newly loaded experts/layers never regress to MXFP4/FP8!
    auto_ih4_policy: Mutex<Option<(Ih4Rate, Ih4Rate, Ih4Rate, usize)>>,
    verified_bytes_read: AtomicUsize,
    engram_rows_read: AtomicUsize,
}

impl Ds41WeightProvider {
    /// Opens an `R0` direct HF SafeTensors directory using streaming O(header) indexing.
    pub fn open_hf_dir(dir: &Path, cfg: Ds41RealConfig) -> CoreResult<Self> {
        let scan = scan_safetensors_dir_streaming(dir)?;
        if scan.indexed_tensors.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41WeightProvider::open_hf_dir",
                format!("no SafeTensors shards found under `{}`", dir.display()),
            ));
        }
        let mut tensors = HashMap::with_capacity(scan.indexed_tensors.len());
        for t in scan.indexed_tensors {
            tensors.insert(t.canonical_name.clone(), t);
        }
        let mut engram_tables = BTreeMap::new();
        for pair in scan.discovered_engram_pairs {
            engram_tables.insert(
                pair.layer_id,
                (
                    pair.weight_file,
                    pair.weight_offset,
                    pair.scale_file,
                    pair.scale_offset,
                    pair.row_count,
                ),
            );
        }
        Ok(Self::from_storage(
            WeightStorage::Hf(Box::new(HfBackendState {
                root_dir: dir.to_path_buf(),
                tensors,
                engram_tables,
                open_files: Mutex::new(HashMap::new()),
                engram_direct_files: Mutex::new(HashMap::new()),
            })),
            cfg,
        ))
    }

    /// Opens a sealed `TVQPACK` v1.0 directory if it embeds `__tvqpack__.tensor_catalog`.
    /// Returns `Ok(None)` for legacy compact test packages without a full model tensor catalog.
    pub fn try_open_tvqpack(dir: &Path, cfg: Ds41RealConfig) -> CoreResult<Option<Self>> {
        let caps = default_tvqpack_capabilities();
        let mut handle =
            VerifiedPackageHandle::open_and_verify(dir, &caps, &BTreeMap::new(), false)?;
        let records = handle.qidx().records().to_vec();
        let Some(cat_rec) = records
            .iter()
            .find(|r| r.param_key_id == TVQPACK_TENSOR_CATALOG_KEY)
            .cloned()
        else {
            return Ok(None);
        };
        let cat_bytes = handle.read_verified_record(&cat_rec, None)?;
        let cat: TvqTensorCatalog = serde_json::from_slice(&cat_bytes).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41WeightProvider::try_open_tvqpack",
                format!("invalid __tvqpack__.tensor_catalog JSON: {err}"),
            )
        })?;
        let mut catalog = HashMap::with_capacity(cat.entries.len());
        for ent in cat.entries {
            catalog.insert(ent.canonical_name.clone(), ent);
        }
        let mut records_by_key = HashMap::with_capacity(records.len());
        for rec in records {
            records_by_key.insert(rec.param_key_id.clone(), rec);
        }
        let mut engram_verifiers = BTreeMap::new();
        let eng_layer_ids: Vec<u32> = handle
            .manifest()
            .engram_page_tables
            .iter()
            .map(|t| t.layer_id)
            .collect();
        for lid in eng_layer_ids {
            if let Ok(v) = handle.engram_lockfree_verifier(lid) {
                engram_verifiers.insert(lid, v);
            }
        }
        Ok(Some(Self::from_storage(
            WeightStorage::Tvq(Box::new(TvqBackendState {
                handle: Mutex::new(handle),
                engram_verifiers,
                catalog,
                records_by_key,
            })),
            cfg,
        )))
    }

    fn from_storage(storage: WeightStorage, cfg: Ds41RealConfig) -> Self {
        let budget_bytes = std::env::var("TV_DS41_EXPERT_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024))
            .or_else(recommended_expert_cache_bytes)
            .unwrap_or(DEFAULT_EXPERT_CACHE_BYTES);
        let layer_cache_cap = std::env::var("TV_DS41_LAYER_CACHE_COUNT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(DEFAULT_FIXED_LAYER_CACHE_COUNT);
        Self {
            storage,
            cfg,
            layer_cache: Mutex::new(BTreeMap::new()),
            layer_order: Mutex::new(VecDeque::new()),
            layer_cache_cap,
            mtp_cache: Mutex::new(BTreeMap::new()),
            expert_cache: Mutex::new(ExpertLruCache::new(budget_bytes)),
            final_norm: Mutex::new(None),
            final_norm_buf: Mutex::new(None),
            lm_head: Mutex::new(None),
            embed_row_cache: Mutex::new(HashMap::new()),
            auto_ih4_policy: Mutex::new(None),
            verified_bytes_read: AtomicUsize::new(0),
            engram_rows_read: AtomicUsize::new(0),
        }
    }

    #[must_use]
    pub const fn is_tvqpack(&self) -> bool {
        matches!(self.storage, WeightStorage::Tvq(_))
    }

    #[must_use]
    pub fn stats(&self) -> (usize, usize) {
        (
            self.verified_bytes_read.load(Ordering::Relaxed),
            self.engram_rows_read.load(Ordering::Relaxed),
        )
    }

    fn record_bytes(&self, n: usize) {
        self.verified_bytes_read.fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn has_tensor(&self, name: &str) -> bool {
        match &self.storage {
            WeightStorage::Hf(hf) => hf.tensors.contains_key(name),
            WeightStorage::Tvq(tvq) => tvq.catalog.contains_key(name),
        }
    }

    /// Returns true if routed expert `expert_id` on `layer_id` has its weight tensors present
    /// (pruned experts absent from a sealed `TVQPACK` catalog return `false` — `Q02`).
    pub(crate) fn is_routed_expert_present(&self, layer_id: usize, expert_id: usize) -> bool {
        self.has_tensor(&format!(
            "layers.{layer_id}.ffn.experts.{expert_id}.w1.weight"
        ))
    }

    /// Returns true if `layer_id` has Engram projection tensors present in the loaded weights.
    #[must_use]
    pub fn has_engram_layer(&self, layer_id: usize) -> bool {
        self.has_tensor(&format!("layers.{layer_id}.engram.q_weight"))
    }

    fn read_raw_tensor(&self, name: &str) -> CoreResult<(String, Vec<u64>, Vec<u8>)> {
        match &self.storage {
            WeightStorage::Hf(hf) => {
                let meta = hf.tensors.get(name).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "Ds41WeightProvider::read_raw_tensor",
                        format!("missing HF tensor `{name}`"),
                    )
                })?;
                let shard_path = hf.root_dir.join(&meta.shard_rel_path);
                let mut bytes = vec![0_u8; meta.byte_len as usize];
                hf_read_exact_at_into(&hf.open_files, &shard_path, meta.file_offset, &mut bytes)?;
                self.record_bytes(bytes.len());
                Ok((meta.wire_dtype.clone(), meta.shape.clone(), bytes))
            }
            WeightStorage::Tvq(tvq) => {
                let ent = tvq.catalog.get(name).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "Ds41WeightProvider::read_raw_tensor",
                        format!("missing TVQPACK tensor `{name}`"),
                    )
                })?;
                let rec = tvq.records_by_key.get(&ent.param_key_id).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "Ds41WeightProvider::read_raw_tensor",
                        format!("missing .qidx record for `{name}`"),
                    )
                })?;
                let bytes = {
                    let mut h = tvq.handle.lock().map_err(|_| {
                        CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "Ds41WeightProvider::read_raw_tensor",
                            "TVQPACK handle lock poisoned",
                        )
                    })?;
                    h.read_verified_record(rec, None)?
                };
                self.record_bytes(bytes.len());
                Ok((ent.wire_dtype.clone(), ent.shape.clone(), bytes))
            }
        }
    }

    /// Reads tensor bytes directly into a zero-copy UMA [`Ds41WeightBuf`] (`MTLBuffer` on Metal).
    fn read_raw_tensor_shared(&self, name: &str) -> CoreResult<(String, Vec<u64>, Ds41WeightBuf)> {
        match &self.storage {
            WeightStorage::Hf(hf) => {
                let meta = hf.tensors.get(name).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "Ds41WeightProvider::read_raw_tensor_shared",
                        format!("missing HF tensor `{name}`"),
                    )
                })?;
                let shard_path = hf.root_dir.join(&meta.shard_rel_path);
                let mut buf = Ds41WeightBuf::alloc_zeroed(meta.byte_len as usize)?;
                hf_read_exact_at_into(
                    &hf.open_files,
                    &shard_path,
                    meta.file_offset,
                    buf.as_bytes_mut(),
                )?;
                self.record_bytes(buf.len());
                Ok((meta.wire_dtype.clone(), meta.shape.clone(), buf))
            }
            WeightStorage::Tvq(_) => {
                let (dtype, shape, bytes) = self.read_raw_tensor(name)?;
                let buf = Ds41WeightBuf::from_bytes(&bytes)?;
                Ok((dtype, shape, buf))
            }
        }
    }

    /// Reads one embedding row (`[hidden_size]` BF16 -> FP32) without loading the full table.
    /// Caches verified rows (bounded at 16,384 entries) so repeated tokens and DSpark noise
    /// tokens avoid redundant disk/Merkle shard reads.
    pub fn read_embed_row(&self, token_id: u32) -> CoreResult<Vec<f32>> {
        let tid = (token_id as usize).min(self.cfg.vocab_size.saturating_sub(1));
        let key = tid as u32;
        if let Ok(cache) = self.embed_row_cache.lock()
            && let Some(hit) = cache.get(&key)
        {
            return Ok((**hit).clone());
        }
        let dim = self.cfg.hidden_size;
        let row_bytes = (dim * 2) as u64;
        let row_off = (tid as u64) * row_bytes;
        let raw = match &self.storage {
            WeightStorage::Hf(hf) => {
                let meta = hf
                    .tensors
                    .get("embed.weight")
                    .or_else(|| hf.tensors.get("embed_tokens.weight"))
                    .ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "Ds41WeightProvider::read_embed_row",
                            "missing embed.weight tensor",
                        )
                    })?;
                let shard_path = hf.root_dir.join(&meta.shard_rel_path);
                let mut bytes = vec![0_u8; row_bytes as usize];
                hf_read_exact_at_into(
                    &hf.open_files,
                    &shard_path,
                    meta.file_offset + row_off,
                    &mut bytes,
                )?;
                bytes
            }
            WeightStorage::Tvq(tvq) => {
                let key_name = if tvq.records_by_key.contains_key("embed.weight") {
                    "embed.weight"
                } else {
                    "embed_tokens.weight"
                };
                let rec = tvq.records_by_key.get(key_name).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "Ds41WeightProvider::read_embed_row",
                        "missing embed.weight record in TVQPACK",
                    )
                })?;
                let mut h = tvq.handle.lock().map_err(|_| {
                    CoreError::quant(
                        QuantErrorCode::SnapshotLeaseConflict,
                        "Ds41WeightProvider::read_embed_row",
                        "TVQPACK handle lock poisoned",
                    )
                })?;
                h.read_verified_subslice(rec, row_off, row_bytes, None)?
            }
        };
        self.record_bytes(raw.len());
        let decoded = decode_bf16_bytes_to_f32(&raw);
        if let Ok(mut cache) = self.embed_row_cache.lock() {
            if cache.len() >= 16_384 {
                cache.clear();
            }
            cache.insert(key, Arc::new(decoded.clone()));
        }
        Ok(decoded)
    }

    fn load_f32_vec(&self, name: &str) -> CoreResult<Vec<f32>> {
        let (dtype, _shape, bytes) = self.read_raw_tensor(name)?;
        match dtype.as_str() {
            "F32" => Ok(decode_f32_bytes(&bytes)),
            "BF16" => Ok(decode_bf16_bytes_to_f32(&bytes)),
            other => Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "Ds41WeightProvider::load_f32_vec",
                format!("unexpected dtype `{other}` for vector tensor `{name}`"),
            )),
        }
    }

    fn load_linear(&self, prefix: &str) -> CoreResult<Ds41LinearWeight> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scale");
        let (dtype, shape, w_buf) = self.read_raw_tensor_shared(&w_name)?;
        match dtype.as_str() {
            "TVRQ" => {
                let mat = decode_tvrq_blob(w_buf.as_bytes())?;
                match mat {
                    QuantWeightMatrix::Ih4Swar {
                        rows,
                        cols,
                        rate,
                        group_size,
                        scales_f16_le,
                        swar_words,
                    } => Ok(Ds41LinearWeight::Ih4Swar {
                        rows,
                        cols,
                        group_size,
                        bits_per_4: rate.bits_per_4(),
                        swar_words: Ds41WeightBuf::from_u32_slice(&swar_words)?,
                        scales: Ds41WeightBuf::from_bytes(&scales_f16_le)?,
                    }),
                    other => Ok(Ds41LinearWeight::QuantMatrix(other)),
                }
            }
            "F8_E4M3" => {
                if shape.len() != 2 {
                    return Err(CoreError::InvalidLayout("FP8 weight must be 2D"));
                }
                let (rows, cols) = (shape[0] as usize, shape[1] as usize);
                let (_sd, _ss, s_buf) = self.read_raw_tensor_shared(&s_name)?;
                Ok(Ds41LinearWeight::Fp8Block32 {
                    rows,
                    cols,
                    weights: w_buf,
                    scales: s_buf,
                })
            }
            "I8" => {
                if shape.len() != 2 {
                    return Err(CoreError::InvalidLayout("MXFP4 I8 weight must be 2D"));
                }
                let (rows, cols) = (shape[0] as usize, (shape[1] as usize) * 2);
                let (_sd, _ss, s_buf) = self.read_raw_tensor_shared(&s_name)?;
                Ok(Ds41LinearWeight::Mxfp4 {
                    rows,
                    cols,
                    i8_packed: w_buf,
                    scales: s_buf,
                })
            }
            "BF16" => {
                if shape.len() != 2 {
                    return Err(CoreError::InvalidLayout("BF16 weight must be 2D"));
                }
                let (rows, cols) = (shape[0] as usize, shape[1] as usize);
                Ok(Ds41LinearWeight::Bf16 {
                    rows,
                    cols,
                    data: w_buf,
                })
            }
            "F32" => {
                if shape.len() != 2 {
                    return Err(CoreError::InvalidLayout("F32 weight must be 2D"));
                }
                let (rows, cols) = (shape[0] as usize, shape[1] as usize);
                Ok(Ds41LinearWeight::F32 {
                    rows,
                    cols,
                    data: decode_f32_bytes(w_buf.as_bytes()),
                })
            }
            other => Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "Ds41WeightProvider::load_linear",
                format!("unsupported linear weight dtype `{other}` on `{w_name}`"),
            )),
        }
    }

    fn load_hc_by_prefix(&self, prefix: &str, sub: &str) -> CoreResult<HcLayerParams> {
        let fn_w = self.load_f32_vec(&format!("{prefix}.hc_{sub}_fn"))?;
        let base_v = self.load_f32_vec(&format!("{prefix}.hc_{sub}_base"))?;
        let scale_v = self.load_f32_vec(&format!("{prefix}.hc_{sub}_scale"))?;
        if base_v.len() != 24 || scale_v.len() != 3 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41WeightProvider::load_hc_by_prefix",
                format!("unexpected HC base/scale length on `{prefix}`"),
            ));
        }
        let mut base = [0.0_f32; 24];
        base.copy_from_slice(&base_v);
        let mut scale = [0.0_f32; 3];
        scale.copy_from_slice(&scale_v);
        let params = HcLayerParams {
            fn_w,
            hidden_dim: self.cfg.hidden_size,
            base,
            scale,
        };
        params.validate()?;
        Ok(params)
    }

    fn load_block_fixed_by_prefix(&self, p: &str) -> CoreResult<Ds41LayerFixedWeights> {
        let attn_norm = self.load_f32_vec(&format!("{p}.attn_norm.weight"))?;
        let ffn_norm = self.load_f32_vec(&format!("{p}.ffn_norm.weight"))?;
        let hc_attn = self.load_hc_by_prefix(p, "attn")?;
        let hc_ffn = self.load_hc_by_prefix(p, "ffn")?;
        let attn_sink = self.load_f32_vec(&format!("{p}.attn.attn_sink"))?;
        let wq_a = self.load_linear(&format!("{p}.attn.wq_a"))?;
        let q_norm = self.load_f32_vec(&format!("{p}.attn.q_norm.weight"))?;
        let wq_b = self.load_linear(&format!("{p}.attn.wq_b"))?;
        let wkv = self.load_linear(&format!("{p}.attn.wkv"))?;
        let kv_norm = self.load_f32_vec(&format!("{p}.attn.kv_norm.weight"))?;

        // Keep `wo_a` in native FP8 when stored as FP8 (halves RAM & bandwidth; GPU & CPU apply
        // bit-exact `bf16(fp8 * scale)` on compute), or normalize F32 to BF16 to match `convert.py`.
        let wo_a_raw = self.load_linear(&format!("{p}.attn.wo_a"))?;
        let wo_a_group_in = wo_a_raw.cols();
        let wo_a = match wo_a_raw {
            Ds41LinearWeight::Fp8Block32 { .. }
            | Ds41LinearWeight::Bf16 { .. }
            | Ds41LinearWeight::Ih4Swar { .. } => wo_a_raw,
            Ds41LinearWeight::F32 { rows, cols, data } => {
                let bf: Vec<u16> = data.iter().map(|&v| f32_to_bf16(v)).collect();
                Ds41LinearWeight::Bf16 {
                    rows,
                    cols,
                    data: Ds41WeightBuf::from_u16_slice(&bf)?,
                }
            }
            other => {
                return Err(CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "Ds41WeightProvider::load_block_fixed_by_prefix",
                    format!(
                        "unsupported wo_a weight variant ({}x{})",
                        other.rows(),
                        other.cols()
                    ),
                ));
            }
        };
        let wo_b = self.load_linear(&format!("{p}.attn.wo_b"))?;

        let compressor = if self.has_tensor(&format!("{p}.attn.compressor.wkv.weight")) {
            let norm = self.load_f32_vec(&format!("{p}.attn.compressor.norm.weight"))?;
            let cwkv = self.load_linear(&format!("{p}.attn.compressor.wkv"))?;
            let wgate = if self.has_tensor(&format!("{p}.attn.compressor.wgate.weight")) {
                Some(self.load_linear(&format!("{p}.attn.compressor.wgate"))?)
            } else {
                None
            };
            Some(Ds41CompressorWeights {
                norm,
                wkv: cwkv,
                wgate,
            })
        } else {
            None
        };

        let indexer = if self.has_tensor(&format!("{p}.attn.indexer.wq_b.weight")) {
            let iwq_b = self.load_linear(&format!("{p}.attn.indexer.wq_b"))?;
            let weights_proj = self.load_linear(&format!("{p}.attn.indexer.weights_proj"))?;
            let wk = if self.has_tensor(&format!("{p}.attn.indexer.wk.weight")) {
                Some(self.load_linear(&format!("{p}.attn.indexer.wk"))?)
            } else {
                None
            };
            let k_norm = if self.has_tensor(&format!("{p}.attn.indexer.k_norm.weight")) {
                Some(self.load_f32_vec(&format!("{p}.attn.indexer.k_norm.weight"))?)
            } else {
                None
            };
            Some(Ds41IndexerWeights {
                wq_b: iwq_b,
                weights_proj,
                wk,
                k_norm,
            })
        } else {
            None
        };

        let gate_weight = self.load_linear(&format!("{p}.ffn.gate"))?;
        let gate_bias = self.load_f32_vec(&format!("{p}.ffn.gate.bias"))?;
        let gate_bias_vl = if self.has_tensor(&format!("{p}.ffn.gate.bias_vl")) {
            Some(self.load_f32_vec(&format!("{p}.ffn.gate.bias_vl"))?)
        } else {
            None
        };

        let shared_w1 = self.load_linear(&format!("{p}.ffn.shared_experts.w1"))?;
        let shared_w2 = self.load_linear(&format!("{p}.ffn.shared_experts.w2"))?;
        let shared_w3 = self.load_linear(&format!("{p}.ffn.shared_experts.w3"))?;

        let engram = if self.has_tensor(&format!("{p}.engram.q_weight")) {
            let qw = self.load_f32_vec(&format!("{p}.engram.q_weight"))?;
            let kw = self.load_f32_vec(&format!("{p}.engram.k_weight"))?;
            let qk_weight: Vec<f32> = qw.iter().zip(kw.iter()).map(|(q, k)| q * k).collect();
            let ewkv = self.load_linear(&format!("{p}.engram.wkv"))?;
            Some(Ds41EngramResidentWeights {
                qk_weight,
                wkv: ewkv,
            })
        } else {
            None
        };

        let attn_norm_buf = Ds41WeightBuf::from_f32_slice(&attn_norm)?;
        let ffn_norm_buf = Ds41WeightBuf::from_f32_slice(&ffn_norm)?;
        let hc_attn_fn_buf = Ds41WeightBuf::from_f32_slice(&hc_attn.fn_w)?;
        let hc_ffn_fn_buf = Ds41WeightBuf::from_f32_slice(&hc_ffn.fn_w)?;
        let attn_sink_buf = Ds41WeightBuf::from_f32_slice(&attn_sink)?;
        let q_norm_buf = Ds41WeightBuf::from_f32_slice(&q_norm)?;
        let kv_norm_buf = Ds41WeightBuf::from_f32_slice(&kv_norm)?;
        let gate_bias_buf = Ds41WeightBuf::from_f32_slice(&gate_bias)?;
        let gate_bias_vl_buf = match gate_bias_vl.as_ref() {
            Some(v) => Some(Ds41WeightBuf::from_f32_slice(v)?),
            None => None,
        };

        let mut block = Ds41LayerFixedWeights {
            attn_norm,
            attn_norm_buf,
            ffn_norm,
            ffn_norm_buf,
            hc_attn,
            hc_attn_fn_buf,
            hc_ffn,
            hc_ffn_fn_buf,
            attn_sink,
            attn_sink_buf,
            wq_a,
            q_norm,
            q_norm_buf,
            wq_b,
            wkv,
            kv_norm,
            kv_norm_buf,
            wo_a,
            wo_a_group_in,
            wo_b,
            compressor,
            indexer,
            gate_weight,
            gate_bias,
            gate_bias_buf,
            gate_bias_vl,
            gate_bias_vl_buf,
            shared_w1,
            shared_w2,
            shared_w3,
            engram,
        };
        if let Ok(pol) = self.auto_ih4_policy.lock()
            && let Some((_, _, dense_rate, group_size)) = *pol
        {
            for w in [
                &mut block.wq_b,
                &mut block.wo_a,
                &mut block.wo_b,
                &mut block.shared_w1,
                &mut block.shared_w2,
                &mut block.shared_w3,
            ] {
                if !matches!(w, Ds41LinearWeight::Ih4Swar { .. }) && w.cols().is_multiple_of(4) {
                    *w = quantize_linear_to_ih4_swar(w, dense_rate, group_size)?;
                }
            }
        }
        Ok(block)
    }

    /// Loads (or returns cached) all fixed weights for backbone `layer_id`.
    pub fn load_layer_fixed(&self, layer_id: usize) -> CoreResult<Arc<Ds41LayerFixedWeights>> {
        if let Ok(g) = self.layer_cache.lock()
            && let Some(cached) = g.get(&layer_id)
        {
            return Ok(Arc::clone(cached));
        }

        let arc = Arc::new(self.load_block_fixed_by_prefix(&format!("layers.{layer_id}"))?);

        if let (Ok(mut cache), Ok(mut order)) = (self.layer_cache.lock(), self.layer_order.lock()) {
            while cache.len() >= self.layer_cache_cap
                && let Some(evict) = order.pop_front()
            {
                cache.remove(&evict);
            }
            cache.insert(layer_id, Arc::clone(&arc));
            order.push_back(layer_id);
        }
        Ok(arc)
    }

    /// Returns `true` when official DSpark (`mtp.0..num_mtp_layers`) weights are present.
    #[must_use]
    pub fn has_mtp_weights(&self) -> bool {
        let n = self.cfg.num_mtp_layers;
        if n == 0 || self.cfg.dspark_block_size == 0 || self.cfg.dspark_target_layer_ids.is_empty()
        {
            return false;
        }
        let last = n - 1;
        self.has_tensor("mtp.0.main_proj.weight")
            && self.has_tensor("mtp.0.main_norm.weight")
            && self.has_tensor(&format!("mtp.{last}.norm.weight"))
            && self.has_tensor(&format!("mtp.{last}.markov_head.embed.weight"))
            && self.has_tensor(&format!("mtp.{last}.markov_head.head.weight"))
            && self.has_tensor(&format!("mtp.{last}.confidence_head.proj.weight"))
    }

    /// Loads (or returns cached) fixed weights for DSpark stage `mtp.{stage_id}`.
    pub fn load_mtp_stage(&self, stage_id: usize) -> CoreResult<Arc<Ds41MtpStageWeights>> {
        if let Ok(g) = self.mtp_cache.lock()
            && let Some(cached) = g.get(&stage_id)
        {
            return Ok(Arc::clone(cached));
        }
        let p = format!("mtp.{stage_id}");
        let block = self.load_block_fixed_by_prefix(&p)?;
        let (main_proj, main_norm) = if stage_id == 0 {
            (
                Some(self.load_linear(&format!("{p}.main_proj"))?),
                Some(self.load_f32_vec(&format!("{p}.main_norm.weight"))?),
            )
        } else {
            (None, None)
        };
        let head = if stage_id + 1 == self.cfg.num_mtp_layers {
            Some(Ds41MtpHeadWeights {
                norm: self.load_f32_vec(&format!("{p}.norm.weight"))?,
                markov_embed: self.load_linear(&format!("{p}.markov_head.embed"))?,
                markov_head: self.load_linear(&format!("{p}.markov_head.head"))?,
                confidence_proj: self.load_f32_vec(&format!("{p}.confidence_head.proj.weight"))?,
            })
        } else {
            None
        };
        let arc = Arc::new(Ds41MtpStageWeights {
            block,
            main_proj,
            main_norm,
            head,
        });
        if let Ok(mut g) = self.mtp_cache.lock() {
            g.insert(stage_id, Arc::clone(&arc));
        }
        Ok(arc)
    }

    fn load_routed_expert_uncached(
        &self,
        layer_id: usize,
        expert_id: usize,
    ) -> CoreResult<Arc<Ds41ExpertWeights>> {
        let base = if layer_id < self.cfg.num_hidden_layers {
            format!("layers.{layer_id}.ffn.experts.{expert_id}")
        } else {
            let stage = layer_id - self.cfg.num_hidden_layers;
            format!("mtp.{stage}.ffn.experts.{expert_id}")
        };
        let mut w1 = self.load_linear(&format!("{base}.w1"))?;
        let mut w2 = self.load_linear(&format!("{base}.w2"))?;
        let mut w3 = self.load_linear(&format!("{base}.w3"))?;
        // Only apply aggressive IH-4 MoE compression to backbone layers (`0..num_hidden_layers`);
        // keep the tiny 3-stage DSpark drafter (`mtp.0..2`, `< 1 GB` hot) in native MXFP4 so
        // 5-token speculative draft acceptance never degrades under 1.0–1.15 bpw backbone compression!
        if layer_id < self.cfg.num_hidden_layers
            && let Ok(pol) = self.auto_ih4_policy.lock()
            && let Some((routed_w13_rate, routed_w2_rate, _, group_size)) = *pol
        {
            if !matches!(w1, Ds41LinearWeight::Ih4Swar { .. }) && w1.cols().is_multiple_of(4) {
                w1 = quantize_linear_to_ih4_swar(&w1, routed_w13_rate, group_size)?;
            }
            if !matches!(w2, Ds41LinearWeight::Ih4Swar { .. }) && w2.cols().is_multiple_of(4) {
                w2 = quantize_linear_to_ih4_swar(&w2, routed_w2_rate, group_size)?;
            }
            if !matches!(w3, Ds41LinearWeight::Ih4Swar { .. }) && w3.cols().is_multiple_of(4) {
                w3 = quantize_linear_to_ih4_swar(&w3, routed_w13_rate, group_size)?;
            }
        }
        Ok(Arc::new(Ds41ExpertWeights { w1, w2, w3 }))
    }

    /// Loads (or returns LRU-cached) routed expert `(layer_id, expert_id)`.
    pub fn load_routed_expert(
        &self,
        layer_id: usize,
        expert_id: usize,
    ) -> CoreResult<Arc<Ds41ExpertWeights>> {
        if let Ok(mut lru) = self.expert_cache.lock()
            && let Some(hit) = lru.get((layer_id, expert_id))
        {
            return Ok(hit);
        }
        let arc = self.load_routed_expert_uncached(layer_id, expert_id)?;
        if let Ok(mut lru) = self.expert_cache.lock() {
            lru.insert((layer_id, expert_id), Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Loads a batch of routed experts for `layer_id`, issuing parallel NVMe `pread`s into
    /// zero-copy UMA buffers for all cache misses to saturate Apple Fabric SSD queue depth.
    pub fn load_routed_experts_batch(
        &self,
        layer_id: usize,
        expert_ids: &[usize],
    ) -> CoreResult<Vec<Arc<Ds41ExpertWeights>>> {
        let mut resolved: Vec<Option<Arc<Ds41ExpertWeights>>> = vec![None; expert_ids.len()];
        let mut misses: Vec<usize> = Vec::new();
        {
            if let Ok(mut lru) = self.expert_cache.lock() {
                for (i, &eid) in expert_ids.iter().enumerate() {
                    if let Some(hit) = lru.get((layer_id, eid)) {
                        resolved[i] = Some(hit);
                    } else if !misses.contains(&eid) {
                        misses.push(eid);
                    }
                }
            } else {
                for &eid in expert_ids {
                    if !misses.contains(&eid) {
                        misses.push(eid);
                    }
                }
            }
        }

        if !misses.is_empty() {
            let loaded: Vec<(usize, CoreResult<Arc<Ds41ExpertWeights>>)> = if misses.len() >= 2
                && matches!(self.storage, WeightStorage::Hf(_))
            {
                std::thread::scope(|s| {
                    let handles: Vec<_> = misses
                        .iter()
                        .map(|&eid| {
                            s.spawn(move || (eid, self.load_routed_expert_uncached(layer_id, eid)))
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join().unwrap_or_else(|_| {
                                (
                                    0,
                                    Err(CoreError::IoError(
                                        "expert loader worker panicked".to_string(),
                                    )),
                                )
                            })
                        })
                        .collect()
                })
            } else {
                misses
                    .iter()
                    .map(|&eid| (eid, self.load_routed_expert_uncached(layer_id, eid)))
                    .collect()
            };

            let mut loaded_map: HashMap<usize, Arc<Ds41ExpertWeights>> =
                HashMap::with_capacity(loaded.len());
            for (eid, res) in loaded {
                loaded_map.insert(eid, res?);
            }
            if let Ok(mut lru) = self.expert_cache.lock() {
                for (&eid, arc) in &loaded_map {
                    lru.insert((layer_id, eid), Arc::clone(arc));
                }
            }
            for (i, &eid) in expert_ids.iter().enumerate() {
                if resolved[i].is_none()
                    && let Some(arc) = loaded_map.get(&eid)
                {
                    resolved[i] = Some(Arc::clone(arc));
                }
            }
        }

        resolved
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "Ds41WeightProvider::load_routed_experts_batch",
                        "failed resolving routed expert batch",
                    )
                })
            })
            .collect()
    }

    /// Gathers and dequantizes Engram rows `[row_ids.len(), 256]` directly from SSD:
    /// - `R0`: 16 KiB aligned Direct-I/O (`F_NOCACHE` / `O_DIRECT`) page-coalesced reads on `00047`/`00048`.
    /// - `R1`+: lock-free Phase A small-page BLAKE3 Merkle verification outside `tvq.handle.lock()`.
    ///
    /// Returns BF16-rounded FP32 values matching `ParallelEngramEmbedding.forward`.
    pub fn gather_engram_rows(&self, layer_id: usize, row_ids: &[u64]) -> CoreResult<Vec<f32>> {
        let lid = layer_id as u32;
        let head_dim = self.cfg.engram_head_dim;
        let mut out = vec![0.0_f32; row_ids.len() * head_dim];
        match &self.storage {
            WeightStorage::Hf(hf) => {
                let Some((w_path, w_off, s_path, s_off, row_count)) = hf.engram_tables.get(&lid)
                else {
                    return Ok(out);
                };
                let (w_file, s_file) = {
                    let mut map = hf.engram_direct_files.lock().map_err(|_| {
                        CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "Ds41WeightProvider::gather_engram_rows",
                            "Direct-I/O file cache lock poisoned",
                        )
                    })?;
                    let wf = if let Some(f) = map.get(w_path) {
                        Arc::clone(f)
                    } else {
                        let f = Arc::new(DirectIoEngramFile::open(w_path)?);
                        map.insert(w_path.clone(), Arc::clone(&f));
                        f
                    };
                    let sf = if let Some(f) = map.get(s_path) {
                        Arc::clone(f)
                    } else {
                        let f = Arc::new(DirectIoEngramFile::open(s_path)?);
                        map.insert(s_path.clone(), Arc::clone(&f));
                        f
                    };
                    (wf, sf)
                };
                // 16 KiB Direct-I/O coalesced gather executes 100% outside any provider mutex.
                let (gathered_f32, logical_bytes, _pages) = read_engram_rows_direct_16k(
                    &w_file, *w_off, &s_file, *s_off, *row_count, row_ids, head_dim,
                )?;
                self.record_bytes(logical_bytes);
                out = gathered_f32;
            }
            WeightStorage::Tvq(tvq) => {
                let Some(verifier) = tvq.engram_verifiers.get(&lid) else {
                    return Ok(out);
                };
                let safe_ids: Vec<u64> = row_ids
                    .iter()
                    .map(|&r| r % verifier.row_count().max(1))
                    .collect();
                // Lock-free Phase A SSD read + BLAKE3 Merkle verification (ZERO handle mutex held!).
                let gathered = verifier.gather_verified_rows(&safe_ids)?;
                self.record_bytes(gathered.rows.len());
                let row_b = ENGRAM_ROW_BYTES as usize;
                for (i, _) in row_ids.iter().enumerate() {
                    let slot = &gathered.rows[i * row_b..(i + 1) * row_b];
                    dequant_engram_row_256(
                        &slot[..256],
                        &slot[256..264],
                        &mut out[i * head_dim..(i + 1) * head_dim],
                    );
                }
            }
        }
        self.engram_rows_read
            .fetch_add(row_ids.len(), Ordering::Relaxed);
        Ok(out)
    }

    pub fn load_final_norm(&self) -> CoreResult<Arc<Vec<f32>>> {
        if let Ok(g) = self.final_norm.lock()
            && let Some(ref v) = *g
        {
            return Ok(Arc::clone(v));
        }
        let v = Arc::new(self.load_f32_vec("norm.weight")?);
        if let Ok(mut g) = self.final_norm.lock() {
            *g = Some(Arc::clone(&v));
        }
        Ok(v)
    }

    pub fn load_final_norm_buf(&self) -> CoreResult<Arc<Ds41WeightBuf>> {
        if let Ok(g) = self.final_norm_buf.lock()
            && let Some(ref v) = *g
        {
            return Ok(Arc::clone(v));
        }
        let f32_v = self.load_final_norm()?;
        let buf = Arc::new(Ds41WeightBuf::from_f32_slice(&f32_v)?);
        if let Ok(mut g) = self.final_norm_buf.lock() {
            *g = Some(Arc::clone(&buf));
        }
        Ok(buf)
    }

    /// Requantizes all currently cached layers (`wq_b`, `wo_a`, `wo_b`, `shared_w1/2/3`) and
    /// cached routed experts (`w1/w2/w3`) in-place into zero-copy UMA `Ih4Swar` (`tv.ds_ih4_swar_v1`)
    /// buffers for mixed-precision benchmarking & live compressed serving.
    /// Returns `(old_total_bytes, new_total_bytes)`.
    pub fn requantize_cached_to_ih4_mixed(
        &self,
        routed_w13_rate: Ih4Rate,
        routed_w2_rate: Ih4Rate,
        dense_rate: Ih4Rate,
        group_size: usize,
    ) -> CoreResult<(usize, usize)> {
        if let Ok(mut pol) = self.auto_ih4_policy.lock() {
            *pol = Some((routed_w13_rate, routed_w2_rate, dense_rate, group_size));
        }
        let mut old_bytes = 0_usize;
        let mut new_bytes = 0_usize;

        if let Ok(mut layers) = self.layer_cache.lock() {
            let keys: Vec<usize> = layers.keys().copied().collect();
            for lid in keys {
                if let Some(old_arc) = layers.get(&lid) {
                    let mut lw = (**old_arc).clone();
                    let mut changed = false;
                    for w in [
                        &mut lw.wq_b,
                        &mut lw.wo_a,
                        &mut lw.wo_b,
                        &mut lw.shared_w1,
                        &mut lw.shared_w2,
                        &mut lw.shared_w3,
                    ] {
                        old_bytes = old_bytes.saturating_add(w.byte_len());
                        if !matches!(w, Ds41LinearWeight::Ih4Swar { .. }) {
                            *w = quantize_linear_to_ih4_swar(w, dense_rate, group_size)?;
                            changed = true;
                        }
                        new_bytes = new_bytes.saturating_add(w.byte_len());
                    }
                    if changed {
                        layers.insert(lid, Arc::new(lw));
                    }
                }
            }
        }

        if let Ok(mut lru) = self.expert_cache.lock() {
            let keys: Vec<(usize, usize)> = lru.map.keys().copied().collect();
            let mut new_used = 0_usize;
            for k in keys {
                if let Some(old_exp) = lru.map.get(&k) {
                    old_bytes = old_bytes.saturating_add(old_exp.byte_len());
                    if matches!(old_exp.w1, Ds41LinearWeight::Ih4Swar { .. })
                        && matches!(old_exp.w2, Ds41LinearWeight::Ih4Swar { .. })
                        && matches!(old_exp.w3, Ds41LinearWeight::Ih4Swar { .. })
                    {
                        let nb = old_exp.byte_len();
                        new_bytes = new_bytes.saturating_add(nb);
                        new_used = new_used.saturating_add(nb);
                        continue;
                    }
                    let w1 = quantize_linear_to_ih4_swar(&old_exp.w1, routed_w13_rate, group_size)?;
                    let w2 = quantize_linear_to_ih4_swar(&old_exp.w2, routed_w2_rate, group_size)?;
                    let w3 = quantize_linear_to_ih4_swar(&old_exp.w3, routed_w13_rate, group_size)?;
                    let exp = Arc::new(Ds41ExpertWeights { w1, w2, w3 });
                    let nb = exp.byte_len();
                    new_bytes = new_bytes.saturating_add(nb);
                    new_used = new_used.saturating_add(nb);
                    lru.map.insert(k, exp);
                }
            }
            lru.used_bytes = new_used;
        }
        Ok((old_bytes, new_bytes))
    }

    /// Requantizes the cached `lm_head` in-place to zero-copy UMA `Ih4Swar` (`tv.ds_ih4_swar_v1`),
    /// returning `(old_bytes, new_bytes)`.
    pub fn requantize_lm_head_to_ih4(
        &self,
        rate: Ih4Rate,
        group_size: usize,
    ) -> CoreResult<(usize, usize)> {
        let cur = self.load_lm_head()?;
        let old_bytes = cur.byte_len();
        let q = Arc::new(quantize_linear_to_ih4_swar(&cur, rate, group_size)?);
        let new_bytes = q.byte_len();
        if let Ok(mut g) = self.lm_head.lock() {
            *g = Some(q);
        }
        Ok((old_bytes, new_bytes))
    }

    pub fn load_lm_head(&self) -> CoreResult<Arc<Ds41LinearWeight>> {
        if let Ok(g) = self.lm_head.lock()
            && let Some(ref v) = *g
        {
            return Ok(Arc::clone(v));
        }
        let prefix = if self.has_tensor("head.weight") {
            "head"
        } else {
            "lm_head"
        };
        let w = Arc::new(self.load_linear(prefix)?);
        if let Ok(mut g) = self.lm_head.lock() {
            *g = Some(Arc::clone(&w));
        }
        Ok(w)
    }
}

fn dequant_engram_row_256(w_fp8: &[u8], s_ue8m0: &[u8], dst: &mut [f32]) {
    for (g, &s_byte) in s_ue8m0.iter().enumerate().take(8) {
        let scale = ue8m0_to_f32(s_byte);
        let base = g * 32;
        for j in 0..32 {
            let val = fp8_e4m3_to_f32(w_fp8[base + j]) * scale;
            dst[base + j] = bf16_to_f32(f32_to_bf16(val));
        }
    }
}

fn decode_bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.as_chunks::<2>().0 {
        out.push(bf16_to_f32(u16::from_le_bytes(*c)));
    }
    out
}

fn decode_f32_bytes(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*c));
    }
    out
}

fn hf_read_exact_at_into(
    cache: &Mutex<HashMap<PathBuf, Arc<File>>>,
    path: &Path,
    offset: u64,
    out: &mut [u8],
) -> CoreResult<()> {
    if out.is_empty() {
        return Ok(());
    }
    let file = {
        let mut map = cache.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "hf_read_exact_at_into",
                "file cache lock poisoned",
            )
        })?;
        if let Some(f) = map.get(path) {
            Arc::clone(f)
        } else {
            if map.len() >= 64 {
                map.clear();
            }
            let f =
                Arc::new(File::open(path).map_err(|err| {
                    CoreError::IoError(format!("open `{}`: {err}", path.display()))
                })?);
            map.insert(path.to_path_buf(), Arc::clone(&f));
            f
        }
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(out, offset).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "hf_read_exact_at_into",
                format!(
                    "pread `{}` @ {offset} len {}: {err}",
                    path.display(),
                    out.len()
                ),
            )
        })?;
    }
    #[cfg(not(unix))]
    {
        let mut f = File::open(path)
            .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", path.display())))?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|err| CoreError::IoError(format!("seek `{}`: {err}", path.display())))?;
        f.read_exact(out).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "hf_read_exact_at_into",
                format!("read `{}` @ {offset}: {err}", path.display()),
            )
        })?;
    }
    Ok(())
}

/// Multi-threaded parallel quantization of any [`Ds41LinearWeight`] into zero-copy UMA
/// `Ds41LinearWeight::Ih4Swar` (`tv.ds_ih4_swar_v1`) at exact half-bit rate `rate`.
pub fn quantize_linear_to_ih4_swar(
    w: &Ds41LinearWeight,
    rate: Ih4Rate,
    group_size: usize,
) -> CoreResult<Ds41LinearWeight> {
    if let Ds41LinearWeight::Ih4Swar { .. } = w {
        return Ok(w.clone());
    }
    let rows = w.rows();
    let cols = w.cols();
    if rows == 0 || cols == 0 || !cols.is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quantize_linear_to_ih4_swar",
            format!("IH-4 SWAR requires cols % 4 == 0, got [{rows}, {cols}]"),
        ));
    }
    let n_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(16)
        .min(rows);
    let chunk_rows = rows.div_ceil(n_threads);
    let parts: Vec<CoreResult<(Vec<u32>, Vec<u8>)>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let r0 = t * chunk_rows;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + chunk_rows).min(rows);
            handles.push(s.spawn(move || -> CoreResult<(Vec<u32>, Vec<u8>)> {
                let nr = r1 - r0;
                let mut f32_chunk = vec![0.0_f32; nr * cols];
                dequant_linear_rows_f32(w, r0, r1, &mut f32_chunk)?;
                let qm =
                    QuantWeightMatrix::encode_ih4_swar(&f32_chunk, nr, cols, rate, group_size)?;
                if let QuantWeightMatrix::Ih4Swar {
                    swar_words,
                    scales_f16_le,
                    ..
                } = qm
                {
                    Ok((swar_words, scales_f16_le))
                } else {
                    Err(CoreError::InvalidLayout("unexpected non-Ih4Swar encode"))
                }
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(CoreError::IoError("ih4 quantizer worker panicked".into()))
                })
            })
            .collect()
    });

    let mut total_words = 0_usize;
    let mut total_scales = 0_usize;
    let mut unwrapped = Vec::with_capacity(parts.len());
    for p in parts {
        let (ws, sc) = p?;
        total_words += ws.len();
        total_scales += sc.len();
        unwrapped.push((ws, sc));
    }
    let mut all_words = Vec::with_capacity(total_words);
    let mut all_scales = Vec::with_capacity(total_scales);
    for (ws, sc) in unwrapped {
        all_words.extend_from_slice(&ws);
        all_scales.extend_from_slice(&sc);
    }
    Ok(Ds41LinearWeight::Ih4Swar {
        rows,
        cols,
        group_size,
        bits_per_4: rate.bits_per_4(),
        swar_words: Ds41WeightBuf::from_u32_slice(&all_words)?,
        scales: Ds41WeightBuf::from_bytes(&all_scales)?,
    })
}

fn dequant_linear_rows_f32(
    w: &Ds41LinearWeight,
    r0: usize,
    r1: usize,
    dst: &mut [f32],
) -> CoreResult<()> {
    match w {
        Ds41LinearWeight::Fp8Block32 {
            cols,
            weights,
            scales,
            ..
        } => {
            let wb = weights.as_bytes();
            let sb = scales.as_bytes();
            let s_cols = cols.div_ceil(32);
            for r in r0..r1 {
                let sr = r / 32;
                let w_row = &wb[r * cols..(r + 1) * cols];
                let s_row = &sb[sr * s_cols..(sr + 1) * s_cols];
                let out = &mut dst[(r - r0) * cols..(r - r0 + 1) * cols];
                for c in 0..*cols {
                    out[c] = fp8_e4m3_to_f32(w_row[c]) * ue8m0_to_f32(s_row[c / 32]);
                }
            }
            Ok(())
        }
        Ds41LinearWeight::Mxfp4 {
            cols,
            i8_packed,
            scales,
            ..
        } => {
            let pb = i8_packed.as_bytes();
            let sb = scales.as_bytes();
            let p_cols = cols / 2;
            let s_cols = cols.div_ceil(32);
            for r in r0..r1 {
                let w_row = &pb[r * p_cols..(r + 1) * p_cols];
                let s_row = &sb[r * s_cols..(r + 1) * s_cols];
                let out = &mut dst[(r - r0) * cols..(r - r0 + 1) * cols];
                for (j, &byte) in w_row.iter().enumerate().take(p_cols) {
                    let c0 = j * 2;
                    let sc = ue8m0_to_f32(s_row[c0 / 32]);
                    out[c0] = fp4_e2m1_to_f32(byte & 0x0F) * sc;
                    out[c0 + 1] = fp4_e2m1_to_f32((byte >> 4) & 0x0F) * sc;
                }
            }
            Ok(())
        }
        Ds41LinearWeight::Bf16 { cols, data, .. } => {
            let u16s = data.as_u16_slice();
            for r in r0..r1 {
                let w_row = &u16s[r * cols..(r + 1) * cols];
                let out = &mut dst[(r - r0) * cols..(r - r0 + 1) * cols];
                for c in 0..*cols {
                    out[c] = bf16_to_f32(w_row[c]);
                }
            }
            Ok(())
        }
        Ds41LinearWeight::F32 { cols, data, .. } => {
            dst.copy_from_slice(&data[r0 * cols..r1 * cols]);
            Ok(())
        }
        other => Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "dequant_linear_rows_f32",
            format!(
                "unsupported source weight for IH-4 requant ({}x{})",
                other.rows(),
                other.cols()
            ),
        )),
    }
}
