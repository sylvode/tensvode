//! Unified lazy/streaming weight provider for DeepSeek-V4.1-Flash-1214 supporting both:
//! - `R0`: Direct multi-shard HuggingFace SafeTensors (`pread` / offset reads, zero whole-shard RAM)
//! - `R1`/`R3`+: Sealed `TVQPACK` v1.0 packages (4 MiB shard Merkle proofs + `tv.engram.pages.v1`
//!   4 KiB / 16 KiB small-page Merkle-verified SSD Engram gathers + `TVRQ` requantized experts)
//!
//! Designed for 128 GB Apple Silicon UMA: fixed layer weights (~19 GB on 40L) load on demand,
//! routed experts (287 GB across 384 experts x 40 layers) stream through a byte-budgeted LRU
//! cache, and the 205 GB L1/L14 Engram tables stay strictly on SSD with O(1) per-row gather.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    QuantWeightMatrix, bf16_to_f32, f32_to_bf16, fp8_e4m3_to_f32, ue8m0_to_f32,
};
use tensvode_quant_pack::{
    ENGRAM_ROW_BYTES, ENGRAM_WEIGHT_ROW_BYTES, SegmentRecord, VerifiedPackageHandle,
};

use crate::artifact_tvqpack_binder::default_tvqpack_capabilities;
use crate::ds41_real_config::Ds41RealConfig;
use crate::quant_pipeline_bridge::{
    IndexedSafeTensor, TVQPACK_TENSOR_CATALOG_KEY, TvqTensorCatalog, TvqTensorCatalogEntry,
    decode_tvrq_blob, scan_safetensors_dir_streaming,
};

/// Default routed-expert LRU cache budget (`32 GiB`, safely leaving headroom on 128 GB UMA).
const DEFAULT_EXPERT_CACHE_BYTES: usize = 32 * 1024 * 1024 * 1024;
/// Default fixed-layer cache count (40 layers = ~19 GB on full DS4.1; configurable via env).
const DEFAULT_FIXED_LAYER_CACHE_COUNT: usize = 48;

/// Uniform linear projection weight representation decoded lazily from SafeTensors or `TVQPACK`.
#[derive(Clone, Debug)]
pub enum Ds41LinearWeight {
    /// DeepSeek-V4.1 native 2D `32x32` `FP8 E4M3FN` weights + `UE8M0` direct scales.
    Fp8Block32 {
        rows: usize,
        cols: usize,
        weights: Vec<u8>,
        scales: Vec<u8>,
    },
    /// DeepSeek-V4.1 native `MXFP4` (`I8 [rows, cols/2]` + `UE8M0 [rows, cols/32]`).
    Mxfp4 {
        rows: usize,
        cols: usize,
        i8_packed: Vec<u8>,
        scales: Vec<u8>,
    },
    /// Unquantized `BF16` row-major `[rows, cols]` stored as raw IEEE-754 BF16 `u16`s.
    Bf16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    /// Unquantized `F32` row-major `[rows, cols]`.
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    /// Requantized `TVRQ` weight matrix (`tv.ds_ih4_swar_v1`, `tv.ds_pair_v1`, etc.).
    QuantMatrix(QuantWeightMatrix),
}

impl Ds41LinearWeight {
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::Fp8Block32 { rows, .. }
            | Self::Mxfp4 { rows, .. }
            | Self::Bf16 { rows, .. }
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
            Self::Bf16 { data, .. } => data.len() * 2,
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

/// Hyper-Connection weights for one sublayer (`attn` or `ffn`).
#[derive(Clone, Debug)]
pub struct Ds41HcWeights {
    pub fn_w: Vec<f32>,
    pub base: [f32; 24],
    pub scale: [f32; 3],
}

/// All fixed (non-routed-expert) weights for one DeepSeek-V4.1 backbone layer.
#[derive(Clone, Debug)]
pub struct Ds41LayerFixedWeights {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub hc_attn: Ds41HcWeights,
    pub hc_ffn: Ds41HcWeights,
    pub attn_sink: Vec<f32>,
    pub wq_a: Ds41LinearWeight,
    pub q_norm: Vec<f32>,
    pub wq_b: Ds41LinearWeight,
    pub wkv: Ds41LinearWeight,
    pub kv_norm: Vec<f32>,
    /// Block-diagonal `wo_a` dequantized to BF16 (`[o_groups, o_lora_rank, group_in]`) matching `convert.py`.
    pub wo_a_bf16: Vec<u16>,
    pub wo_a_group_in: usize,
    pub wo_b: Ds41LinearWeight,
    pub compressor: Option<Ds41CompressorWeights>,
    pub indexer: Option<Ds41IndexerWeights>,
    pub gate_weight: Ds41LinearWeight,
    pub gate_bias: Vec<f32>,
    pub gate_bias_vl: Option<Vec<f32>>,
    pub shared_w1: Ds41LinearWeight,
    pub shared_w2: Ds41LinearWeight,
    pub shared_w3: Ds41LinearWeight,
    pub engram: Option<Ds41EngramResidentWeights>,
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
}

struct TvqBackendState {
    handle: Mutex<VerifiedPackageHandle>,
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
    expert_cache: Mutex<ExpertLruCache>,
    final_norm: Mutex<Option<Arc<Vec<f32>>>>,
    lm_head: Mutex<Option<Arc<Ds41LinearWeight>>>,
    verified_bytes_read: Mutex<usize>,
    engram_rows_read: Mutex<usize>,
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
        Ok(Some(Self::from_storage(
            WeightStorage::Tvq(Box::new(TvqBackendState {
                handle: Mutex::new(handle),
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
            expert_cache: Mutex::new(ExpertLruCache::new(budget_bytes)),
            final_norm: Mutex::new(None),
            lm_head: Mutex::new(None),
            verified_bytes_read: Mutex::new(0),
            engram_rows_read: Mutex::new(0),
        }
    }

    #[must_use]
    pub const fn is_tvqpack(&self) -> bool {
        matches!(self.storage, WeightStorage::Tvq(_))
    }

    #[must_use]
    pub fn stats(&self) -> (usize, usize) {
        let wb = self.verified_bytes_read.lock().map(|g| *g).unwrap_or(0);
        let er = self.engram_rows_read.lock().map(|g| *g).unwrap_or(0);
        (wb, er)
    }

    fn record_bytes(&self, n: usize) {
        if let Ok(mut g) = self.verified_bytes_read.lock() {
            *g = g.saturating_add(n);
        }
    }

    fn has_tensor(&self, name: &str) -> bool {
        match &self.storage {
            WeightStorage::Hf(hf) => hf.tensors.contains_key(name),
            WeightStorage::Tvq(tvq) => tvq.catalog.contains_key(name),
        }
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
                let bytes =
                    hf_read_exact_at(&hf.open_files, &shard_path, meta.file_offset, meta.byte_len)?;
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

    /// Reads one embedding row (`[hidden_size]` BF16 -> FP32) without loading the full table.
    pub fn read_embed_row(&self, token_id: u32) -> CoreResult<Vec<f32>> {
        let tid = (token_id as usize).min(self.cfg.vocab_size.saturating_sub(1));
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
                hf_read_exact_at(
                    &hf.open_files,
                    &shard_path,
                    meta.file_offset + row_off,
                    row_bytes,
                )?
            }
            WeightStorage::Tvq(tvq) => {
                let key = if tvq.records_by_key.contains_key("embed.weight") {
                    "embed.weight"
                } else {
                    "embed_tokens.weight"
                };
                let rec = tvq.records_by_key.get(key).ok_or_else(|| {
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
        Ok(decode_bf16_bytes_to_f32(&raw))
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
        let (dtype, shape, w_bytes) = self.read_raw_tensor(&w_name)?;
        match dtype.as_str() {
            "TVRQ" => {
                let mat = decode_tvrq_blob(&w_bytes)?;
                Ok(Ds41LinearWeight::QuantMatrix(mat))
            }
            "F8_E4M3" => {
                if shape.len() != 2 {
                    return Err(CoreError::InvalidLayout("FP8 weight must be 2D"));
                }
                let (rows, cols) = (shape[0] as usize, shape[1] as usize);
                let (_sd, _ss, s_bytes) = self.read_raw_tensor(&s_name)?;
                Ok(Ds41LinearWeight::Fp8Block32 {
                    rows,
                    cols,
                    weights: w_bytes,
                    scales: s_bytes,
                })
            }
            "I8" => {
                if shape.len() != 2 {
                    return Err(CoreError::InvalidLayout("MXFP4 I8 weight must be 2D"));
                }
                let (rows, cols) = (shape[0] as usize, (shape[1] as usize) * 2);
                let (_sd, _ss, s_bytes) = self.read_raw_tensor(&s_name)?;
                Ok(Ds41LinearWeight::Mxfp4 {
                    rows,
                    cols,
                    i8_packed: w_bytes,
                    scales: s_bytes,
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
                    data: decode_u16_bytes(&w_bytes),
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
                    data: decode_f32_bytes(&w_bytes),
                })
            }
            other => Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "Ds41WeightProvider::load_linear",
                format!("unsupported linear weight dtype `{other}` on `{w_name}`"),
            )),
        }
    }

    fn load_hc(&self, layer_id: usize, sub: &str) -> CoreResult<Ds41HcWeights> {
        let fn_w = self.load_f32_vec(&format!("layers.{layer_id}.hc_{sub}_fn"))?;
        let base_v = self.load_f32_vec(&format!("layers.{layer_id}.hc_{sub}_base"))?;
        let scale_v = self.load_f32_vec(&format!("layers.{layer_id}.hc_{sub}_scale"))?;
        if base_v.len() != 24 || scale_v.len() != 3 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41WeightProvider::load_hc",
                format!("unexpected HC base/scale length on layer {layer_id}"),
            ));
        }
        let mut base = [0.0_f32; 24];
        base.copy_from_slice(&base_v);
        let mut scale = [0.0_f32; 3];
        scale.copy_from_slice(&scale_v);
        Ok(Ds41HcWeights { fn_w, base, scale })
    }

    /// Loads (or returns cached) all fixed weights for `layer_id`.
    pub fn load_layer_fixed(&self, layer_id: usize) -> CoreResult<Arc<Ds41LayerFixedWeights>> {
        if let Ok(g) = self.layer_cache.lock()
            && let Some(cached) = g.get(&layer_id)
        {
            return Ok(Arc::clone(cached));
        }

        let p = format!("layers.{layer_id}");
        let attn_norm = self.load_f32_vec(&format!("{p}.attn_norm.weight"))?;
        let ffn_norm = self.load_f32_vec(&format!("{p}.ffn_norm.weight"))?;
        let hc_attn = self.load_hc(layer_id, "attn")?;
        let hc_ffn = self.load_hc(layer_id, "ffn")?;
        let attn_sink = self.load_f32_vec(&format!("{p}.attn.attn_sink"))?;
        let wq_a = self.load_linear(&format!("{p}.attn.wq_a"))?;
        let q_norm = self.load_f32_vec(&format!("{p}.attn.q_norm.weight"))?;
        let wq_b = self.load_linear(&format!("{p}.attn.wq_b"))?;
        let wkv = self.load_linear(&format!("{p}.attn.wkv"))?;
        let kv_norm = self.load_f32_vec(&format!("{p}.attn.kv_norm.weight"))?;

        // Convert `wo_a` to BF16 exactly as `inference/convert.py` does (lines 157-173).
        let wo_a_raw = self.load_linear(&format!("{p}.attn.wo_a"))?;
        let wo_a_group_in = wo_a_raw.cols();
        let wo_a_bf16 = dequant_linear_to_bf16(&wo_a_raw)?;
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

        let arc = Arc::new(Ds41LayerFixedWeights {
            attn_norm,
            ffn_norm,
            hc_attn,
            hc_ffn,
            attn_sink,
            wq_a,
            q_norm,
            wq_b,
            wkv,
            kv_norm,
            wo_a_bf16,
            wo_a_group_in,
            wo_b,
            compressor,
            indexer,
            gate_weight,
            gate_bias,
            gate_bias_vl,
            shared_w1,
            shared_w2,
            shared_w3,
            engram,
        });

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
        let base = format!("layers.{layer_id}.ffn.experts.{expert_id}");
        let w1 = self.load_linear(&format!("{base}.w1"))?;
        let w2 = self.load_linear(&format!("{base}.w2"))?;
        let w3 = self.load_linear(&format!("{base}.w3"))?;
        let arc = Arc::new(Ds41ExpertWeights { w1, w2, w3 });
        if let Ok(mut lru) = self.expert_cache.lock() {
            lru.insert((layer_id, expert_id), Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Gathers and dequantizes Engram rows `[row_ids.len(), 256]` directly from SSD
    /// (`R0`: O(1) `pread` of 256 B weight + 8 B scale; `R1`+: small-page Merkle-verified gather).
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
                for (i, &rid) in row_ids.iter().enumerate() {
                    let safe_rid = rid % (*row_count).max(1);
                    let w_raw = hf_read_exact_at(
                        &hf.open_files,
                        w_path,
                        w_off + safe_rid * ENGRAM_WEIGHT_ROW_BYTES,
                        ENGRAM_WEIGHT_ROW_BYTES,
                    )?;
                    let s_raw = hf_read_exact_at(&hf.open_files, s_path, s_off + safe_rid * 8, 8)?;
                    self.record_bytes(w_raw.len() + s_raw.len());
                    dequant_engram_row_256(
                        &w_raw,
                        &s_raw,
                        &mut out[i * head_dim..(i + 1) * head_dim],
                    );
                }
            }
            WeightStorage::Tvq(tvq) => {
                let gathered = {
                    let h = tvq.handle.lock().map_err(|_| {
                        CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "Ds41WeightProvider::gather_engram_rows",
                            "TVQPACK handle lock poisoned",
                        )
                    })?;
                    let Some(tbl) = h
                        .manifest()
                        .engram_page_tables
                        .iter()
                        .find(|t| t.layer_id == lid)
                    else {
                        return Ok(out);
                    };
                    let safe_ids: Vec<u64> =
                        row_ids.iter().map(|&r| r % tbl.row_count.max(1)).collect();
                    h.gather_verified_engram_rows(lid, &safe_ids)?
                };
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
        if let Ok(mut g) = self.engram_rows_read.lock() {
            *g = g.saturating_add(row_ids.len());
        }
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

fn dequant_linear_to_bf16(w: &Ds41LinearWeight) -> CoreResult<Vec<u16>> {
    match w {
        Ds41LinearWeight::Bf16 { data, .. } => Ok(data.clone()),
        Ds41LinearWeight::F32 { data, .. } => Ok(data.iter().map(|&v| f32_to_bf16(v)).collect()),
        Ds41LinearWeight::Fp8Block32 {
            rows,
            cols,
            weights,
            scales,
        } => {
            let s_cols = cols.div_ceil(32);
            let mut out = vec![0_u16; rows * cols];
            for r in 0..*rows {
                let sr = r / 32;
                for c in 0..*cols {
                    let s = ue8m0_to_f32(scales[sr * s_cols + (c / 32)]);
                    let v = fp8_e4m3_to_f32(weights[r * cols + c]) * s;
                    out[r * cols + c] = f32_to_bf16(v);
                }
            }
            Ok(out)
        }
        other => Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "dequant_linear_to_bf16",
            format!(
                "unsupported wo_a weight variant ({}x{})",
                other.rows(),
                other.cols()
            ),
        )),
    }
}

fn decode_u16_bytes(bytes: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes(*c));
    }
    out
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

fn hf_read_exact_at(
    cache: &Mutex<HashMap<PathBuf, Arc<File>>>,
    path: &Path,
    offset: u64,
    byte_len: u64,
) -> CoreResult<Vec<u8>> {
    let file = {
        let mut map = cache.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "hf_read_exact_at",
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

    let mut out = vec![0_u8; byte_len as usize];
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(&mut out, offset).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "hf_read_exact_at",
                format!(
                    "pread `{}` @ {offset} len {byte_len}: {err}",
                    path.display()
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
        f.read_exact(&mut out).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "hf_read_exact_at",
                format!("read `{}` @ {offset}: {err}", path.display()),
            )
        })?;
    }
    Ok(out)
}
