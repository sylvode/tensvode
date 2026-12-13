//! Multi-shard header-only GGUF v2/v3 reader (`ShardedGgufReader`) supporting single `.gguf`
//! files and multi-shard directories (`*-00001-of-NNNNN.gguf`) without expanding weight payloads
//! into memory.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult};

use crate::kquants::{decode_ggml_bytes_to_f32, ggml_tensor_byte_len};
use crate::tokenizer::GgufEmbeddedTokenizer;
use crate::{
    GgufHeaderSummary, GgufModelHyperparams, GgufValue, MAX_GGUF_DIMS, MAX_GGUF_KV_COUNT,
    MAX_GGUF_STRING_BYTES, MAX_GGUF_TENSORS, array_len_cap_for_key, extract_hyperparams_from_parts,
    gguf_value_as_f32, gguf_value_as_usize,
};

/// Architecture-specific metadata for `general.architecture == "inkling2_loop"` GGUF models.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LoopMetadata {
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub expert_feed_forward_length: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub head_count: Vec<usize>,
    pub head_count_kv: Vec<usize>,
    pub key_length: usize,
    pub value_length: usize,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub relative_length: usize,
    pub relative_extent: usize,
    pub qk_clip: f32,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub shortconv_l_cache: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_gate_rank: usize,
    pub loop_varying: bool,
    pub attn_res_block_size: usize,
    pub final_logit_softcapping: f32,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub vocab_size: usize,
    pub vocab_size_unpadded: usize,
}

impl Inkling2LoopMetadata {
    /// Parses and validates all `inkling2_loop.*` keys from a GGUF metadata map.
    pub fn from_metadata(metadata: &BTreeMap<String, GgufValue>) -> CoreResult<Self> {
        match metadata.get("general.architecture") {
            Some(GgufValue::Str(arch)) if arch == "inkling2_loop" => {}
            _ => {
                return Err(CoreError::Config(
                    "expected general.architecture == \"inkling2_loop\" in GGUF metadata",
                ));
            }
        }

        let req_usize = |suffix: &str| -> CoreResult<usize> {
            let key = format!("inkling2_loop.{suffix}");
            metadata
                .get(&key)
                .and_then(gguf_value_as_usize)
                .filter(|&v| v > 0)
                .ok_or(CoreError::Config(
                    "missing or invalid required positive integer in inkling2_loop metadata",
                ))
        };

        let opt_usize_any = |suffix: &str, default: usize| -> usize {
            let key = format!("inkling2_loop.{suffix}");
            metadata
                .get(&key)
                .and_then(gguf_value_as_usize)
                .unwrap_or(default)
        };

        let opt_f32 = |suffix: &str, default: f32| -> CoreResult<f32> {
            let key = format!("inkling2_loop.{suffix}");
            match metadata.get(&key) {
                Some(v) => gguf_value_as_f32(v)
                    .filter(|x| x.is_finite())
                    .ok_or(CoreError::Config(
                        "invalid or non-finite float in inkling2_loop metadata",
                    )),
                None => Ok(default),
            }
        };

        let req_layer_usize_vec = |suffix: &str, block_count: usize| -> CoreResult<Vec<usize>> {
            let key = format!("inkling2_loop.{suffix}");
            match metadata.get(&key) {
                Some(GgufValue::Array(arr)) => {
                    if arr.len() != block_count {
                        return Err(CoreError::Config(
                            "inkling2_loop per-layer integer array length mismatch with block_count",
                        ));
                    }
                    let mut out = Vec::with_capacity(block_count);
                    for item in arr {
                        let v = gguf_value_as_usize(item).filter(|&n| n > 0).ok_or(
                            CoreError::Config(
                                "invalid per-layer head count in inkling2_loop metadata",
                            ),
                        )?;
                        out.push(v);
                    }
                    Ok(out)
                }
                Some(scalar) => {
                    let v =
                        gguf_value_as_usize(scalar)
                            .filter(|&n| n > 0)
                            .ok_or(CoreError::Config(
                                "invalid scalar head count in inkling2_loop metadata",
                            ))?;
                    Ok(vec![v; block_count])
                }
                None => Err(CoreError::Config(
                    "missing attention head count in inkling2_loop metadata",
                )),
            }
        };

        let block_count = req_usize("block_count")?;
        let context_length = req_usize("context_length")?;
        let embedding_length = req_usize("embedding_length")?;
        let feed_forward_length = req_usize("feed_forward_length")?;
        let expert_feed_forward_length =
            opt_usize_any("expert_feed_forward_length", feed_forward_length);
        let expert_count = opt_usize_any("expert_count", 0);
        let expert_used_count = opt_usize_any("expert_used_count", 0);
        let head_count = req_layer_usize_vec("attention.head_count", block_count)?;
        let head_count_kv = req_layer_usize_vec("attention.head_count_kv", block_count)?;
        for (&hq, &hkv) in head_count.iter().zip(head_count_kv.iter()) {
            if hkv == 0 || hq % hkv != 0 {
                return Err(CoreError::Config(
                    "inkling2_loop head_count must be divisible by head_count_kv",
                ));
            }
        }
        let key_length = req_usize("attention.key_length")?;
        let value_length = opt_usize_any("attention.value_length", key_length);
        let rms_norm_eps = opt_f32("attention.layer_norm_rms_epsilon", 1e-6)?;
        let sliding_window = opt_usize_any("attention.sliding_window", 0);
        let sliding_window_pattern =
            match metadata.get("inkling2_loop.attention.sliding_window_pattern") {
                Some(GgufValue::Array(arr)) => {
                    if arr.len() != block_count {
                        return Err(CoreError::Config(
                            "inkling2_loop sliding_window_pattern length mismatch with block_count",
                        ));
                    }
                    let mut pat = Vec::with_capacity(block_count);
                    for item in arr {
                        match item {
                            GgufValue::Bool(b) => pat.push(*b),
                            _ => {
                                return Err(CoreError::Config(
                                    "inkling2_loop sliding_window_pattern contains non-bool entry",
                                ));
                            }
                        }
                    }
                    pat
                }
                Some(_) => {
                    return Err(CoreError::Config(
                        "inkling2_loop sliding_window_pattern must be a bool array",
                    ));
                }
                None => vec![false; block_count],
            };
        let relative_length = opt_usize_any("attention.relative_length", 0);
        let relative_extent = opt_usize_any("attention.relative_extent", 0);
        let qk_clip = opt_f32("attention.qk_clip", 0.0)?;
        let relative_clip = opt_f32("attention.relative_clip", 0.0)?;
        let log_scale_floor = opt_usize_any("attention.log_scale_floor", 0);
        let log_scale_alpha = opt_f32("attention.log_scale_alpha", 0.0)?;
        let shortconv_l_cache = opt_usize_any("shortconv.l_cache", 0);
        let loop_start = opt_usize_any("loop.start", 0);
        let loop_end = opt_usize_any("loop.end", block_count);
        let loop_count = opt_usize_any("loop.count", 1);
        let loop_gate_rank = opt_usize_any("loop.gate_rank", 0);
        if loop_start > loop_end || loop_end > block_count || loop_count == 0 {
            return Err(CoreError::Config(
                "invalid inkling2_loop loop.start/loop.end/loop.count range",
            ));
        }
        let loop_varying = match metadata.get("inkling2_loop.loop.varying") {
            Some(GgufValue::Bool(b)) => *b,
            Some(_) => {
                return Err(CoreError::Config(
                    "inkling2_loop.loop.varying must be a bool",
                ));
            }
            None => false,
        };
        let attn_res_block_size = opt_usize_any("attn_res.block_size", 0);
        let final_logit_softcapping = opt_f32("final_logit_softcapping", 0.0)?;
        let expert_weights_scale = opt_f32("expert_weights_scale", 1.0)?;
        let situ_beta = opt_f32("activation.situ_beta", 1.0)?;
        let situ_linear_beta = opt_f32("activation.situ_linear_beta", 1.0)?;
        let vocab_size = req_usize("vocab_size")?;
        let vocab_size_unpadded = opt_usize_any("vocab_size_unpadded", vocab_size);

        Ok(Self {
            block_count,
            context_length,
            embedding_length,
            feed_forward_length,
            expert_feed_forward_length,
            expert_count,
            expert_used_count,
            head_count,
            head_count_kv,
            key_length,
            value_length,
            rms_norm_eps,
            sliding_window,
            sliding_window_pattern,
            relative_length,
            relative_extent,
            qk_clip,
            relative_clip,
            log_scale_floor,
            log_scale_alpha,
            shortconv_l_cache,
            loop_start,
            loop_end,
            loop_count,
            loop_gate_rank,
            loop_varying,
            attn_res_block_size,
            final_logit_softcapping,
            expert_weights_scale,
            situ_beta,
            situ_linear_beta,
            vocab_size,
            vocab_size_unpadded,
        })
    }
}

/// Maximum supported GGUF header + tensor directory size per shard (64 MiB).
pub const MAX_GGUF_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Exact byte-addressed location of a tensor inside a single or multi-shard GGUF artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardedTensorLocation {
    pub shard_idx: usize,
    pub dims: Vec<usize>,
    pub ggml_type: u32,
    pub file_byte_offset: u64,
    pub byte_len: usize,
}

#[derive(Debug)]
struct ShardHandle {
    #[allow(dead_code)]
    path: PathBuf,
    file: File,
    #[allow(dead_code)]
    file_len: u64,
    #[allow(dead_code)]
    alignment: usize,
    #[allow(dead_code)]
    data_section_offset: u64,
}

struct ParsedShardHeader {
    path: PathBuf,
    file: File,
    file_len: u64,
    split_no: Option<usize>,
    alignment: usize,
    data_section_offset: u64,
    metadata: BTreeMap<String, GgufValue>,
    tensors: Vec<ShardTensorEntry>,
}

struct ShardTensorEntry {
    name: String,
    dims: Vec<usize>,
    ggml_type: u32,
    file_byte_offset: u64,
    byte_len: usize,
}

/// Header-only GGUF v2/v3 reader indexing single files or multi-shard directories on demand.
#[derive(Debug)]
pub struct ShardedGgufReader {
    shards: Vec<ShardHandle>,
    metadata: BTreeMap<String, GgufValue>,
    tensors: BTreeMap<String, ShardedTensorLocation>,
}

impl ShardedGgufReader {
    /// Opens a single `.gguf` file or a directory containing sharded `.gguf` files,
    /// parsing only headers and tensor directories without reading tensor payload bytes.
    pub fn open(path: &Path) -> CoreResult<Self> {
        Self::open_with_payload_validation(path, true)
    }

    /// Opens a single GGUF file, header dump (`.hdr`), or sharded directory for header,
    /// metadata, and tokenizer inspection without requiring full tensor payload bytes on disk.
    pub fn open_header_only(path: &Path) -> CoreResult<Self> {
        Self::open_with_payload_validation(path, false)
    }

    fn open_with_payload_validation(
        path: &Path,
        validate_payload_bounds: bool,
    ) -> CoreResult<Self> {
        let shard_paths = discover_shard_paths(path)?;
        let mut parsed_shards = Vec::with_capacity(shard_paths.len());
        for shard_path in shard_paths {
            parsed_shards.push(parse_shard_header_only(
                &shard_path,
                validate_payload_bounds,
            )?);
        }

        // Sort by `split.no` when present, breaking ties by filename.
        parsed_shards.sort_by(|a, b| {
            let a_key = (
                a.split_no.unwrap_or(usize::MAX),
                a.path.file_name().map(std::ffi::OsStr::to_os_string),
            );
            let b_key = (
                b.split_no.unwrap_or(usize::MAX),
                b.path.file_name().map(std::ffi::OsStr::to_os_string),
            );
            a_key.cmp(&b_key)
        });

        let mut seen_splits = BTreeSet::new();
        for shard in &parsed_shards {
            if let Some(split_no) = shard.split_no {
                if !seen_splits.insert(split_no) {
                    return Err(CoreError::ArtifactCorrupted(
                        "duplicate split.no across GGUF shards",
                    ));
                }
            }
        }

        let mut merged_metadata = BTreeMap::new();
        let mut shards = Vec::with_capacity(parsed_shards.len());
        let mut tensors = BTreeMap::new();

        for (shard_idx, shard) in parsed_shards.into_iter().enumerate() {
            if shard_idx == 0 {
                merged_metadata = shard.metadata;
            } else {
                for (k, v) in shard.metadata {
                    if !k.starts_with("split.") {
                        merged_metadata.entry(k).or_insert(v);
                    }
                }
            }

            for entry in shard.tensors {
                if tensors
                    .insert(
                        entry.name,
                        ShardedTensorLocation {
                            shard_idx,
                            dims: entry.dims,
                            ggml_type: entry.ggml_type,
                            file_byte_offset: entry.file_byte_offset,
                            byte_len: entry.byte_len,
                        },
                    )
                    .is_some()
                {
                    return Err(CoreError::ArtifactCorrupted(
                        "duplicate tensor name across GGUF shards",
                    ));
                }
            }

            shards.push(ShardHandle {
                path: shard.path,
                file: shard.file,
                file_len: shard.file_len,
                alignment: shard.alignment,
                data_section_offset: shard.data_section_offset,
            });
        }

        Ok(Self {
            shards,
            metadata: merged_metadata,
            tensors,
        })
    }

    /// Returns the number of indexed GGUF shards.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Returns the total number of indexed tensors across all shards.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Returns the shard location metadata for a tensor by name.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<&ShardedTensorLocation> {
        self.tensors.get(name)
    }

    /// Returns an iterator over all indexed tensor names.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Returns the merged GGUF header metadata map.
    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, GgufValue> {
        &self.metadata
    }

    /// Reads only the exact quantized or dense wire bytes of `name` directly from its shard file.
    pub fn read_tensor_raw_bytes(&self, name: &str) -> CoreResult<Vec<u8>> {
        let loc = self.tensors.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested GGUF tensor missing from sharded index",
        ))?;
        let shard = self
            .shards
            .get(loc.shard_idx)
            .ok_or(CoreError::ArtifactCorrupted(
                "invalid shard index in GGUF tensor table",
            ))?;

        let mut buf = vec![0_u8; loc.byte_len];
        read_exact_at_offset(shard, loc.file_byte_offset, &mut buf)?;
        Ok(buf)
    }

    /// Resolves `(shard_idx, abs_file_offset)` for a validated `[byte_offset .. byte_offset + byte_len)`
    /// tensor subrange so background I/O workers can issue lock-free positioned reads.
    pub fn resolve_tensor_subrange(
        &self,
        name: &str,
        byte_offset: u64,
        byte_len: usize,
    ) -> CoreResult<(usize, u64)> {
        let loc = self.tensors.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested GGUF tensor missing from sharded index",
        ))?;
        let end = byte_offset
            .checked_add(byte_len as u64)
            .ok_or(CoreError::InvalidLayout("tensor subrange offset overflow"))?;
        if end > loc.byte_len as u64 {
            return Err(CoreError::InvalidLayout(
                "tensor subrange extends past tensor byte length",
            ));
        }
        if loc.shard_idx >= self.shards.len() {
            return Err(CoreError::ArtifactCorrupted(
                "invalid shard index in GGUF tensor table",
            ));
        }
        let abs_offset = loc
            .file_byte_offset
            .checked_add(byte_offset)
            .ok_or(CoreError::InvalidLayout("shard absolute offset overflow"))?;
        Ok((loc.shard_idx, abs_offset))
    }

    /// Clones a lightweight `Send + Sync` positioned-read handle covering all indexed GGUF shards
    /// for concurrent background prefetch workers without reopening files on every read.
    pub fn clone_read_handle(&self) -> CoreResult<ShardedReadHandle> {
        let mut targets = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            let file = shard.file.try_clone().map_err(|e| {
                CoreError::IoError(format!(
                    "failed cloning GGUF shard handle {}: {e}",
                    shard.path.display()
                ))
            })?;
            targets.push(ShardReadTarget {
                path: shard.path.clone(),
                file,
            });
        }
        Ok(ShardedReadHandle {
            shards: Arc::new(targets),
        })
    }

    /// Reads an exact `[byte_offset .. byte_offset + dst.len())` slice of a tensor directly
    /// from its shard file into a caller-supplied buffer without allocating.
    pub fn read_tensor_subrange_into(
        &self,
        name: &str,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> CoreResult<()> {
        let loc = self.tensors.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested GGUF tensor missing from sharded index",
        ))?;
        let end = byte_offset
            .checked_add(dst.len() as u64)
            .ok_or(CoreError::InvalidLayout("tensor subrange offset overflow"))?;
        if end > loc.byte_len as u64 {
            return Err(CoreError::InvalidLayout(
                "tensor subrange extends past tensor byte length",
            ));
        }
        let shard = self
            .shards
            .get(loc.shard_idx)
            .ok_or(CoreError::ArtifactCorrupted(
                "invalid shard index in GGUF tensor table",
            ))?;
        let abs_offset = loc
            .file_byte_offset
            .checked_add(byte_offset)
            .ok_or(CoreError::InvalidLayout("shard absolute offset overflow"))?;
        if !dst.is_empty() {
            read_exact_at_offset(shard, abs_offset, dst)?;
        }
        Ok(())
    }

    /// Reads an exact `[byte_offset .. byte_offset + byte_len)` slice of a tensor directly
    /// from its shard file without loading the whole tensor (ideal for streaming PLE tables).
    pub fn read_tensor_subrange(
        &self,
        name: &str,
        byte_offset: u64,
        byte_len: usize,
    ) -> CoreResult<Vec<u8>> {
        let mut buf = vec![0_u8; byte_len];
        self.read_tensor_subrange_into(name, byte_offset, &mut buf)?;
        Ok(buf)
    }

    /// Reads the raw bytes of `name` from disk and decodes them on demand to finite `f32` values.
    pub fn read_tensor_f32(&self, name: &str) -> CoreResult<Vec<f32>> {
        let loc = self.tensors.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested GGUF tensor missing from sharded index",
        ))?;
        let elem_count = loc
            .dims
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::ArtifactCorrupted(
                "GGUF tensor element count overflow",
            ))?;
        let raw = self.read_tensor_raw_bytes(name)?;
        decode_ggml_bytes_to_f32(loc.ggml_type, &raw, elem_count)
    }

    /// Extracts transformer and MoE model hyperparameters (including `qwen4exp` keys)
    /// from the merged GGUF header metadata.
    pub fn extract_model_hyperparams(&self) -> CoreResult<GgufModelHyperparams> {
        extract_hyperparams_from_parts(&self.metadata, || {
            self.tensors.get("token_embd.weight").and_then(|loc| {
                loc.dims
                    .iter()
                    .copied()
                    .try_fold(1_usize, usize::checked_mul)
            })
        })
    }

    /// Extracts a native embedded ByteLevel BPE tokenizer from `tokenizer.ggml.*` metadata.
    pub fn extract_embedded_tokenizer(&self) -> CoreResult<GgufEmbeddedTokenizer> {
        GgufEmbeddedTokenizer::from_gguf_metadata(&self.metadata)
    }

    /// Parses and validates `inkling2_loop.*` metadata when `general.architecture == "inkling2_loop"`.
    pub fn inkling2_loop_metadata(&self) -> CoreResult<Inkling2LoopMetadata> {
        Inkling2LoopMetadata::from_metadata(&self.metadata)
    }
}

/// Thread-safe, cheaply cloneable positioned-read handle for background GGUF prefetch workers.
#[derive(Clone, Debug)]
pub struct ShardedReadHandle {
    shards: Arc<Vec<ShardReadTarget>>,
}

#[derive(Debug)]
struct ShardReadTarget {
    path: PathBuf,
    file: File,
}

impl ShardedReadHandle {
    /// Reads `dst.len()` bytes at absolute `abs_offset` from `shard_idx` using lock-free `pread`
    /// on Unix (or seek+read fallback on non-Unix).
    pub fn read_exact_at_shard(
        &self,
        shard_idx: usize,
        abs_offset: u64,
        dst: &mut [u8],
    ) -> CoreResult<()> {
        let shard = self
            .shards
            .get(shard_idx)
            .ok_or(CoreError::ArtifactCorrupted(
                "invalid shard index in ShardedReadHandle",
            ))?;
        if dst.is_empty() {
            return Ok(());
        }
        read_exact_at_file(&shard.file, &shard.path, abs_offset, dst)
    }
}

#[cfg(unix)]
fn read_exact_at_file(file: &File, path: &Path, offset: u64, buf: &mut [u8]) -> CoreResult<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset).map_err(|e| match e.kind() {
        ErrorKind::UnexpectedEof => {
            CoreError::ArtifactCorrupted("GGUF shard truncated during tensor read")
        }
        _ => CoreError::IoError(format!(
            "failed reading GGUF tensor bytes from {}: {e}",
            path.display()
        )),
    })
}

#[cfg(not(unix))]
fn read_exact_at_file(_file: &File, path: &Path, offset: u64, buf: &mut [u8]) -> CoreResult<()> {
    use std::io::{Seek, SeekFrom};
    let mut file = File::open(path).map_err(|e| {
        CoreError::IoError(format!(
            "failed reopening GGUF shard {}: {e}",
            path.display()
        ))
    })?;
    file.seek(SeekFrom::Start(offset)).map_err(|e| {
        CoreError::IoError(format!("failed seeking GGUF shard {}: {e}", path.display()))
    })?;
    file.read_exact(buf).map_err(|e| match e.kind() {
        ErrorKind::UnexpectedEof => {
            CoreError::ArtifactCorrupted("GGUF shard truncated during tensor read")
        }
        _ => CoreError::IoError(format!(
            "failed reading GGUF tensor bytes from {}: {e}",
            path.display()
        )),
    })
}

fn read_exact_at_offset(shard: &ShardHandle, offset: u64, buf: &mut [u8]) -> CoreResult<()> {
    read_exact_at_file(&shard.file, &shard.path, offset, buf)
}

fn discover_shard_paths(path: &Path) -> CoreResult<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(CoreError::IoError(format!(
            "GGUF path does not exist or is neither file nor directory: {}",
            path.display()
        )));
    }

    let entries = std::fs::read_dir(path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read GGUF directory {}: {e}",
            path.display()
        ))
    })?;

    let mut files = Vec::new();
    for entry_res in entries {
        let entry = entry_res.map_err(|e| {
            CoreError::IoError(format!(
                "failed to read entry in GGUF directory {}: {e}",
                path.display()
            ))
        })?;
        let p = entry.path();
        if p.is_file() {
            let is_gguf = p
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
            if is_gguf {
                files.push(p);
            }
        }
    }

    if files.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "no .gguf shard files found in directory",
        ));
    }
    // Skip sibling auxiliary adapters (DSpark drafters, multimodal vision/audio mmproj)
    // whenever primary model GGUF file(s) exist in the same directory.
    let primary: Vec<PathBuf> = files
        .iter()
        .filter(|p| {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            !name.starts_with("dspark") && !name.starts_with("mmproj")
        })
        .cloned()
        .collect();
    let mut selected = if primary.is_empty() { files } else { primary };
    selected.sort();
    Ok(selected)
}

fn parse_shard_header_only(
    path: &Path,
    validate_payload_bounds: bool,
) -> CoreResult<ParsedShardHeader> {
    let file = File::open(path).map_err(|e| {
        CoreError::IoError(format!("failed to open GGUF file {}: {e}", path.display()))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| {
            CoreError::IoError(format!("failed to stat GGUF file {}: {e}", path.display()))
        })?
        .len();

    let mut cur = StreamCursor::new(BufReader::with_capacity(64 * 1024, &file));
    let summary = read_header_summary(&mut cur)?;

    let mut metadata = BTreeMap::new();
    for _ in 0..summary.kv_count {
        let key = cur.read_string()?;
        let vtype = cur.read_u32()?;
        let max_array_len = array_len_cap_for_key(&key);
        let val = cur.read_value(vtype, 0, max_array_len)?;
        if metadata.insert(key, val).is_some() {
            return Err(CoreError::ArtifactCorrupted(
                "duplicate metadata key in GGUF header",
            ));
        }
    }

    let alignment = match metadata.get("general.alignment") {
        Some(GgufValue::U32(a)) => *a as usize,
        _ => 32_usize,
    };
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 65_536 {
        return Err(CoreError::ArtifactCorrupted(
            "invalid GGUF general.alignment",
        ));
    }
    let align_u64 = alignment as u64;

    let split_no = metadata.get("split.no").and_then(gguf_value_as_usize);

    struct RawEntry {
        name: String,
        dims: Vec<usize>,
        ggml_type: u32,
        rel_offset: u64,
        byte_len: usize,
    }

    let mut raw_entries = Vec::with_capacity(summary.tensor_count);
    for _ in 0..summary.tensor_count {
        let name = cur.read_string()?;
        let ndims = cur.read_u32()?;
        if ndims == 0 || ndims > MAX_GGUF_DIMS {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF tensor ndims outside [1, 8]",
            ));
        }
        let mut dims = Vec::with_capacity(ndims as usize);
        let mut elem_count = 1_usize;
        for _ in 0..ndims {
            let d = usize::try_from(cur.read_u64()?)
                .map_err(|_| CoreError::ArtifactCorrupted("GGUF dimension overflow"))?;
            if d == 0 {
                return Err(CoreError::ArtifactCorrupted(
                    "zero dimension in GGUF tensor",
                ));
            }
            elem_count = elem_count
                .checked_mul(d)
                .ok_or(CoreError::ArtifactCorrupted(
                    "GGUF element product overflow",
                ))?;
            dims.push(d);
        }
        let ggml_type = cur.read_u32()?;
        let byte_len = ggml_tensor_byte_len(ggml_type, elem_count)?;
        let rel_offset = cur.read_u64()?;
        if rel_offset % align_u64 != 0 {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF tensor offset violates general.alignment",
            ));
        }
        raw_entries.push(RawEntry {
            name,
            dims,
            ggml_type,
            rel_offset,
            byte_len,
        });
    }

    let data_section_offset =
        if summary.tensor_count == 0 {
            cur.pos
        } else {
            cur.pos.div_ceil(align_u64).checked_mul(align_u64).ok_or(
                CoreError::ArtifactCorrupted("GGUF data section alignment overflow"),
            )?
        };
    if data_section_offset > file_len {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF data section alignment padding exceeds shard length",
        ));
    }

    raw_entries.sort_unstable_by_key(|e| e.rel_offset);
    let mut prev_end = 0_u64;
    let mut tensors = Vec::with_capacity(raw_entries.len());
    for entry in raw_entries {
        if entry.rel_offset < prev_end {
            return Err(CoreError::ArtifactCorrupted(
                "overlapping tensor payloads in GGUF shard",
            ));
        }
        let byte_len_u64 = u64::try_from(entry.byte_len)
            .map_err(|_| CoreError::ArtifactCorrupted("GGUF tensor byte_len overflow"))?;
        let rel_end = entry
            .rel_offset
            .checked_add(byte_len_u64)
            .ok_or(CoreError::ArtifactCorrupted("GGUF tensor end overflow"))?;
        let file_byte_offset = data_section_offset.checked_add(entry.rel_offset).ok_or(
            CoreError::ArtifactCorrupted("GGUF absolute tensor offset overflow"),
        )?;
        let abs_end =
            data_section_offset
                .checked_add(rel_end)
                .ok_or(CoreError::ArtifactCorrupted(
                    "GGUF absolute tensor end overflow",
                ))?;
        if validate_payload_bounds && abs_end > file_len {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF tensor payload exceeds shard file bounds",
            ));
        }
        prev_end = rel_end;
        tensors.push(ShardTensorEntry {
            name: entry.name,
            dims: entry.dims,
            ggml_type: entry.ggml_type,
            file_byte_offset,
            byte_len: entry.byte_len,
        });
    }

    Ok(ParsedShardHeader {
        path: path.to_path_buf(),
        file,
        file_len,
        split_no,
        alignment,
        data_section_offset,
        metadata,
        tensors,
    })
}

fn read_header_summary<R: Read>(cur: &mut StreamCursor<R>) -> CoreResult<GgufHeaderSummary> {
    let mut magic = [0_u8; 4];
    cur.read_exact_buf(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(CoreError::ArtifactCorrupted("invalid GGUF magic header"));
    }
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(CoreError::ArtifactCorrupted(
            "unsupported GGUF version (expected v2 or v3)",
        ));
    }
    let tensor_count = cur.read_u64()?;
    let kv_count = cur.read_u64()?;
    if tensor_count > MAX_GGUF_TENSORS || kv_count > MAX_GGUF_KV_COUNT {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF header exceeds hardened tensor/KV count cap",
        ));
    }
    Ok(GgufHeaderSummary {
        version,
        tensor_count: tensor_count as usize,
        kv_count: kv_count as usize,
    })
}

struct StreamCursor<R: Read> {
    reader: R,
    pos: u64,
}

impl<R: Read> StreamCursor<R> {
    fn new(reader: R) -> Self {
        Self { reader, pos: 0 }
    }

    fn read_exact_buf(&mut self, buf: &mut [u8]) -> CoreResult<()> {
        let next_pos =
            self.pos
                .checked_add(buf.len() as u64)
                .ok_or(CoreError::ArtifactCorrupted(
                    "GGUF stream position overflow",
                ))?;
        if next_pos > MAX_GGUF_HEADER_BYTES {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF header exceeds MAX_GGUF_HEADER_BYTES cap",
            ));
        }
        self.reader.read_exact(buf).map_err(|e| match e.kind() {
            ErrorKind::UnexpectedEof => CoreError::ArtifactCorrupted("truncated GGUF stream"),
            _ => CoreError::IoError(format!("failed reading GGUF header stream: {e}")),
        })?;
        self.pos = next_pos;
        Ok(())
    }

    fn read_u8(&mut self) -> CoreResult<u8> {
        let mut b = [0_u8; 1];
        self.read_exact_buf(&mut b)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> CoreResult<u16> {
        let mut b = [0_u8; 2];
        self.read_exact_buf(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> CoreResult<u32> {
        let mut b = [0_u8; 4];
        self.read_exact_buf(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> CoreResult<u64> {
        let mut b = [0_u8; 8];
        self.read_exact_buf(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_string(&mut self) -> CoreResult<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| CoreError::ArtifactCorrupted("GGUF string length overflow"))?;
        if len > MAX_GGUF_STRING_BYTES {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF string exceeds MAX_GGUF_STRING_BYTES cap",
            ));
        }
        let mut bytes = vec![0_u8; len];
        self.read_exact_buf(&mut bytes)?;
        String::from_utf8(bytes)
            .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 string in GGUF"))
    }

    fn read_value(&mut self, vtype: u32, depth: u8, max_array_len: usize) -> CoreResult<GgufValue> {
        if depth > 1 {
            return Err(CoreError::ArtifactCorrupted(
                "nested GGUF arrays forbidden by hardened parser",
            ));
        }
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => match self.read_u8()? {
                0 => Ok(GgufValue::Bool(false)),
                1 => Ok(GgufValue::Bool(true)),
                _ => Err(CoreError::ArtifactCorrupted("non-canonical GGUF bool byte")),
            },
            8 => Ok(GgufValue::Str(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)
                    .map_err(|_| CoreError::ArtifactCorrupted("GGUF array count overflow"))?;
                if count > max_array_len {
                    return Err(CoreError::ArtifactCorrupted(
                        "GGUF array length exceeds hardened cap",
                    ));
                }
                let mut arr = Vec::with_capacity(count.min(1024));
                for _ in 0..count {
                    arr.push(self.read_value(elem_type, depth + 1, max_array_len)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            _ => Err(CoreError::ArtifactCorrupted(
                "unknown GGUF metadata value type",
            )),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::kquants::{GGML_TYPE_F32, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_K, KVALUES_IQ4NL};
    use crate::{GgufV3Writer, GgufValue};
    use tensvode_core_dtype::{f16_to_f32, f32_to_f16};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tensvode_sharded_gguf_{label}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_two_shard_gguf_directory_and_extracts_qwen4exp_metadata() {
        let dir = unique_temp_dir("qwen4exp_two_shards");

        // Shard 0: qwen4exp metadata + F32 and Q4_K tensors.
        let mut w0 = GgufV3Writer::new();
        w0.add_metadata(
            "general.architecture",
            GgufValue::Str("qwen4exp".to_string()),
        );
        w0.add_metadata("split.no", GgufValue::U16(0));
        w0.add_metadata("split.count", GgufValue::U16(2));
        w0.add_metadata("qwen4exp.block_count", GgufValue::U32(40));
        w0.add_metadata("qwen4exp.embedding_length", GgufValue::U32(2048));
        w0.add_metadata("qwen4exp.attention.head_count", GgufValue::U32(16));
        w0.add_metadata("qwen4exp.attention.head_count_kv", GgufValue::U32(2));
        w0.add_metadata("qwen4exp.expert_feed_forward_length", GgufValue::U32(512));
        w0.add_metadata("qwen4exp.attention.key_length", GgufValue::U32(256));
        w0.add_metadata("qwen4exp.rope.freq_base", GgufValue::F32(10_000_000.0));
        w0.add_metadata(
            "qwen4exp.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        );
        w0.add_metadata("qwen4exp.expert_count", GgufValue::U32(256));
        w0.add_metadata("qwen4exp.expert_used_count", GgufValue::U32(8));
        w0.add_metadata("qwen4exp.rope.dimension_count", GgufValue::U32(64));
        w0.add_metadata("qwen4exp.nextn_predict_layers", GgufValue::U32(1));
        w0.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::Str("<bos>".to_string()),
                GgufValue::Str("qwen4".to_string()),
                GgufValue::Str("<eos>".to_string()),
            ]),
        );

        let norm_vals: Vec<f32> = (0..16).map(|i| 1.0 + (i as f32) * 0.125).collect();
        w0.add_f32_tensor("output_norm.weight", vec![16], &norm_vals)
            .unwrap();

        let mut q4k_blk = vec![0_u8; 144];
        q4k_blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q4k_blk[4] = 2; // scale 0 = 2
        q4k_blk[16] = 0x35; // first low nibble = 5, first high nibble = 3
        w0.add_raw_tensor(
            "blk.0.attn_q.weight",
            vec![256],
            GGML_TYPE_Q4_K,
            q4k_blk.clone(),
        )
        .unwrap();

        // Shard 1: IQ4_NL tensor + split.no = 1.
        let mut w1 = GgufV3Writer::new();
        w1.add_metadata("split.no", GgufValue::U16(1));
        w1.add_metadata("split.count", GgufValue::U16(2));
        let d_iq4 = f32_to_f16(0.25);
        let mut iq4_blk = vec![0_u8; 18];
        iq4_blk[0..2].copy_from_slice(&d_iq4.to_le_bytes());
        for j in 0..16 {
            iq4_blk[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        w1.add_raw_tensor(
            "blk.1.ffn_gate_exps.weight",
            vec![32],
            GGML_TYPE_IQ4_NL,
            iq4_blk.clone(),
        )
        .unwrap();

        // Write shard 1 first with a lexicographically earlier name to verify `split.no` sorting.
        let p0 = dir.join("model-00001-of-00002.gguf");
        let p1 = dir.join("model-00002-of-00002.gguf");
        std::fs::write(&p0, w0.serialize().unwrap()).unwrap();
        std::fs::write(&p1, w1.serialize().unwrap()).unwrap();

        let reader = ShardedGgufReader::open(&dir).unwrap();
        assert_eq!(reader.shard_count(), 2);
        assert_eq!(reader.tensor_count(), 3);

        let loc0 = reader.tensor_info("output_norm.weight").unwrap();
        assert_eq!(loc0.shard_idx, 0);
        assert_eq!(loc0.byte_len, 64);

        let loc1 = reader.tensor_info("blk.1.ffn_gate_exps.weight").unwrap();
        assert_eq!(loc1.shard_idx, 1);
        assert_eq!(loc1.ggml_type, GGML_TYPE_IQ4_NL);
        assert_eq!(loc1.byte_len, 18);

        assert_eq!(
            reader.read_tensor_raw_bytes("blk.0.attn_q.weight").unwrap(),
            q4k_blk
        );
        assert_eq!(
            reader
                .read_tensor_raw_bytes("blk.1.ffn_gate_exps.weight")
                .unwrap(),
            iq4_blk
        );

        assert_eq!(
            reader.read_tensor_f32("output_norm.weight").unwrap(),
            norm_vals
        );

        let decoded_q4k = reader.read_tensor_f32("blk.0.attn_q.weight").unwrap();
        assert_eq!(decoded_q4k.len(), 256);
        assert!((decoded_q4k[0] - (0.5 * 2.0 * 5.0)).abs() < 1e-6);

        let decoded_iq4 = reader
            .read_tensor_f32("blk.1.ffn_gate_exps.weight")
            .unwrap();
        assert_eq!(decoded_iq4.len(), 32);
        let d_eff = f16_to_f32(d_iq4);
        assert!((decoded_iq4[0] - d_eff * f32::from(KVALUES_IQ4NL[0])).abs() < 1e-6);
        assert!((decoded_iq4[16] - d_eff * f32::from(KVALUES_IQ4NL[15])).abs() < 1e-6);

        let hp = reader.extract_model_hyperparams().unwrap();
        assert_eq!(hp.architecture, "qwen4exp");
        assert_eq!(hp.block_count, 40);
        assert_eq!(hp.embedding_length, 2048);
        assert_eq!(hp.head_count, 16);
        assert_eq!(hp.head_count_kv, 2);
        assert_eq!(hp.head_dim, 256);
        assert_eq!(hp.feed_forward_length, 512);
        assert_eq!(hp.expert_feed_forward_length, Some(512));
        assert!((hp.rope_freq_base - 10_000_000.0).abs() < 1.0);
        assert!((hp.rms_norm_eps - 1e-6).abs() < 1e-10);
        assert_eq!(hp.expert_count, Some(256));
        assert_eq!(hp.expert_used_count, Some(8));
        assert_eq!(hp.rope_dimension_count, Some(64));
        assert_eq!(hp.nextn_predict_layers, Some(1));
        assert_eq!(hp.vocab_size, Some(3));

        // Also verify single-file open works seamlessly.
        let single = ShardedGgufReader::open(&p0).unwrap();
        assert_eq!(single.shard_count(), 1);
        assert_eq!(single.tensor_count(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_tensor_subrange_into_matches_read_tensor_subrange() {
        let dir = unique_temp_dir("subrange_into");
        let mut writer = GgufV3Writer::new();
        let raw: Vec<u8> = (0..128_u8)
            .map(|i| i.wrapping_mul(7).wrapping_add(3))
            .collect();
        writer
            .add_raw_tensor("token_embd.weight", vec![32], GGML_TYPE_F32, raw.clone())
            .unwrap();
        let path = dir.join("single.gguf");
        std::fs::write(&path, writer.serialize().unwrap()).unwrap();

        let reader = ShardedGgufReader::open(&path).unwrap();
        let mut reusable = vec![0_u8; 32];
        for &(offset, len) in &[(0_u64, 16_usize), (16, 32), (64, 24), (96, 32), (128, 0)] {
            reusable.resize(len, 0);
            reader
                .read_tensor_subrange_into("token_embd.weight", offset, &mut reusable)
                .unwrap();
            let expected = reader
                .read_tensor_subrange("token_embd.weight", offset, len)
                .unwrap();
            assert_eq!(reusable, expected);
            assert_eq!(reusable, &raw[offset as usize..offset as usize + len]);
        }

        // Out-of-bounds subrange must fail identically.
        reusable.resize(16, 0);
        assert!(
            reader
                .read_tensor_subrange_into("token_embd.weight", 120, &mut reusable)
                .is_err()
        );
        assert!(
            reader
                .read_tensor_subrange_into("missing.weight", 0, &mut reusable)
                .is_err()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_synthetic_inkling2_loop_metadata_and_nvfp4_tensor() {
        use crate::kquants::{BLOCK_NVFP4_BYTES, GGML_TYPE_NVFP4, dequantize_nvfp4_row};

        let dir = unique_temp_dir("inkling2_loop_synthetic");
        let mut w = GgufV3Writer::new();
        w.add_metadata(
            "general.architecture",
            GgufValue::Str("inkling2_loop".to_string()),
        );
        w.add_metadata("inkling2_loop.block_count", GgufValue::U32(4));
        w.add_metadata("inkling2_loop.context_length", GgufValue::U32(1_048_576));
        w.add_metadata("inkling2_loop.embedding_length", GgufValue::U32(2304));
        w.add_metadata("inkling2_loop.feed_forward_length", GgufValue::U32(1152));
        w.add_metadata(
            "inkling2_loop.expert_feed_forward_length",
            GgufValue::U32(1152),
        );
        w.add_metadata("inkling2_loop.expert_count", GgufValue::U32(128));
        w.add_metadata("inkling2_loop.expert_used_count", GgufValue::U32(8));
        w.add_metadata(
            "inkling2_loop.attention.head_count",
            GgufValue::Array(vec![
                GgufValue::I32(24),
                GgufValue::I32(24),
                GgufValue::I32(24),
                GgufValue::I32(24),
            ]),
        );
        w.add_metadata("inkling2_loop.attention.head_count_kv", GgufValue::U32(8));
        w.add_metadata("inkling2_loop.attention.key_length", GgufValue::U32(128));
        w.add_metadata("inkling2_loop.attention.value_length", GgufValue::U32(128));
        w.add_metadata(
            "inkling2_loop.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        );
        w.add_metadata(
            "inkling2_loop.attention.sliding_window",
            GgufValue::U32(1024),
        );
        w.add_metadata(
            "inkling2_loop.attention.sliding_window_pattern",
            GgufValue::Array(vec![
                GgufValue::Bool(true),
                GgufValue::Bool(true),
                GgufValue::Bool(true),
                GgufValue::Bool(false),
            ]),
        );
        w.add_metadata(
            "inkling2_loop.attention.relative_length",
            GgufValue::U32(16),
        );
        w.add_metadata(
            "inkling2_loop.attention.relative_extent",
            GgufValue::U32(1024),
        );
        w.add_metadata(
            "inkling2_loop.attention.qk_clip",
            GgufValue::F32(22.627_417),
        );
        w.add_metadata("inkling2_loop.attention.relative_clip", GgufValue::F32(8.0));
        w.add_metadata(
            "inkling2_loop.attention.log_scale_floor",
            GgufValue::U32(8192),
        );
        w.add_metadata(
            "inkling2_loop.attention.log_scale_alpha",
            GgufValue::F32(0.1),
        );
        w.add_metadata("inkling2_loop.shortconv.l_cache", GgufValue::U32(4));
        w.add_metadata("inkling2_loop.loop.start", GgufValue::U32(1));
        w.add_metadata("inkling2_loop.loop.end", GgufValue::U32(3));
        w.add_metadata("inkling2_loop.loop.count", GgufValue::U32(3));
        w.add_metadata("inkling2_loop.loop.gate_rank", GgufValue::U32(64));
        w.add_metadata("inkling2_loop.loop.varying", GgufValue::Bool(false));
        w.add_metadata("inkling2_loop.attn_res.block_size", GgufValue::U32(6));
        w.add_metadata(
            "inkling2_loop.final_logit_softcapping",
            GgufValue::F32(30.0),
        );
        w.add_metadata("inkling2_loop.expert_weights_scale", GgufValue::F32(8.0));
        w.add_metadata("inkling2_loop.activation.situ_beta", GgufValue::F32(4.0));
        w.add_metadata(
            "inkling2_loop.activation.situ_linear_beta",
            GgufValue::F32(25.0),
        );
        w.add_metadata("inkling2_loop.vocab_size", GgufValue::U32(201_024));
        w.add_metadata("inkling2_loop.vocab_size_unpadded", GgufValue::U32(200_058));

        let mut nvfp4_blk = vec![0_u8; BLOCK_NVFP4_BYTES];
        nvfp4_blk[0..4].copy_from_slice(&[0x38, 0x38, 0x38, 0x38]);
        nvfp4_blk[4] = 0x22; // lo=2 (+1.0), hi=2 (+1.0)
        w.add_raw_tensor(
            "blk.0.ffn_gate.weight",
            vec![64],
            GGML_TYPE_NVFP4,
            nvfp4_blk.clone(),
        )
        .unwrap();

        let path = dir.join("inkling2.gguf");
        std::fs::write(&path, w.serialize().unwrap()).unwrap();

        let reader = ShardedGgufReader::open(&path).unwrap();
        let meta = reader.inkling2_loop_metadata().unwrap();
        assert_eq!(meta.block_count, 4);
        assert_eq!(meta.context_length, 1_048_576);
        assert_eq!(meta.embedding_length, 2304);
        assert_eq!(meta.head_count, vec![24, 24, 24, 24]);
        assert_eq!(meta.head_count_kv, vec![8, 8, 8, 8]);
        assert_eq!(meta.sliding_window_pattern, vec![true, true, true, false]);
        assert_eq!(meta.loop_start, 1);
        assert_eq!(meta.loop_end, 3);
        assert_eq!(meta.loop_count, 3);
        assert_eq!(meta.loop_gate_rank, 64);
        assert!(!meta.loop_varying);
        assert_eq!(meta.vocab_size, 201_024);
        assert_eq!(meta.vocab_size_unpadded, 200_058);

        let decoded = reader.read_tensor_f32("blk.0.ffn_gate.weight").unwrap();
        let mut expected = vec![0.0_f32; 64];
        dequantize_nvfp4_row(&nvfp4_blk, &mut expected).unwrap();
        assert_eq!(decoded, expected);
        assert!((decoded[0] - 1.0).abs() < 1e-6);
        assert!((decoded[8] - 1.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn opens_local_inkling2_mini_gguf_when_present_on_disk() {
        use tensvode_core_traits::Tokenizer;

        let Ok(gguf_path) = std::env::var("TV_TEST_INKLING2_GGUF") else {
            return;
        };
        let path = Path::new(&gguf_path);
        if !path.is_file() {
            return;
        }

        let reader = ShardedGgufReader::open(path).unwrap();
        assert_eq!(reader.shard_count(), 1);
        assert!(reader.tensor_count() > 0);

        let meta = reader.inkling2_loop_metadata().unwrap();
        assert_eq!(meta.block_count, 24);
        assert_eq!(meta.context_length, 1_048_576);
        assert_eq!(meta.embedding_length, 2304);
        assert_eq!(meta.feed_forward_length, 1152);
        assert_eq!(meta.expert_feed_forward_length, 1152);
        assert_eq!(meta.expert_count, 128);
        assert_eq!(meta.expert_used_count, 8);
        assert_eq!(meta.head_count, vec![24; 24]);
        assert_eq!(meta.head_count_kv, vec![8; 24]);
        assert_eq!(meta.key_length, 128);
        assert_eq!(meta.value_length, 128);
        assert_eq!(meta.sliding_window, 1024);
        assert_eq!(meta.sliding_window_pattern.len(), 24);
        assert_eq!(meta.relative_length, 16);
        assert_eq!(meta.relative_extent, 1024);
        assert!((meta.qk_clip - 22.627_417).abs() < 1e-4);
        assert!((meta.relative_clip - 8.0).abs() < 1e-6);
        assert_eq!(meta.log_scale_floor, 8192);
        assert!((meta.log_scale_alpha - 0.1).abs() < 1e-6);
        assert_eq!(meta.shortconv_l_cache, 4);
        assert_eq!(meta.loop_start, 6);
        assert_eq!(meta.loop_end, 18);
        assert_eq!(meta.loop_count, 3);
        assert_eq!(meta.loop_gate_rank, 64);
        assert!(!meta.loop_varying);
        assert_eq!(meta.attn_res_block_size, 6);
        assert!((meta.final_logit_softcapping - 30.0).abs() < 1e-6);
        assert!((meta.expert_weights_scale - 8.0).abs() < 1e-6);
        assert!((meta.situ_beta - 4.0).abs() < 1e-6);
        assert!((meta.situ_linear_beta - 25.0).abs() < 1e-6);
        assert_eq!(meta.vocab_size, 201_024);
        assert_eq!(meta.vocab_size_unpadded, 200_058);

        let tok = reader.extract_embedded_tokenizer().unwrap();
        assert_eq!(tok.pre_tokenizer_name(), Some("inkling2"));
        assert_eq!(tok.vocab_size(), 200_058);
        let sample = "Hello, world! 2025";
        let enc = tok.encode_bytes(sample.as_bytes(), Some(sample)).unwrap();
        assert!(!enc.tokens.is_empty());
        assert_eq!(tok.decode_batch_lossy(&enc.tokens).unwrap(), sample);
    }
}
