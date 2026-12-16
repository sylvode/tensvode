//! Streaming GGUF v3 sharded MoE physical rewriter, self-contained inverse patch serializer
//! and parent reconstructor, and Qwen4 test fixture builder (`TV-01`, `TV-03`, `TV-05`, `TV-15`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{content_sha256_with_sidecar, sha256_hex};

use crate::component_cli::bundle_verify::{
    aggregate_tensor_payload_sha256, compute_gguf_tensor_payload_sha256, decode_lower_hex,
    inspect_parent_shard_record, required_bundle_files, verify_bundle_companions,
    verify_inverse_patch_completeness, verify_staged_reconstructed_parent,
};
use crate::component_safety::{OutputAliasGuard, StagedDirGuard, write_bytes_synced};

pub(crate) const GGML_TYPE_F32: u32 = 0;
#[cfg(test)]
pub(crate) const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;

/// Explicit reversibility storage mode for a materialized MoE child bundle (`TV-15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentInverseMode {
    /// Persists every removed expert weight slab into `inverse_removed_experts.bin` bound by
    /// SHA-256 inside `inverse_patch.json`, enabling bit-exact parent reconstruction offline.
    SelfContained,
    /// Records immutable parent shard SHA-256 references + deleted slab digests in
    /// `inverse_patch.json` without duplicating removed weights; unrecoverable if parent is absent.
    ParentDependent,
    /// Standalone inference artifact only; writes no inverse patch and explicitly reports
    /// `irreversible_inference_only`.
    InferenceOnly,
}

impl ComponentInverseMode {
    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "self_contained" | "self-contained" => Ok(Self::SelfContained),
            "parent_dependent" | "parent-dependent" | "parent_required" => {
                Ok(Self::ParentDependent)
            }
            "inference_only" | "inference-only" | "none" => Ok(Self::InferenceOnly),
            _ => Err(CoreError::Config(
                "invalid --inverse-mode; expected self_contained | parent_dependent | inference_only",
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SelfContained => "self_contained",
            Self::ParentDependent => "parent_dependent",
            Self::InferenceOnly => "inference_only",
        }
    }
}

pub(crate) struct LocalRewriteSummary {
    pub(crate) manifest_sha256: String,
    pub(crate) inverse_mode: ComponentInverseMode,
    pub(crate) inverse_patch_sha256: Option<String>,
    pub(crate) removed_weights_sha256: Option<String>,
    pub(crate) shards_written: usize,
}

/// Summary returned by [`reconstruct_parent_from_self_contained_patch`] (`TV-15`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReconstructParentSummary {
    pub shards_reconstructed: usize,
    pub shard_sha256s: BTreeMap<String, String>,
    pub orig_expert_count: usize,
    pub output_path: PathBuf,
    pub strict_reload_verified: bool,
    pub file_bytes_exact_match: bool,
    pub tensor_payload_exact_match: bool,
    pub reconstructed_parent_digest: String,
    pub reconstructed_tensor_payload_sha256: String,
}

#[derive(Clone)]
pub(crate) struct RawGgufKv {
    pub(crate) key: String,
    pub(crate) val_type: u32,
    pub(crate) raw_value: Vec<u8>,
}

#[derive(Clone)]
pub(crate) struct RawGgufTensorInfo {
    pub(crate) name: String,
    pub(crate) dims: Vec<u64>,
    pub(crate) ggml_type: u32,
    pub(crate) rel_offset: u64,
    pub(crate) byte_len: usize,
}

pub(crate) struct ParsedGgufShard {
    pub(crate) path: PathBuf,
    pub(crate) alignment: usize,
    pub(crate) data_offset: u64,
    pub(crate) kvs: Vec<RawGgufKv>,
    pub(crate) tensors: Vec<RawGgufTensorInfo>,
}

/// Discovers all `.gguf` shards for a directory or file (expanding split shard files
/// `*-NNNNN-of-MMMMM.gguf` to all sibling shards in their parent directory).
pub(crate) fn discover_gguf_shards(input: &Path) -> CoreResult<Vec<PathBuf>> {
    if input.is_file() {
        let is_split = input
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("-of-") && n.to_ascii_lowercase().ends_with(".gguf"));
        if !is_split {
            return Ok(vec![input.to_path_buf()]);
        }
        if let Some(parent) = input.parent() {
            if parent.is_dir() {
                return discover_gguf_shards(parent);
            }
        }
        return Ok(vec![input.to_path_buf()]);
    }
    let mut files = Vec::new();
    for ent in fs::read_dir(input)
        .map_err(|e| CoreError::IoError(format!("readdir {}: {e}", input.display())))?
    {
        let p = ent.map_err(|e| CoreError::IoError(e.to_string()))?.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(CoreError::ArtifactCorrupted("no .gguf shards found"));
    }
    Ok(files)
}

pub(crate) fn read_gguf_kv_str(kvs: &[RawGgufKv], key: &str) -> Option<String> {
    let kv = kvs.iter().find(|k| k.key == key && k.val_type == 8)?;
    if kv.raw_value.len() < 8 {
        return None;
    }
    let len = usize::try_from(u64::from_le_bytes([
        kv.raw_value[0],
        kv.raw_value[1],
        kv.raw_value[2],
        kv.raw_value[3],
        kv.raw_value[4],
        kv.raw_value[5],
        kv.raw_value[6],
        kv.raw_value[7],
    ]))
    .ok()?;
    let bytes = kv.raw_value.get(8..8 + len)?;
    std::str::from_utf8(bytes).ok().map(ToOwned::to_owned)
}

pub(crate) fn read_gguf_kv_usize(kvs: &[RawGgufKv], key: &str) -> Option<usize> {
    let kv = kvs.iter().find(|k| k.key == key)?;
    match kv.val_type {
        0 => kv.raw_value.first().map(|&b| usize::from(b)),
        2 if kv.raw_value.len() == 2 => Some(usize::from(u16::from_le_bytes([
            kv.raw_value[0],
            kv.raw_value[1],
        ]))),
        4 if kv.raw_value.len() == 4 => Some(u32::from_le_bytes([
            kv.raw_value[0],
            kv.raw_value[1],
            kv.raw_value[2],
            kv.raw_value[3],
        ]) as usize),
        5 if kv.raw_value.len() == 4 => {
            let v = i32::from_le_bytes([
                kv.raw_value[0],
                kv.raw_value[1],
                kv.raw_value[2],
                kv.raw_value[3],
            ]);
            usize::try_from(v).ok()
        }
        10 if kv.raw_value.len() == 8 => usize::try_from(u64::from_le_bytes([
            kv.raw_value[0],
            kv.raw_value[1],
            kv.raw_value[2],
            kv.raw_value[3],
            kv.raw_value[4],
            kv.raw_value[5],
            kv.raw_value[6],
            kv.raw_value[7],
        ]))
        .ok(),
        11 if kv.raw_value.len() == 8 => {
            let v = i64::from_le_bytes([
                kv.raw_value[0],
                kv.raw_value[1],
                kv.raw_value[2],
                kv.raw_value[3],
                kv.raw_value[4],
                kv.raw_value[5],
                kv.raw_value[6],
                kv.raw_value[7],
            ]);
            usize::try_from(v).ok()
        }
        _ => None,
    }
}

fn update_gguf_kv_int(kv: &mut RawGgufKv, new_val: usize) -> CoreResult<()> {
    match kv.val_type {
        4 => {
            kv.raw_value = u32::try_from(new_val)
                .map_err(|_| CoreError::InvalidLayout("expert_count exceeds u32"))?
                .to_le_bytes()
                .to_vec();
        }
        5 => {
            kv.raw_value = i32::try_from(new_val)
                .map_err(|_| CoreError::InvalidLayout("expert_count exceeds i32"))?
                .to_le_bytes()
                .to_vec();
        }
        10 => {
            kv.raw_value = (new_val as u64).to_le_bytes().to_vec();
        }
        11 => {
            kv.raw_value = (new_val as i64).to_le_bytes().to_vec();
        }
        _ => {
            return Err(CoreError::ArtifactCorrupted(
                "unsupported integer GGUF KV type for expert_count",
            ));
        }
    }
    Ok(())
}

fn read_u32_le<R: Read>(r: &mut R) -> CoreResult<u32> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)
        .map_err(|_| CoreError::ArtifactCorrupted("unexpected EOF reading GGUF u32"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> CoreResult<u64> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)
        .map_err(|_| CoreError::ArtifactCorrupted("unexpected EOF reading GGUF u64"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str<R: Read>(r: &mut R) -> CoreResult<String> {
    let len = usize::try_from(read_u64_le(r)?)
        .map_err(|_| CoreError::ArtifactCorrupted("gguf string len overflow"))?;
    if len > 64 * 1024 * 1024 {
        return Err(CoreError::ArtifactCorrupted(
            "gguf string exceeds safety cap",
        ));
    }
    let mut buf = vec![0_u8; len];
    r.read_exact(&mut buf)
        .map_err(|_| CoreError::ArtifactCorrupted("unexpected EOF reading GGUF string"))?;
    String::from_utf8(buf).map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in GGUF string"))
}

fn read_raw_gguf_value<R: Read>(r: &mut R, val_type: u32, dst: &mut Vec<u8>) -> CoreResult<()> {
    match val_type {
        0 | 1 | 7 => {
            let mut b = [0_u8; 1];
            r.read_exact(&mut b)
                .map_err(|_| CoreError::ArtifactCorrupted("EOF reading GGUF scalar 1B"))?;
            dst.extend_from_slice(&b);
        }
        2 | 3 => {
            let mut b = [0_u8; 2];
            r.read_exact(&mut b)
                .map_err(|_| CoreError::ArtifactCorrupted("EOF reading GGUF scalar 2B"))?;
            dst.extend_from_slice(&b);
        }
        4..=6 => {
            let mut b = [0_u8; 4];
            r.read_exact(&mut b)
                .map_err(|_| CoreError::ArtifactCorrupted("EOF reading GGUF scalar 4B"))?;
            dst.extend_from_slice(&b);
        }
        10..=12 => {
            let mut b = [0_u8; 8];
            r.read_exact(&mut b)
                .map_err(|_| CoreError::ArtifactCorrupted("EOF reading GGUF scalar 8B"))?;
            dst.extend_from_slice(&b);
        }
        8 => {
            let len = read_u64_le(r)?;
            let len_u = usize::try_from(len)
                .map_err(|_| CoreError::ArtifactCorrupted("GGUF str len overflow"))?;
            dst.extend_from_slice(&len.to_le_bytes());
            let start = dst.len();
            dst.resize(start + len_u, 0);
            r.read_exact(&mut dst[start..])
                .map_err(|_| CoreError::ArtifactCorrupted("EOF reading GGUF str bytes"))?;
        }
        9 => {
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)?;
            dst.extend_from_slice(&elem_type.to_le_bytes());
            dst.extend_from_slice(&count.to_le_bytes());
            for _ in 0..count {
                read_raw_gguf_value(r, elem_type, dst)?;
            }
        }
        _ => {
            return Err(CoreError::ArtifactCorrupted(
                "unsupported GGUF metadata value type",
            ));
        }
    }
    Ok(())
}

fn ggml_byte_len_exact(dims: &[u64], ggml_type: u32) -> CoreResult<usize> {
    let mut elems: u64 = 1;
    for &d in dims {
        elems = elems.checked_mul(d).ok_or(CoreError::InvalidLayout(
            "GGUF tensor element count overflow",
        ))?;
    }
    let (block_elems, block_bytes): (u64, u64) = match ggml_type {
        GGML_TYPE_F32 => (1, 4),
        1 => (1, 2), // F16
        GGML_TYPE_Q4_0 => (32, 18),
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        40 => (64, 36),   // NVFP4
        _ => {
            return Err(CoreError::Unsupported(
                "unsupported GGML tensor type for rewrite",
            ));
        }
    };
    if elems % block_elems != 0 {
        return Err(CoreError::InvalidLayout(
            "GGUF tensor not aligned to quant block",
        ));
    }
    let bytes = (elems / block_elems)
        .checked_mul(block_bytes)
        .ok_or(CoreError::InvalidLayout("GGUF tensor byte_len overflow"))?;
    usize::try_from(bytes).map_err(|_| CoreError::InvalidLayout("GGUF tensor exceeds usize"))
}

pub(crate) fn parse_gguf_shard_header(path: &Path) -> CoreResult<ParsedGgufShard> {
    let mut f = File::open(path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", path.display())))?;
    let mut magic = [0_u8; 4];
    f.read_exact(&mut magic)
        .map_err(|_| CoreError::ArtifactCorrupted("truncated GGUF magic"))?;
    if &magic != b"GGUF" {
        return Err(CoreError::ArtifactCorrupted("invalid GGUF magic header"));
    }
    let version = read_u32_le(&mut f)?;
    if !(2..=3).contains(&version) {
        return Err(CoreError::Unsupported("only GGUF v2/v3 supported"));
    }
    let n_tensors = read_u64_le(&mut f)? as usize;
    let n_kv = read_u64_le(&mut f)? as usize;

    let mut alignment = 32_usize;
    let mut kvs = Vec::with_capacity(n_kv);
    for _ in 0..n_kv {
        let key = read_gguf_str(&mut f)?;
        let val_type = read_u32_le(&mut f)?;
        let mut raw_value = Vec::new();
        read_raw_gguf_value(&mut f, val_type, &mut raw_value)?;
        if key == "general.alignment" && val_type == 4 && raw_value.len() == 4 {
            alignment = u32::from_le_bytes([raw_value[0], raw_value[1], raw_value[2], raw_value[3]])
                as usize;
        }
        kvs.push(RawGgufKv {
            key,
            val_type,
            raw_value,
        });
    }

    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = read_gguf_str(&mut f)?;
        let n_dims = read_u32_le(&mut f)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64_le(&mut f)?);
        }
        let ggml_type = read_u32_le(&mut f)?;
        let rel_offset = read_u64_le(&mut f)?;
        let byte_len = ggml_byte_len_exact(&dims, ggml_type)?;
        tensors.push(RawGgufTensorInfo {
            name,
            dims,
            ggml_type,
            rel_offset,
            byte_len,
        });
    }
    let cur_pos = f
        .stream_position()
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    let align_u64 = alignment.max(1) as u64;
    let data_offset = if tensors.is_empty() {
        cur_pos
    } else {
        cur_pos.div_ceil(align_u64) * align_u64
    };
    Ok(ParsedGgufShard {
        path: path.to_path_buf(),
        alignment: alignment.max(1),
        data_offset,
        kvs,
        tensors,
    })
}

/// Checks whether a tensor name is a routed MoE expert-axis tensor (`blk.<L>.*`), matching
/// `tensvode_loader_gguf::moe_rewrite::parse_moe_expert_tensor_layer` (`TV-05`).
#[must_use]
pub(crate) fn parse_moe_expert_tensor_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (l_str, suffix) = rest.split_once('.')?;
    let layer = l_str.parse::<usize>().ok()?;
    let is_routed = matches!(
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
    if is_routed {
        Some((layer, suffix))
    } else {
        None
    }
}

fn write_checked(
    writer: &mut BufWriter<File>,
    bytes: &[u8],
    written_total: &mut u64,
    fault_limit: Option<u64>,
) -> CoreResult<()> {
    if let Some(limit) = fault_limit {
        if written_total.saturating_add(bytes.len() as u64) > limit {
            return Err(CoreError::IoError(
                "injected mid-write I/O failure during staged GGUF rewrite".to_string(),
            ));
        }
    }
    writer
        .write_all(bytes)
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    *written_total = written_total.saturating_add(bytes.len() as u64);
    Ok(())
}

fn serialize_gguf_v3_header(
    kvs: &[RawGgufKv],
    tensors: &[(&str, &[u64], u32, u64)],
    alignment: usize,
) -> Vec<u8> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3_u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        hdr.extend_from_slice(&(kv.key.len() as u64).to_le_bytes());
        hdr.extend_from_slice(kv.key.as_bytes());
        hdr.extend_from_slice(&kv.val_type.to_le_bytes());
        hdr.extend_from_slice(&kv.raw_value);
    }
    for (name, dims, gtype, rel_offset) in tensors {
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&gtype.to_le_bytes());
        hdr.extend_from_slice(&rel_offset.to_le_bytes());
    }
    if !tensors.is_empty() {
        let padded = hdr.len().div_ceil(alignment.max(1)) * alignment.max(1);
        hdr.resize(padded, 0);
    }
    hdr
}

/// Computes planned output filenames for `rewrite_gguf_moe_sharded_staged` so `TV-01`
/// overlap guards can inspect every target path BEFORE opening any file for write.
pub(crate) fn planned_rewrite_filenames(
    input: &Path,
    inverse_mode: ComponentInverseMode,
) -> CoreResult<Vec<String>> {
    let src_paths = discover_gguf_shards(input)?;
    let mut names = Vec::with_capacity(src_paths.len() + 5);
    for (idx, sp) in src_paths.iter().enumerate() {
        let fname = sp
            .file_name()
            .and_then(|n| n.to_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("model-{:05}-of-{:05}.gguf", idx + 1, src_paths.len()));
        names.push(fname);
    }
    names.push("rewrite_manifest.json".to_string());
    names.push("surgery_map.json".to_string());
    names.push("component_manifest.json".to_string());
    match inverse_mode {
        ComponentInverseMode::SelfContained => {
            names.push("inverse_patch.json".to_string());
            names.push("inverse_removed_experts.bin".to_string());
        }
        ComponentInverseMode::ParentDependent => {
            names.push("inverse_patch.json".to_string());
        }
        ComponentInverseMode::InferenceOnly => {}
    }
    Ok(names)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rewrite_gguf_moe_sharded_staged(
    input: &Path,
    stage_dir: &Path,
    architecture: &str,
    orig_experts: usize,
    target_experts: usize,
    layer_maps: &BTreeMap<usize, Vec<usize>>,
    parent_digest: &str,
    selection_sha256: &str,
    surgery_map_sha256: &str,
    component_manifest_sha256: &str,
    inverse_mode: ComponentInverseMode,
    write_byte_fault_limit: Option<u64>,
) -> CoreResult<LocalRewriteSummary> {
    let src_paths = discover_gguf_shards(input)?;
    let mut parsed_shards = Vec::with_capacity(src_paths.len());
    for sp in &src_paths {
        parsed_shards.push(parse_gguf_shard_header(sp)?);
    }

    // Verify every routed MoE tensor across ALL shards has an explicit layer entry (NO fallback!).
    for shard in &parsed_shards {
        for t in &shard.tensors {
            if let Some((layer, _)) = parse_moe_expert_tensor_layer(&t.name) {
                if !layer_maps.contains_key(&layer) {
                    return Err(CoreError::InvalidLayout(
                        "SELECTION_LAYER_MISSING: routed MoE layer missing from layer_maps",
                    ));
                }
            }
        }
    }

    let expert_count_key = format!("{architecture}.expert_count");
    let mut shard_docs = Vec::new();
    let mut child_shard_names = Vec::new();
    let mut parent_shard_docs = Vec::new();
    let mut parent_shard_payload_shas = Vec::new();
    let mut total_parent_file_bytes = 0_u64;
    let mut total_parent_trailing_pad_bytes = 0_u64;
    let mut single_parent_file_sha: Option<String> = None;
    let mut inverse_deleted_records = Vec::new();
    let mut total_payload_bytes = 0_u64;
    let mut written_total = 0_u64;

    // For SelfContained mode, stream removed expert slabs directly into a companion payload file.
    let removed_bin_name = "inverse_removed_experts.bin";
    let removed_bin_path = stage_dir.join(removed_bin_name);
    let mut removed_writer: Option<BufWriter<File>> =
        if inverse_mode == ComponentInverseMode::SelfContained {
            let f = File::create(&removed_bin_path).map_err(|e| {
                CoreError::IoError(format!("create {}: {e}", removed_bin_path.display()))
            })?;
            Some(BufWriter::new(f))
        } else {
            None
        };
    let mut removed_payload_offset = 0_u64;

    for (shard_idx, shard) in parsed_shards.iter().enumerate() {
        let filename = shard
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                format!(
                    "model-{:05}-of-{:05}.gguf",
                    shard_idx + 1,
                    parsed_shards.len()
                )
            });

        let p_rec = inspect_parent_shard_record(shard, &filename)?;
        total_parent_file_bytes = total_parent_file_bytes
            .checked_add(p_rec.parent_file_bytes)
            .ok_or(CoreError::InvalidLayout("parent_file_bytes overflow"))?;
        total_parent_trailing_pad_bytes = total_parent_trailing_pad_bytes
            .checked_add(p_rec.parent_trailing_pad_bytes)
            .ok_or(CoreError::InvalidLayout(
                "parent_trailing_pad_bytes overflow",
            ))?;
        if parsed_shards.len() == 1 {
            single_parent_file_sha = Some(p_rec.parent_file_sha256.clone());
        }
        parent_shard_payload_shas
            .push((filename.clone(), p_rec.parent_tensor_payload_sha256.clone()));
        parent_shard_docs.push(p_rec.to_doc());

        let mut new_kvs = shard.kvs.clone();
        for kv in &mut new_kvs {
            if kv.key == expert_count_key {
                update_gguf_kv_int(kv, target_experts)?;
            }
        }

        let align_u64 = shard.alignment as u64;
        let mut cur_rel = 0_u64;
        let mut planned = Vec::with_capacity(shard.tensors.len());
        for t in &shard.tensors {
            let retain_opt = if let Some((layer, _)) = parse_moe_expert_tensor_layer(&t.name) {
                let keep = layer_maps.get(&layer).ok_or(CoreError::InvalidLayout(
                    "SELECTION_LAYER_MISSING: routed MoE layer missing from layer_maps",
                ))?;
                Some(keep.clone())
            } else {
                None
            };
            let mut new_dims = t.dims.clone();
            let (new_byte_len, orig_e, slab_bytes) = if let Some(ref keep) = retain_opt {
                let last_dim = *t
                    .dims
                    .last()
                    .ok_or(CoreError::InvalidLayout("routed tensor has 0 dims"))?
                    as usize;
                if last_dim != orig_experts || last_dim == 0 || t.byte_len % last_dim != 0 {
                    return Err(CoreError::InvalidLayout(
                        "routed tensor expert dimension or byte_len mismatch",
                    ));
                }
                let slab = t.byte_len / last_dim;
                for &oid in keep {
                    if oid >= last_dim {
                        return Err(CoreError::InvalidLayout(
                            "MAP_NOT_BIJECTIVE: retained expert id exceeds parent expert_count",
                        ));
                    }
                }
                if let Some(last) = new_dims.last_mut() {
                    *last = keep.len() as u64;
                }
                (slab * keep.len(), Some(last_dim), slab)
            } else {
                (t.byte_len, None, t.byte_len)
            };
            cur_rel = cur_rel.div_ceil(align_u64) * align_u64;
            let rel_offset = cur_rel;
            cur_rel += new_byte_len as u64;
            total_payload_bytes += new_byte_len as u64;
            planned.push((
                t,
                new_dims,
                rel_offset,
                new_byte_len,
                retain_opt,
                orig_e,
                slab_bytes,
            ));
        }

        let hdr_specs: Vec<(&str, &[u64], u32, u64)> = planned
            .iter()
            .map(|(t, new_dims, rel_offset, _, _, _, _)| {
                (
                    t.name.as_str(),
                    new_dims.as_slice(),
                    t.ggml_type,
                    *rel_offset,
                )
            })
            .collect();
        let hdr = serialize_gguf_v3_header(&new_kvs, &hdr_specs, shard.alignment);

        let dst_path = stage_dir.join(&filename);
        let mut src_file = File::open(&shard.path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", shard.path.display())))?;
        let dst_file = File::create(&dst_path)
            .map_err(|e| CoreError::IoError(format!("create {}: {e}", dst_path.display())))?;
        let mut writer = BufWriter::new(dst_file);
        write_checked(
            &mut writer,
            &hdr,
            &mut written_total,
            write_byte_fault_limit,
        )?;

        let mut cur_data = 0_u64;
        for (t, _, rel_offset, _, retain_opt, orig_e, slab_bytes) in &planned {
            let pad = (*rel_offset - cur_data) as usize;
            if pad > 0 {
                let zeros = vec![0_u8; pad];
                write_checked(
                    &mut writer,
                    &zeros,
                    &mut written_total,
                    write_byte_fault_limit,
                )?;
                cur_data += pad as u64;
            }
            let src_abs = shard.data_offset + t.rel_offset;
            if let (Some(keep), Some(e_orig)) = (retain_opt, orig_e) {
                let mut slab_buf = vec![0_u8; *slab_bytes];
                for &old_id in keep {
                    src_file
                        .seek(SeekFrom::Start(src_abs + (old_id * *slab_bytes) as u64))
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    src_file
                        .read_exact(&mut slab_buf)
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    write_checked(
                        &mut writer,
                        &slab_buf,
                        &mut written_total,
                        write_byte_fault_limit,
                    )?;
                    cur_data += *slab_bytes as u64;
                }

                if inverse_mode != ComponentInverseMode::InferenceOnly {
                    let keep_set: BTreeSet<usize> = keep.iter().copied().collect();
                    let mut del_digests = BTreeMap::new();
                    let mut del_entries = Vec::new();
                    for old_id in 0..*e_orig {
                        if !keep_set.contains(&old_id) {
                            src_file
                                .seek(SeekFrom::Start(src_abs + (old_id * *slab_bytes) as u64))
                                .map_err(|e| CoreError::IoError(e.to_string()))?;
                            src_file
                                .read_exact(&mut slab_buf)
                                .map_err(|e| CoreError::IoError(e.to_string()))?;
                            let slab_sha = sha256_hex(&slab_buf);
                            del_digests.insert(old_id.to_string(), DocValue::Str(slab_sha.clone()));

                            let mut entry = BTreeMap::new();
                            entry.insert("old_id".to_string(), DocValue::Int(old_id as i64));
                            entry.insert("sha256_hex".to_string(), DocValue::Str(slab_sha));
                            entry.insert(
                                "slab_bytes".to_string(),
                                DocValue::Int(*slab_bytes as i64),
                            );
                            if let Some(ref mut rw) = removed_writer {
                                entry.insert(
                                    "payload_offset".to_string(),
                                    DocValue::Int(removed_payload_offset as i64),
                                );
                                write_checked(
                                    rw,
                                    &slab_buf,
                                    &mut written_total,
                                    write_byte_fault_limit,
                                )?;
                                removed_payload_offset += *slab_bytes as u64;
                            }
                            del_entries.push(DocValue::Table(entry));
                        }
                    }
                    let mut inv_rec = BTreeMap::new();
                    inv_rec.insert("deleted_experts".to_string(), DocValue::Array(del_entries));
                    inv_rec.insert(
                        "deleted_slab_sha256".to_string(),
                        DocValue::Table(del_digests),
                    );
                    inv_rec.insert(
                        "new_to_old".to_string(),
                        DocValue::Array(keep.iter().map(|&id| DocValue::Int(id as i64)).collect()),
                    );
                    inv_rec.insert("orig_experts".to_string(), DocValue::Int(*e_orig as i64));
                    inv_rec.insert(
                        "shard_filename".to_string(),
                        DocValue::Str(filename.clone()),
                    );
                    inv_rec.insert("slab_bytes".to_string(), DocValue::Int(*slab_bytes as i64));
                    inv_rec.insert("tensor".to_string(), DocValue::Str(t.name.clone()));
                    inverse_deleted_records.push(DocValue::Table(inv_rec));
                }
            } else {
                src_file
                    .seek(SeekFrom::Start(src_abs))
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                let mut remaining = t.byte_len;
                let mut chunk = vec![0_u8; remaining.min(4 * 1024 * 1024)];
                while remaining > 0 {
                    let take = remaining.min(chunk.len());
                    src_file
                        .read_exact(&mut chunk[..take])
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    write_checked(
                        &mut writer,
                        &chunk[..take],
                        &mut written_total,
                        write_byte_fault_limit,
                    )?;
                    remaining -= take;
                }
                cur_data += t.byte_len as u64;
            }
        }
        writer
            .flush()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let inner_file = writer
            .into_inner()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        inner_file
            .sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync {}: {e}", dst_path.display())))?;

        let (file_bytes, file_sha) = content_sha256_with_sidecar(&dst_path)?;
        child_shard_names.push(filename.clone());
        let mut sdoc = BTreeMap::new();
        sdoc.insert("file_bytes".to_string(), DocValue::Int(file_bytes as i64));
        sdoc.insert("filename".to_string(), DocValue::Str(filename));
        sdoc.insert("sha256_hex".to_string(), DocValue::Str(file_sha));
        shard_docs.push(DocValue::Table(sdoc));
    }

    let parent_tensor_payload_sha256 = aggregate_tensor_payload_sha256(&parent_shard_payload_shas);
    let parent_file_sha256 = single_parent_file_sha.unwrap_or_else(|| parent_digest.to_string());

    let (removed_weights_bytes, removed_weights_sha256) = if let Some(mut rw) = removed_writer {
        rw.flush().map_err(|e| CoreError::IoError(e.to_string()))?;
        let f = rw
            .into_inner()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        f.sync_all().map_err(|e| {
            CoreError::IoError(format!("fsync {}: {e}", removed_bin_path.display()))
        })?;
        let (rbytes, rsha) = content_sha256_with_sidecar(&removed_bin_path)?;
        (Some(rbytes), Some(rsha))
    } else {
        (None, None)
    };

    let inverse_patch_sha256 = match inverse_mode {
        ComponentInverseMode::InferenceOnly => None,
        ComponentInverseMode::ParentDependent | ComponentInverseMode::SelfContained => {
            let mut inv_patch = BTreeMap::new();
            inv_patch.insert(
                "architecture".to_string(),
                DocValue::Str(architecture.to_string()),
            );
            inv_patch.insert(
                "deleted_slabs".to_string(),
                DocValue::Array(inverse_deleted_records),
            );
            inv_patch.insert(
                "inverse_mode".to_string(),
                DocValue::Str(inverse_mode.as_str().to_string()),
            );
            inv_patch.insert(
                "new_expert_count".to_string(),
                DocValue::Int(target_experts as i64),
            );
            inv_patch.insert(
                "orig_expert_count".to_string(),
                DocValue::Int(orig_experts as i64),
            );
            inv_patch.insert(
                "parent_digest".to_string(),
                DocValue::Str(parent_digest.to_string()),
            );
            inv_patch.insert(
                "parent_file_bytes".to_string(),
                DocValue::Int(total_parent_file_bytes as i64),
            );
            inv_patch.insert(
                "parent_file_sha256".to_string(),
                DocValue::Str(parent_file_sha256.clone()),
            );
            inv_patch.insert(
                "parent_shards".to_string(),
                DocValue::Array(parent_shard_docs.clone()),
            );
            inv_patch.insert(
                "parent_tensor_payload_sha256".to_string(),
                DocValue::Str(parent_tensor_payload_sha256.clone()),
            );
            inv_patch.insert(
                "parent_trailing_pad_bytes".to_string(),
                DocValue::Int(total_parent_trailing_pad_bytes as i64),
            );
            inv_patch.insert(
                "removed_weights_bytes".to_string(),
                removed_weights_bytes.map_or(DocValue::Null, |b| DocValue::Int(b as i64)),
            );
            inv_patch.insert(
                "removed_weights_file".to_string(),
                if inverse_mode == ComponentInverseMode::SelfContained {
                    DocValue::Str(removed_bin_name.to_string())
                } else {
                    DocValue::Null
                },
            );
            inv_patch.insert(
                "removed_weights_sha256".to_string(),
                removed_weights_sha256
                    .as_ref()
                    .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
            );
            inv_patch.insert(
                "schema".to_string(),
                DocValue::Str("tv-component-inverse-patch/v2".to_string()),
            );
            let inv_json = DocValue::Table(inv_patch).to_canonical_json();
            let inv_bytes = format!("{inv_json}\n");
            let inv_sha = sha256_hex(inv_bytes.as_bytes());
            write_bytes_synced(&stage_dir.join("inverse_patch.json"), inv_bytes.as_bytes())?;
            Some(inv_sha)
        }
    };

    let req_files = required_bundle_files(&child_shard_names, inverse_mode);
    let mut lmaps_doc = BTreeMap::new();
    for (&layer, ids) in layer_maps {
        lmaps_doc.insert(
            layer.to_string(),
            DocValue::Array(ids.iter().map(|&id| DocValue::Int(id as i64)).collect()),
        );
    }
    let mut man = BTreeMap::new();
    man.insert(
        "architecture".to_string(),
        DocValue::Str(architecture.to_string()),
    );
    man.insert(
        "component_manifest_file".to_string(),
        DocValue::Str("component_manifest.json".to_string()),
    );
    man.insert(
        "component_manifest_sha256".to_string(),
        DocValue::Str(component_manifest_sha256.to_string()),
    );
    man.insert(
        "inverse_mode".to_string(),
        DocValue::Str(inverse_mode.as_str().to_string()),
    );
    man.insert(
        "inverse_patch_sha256".to_string(),
        inverse_patch_sha256
            .as_ref()
            .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
    );
    man.insert("layer_maps".to_string(), DocValue::Table(lmaps_doc));
    man.insert(
        "new_expert_count".to_string(),
        DocValue::Int(target_experts as i64),
    );
    man.insert(
        "orig_expert_count".to_string(),
        DocValue::Int(orig_experts as i64),
    );
    man.insert(
        "parent_digest".to_string(),
        DocValue::Str(parent_digest.to_string()),
    );
    man.insert(
        "parent_file_bytes".to_string(),
        DocValue::Int(total_parent_file_bytes as i64),
    );
    man.insert(
        "parent_file_sha256".to_string(),
        DocValue::Str(parent_file_sha256),
    );
    man.insert("parent_reads".to_string(), DocValue::Int(0));
    man.insert(
        "parent_shards".to_string(),
        DocValue::Array(parent_shard_docs),
    );
    man.insert(
        "parent_tensor_payload_sha256".to_string(),
        DocValue::Str(parent_tensor_payload_sha256),
    );
    man.insert(
        "parent_trailing_pad_bytes".to_string(),
        DocValue::Int(total_parent_trailing_pad_bytes as i64),
    );
    man.insert(
        "removed_weights_file".to_string(),
        if inverse_mode == ComponentInverseMode::SelfContained {
            DocValue::Str(removed_bin_name.to_string())
        } else {
            DocValue::Null
        },
    );
    man.insert(
        "removed_weights_sha256".to_string(),
        removed_weights_sha256
            .as_ref()
            .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
    );
    man.insert(
        "required_files".to_string(),
        DocValue::Array(req_files.into_iter().map(DocValue::Str).collect()),
    );
    man.insert(
        "reversible".to_string(),
        DocValue::Bool(inverse_mode == ComponentInverseMode::SelfContained),
    );
    man.insert(
        "schema_version".to_string(),
        DocValue::Str("tv-gguf-moe-rewrite/v2".to_string()),
    );
    man.insert(
        "selection_sha256".to_string(),
        DocValue::Str(selection_sha256.to_string()),
    );
    man.insert("shards".to_string(), DocValue::Array(shard_docs));
    man.insert("standalone".to_string(), DocValue::Bool(true));
    man.insert(
        "surgery_map_file".to_string(),
        DocValue::Str("surgery_map.json".to_string()),
    );
    man.insert(
        "surgery_map_sha256".to_string(),
        DocValue::Str(surgery_map_sha256.to_string()),
    );
    man.insert(
        "total_payload_bytes".to_string(),
        DocValue::Int(total_payload_bytes as i64),
    );
    let man_json = DocValue::Table(man).to_canonical_json();
    let man_bytes = format!("{man_json}\n");
    let manifest_sha256 = sha256_hex(man_bytes.as_bytes());
    write_bytes_synced(
        &stage_dir.join("rewrite_manifest.json"),
        man_bytes.as_bytes(),
    )?;

    Ok(LocalRewriteSummary {
        manifest_sha256,
        inverse_mode,
        inverse_patch_sha256,
        removed_weights_sha256,
        shards_written: parsed_shards.len(),
    })
}

/// Reconstructs the original parent GGUF shard(s) from a `self_contained` child bundle by splicing
/// every removed expert slab from `inverse_removed_experts.bin` back into every rewritten MoE
/// tensor axis, restoring recorded trailing padding, and strictly reloading the staged parent
/// BEFORE atomic publish (`TV-01`, `TV-05`, `TV-15`).
///
/// Accepts either a target `.gguf` file path (for single-shard bundles) or a target directory path
/// (for single- or multi-shard bundles).
pub fn reconstruct_parent_from_self_contained_patch(
    child_dir: &Path,
    out_reconstructed_gguf: &Path,
) -> CoreResult<ReconstructParentSummary> {
    let manifest_path = child_dir.join("rewrite_manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
    let manifest_doc = parse_json_doc(&raw_manifest)?;

    let mode_str = manifest_doc
        .get("inverse_mode")
        .and_then(DocValue::as_str)
        .unwrap_or("parent_dependent");
    if mode_str != "self_contained" {
        return Err(CoreError::ArtifactVerify(
            "INVERSE_NOT_SELF_CONTAINED: cannot reconstruct parent weights without self_contained inverse payload",
        ));
    }
    let expected_patch_sha = manifest_doc
        .get("inverse_patch_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing inverse_patch_sha256",
        ))?;

    // TV-05: Verify companion manifests & child GGUF shards before trusting inverse_patch.json.
    let companions = verify_bundle_companions(
        child_dir,
        &manifest_doc,
        ComponentInverseMode::SelfContained,
        false,
    )?;

    let inv_path = child_dir.join("inverse_patch.json");
    let inv_bytes = fs::read(&inv_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", inv_path.display())))?;
    let actual_patch_sha = sha256_hex(&inv_bytes);
    if actual_patch_sha != expected_patch_sha {
        return Err(CoreError::ArtifactCorrupted(
            "inverse_patch.json SHA-256 mismatch against rewrite_manifest.json",
        ));
    }
    let inv_str = std::str::from_utf8(&inv_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("inverse_patch.json is not valid UTF-8"))?;
    let inv_doc = parse_json_doc(inv_str)?;

    // TV-15: Independently derive expected routed tensors & deleted experts from child GGUF +
    // surgery_map.json and verify complete, duplicate-free coverage BEFORE writing any bytes!
    let _ = verify_inverse_patch_completeness(
        child_dir,
        ComponentInverseMode::SelfContained,
        &companions,
        &inv_doc,
        manifest_doc
            .get("removed_weights_sha256")
            .and_then(DocValue::as_str),
    )?;

    let architecture = companions.validated_selection.architecture.as_str();
    let orig_expert_count = companions.validated_selection.orig_expert_count;
    let parent_digest = companions.validated_selection.parent_digest.as_str();
    let removed_file_name = inv_doc
        .get("removed_weights_file")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "self_contained inverse_patch.json missing removed_weights_file",
        ))?;
    let removed_bin_path = child_dir.join(removed_file_name);

    // Index verified deleted slab descriptors by (shard_filename, tensor_name).
    struct TensorRestorePlan {
        orig_experts: usize,
        slab_bytes: usize,
        old_to_new: BTreeMap<usize, usize>,
        deleted: BTreeMap<usize, (u64, String)>,
    }
    let mut restore_map: BTreeMap<(String, String), TensorRestorePlan> = BTreeMap::new();
    let del_arr = inv_doc
        .get("deleted_slabs")
        .and_then(DocValue::as_array)
        .ok_or(CoreError::ArtifactCorrupted(
            "inverse_patch.json missing deleted_slabs",
        ))?;
    for rec in del_arr {
        let sname = rec
            .get("shard_filename")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "deleted_slabs entry missing shard_filename",
            ))?
            .to_string();
        let tname = rec
            .get("tensor")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "deleted_slabs entry missing tensor",
            ))?
            .to_string();
        let orig_e = rec.get("orig_experts").and_then(DocValue::as_usize).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing orig_experts"),
        )?;
        let slab_bytes = rec.get("slab_bytes").and_then(DocValue::as_usize).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing slab_bytes"),
        )?;
        let keep_arr = rec.get("new_to_old").and_then(DocValue::as_array).ok_or(
            CoreError::ArtifactCorrupted("deleted_slabs entry missing new_to_old"),
        )?;
        let mut old_to_new = BTreeMap::new();
        for (new_id, v) in keep_arr.iter().enumerate() {
            let old_id = v
                .as_usize()
                .ok_or(CoreError::ArtifactCorrupted("invalid old_id in new_to_old"))?;
            old_to_new.insert(old_id, new_id);
        }
        let del_list = rec
            .get("deleted_experts")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::ArtifactCorrupted(
                "deleted_slabs entry missing deleted_experts",
            ))?;
        let mut deleted = BTreeMap::new();
        for de in del_list {
            let old_id = de.get("old_id").and_then(DocValue::as_usize).ok_or(
                CoreError::ArtifactCorrupted("deleted_experts missing old_id"),
            )?;
            let offset = de
                .get("payload_offset")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactCorrupted(
                    "deleted_experts missing payload_offset",
                ))? as u64;
            let sha = de
                .get("sha256_hex")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "deleted_experts missing sha256_hex",
                ))?
                .to_string();
            deleted.insert(old_id, (offset, sha));
        }
        restore_map.insert(
            (sname, tname),
            TensorRestorePlan {
                orig_experts: orig_e,
                slab_bytes,
                old_to_new,
                deleted,
            },
        );
    }

    // Index optional recorded parent shard padding & digest metadata (`TV-15`).
    struct RecordedParentShard {
        parent_file_bytes: Option<u64>,
        parent_trailing_pad_bytes: u64,
        parent_trailing_bytes_hex: Option<String>,
        parent_file_sha256: Option<String>,
        parent_tensor_payload_sha256: Option<String>,
    }
    let mut parent_meta: BTreeMap<String, RecordedParentShard> = BTreeMap::new();
    let parent_shards_arr = inv_doc
        .get("parent_shards")
        .or_else(|| manifest_doc.get("parent_shards"))
        .and_then(DocValue::as_array);
    if let Some(arr) = parent_shards_arr {
        for ps in arr {
            if let Some(fname) = ps.get("filename").and_then(DocValue::as_str) {
                parent_meta.insert(
                    fname.to_string(),
                    RecordedParentShard {
                        parent_file_bytes: ps
                            .get("parent_file_bytes")
                            .and_then(DocValue::as_usize)
                            .map(|v| v as u64),
                        parent_trailing_pad_bytes: ps
                            .get("parent_trailing_pad_bytes")
                            .and_then(DocValue::as_usize)
                            .unwrap_or(0) as u64,
                        parent_trailing_bytes_hex: ps
                            .get("parent_trailing_bytes_hex")
                            .and_then(DocValue::as_str)
                            .map(ToOwned::to_owned),
                        parent_file_sha256: ps
                            .get("parent_file_sha256")
                            .and_then(DocValue::as_str)
                            .map(ToOwned::to_owned),
                        parent_tensor_payload_sha256: ps
                            .get("parent_tensor_payload_sha256")
                            .and_then(DocValue::as_str)
                            .map(ToOwned::to_owned),
                    },
                );
            }
        }
    }

    let shards_arr = manifest_doc
        .get("shards")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing shards",
        ))?;
    let single_file_mode = out_reconstructed_gguf
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if single_file_mode && shards_arr.len() != 1 {
        return Err(CoreError::Config(
            "multi-shard parent reconstruction requires an output directory path",
        ));
    }

    // TV-01: Guard output file or output directory against child bundle aliases & non-empty dirs.
    let mut alias_guard = OutputAliasGuard::new();
    alias_guard.add_input_path(child_dir)?;
    let planned_shard_names: Vec<String> = companions
        .parsed_child_shards
        .iter()
        .map(|(n, _)| n.clone())
        .collect();
    if single_file_mode {
        alias_guard.guard_output_file(out_reconstructed_gguf)?;
    } else {
        alias_guard.guard_output_dir(out_reconstructed_gguf, &planned_shard_names)?;
    }
    let stage_guard = StagedDirGuard::create_sibling(out_reconstructed_gguf)?;

    let mut removed_file = File::open(&removed_bin_path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", removed_bin_path.display())))?;
    let expert_count_key = format!("{architecture}.expert_count");
    let mut shard_sha256s = BTreeMap::new();
    let mut shard_payload_shas = Vec::new();
    let mut shard_file_match_all = true;

    for (fname, parsed) in &companions.parsed_child_shards {
        let child_shard_path = child_dir.join(fname);
        let mut new_kvs = parsed.kvs.clone();
        for kv in &mut new_kvs {
            if kv.key == expert_count_key {
                update_gguf_kv_int(kv, orig_expert_count)?;
            }
        }

        let align_u64 = parsed.alignment as u64;
        let mut cur_rel = 0_u64;
        let mut planned = Vec::with_capacity(parsed.tensors.len());
        for t in &parsed.tensors {
            let plan_opt = restore_map.get(&(fname.clone(), t.name.clone()));
            if parse_moe_expert_tensor_layer(&t.name).is_some() && plan_opt.is_none() {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_INCOMPLETE_TENSORS: routed MoE tensor missing from inverse_patch.json",
                ));
            }
            let mut restored_dims = t.dims.clone();
            let new_byte_len = if let Some(rp) = plan_opt {
                if let Some(last) = restored_dims.last_mut() {
                    *last = rp.orig_experts as u64;
                }
                rp.slab_bytes
                    .checked_mul(rp.orig_experts)
                    .ok_or(CoreError::InvalidLayout(
                        "restored tensor byte_len overflow",
                    ))?
            } else {
                t.byte_len
            };
            cur_rel = cur_rel.div_ceil(align_u64) * align_u64;
            let rel_offset = cur_rel;
            cur_rel += new_byte_len as u64;
            planned.push((t, restored_dims, rel_offset, plan_opt));
        }

        let hdr_specs: Vec<(&str, &[u64], u32, u64)> = planned
            .iter()
            .map(|(t, dims, rel, _)| (t.name.as_str(), dims.as_slice(), t.ggml_type, *rel))
            .collect();
        let hdr = serialize_gguf_v3_header(&new_kvs, &hdr_specs, parsed.alignment);

        let dst_path = stage_guard.path().join(fname);
        let mut src_file = File::open(&child_shard_path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", child_shard_path.display())))?;
        let dst_file = File::create(&dst_path)
            .map_err(|e| CoreError::IoError(format!("create {}: {e}", dst_path.display())))?;
        let mut writer = BufWriter::new(dst_file);
        writer
            .write_all(&hdr)
            .map_err(|e| CoreError::IoError(e.to_string()))?;

        let mut cur_data = 0_u64;
        for (t, _, rel_offset, plan_opt) in &planned {
            let pad = (*rel_offset - cur_data) as usize;
            if pad > 0 {
                writer
                    .write_all(&vec![0_u8; pad])
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                cur_data += pad as u64;
            }
            let src_abs = parsed.data_offset + t.rel_offset;
            if let Some(rp) = plan_opt {
                let mut slab_buf = vec![0_u8; rp.slab_bytes];
                for old_id in 0..rp.orig_experts {
                    if let Some(&new_id) = rp.old_to_new.get(&old_id) {
                        src_file
                            .seek(SeekFrom::Start(src_abs + (new_id * rp.slab_bytes) as u64))
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        src_file
                            .read_exact(&mut slab_buf)
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                    } else if let Some((payload_off, expected_sha)) = rp.deleted.get(&old_id) {
                        removed_file
                            .seek(SeekFrom::Start(*payload_off))
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        removed_file
                            .read_exact(&mut slab_buf)
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        if sha256_hex(&slab_buf) != *expected_sha {
                            return Err(CoreError::ArtifactCorrupted(
                                "deleted expert slab SHA-256 mismatch during parent reconstruction",
                            ));
                        }
                    } else {
                        return Err(CoreError::ArtifactCorrupted(
                            "incomplete inverse_patch.json: missing expert slab in both child and patch",
                        ));
                    }
                    writer
                        .write_all(&slab_buf)
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    cur_data += rp.slab_bytes as u64;
                }
            } else {
                src_file
                    .seek(SeekFrom::Start(src_abs))
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                let mut remaining = t.byte_len;
                let mut chunk = vec![0_u8; remaining.min(4 * 1024 * 1024)];
                while remaining > 0 {
                    let take = remaining.min(chunk.len());
                    src_file
                        .read_exact(&mut chunk[..take])
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    writer
                        .write_all(&chunk[..take])
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    remaining -= take;
                }
                cur_data += t.byte_len as u64;
            }
        }

        // TV-15: Restore recorded trailing padding bytes when present in parent shard record.
        if let Some(pmeta) = parent_meta.get(fname) {
            if let Some(ref tail_hex) = pmeta.parent_trailing_bytes_hex {
                let tail_bytes = decode_lower_hex(tail_hex)?;
                writer
                    .write_all(&tail_bytes)
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
            } else if pmeta.parent_trailing_pad_bytes > 0 {
                let mut rem = pmeta.parent_trailing_pad_bytes;
                let zeros = [0_u8; 65_536];
                while rem > 0 {
                    let take = (rem as usize).min(zeros.len());
                    writer
                        .write_all(&zeros[..take])
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    rem -= take as u64;
                }
            }
        }

        writer
            .flush()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let inner = writer
            .into_inner()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        inner
            .sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync {}: {e}", dst_path.display())))?;
        let (recon_len, sha) = content_sha256_with_sidecar(&dst_path)?;
        let recon_payload_sha = compute_gguf_tensor_payload_sha256(&dst_path)?;
        if let Some(pmeta) = parent_meta.get(fname) {
            if let Some(ref exp_p) = pmeta.parent_tensor_payload_sha256 {
                if !recon_payload_sha.eq_ignore_ascii_case(exp_p) {
                    return Err(CoreError::ArtifactCorrupted(
                        "RECONSTRUCT_PAYLOAD_DIGEST_MISMATCH: reconstructed shard tensor payload disagrees with parent",
                    ));
                }
            }
            if let Some(exp_len) = pmeta.parent_file_bytes {
                if recon_len != exp_len {
                    shard_file_match_all = false;
                }
            }
            if let Some(ref exp_fsha) = pmeta.parent_file_sha256 {
                if !sha.eq_ignore_ascii_case(exp_fsha) {
                    shard_file_match_all = false;
                }
            }
        }
        shard_payload_shas.push((fname.clone(), recon_payload_sha));
        shard_sha256s.insert(fname.clone(), sha);
    }

    // TV-15: Strictly reload staged reconstructed parent BEFORE publishing to final output!
    let recorded_agg_payload_sha = inv_doc
        .get("parent_tensor_payload_sha256")
        .or_else(|| manifest_doc.get("parent_tensor_payload_sha256"))
        .and_then(DocValue::as_str);
    let reload_ver = verify_staged_reconstructed_parent(
        stage_guard.path(),
        orig_expert_count,
        parent_digest,
        recorded_agg_payload_sha,
        shard_file_match_all,
        &shard_payload_shas,
    )?;

    if single_file_mode {
        let only_fname = shard_sha256s
            .keys()
            .next()
            .ok_or(CoreError::ArtifactCorrupted("zero shards reconstructed"))?;
        let staged_file = stage_guard.path().join(only_fname);
        fs::rename(&staged_file, out_reconstructed_gguf).map_err(|e| {
            CoreError::IoError(format!(
                "publish reconstructed GGUF {} -> {}: {e}",
                staged_file.display(),
                out_reconstructed_gguf.display()
            ))
        })?;
        // stage_guard drops and removes sibling staging dir + any staged sidecar.
    } else {
        stage_guard.publish_atomic(out_reconstructed_gguf)?;
    }

    Ok(ReconstructParentSummary {
        shards_reconstructed: shard_sha256s.len(),
        shard_sha256s,
        orig_expert_count,
        output_path: out_reconstructed_gguf.to_path_buf(),
        strict_reload_verified: true,
        file_bytes_exact_match: reload_ver.file_bytes_exact_match,
        tensor_payload_exact_match: reload_ver.tensor_payload_exact_match,
        reconstructed_parent_digest: reload_ver.reconstructed_parent_digest,
        reconstructed_tensor_payload_sha256: reload_ver.reconstructed_tensor_payload_sha256,
    })
}

pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - half_exp);
        let rounded = (mant + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }
    let rounded_frac = (frac + 0x0000_1000) >> 13;
    if rounded_frac == 0x400 {
        return sign | (((half_exp + 1) as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded_frac as u16)
}

#[cfg(test)]
pub(crate) struct TestQwen4Spec {
    pub(crate) main_layers: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) expert_count: usize,
    pub(crate) top_k: usize,
    pub(crate) vocab_size: usize,
    pub(crate) weight_salt: f32,
    pub(crate) tensor_ggml_type: u32,
    pub(crate) q_proj_scale: f32,
    pub(crate) output_norm_scale: f32,
    pub(crate) license: Option<String>,
    pub(crate) token_embd_override: Option<Vec<f32>>,
    pub(crate) layer_router_overrides: BTreeMap<usize, Vec<f32>>,
    pub(crate) layer_expert_gate_overrides: BTreeMap<usize, Vec<f32>>,
    pub(crate) layer_expert_up_overrides: BTreeMap<usize, Vec<f32>>,
    pub(crate) layer_expert_down_overrides: BTreeMap<usize, Vec<f32>>,
}

#[cfg(test)]
impl Default for TestQwen4Spec {
    fn default() -> Self {
        Self {
            main_layers: 2,
            hidden_dim: 32,
            ffn_dim: 16,
            expert_count: 8,
            top_k: 2,
            vocab_size: 16,
            weight_salt: 0.0,
            tensor_ggml_type: GGML_TYPE_F32,
            q_proj_scale: 1.0,
            output_norm_scale: 1.0,
            license: None,
            token_embd_override: None,
            layer_router_overrides: BTreeMap::new(),
            layer_expert_gate_overrides: BTreeMap::new(),
            layer_expert_up_overrides: BTreeMap::new(),
            layer_expert_down_overrides: BTreeMap::new(),
        }
    }
}

/// Test-only helper producing a complete, real GGUF v3 Qwen4 model passing BOTH
/// `preflight_qwen4_gguf_strict` AND `TV-19` `auto_adapt_model_path` (including full GQA
/// attention weights + norms + shared & routed MoE experts).
#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::unwrap_used)]
pub(crate) fn build_test_qwen4_gguf(
    out_dir: &Path,
    main_layers: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    expert_count: usize,
    top_k: usize,
    vocab_size: usize,
    weight_salt: f32,
) -> PathBuf {
    let spec = TestQwen4Spec {
        main_layers,
        hidden_dim,
        ffn_dim,
        expert_count,
        top_k,
        vocab_size,
        weight_salt,
        ..TestQwen4Spec::default()
    };
    build_test_qwen4_gguf_custom(out_dir, &spec)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) fn build_test_qwen4_gguf_custom(out_dir: &Path, spec: &TestQwen4Spec) -> PathBuf {
    fs::create_dir_all(out_dir).unwrap();
    let main_layers = spec.main_layers;
    let hidden_dim = spec.hidden_dim;
    let ffn_dim = spec.ffn_dim;
    let expert_count = spec.expert_count;
    let top_k = spec.top_k;
    let vocab_size = spec.vocab_size;
    let weight_salt = spec.weight_salt;
    let num_q_heads = 4_usize;
    let num_kv_heads = 2_usize;
    let head_dim = (hidden_dim / num_q_heads).max(1);
    let q_out = num_q_heads * head_dim;
    let kv_out = num_kv_heads * head_dim;

    let mut kvs: Vec<RawGgufKv> = Vec::new();
    let push_str_kv = |list: &mut Vec<RawGgufKv>, k: &str, v: &str| {
        let mut b = Vec::new();
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        b.extend_from_slice(v.as_bytes());
        list.push(RawGgufKv {
            key: k.to_string(),
            val_type: 8,
            raw_value: b,
        });
    };
    let push_u32_kv = |list: &mut Vec<RawGgufKv>, k: &str, v: u32| {
        list.push(RawGgufKv {
            key: k.to_string(),
            val_type: 4,
            raw_value: v.to_le_bytes().to_vec(),
        });
    };
    push_str_kv(&mut kvs, "general.architecture", "qwen4exp");
    if let Some(ref lic) = spec.license {
        push_str_kv(&mut kvs, "general.license", lic);
    }
    push_u32_kv(&mut kvs, "general.alignment", 32);
    push_u32_kv(&mut kvs, "qwen4exp.block_count", main_layers as u32);
    push_u32_kv(&mut kvs, "qwen4exp.embedding_length", hidden_dim as u32);
    push_u32_kv(
        &mut kvs,
        "qwen4exp.attention.head_count",
        num_q_heads as u32,
    );
    push_u32_kv(
        &mut kvs,
        "qwen4exp.attention.head_count_kv",
        num_kv_heads as u32,
    );
    push_u32_kv(&mut kvs, "qwen4exp.attention.key_length", head_dim as u32);
    push_u32_kv(
        &mut kvs,
        "qwen4exp.expert_feed_forward_length",
        ffn_dim as u32,
    );
    push_u32_kv(&mut kvs, "qwen4exp.expert_count", expert_count as u32);
    push_u32_kv(&mut kvs, "qwen4exp.expert_used_count", top_k as u32);
    push_u32_kv(&mut kvs, "qwen4exp.nextn_predict_layers", 0);
    push_u32_kv(&mut kvs, "qwen4exp.context_length", 1_048_576);
    let mut tok_arr = Vec::new();
    tok_arr.extend_from_slice(&8_u32.to_le_bytes());
    tok_arr.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    for i in 0..vocab_size {
        let s = format!("tok_{i}");
        tok_arr.extend_from_slice(&(s.len() as u64).to_le_bytes());
        tok_arr.extend_from_slice(s.as_bytes());
    }
    kvs.push(RawGgufKv {
        key: "tokenizer.ggml.tokens".to_string(),
        val_type: 9,
        raw_value: tok_arr,
    });

    let encode_vals = |vals: &[f32], gtype: u32| -> Vec<u8> {
        if gtype == GGML_TYPE_F16 {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            out
        } else {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
    };
    let wt = spec.tensor_ggml_type;

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let emb: Vec<f32> = spec.token_embd_override.clone().unwrap_or_else(|| {
        (0..hidden_dim * vocab_size)
            .map(|i| (((i % 19) as f32 - 9.0) * 0.05) + weight_salt)
            .collect()
    });
    tensors.push((
        "token_embd.weight".to_string(),
        vec![hidden_dim as u64, vocab_size as u64],
        wt,
        encode_vals(&emb, wt),
    ));
    tensors.push((
        "output_norm.weight".to_string(),
        vec![hidden_dim as u64],
        GGML_TYPE_F32,
        encode_vals(&vec![spec.output_norm_scale; hidden_dim], GGML_TYPE_F32),
    ));

    // Helper for diagonal/identity-like 2D projections [in_dim, out_dim] in GGUF row-major `[out][in]`.
    let diag_proj = |in_d: usize, out_d: usize, scale: f32| -> Vec<f32> {
        let mut w = vec![0.0_f32; out_d * in_d];
        for r in 0..out_d {
            w[r * in_d + (r % in_d)] = scale;
        }
        w
    };

    for l in 0..main_layers {
        tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![hidden_dim as u64],
            GGML_TYPE_F32,
            encode_vals(&vec![1.0_f32; hidden_dim], GGML_TYPE_F32),
        ));
        tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![hidden_dim as u64],
            GGML_TYPE_F32,
            encode_vals(&vec![1.0_f32; hidden_dim], GGML_TYPE_F32),
        ));
        // Real GQA projections so multi-token KV attention is genuinely exercised!
        let q_w = diag_proj(hidden_dim, q_out, spec.q_proj_scale);
        let k_w = diag_proj(hidden_dim, kv_out, 1.0);
        let v_w = diag_proj(hidden_dim, kv_out, 0.5);
        let o_w = diag_proj(q_out, hidden_dim, 0.5);
        tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![hidden_dim as u64, q_out as u64],
            wt,
            encode_vals(&q_w, wt),
        ));
        tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![hidden_dim as u64, kv_out as u64],
            wt,
            encode_vals(&k_w, wt),
        ));
        tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![hidden_dim as u64, kv_out as u64],
            wt,
            encode_vals(&v_w, wt),
        ));
        tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![q_out as u64, hidden_dim as u64],
            wt,
            encode_vals(&o_w, wt),
        ));

        let router = spec
            .layer_router_overrides
            .get(&l)
            .cloned()
            .unwrap_or_else(|| {
                let mut r = Vec::with_capacity(hidden_dim * expert_count);
                for e in 0..expert_count {
                    for h in 0..hidden_dim {
                        r.push(
                            (e as f32 + 1.0) * 0.13
                                + ((h % 7) as f32 - 3.0) * 0.02
                                + (l as f32) * 0.05,
                        );
                    }
                }
                r
            });
        tensors.push((
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![hidden_dim as u64, expert_count as u64],
            wt,
            encode_vals(&router, wt),
        ));
        for (suffix, d0, d1, salt) in [
            ("ffn_gate_exps.weight", hidden_dim, ffn_dim, 1.0_f32),
            ("ffn_up_exps.weight", hidden_dim, ffn_dim, 2.0_f32),
            ("ffn_down_exps.weight", ffn_dim, hidden_dim, 3.0_f32),
        ] {
            let override_opt = match suffix {
                "ffn_gate_exps.weight" => spec.layer_expert_gate_overrides.get(&l),
                "ffn_up_exps.weight" => spec.layer_expert_up_overrides.get(&l),
                "ffn_down_exps.weight" => spec.layer_expert_down_overrides.get(&l),
                _ => None,
            };
            let vals = override_opt.cloned().unwrap_or_else(|| {
                let mut v = Vec::with_capacity(d0 * d1 * expert_count);
                for e in 0..expert_count {
                    for j in 0..(d0 * d1) {
                        v.push(
                            (((j + e * 7 + l * 3) % 17) as f32 - 8.0) * 0.01 * salt + weight_salt,
                        );
                    }
                }
                v
            });
            tensors.push((
                format!("blk.{l}.{suffix}"),
                vec![d0 as u64, d1 as u64, expert_count as u64],
                wt,
                encode_vals(&vals, wt),
            ));
        }
        for (suffix, d0, d1) in [
            ("ffn_gate_shexp.weight", hidden_dim, ffn_dim),
            ("ffn_up_shexp.weight", hidden_dim, ffn_dim),
            ("ffn_down_shexp.weight", ffn_dim, hidden_dim),
        ] {
            let vals: Vec<f32> = (0..d0 * d1)
                .map(|i| (((i + l * 5) % 13) as f32 - 6.0) * 0.02)
                .collect();
            tensors.push((
                format!("blk.{l}.{suffix}"),
                vec![d0 as u64, d1 as u64],
                wt,
                encode_vals(&vals, wt),
            ));
        }
        tensors.push((
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            vec![hidden_dim as u64],
            GGML_TYPE_F32,
            encode_vals(&vec![0.05_f32; hidden_dim], GGML_TYPE_F32),
        ));
    }

    let mut cur_rel = 0_u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (_, _, _, raw) in &tensors {
        cur_rel = cur_rel.div_ceil(32) * 32;
        offsets.push(cur_rel);
        cur_rel += raw.len() as u64;
    }
    let hdr_specs: Vec<(&str, &[u64], u32, u64)> = tensors
        .iter()
        .zip(offsets.iter())
        .map(|((name, dims, gtype, _), &off)| (name.as_str(), dims.as_slice(), *gtype, off))
        .collect();
    let mut file_bytes = serialize_gguf_v3_header(&kvs, &hdr_specs, 32);
    let mut cur_data = 0_u64;
    for ((_, _, _, raw), &off) in tensors.iter().zip(offsets.iter()) {
        let pad = (off - cur_data) as usize;
        file_bytes.resize(file_bytes.len() + pad, 0);
        file_bytes.extend_from_slice(raw);
        cur_data = off + raw.len() as u64;
    }
    let path = out_dir.join("model.gguf");
    fs::write(&path, file_bytes).unwrap();
    path
}
