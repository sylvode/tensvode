//! Streaming GGUF v3 sharded MoE physical rewriter, router probe, and synthetic Qwen4 test builder.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use tensvode_core_config::DocValue;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{content_sha256_with_sidecar, sha256_hex};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_Q4_0: u32 = 2;

fn write_json_file(path: &Path, content: &str) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
    }
    fs::write(path, format!("{content}\n"))
        .map_err(|e| CoreError::IoError(format!("write {}: {e}", path.display())))
}

pub(crate) struct LocalRewriteSummary {
    pub(crate) manifest_sha256: String,
    pub(crate) inverse_patch_sha256: String,
    pub(crate) shards_written: usize,
}

#[derive(Clone)]
struct RawGgufKv {
    key: String,
    val_type: u32,
    raw_value: Vec<u8>,
}

#[derive(Clone)]
struct RawGgufTensorInfo {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    rel_offset: u64,
    byte_len: usize,
}

struct ParsedGgufShard {
    path: PathBuf,
    alignment: usize,
    data_offset: u64,
    kvs: Vec<RawGgufKv>,
    tensors: Vec<RawGgufTensorInfo>,
}

fn discover_gguf_shards(input: &Path) -> CoreResult<Vec<PathBuf>> {
    if input.is_file() {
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
        return Err(CoreError::ArtifactCorrupted("gguf string exceeds safety cap"));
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
        4 | 5 | 6 => {
            let mut b = [0_u8; 4];
            r.read_exact(&mut b)
                .map_err(|_| CoreError::ArtifactCorrupted("EOF reading GGUF scalar 4B"))?;
            dst.extend_from_slice(&b);
        }
        10 | 11 | 12 => {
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
        _ => return Err(CoreError::ArtifactCorrupted("unsupported GGUF metadata value type")),
    }
    Ok(())
}

fn ggml_byte_len_exact(dims: &[u64], ggml_type: u32) -> CoreResult<usize> {
    let mut elems: u64 = 1;
    for &d in dims {
        elems = elems
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("GGUF tensor element count overflow"))?;
    }
    let (block_elems, block_bytes): (u64, u64) = match ggml_type {
        GGML_TYPE_F32 => (1, 4),
        1 => (1, 2),       // F16
        GGML_TYPE_Q4_0 => (32, 18),
        3 => (32, 20),     // Q4_1
        6 => (32, 22),     // Q5_0
        7 => (32, 24),     // Q5_1
        8 => (32, 34),     // Q8_0
        10 => (256, 84),   // Q2_K
        11 => (256, 110),  // Q3_K
        12 => (256, 144),  // Q4_K
        13 => (256, 176),  // Q5_K
        14 => (256, 210),  // Q6_K
        15 => (256, 292),  // Q8_K
        16 => (256, 66),   // IQ2_XXS
        17 => (256, 74),   // IQ2_XS
        18 => (256, 98),   // IQ3_XXS
        19 => (256, 50),   // IQ1_S
        20 => (32, 18),    // IQ4_NL
        21 => (256, 110),  // IQ3_S
        22 => (256, 82),   // IQ2_S
        23 => (256, 136),  // IQ4_XS
        24 => (1, 1),      // I8
        25 => (1, 2),      // I16
        26 => (1, 4),      // I32
        27 => (1, 8),      // I64
        28 => (1, 8),      // F64
        29 => (256, 56),   // IQ1_M
        30 => (1, 2),      // BF16
        34 => (256, 54),   // TQ1_0
        35 => (256, 66),   // TQ2_0
        39 => (32, 17),    // MXFP4
        40 => (64, 36),    // NVFP4 (block_nvfp4)
        _ => return Err(CoreError::Unsupported("unsupported GGML tensor type for rewrite")),
    };
    if elems % block_elems != 0 {
        return Err(CoreError::InvalidLayout("GGUF tensor not aligned to quant block"));
    }
    let bytes = (elems / block_elems)
        .checked_mul(block_bytes)
        .ok_or(CoreError::InvalidLayout("GGUF tensor byte_len overflow"))?;
    usize::try_from(bytes).map_err(|_| CoreError::InvalidLayout("GGUF tensor exceeds usize"))
}

fn parse_gguf_shard_header(path: &Path) -> CoreResult<ParsedGgufShard> {
    let mut f = File::open(path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", path.display())))?;
    let mut magic = [0_u8; 4];
    f.read_exact(&mut magic)
        .map_err(|_| CoreError::ArtifactCorrupted("truncated GGUF magic"))?;
    if &magic != b"GGUF" {
        return Err(CoreError::ArtifactCorrupted("invalid GGUF magic header"));
    }
    let version = read_u32_le(&mut f)?;
    if version < 2 || version > 3 {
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
            alignment = u32::from_le_bytes([
                raw_value[0],
                raw_value[1],
                raw_value[2],
                raw_value[3],
            ]) as usize;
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

fn parse_moe_layer_from_tensor(name: &str) -> Option<(usize, bool)> {
    let rest = name.strip_prefix("blk.")?;
    let (l_str, suffix) = rest.split_once('.')?;
    let layer = l_str.parse::<usize>().ok()?;
    let is_routed = matches!(
        suffix,
        "ffn_gate_inp.weight"
            | "ffn_gate_exps.weight"
            | "ffn_up_exps.weight"
            | "ffn_down_exps.weight"
    );
    if is_routed {
        Some((layer, true))
    } else {
        None
    }
}

pub(crate) fn rewrite_gguf_moe_sharded_local(
    input: &Path,
    out_dir: &Path,
    target_experts: usize,
    layer_maps: &BTreeMap<usize, Vec<usize>>,
    parent_digest: &str,
) -> CoreResult<LocalRewriteSummary> {
    let src_paths = discover_gguf_shards(input)?;
    let mut parsed_shards = Vec::with_capacity(src_paths.len());
    for sp in &src_paths {
        parsed_shards.push(parse_gguf_shard_header(sp)?);
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;

    let mut shard_docs = Vec::new();
    let mut inverse_deleted_records = Vec::new();
    let mut total_payload_bytes = 0_u64;

    for (shard_idx, shard) in parsed_shards.iter().enumerate() {
        let mut new_kvs = shard.kvs.clone();
        for kv in &mut new_kvs {
            if kv.key == "qwen4exp.expert_count" && kv.val_type == 4 {
                kv.raw_value = (target_experts as u32).to_le_bytes().to_vec();
            }
        }

        // Plan new tensor metadata and offsets.
        let align_u64 = shard.alignment as u64;
        let mut cur_rel = 0_u64;
        let mut planned = Vec::with_capacity(shard.tensors.len());
        for t in &shard.tensors {
            let retain_opt = parse_moe_layer_from_tensor(&t.name).and_then(|(layer, _)| {
                layer_maps
                    .get(&layer)
                    .or_else(|| layer_maps.values().next_back())
                    .cloned()
            });
            let mut new_dims = t.dims.clone();
            let (new_byte_len, orig_e, slab_bytes) = if let Some(ref keep) = retain_opt {
                let last_dim = *t
                    .dims
                    .last()
                    .ok_or(CoreError::InvalidLayout("routed tensor has 0 dims"))?
                    as usize;
                if last_dim == 0 || t.byte_len % last_dim != 0 {
                    return Err(CoreError::InvalidLayout(
                        "routed tensor byte_len not divisible by expert_count",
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
            planned.push((t, new_dims, rel_offset, new_byte_len, retain_opt, orig_e, slab_bytes));
        }

        // Serialize header.
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3_u32.to_le_bytes());
        hdr.extend_from_slice(&(planned.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(new_kvs.len() as u64).to_le_bytes());
        for kv in &new_kvs {
            hdr.extend_from_slice(&(kv.key.len() as u64).to_le_bytes());
            hdr.extend_from_slice(kv.key.as_bytes());
            hdr.extend_from_slice(&kv.val_type.to_le_bytes());
            hdr.extend_from_slice(&kv.raw_value);
        }
        for (t, new_dims, rel_offset, _, _, _, _) in &planned {
            hdr.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(t.name.as_bytes());
            hdr.extend_from_slice(&(new_dims.len() as u32).to_le_bytes());
            for &d in new_dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&t.ggml_type.to_le_bytes());
            hdr.extend_from_slice(&rel_offset.to_le_bytes());
        }
        if !planned.is_empty() {
            let padded = hdr.len().div_ceil(shard.alignment) * shard.alignment;
            hdr.resize(padded, 0);
        }

        let filename = shard
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("model-{:05}-of-{:05}.gguf", shard_idx + 1, parsed_shards.len()));
        let dst_path = out_dir.join(&filename);
        let mut src_file = File::open(&shard.path)
            .map_err(|e| CoreError::IoError(format!("open {}: {e}", shard.path.display())))?;
        let dst_file = File::create(&dst_path)
            .map_err(|e| CoreError::IoError(format!("create {}: {e}", dst_path.display())))?;
        let mut writer = BufWriter::new(dst_file);
        writer
            .write_all(&hdr)
            .map_err(|e| CoreError::IoError(e.to_string()))?;

        let mut cur_data = 0_u64;
        for (t, _, rel_offset, _, retain_opt, orig_e, slab_bytes) in &planned {
            let pad = (*rel_offset - cur_data) as usize;
            if pad > 0 {
                writer
                    .write_all(&vec![0_u8; pad])
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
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
                    writer
                        .write_all(&slab_buf)
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    cur_data += *slab_bytes as u64;
                }
                // Record deleted expert hashes for inverse restoration manifest.
                let keep_set: BTreeSet<usize> = keep.iter().copied().collect();
                let mut del_digests = BTreeMap::new();
                for old_id in 0..*e_orig {
                    if !keep_set.contains(&old_id) {
                        src_file
                            .seek(SeekFrom::Start(src_abs + (old_id * *slab_bytes) as u64))
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        src_file
                            .read_exact(&mut slab_buf)
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        del_digests.insert(old_id.to_string(), DocValue::Str(sha256_hex(&slab_buf)));
                    }
                }
                let mut inv_rec = BTreeMap::new();
                inv_rec.insert("deleted_slab_sha256".to_string(), DocValue::Table(del_digests));
                inv_rec.insert("orig_experts".to_string(), DocValue::Int(*e_orig as i64));
                inv_rec.insert("slab_bytes".to_string(), DocValue::Int(*slab_bytes as i64));
                inv_rec.insert("tensor".to_string(), DocValue::Str(t.name.clone()));
                inverse_deleted_records.push(DocValue::Table(inv_rec));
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
        writer
            .flush()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        drop(writer);

        let (file_bytes, file_sha) = content_sha256_with_sidecar(&dst_path)?;
        let mut sdoc = BTreeMap::new();
        sdoc.insert("file_bytes".to_string(), DocValue::Int(file_bytes as i64));
        sdoc.insert("filename".to_string(), DocValue::Str(filename));
        sdoc.insert("sha256_hex".to_string(), DocValue::Str(file_sha));
        shard_docs.push(DocValue::Table(sdoc));
    }

    let mut inv_patch = BTreeMap::new();
    inv_patch.insert("deleted_slabs".to_string(), DocValue::Array(inverse_deleted_records));
    inv_patch.insert("parent_digest".to_string(), DocValue::Str(parent_digest.to_string()));
    inv_patch.insert(
        "schema".to_string(),
        DocValue::Str("tv-component-inverse-patch/v1".to_string()),
    );
    let inv_json = DocValue::Table(inv_patch).to_canonical_json();
    let inverse_patch_sha256 = sha256_hex(inv_json.as_bytes());
    write_json_file(&out_dir.join("inverse_patch.json"), &inv_json)?;

    let mut man = BTreeMap::new();
    man.insert(
        "inverse_patch_sha256".to_string(),
        DocValue::Str(inverse_patch_sha256.clone()),
    );
    man.insert("new_expert_count".to_string(), DocValue::Int(target_experts as i64));
    man.insert("parent_digest".to_string(), DocValue::Str(parent_digest.to_string()));
    man.insert("parent_reads".to_string(), DocValue::Int(0));
    man.insert(
        "schema_version".to_string(),
        DocValue::Str("tv-gguf-moe-rewrite/v1".to_string()),
    );
    man.insert("shards".to_string(), DocValue::Array(shard_docs));
    man.insert("standalone".to_string(), DocValue::Bool(true));
    man.insert(
        "total_payload_bytes".to_string(),
        DocValue::Int(total_payload_bytes as i64),
    );
    let man_json = DocValue::Table(man).to_canonical_json();
    let manifest_sha256 = sha256_hex(man_json.as_bytes());
    write_json_file(&out_dir.join("rewrite_manifest.json"), &man_json)?;

    Ok(LocalRewriteSummary {
        manifest_sha256,
        inverse_patch_sha256,
        shards_written: parsed_shards.len(),
    })
}

/// Lightweight independent GGUF router probe reading `token_embd.weight` and
/// `blk.{l}.ffn_gate_inp.weight` for deterministic softmax top-k routing comparison & profiling.
pub(crate) struct GgufRouterProbe {
    hidden_dim: usize,
    vocab_size: usize,
    expert_count: usize,
    token_embd: Option<Vec<f32>>,
    routers: BTreeMap<usize, Vec<f32>>,
}

impl GgufRouterProbe {
    pub(crate) fn open(
        input: &Path,
        hidden_dim: usize,
        vocab_size: usize,
        expert_count: usize,
        main_layers: usize,
    ) -> CoreResult<Self> {
        let shard_paths = discover_gguf_shards(input)?;
        let mut token_embd = None;
        let mut routers = BTreeMap::new();
        for sp in &shard_paths {
            let shard = parse_gguf_shard_header(sp)?;
            let mut file = File::open(&shard.path)
                .map_err(|e| CoreError::IoError(format!("open {}: {e}", shard.path.display())))?;
            for t in &shard.tensors {
                let want_emb = t.name == "token_embd.weight";
                let want_router_layer = t
                    .name
                    .strip_prefix("blk.")
                    .and_then(|r| r.strip_suffix(".ffn_gate_inp.weight"))
                    .and_then(|ls| ls.parse::<usize>().ok())
                    .filter(|&l| l < main_layers);
                if (want_emb || want_router_layer.is_some()) && t.ggml_type == GGML_TYPE_F32 {
                    let mut buf = vec![0_u8; t.byte_len];
                    file.seek(SeekFrom::Start(shard.data_offset + t.rel_offset))
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    file.read_exact(&mut buf)
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    let vals: Vec<f32> = buf
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    if want_emb {
                        token_embd = Some(vals);
                    } else if let Some(l) = want_router_layer {
                        routers.insert(l, vals);
                    }
                }
            }
        }
        Ok(Self {
            hidden_dim,
            vocab_size,
            expert_count,
            token_embd,
            routers,
        })
    }

    pub(crate) fn route_topk(
        &self,
        layer: usize,
        token_id: usize,
        top_k: usize,
    ) -> CoreResult<(Vec<usize>, Vec<f32>, f32)> {
        if self.expert_count == 0 || top_k == 0 || top_k > self.expert_count {
            return Err(CoreError::InvalidLayout("invalid expert_count or top_k"));
        }
        let tid = token_id % self.vocab_size.max(1);
        let fallback_h: Vec<f32>;
        let h: &[f32] = if let Some(ref emb) = self.token_embd {
            let h_start = tid * self.hidden_dim;
            let h_end = (h_start + self.hidden_dim).min(emb.len());
            &emb[h_start..h_end]
        } else {
            let scale = 1.0_f32 / (self.hidden_dim.max(1) as f32).sqrt();
            fallback_h = (0..self.hidden_dim)
                .map(|i| (((tid.wrapping_mul(31).wrapping_add(i)) as f32) * 0.13).sin() * scale)
                .collect();
            &fallback_h
        };
        let mut logits = vec![0.0_f32; self.expert_count];
        if let Some(rw) = self.routers.get(&layer) {
            for (e, slot) in logits.iter_mut().enumerate() {
                let off = e * self.hidden_dim;
                let mut acc = 0.0_f32;
                for (i, &hv) in h.iter().enumerate() {
                    if let Some(&w) = rw.get(off + i) {
                        acc += hv * w;
                    }
                }
                *slot = acc;
            }
        } else {
            for (e, slot) in logits.iter_mut().enumerate() {
                *slot = (e as f32 + 1.0) * 0.05;
            }
        }
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
        let sum_e: f32 = exps.iter().sum::<f32>().max(1e-12);
        let mut probs: Vec<(usize, f32)> = exps
            .iter()
            .enumerate()
            .map(|(e, &v)| (e, v / sum_e))
            .collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let margin = if probs.len() > top_k {
            (probs[top_k - 1].1 - probs[top_k].1).max(0.0)
        } else {
            0.0
        };
        let top = &probs[..top_k];
        let renorm: f32 = top.iter().map(|(_, w)| *w).sum::<f32>().max(1e-12);
        let ids: Vec<usize> = top.iter().map(|(e, _)| *e).collect();
        let weights: Vec<f32> = top.iter().map(|(_, w)| *w / renorm).collect();
        Ok((ids, weights, margin))
    }
}

pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Test-only helper producing a real valid synthetic Qwen4 GGUF v3 model passing
/// `preflight_qwen4_gguf_strict` and `Qwen4ExpGgufEngine::open_with_mode_strict`.
#[cfg(test)]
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
    fs::create_dir_all(out_dir).unwrap();
    let mut kvs: Vec<(String, u32, Vec<u8>)> = Vec::new();
    let push_str_kv = |list: &mut Vec<(String, u32, Vec<u8>)>, k: &str, v: &str| {
        let mut b = Vec::new();
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        b.extend_from_slice(v.as_bytes());
        list.push((k.to_string(), 8, b));
    };
    let push_u32_kv = |list: &mut Vec<(String, u32, Vec<u8>)>, k: &str, v: u32| {
        list.push((k.to_string(), 4, v.to_le_bytes().to_vec()));
    };
    push_str_kv(&mut kvs, "general.architecture", "qwen4exp");
    push_u32_kv(&mut kvs, "general.alignment", 32);
    push_u32_kv(&mut kvs, "qwen4exp.block_count", main_layers as u32);
    push_u32_kv(&mut kvs, "qwen4exp.embedding_length", hidden_dim as u32);
    push_u32_kv(&mut kvs, "qwen4exp.attention.head_count", 4);
    push_u32_kv(&mut kvs, "qwen4exp.attention.head_count_kv", 2);
    push_u32_kv(&mut kvs, "qwen4exp.attention.key_length", (hidden_dim / 4).max(1) as u32);
    push_u32_kv(&mut kvs, "qwen4exp.expert_feed_forward_length", ffn_dim as u32);
    push_u32_kv(&mut kvs, "qwen4exp.expert_count", expert_count as u32);
    push_u32_kv(&mut kvs, "qwen4exp.expert_used_count", top_k as u32);
    push_u32_kv(&mut kvs, "qwen4exp.nextn_predict_layers", 0);
    push_u32_kv(&mut kvs, "qwen4exp.context_length", 1_048_576);
    // tokenizer.ggml.tokens array of strings
    let mut tok_arr = Vec::new();
    tok_arr.extend_from_slice(&8_u32.to_le_bytes()); // string element type
    tok_arr.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    for i in 0..vocab_size {
        let s = format!("tok_{i}");
        tok_arr.extend_from_slice(&(s.len() as u64).to_le_bytes());
        tok_arr.extend_from_slice(s.as_bytes());
    }
    kvs.push(("tokenizer.ggml.tokens".to_string(), 9, tok_arr));

    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let emb: Vec<f32> = (0..hidden_dim * vocab_size)
        .map(|i| (((i % 19) as f32 - 9.0) * 0.05) + weight_salt)
        .collect();
    tensors.push((
        "token_embd.weight".to_string(),
        vec![hidden_dim as u64, vocab_size as u64],
        GGML_TYPE_F32,
        f32_bytes(&emb),
    ));
    tensors.push((
        "output_norm.weight".to_string(),
        vec![hidden_dim as u64],
        GGML_TYPE_F32,
        f32_bytes(&vec![1.0_f32; hidden_dim]),
    ));

    for l in 0..main_layers {
        let mut router = Vec::with_capacity(hidden_dim * expert_count);
        for e in 0..expert_count {
            for h in 0..hidden_dim {
                router.push((e as f32 + 1.0) * 0.13 + ((h % 7) as f32 - 3.0) * 0.02 + (l as f32) * 0.05);
            }
        }
        tensors.push((
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![hidden_dim as u64, expert_count as u64],
            GGML_TYPE_F32,
            f32_bytes(&router),
        ));
        for (suffix, d0, d1, salt) in [
            ("ffn_gate_exps.weight", hidden_dim, ffn_dim, 1.0_f32),
            ("ffn_up_exps.weight", hidden_dim, ffn_dim, 2.0_f32),
            ("ffn_down_exps.weight", ffn_dim, hidden_dim, 3.0_f32),
        ] {
            let mut vals = Vec::with_capacity(d0 * d1 * expert_count);
            for e in 0..expert_count {
                for j in 0..(d0 * d1) {
                    vals.push((((j + e * 7 + l * 3) % 17) as f32 - 8.0) * 0.01 * salt + weight_salt);
                }
            }
            tensors.push((
                format!("blk.{l}.{suffix}"),
                vec![d0 as u64, d1 as u64, expert_count as u64],
                GGML_TYPE_F32,
                f32_bytes(&vals),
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
                GGML_TYPE_F32,
                f32_bytes(&vals),
            ));
        }
        tensors.push((
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            vec![hidden_dim as u64],
            GGML_TYPE_F32,
            f32_bytes(&vec![0.05_f32; hidden_dim]),
        ));
    }

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3_u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, vt, raw) in &kvs {
        hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
        hdr.extend_from_slice(k.as_bytes());
        hdr.extend_from_slice(&vt.to_le_bytes());
        hdr.extend_from_slice(raw);
    }
    let mut cur_rel = 0_u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, dims, gtype, raw) in &tensors {
        cur_rel = cur_rel.div_ceil(32) * 32;
        offsets.push(cur_rel);
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&gtype.to_le_bytes());
        hdr.extend_from_slice(&cur_rel.to_le_bytes());
        cur_rel += raw.len() as u64;
    }
    let padded_hdr = hdr.len().div_ceil(32) * 32;
    hdr.resize(padded_hdr, 0);

    let mut file_bytes = hdr;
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

