//! Low-level shard discovery, split-completeness checks, SafeTensors header/bounds/overlap
//! verification, required-weight validation, real tokenizer/chat-template SHA-256 extraction,
//! and streaming byte-range hashing for [`crate::artifact_binder`].

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use tensvode_backend_core::DType;
use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_loader_gguf::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I8, GGML_TYPE_I32, GgufValue,
    ShardedGgufReader,
};
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, sha256_file};
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_config::loop_models::GenericModelFamily;
use tensvode_model_ir::{ComposeFamilyId, full_tokenizer_sha256, sha256_hex};

use super::{BoundShardInfo, BoundTensorRecord};

const MAX_FULL_BUFFER_SAFETENSORS_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Parsed fields from HuggingFace `config.json`, resolving nested `llm_config` (Nemotron-H /
/// Comet) and `text_config` faithfully.
pub(crate) struct ParsedHfConfigFields {
    pub model_type: String,
    pub family: ComposeFamilyId,
    pub hidden_dim: Option<usize>,
    pub num_layers: Option<usize>,
    pub vocab_size: Option<usize>,
    pub unpadded_vocab_size: Option<usize>,
    pub declared_context_len: Option<usize>,
    pub is_moe: bool,
}

pub(crate) fn parse_hf_config_fields(doc: &DocValue) -> ParsedHfConfigFields {
    let llm_cfg = doc.get("llm_config");
    let text_cfg = doc.get("text_config");

    let lookup_str = |key: &str| -> Option<String> {
        llm_cfg
            .and_then(|c| c.get(key))
            .and_then(DocValue::as_str)
            .or_else(|| text_cfg.and_then(|c| c.get(key)).and_then(DocValue::as_str))
            .or_else(|| doc.get(key).and_then(DocValue::as_str))
            .map(str::to_ascii_lowercase)
    };
    let lookup_usize = |key: &str| -> Option<usize> {
        llm_cfg
            .and_then(|c| c.get(key))
            .and_then(DocValue::as_usize)
            .or_else(|| {
                text_cfg
                    .and_then(|c| c.get(key))
                    .and_then(DocValue::as_usize)
            })
            .or_else(|| doc.get(key).and_then(DocValue::as_usize))
    };

    let root_mt = doc
        .get("model_type")
        .and_then(DocValue::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let nested_mt = lookup_str("model_type").unwrap_or_default();
    let model_type =
        if !nested_mt.is_empty() && (nested_mt.contains("nemotron") || root_mt.is_empty()) {
            nested_mt
        } else if !root_mt.is_empty() {
            root_mt
        } else {
            "unknown".to_string()
        };

    let has_nemotron = model_type.contains("nemotron")
        || model_type.contains("comet")
        || llm_cfg
            .and_then(|c| c.get("hybrid_override_pattern"))
            .is_some()
        || doc.get("hybrid_override_pattern").is_some();

    let family = if has_nemotron {
        ComposeFamilyId::ExternalOpaque("nemotron_h".to_string())
    } else {
        match model_type.as_str() {
            "deepseek_v41" | "deepseek_v41_text" => {
                ComposeFamilyId::ExternalOpaque("deepseek_v41".to_string())
            }
            "deepseek_v3" => ComposeFamilyId::DeepSeekMla,
            "modernbert" => ComposeFamilyId::ModernBert,
            "qwen3_moe" | "qwen3_5_moe" => ComposeFamilyId::Generic(GenericModelFamily::Qwen3MoE),
            "gemma4" | "gemma4_text" | "hunyuan_dense" | "hunyuan" => ComposeFamilyId::DenseHf,
            "gemma3" | "gemma3_text" | "translategemma" => {
                ComposeFamilyId::Generic(GenericModelFamily::Gemma3)
            }
            "mistral" => ComposeFamilyId::Generic(GenericModelFamily::Mistral),
            "sensenova_loop" => ComposeFamilyId::Generic(GenericModelFamily::SenseNovaLoop),
            "qwen4_moe" | "qwen4_hybrid" | "qwen4exp" => ComposeFamilyId::Qwen4Reference,
            "qwen2" | "qwen2_5" | "qwen3" | "qwen3_5" | "qwen3_8" | "llama" | "smollm2" => {
                ComposeFamilyId::DenseHf
            }
            other => ComposeFamilyId::ExternalOpaque(other.to_string()),
        }
    };

    let hidden_dim = lookup_usize("hidden_size");
    let num_layers = lookup_usize("num_hidden_layers");
    let vocab_size = lookup_usize("vocab_size");
    let unpadded_vocab_size = lookup_usize("unpadded_vocab_size");
    let declared_context_len = lookup_usize("max_position_embeddings")
        .or_else(|| lookup_usize("max_sequence_length"))
        .or_else(|| lookup_usize("context_length"));
    let is_moe = lookup_usize("n_routed_experts").unwrap_or(0) > 0
        || lookup_usize("num_local_experts").unwrap_or(0) > 0
        || lookup_usize("num_experts").unwrap_or(0) > 0;

    ParsedHfConfigFields {
        model_type,
        family,
        hidden_dim,
        num_layers,
        vocab_size,
        unpadded_vocab_size,
        declared_context_len,
        is_moe,
    }
}

/// Computes full 64-hex SHA-256 over ALL embedded GGUF tokenizer tokens, merges, and special IDs
/// (never 16-char truncated hex or a constant fallback!).
pub(crate) fn extract_gguf_embedded_tokenizer_full_sha256(
    meta: &BTreeMap<String, GgufValue>,
) -> Option<(String, usize)> {
    let GgufValue::Array(tok_arr) = meta.get("tokenizer.ggml.tokens")? else {
        return None;
    };
    if tok_arr.is_empty() {
        return None;
    }
    let mut vocab = Vec::with_capacity(tok_arr.len());
    for item in tok_arr {
        if let GgufValue::Str(s) = item {
            vocab.push(s.clone());
        } else {
            return None;
        }
    }
    let mut merges = Vec::new();
    if let Some(GgufValue::Array(m_arr)) = meta.get("tokenizer.ggml.merges") {
        for item in m_arr {
            if let GgufValue::Str(s) = item {
                merges.push(s.clone());
            }
        }
    }
    let mut specials = BTreeMap::new();
    for key in [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.unknown_token_id",
    ] {
        if let Some(id) = gguf_meta_usize(meta, key) {
            specials.insert(key.to_string(), id as u32);
        }
    }
    let count = vocab.len();
    let digest = full_tokenizer_sha256(&vocab, &merges, &specials);
    Some((digest, count))
}

pub(super) fn extract_gguf_real_tokenizer_digest(
    reader: &ShardedGgufReader,
    path: &Path,
) -> CoreResult<(Option<String>, Option<usize>)> {
    if let Some((digest, vocab_len)) =
        extract_gguf_embedded_tokenizer_full_sha256(reader.metadata())
    {
        return Ok((Some(digest), Some(vocab_len)));
    }
    let dir = if path.is_dir() {
        Some(path)
    } else {
        path.parent()
    };
    if let Some(d) = dir {
        return extract_hf_real_tokenizer_digest(d);
    }
    Ok((None, None))
}

pub(super) fn extract_hf_real_tokenizer_digest(
    dir: &Path,
) -> CoreResult<(Option<String>, Option<usize>)> {
    let tok_path = dir.join("tokenizer.json");
    if !tok_path.is_file() {
        return Ok((None, None));
    }
    let bytes =
        fs::read(&tok_path).map_err(|e| CoreError::IoError(format!("read tokenizer.json: {e}")))?;
    let tok = HfJsonTokenizer::from_tokenizer_json_bytes(&bytes)?;
    let vocab_size = tok.vocab_size();
    let digest = sha256_hex(&bytes);
    Ok((Some(digest), Some(vocab_size)))
}

pub(super) fn extract_hf_chat_template_digest(dir: &Path) -> CoreResult<Option<String>> {
    let jinja = dir.join("chat_template.jinja");
    if jinja.is_file() {
        let bytes = fs::read(&jinja)
            .map_err(|e| CoreError::IoError(format!("read chat_template.jinja: {e}")))?;
        if !bytes.is_empty() {
            return Ok(Some(sha256_hex(&bytes)));
        }
    }
    let tc_path = dir.join("tokenizer_config.json");
    if tc_path.is_file() {
        let raw = fs::read_to_string(&tc_path)
            .map_err(|e| CoreError::IoError(format!("read tokenizer_config.json: {e}")))?;
        if let Ok(doc) = parse_json_doc(&raw)
            && let Some(tmpl) = doc.get("chat_template").and_then(DocValue::as_str)
            && !tmpl.is_empty()
        {
            return Ok(Some(sha256_hex(tmpl.as_bytes())));
        }
    }
    Ok(None)
}

pub(super) fn tokenizer_vocab_compatible(
    tok_vocab: usize,
    model_vocab: usize,
    unpadded_vocab: Option<usize>,
) -> bool {
    if tok_vocab == 0 || model_vocab == 0 || tok_vocab > model_vocab {
        return false;
    }
    if tok_vocab == model_vocab {
        return true;
    }
    if let Some(unpad) = unpadded_vocab
        && tok_vocab == unpad
    {
        return true;
    }
    let diff = model_vocab - tok_vocab;
    diff.saturating_mul(20) <= model_vocab
}

pub(super) fn verify_gguf_required_weights(
    reader: &ShardedGgufReader,
    arch: &str,
    hidden_dim: usize,
    num_layers: usize,
    vocab_size: usize,
) -> CoreResult<()> {
    let emb = reader
        .tensor_info("token_embd.weight")
        .ok_or(CoreError::ArtifactCorrupted(
            "GGUF missing required token_embd.weight",
        ))?;
    if emb.dims.len() != 2 || emb.dims[0] != hidden_dim || emb.dims[1] != vocab_size {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF token_embd.weight dimensions mismatch with metadata hidden_dim/vocab_size",
        ));
    }
    let has_norm = reader.tensor_info("output_norm.weight").is_some()
        || reader.tensor_info("output_hc_norm.weight").is_some();
    if !has_norm {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF missing required final output_norm.weight",
        ));
    }
    let nextn =
        gguf_meta_usize(reader.metadata(), &format!("{arch}.nextn_predict_layers")).unwrap_or(0);
    let main_layers = num_layers
        .checked_sub(nextn)
        .filter(|&m| m > 0)
        .ok_or(CoreError::Config(
            "GGUF block_count must exceed nextn_predict_layers",
        ))?;
    let expert_count =
        gguf_meta_usize(reader.metadata(), &format!("{arch}.expert_count")).unwrap_or(0);

    for l in 0..main_layers {
        let prefix = format!("blk.{l}.");
        if expert_count > 0 {
            let gate_name = format!("{prefix}ffn_gate_inp.weight");
            let gate_loc = reader
                .tensor_info(&gate_name)
                .ok_or(CoreError::ArtifactCorrupted(
                    "GGUF MoE layer missing required ffn_gate_inp.weight router",
                ))?;
            if gate_loc.dims.last().copied() != Some(expert_count) {
                return Err(CoreError::ArtifactCorrupted(
                    "GGUF MoE router output dimension mismatch with expert_count",
                ));
            }
        } else if !reader.tensor_names().any(|n| n.starts_with(&prefix)) {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF missing required tensors for declared layer",
            ));
        }
    }
    Ok(())
}

pub(super) fn verify_hf_required_weights(
    tensors: &BTreeMap<String, BoundTensorRecord>,
    hidden_dim: usize,
    num_layers: usize,
    vocab_size: usize,
    is_moe: bool,
) -> CoreResult<()> {
    let embed_candidates = [
        "model.embed_tokens.weight",
        "backbone.embeddings.weight",
        "transformer.wte.weight",
        "embeddings.word_embeddings.weight",
        "embed_tokens.weight",
    ];
    let embed = embed_candidates
        .iter()
        .find_map(|k| tensors.get(*k))
        .ok_or(CoreError::ArtifactCorrupted(
            "HF artifact missing required token embedding weight",
        ))?;
    if embed.dims.len() != 2 || embed.dims[0] != vocab_size || embed.dims[1] != hidden_dim {
        return Err(CoreError::ArtifactCorrupted(
            "HF token embedding shape disagrees with config vocab_size/hidden_size",
        ));
    }
    let norm_candidates = [
        "model.norm.weight",
        "backbone.norm_f.weight",
        "transformer.ln_f.weight",
        "model.final_norm.weight",
        "norm.weight",
    ];
    let norm = norm_candidates.iter().find_map(|k| tensors.get(*k)).ok_or(
        CoreError::ArtifactCorrupted("HF artifact missing required final norm weight"),
    )?;
    if norm.dims != vec![hidden_dim] {
        return Err(CoreError::ArtifactCorrupted(
            "HF final norm weight shape disagrees with config hidden_size",
        ));
    }

    for l in 0..num_layers {
        let p_model = format!("model.layers.{l}.");
        let p_backbone = format!("backbone.layers.{l}.");
        let p_plain = format!("layers.{l}.");
        let has_layer = tensors.keys().any(|k| {
            k.starts_with(&p_model) || k.starts_with(&p_backbone) || k.starts_with(&p_plain)
        });
        if !has_layer {
            return Err(CoreError::ArtifactCorrupted(
                "HF artifact missing required tensors for declared layer",
            ));
        }
        if is_moe {
            let has_gate = tensors.keys().any(|k| {
                (k.starts_with(&p_model) || k.starts_with(&p_backbone) || k.starts_with(&p_plain))
                    && (k.contains("gate.weight") || k.contains("router"))
            });
            if !has_gate {
                return Err(CoreError::ArtifactCorrupted(
                    "HF MoE artifact missing required router gate weight for layer",
                ));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(super) struct ParsedStEntry {
    pub name: String,
    pub dtype: DType,
    pub dims: Vec<usize>,
    pub file_offset: u64,
    pub byte_len: u64,
}

pub(super) fn inspect_safetensors_shard_headers(path: &Path) -> CoreResult<Vec<ParsedStEntry>> {
    let flen = fs::metadata(path)
        .map_err(|e| CoreError::IoError(format!("stat safetensors {}: {e}", path.display())))?
        .len();
    validate_safetensors_shard_strict(path, flen)
}

pub(super) fn validate_safetensors_shard_strict(
    path: &Path,
    file_len: u64,
) -> CoreResult<Vec<ParsedStEntry>> {
    if file_len < 8 {
        return Err(CoreError::ArtifactCorrupted(
            "SafeTensors shard shorter than 8-byte header prefix",
        ));
    }
    if file_len <= MAX_FULL_BUFFER_SAFETENSORS_BYTES {
        let raw = fs::read(path)
            .map_err(|e| CoreError::IoError(format!("read safetensors {}: {e}", path.display())))?;
        let parsed = ParsedSafeTensors::parse_and_validate(&raw)?;
        let data_base =
            8_u64
                .checked_add(parsed.header_len as u64)
                .ok_or(CoreError::ArtifactCorrupted(
                    "SafeTensors data_base overflow",
                ))?;
        let mut out = Vec::with_capacity(parsed.entries.len());
        for ent in parsed.entries.values() {
            let file_offset = data_base.checked_add(ent.data_start as u64).ok_or(
                CoreError::ArtifactCorrupted("SafeTensors file_offset overflow"),
            )?;
            let byte_len = (ent.data_end - ent.data_start) as u64;
            let end_off = file_offset
                .checked_add(byte_len)
                .ok_or(CoreError::ArtifactCorrupted("SafeTensors end_off overflow"))?;
            if end_off > file_len {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors tensor span exceeds shard EOF",
                ));
            }
            out.push(ParsedStEntry {
                name: ent.name.clone(),
                dtype: ent.dtype,
                dims: ent.shape.as_slice().to_vec(),
                file_offset,
                byte_len,
            });
        }
        return Ok(out);
    }

    let mut f = File::open(path)
        .map_err(|e| CoreError::IoError(format!("open safetensors {}: {e}", path.display())))?;
    let mut len_buf = [0_u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|_| CoreError::ArtifactCorrupted("failed reading SafeTensors header length"))?;
    let hdr_len_u64 = u64::from_le_bytes(len_buf);
    let hdr_len = usize::try_from(hdr_len_u64)
        .map_err(|_| CoreError::ArtifactCorrupted("SafeTensors header length overflow"))?;
    if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CoreError::ArtifactCorrupted(
            "SafeTensors header length zero or exceeds 16 MiB",
        ));
    }
    let data_base = 8_u64
        .checked_add(hdr_len_u64)
        .ok_or(CoreError::ArtifactCorrupted(
            "SafeTensors data_base overflow",
        ))?;
    if data_base > file_len {
        return Err(CoreError::ArtifactCorrupted(
            "SafeTensors header extends past shard EOF",
        ));
    }
    let mut hdr_bytes = vec![0_u8; hdr_len];
    f.read_exact(&mut hdr_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("truncated SafeTensors header"))?;
    let hdr_str = std::str::from_utf8(&hdr_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("non-UTF-8 SafeTensors header"))?;
    let doc = parse_json_doc(hdr_str)?;
    let table = doc.as_table().ok_or(CoreError::ArtifactCorrupted(
        "SafeTensors header must be JSON object",
    ))?;

    let mut out = Vec::new();
    let mut intervals: Vec<(u64, u64)> = Vec::new();
    for (name, val) in table {
        if name == "__metadata__" {
            continue;
        }
        let dt_str =
            val.get("dtype")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "SafeTensors tensor missing dtype",
                ))?;
        let dtype = parse_safetensors_dtype_str(dt_str)?;
        let shape_arr =
            val.get("shape")
                .and_then(DocValue::as_array)
                .ok_or(CoreError::ArtifactCorrupted(
                    "SafeTensors tensor missing shape",
                ))?;
        let mut dims = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            dims.push(d.as_usize().ok_or(CoreError::ArtifactCorrupted(
                "invalid SafeTensors shape dim",
            ))?);
        }
        let offs = val.get("data_offsets").and_then(DocValue::as_array).ok_or(
            CoreError::ArtifactCorrupted("SafeTensors tensor missing data_offsets"),
        )?;
        if offs.len() != 2 {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors data_offsets must have length 2",
            ));
        }
        let start = offs[0]
            .as_usize()
            .ok_or(CoreError::ArtifactCorrupted("invalid data_offsets[0]"))?
            as u64;
        let end = offs[1]
            .as_usize()
            .ok_or(CoreError::ArtifactCorrupted("invalid data_offsets[1]"))?
            as u64;
        let numel = dims
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::ArtifactCorrupted("SafeTensors element overflow"))?;
        let expected_bytes = (numel as u64)
            .checked_mul(dtype.element_bytes() as u64)
            .ok_or(CoreError::ArtifactCorrupted(
                "SafeTensors byte size overflow",
            ))?;
        if end < start || (end - start) != expected_bytes {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors data_offsets mismatch with checked shape*dtype",
            ));
        }
        let file_offset = data_base
            .checked_add(start)
            .ok_or(CoreError::ArtifactCorrupted(
                "SafeTensors file_offset overflow",
            ))?;
        let end_off = data_base
            .checked_add(end)
            .ok_or(CoreError::ArtifactCorrupted("SafeTensors end_off overflow"))?;
        if end_off > file_len {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors tensor span exceeds shard EOF",
            ));
        }
        intervals.push((start, end));
        out.push(ParsedStEntry {
            name: name.clone(),
            dtype,
            dims,
            file_offset,
            byte_len: expected_bytes,
        });
    }

    intervals.sort_unstable_by_key(|(s, _)| *s);
    let mut cursor = 0_u64;
    for (s, e) in intervals {
        if s != cursor || s > e {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors overlapping or non-contiguous data_offsets",
            ));
        }
        cursor = e;
    }
    if data_base.checked_add(cursor) != Some(file_len) {
        return Err(CoreError::ArtifactCorrupted(
            "SafeTensors data section does not match shard EOF",
        ));
    }
    Ok(out)
}

fn parse_safetensors_dtype_str(s: &str) -> CoreResult<DType> {
    match s {
        "F32" => Ok(DType::FP32),
        "F16" => Ok(DType::FP16),
        "BF16" => Ok(DType::BF16),
        "F8_E4M3" => Ok(DType::FP8E4M3),
        "F8_E5M2" => Ok(DType::FP8E5M2),
        "F8_E8M0" => Ok(DType::FP8E8M0),
        "I8" => Ok(DType::INT8),
        "I32" => Ok(DType::INT32),
        _ => Err(CoreError::ArtifactCorrupted(
            "unsupported SafeTensors dtype string",
        )),
    }
}

pub(crate) fn discover_all_gguf_shards(path: &Path) -> CoreResult<Vec<PathBuf>> {
    if path.is_dir() {
        return discover_gguf_files_in_dir(path);
    }
    if path.is_file() && has_extension_ci(path, "gguf") {
        if let (Some(parent), Some(fname)) =
            (path.parent(), path.file_name().and_then(|n| n.to_str()))
            && let Some(prefix) = split_shard_prefix(fname)
        {
            let mut siblings = Vec::new();
            if let Ok(rd) = fs::read_dir(parent) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_file()
                        && has_extension_ci(&p, "gguf")
                        && let Some(sname) = p.file_name().and_then(|n| n.to_str())
                        && split_shard_prefix(sname) == Some(prefix)
                    {
                        siblings.push(p);
                    }
                }
            }
            siblings.sort();
            if !siblings.is_empty() {
                return Ok(siblings);
            }
        }
        return Ok(vec![path.to_path_buf()]);
    }
    Ok(Vec::new())
}

fn split_shard_prefix(fname: &str) -> Option<&str> {
    let stem = fname.strip_suffix(".gguf")?;
    let (before_of, after_of) = stem.rsplit_once("-of-")?;
    if after_of.len() != 5 || !after_of.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, split_idx) = before_of.rsplit_once('-')?;
    if split_idx.len() != 5 || !split_idx.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(prefix)
}

pub(super) fn discover_gguf_files_in_dir(dir: &Path) -> CoreResult<Vec<PathBuf>> {
    let mut out = Vec::new();
    let rd = fs::read_dir(dir)
        .map_err(|e| CoreError::IoError(format!("read dir {}: {e}", dir.display())))?;
    for ent in rd {
        let ent = ent.map_err(|e| CoreError::IoError(format!("dir entry: {e}")))?;
        let p = ent.path();
        if p.is_file() && has_extension_ci(&p, "gguf") {
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !fname.starts_with("mmproj") {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

pub(super) fn discover_safetensors_in_dir(dir: &Path) -> CoreResult<Vec<(String, PathBuf)>> {
    let mut out = Vec::new();
    let rd = fs::read_dir(dir)
        .map_err(|e| CoreError::IoError(format!("read dir {}: {e}", dir.display())))?;
    for ent in rd {
        let ent = ent.map_err(|e| CoreError::IoError(format!("dir entry: {e}")))?;
        let p = ent.path();
        if p.is_file() && has_extension_ci(&p, "safetensors") {
            let fname = ent.file_name().to_string_lossy().into_owned();
            out.push((fname, p));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

pub(super) fn verify_gguf_split_completeness(shard_paths: &[PathBuf]) -> CoreResult<Vec<PathBuf>> {
    let mut entries: Vec<(Option<usize>, PathBuf)> = Vec::with_capacity(shard_paths.len());
    let mut declared_split_count: Option<usize> = None;

    for sp in shard_paths {
        let single = ShardedGgufReader::open(sp)?;
        let meta = single.metadata();
        let split_no = gguf_meta_usize(meta, "split.no");
        if let Some(sc) = gguf_meta_usize(meta, "split.count") {
            if sc == 0 {
                return Err(CoreError::ArtifactCorrupted(
                    "invalid GGUF split.count == 0",
                ));
            }
            if let Some(prev) = declared_split_count {
                if prev != sc {
                    return Err(CoreError::ArtifactCorrupted(
                        "inconsistent split.count across GGUF shards",
                    ));
                }
            } else {
                declared_split_count = Some(sc);
            }
        }
        entries.push((split_no, sp.clone()));
    }

    entries.sort_by(|a, b| {
        let ak = (
            a.0.unwrap_or(usize::MAX),
            a.1.file_name().map(std::ffi::OsStr::to_os_string),
        );
        let bk = (
            b.0.unwrap_or(usize::MAX),
            b.1.file_name().map(std::ffi::OsStr::to_os_string),
        );
        ak.cmp(&bk)
    });

    if let Some(expected_count) = declared_split_count {
        if entries.len() != expected_count {
            return Err(CoreError::ArtifactCorrupted(
                "missing GGUF shard: discovered shard count does not match split.count",
            ));
        }
        for (idx, (split_no, _)) in entries.iter().enumerate() {
            if expected_count > 1 && *split_no != Some(idx) {
                return Err(CoreError::ArtifactCorrupted(
                    "missing or non-contiguous GGUF split.no across shards",
                ));
            }
        }
    }
    Ok(entries.into_iter().map(|(_, p)| p).collect())
}

pub(crate) fn hash_all_shards_streaming(
    ordered_shards: &[PathBuf],
    reader: &ShardedGgufReader,
) -> CoreResult<(Vec<BoundShardInfo>, String)> {
    let mut per_shard_counts = vec![0_usize; ordered_shards.len()];
    for name in reader.tensor_names() {
        if let Some(loc) = reader.tensor_info(name)
            && loc.shard_idx < per_shard_counts.len()
        {
            per_shard_counts[loc.shard_idx] += 1;
        }
    }

    let mut infos = Vec::with_capacity(ordered_shards.len());
    let mut agg = Sha256Stream::new();
    agg.update(b"tensvode-artifact-content-v1\n");

    for (idx, sp) in ordered_shards.iter().enumerate() {
        let (len, digest_bytes) = sha256_file(sp)
            .map_err(|e| CoreError::IoError(format!("hash shard {}: {e}", sp.display())))?;
        let hex = hex_lower(&digest_bytes);
        let rel_name = sp
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("shard.gguf")
            .to_string();
        agg.update(rel_name.as_bytes());
        agg.update(b"\0");
        agg.update(&len.to_le_bytes());
        agg.update(hex.as_bytes());
        agg.update(b"\n");
        infos.push(BoundShardInfo {
            shard_idx: idx,
            relative_name: rel_name,
            path: sp.clone(),
            byte_len: len,
            sha256_hex: hex,
            tensor_count: per_shard_counts[idx],
        });
    }
    Ok((infos, agg.finalize_hex()))
}

pub(super) fn aggregate_hashes_from_paths(entries: &[(String, PathBuf)]) -> CoreResult<String> {
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut agg = Sha256Stream::new();
    agg.update(b"tensvode-artifact-content-v1\n");
    for (name, path) in sorted {
        let (len, digest_bytes) = sha256_file(&path)
            .map_err(|e| CoreError::IoError(format!("hash {}: {e}", path.display())))?;
        let hex = hex_lower(&digest_bytes);
        agg.update(name.as_bytes());
        agg.update(b"\0");
        agg.update(&len.to_le_bytes());
        agg.update(hex.as_bytes());
        agg.update(b"\n");
    }
    Ok(agg.finalize_hex())
}

pub(super) fn hash_file_range_sha256(
    path: &Path,
    offset: u64,
    byte_len: u64,
) -> CoreResult<String> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path)
        .map_err(|e| CoreError::IoError(format!("open {}: {e}", path.display())))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| CoreError::IoError(format!("seek {}: {e}", path.display())))?;
    let mut reader = BufReader::with_capacity(64 * 1024, f.take(byte_len));
    let mut hasher = Sha256Stream::new();
    let mut buf = [0_u8; 64 * 1024];
    let mut remaining = byte_len;
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        let n = reader
            .read(&mut buf[..want])
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
        if n == 0 {
            return Err(CoreError::ArtifactCorrupted(
                "unexpected EOF while hashing tensor byte range",
            ));
        }
        hasher.update(&buf[..n]);
        remaining -= n as u64;
    }
    Ok(hasher.finalize_hex())
}

pub(super) fn gguf_meta_str(meta: &BTreeMap<String, GgufValue>, key: &str) -> Option<String> {
    match meta.get(key) {
        Some(GgufValue::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

pub(super) fn gguf_meta_usize(meta: &BTreeMap<String, GgufValue>, key: &str) -> Option<usize> {
    match meta.get(key) {
        Some(GgufValue::U8(v)) => Some(usize::from(*v)),
        Some(GgufValue::U16(v)) => Some(usize::from(*v)),
        Some(GgufValue::U32(v)) => Some(*v as usize),
        Some(GgufValue::I32(v)) if *v >= 0 => Some(*v as usize),
        Some(GgufValue::U64(v)) => usize::try_from(*v).ok(),
        Some(GgufValue::I64(v)) if *v >= 0 => usize::try_from(*v).ok(),
        _ => None,
    }
}

pub(super) fn gguf_vocab_size(reader: &ShardedGgufReader, arch: &str) -> Option<usize> {
    if let Some(v) = gguf_meta_usize(reader.metadata(), &format!("{arch}.vocab_size")) {
        return Some(v);
    }
    if let Some(loc) = reader.tensor_info("token_embd.weight")
        && let Some(&v) = loc.dims.last()
    {
        return Some(v);
    }
    if let Some(GgufValue::Array(arr)) = reader.metadata().get("tokenizer.ggml.tokens") {
        return Some(arr.len());
    }
    None
}

pub(super) fn classify_gguf_family(
    arch: &str,
    meta: &BTreeMap<String, GgufValue>,
) -> ComposeFamilyId {
    match arch {
        "inkling2_loop" => {
            let varying = matches!(
                meta.get("inkling2_loop.loop.varying"),
                Some(GgufValue::Bool(true))
            );
            if varying {
                ComposeFamilyId::Inkling2VarLoop
            } else {
                ComposeFamilyId::Inkling2Fixed
            }
        }
        "qwen4exp" => ComposeFamilyId::Qwen4Production,
        "sensenova_loop" | "qwen3_5_text" => {
            ComposeFamilyId::Generic(GenericModelFamily::SenseNovaLoop)
        }
        "gemma3" => ComposeFamilyId::Generic(GenericModelFamily::Gemma3),
        "mistral" => ComposeFamilyId::Generic(GenericModelFamily::Mistral),
        "qwen3moe" => ComposeFamilyId::Generic(GenericModelFamily::Qwen3MoE),
        _ => ComposeFamilyId::DenseGgufDirect,
    }
}

pub(super) fn is_family_executable(family: &ComposeFamilyId) -> bool {
    matches!(
        family,
        ComposeFamilyId::MicroSecHybrid
            | ComposeFamilyId::DenseHf
            | ComposeFamilyId::DenseGgufDirect
            | ComposeFamilyId::Inkling2Fixed
            | ComposeFamilyId::Inkling2VarLoop
            | ComposeFamilyId::Qwen4Production
            | ComposeFamilyId::Qwen4Reference
    )
}

pub(super) const fn ggml_type_to_dtype(ggml_type: u32) -> DType {
    match ggml_type {
        GGML_TYPE_F32 => DType::FP32,
        GGML_TYPE_F16 => DType::FP16,
        GGML_TYPE_BF16 => DType::BF16,
        GGML_TYPE_I32 => DType::INT32,
        GGML_TYPE_I8 => DType::INT8,
        _ => DType::INT8,
    }
}

pub(super) fn has_extension_ci(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

pub(super) fn path_model_name(path: &Path, fallback: &str) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(fallback)
        .to_string()
}
