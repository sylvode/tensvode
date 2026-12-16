//! Strict offline `TVQPACK` v1.0 manifest, Ed25519 signature, `.qidx`, 4 MiB shard Merkle,
//! and `tv.engram.pages.v1` small-page Merkle verification helpers for [`crate::quant_sdk`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, VerifyingKey};
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use sha2::{Digest as Sha2Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::{
    CanonicalEncoder, Digest, MAX_SAFE_JSON_U64, validate_no_host_path, validate_non_empty_id,
};

pub(crate) const TVQPACK_MAGIC: &str = "TVQPACK";
pub(crate) const TVQPACK_MAJOR_VERSION: u16 = 1;
pub(crate) const MAX_ROOT_MANIFEST_BYTES: usize = 1024 * 1024;
pub(crate) const MANIFEST_REL_PATH: &str = "quant.manifest.json";
pub(crate) const QIDX_REL_PATH: &str = "index/segments.qidx";
pub(crate) const ENGRAM_PAGES_CAPABILITY: &str = "tv.engram.pages.v1";

const TVQ1_DOMAIN_PREFIX: &[u8] = b"TVQ1:";
const MANIFEST_SIG_DOMAIN: &str = "tvqpack_manifest_sig";
const MANIFEST_ROOT_DOMAIN: &str = "tvqpack_root";

pub(crate) const QIDX_MAGIC: &[u8; 8] = b"TVQIDX01";
pub(crate) const QIDX_HEADER_BYTES: usize = 72;
const MAX_QIDX_DEPTH: u8 = 4;
const MAX_QIDX_PAGE_BYTES: usize = 256 * 1024;

pub(crate) const MRKL_MAGIC: &[u8; 8] = b"TVMRKL01";
pub(crate) const MERKLE_LEAF_4M_BYTES: usize = 4 * 1024 * 1024;
const MERKLE_4M_LEAF_DOMAIN: u8 = 0x00;
const MERKLE_4M_INTERNAL_DOMAIN: u8 = 0x01;

pub(crate) const PMRK_MAGIC: &[u8; 8] = b"TVPMRK01";
pub(crate) const ENGRAM_ROW_BYTES: u64 = 264;
const ENGRAM_PAGE_4K: u64 = 4096;
const ENGRAM_PAGE_16K: u64 = 16384;
const ENGRAM_SMALL_PAGE_LEAF_DOMAIN: u8 = 0x20;
const ENGRAM_SMALL_PAGE_INTERNAL_DOMAIN: u8 = 0x21;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TvqShardRecord {
    pub(crate) shard_id: u64,
    pub(crate) relative_path: String,
    pub(crate) byte_len: u64,
    pub(crate) merkle_root_4m: Digest,
    pub(crate) alignment: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TvqEngramPageTableRef {
    pub(crate) layer_id: u32,
    pub(crate) shard_id: u64,
    pub(crate) relative_path: String,
    pub(crate) row_count: u64,
    pub(crate) row_bytes: u64,
    pub(crate) page_bytes: u64,
    pub(crate) rows_per_page: u64,
    pub(crate) page_count: u64,
    pub(crate) small_page_root: Digest,
    pub(crate) shard_root_4m: Digest,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TvqParentDependency {
    pub(crate) parent_root_digest: Digest,
    pub(crate) parent_binding_id: Digest,
}

/// Mirror of `TVQPACK` v1.0 `quant.manifest.json` using identical `TVQ1:` canonical encoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TvqManifestDoc {
    pub(crate) magic: String,
    pub(crate) major: u16,
    pub(crate) minor: u16,
    pub(crate) model_family: String,
    pub(crate) source_model_rev: String,
    pub(crate) graph_ref: Digest,
    pub(crate) binding_id: Digest,
    pub(crate) required_capabilities: Vec<String>,
    pub(crate) excluded_branches: Vec<String>,
    pub(crate) index_root_sha256: Digest,
    pub(crate) shards: Vec<TvqShardRecord>,
    pub(crate) engram_page_tables: Vec<TvqEngramPageTableRef>,
    pub(crate) parent_dependency: Option<TvqParentDependency>,
    pub(crate) signature_key_id: Option<String>,
    pub(crate) signature_ed25519_hex: Option<String>,
}

impl TvqManifestDoc {
    fn encode_content_fields(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.magic);
        enc.write_u32(u32::from(self.major));
        enc.write_u32(u32::from(self.minor));
        enc.write_str(&self.model_family);
        enc.write_str(&self.source_model_rev);
        enc.write_digest(&self.graph_ref);
        enc.write_digest(&self.binding_id);

        enc.write_u64(self.required_capabilities.len() as u64);
        for cap in &self.required_capabilities {
            enc.write_str(cap);
        }
        enc.write_u64(self.excluded_branches.len() as u64);
        for branch in &self.excluded_branches {
            enc.write_str(branch);
        }
        enc.write_digest(&self.index_root_sha256);

        enc.write_u64(self.shards.len() as u64);
        for shard in &self.shards {
            enc.write_u64(shard.shard_id);
            enc.write_str(&shard.relative_path);
            enc.write_u64(shard.byte_len);
            enc.write_digest(&shard.merkle_root_4m);
            enc.write_u64(shard.alignment);
        }

        enc.write_u64(self.engram_page_tables.len() as u64);
        for tbl in &self.engram_page_tables {
            enc.write_u32(tbl.layer_id);
            enc.write_u64(tbl.shard_id);
            enc.write_str(&tbl.relative_path);
            enc.write_u64(tbl.row_count);
            enc.write_u64(tbl.row_bytes);
            enc.write_u64(tbl.page_bytes);
            enc.write_u64(tbl.rows_per_page);
            enc.write_u64(tbl.page_count);
            enc.write_digest(&tbl.small_page_root);
            enc.write_digest(&tbl.shard_root_4m);
        }

        match &self.parent_dependency {
            None => enc.write_u8(0),
            Some(dep) => {
                enc.write_u8(1);
                enc.write_digest(&dep.parent_root_digest);
                enc.write_digest(&dep.parent_binding_id);
            }
        }
    }

    pub(crate) fn root_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.encode_content_fields(&mut enc);
        enc.finish_domain(MANIFEST_ROOT_DOMAIN)
    }

    pub(crate) fn canonical_unsigned_payload(&self) -> Vec<u8> {
        let mut enc = CanonicalEncoder::new();
        self.encode_content_fields(&mut enc);
        match &self.signature_key_id {
            None => enc.write_u8(0),
            Some(key_id) => {
                enc.write_u8(1);
                enc.write_str(key_id);
            }
        }
        let body = enc.as_bytes();
        let mut out = Vec::with_capacity(
            TVQ1_DOMAIN_PREFIX.len() + MANIFEST_SIG_DOMAIN.len() + 1 + body.len(),
        );
        out.extend_from_slice(TVQ1_DOMAIN_PREFIX);
        out.extend_from_slice(MANIFEST_SIG_DOMAIN.as_bytes());
        out.push(0_u8);
        out.extend_from_slice(body);
        out
    }

    pub(crate) fn is_signed(&self) -> bool {
        self.signature_key_id.is_some() || self.signature_ed25519_hex.is_some()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct VerifiedTvqPackage {
    pub(crate) manifest: TvqManifestDoc,
    pub(crate) root_digest: Digest,
    pub(crate) qidx_record_count: u64,
    pub(crate) total_shard_bytes: u64,
    pub(crate) relative_files: Vec<String>,
}

enum StrictJson {
    Null,
    Bool,
    U64,
    Str,
    Array,
    Object,
}

struct StrictJsonSeed;

impl<'de> DeserializeSeed<'de> for StrictJsonSeed {
    type Value = StrictJson;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictJsonVisitor)
    }
}

struct StrictJsonVisitor;

impl<'de> Visitor<'de> for StrictJsonVisitor {
    type Value = StrictJson;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("strict JSON without duplicate keys, floats, negatives, or >2^53-1 integers")
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(StrictJson::Null)
    }

    fn visit_bool<E: serde::de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(StrictJson::Bool)
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        if v > MAX_SAFE_JSON_U64 {
            return Err(E::custom(format!("integer {v} exceeds 2^53-1")));
        }
        Ok(StrictJson::U64)
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        if v < 0 {
            return Err(E::custom(format!("negative integer {v} forbidden")));
        }
        self.visit_u64(v as u64)
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        Err(E::custom(format!("floating-point {v} forbidden")))
    }

    fn visit_str<E: serde::de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(StrictJson::Str)
    }

    fn visit_string<E: serde::de::Error>(self, _v: String) -> Result<Self::Value, E> {
        Ok(StrictJson::Str)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element_seed(StrictJsonSeed)?.is_some() {}
        Ok(StrictJson::Array)
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut seen = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            let _val = map.next_value_seed(StrictJsonSeed)?;
            if !seen.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key `{key}` in TVQPACK manifest"
                )));
            }
        }
        Ok(StrictJson::Object)
    }
}

fn parse_strict_manifest_json(raw: &[u8]) -> CoreResult<()> {
    let mut de = serde_json::Deserializer::from_slice(raw);
    let val = StrictJsonSeed.deserialize(&mut de).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::parse_strict_manifest_json",
            format!("strict JSON validation failed: {err}"),
        )
    })?;
    de.end().map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::parse_strict_manifest_json",
            format!("trailing bytes after manifest JSON: {err}"),
        )
    })?;
    match val {
        StrictJson::Object => Ok(()),
        _ => Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::parse_strict_manifest_json",
            "root manifest must be a JSON object",
        )),
    }
}

pub(crate) fn validate_safe_rel_path(rel: &str) -> CoreResult<()> {
    if rel.is_empty() || rel.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::validate_safe_rel_path",
            "relative path must be non-empty and free of control characters",
        ));
    }
    if rel.starts_with('/')
        || rel.ends_with('/')
        || rel.contains('\\')
        || rel.starts_with('~')
        || rel.to_ascii_lowercase().contains("file://")
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::validate_safe_rel_path",
            format!("path `{rel}` escapes package directory or uses forbidden separator"),
        ));
    }
    let bytes = rel.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::validate_safe_rel_path",
            format!("path `{rel}` contains forbidden Windows drive prefix"),
        ));
    }
    for comp in rel.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "quant_sdk::validate_safe_rel_path",
                format!("path `{rel}` contains forbidden component `{comp}`"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn open_safe_path_under(base_dir: &Path, rel: &str) -> CoreResult<PathBuf> {
    validate_safe_rel_path(rel)?;
    let base_canon = fs::canonicalize(base_dir).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::open_safe_path_under",
            format!("failed canonicalizing package root: {err}"),
        )
    })?;
    let mut cur = base_canon.clone();
    for comp in rel.split('/') {
        cur.push(comp);
        let meta = fs::symlink_metadata(&cur).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "quant_sdk::open_safe_path_under",
                format!("missing package member `{rel}`: {err}"),
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "quant_sdk::open_safe_path_under",
                format!("symlink forbidden inside TVQPACK package: `{rel}`"),
            ));
        }
    }
    let target_canon = fs::canonicalize(&cur).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::open_safe_path_under",
            format!("failed canonicalizing `{rel}`: {err}"),
        )
    })?;
    if !target_canon.starts_with(&base_canon) {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::open_safe_path_under",
            format!("path `{rel}` escapes package directory"),
        ));
    }
    Ok(target_canon)
}

fn read_bounded_file(path: &Path, max_bytes: usize) -> CoreResult<Vec<u8>> {
    let f = File::open(path).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::read_bounded_file",
            format!("failed opening package file: {err}"),
        )
    })?;
    let mut out = Vec::new();
    f.take(max_bytes as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "quant_sdk::read_bounded_file",
                format!("failed reading package file: {err}"),
            )
        })?;
    if out.len() > max_bytes {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::read_bounded_file",
            format!("file exceeds bounded limit of {max_bytes} bytes"),
        ));
    }
    Ok(out)
}

fn decode_hex_fixed<const N: usize>(hex: &str) -> CoreResult<[u8; N]> {
    let bytes = hex.as_bytes();
    if bytes.len() != N * 2 {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::decode_hex_fixed",
            format!("expected {} hex chars, got {}", N * 2, bytes.len()),
        ));
    }
    let mut out = [0_u8; N];
    for i in 0..N {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> CoreResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::hex_nibble",
            format!("invalid hex byte 0x{b:02x}"),
        )),
    }
}

fn verify_manifest_signature(
    manifest: &TvqManifestDoc,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
    require_signature: bool,
) -> CoreResult<()> {
    match (&manifest.signature_key_id, &manifest.signature_ed25519_hex) {
        (None, None) => {
            if require_signature {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "quant_sdk::verify_manifest_signature",
                    "manifest is unsigned while signed packages are required",
                ));
            }
            Ok(())
        }
        (Some(_), None) | (None, Some(_)) => Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_manifest_signature",
            "signature_key_id and signature_ed25519_hex must both be present or both absent",
        )),
        (Some(key_id), Some(sig_hex)) => {
            let pubkey_bytes = trusted_pubkeys.get(key_id.as_str()).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "quant_sdk::verify_manifest_signature",
                    format!("untrusted manifest signing key_id `{key_id}`"),
                )
            })?;
            let vk = VerifyingKey::from_bytes(pubkey_bytes).map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "quant_sdk::verify_manifest_signature",
                    format!("invalid Ed25519 public key bytes for `{key_id}`"),
                )
            })?;
            if vk.is_weak() {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "quant_sdk::verify_manifest_signature",
                    format!("weak/small-order Ed25519 public key rejected for `{key_id}`"),
                ));
            }
            let sig_bytes = decode_hex_fixed::<64>(sig_hex)?;
            let sig = Signature::from_bytes(&sig_bytes);
            let payload = manifest.canonical_unsigned_payload();
            vk.verify_strict(&payload, &sig).map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "quant_sdk::verify_manifest_signature",
                    format!("Ed25519 signature verification failed for `{key_id}`"),
                )
            })
        }
    }
}

fn check_no_ambiguous_mixed_files(dir: &Path) -> CoreResult<()> {
    let entries = fs::read_dir(dir).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::check_no_ambiguous_mixed_files",
            format!("failed reading package directory: {err}"),
        )
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|err| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "quant_sdk::check_no_ambiguous_mixed_files",
                format!("failed reading directory entry: {err}"),
            )
        })?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let ext_lower = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        if name_str == "config.json" || matches!(ext_lower.as_deref(), Some("gguf" | "safetensors"))
        {
            return Err(CoreError::quant(
                QuantErrorCode::AmbiguousLegacy,
                "quant_sdk::check_no_ambiguous_mixed_files",
                "ambiguous mixed artifact directory combines quant.manifest.json with GGUF/SafeTensors/config.json",
            ));
        }
    }
    Ok(())
}

fn read_le_u64(slice: &[u8]) -> CoreResult<u64> {
    let arr: [u8; 8] = slice.try_into().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::read_le_u64",
            "truncated u64 field",
        )
    })?;
    Ok(u64::from_le_bytes(arr))
}

fn read_le_u32(slice: &[u8]) -> CoreResult<u32> {
    let arr: [u8; 4] = slice.try_into().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::read_le_u32",
            "truncated u32 field",
        )
    })?;
    Ok(u32::from_le_bytes(arr))
}

fn finalize_sha256(hasher: Sha256) -> Digest {
    let raw = hasher.finalize();
    let mut bytes = [0_u8; 32];
    bytes.copy_from_slice(&raw);
    Digest(bytes)
}

pub(crate) fn merkle_4m_leaf_hash(shard_id: u64, leaf_idx: u64, bytes: &[u8]) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update([MERKLE_4M_LEAF_DOMAIN]);
    hasher.update(shard_id.to_le_bytes());
    hasher.update(leaf_idx.to_le_bytes());
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
    finalize_sha256(hasher)
}

pub(crate) fn merkle_4m_internal_hash(left: &Digest, right: &Digest) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update([MERKLE_4M_INTERNAL_DOMAIN]);
    hasher.update(left.as_bytes());
    hasher.update(right.as_bytes());
    finalize_sha256(hasher)
}

pub(crate) fn engram_small_page_leaf_hash(
    shard_id: u64,
    layer_id: u64,
    page_idx: u64,
    valid_rows: u64,
    page_buf: &[u8],
) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update([ENGRAM_SMALL_PAGE_LEAF_DOMAIN]);
    hasher.update(shard_id.to_le_bytes());
    hasher.update(layer_id.to_le_bytes());
    hasher.update(page_idx.to_le_bytes());
    hasher.update(valid_rows.to_le_bytes());
    hasher.update((page_buf.len() as u64).to_le_bytes());
    hasher.update(page_buf);
    finalize_sha256(hasher)
}

pub(crate) fn engram_small_page_internal_hash(left: &Digest, right: &Digest) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update([ENGRAM_SMALL_PAGE_INTERNAL_DOMAIN]);
    hasher.update(left.as_bytes());
    hasher.update(right.as_bytes());
    finalize_sha256(hasher)
}

pub(crate) fn compute_merkle_root(
    mut cur: Vec<Digest>,
    combine: fn(&Digest, &Digest) -> Digest,
) -> CoreResult<Digest> {
    if cur.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::compute_merkle_root",
            "cannot compute Merkle root over empty leaf list",
        ));
    }
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len().div_ceil(2));
        let mut i = 0_usize;
        while i < cur.len() {
            let left = cur[i];
            let right = if i + 1 < cur.len() { cur[i + 1] } else { left };
            next.push(combine(&left, &right));
            i += 2;
        }
        cur = next;
    }
    Ok(cur[0])
}

fn verify_qidx_bytes(raw: &[u8], expected_root: Digest) -> CoreResult<u64> {
    if raw.len() < QIDX_HEADER_BYTES || &raw[0..8] != QIDX_MAGIC {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_qidx_bytes",
            "invalid or truncated .qidx header",
        ));
    }
    let depth = raw[8];
    if depth == 0 || depth > MAX_QIDX_DEPTH {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::verify_qidx_bytes",
            format!(".qidx depth {depth} out of 1..={MAX_QIDX_DEPTH}"),
        ));
    }
    let record_count = read_le_u64(&raw[16..24])?;
    let root_offset = read_le_u64(&raw[24..32])?;
    let root_len = read_le_u32(&raw[32..36])?;
    let mut hdr_root = [0_u8; 32];
    hdr_root.copy_from_slice(&raw[40..72]);
    let header_digest = Digest(hdr_root);
    if header_digest != expected_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_qidx_bytes",
            format!(
                ".qidx header root {header_digest} != manifest index_root_sha256 {expected_root}"
            ),
        ));
    }
    let root_len_usize = root_len as usize;
    if !(6..=MAX_QIDX_PAGE_BYTES).contains(&root_len_usize) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::verify_qidx_bytes",
            format!(".qidx root page length {root_len_usize} out of bounds"),
        ));
    }
    let start = usize::try_from(root_offset).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::verify_qidx_bytes",
            ".qidx root offset overflow",
        )
    })?;
    let end = start.checked_add(root_len_usize).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::verify_qidx_bytes",
            ".qidx root end overflow",
        )
    })?;
    if start < QIDX_HEADER_BYTES || end > raw.len() {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_qidx_bytes",
            ".qidx root page slice out of file bounds",
        ));
    }
    let computed = Digest::hash_raw(&raw[start..end]);
    if computed != expected_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_qidx_bytes",
            format!(".qidx root page hash {computed} != expected {expected_root}"),
        ));
    }
    Ok(record_count)
}

fn verify_mrkl_file(
    mrkl_raw: &[u8],
    expected_shard_id: u64,
    expected_byte_len: u64,
    expected_root: Digest,
) -> CoreResult<()> {
    if mrkl_raw.len() < 32 || &mrkl_raw[0..8] != MRKL_MAGIC {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_mrkl_file",
            "invalid or truncated .mrkl header",
        ));
    }
    let shard_id = read_le_u64(&mrkl_raw[8..16])?;
    let byte_len = read_le_u64(&mrkl_raw[16..24])?;
    let leaf_count = read_le_u64(&mrkl_raw[24..32])?;
    let expected_leaves = expected_byte_len.div_ceil(MERKLE_LEAF_4M_BYTES as u64);
    if shard_id != expected_shard_id
        || byte_len != expected_byte_len
        || leaf_count != expected_leaves
    {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_mrkl_file",
            "shard metadata mismatch inside .mrkl file",
        ));
    }
    let expected_raw_len = leaf_count
        .checked_mul(32)
        .and_then(|n| n.checked_add(32))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_mrkl_file",
                ".mrkl size overflow",
            )
        })?;
    if mrkl_raw.len() as u64 != expected_raw_len {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_mrkl_file",
            ".mrkl payload length mismatch",
        ));
    }
    let mut leaves = Vec::with_capacity(leaf_count as usize);
    for chunk in mrkl_raw[32..].as_chunks::<32>().0 {
        leaves.push(Digest(*chunk));
    }
    let root = compute_merkle_root(leaves, merkle_4m_internal_hash)?;
    if root != expected_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_mrkl_file",
            format!(".mrkl root {root} != expected {expected_root}"),
        ));
    }
    Ok(())
}

fn verify_shard_stream_4m(
    shard_path: &Path,
    shard_id: u64,
    expected_byte_len: u64,
    expected_root: Digest,
) -> CoreResult<()> {
    let mut f = File::open(shard_path).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "quant_sdk::verify_shard_stream_4m",
            format!("failed opening shard {shard_id}: {err}"),
        )
    })?;
    let mut buf = vec![0_u8; MERKLE_LEAF_4M_BYTES];
    let mut leaves = Vec::new();
    let mut total: u64 = 0;
    let mut leaf_idx: u64 = 0;
    loop {
        let mut filled = 0_usize;
        while filled < buf.len() {
            let n = f.read(&mut buf[filled..]).map_err(|err| {
                CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "quant_sdk::verify_shard_stream_4m",
                    format!("failed reading shard {shard_id}: {err}"),
                )
            })?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        leaves.push(merkle_4m_leaf_hash(shard_id, leaf_idx, &buf[..filled]));
        total = total.checked_add(filled as u64).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_shard_stream_4m",
                "shard byte counter overflow",
            )
        })?;
        leaf_idx += 1;
    }
    if total != expected_byte_len {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_shard_stream_4m",
            format!("shard {shard_id} read {total} bytes != manifest {expected_byte_len}"),
        ));
    }
    let root = compute_merkle_root(leaves, merkle_4m_internal_hash)?;
    if root != expected_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_shard_stream_4m",
            format!("shard {shard_id} full 4 MiB Merkle root {root} != manifest {expected_root}"),
        ));
    }
    Ok(())
}

fn verify_pmrk_file(pmrk_raw: &[u8], tbl: &TvqEngramPageTableRef) -> CoreResult<()> {
    if pmrk_raw.len() < 48 || &pmrk_raw[0..8] != PMRK_MAGIC {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_pmrk_file",
            "invalid or truncated .pmrk header",
        ));
    }
    let shard_id = read_le_u64(&pmrk_raw[8..16])?;
    let layer_id = read_le_u32(&pmrk_raw[16..20])?;
    let row_count = read_le_u64(&pmrk_raw[24..32])?;
    let page_bytes = read_le_u64(&pmrk_raw[32..40])?;
    let page_count = read_le_u64(&pmrk_raw[40..48])?;
    if shard_id != tbl.shard_id
        || layer_id != tbl.layer_id
        || row_count != tbl.row_count
        || page_bytes != tbl.page_bytes
        || page_count != tbl.page_count
    {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_pmrk_file",
            "Engram .pmrk metadata disagrees with manifest",
        ));
    }
    let expected_len = page_count
        .checked_mul(32)
        .and_then(|n| n.checked_add(48))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_pmrk_file",
                ".pmrk size overflow",
            )
        })?;
    if pmrk_raw.len() as u64 != expected_len {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_pmrk_file",
            ".pmrk payload length mismatch",
        ));
    }
    let mut leaves = Vec::with_capacity(page_count as usize);
    for chunk in pmrk_raw[48..].as_chunks::<32>().0 {
        leaves.push(Digest(*chunk));
    }
    let root = compute_merkle_root(leaves, engram_small_page_internal_hash)?;
    if root != tbl.small_page_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_pmrk_file",
            format!(".pmrk root {root} != expected {}", tbl.small_page_root),
        ));
    }
    Ok(())
}

fn verify_engram_stream_small_pages(
    shard_path: &Path,
    tbl: &TvqEngramPageTableRef,
) -> CoreResult<()> {
    let mut f = File::open(shard_path).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "quant_sdk::verify_engram_stream_small_pages",
            format!("failed opening Engram shard {}: {err}", tbl.shard_id),
        )
    })?;
    let page_len = usize::try_from(tbl.page_bytes).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::verify_engram_stream_small_pages",
            "Engram page_bytes exceeds usize",
        )
    })?;
    let mut buf = vec![0_u8; page_len];
    let mut leaves = Vec::with_capacity(tbl.page_count as usize);
    for page_idx in 0..tbl.page_count {
        f.read_exact(&mut buf).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "quant_sdk::verify_engram_stream_small_pages",
                format!("short read on Engram page {page_idx}: {err}"),
            )
        })?;
        let start_row = page_idx * tbl.rows_per_page;
        let remaining = tbl.row_count.saturating_sub(start_row);
        let valid_rows = remaining.min(tbl.rows_per_page);
        let valid_bytes = (valid_rows as usize) * (ENGRAM_ROW_BYTES as usize);
        if buf[valid_bytes..].iter().any(|&b| b != 0) {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "quant_sdk::verify_engram_stream_small_pages",
                format!("non-zero tail padding on Engram page {page_idx}"),
            ));
        }
        leaves.push(engram_small_page_leaf_hash(
            tbl.shard_id,
            u64::from(tbl.layer_id),
            page_idx,
            valid_rows,
            &buf,
        ));
    }
    let root = compute_merkle_root(leaves, engram_small_page_internal_hash)?;
    if root != tbl.small_page_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant_sdk::verify_engram_stream_small_pages",
            format!(
                "Engram small-page root {root} != expected {}",
                tbl.small_page_root
            ),
        ));
    }
    Ok(())
}

/// Verifies a `TVQPACK` v1.0 directory: strict manifest JSON, required capabilities, Ed25519
/// signature, `.qidx` root, shard `.mrkl` roots, Engram `.pmrk` roots, and (when `full_stream_verify`
/// is `true`) full streaming hash verification over EVERY shard and Engram small page.
pub(crate) fn verify_tvqpack_dir(
    package_dir: &Path,
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
    require_signature: bool,
    full_stream_verify: bool,
) -> CoreResult<VerifiedTvqPackage> {
    if !package_dir.is_dir() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::verify_tvqpack_dir",
            "TVQPACK path does not exist or is not a directory",
        ));
    }
    check_no_ambiguous_mixed_files(package_dir)?;

    let manifest_path = open_safe_path_under(package_dir, MANIFEST_REL_PATH)?;
    let manifest_bytes = read_bounded_file(&manifest_path, MAX_ROOT_MANIFEST_BYTES)?;
    parse_strict_manifest_json(&manifest_bytes)?;
    let manifest: TvqManifestDoc = serde_json::from_slice(&manifest_bytes).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::verify_tvqpack_dir",
            format!("TVQPACK manifest schema error: {err}"),
        )
    })?;

    if manifest.magic != TVQPACK_MAGIC || manifest.major != TVQPACK_MAJOR_VERSION {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "quant_sdk::verify_tvqpack_dir",
            format!(
                "unsupported TVQPACK magic `{}` or major version {}",
                manifest.magic, manifest.major
            ),
        ));
    }
    validate_non_empty_id("QuantManifest.model_family", &manifest.model_family)?;
    validate_no_host_path("QuantManifest.model_family", &manifest.model_family)?;
    validate_non_empty_id("QuantManifest.source_model_rev", &manifest.source_model_rev)?;
    validate_no_host_path("QuantManifest.source_model_rev", &manifest.source_model_rev)?;

    let mut req_caps = BTreeSet::new();
    for cap in &manifest.required_capabilities {
        validate_non_empty_id("QuantManifest.required_capabilities", cap)?;
        validate_no_host_path("QuantManifest.required_capabilities", cap)?;
        if !req_caps.insert(cap.as_str()) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                format!("duplicate required capability `{cap}`"),
            ));
        }
        if !supported_caps.contains(cap.as_str()) {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "quant_sdk::verify_tvqpack_dir",
                format!("unsupported required capability `{cap}`"),
            ));
        }
    }
    let mut excl = BTreeSet::new();
    for branch in &manifest.excluded_branches {
        validate_non_empty_id("QuantManifest.excluded_branches", branch)?;
        validate_no_host_path("QuantManifest.excluded_branches", branch)?;
        if !excl.insert(branch.as_str()) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                format!("duplicate excluded branch `{branch}`"),
            ));
        }
    }
    if manifest.shards.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::verify_tvqpack_dir",
            "TVQPACK manifest declares zero shards",
        ));
    }
    if let Some(ref dep) = manifest.parent_dependency
        && (dep.parent_root_digest == Digest::zero() || dep.parent_binding_id == Digest::zero())
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::verify_tvqpack_dir",
            "parent_dependency digests must be non-zero",
        ));
    }

    verify_manifest_signature(&manifest, trusted_pubkeys, require_signature)?;

    let mut relative_files = BTreeSet::new();
    relative_files.insert(MANIFEST_REL_PATH.to_string());
    relative_files.insert(QIDX_REL_PATH.to_string());

    let qidx_path = open_safe_path_under(package_dir, QIDX_REL_PATH)?;
    let qidx_bytes = fs::read(&qidx_path).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::verify_tvqpack_dir",
            format!("failed reading .qidx: {err}"),
        )
    })?;
    let qidx_record_count = verify_qidx_bytes(&qidx_bytes, manifest.index_root_sha256)?;

    let mut shards_by_id: BTreeMap<u64, &TvqShardRecord> = BTreeMap::new();
    let mut seen_paths = BTreeSet::new();
    let mut total_shard_bytes: u64 = 0;

    for shard in &manifest.shards {
        validate_safe_rel_path(&shard.relative_path)?;
        if !matches!(shard.alignment, 64 | 4096 | 16384) {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "quant_sdk::verify_tvqpack_dir",
                format!("unsupported alignment {}", shard.alignment),
            ));
        }
        if shard.byte_len == 0 || !shard.byte_len.is_multiple_of(shard.alignment) {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "quant_sdk::verify_tvqpack_dir",
                format!(
                    "shard {} byte_len {} invalid for alignment {}",
                    shard.shard_id, shard.byte_len, shard.alignment
                ),
            ));
        }
        if shard.merkle_root_4m == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "quant_sdk::verify_tvqpack_dir",
                format!("shard {} has zero merkle_root_4m", shard.shard_id),
            ));
        }
        if shards_by_id.insert(shard.shard_id, shard).is_some()
            || !seen_paths.insert(shard.relative_path.as_str())
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                format!(
                    "duplicate shard_id or relative_path for shard {}",
                    shard.shard_id
                ),
            ));
        }
        let shard_path = open_safe_path_under(package_dir, &shard.relative_path)?;
        let meta = fs::metadata(&shard_path).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "quant_sdk::verify_tvqpack_dir",
                format!("missing shard `{}`: {err}", shard.relative_path),
            )
        })?;
        if !meta.is_file() || meta.len() != shard.byte_len {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                format!(
                    "shard `{}` length {} != manifest {}",
                    shard.relative_path,
                    meta.len(),
                    shard.byte_len
                ),
            ));
        }
        let mrkl_rel = format!("integrity/shard_{:04}.mrkl", shard.shard_id);
        let mrkl_path = open_safe_path_under(package_dir, &mrkl_rel)?;
        let mrkl_bytes = fs::read(&mrkl_path).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "quant_sdk::verify_tvqpack_dir",
                format!("failed reading `{mrkl_rel}`: {err}"),
            )
        })?;
        verify_mrkl_file(
            &mrkl_bytes,
            shard.shard_id,
            shard.byte_len,
            shard.merkle_root_4m,
        )?;
        if full_stream_verify {
            verify_shard_stream_4m(
                &shard_path,
                shard.shard_id,
                shard.byte_len,
                shard.merkle_root_4m,
            )?;
        }
        relative_files.insert(shard.relative_path.clone());
        relative_files.insert(mrkl_rel);
        total_shard_bytes = total_shard_bytes
            .checked_add(shard.byte_len)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "quant_sdk::verify_tvqpack_dir",
                    "total_shard_bytes u64 overflow",
                )
            })?;
    }

    if !manifest.engram_page_tables.is_empty() && !req_caps.contains(ENGRAM_PAGES_CAPABILITY) {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_sdk::verify_tvqpack_dir",
            format!("engram_page_tables requires `{ENGRAM_PAGES_CAPABILITY}`"),
        ));
    }
    let mut seen_layers = BTreeSet::new();
    for tbl in &manifest.engram_page_tables {
        validate_safe_rel_path(&tbl.relative_path)?;
        if !seen_layers.insert(tbl.layer_id) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                format!("duplicate Engram layer {}", tbl.layer_id),
            ));
        }
        if tbl.row_bytes != ENGRAM_ROW_BYTES
            || (tbl.page_bytes != ENGRAM_PAGE_4K && tbl.page_bytes != ENGRAM_PAGE_16K)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                format!("invalid Engram geometry on layer {}", tbl.layer_id),
            ));
        }
        let expected_rpp = tbl.page_bytes / tbl.row_bytes;
        if tbl.rows_per_page != expected_rpp
            || tbl.row_count == 0
            || tbl.page_count != tbl.row_count.div_ceil(expected_rpp)
            || tbl.small_page_root == Digest::zero()
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                format!("inconsistent Engram page table for layer {}", tbl.layer_id),
            ));
        }
        let expected_bytes = tbl.page_count.checked_mul(tbl.page_bytes).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                "Engram page byte length overflow",
            )
        })?;
        let shard = shards_by_id.get(&tbl.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "quant_sdk::verify_tvqpack_dir",
                format!(
                    "Engram layer {} references missing shard {}",
                    tbl.layer_id, tbl.shard_id
                ),
            )
        })?;
        if shard.relative_path != tbl.relative_path
            || shard.byte_len != expected_bytes
            || shard.merkle_root_4m != tbl.shard_root_4m
            || shard.alignment < tbl.page_bytes
            || !shard.alignment.is_multiple_of(tbl.page_bytes)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "quant_sdk::verify_tvqpack_dir",
                format!(
                    "Engram layer {} disagrees with shard {}",
                    tbl.layer_id, tbl.shard_id
                ),
            ));
        }
        let shard_path = open_safe_path_under(package_dir, &tbl.relative_path)?;
        let pmrk_rel = format!("integrity/engram_l{}.pmrk", tbl.layer_id);
        let pmrk_path = open_safe_path_under(package_dir, &pmrk_rel)?;
        let pmrk_bytes = fs::read(&pmrk_path).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "quant_sdk::verify_tvqpack_dir",
                format!("failed reading `{pmrk_rel}`: {err}"),
            )
        })?;
        verify_pmrk_file(&pmrk_bytes, tbl)?;
        if full_stream_verify {
            verify_engram_stream_small_pages(&shard_path, tbl)?;
        }
        relative_files.insert(pmrk_rel);
    }

    let root_digest = manifest.root_digest();
    Ok(VerifiedTvqPackage {
        manifest,
        root_digest,
        qidx_record_count,
        total_shard_bytes,
        relative_files: relative_files.into_iter().collect(),
    })
}
