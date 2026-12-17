//! `TVQPACK` v1.0 root manifest, segment role taxonomy, three-tier alignment constraints,
//! safe relative path enforcement, capability gates, and Ed25519 root manifest signatures
//! (§7.1, Q18, Q71).

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{CanonicalEncoder, Digest, TVQ1_DOMAIN_PREFIX};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

use crate::strict_json::{
    bytes_to_lower_hex, check_manifest_header_gates, hex_to_fixed_bytes, parse_strict_manifest_json,
};

/// Hard cap on root manifest `quant.manifest.json` size (`1 MiB`, §7.1).
pub const MAX_ROOT_MANIFEST_BYTES: usize = 1024 * 1024;
/// Canonical magic identifier for `TVQPACK` v1.0 root manifests.
pub const TVQPACK_MAGIC: &str = "TVQPACK";
/// Supported major version of the `TVQPACK` container format.
pub const TVQPACK_MAJOR_VERSION: u16 = 1;
/// Supported minor version of the `TVQPACK` container format.
pub const TVQPACK_MINOR_VERSION: u16 = 0;
/// Required capability token for `tv.engram.pages.v1` small-page Engram shards (DS.5, Q71).
pub const ENGRAM_PAGES_CAPABILITY: &str = "tv.engram.pages.v1";

const MANIFEST_SIG_DOMAIN: &str = "tvqpack_manifest_sig";
const MANIFEST_ROOT_DOMAIN: &str = "tvqpack_root";
const ENGRAM_ROW_BYTES_CONST: u64 = 264;
const ENGRAM_PAGE_4K_CONST: u64 = 4096;
const ENGRAM_PAGE_16K_CONST: u64 = 16384;

/// Canonical segment roles stored inside `TVQPACK` shards (§7.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SegmentRole {
    Codes,
    Scales,
    SubScales,
    ZerosOrBiases,
    Codebook,
    ResidualBitmap,
    ResidualPopcnt,
    RotationSigns,
    SurgeryMap,
    SwarBitplanes,
    PairIndices,
    RowScales,
    CorrectionA,
    CorrectionB,
    Adapter,
    Draft,
    TableRows,
    TokenMap,
    SlotLayout,
}

impl SegmentRole {
    /// Deterministic 1-byte canonical tag used for B-Tree ordering and `.qidx` serialization.
    #[must_use]
    pub const fn canonical_tag(self) -> u8 {
        match self {
            Self::Codes => 0,
            Self::Scales => 1,
            Self::SubScales => 2,
            Self::ZerosOrBiases => 3,
            Self::Codebook => 4,
            Self::ResidualBitmap => 5,
            Self::ResidualPopcnt => 6,
            Self::RotationSigns => 7,
            Self::SurgeryMap => 8,
            Self::SwarBitplanes => 9,
            Self::PairIndices => 10,
            Self::RowScales => 11,
            Self::CorrectionA => 12,
            Self::CorrectionB => 13,
            Self::Adapter => 14,
            Self::Draft => 15,
            Self::TableRows => 16,
            Self::TokenMap => 17,
            Self::SlotLayout => 18,
        }
    }

    /// Parses a deterministic 1-byte `.qidx` role tag.
    pub fn from_tag(tag: u8) -> CoreResult<Self> {
        match tag {
            0 => Ok(Self::Codes),
            1 => Ok(Self::Scales),
            2 => Ok(Self::SubScales),
            3 => Ok(Self::ZerosOrBiases),
            4 => Ok(Self::Codebook),
            5 => Ok(Self::ResidualBitmap),
            6 => Ok(Self::ResidualPopcnt),
            7 => Ok(Self::RotationSigns),
            8 => Ok(Self::SurgeryMap),
            9 => Ok(Self::SwarBitplanes),
            10 => Ok(Self::PairIndices),
            11 => Ok(Self::RowScales),
            12 => Ok(Self::CorrectionA),
            13 => Ok(Self::CorrectionB),
            14 => Ok(Self::Adapter),
            15 => Ok(Self::Draft),
            16 => Ok(Self::TableRows),
            17 => Ok(Self::TokenMap),
            18 => Ok(Self::SlotLayout),
            _ => Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "SegmentRole::from_tag",
                format!("unknown SegmentRole binary tag {tag}"),
            )),
        }
    }
}

/// Three-tier physical segment & shard alignment constraints (§7.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u64)]
pub enum AlignmentTier {
    /// Regular compute segments (`64 B`).
    Regular64 = 64,
    /// Linux Direct-I/O streaming experts & 4 KiB Engram shards (`4,096 B`).
    DirectIo4K = 4096,
    /// Apple Silicon `bytesNoCopy` zero-copy & 16 KiB Engram shards (`16,384 B`).
    MetalBytesNoCopy16K = 16384,
}

impl AlignmentTier {
    /// Alignment value in bytes.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self as u64
    }

    /// Validates an alignment value against the three canonical tiers (`64`, `4096`, `16384`).
    pub fn from_u64(value: u64) -> CoreResult<Self> {
        match value {
            64 => Ok(Self::Regular64),
            4096 => Ok(Self::DirectIo4K),
            16384 => Ok(Self::MetalBytesNoCopy16K),
            _ => Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "AlignmentTier::from_u64",
                format!("unsupported alignment {value}; expected 64, 4096, or 16384"),
            )),
        }
    }
}

/// Metadata entry for a single physical shard file in `TVQPACK`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardRecord {
    pub shard_id: u64,
    pub relative_path: String,
    pub byte_len: u64,
    pub merkle_root_4m: Digest,
    pub alignment: u64,
}

/// Root manifest anchor for a `tv.engram.pages.v1` paged Engram shard (DS.5, §7.2, Q71).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngramPageTableRef {
    pub layer_id: u32,
    pub shard_id: u64,
    pub relative_path: String,
    pub row_count: u64,
    pub row_bytes: u64,
    pub page_bytes: u64,
    pub rows_per_page: u64,
    pub page_count: u64,
    pub small_page_root: Digest,
    pub shard_root_4m: Digest,
}

/// Explicit parent anchor for a `Delta` package (`--delta-from`, DS.7, Q74).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParentDependency {
    pub parent_root_digest: Digest,
    pub parent_binding_id: Digest,
}

/// `TVQPACK` v1.0 root manifest (`quant.manifest.json`, `<= 1 MiB`, §7.1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantManifest {
    pub magic: String,
    pub major: u16,
    pub minor: u16,
    pub model_family: String,
    pub source_model_rev: String,
    pub graph_ref: Digest,
    pub binding_id: Digest,
    pub required_capabilities: Vec<String>,
    pub excluded_branches: Vec<String>,
    pub index_root_sha256: Digest,
    pub shards: Vec<ShardRecord>,
    pub engram_page_tables: Vec<EngramPageTableRef>,
    pub parent_dependency: Option<ParentDependency>,
    pub signature_key_id: Option<String>,
    pub signature_ed25519_hex: Option<String>,
}

impl QuantManifest {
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

    /// Returns the deterministic domain-tagged payload signed by Ed25519
    /// (binds `signature_key_id` while excluding `signature_ed25519_hex`).
    #[must_use]
    pub fn canonical_unsigned_payload(&self) -> Vec<u8> {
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

    /// Computes the canonical `TVQ1:tvqpack_root` digest of the manifest's semantic content.
    #[must_use]
    pub fn root_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.encode_content_fields(&mut enc);
        enc.finish_domain(MANIFEST_ROOT_DOMAIN)
    }

    /// Signs this manifest in place using an Ed25519 signing key under `key_id`.
    pub fn sign(&mut self, key_id: impl Into<String>, signing_key: &SigningKey) -> CoreResult<()> {
        let key_id = key_id.into();
        validate_non_empty_id("QuantManifest.signature_key_id", &key_id)?;
        validate_no_host_path("QuantManifest.signature_key_id", &key_id)?;
        self.signature_key_id = Some(key_id);
        let payload = self.canonical_unsigned_payload();
        let sig = signing_key.sign(&payload);
        self.signature_ed25519_hex = Some(bytes_to_lower_hex(&sig.to_bytes()));
        Ok(())
    }

    /// Serializes this manifest into deterministic JSON and enforces the 1 MiB cap.
    pub fn to_canonical_json_bytes(&self) -> CoreResult<Vec<u8>> {
        let bytes = serde_json::to_vec_pretty(self).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantManifest::to_canonical_json_bytes",
                format!("manifest JSON serialization failed: {err}"),
            )
        })?;
        if bytes.len() > MAX_ROOT_MANIFEST_BYTES {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantManifest::to_canonical_json_bytes",
                format!(
                    "manifest size {} exceeds hard cap {MAX_ROOT_MANIFEST_BYTES}",
                    bytes.len()
                ),
            ));
        }
        Ok(bytes)
    }
}

/// Validates a strictly relative package-internal path, rejecting absolute paths,
/// backslashes, `..` or `.` components, empty segments, home/drive prefixes, and control chars
/// (`QuantErrorCode::ClosureIncomplete`, exit 58).
pub fn validate_safe_rel_path(rel: &str) -> CoreResult<()> {
    if rel.is_empty() || rel.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_safe_rel_path",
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
            "validate_safe_rel_path",
            format!("path `{rel}` escapes package directory or uses forbidden separator"),
        ));
    }
    let bytes = rel.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_safe_rel_path",
            format!("path `{rel}` contains forbidden Windows drive prefix"),
        ));
    }
    for component in rel.split('/') {
        if component.is_empty() || component == "." || component == ".." {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_safe_rel_path",
                format!("path `{rel}` contains forbidden component `{component}`"),
            ));
        }
    }
    Ok(())
}

/// Strictly parses, validates, capability-gates, and verifies the Ed25519 signature (if signed)
/// of a raw `quant.manifest.json` payload (§7.1, Q18, Q71).
pub fn validate_manifest(
    raw_json: &[u8],
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
) -> CoreResult<QuantManifest> {
    if raw_json.is_empty() || raw_json.len() > MAX_ROOT_MANIFEST_BYTES {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_manifest",
            format!(
                "root manifest length {} must be in 1..={MAX_ROOT_MANIFEST_BYTES}",
                raw_json.len()
            ),
        ));
    }
    let strict_root = parse_strict_manifest_json(raw_json)?;
    check_manifest_header_gates(&strict_root, supported_caps)?;
    let manifest: QuantManifest = serde_json::from_slice(raw_json).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_manifest",
            format!("manifest schema mismatch: {err}"),
        )
    })?;
    validate_manifest_semantics(&manifest, supported_caps, trusted_pubkeys)?;
    Ok(manifest)
}

/// Validates semantic invariants, path confinement, Engram page-table consistency, capability
/// gates, and Ed25519 signature of an in-memory `QuantManifest`.
pub fn validate_manifest_semantics(
    manifest: &QuantManifest,
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
) -> CoreResult<()> {
    if manifest.magic != TVQPACK_MAGIC || manifest.major != TVQPACK_MAJOR_VERSION {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "validate_manifest",
            format!(
                "unsupported magic `{}` or major version {}",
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
                "validate_manifest",
                format!("duplicate required capability `{cap}`"),
            ));
        }
        if !supported_caps.contains(cap.as_str()) {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "validate_manifest",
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
                "validate_manifest",
                format!("duplicate excluded branch `{branch}`"),
            ));
        }
    }

    let shards_by_id = validate_shards(&manifest.shards)?;
    validate_engram_tables(&manifest.engram_page_tables, &req_caps, &shards_by_id)?;

    if let Some(ref dep) = manifest.parent_dependency
        && (dep.parent_root_digest == Digest::zero() || dep.parent_binding_id == Digest::zero())
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_manifest",
            "parent_dependency digests must be non-zero",
        ));
    }

    verify_manifest_signature(manifest, trusted_pubkeys)
}

fn validate_shards(shards: &[ShardRecord]) -> CoreResult<BTreeMap<u64, &ShardRecord>> {
    let mut shards_by_id: BTreeMap<u64, &ShardRecord> = BTreeMap::new();
    let mut seen_paths = BTreeSet::new();
    for shard in shards {
        validate_safe_rel_path(&shard.relative_path)?;
        let tier = AlignmentTier::from_u64(shard.alignment)?;
        if shard.byte_len == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_manifest",
                format!("shard {} has zero byte_len", shard.shard_id),
            ));
        }
        if !shard.byte_len.is_multiple_of(tier.as_u64()) {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "validate_manifest",
                format!(
                    "shard {} byte_len {} is not a multiple of alignment {}",
                    shard.shard_id, shard.byte_len, shard.alignment
                ),
            ));
        }
        if shard.merkle_root_4m == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "validate_manifest",
                format!("shard {} has zero merkle_root_4m", shard.shard_id),
            ));
        }
        if shards_by_id.insert(shard.shard_id, shard).is_some()
            || !seen_paths.insert(shard.relative_path.as_str())
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_manifest",
                format!(
                    "duplicate shard_id or relative_path for shard {}",
                    shard.shard_id
                ),
            ));
        }
    }
    Ok(shards_by_id)
}

fn validate_engram_tables(
    tables: &[EngramPageTableRef],
    req_caps: &BTreeSet<&str>,
    shards_by_id: &BTreeMap<u64, &ShardRecord>,
) -> CoreResult<()> {
    if !tables.is_empty() && !req_caps.contains(ENGRAM_PAGES_CAPABILITY) {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_manifest",
            format!("engram_page_tables requires `{ENGRAM_PAGES_CAPABILITY}` capability"),
        ));
    }
    let mut seen_layers = BTreeSet::new();
    for tbl in tables {
        validate_safe_rel_path(&tbl.relative_path)?;
        if !seen_layers.insert(tbl.layer_id) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_manifest",
                format!("duplicate EngramPageTableRef for layer {}", tbl.layer_id),
            ));
        }
        if tbl.row_bytes != ENGRAM_ROW_BYTES_CONST {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_manifest",
                format!(
                    "Engram row_bytes {} != {ENGRAM_ROW_BYTES_CONST}",
                    tbl.row_bytes
                ),
            ));
        }
        if tbl.page_bytes != ENGRAM_PAGE_4K_CONST && tbl.page_bytes != ENGRAM_PAGE_16K_CONST {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "validate_manifest",
                format!("Engram page_bytes {} must be 4096 or 16384", tbl.page_bytes),
            ));
        }
        let expected_rpp = tbl.page_bytes / tbl.row_bytes;
        if tbl.rows_per_page != expected_rpp
            || tbl.row_count == 0
            || tbl.page_count != tbl.row_count.div_ceil(expected_rpp)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_manifest",
                format!("invalid Engram page geometry for layer {}", tbl.layer_id),
            ));
        }
        let expected_bytes = tbl.page_count.checked_mul(tbl.page_bytes).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_manifest",
                "Engram total page bytes u64 overflow",
            )
        })?;
        let shard = shards_by_id.get(&tbl.shard_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_manifest",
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
                "validate_manifest",
                format!(
                    "Engram layer {} disagrees with shard {}",
                    tbl.layer_id, tbl.shard_id
                ),
            ));
        }
        if tbl.small_page_root == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "validate_manifest",
                format!("Engram layer {} has zero small_page_root", tbl.layer_id),
            ));
        }
    }
    Ok(())
}

fn verify_manifest_signature(
    manifest: &QuantManifest,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
) -> CoreResult<()> {
    match (&manifest.signature_key_id, &manifest.signature_ed25519_hex) {
        (None, None) => {
            if !trusted_pubkeys.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "verify_manifest_signature",
                    "unsigned manifest rejected while trusted_pubkeys are configured (signature-stripping downgrade blocked)",
                ));
            }
            Ok(())
        }
        (Some(_), None) | (None, Some(_)) => Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "verify_manifest_signature",
            "signature_key_id and signature_ed25519_hex must both be present or both absent",
        )),
        (Some(key_id), Some(sig_hex)) => {
            let pubkey_bytes = trusted_pubkeys.get(key_id.as_str()).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "verify_manifest_signature",
                    format!("untrusted manifest signing key_id `{key_id}`"),
                )
            })?;
            let sig_bytes = hex_to_fixed_bytes::<64>(sig_hex).map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "verify_manifest_signature",
                    "malformed Ed25519 hex signature in manifest",
                )
            })?;
            let vk = VerifyingKey::from_bytes(pubkey_bytes).map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "verify_manifest_signature",
                    format!("invalid Ed25519 public key bytes for `{key_id}`"),
                )
            })?;
            let sig = Signature::from_bytes(&sig_bytes);
            let payload = manifest.canonical_unsigned_payload();
            vk.verify_strict(&payload, &sig).map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "verify_manifest_signature",
                    format!("Ed25519 signature verification failed for `{key_id}`"),
                )
            })
        }
    }
}
