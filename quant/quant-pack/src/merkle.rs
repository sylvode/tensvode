//! Standard 4 MiB shard Merkle tree (`0x00`/`0x01`, §7.2, Q18), streaming slice verification
//! (`package.stream_verify.v1`), and re-exports of the `tv.engram.pages.v1` small-page tree.

pub use crate::engram_pages::{
    ENGRAM_PAGE_4K, ENGRAM_PAGE_16K, ENGRAM_ROW_BYTES, ENGRAM_SCALE_ROW_BYTES,
    ENGRAM_SMALL_PAGE_INTERNAL_DOMAIN, ENGRAM_SMALL_PAGE_LEAF_DOMAIN, ENGRAM_WEIGHT_ROW_BYTES,
    EngramLeafTable, EngramPageAnchor, EngramPageGeometry, EngramPagedBuildOutput,
    EngramSmallPageTree, VerifiedEngramGather, build_engram_paged_shard_interleaved,
    engram_small_page_internal_hash, engram_small_page_leaf_hash, verify_and_gather_engram_rows,
    verify_and_gather_engram_rows_with_geometry,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest as Sha2Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{CancelToken, Digest, checked_span_end};

/// Standard 4 MiB shard Merkle leaf size (§7.2).
pub const MERKLE_LEAF_4M_BYTES: usize = 4 * 1024 * 1024;
/// Domain separation byte for 4 MiB shard Merkle leaves (§7.2).
pub const MERKLE_4M_LEAF_DOMAIN: u8 = 0x00;
/// Domain separation byte for 4 MiB shard Merkle internal nodes (§7.2).
pub const MERKLE_4M_INTERNAL_DOMAIN: u8 = 0x01;

const MRKL_MAGIC: &[u8; 8] = b"TVMRKL01";
const MAX_SHORT_READ_RETRIES: usize = 4;

/// Binary inclusion proof for a single Merkle leaf (4 MiB shard or small-page tree).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub leaf_index: u64,
    pub siblings: Vec<Digest>,
}

/// Computes `SHA256(0x00 || shard_id:u64le || leaf_idx:u64le || len:u64le || bytes)` (§7.2).
#[must_use]
pub fn merkle_4m_leaf_hash(shard_id: u64, leaf_idx: u64, bytes: &[u8]) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update([MERKLE_4M_LEAF_DOMAIN]);
    hasher.update(shard_id.to_le_bytes());
    hasher.update(leaf_idx.to_le_bytes());
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
    finalize_digest(hasher)
}

/// Computes `SHA256(0x01 || left || right)` (§7.2).
#[must_use]
pub fn merkle_4m_internal_hash(left: &Digest, right: &Digest) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update([MERKLE_4M_INTERNAL_DOMAIN]);
    hasher.update(left.as_bytes());
    hasher.update(right.as_bytes());
    finalize_digest(hasher)
}

/// Complete binary 4 MiB shard Merkle tree (odd last node duplicated at each level).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MerkleTree4M {
    shard_id: u64,
    byte_len: u64,
    levels: Vec<Vec<Digest>>,
}

impl MerkleTree4M {
    /// Constructs a 4 MiB Merkle tree from precomputed leaf digests.
    pub fn from_leaves(shard_id: u64, byte_len: u64, leaves: Vec<Digest>) -> CoreResult<Self> {
        if byte_len == 0 || leaves.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "MerkleTree4M::from_leaves",
                "shard must have non-zero byte_len and at least 1 leaf",
            ));
        }
        let expected_leaves = byte_len.div_ceil(MERKLE_LEAF_4M_BYTES as u64);
        if leaves.len() as u64 != expected_leaves {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "MerkleTree4M::from_leaves",
                format!(
                    "leaf count {} != expected {expected_leaves} for byte_len {byte_len}",
                    leaves.len()
                ),
            ));
        }
        let levels = build_merkle_levels(leaves, merkle_4m_internal_hash);
        Ok(Self {
            shard_id,
            byte_len,
            levels,
        })
    }

    #[must_use]
    pub const fn shard_id(&self) -> u64 {
        self.shard_id
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    #[must_use]
    pub fn root(&self) -> Digest {
        self.levels[self.levels.len() - 1][0]
    }

    #[must_use]
    pub fn leaf_count(&self) -> u64 {
        self.levels[0].len() as u64
    }

    #[must_use]
    pub fn leaves(&self) -> &[Digest] {
        &self.levels[0]
    }

    /// Generates an inclusion proof for `leaf_idx`.
    pub fn proof_for_leaf(&self, leaf_idx: u64) -> CoreResult<MerkleProof> {
        extract_proof(&self.levels, leaf_idx, "MerkleTree4M::proof_for_leaf")
    }

    /// Serializes the 4 MiB leaf list into `integrity/shard_<id>.mrkl` format.
    #[must_use]
    pub fn to_mrkl_bytes(&self) -> Vec<u8> {
        let leaves = self.leaves();
        let mut out = Vec::with_capacity(32 + leaves.len() * 32);
        out.extend_from_slice(MRKL_MAGIC);
        out.extend_from_slice(&self.shard_id.to_le_bytes());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
        out.extend_from_slice(&(leaves.len() as u64).to_le_bytes());
        for leaf in leaves {
            out.extend_from_slice(leaf.as_bytes());
        }
        out
    }

    /// Deserializes `integrity/shard_<id>.mrkl` and verifies its reconstructed root matches `expected_root`.
    pub fn from_mrkl_bytes_verified(
        raw: &[u8],
        expected_shard_id: u64,
        expected_byte_len: u64,
        expected_root: Digest,
    ) -> CoreResult<Self> {
        if raw.len() < 32 || &raw[0..8] != MRKL_MAGIC {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "MerkleTree4M::from_mrkl_bytes_verified",
                "invalid or truncated .mrkl header",
            ));
        }
        let shard_id = read_le_u64(&raw[8..16]);
        let byte_len = read_le_u64(&raw[16..24]);
        let leaf_count = read_le_u64(&raw[24..32]);
        if shard_id != expected_shard_id || byte_len != expected_byte_len {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "MerkleTree4M::from_mrkl_bytes_verified",
                "shard_id or byte_len mismatch in .mrkl metadata",
            ));
        }
        let expected_raw_len = leaf_count
            .checked_mul(32)
            .and_then(|n| n.checked_add(32))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "MerkleTree4M::from_mrkl_bytes_verified",
                    ".mrkl byte length overflow",
                )
            })?;
        if raw.len() as u64 != expected_raw_len {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "MerkleTree4M::from_mrkl_bytes_verified",
                ".mrkl payload length mismatch",
            ));
        }
        let mut leaves = Vec::with_capacity(leaf_count as usize);
        for chunk in raw[32..].as_chunks::<32>().0 {
            leaves.push(Digest(*chunk));
        }
        let tree = Self::from_leaves(shard_id, byte_len, leaves)?;
        if tree.root() != expected_root {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "MerkleTree4M::from_mrkl_bytes_verified",
                format!(
                    ".mrkl reconstructed root {} != expected manifest root {expected_root}",
                    tree.root()
                ),
            ));
        }
        Ok(tree)
    }
}

/// Streams a shard reader in bounded 4 MiB chunks to build its [`MerkleTree4M`].
pub fn build_4m_merkle_tree<R: Read>(
    shard_id: u64,
    reader: &mut R,
    cancel: Option<&CancelToken>,
) -> CoreResult<MerkleTree4M> {
    let mut buf = vec![0_u8; MERKLE_LEAF_4M_BYTES];
    let mut leaves = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut leaf_idx: u64 = 0;

    loop {
        if let Some(tok) = cancel {
            tok.check("build_4m_merkle_tree")?;
        }
        let n = read_up_to_full(reader, &mut buf)?;
        if n == 0 {
            break;
        }
        leaves.push(merkle_4m_leaf_hash(shard_id, leaf_idx, &buf[..n]));
        total_bytes = total_bytes.checked_add(n as u64).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "build_4m_merkle_tree",
                "shard byte length overflow",
            )
        })?;
        leaf_idx += 1;
    }

    MerkleTree4M::from_leaves(shard_id, total_bytes, leaves)
}

/// Builds a [`MerkleTree4M`] directly from an in-memory shard byte slice.
pub fn build_4m_merkle_tree_from_bytes(shard_id: u64, data: &[u8]) -> CoreResult<MerkleTree4M> {
    let mut cursor = std::io::Cursor::new(data);
    build_4m_merkle_tree(shard_id, &mut cursor, None)
}

/// Verifies a single 4 MiB shard leaf against `expected_root` (`MerkleVerifyFailed` exit 62).
pub fn verify_4m_leaf_proof(
    shard_id: u64,
    leaf_idx: u64,
    leaf_bytes: &[u8],
    proof: &MerkleProof,
    expected_root: Digest,
    total_leaves: u64,
) -> CoreResult<()> {
    if leaf_bytes.is_empty() || leaf_bytes.len() > MERKLE_LEAF_4M_BYTES {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "verify_4m_leaf_proof",
            format!("invalid 4 MiB leaf length {}", leaf_bytes.len()),
        ));
    }
    let leaf_hash = merkle_4m_leaf_hash(shard_id, leaf_idx, leaf_bytes);
    verify_merkle_proof_inner(
        leaf_idx,
        leaf_hash,
        proof,
        expected_root,
        total_leaves,
        merkle_4m_internal_hash,
        "verify_4m_leaf_proof",
    )
}

/// Immutable cache of already-authenticated 4 MiB shard leaves for `package.stream_verify.v1`.
#[derive(Clone, Debug, Default)]
pub struct VerifiedLeafCache4M {
    entries: BTreeMap<(u64, u64, Digest), Arc<[u8]>>,
}

impl VerifiedLeafCache4M {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn get(&self, shard_id: u64, leaf_idx: u64, root: Digest) -> Option<&Arc<[u8]>> {
        self.entries.get(&(shard_id, leaf_idx, root))
    }

    pub fn insert(&mut self, shard_id: u64, leaf_idx: u64, root: Digest, bytes: Arc<[u8]>) {
        self.entries.insert((shard_id, leaf_idx, root), bytes);
    }
}

/// Streaming verified slice reader (`package.stream_verify.v1`, §7.2, Q18).
///
/// Before returning any sub-slice `[offset..offset+len)`, authenticates every spanned full
/// 4 MiB leaf against `expected_root` and optionally caches the immutable verified leaf bytes.
#[allow(clippy::too_many_arguments)]
pub fn stream_verify_slice_4m<R: Read + Seek>(
    reader: &mut R,
    shard_id: u64,
    shard_byte_len: u64,
    expected_root: Digest,
    tree: &MerkleTree4M,
    offset: u64,
    len: u64,
    mut cache: Option<&mut VerifiedLeafCache4M>,
    cancel: Option<&CancelToken>,
) -> CoreResult<Vec<u8>> {
    if let Some(tok) = cancel {
        tok.check("package.stream_verify.v1")?;
    }
    let end = checked_span_end(offset, len, shard_byte_len)?;
    if len == 0 {
        return Ok(Vec::new());
    }
    if tree.shard_id() != shard_id
        || tree.byte_len() != shard_byte_len
        || tree.root() != expected_root
    {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "package.stream_verify.v1",
            "Merkle tree anchor does not match manifest shard root",
        ));
    }

    let leaf_sz = MERKLE_LEAF_4M_BYTES as u64;
    let first_leaf = offset / leaf_sz;
    let last_leaf = (end - 1) / leaf_sz;
    let total_leaves = tree.leaf_count();

    let mut out = Vec::with_capacity(usize::try_from(len).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "package.stream_verify.v1",
            "requested slice length exceeds usize",
        )
    })?);

    for leaf_idx in first_leaf..=last_leaf {
        if let Some(tok) = cancel {
            tok.check("package.stream_verify.v1")?;
        }
        let leaf_start = leaf_idx * leaf_sz;
        let leaf_len = (shard_byte_len - leaf_start).min(leaf_sz) as usize;

        let verified_leaf: Arc<[u8]> = if let Some(cached) = cache
            .as_deref()
            .and_then(|c| c.get(shard_id, leaf_idx, expected_root))
        {
            Arc::clone(cached)
        } else {
            reader.seek(SeekFrom::Start(leaf_start)).map_err(|err| {
                CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "package.stream_verify.v1",
                    format!("seek failed at leaf {leaf_idx} offset {leaf_start}: {err}"),
                )
            })?;
            let mut leaf_buf = vec![0_u8; leaf_len];
            read_exact_with_retries(reader, &mut leaf_buf, "package.stream_verify.v1")?;
            let proof = tree.proof_for_leaf(leaf_idx)?;
            verify_4m_leaf_proof(
                shard_id,
                leaf_idx,
                &leaf_buf,
                &proof,
                expected_root,
                total_leaves,
            )?;
            let arc_buf: Arc<[u8]> = Arc::from(leaf_buf);
            if let Some(c) = cache.as_deref_mut() {
                c.insert(shard_id, leaf_idx, expected_root, Arc::clone(&arc_buf));
            }
            arc_buf
        };

        let copy_start = offset.saturating_sub(leaf_start) as usize;
        let copy_end = (end - leaf_start).min(leaf_len as u64) as usize;
        out.extend_from_slice(&verified_leaf[copy_start..copy_end]);
    }

    Ok(out)
}

pub(crate) fn build_merkle_levels<F>(leaves: Vec<Digest>, hash_pair: F) -> Vec<Vec<Digest>>
where
    F: Fn(&Digest, &Digest) -> Digest,
{
    let mut levels = Vec::new();
    levels.push(leaves);
    while levels[levels.len() - 1].len() > 1 {
        let prev = &levels[levels.len() - 1];
        let mut next = Vec::with_capacity(prev.len().div_ceil(2));
        let mut i = 0;
        while i < prev.len() {
            let left = &prev[i];
            let right = if i + 1 < prev.len() {
                &prev[i + 1]
            } else {
                left
            };
            next.push(hash_pair(left, right));
            i += 2;
        }
        levels.push(next);
    }
    levels
}

pub(crate) fn compute_merkle_root<F>(leaves: &[Digest], hash_pair: F) -> Digest
where
    F: Fn(&Digest, &Digest) -> Digest,
{
    if leaves.len() == 1 {
        return leaves[0];
    }
    let mut cur: Vec<Digest> = Vec::with_capacity(leaves.len().div_ceil(2));
    let mut i = 0;
    while i < leaves.len() {
        let left = &leaves[i];
        let right = if i + 1 < leaves.len() {
            &leaves[i + 1]
        } else {
            left
        };
        cur.push(hash_pair(left, right));
        i += 2;
    }
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len().div_ceil(2));
        let mut j = 0;
        while j < cur.len() {
            let left = &cur[j];
            let right = if j + 1 < cur.len() { &cur[j + 1] } else { left };
            next.push(hash_pair(left, right));
            j += 2;
        }
        cur = next;
    }
    cur[0]
}

pub(crate) fn extract_proof(
    levels: &[Vec<Digest>],
    leaf_idx: u64,
    context: &'static str,
) -> CoreResult<MerkleProof> {
    if levels.is_empty() || leaf_idx >= levels[0].len() as u64 {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            context,
            format!("leaf_idx {leaf_idx} out of bounds"),
        ));
    }
    let mut siblings = Vec::with_capacity(levels.len().saturating_sub(1));
    let mut idx = leaf_idx as usize;
    for level in &levels[..levels.len() - 1] {
        let sib_idx = if idx.is_multiple_of(2) {
            (idx + 1).min(level.len() - 1)
        } else {
            idx - 1
        };
        siblings.push(level[sib_idx]);
        idx /= 2;
    }
    Ok(MerkleProof {
        leaf_index: leaf_idx,
        siblings,
    })
}

pub(crate) fn verify_merkle_proof_inner<F>(
    leaf_idx: u64,
    leaf_hash: Digest,
    proof: &MerkleProof,
    expected_root: Digest,
    total_leaves: u64,
    hash_pair: F,
    context: &'static str,
) -> CoreResult<()>
where
    F: Fn(&Digest, &Digest) -> Digest,
{
    if proof.leaf_index != leaf_idx || leaf_idx >= total_leaves {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            context,
            format!(
                "proof leaf_index {} mismatch or out of range (expected {leaf_idx}, total {total_leaves})",
                proof.leaf_index
            ),
        ));
    }
    let exp_depth = expected_proof_depth(total_leaves);
    if proof.siblings.len() != exp_depth {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            context,
            format!(
                "proof sibling depth {} != expected {exp_depth}",
                proof.siblings.len()
            ),
        ));
    }
    let mut cur = leaf_hash;
    let mut idx = leaf_idx;
    for sibling in &proof.siblings {
        cur = if idx & 1 == 0 {
            hash_pair(&cur, sibling)
        } else {
            hash_pair(sibling, &cur)
        };
        idx >>= 1;
    }
    if cur != expected_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            context,
            format!("computed Merkle root {cur} != expected {expected_root}"),
        ));
    }
    Ok(())
}

pub(crate) fn start_4m_leaf_hasher(shard_id: u64, leaf_idx: u64, expected_len: u64) -> Sha256 {
    let mut h = Sha256::new();
    h.update([MERKLE_4M_LEAF_DOMAIN]);
    h.update(shard_id.to_le_bytes());
    h.update(leaf_idx.to_le_bytes());
    h.update(expected_len.to_le_bytes());
    h
}

pub(crate) fn finalize_digest(hasher: Sha256) -> Digest {
    let raw = hasher.finalize();
    let mut bytes = [0_u8; 32];
    bytes.copy_from_slice(&raw);
    Digest(bytes)
}

pub(crate) fn read_le_u64(slice: &[u8]) -> u64 {
    let mut arr = [0_u8; 8];
    arr.copy_from_slice(slice);
    u64::from_le_bytes(arr)
}

pub(crate) fn read_exact_with_retries<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    context: &'static str,
) -> CoreResult<()> {
    let mut filled = 0_usize;
    let mut zero_reads = 0_usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => {
                zero_reads += 1;
                if zero_reads > MAX_SHORT_READ_RETRIES {
                    return Err(CoreError::quant(
                        QuantErrorCode::IoAlignmentOrShortRead,
                        context,
                        format!(
                            "unexpected short read / EOF after {filled} of {} bytes",
                            buf.len()
                        ),
                    ));
                }
            }
            Ok(n) => {
                filled += n;
                zero_reads = 0;
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    context,
                    format!("I/O read error: {err}"),
                ));
            }
        }
    }
    Ok(())
}

fn expected_proof_depth(total_leaves: u64) -> usize {
    let mut n = total_leaves;
    let mut depth = 0_usize;
    while n > 1 {
        n = n.div_ceil(2);
        depth += 1;
    }
    depth
}

fn read_up_to_full<R: Read>(reader: &mut R, buf: &mut [u8]) -> CoreResult<usize> {
    let mut filled = 0_usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "read_up_to_full",
                    format!("stream read error: {err}"),
                ));
            }
        }
    }
    Ok(filled)
}
