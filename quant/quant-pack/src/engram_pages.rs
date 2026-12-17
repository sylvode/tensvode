//! `tv.engram.pages.v1` small-page Merkle tree (`0x20`/`0x21`), dual-cursor streaming
//! `264 B/row` interleaver, resident leaf table, and verified row gather (`engram.verify_pages.v1`,
//! DS.5, DS.10, Q71).

use sha2::{Digest as Sha2Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::Digest;

use crate::manifest::EngramPageTableRef;
use crate::merkle::{
    MERKLE_LEAF_4M_BYTES, MerkleProof, MerkleTree4M, build_merkle_levels, compute_merkle_root,
    extract_proof, finalize_digest, read_exact_with_retries, read_le_u64, start_4m_leaf_hasher,
    verify_merkle_proof_inner,
};

/// DeepSeek-V4.1 Engram row weight payload (`256 B` FP8 E4M3, DS.5).
pub const ENGRAM_WEIGHT_ROW_BYTES: u64 = 256;
/// DeepSeek-V4.1 Engram row scale payload (`8 B` UE8M0, DS.5).
pub const ENGRAM_SCALE_ROW_BYTES: u64 = 8;
/// Interleaved Engram row size (`256 + 8 = 264 B`, DS.5, Q71).
pub const ENGRAM_ROW_BYTES: u64 = ENGRAM_WEIGHT_ROW_BYTES + ENGRAM_SCALE_ROW_BYTES;
/// 4 KiB Engram page size (`15 rows/page`, `136 B` zero tail pad).
pub const ENGRAM_PAGE_4K: u64 = 4096;
/// 16 KiB Engram page size (`62 rows/page`, `16 B` zero tail pad).
pub const ENGRAM_PAGE_16K: u64 = 16384;
/// Domain separation byte for `tv.engram.pages.v1` small-page Merkle leaves (DS.5, DS.10).
pub const ENGRAM_SMALL_PAGE_LEAF_DOMAIN: u8 = 0x20;
/// Domain separation byte for `tv.engram.pages.v1` small-page Merkle internal nodes (DS.5).
pub const ENGRAM_SMALL_PAGE_INTERNAL_DOMAIN: u8 = 0x21;

const PMRK_MAGIC: &[u8; 8] = b"TVPMRK01";

/// Computes `SHA256(0x20 || shard_id:u64le || layer_id:u64le || page_idx:u64le || valid_rows:u64le || page_bytes:u64le || page_buf)` (DS.5, DS.10).
#[must_use]
pub fn engram_small_page_leaf_hash(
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
    finalize_digest(hasher)
}

/// Computes `SHA256(0x21 || left || right)` (DS.5).
#[must_use]
pub fn engram_small_page_internal_hash(left: &Digest, right: &Digest) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update([ENGRAM_SMALL_PAGE_INTERNAL_DOMAIN]);
    hasher.update(left.as_bytes());
    hasher.update(right.as_bytes());
    finalize_digest(hasher)
}

/// Deterministic integer geometry for a `tv.engram.pages.v1` paged shard (DS.5, Q71).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramPageGeometry {
    pub row_count: u64,
    pub row_bytes: u64,
    pub page_bytes: u64,
    pub rows_per_page: u64,
    pub page_count: u64,
    pub tail_pad_bytes_full_page: u64,
    pub total_shard_bytes: u64,
    pub leaf_table_bytes: u64,
}

impl EngramPageGeometry {
    /// Computes canonical Engram shard geometry for `264 B` rows and `4 KiB` / `16 KiB` pages.
    pub fn compute(row_count: u64, page_bytes: u64) -> CoreResult<Self> {
        if page_bytes != ENGRAM_PAGE_4K && page_bytes != ENGRAM_PAGE_16K {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "EngramPageGeometry::compute",
                format!("Engram page_bytes {page_bytes} must be 4096 or 16384"),
            ));
        }
        Self::compute_custom(row_count, ENGRAM_ROW_BYTES, page_bytes)
    }

    /// Computes generalized paged-table geometry (also used for compact DS.10 synthetic vectors).
    pub fn compute_custom(row_count: u64, row_bytes: u64, page_bytes: u64) -> CoreResult<Self> {
        if row_count == 0 || row_bytes == 0 || page_bytes < row_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "EngramPageGeometry::compute_custom",
                format!(
                    "invalid Engram geometry: row_count={row_count}, row_bytes={row_bytes}, page_bytes={page_bytes}"
                ),
            ));
        }
        let rows_per_page = page_bytes / row_bytes;
        let page_count = row_count.div_ceil(rows_per_page);
        let tail_pad_bytes_full_page = page_bytes - rows_per_page * row_bytes;
        let total_shard_bytes = page_count.checked_mul(page_bytes).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "EngramPageGeometry::compute_custom",
                "total_shard_bytes u64 overflow",
            )
        })?;
        let leaf_table_bytes = page_count.checked_mul(32).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "EngramPageGeometry::compute_custom",
                "leaf_table_bytes u64 overflow",
            )
        })?;
        Ok(Self {
            row_count,
            row_bytes,
            page_bytes,
            rows_per_page,
            page_count,
            tail_pad_bytes_full_page,
            total_shard_bytes,
            leaf_table_bytes,
        })
    }

    /// Returns the number of valid rows stored in `page_idx` (`1..=rows_per_page`).
    pub fn valid_rows_in_page(&self, page_idx: u64) -> CoreResult<u64> {
        if page_idx >= self.page_count {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "EngramPageGeometry::valid_rows_in_page",
                format!("page_idx {page_idx} >= page_count {}", self.page_count),
            ));
        }
        let start_row = page_idx * self.rows_per_page;
        Ok((self.row_count - start_row).min(self.rows_per_page))
    }
}

/// Complete `tv.engram.pages.v1` small-page Merkle tree (`0x20`/`0x21`, DS.5, Q71).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramSmallPageTree {
    shard_id: u64,
    layer_id: u32,
    geometry: EngramPageGeometry,
    levels: Vec<Vec<Digest>>,
}

impl EngramSmallPageTree {
    /// Builds an [`EngramSmallPageTree`] from precomputed `0x20`-tagged small-page leaf hashes.
    pub fn from_leaves(
        shard_id: u64,
        layer_id: u32,
        geometry: EngramPageGeometry,
        leaves: Vec<Digest>,
    ) -> CoreResult<Self> {
        if leaves.len() as u64 != geometry.page_count {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "EngramSmallPageTree::from_leaves",
                format!(
                    "small-page leaf count {} != expected page_count {}",
                    leaves.len(),
                    geometry.page_count
                ),
            ));
        }
        let levels = build_merkle_levels(leaves, engram_small_page_internal_hash);
        Ok(Self {
            shard_id,
            layer_id,
            geometry,
            levels,
        })
    }

    #[must_use]
    pub const fn shard_id(&self) -> u64 {
        self.shard_id
    }

    #[must_use]
    pub const fn layer_id(&self) -> u32 {
        self.layer_id
    }

    #[must_use]
    pub const fn geometry(&self) -> EngramPageGeometry {
        self.geometry
    }

    #[must_use]
    pub fn root(&self) -> Digest {
        self.levels[self.levels.len() - 1][0]
    }

    #[must_use]
    pub fn leaves(&self) -> &[Digest] {
        &self.levels[0]
    }

    /// Generates a small-page Merkle inclusion proof for `page_idx`.
    pub fn proof_for_page(&self, page_idx: u64) -> CoreResult<MerkleProof> {
        extract_proof(
            &self.levels,
            page_idx,
            "EngramSmallPageTree::proof_for_page",
        )
    }

    /// Converts the flat leaf hash array into a root-anchored [`EngramLeafTable`].
    #[must_use]
    pub fn to_leaf_table(&self) -> EngramLeafTable {
        EngramLeafTable {
            small_page_root: self.root(),
            leaves: self.leaves().to_vec(),
        }
    }

    /// Serializes the small-page leaf table into `integrity/engram_l<layer>.pmrk`.
    #[must_use]
    pub fn to_pmrk_bytes(&self) -> Vec<u8> {
        let leaves = self.leaves();
        let mut out = Vec::with_capacity(48 + leaves.len() * 32);
        out.extend_from_slice(PMRK_MAGIC);
        out.extend_from_slice(&self.shard_id.to_le_bytes());
        out.extend_from_slice(&self.layer_id.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&self.geometry.row_count.to_le_bytes());
        out.extend_from_slice(&self.geometry.page_bytes.to_le_bytes());
        out.extend_from_slice(&self.geometry.page_count.to_le_bytes());
        for leaf in leaves {
            out.extend_from_slice(leaf.as_bytes());
        }
        out
    }

    /// Deserializes `integrity/engram_l<layer>.pmrk` and verifies its root against `expected_root`.
    pub fn from_pmrk_bytes_verified(
        raw: &[u8],
        expected_shard_id: u64,
        expected_layer_id: u32,
        expected_row_count: u64,
        expected_page_bytes: u64,
        expected_root: Digest,
    ) -> CoreResult<Self> {
        if raw.len() < 48 || &raw[0..8] != PMRK_MAGIC {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramSmallPageTree::from_pmrk_bytes_verified",
                "invalid or truncated .pmrk header",
            ));
        }
        let shard_id = read_le_u64(&raw[8..16]);
        let layer_id = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let rsv = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let row_count = read_le_u64(&raw[24..32]);
        let page_bytes = read_le_u64(&raw[32..40]);
        let page_count = read_le_u64(&raw[40..48]);
        if rsv != 0
            || shard_id != expected_shard_id
            || layer_id != expected_layer_id
            || row_count != expected_row_count
            || page_bytes != expected_page_bytes
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramSmallPageTree::from_pmrk_bytes_verified",
                ".pmrk metadata mismatch against manifest EngramPageTableRef",
            ));
        }
        let geometry = EngramPageGeometry::compute(row_count, page_bytes)?;
        if page_count != geometry.page_count {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramSmallPageTree::from_pmrk_bytes_verified",
                ".pmrk page_count mismatch",
            ));
        }
        let expected_len = page_count
            .checked_mul(32)
            .and_then(|n| n.checked_add(48))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "EngramSmallPageTree::from_pmrk_bytes_verified",
                    ".pmrk byte length overflow",
                )
            })?;
        if raw.len() as u64 != expected_len {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramSmallPageTree::from_pmrk_bytes_verified",
                ".pmrk payload length mismatch",
            ));
        }
        let mut leaves = Vec::with_capacity(page_count as usize);
        for chunk in raw[48..].as_chunks::<32>().0 {
            leaves.push(Digest(*chunk));
        }
        let tree = Self::from_leaves(shard_id, layer_id, geometry, leaves)?;
        if tree.root() != expected_root {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramSmallPageTree::from_pmrk_bytes_verified",
                format!(
                    ".pmrk reconstructed root {} != manifest small_page_root {expected_root}",
                    tree.root()
                ),
            ));
        }
        Ok(tree)
    }
}

/// Root-verified resident flat small-page leaf hash table (0 extra seeks on cold read, DS.5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramLeafTable {
    small_page_root: Digest,
    leaves: Vec<Digest>,
}

impl EngramLeafTable {
    /// Verifies that `leaves` roll up to `expected_small_page_root` (`0x21` internal nodes).
    pub fn new(leaves: Vec<Digest>, expected_small_page_root: Digest) -> CoreResult<Self> {
        if leaves.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "EngramLeafTable::new",
                "leaf table cannot be empty",
            ));
        }
        let root = compute_merkle_root(&leaves, engram_small_page_internal_hash);
        if root != expected_small_page_root {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramLeafTable::new",
                format!("leaf table root {root} != expected {expected_small_page_root}"),
            ));
        }
        Ok(Self {
            small_page_root: expected_small_page_root,
            leaves,
        })
    }

    /// Deserializes `integrity/engram_l<layer>.pmrk` directly into a flat root-verified
    /// [`EngramLeafTable`] without retaining redundant internal Merkle levels (halves RAM and
    /// gives O(1) cold-read verification, `A2-M11`).
    pub fn from_pmrk_bytes_verified(
        raw: &[u8],
        expected_shard_id: u64,
        expected_layer_id: u32,
        expected_row_count: u64,
        expected_page_bytes: u64,
        expected_root: Digest,
    ) -> CoreResult<Self> {
        if raw.len() < 48 || &raw[0..8] != PMRK_MAGIC {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramLeafTable::from_pmrk_bytes_verified",
                "invalid or truncated .pmrk header",
            ));
        }
        let shard_id = read_le_u64(&raw[8..16]);
        let layer_id = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let rsv = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let row_count = read_le_u64(&raw[24..32]);
        let page_bytes = read_le_u64(&raw[32..40]);
        let page_count = read_le_u64(&raw[40..48]);
        if rsv != 0
            || shard_id != expected_shard_id
            || layer_id != expected_layer_id
            || row_count != expected_row_count
            || page_bytes != expected_page_bytes
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramLeafTable::from_pmrk_bytes_verified",
                ".pmrk metadata mismatch against manifest EngramPageTableRef",
            ));
        }
        let geometry = EngramPageGeometry::compute(row_count, page_bytes)?;
        if page_count != geometry.page_count {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramLeafTable::from_pmrk_bytes_verified",
                ".pmrk page_count mismatch",
            ));
        }
        let expected_len = page_count
            .checked_mul(32)
            .and_then(|n| n.checked_add(48))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "EngramLeafTable::from_pmrk_bytes_verified",
                    ".pmrk byte length overflow",
                )
            })?;
        if raw.len() as u64 != expected_len {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EngramLeafTable::from_pmrk_bytes_verified",
                ".pmrk payload length mismatch",
            ));
        }
        let mut leaves = Vec::with_capacity(page_count as usize);
        for chunk in raw[48..].as_chunks::<32>().0 {
            leaves.push(Digest(*chunk));
        }
        Self::new(leaves, expected_root)
    }

    #[must_use]
    pub const fn root(&self) -> Digest {
        self.small_page_root
    }

    #[must_use]
    pub fn leaves(&self) -> &[Digest] {
        &self.leaves
    }
}

/// Cryptographic anchor used by [`verify_and_gather_engram_rows`].
#[derive(Clone, Copy, Debug)]
pub enum EngramPageAnchor<'a> {
    /// Resident root-verified flat leaf table (O(1) single-step verification).
    LeafTable(&'a EngramLeafTable),
    /// Full in-memory small-page Merkle tree.
    Tree(&'a EngramSmallPageTree),
    /// Per-page Merkle inclusion proofs verified directly up to `small_page_root`.
    Proofs {
        small_page_root: Digest,
        proofs: &'a BTreeMap<u64, MerkleProof>,
    },
}

/// Output of dual-cursor streaming interleaved Engram shard construction (DS.5, Q71).
#[derive(Clone, Debug)]
pub struct EngramPagedBuildOutput {
    pub shard_id: u64,
    pub layer_id: u32,
    pub geometry: EngramPageGeometry,
    pub small_page_tree: EngramSmallPageTree,
    pub shard_tree_4m: MerkleTree4M,
}

impl EngramPagedBuildOutput {
    #[must_use]
    pub fn page_table_ref(&self, relative_path: impl Into<String>) -> EngramPageTableRef {
        EngramPageTableRef {
            layer_id: self.layer_id,
            shard_id: self.shard_id,
            relative_path: relative_path.into(),
            row_count: self.geometry.row_count,
            row_bytes: self.geometry.row_bytes,
            page_bytes: self.geometry.page_bytes,
            rows_per_page: self.geometry.rows_per_page,
            page_count: self.geometry.page_count,
            small_page_root: self.small_page_tree.root(),
            shard_root_4m: self.shard_tree_4m.root(),
        }
    }
}

/// Dual-cursor streaming interleaver writing `264 B/row` (`256 B FP8` + `8 B UE8M0`) into
/// zero-padded 4 KiB / 16 KiB pages while simultaneously building BOTH the small-page Merkle tree
/// (`0x20`/`0x21`) AND the 4 MiB shard Merkle tree (`0x00`/`0x01`) (DS.5, Q71).
pub fn build_engram_paged_shard_interleaved<R1: Read, R2: Read, W: Write>(
    weight_reader: &mut R1,
    scale_reader: &mut R2,
    row_count: u64,
    shard_id: u64,
    layer_id: u32,
    page_bytes: u64,
    out_writer: &mut W,
) -> CoreResult<EngramPagedBuildOutput> {
    let geometry = EngramPageGeometry::compute(row_count, page_bytes)?;
    let page_len = geometry.page_bytes as usize;
    let mut page_buf = vec![0_u8; page_len];

    let mut small_page_leaves = Vec::with_capacity(geometry.page_count as usize);
    let total_4m_leaves = geometry
        .total_shard_bytes
        .div_ceil(MERKLE_LEAF_4M_BYTES as u64);
    let mut leaves_4m = Vec::with_capacity(total_4m_leaves as usize);

    let mut cur_4m_idx: u64 = 0;
    let mut cur_4m_written: u64 = 0;
    let mut cur_4m_expected = geometry.total_shard_bytes.min(MERKLE_LEAF_4M_BYTES as u64);
    let mut hasher_4m = start_4m_leaf_hasher(shard_id, cur_4m_idx, cur_4m_expected);

    for page_idx in 0..geometry.page_count {
        page_buf.fill(0);
        let valid_rows = geometry.valid_rows_in_page(page_idx)?;
        for slot in 0..valid_rows {
            let base = (slot * ENGRAM_ROW_BYTES) as usize;
            read_exact_with_retries(
                weight_reader,
                &mut page_buf[base..base + ENGRAM_WEIGHT_ROW_BYTES as usize],
                "build_engram_paged_shard_interleaved(weight)",
            )?;
            read_exact_with_retries(
                scale_reader,
                &mut page_buf
                    [base + ENGRAM_WEIGHT_ROW_BYTES as usize..base + ENGRAM_ROW_BYTES as usize],
                "build_engram_paged_shard_interleaved(scale)",
            )?;
        }

        out_writer.write_all(&page_buf).map_err(|err| {
            CoreError::IoError(format!(
                "failed writing Engram page {page_idx} for shard {shard_id}: {err}"
            ))
        })?;

        small_page_leaves.push(engram_small_page_leaf_hash(
            shard_id,
            u64::from(layer_id),
            page_idx,
            valid_rows,
            &page_buf,
        ));

        let mut fed: usize = 0;
        while fed < page_len {
            let rem = (cur_4m_expected - cur_4m_written) as usize;
            let take = (page_len - fed).min(rem);
            hasher_4m.update(&page_buf[fed..fed + take]);
            fed += take;
            cur_4m_written += take as u64;
            if cur_4m_written == cur_4m_expected {
                leaves_4m.push(finalize_digest(hasher_4m));
                cur_4m_idx += 1;
                cur_4m_written = 0;
                let bytes_done = cur_4m_idx * MERKLE_LEAF_4M_BYTES as u64;
                if bytes_done < geometry.total_shard_bytes {
                    cur_4m_expected =
                        (geometry.total_shard_bytes - bytes_done).min(MERKLE_LEAF_4M_BYTES as u64);
                    hasher_4m = start_4m_leaf_hasher(shard_id, cur_4m_idx, cur_4m_expected);
                } else {
                    hasher_4m = Sha256::new();
                }
            }
        }
    }

    let small_page_tree =
        EngramSmallPageTree::from_leaves(shard_id, layer_id, geometry, small_page_leaves)?;
    let shard_tree_4m = MerkleTree4M::from_leaves(shard_id, geometry.total_shard_bytes, leaves_4m)?;
    Ok(EngramPagedBuildOutput {
        shard_id,
        layer_id,
        geometry,
        small_page_tree,
        shard_tree_4m,
    })
}

/// Streams an existing paged `.tvp` Engram shard page-by-page in O(`page_bytes`) RAM (`A2-C4`),
/// verifying every page's zero tail padding and authenticating the source shard's complete
/// `small_page_root` against `expected_src_small_page_root`, while writing the destination `.tvp`
/// and building both the destination `0x20`/`0x21` small-page tree and `0x00`/`0x01` 4 MiB tree.
#[allow(clippy::too_many_arguments)]
pub fn stream_copy_and_verify_engram_tvp<R: Read, W: Write>(
    src_reader: &mut R,
    src_shard_id: u64,
    expected_src_small_page_root: Digest,
    dst_shard_id: u64,
    layer_id: u32,
    row_count: u64,
    page_bytes: u64,
    out_writer: &mut W,
) -> CoreResult<EngramPagedBuildOutput> {
    let geometry = EngramPageGeometry::compute(row_count, page_bytes)?;
    let page_len = geometry.page_bytes as usize;
    let row_len = geometry.row_bytes as usize;
    let mut page_buf = vec![0_u8; page_len];

    let mut src_small_leaves = Vec::with_capacity(geometry.page_count as usize);
    let mut dst_small_leaves = Vec::with_capacity(geometry.page_count as usize);
    let total_4m_leaves = geometry
        .total_shard_bytes
        .div_ceil(MERKLE_LEAF_4M_BYTES as u64);
    let mut leaves_4m = Vec::with_capacity(total_4m_leaves as usize);

    let mut cur_4m_idx: u64 = 0;
    let mut cur_4m_written: u64 = 0;
    let mut cur_4m_expected = geometry.total_shard_bytes.min(MERKLE_LEAF_4M_BYTES as u64);
    let mut hasher_4m = start_4m_leaf_hasher(dst_shard_id, cur_4m_idx, cur_4m_expected);

    for page_idx in 0..geometry.page_count {
        read_exact_with_retries(
            src_reader,
            &mut page_buf,
            "stream_copy_and_verify_engram_tvp",
        )?;
        let valid_rows = geometry.valid_rows_in_page(page_idx)?;
        if page_buf[(valid_rows as usize) * row_len..]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "stream_copy_and_verify_engram_tvp",
                format!("non-zero tail padding on source Engram page {page_idx}"),
            ));
        }

        let src_leaf = engram_small_page_leaf_hash(
            src_shard_id,
            u64::from(layer_id),
            page_idx,
            valid_rows,
            &page_buf,
        );
        src_small_leaves.push(src_leaf);

        let dst_leaf = if dst_shard_id == src_shard_id {
            src_leaf
        } else {
            engram_small_page_leaf_hash(
                dst_shard_id,
                u64::from(layer_id),
                page_idx,
                valid_rows,
                &page_buf,
            )
        };
        dst_small_leaves.push(dst_leaf);

        out_writer.write_all(&page_buf).map_err(|err| {
            CoreError::IoError(format!(
                "failed streaming Engram page {page_idx} for shard {dst_shard_id}: {err}"
            ))
        })?;

        let mut fed: usize = 0;
        while fed < page_len {
            let rem = (cur_4m_expected - cur_4m_written) as usize;
            let take = (page_len - fed).min(rem);
            hasher_4m.update(&page_buf[fed..fed + take]);
            fed += take;
            cur_4m_written += take as u64;
            if cur_4m_written == cur_4m_expected {
                leaves_4m.push(finalize_digest(hasher_4m));
                cur_4m_idx += 1;
                cur_4m_written = 0;
                let bytes_done = cur_4m_idx * MERKLE_LEAF_4M_BYTES as u64;
                if bytes_done < geometry.total_shard_bytes {
                    cur_4m_expected =
                        (geometry.total_shard_bytes - bytes_done).min(MERKLE_LEAF_4M_BYTES as u64);
                    hasher_4m = start_4m_leaf_hasher(dst_shard_id, cur_4m_idx, cur_4m_expected);
                } else {
                    hasher_4m = Sha256::new();
                }
            }
        }
    }

    let computed_src_root = compute_merkle_root(&src_small_leaves, engram_small_page_internal_hash);
    if computed_src_root != expected_src_small_page_root {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "stream_copy_and_verify_engram_tvp",
            format!(
                "source Engram small_page_root {computed_src_root} != expected {expected_src_small_page_root}"
            ),
        ));
    }

    let small_page_tree =
        EngramSmallPageTree::from_leaves(dst_shard_id, layer_id, geometry, dst_small_leaves)?;
    let shard_tree_4m =
        MerkleTree4M::from_leaves(dst_shard_id, geometry.total_shard_bytes, leaves_4m)?;
    Ok(EngramPagedBuildOutput {
        shard_id: dst_shard_id,
        layer_id,
        geometry,
        small_page_tree,
        shard_tree_4m,
    })
}

/// Verified gather output returned by [`verify_and_gather_engram_rows`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedEngramGather {
    pub rows: Vec<u8>,
    pub unique_pages_read: usize,
    pub verified_page_indices: Vec<u64>,
    pub scatter_map: Vec<(u64, u64)>,
}

/// Deduplicates `row_ids` into unique pages, verifies zero tail padding AND small-page Merkle
/// integrity (`MerkleVerifyFailed` exit 62 on any tamper, cross-layer swap, or non-zero tail pad),
/// and scatters verified `264 B` rows back in original request order (`engram.verify_pages.v1`).
pub fn verify_and_gather_engram_rows<R: Read + Seek>(
    reader: &mut R,
    shard_id: u64,
    layer_id: u32,
    row_count: u64,
    page_bytes: u64,
    row_ids: &[u64],
    anchor: EngramPageAnchor<'_>,
) -> CoreResult<VerifiedEngramGather> {
    let geometry = EngramPageGeometry::compute(row_count, page_bytes)?;
    verify_and_gather_engram_rows_with_geometry(
        reader, shard_id, layer_id, geometry, row_ids, anchor,
    )
}

/// Generalized verified gather supporting custom `(row_bytes, page_bytes)` (e.g. DS.10 vector).
pub fn verify_and_gather_engram_rows_with_geometry<R: Read + Seek>(
    reader: &mut R,
    shard_id: u64,
    layer_id: u32,
    geometry: EngramPageGeometry,
    row_ids: &[u64],
    anchor: EngramPageAnchor<'_>,
) -> CoreResult<VerifiedEngramGather> {
    let mut scatter_map = Vec::with_capacity(row_ids.len());
    let mut unique_pages: BTreeMap<u64, Vec<u8>> = BTreeMap::new();

    for &row_id in row_ids {
        if row_id >= geometry.row_count {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "engram.verify_pages.v1",
                format!(
                    "requested row_id {row_id} >= row_count {}",
                    geometry.row_count
                ),
            ));
        }
        let page_idx = row_id / geometry.rows_per_page;
        let slot = row_id % geometry.rows_per_page;
        scatter_map.push((page_idx, slot));
        unique_pages.entry(page_idx).or_default();
    }

    let page_len = usize::try_from(geometry.page_bytes).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "engram.verify_pages.v1",
            "page_bytes > usize",
        )
    })?;
    let row_len = usize::try_from(geometry.row_bytes).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "engram.verify_pages.v1",
            "row_bytes > usize",
        )
    })?;

    for (&page_idx, slot_buf) in &mut unique_pages {
        let valid_rows = geometry.valid_rows_in_page(page_idx)?;
        let file_offset = page_idx.checked_mul(geometry.page_bytes).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "engram.verify_pages.v1",
                "page offset overflow",
            )
        })?;
        reader.seek(SeekFrom::Start(file_offset)).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "engram.verify_pages.v1",
                format!("seek failed for Engram page {page_idx}: {err}"),
            )
        })?;
        let mut page_buf = vec![0_u8; page_len];
        read_exact_with_retries(reader, &mut page_buf, "engram.verify_pages.v1")?;

        let valid_end = (valid_rows as usize) * row_len;
        if page_buf[valid_end..].iter().any(|&b| b != 0) {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "engram.verify_pages.v1",
                format!("non-zero tail padding detected on Engram page {page_idx}"),
            ));
        }

        let actual_leaf = engram_small_page_leaf_hash(
            shard_id,
            u64::from(layer_id),
            page_idx,
            valid_rows,
            &page_buf,
        );
        verify_small_page_anchor(anchor, page_idx, actual_leaf, geometry.page_count)?;
        *slot_buf = page_buf;
    }

    let mut rows = Vec::with_capacity(row_ids.len() * row_len);
    for &(page_idx, slot) in &scatter_map {
        let page_buf = unique_pages.get(&page_idx).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "engram.verify_pages.v1",
                "internal missing verified page",
            )
        })?;
        let start = (slot as usize) * row_len;
        rows.extend_from_slice(&page_buf[start..start + row_len]);
    }
    let verified_page_indices: Vec<u64> = unique_pages.keys().copied().collect();
    let unique_pages_read = verified_page_indices.len();
    Ok(VerifiedEngramGather {
        rows,
        unique_pages_read,
        verified_page_indices,
        scatter_map,
    })
}

fn verify_small_page_anchor(
    anchor: EngramPageAnchor<'_>,
    page_idx: u64,
    actual_leaf: Digest,
    total_pages: u64,
) -> CoreResult<()> {
    match anchor {
        EngramPageAnchor::LeafTable(table) => {
            let expected = table
                .leaves()
                .get(page_idx as usize)
                .copied()
                .ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "engram.verify_pages.v1",
                        format!("page_idx {page_idx} out of leaf table bounds"),
                    )
                })?;
            if actual_leaf != expected {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "engram.verify_pages.v1",
                    format!("small-page leaf hash mismatch on page {page_idx}"),
                ));
            }
            Ok(())
        }
        EngramPageAnchor::Tree(tree) => {
            let proof = tree.proof_for_page(page_idx)?;
            verify_merkle_proof_inner(
                page_idx,
                actual_leaf,
                &proof,
                tree.root(),
                total_pages,
                engram_small_page_internal_hash,
                "engram.verify_pages.v1",
            )
        }
        EngramPageAnchor::Proofs {
            small_page_root,
            proofs,
        } => {
            let proof = proofs.get(&page_idx).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "engram.verify_pages.v1",
                    format!("missing Merkle proof for Engram page {page_idx}"),
                )
            })?;
            verify_merkle_proof_inner(
                page_idx,
                actual_leaf,
                proof,
                small_page_root,
                total_pages,
                engram_small_page_internal_hash,
                "engram.verify_pages.v1",
            )
        }
    }
}
