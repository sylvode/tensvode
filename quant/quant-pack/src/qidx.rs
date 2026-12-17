//! Bounded B-Tree segment index (`index/*.qidx`, §7.1, Q18).
//!
//! Enforces single-page cap (`<= 256 KiB`), maximum depth (`<= 4`), strictly ascending
//! canonical `(param_key_id, variant_id, role, stage, part)` key ordering, SHA-256
//! parent-to-child page authentication, cycle detection, and illegal shard span overlap checks.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{Digest, checked_span_end};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

use crate::manifest::SegmentRole;
use crate::qidx_codec::{
    ByteCursor, ChildPointer, PAGE_KIND_INTERNAL, PAGE_KIND_LEAF, QIDX_HEADER_BYTES,
    decode_record_from, encode_leaf_page, pack_internal_level, pack_leaf_pages, slice_page_bounds,
    validate_shard_spans, write_qidx_header,
};

/// Maximum serialized size of a single `.qidx` B-Tree page (`256 KiB`, §7.1).
pub const MAX_QIDX_PAGE_BYTES: usize = 256 * 1024;
/// Maximum allowed depth of a `.qidx` B-Tree (`<= 4` levels, §7.1).
pub const MAX_QIDX_DEPTH: usize = 4;
/// Binary magic prefix for `TVQPACK` v1 `.qidx` files.
pub const QIDX_MAGIC: &[u8; 8] = b"TVQIDX01";

const MIN_CONFIGURABLE_PAGE_BYTES: usize = 256;

/// Primary key for segment lookup in `.qidx` (§7.1).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentKey {
    pub param_key_id: String,
    pub variant_id: Digest,
    pub role: SegmentRole,
    pub stage: u8,
    pub part: u32,
}

impl SegmentKey {
    #[must_use]
    pub fn new(
        param_key_id: impl Into<String>,
        variant_id: Digest,
        role: SegmentRole,
        stage: u8,
        part: u32,
    ) -> Self {
        Self {
            param_key_id: param_key_id.into(),
            variant_id,
            role,
            stage,
            part,
        }
    }

    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("SegmentKey.param_key_id", &self.param_key_id)?;
        validate_no_host_path("SegmentKey.param_key_id", &self.param_key_id)?;
        Ok(())
    }

    /// Canonical ordering bytes: `param_key_id || 0x00 || variant_id || role_tag || stage || part_be`.
    #[must_use]
    pub fn canonical_order_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.param_key_id.len() + 39);
        out.extend_from_slice(self.param_key_id.as_bytes());
        out.push(0_u8);
        out.extend_from_slice(self.variant_id.as_bytes());
        out.push(self.role.canonical_tag());
        out.push(self.stage);
        out.extend_from_slice(&self.part.to_be_bytes());
        out
    }
}

impl Ord for SegmentKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.param_key_id
            .as_bytes()
            .cmp(other.param_key_id.as_bytes())
            .then_with(|| self.variant_id.cmp(&other.variant_id))
            .then_with(|| self.role.canonical_tag().cmp(&other.role.canonical_tag()))
            .then_with(|| self.stage.cmp(&other.stage))
            .then_with(|| self.part.cmp(&other.part))
    }
}

impl PartialOrd for SegmentKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Complete physical segment descriptor indexed by `.qidx` (§7.1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentRecord {
    pub param_key_id: String,
    pub variant_id: Digest,
    pub role: SegmentRole,
    pub stage: u8,
    pub part: u32,
    pub shard_id: u64,
    pub offset_bytes: u64,
    pub payload_bytes: u64,
    pub aligned_bytes: u64,
    pub content_sha256: Digest,
}

impl SegmentRecord {
    #[must_use]
    pub fn key(&self) -> SegmentKey {
        SegmentKey {
            param_key_id: self.param_key_id.clone(),
            variant_id: self.variant_id,
            role: self.role,
            stage: self.stage,
            part: self.part,
        }
    }

    pub fn validate(&self, shard_limits: Option<&BTreeMap<u64, u64>>) -> CoreResult<()> {
        self.key().validate()?;
        if self.aligned_bytes == 0 || self.payload_bytes > self.aligned_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SegmentRecord::validate",
                format!(
                    "invalid segment lengths: payload_bytes={}, aligned_bytes={}",
                    self.payload_bytes, self.aligned_bytes
                ),
            ));
        }
        let _end = self
            .offset_bytes
            .checked_add(self.aligned_bytes)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "SegmentRecord::validate",
                    "segment offset_bytes + aligned_bytes u64 overflow",
                )
            })?;
        if let Some(limits) = shard_limits {
            let shard_len = limits.get(&self.shard_id).copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "SegmentRecord::validate",
                    format!("segment references unknown shard_id {}", self.shard_id),
                )
            })?;
            let _ = checked_span_end(self.offset_bytes, self.aligned_bytes, shard_len)?;
        }
        Ok(())
    }
}

/// Verified, immutable bounded B-Tree segment index (`index/*.qidx`).
#[derive(Clone, Debug)]
pub struct QidxTree {
    raw_bytes: Vec<u8>,
    depth: usize,
    page_count: u32,
    root_offset: u64,
    root_len: u32,
    root_sha256: Digest,
    records: Vec<SegmentRecord>,
}

impl QidxTree {
    /// Builds a bounded B-Tree using the standard `MAX_QIDX_PAGE_BYTES` (`256 KiB`) page cap.
    pub fn build(records: Vec<SegmentRecord>) -> CoreResult<Self> {
        Self::build_with_page_limit(records, MAX_QIDX_PAGE_BYTES)
    }

    /// Builds a bounded B-Tree with an explicit `max_page_bytes` (`256..=MAX_QIDX_PAGE_BYTES`).
    pub fn build_with_page_limit(
        records: Vec<SegmentRecord>,
        max_page_bytes: usize,
    ) -> CoreResult<Self> {
        if !(MIN_CONFIGURABLE_PAGE_BYTES..=MAX_QIDX_PAGE_BYTES).contains(&max_page_bytes) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::build_with_page_limit",
                format!(
                    "max_page_bytes {max_page_bytes} must be in {MIN_CONFIGURABLE_PAGE_BYTES}..={MAX_QIDX_PAGE_BYTES}"
                ),
            ));
        }
        let mut prev_key: Option<SegmentKey> = None;
        for rec in &records {
            rec.validate(None)?;
            let k = rec.key();
            if let Some(ref prev) = prev_key
                && *prev >= k
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::build",
                    format!(
                        "segment keys are not strictly ascending at `{}`",
                        rec.param_key_id
                    ),
                ));
            }
            prev_key = Some(k);
        }
        validate_shard_spans(&records)?;

        let mut buf = vec![0_u8; QIDX_HEADER_BYTES];
        let mut page_count: u32 = 0;

        if records.is_empty() {
            let page = encode_leaf_page(&[])?;
            let offset = buf.len() as u64;
            let len = page.len() as u32;
            let sha = Digest::hash_raw(&page);
            buf.extend_from_slice(&page);
            write_qidx_header(&mut buf, 1, 1, 0, offset, len, sha);
            return Ok(Self {
                raw_bytes: buf,
                depth: 1,
                page_count: 1,
                root_offset: offset,
                root_len: len,
                root_sha256: sha,
                records,
            });
        }

        let mut current_level =
            pack_leaf_pages(&records, max_page_bytes, &mut buf, &mut page_count)?;
        let mut level: u8 = 0;
        while current_level.len() > 1 {
            level += 1;
            if usize::from(level) >= MAX_QIDX_DEPTH {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::build",
                    format!(
                        "QidxTree requires depth {} exceeding MAX_QIDX_DEPTH ({MAX_QIDX_DEPTH})",
                        usize::from(level) + 1
                    ),
                ));
            }
            current_level = pack_internal_level(
                level,
                &current_level,
                max_page_bytes,
                &mut buf,
                &mut page_count,
            )?;
        }

        let root = &current_level[0];
        let depth = usize::from(level) + 1;
        write_qidx_header(
            &mut buf,
            depth as u8,
            page_count,
            records.len() as u64,
            root.child_offset,
            root.child_len,
            root.child_sha256,
        );
        Ok(Self {
            raw_bytes: buf,
            depth,
            page_count,
            root_offset: root.child_offset,
            root_len: root.child_len,
            root_sha256: root.child_sha256,
            records,
        })
    }

    /// Parses and verifies a serialized `.qidx` stream against `expected_root_sha256`.
    pub fn from_bytes_verified(
        raw: &[u8],
        expected_root_sha256: Digest,
        shard_limits: Option<&BTreeMap<u64, u64>>,
    ) -> CoreResult<Self> {
        if raw.len() < QIDX_HEADER_BYTES {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                "truncated .qidx header",
            ));
        }
        let mut hdr = ByteCursor::new(&raw[..QIDX_HEADER_BYTES]);
        if &hdr.read_array::<8>()? != QIDX_MAGIC {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "QidxTree::from_bytes_verified",
                "invalid .qidx magic header",
            ));
        }
        let depth = usize::from(hdr.read_u8()?);
        let rsv1 = hdr.read_array::<3>()?;
        let page_count = hdr.read_u32()?;
        let record_count = hdr.read_u64()?;
        let root_offset = hdr.read_u64()?;
        let root_len = hdr.read_u32()?;
        let rsv2 = hdr.read_array::<4>()?;
        let header_root_sha = Digest(hdr.read_array::<32>()?);

        if rsv1 != [0, 0, 0] || rsv2 != [0, 0, 0, 0] || depth == 0 || depth > MAX_QIDX_DEPTH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                format!("invalid .qidx header reserved bytes or depth {depth}"),
            ));
        }
        if header_root_sha != expected_root_sha256 {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QidxTree::from_bytes_verified",
                format!(".qidx header root {header_root_sha} != expected {expected_root_sha256}"),
            ));
        }

        let mut visited: BTreeMap<u64, u32> = BTreeMap::new();
        let mut records = Vec::new();
        let mut prev_key: Option<SegmentKey> = None;
        let _bounds = verify_page_recursive(
            raw,
            root_offset,
            root_len,
            (depth - 1) as u8,
            expected_root_sha256,
            shard_limits,
            &mut visited,
            &mut prev_key,
            &mut records,
        )?;

        if visited.len() as u64 != u64::from(page_count) || records.len() as u64 != record_count {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                "verified page_count or record_count disagrees with .qidx header",
            ));
        }
        // A2-L2: Reject overlapping .qidx pages and trailing unverified bytes outside [QIDX_HEADER_BYTES..raw.len()].
        let mut cursor_end = QIDX_HEADER_BYTES as u64;
        for (&off, &len) in &visited {
            if off != cursor_end {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::from_bytes_verified",
                    format!(
                        ".qidx page span gap or overlap at offset {off} (expected contiguous {cursor_end})"
                    ),
                ));
            }
            cursor_end = off.checked_add(u64::from(len)).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::from_bytes_verified",
                    ".qidx page span overflow",
                )
            })?;
        }
        if cursor_end != raw.len() as u64 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                format!(
                    ".qidx trailing unverified bytes: covered {cursor_end} != file len {}",
                    raw.len()
                ),
            ));
        }
        validate_shard_spans(&records)?;

        Ok(Self {
            raw_bytes: raw.to_vec(),
            depth,
            page_count,
            root_offset,
            root_len,
            root_sha256: expected_root_sha256,
            records,
        })
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.raw_bytes
    }

    #[must_use]
    pub const fn root_sha256(&self) -> Digest {
        self.root_sha256
    }

    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    #[must_use]
    pub const fn page_count(&self) -> u32 {
        self.page_count
    }

    #[must_use]
    pub fn records(&self) -> &[SegmentRecord] {
        &self.records
    }

    /// Exact B-Tree page lookup by `(param_key_id, variant_id, role, stage, part)`,
    /// authenticating every visited page SHA-256 along the root-to-leaf path.
    pub fn lookup(&self, key: &SegmentKey) -> CoreResult<Option<SegmentRecord>> {
        let mut cur_offset = self.root_offset;
        let mut cur_len = self.root_len;
        let mut cur_sha = self.root_sha256;
        let mut expected_level = (self.depth - 1) as u8;

        loop {
            let page_slice = slice_page_bounds(&self.raw_bytes, cur_offset, cur_len)?;
            if Digest::hash_raw(page_slice) != cur_sha {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "QidxTree::lookup",
                    "page SHA-256 mismatch during B-Tree traversal",
                ));
            }
            let mut cursor = ByteCursor::new(page_slice);
            let kind = cursor.read_u8()?;
            let level = cursor.read_u8()?;
            let count = cursor.read_u32()? as usize;
            if level != expected_level {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::lookup",
                    "corrupted page level during traversal",
                ));
            }
            if kind == PAGE_KIND_LEAF {
                let mut leaf_recs = Vec::with_capacity(count);
                for _ in 0..count {
                    leaf_recs.push(decode_record_from(&mut cursor)?);
                }
                return Ok(leaf_recs
                    .binary_search_by(|r| r.key().cmp(key))
                    .ok()
                    .map(|idx| leaf_recs.swap_remove(idx)));
            }
            if kind != PAGE_KIND_INTERNAL || expected_level == 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::lookup",
                    "invalid internal page kind during traversal",
                ));
            }
            let mut children = Vec::with_capacity(count);
            for _ in 0..count {
                children.push(ChildPointer::decode_from(&mut cursor)?);
            }
            let pos = children.partition_point(|c| c.max_key < *key);
            let Some(child) = children.get(pos) else {
                return Ok(None);
            };
            if *key < child.min_key {
                return Ok(None);
            }
            cur_offset = child.child_offset;
            cur_len = child.child_len;
            cur_sha = child.child_sha256;
            expected_level -= 1;
        }
    }

    pub fn lookup_parts(
        &self,
        param_key_id: &str,
        variant_id: Digest,
        role: SegmentRole,
        stage: u8,
        part: u32,
    ) -> CoreResult<Option<SegmentRecord>> {
        self.lookup(&SegmentKey::new(
            param_key_id,
            variant_id,
            role,
            stage,
            part,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_page_recursive(
    raw: &[u8],
    page_offset: u64,
    page_len: u32,
    expected_level: u8,
    expected_sha256: Digest,
    shard_limits: Option<&BTreeMap<u64, u64>>,
    visited_offsets: &mut BTreeMap<u64, u32>,
    prev_global_key: &mut Option<SegmentKey>,
    out_records: &mut Vec<SegmentRecord>,
) -> CoreResult<Option<(SegmentKey, SegmentKey)>> {
    if visited_offsets.insert(page_offset, page_len).is_some() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "QidxTree::from_bytes_verified",
            format!("cycle or duplicate page reference at offset {page_offset}"),
        ));
    }
    let page_slice = slice_page_bounds(raw, page_offset, page_len)?;
    let actual_sha = Digest::hash_raw(page_slice);
    if actual_sha != expected_sha256 {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "QidxTree::from_bytes_verified",
            format!("page at offset {page_offset} SHA-256 mismatch"),
        ));
    }

    let mut cursor = ByteCursor::new(page_slice);
    let kind = cursor.read_u8()?;
    let level = cursor.read_u8()?;
    let entry_count = cursor.read_u32()? as usize;
    if level != expected_level {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "QidxTree::from_bytes_verified",
            format!("page level {level} != expected {expected_level}"),
        ));
    }

    if expected_level == 0 {
        if kind != PAGE_KIND_LEAF {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                "level-0 page must be a leaf page",
            ));
        }
        let mut first_key: Option<SegmentKey> = None;
        let mut last_key: Option<SegmentKey> = None;
        for _ in 0..entry_count {
            let rec = decode_record_from(&mut cursor)?;
            rec.validate(shard_limits)?;
            let k = rec.key();
            if let Some(ref prev) = *prev_global_key
                && *prev >= k
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::from_bytes_verified",
                    format!("unsorted or duplicate segment key `{}`", rec.param_key_id),
                ));
            }
            if first_key.is_none() {
                first_key = Some(k.clone());
            }
            last_key = Some(k.clone());
            *prev_global_key = Some(k);
            out_records.push(rec);
        }
        cursor.finish_exact()?;
        return Ok(first_key.zip(last_key));
    }

    if kind != PAGE_KIND_INTERNAL || entry_count == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "QidxTree::from_bytes_verified",
            "internal page must have kind=INTERNAL and entry_count >= 1",
        ));
    }
    let mut children = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        children.push(ChildPointer::decode_from(&mut cursor)?);
    }
    cursor.finish_exact()?;

    let mut prev_child_max: Option<&SegmentKey> = None;
    for child in &children {
        if child.min_key > child.max_key {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                "internal child pointer has min_key > max_key",
            ));
        }
        if let Some(prev_max) = prev_child_max
            && *prev_max >= child.min_key
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                "internal child key ranges are unsorted or overlapping",
            ));
        }
        let bounds = verify_page_recursive(
            raw,
            child.child_offset,
            child.child_len,
            expected_level - 1,
            child.child_sha256,
            shard_limits,
            visited_offsets,
            prev_global_key,
            out_records,
        )?;
        let Some((actual_min, actual_max)) = bounds else {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                "internal page points to empty child leaf",
            ));
        };
        if actual_min != child.min_key || actual_max != child.max_key {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::from_bytes_verified",
                "child page key bounds do not match parent separator bounds",
            ));
        }
        prev_child_max = Some(&child.max_key);
    }
    Ok(Some((
        children[0].min_key.clone(),
        children[children.len() - 1].max_key.clone(),
    )))
}
