//! Binary page and cursor codec for bounded `.qidx` B-Tree indexes (§7.1).

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{Digest, checked_span_end};

use crate::manifest::SegmentRole;
use crate::qidx::{MAX_QIDX_PAGE_BYTES, QIDX_MAGIC, SegmentKey, SegmentRecord};

pub(crate) const QIDX_HEADER_BYTES: usize = 72;
pub(crate) const PAGE_KIND_LEAF: u8 = 0x01;
pub(crate) const PAGE_KIND_INTERNAL: u8 = 0x02;
pub(crate) const PAGE_HEADER_BYTES: usize = 6;

#[derive(Clone, Debug)]
pub(crate) struct ChildPointer {
    pub(crate) min_key: SegmentKey,
    pub(crate) max_key: SegmentKey,
    pub(crate) child_offset: u64,
    pub(crate) child_len: u32,
    pub(crate) child_sha256: Digest,
}

impl ChildPointer {
    pub(crate) fn encoded_len(&self) -> usize {
        key_encoded_len(&self.min_key) + key_encoded_len(&self.max_key) + 8 + 4 + 32
    }

    pub(crate) fn encode_into(&self, buf: &mut Vec<u8>) -> CoreResult<()> {
        encode_key_into(&self.min_key, buf)?;
        encode_key_into(&self.max_key, buf)?;
        buf.extend_from_slice(&self.child_offset.to_le_bytes());
        buf.extend_from_slice(&self.child_len.to_le_bytes());
        buf.extend_from_slice(self.child_sha256.as_bytes());
        Ok(())
    }

    pub(crate) fn decode_from(cursor: &mut ByteCursor<'_>) -> CoreResult<Self> {
        let min_key = decode_key_from(cursor)?;
        let max_key = decode_key_from(cursor)?;
        let child_offset = cursor.read_u64()?;
        let child_len = cursor.read_u32()?;
        let child_sha256 = Digest(cursor.read_array::<32>()?);
        Ok(Self {
            min_key,
            max_key,
            child_offset,
            child_len,
            child_sha256,
        })
    }
}

pub(crate) fn key_encoded_len(key: &SegmentKey) -> usize {
    4 + key.param_key_id.len() + 32 + 1 + 1 + 4
}

pub(crate) fn record_encoded_len(rec: &SegmentRecord) -> usize {
    4 + rec.param_key_id.len() + 32 + 1 + 1 + 4 + 8 + 8 + 8 + 8 + 32
}

pub(crate) fn encode_key_into(key: &SegmentKey, buf: &mut Vec<u8>) -> CoreResult<()> {
    let len_u32 = u32::try_from(key.param_key_id.len()).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qidx_codec::encode_key_into",
            "param_key_id length exceeds u32",
        )
    })?;
    buf.extend_from_slice(&len_u32.to_le_bytes());
    buf.extend_from_slice(key.param_key_id.as_bytes());
    buf.extend_from_slice(key.variant_id.as_bytes());
    buf.push(key.role.canonical_tag());
    buf.push(key.stage);
    buf.extend_from_slice(&key.part.to_le_bytes());
    Ok(())
}

pub(crate) fn decode_key_from(cursor: &mut ByteCursor<'_>) -> CoreResult<SegmentKey> {
    let len = cursor.read_u32()? as usize;
    let id_bytes = cursor.read_slice(len)?;
    let param_key_id = std::str::from_utf8(id_bytes)
        .map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "qidx_codec::decode_key_from",
                "non-UTF8 param_key_id in .qidx page",
            )
        })?
        .to_owned();
    let variant_id = Digest(cursor.read_array::<32>()?);
    let role = SegmentRole::from_tag(cursor.read_u8()?)?;
    let stage = cursor.read_u8()?;
    let part = cursor.read_u32()?;
    let key = SegmentKey {
        param_key_id,
        variant_id,
        role,
        stage,
        part,
    };
    key.validate()?;
    Ok(key)
}

pub(crate) fn encode_record_into(rec: &SegmentRecord, buf: &mut Vec<u8>) -> CoreResult<()> {
    encode_key_into(&rec.key(), buf)?;
    buf.extend_from_slice(&rec.shard_id.to_le_bytes());
    buf.extend_from_slice(&rec.offset_bytes.to_le_bytes());
    buf.extend_from_slice(&rec.payload_bytes.to_le_bytes());
    buf.extend_from_slice(&rec.aligned_bytes.to_le_bytes());
    buf.extend_from_slice(rec.content_sha256.as_bytes());
    Ok(())
}

pub(crate) fn decode_record_from(cursor: &mut ByteCursor<'_>) -> CoreResult<SegmentRecord> {
    let key = decode_key_from(cursor)?;
    let shard_id = cursor.read_u64()?;
    let offset_bytes = cursor.read_u64()?;
    let payload_bytes = cursor.read_u64()?;
    let aligned_bytes = cursor.read_u64()?;
    let content_sha256 = Digest(cursor.read_array::<32>()?);
    Ok(SegmentRecord {
        param_key_id: key.param_key_id,
        variant_id: key.variant_id,
        role: key.role,
        stage: key.stage,
        part: key.part,
        shard_id,
        offset_bytes,
        payload_bytes,
        aligned_bytes,
        content_sha256,
    })
}

pub(crate) fn encode_leaf_page(records: &[SegmentRecord]) -> CoreResult<Vec<u8>> {
    let mut page = Vec::with_capacity(PAGE_HEADER_BYTES + records.len() * 128);
    page.push(PAGE_KIND_LEAF);
    page.push(0_u8);
    let count = u32::try_from(records.len()).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_leaf_page",
            "leaf entry count exceeds u32",
        )
    })?;
    page.extend_from_slice(&count.to_le_bytes());
    for rec in records {
        encode_record_into(rec, &mut page)?;
    }
    Ok(page)
}

pub(crate) fn encode_internal_page(level: u8, children: &[ChildPointer]) -> CoreResult<Vec<u8>> {
    let mut page = Vec::with_capacity(PAGE_HEADER_BYTES + children.len() * 128);
    page.push(PAGE_KIND_INTERNAL);
    page.push(level);
    let count = u32::try_from(children.len()).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_internal_page",
            "internal entry count exceeds u32",
        )
    })?;
    page.extend_from_slice(&count.to_le_bytes());
    for child in children {
        child.encode_into(&mut page)?;
    }
    Ok(page)
}

pub(crate) fn write_qidx_header(
    buf: &mut [u8],
    depth: u8,
    page_count: u32,
    record_count: u64,
    root_offset: u64,
    root_len: u32,
    root_sha256: Digest,
) {
    buf[0..8].copy_from_slice(QIDX_MAGIC);
    buf[8] = depth;
    buf[9..12].copy_from_slice(&[0, 0, 0]);
    buf[12..16].copy_from_slice(&page_count.to_le_bytes());
    buf[16..24].copy_from_slice(&record_count.to_le_bytes());
    buf[24..32].copy_from_slice(&root_offset.to_le_bytes());
    buf[32..36].copy_from_slice(&root_len.to_le_bytes());
    buf[36..40].copy_from_slice(&[0, 0, 0, 0]);
    buf[40..72].copy_from_slice(root_sha256.as_bytes());
}

pub(crate) fn slice_page_bounds(raw: &[u8], offset: u64, len: u32) -> CoreResult<&[u8]> {
    let len_usize = len as usize;
    if !(PAGE_HEADER_BYTES..=MAX_QIDX_PAGE_BYTES).contains(&len_usize) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "slice_page_bounds",
            format!("page size {len_usize} outside {PAGE_HEADER_BYTES}..={MAX_QIDX_PAGE_BYTES}"),
        ));
    }
    if offset < QIDX_HEADER_BYTES as u64 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "slice_page_bounds",
            format!("page offset {offset} overlaps .qidx header"),
        ));
    }
    let end = checked_span_end(offset, u64::from(len), raw.len() as u64)?;
    let start_usize = usize::try_from(offset).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "slice_page_bounds",
            "page offset exceeds usize",
        )
    })?;
    let end_usize = usize::try_from(end).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "slice_page_bounds",
            "page end exceeds usize",
        )
    })?;
    Ok(&raw[start_usize..end_usize])
}

pub(crate) struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn read_slice(&mut self, len: usize) -> CoreResult<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ByteCursor::read_slice",
                "cursor offset overflow",
            )
        })?;
        if end > self.data.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ByteCursor::read_slice",
                "unexpected EOF while decoding .qidx page",
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_array<const N: usize>(&mut self) -> CoreResult<[u8; N]> {
        let slice = self.read_slice(N)?;
        let mut arr = [0_u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    pub(crate) fn read_u8(&mut self) -> CoreResult<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    pub(crate) fn read_u32(&mut self) -> CoreResult<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    pub(crate) fn read_u64(&mut self) -> CoreResult<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    pub(crate) fn finish_exact(&self) -> CoreResult<()> {
        if self.pos != self.data.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ByteCursor::finish_exact",
                format!(
                    "trailing {} unparsed bytes inside .qidx page",
                    self.data.len() - self.pos
                ),
            ));
        }
        Ok(())
    }
}

pub(crate) fn pack_leaf_pages(
    records: &[SegmentRecord],
    max_page_bytes: usize,
    buf: &mut Vec<u8>,
    page_count: &mut u32,
) -> CoreResult<Vec<ChildPointer>> {
    let mut leaves = Vec::new();
    let mut start = 0_usize;
    while start < records.len() {
        let mut page_size = PAGE_HEADER_BYTES;
        let mut end = start;
        while end < records.len() {
            let rec_len = record_encoded_len(&records[end]);
            if PAGE_HEADER_BYTES + rec_len > max_page_bytes {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::build",
                    format!("single SegmentRecord ({rec_len} B) exceeds page cap {max_page_bytes}"),
                ));
            }
            if end > start && page_size + rec_len > max_page_bytes {
                break;
            }
            page_size += rec_len;
            end += 1;
        }
        let slice = &records[start..end];
        let page_bytes = encode_leaf_page(slice)?;
        let offset = buf.len() as u64;
        let len = u32::try_from(page_bytes.len()).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::build",
                "page len > u32",
            )
        })?;
        let sha = Digest::hash_raw(&page_bytes);
        buf.extend_from_slice(&page_bytes);
        *page_count = page_count.checked_add(1).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::build",
                "page_count overflow",
            )
        })?;
        leaves.push(ChildPointer {
            min_key: slice[0].key(),
            max_key: slice[slice.len() - 1].key(),
            child_offset: offset,
            child_len: len,
            child_sha256: sha,
        });
        start = end;
    }
    Ok(leaves)
}

pub(crate) fn pack_internal_level(
    level: u8,
    children: &[ChildPointer],
    max_page_bytes: usize,
    buf: &mut Vec<u8>,
    page_count: &mut u32,
) -> CoreResult<Vec<ChildPointer>> {
    let mut next_level = Vec::new();
    let mut idx = 0_usize;
    while idx < children.len() {
        let mut page_size = PAGE_HEADER_BYTES;
        let mut end = idx;
        while end < children.len() {
            let ptr_len = children[end].encoded_len();
            if PAGE_HEADER_BYTES + ptr_len > max_page_bytes {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QidxTree::build",
                    format!("single child pointer ({ptr_len} B) exceeds page cap {max_page_bytes}"),
                ));
            }
            if end > idx && page_size + ptr_len > max_page_bytes {
                break;
            }
            page_size += ptr_len;
            end += 1;
        }
        if end - idx == 1 && children.len() > 1 && idx == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::build",
                "page cap too small to fit at least 2 child pointers per internal page",
            ));
        }
        let slice = &children[idx..end];
        let page_bytes = encode_internal_page(level, slice)?;
        let offset = buf.len() as u64;
        let len = u32::try_from(page_bytes.len()).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::build",
                "page len > u32",
            )
        })?;
        let sha = Digest::hash_raw(&page_bytes);
        buf.extend_from_slice(&page_bytes);
        *page_count = page_count.checked_add(1).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QidxTree::build",
                "page_count overflow",
            )
        })?;
        next_level.push(ChildPointer {
            min_key: slice[0].min_key.clone(),
            max_key: slice[slice.len() - 1].max_key.clone(),
            child_offset: offset,
            child_len: len,
            child_sha256: sha,
        });
        idx = end;
    }
    Ok(next_level)
}

pub(crate) fn validate_shard_spans(records: &[SegmentRecord]) -> CoreResult<()> {
    let mut by_shard: BTreeMap<u64, Vec<&SegmentRecord>> = BTreeMap::new();
    for rec in records {
        by_shard.entry(rec.shard_id).or_default().push(rec);
    }
    for (shard_id, mut list) in by_shard {
        list.sort_by_key(|r| (r.offset_bytes, r.aligned_bytes));
        for pair in list.windows(2) {
            let prev = pair[0];
            let cur = pair[1];
            let prev_end = prev
                .offset_bytes
                .checked_add(prev.aligned_bytes)
                .ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "validate_shard_spans",
                        "segment span end overflow",
                    )
                })?;
            if cur.offset_bytes < prev_end {
                let exact_dedup = cur.offset_bytes == prev.offset_bytes
                    && cur.aligned_bytes == prev.aligned_bytes
                    && cur.payload_bytes == prev.payload_bytes
                    && cur.content_sha256 == prev.content_sha256
                    && cur.content_sha256 != Digest::zero();
                if !exact_dedup {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "validate_shard_spans",
                        format!(
                            "illegal overlapping spans on shard {shard_id}: [{}..{prev_end}) vs [{}..+{})",
                            prev.offset_bytes, cur.offset_bytes, cur.aligned_bytes
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}
