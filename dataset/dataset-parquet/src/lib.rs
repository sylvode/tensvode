//! `tensvode-dataset-parquet` — Columnar row-group binary corpus store (`TVPARQ01` & `TVCORP01`)
//! supporting metadata min/max timestamp predicate pushdown and zero-payload column projection.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_dataset_core::{DatasetSplit, SecurityTrainingSample};

pub const COLUMNAR_PARQ_MAGIC: &[u8; 8] = b"TVPARQ01";

/// Legacy row-wise binary corpus format preserved for compatibility.
#[must_use]
pub fn encode_binary_corpus(samples: &[SecurityTrainingSample]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"TVCORP01");
    out.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.sample_id.to_le_bytes());
        out.extend_from_slice(&s.timestamp_epoch_sec.to_le_bytes());
        out.extend_from_slice(&(s.class_label as u32).to_le_bytes());
        out.extend_from_slice(&(s.raw_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&s.raw_bytes);
    }
    out
}

pub fn decode_binary_corpus(
    raw: &[u8],
    split: DatasetSplit,
) -> CoreResult<Vec<SecurityTrainingSample>> {
    if raw.len() < 12 || &raw[..8] != b"TVCORP01" {
        return Err(CoreError::ArtifactCorrupted("invalid TVCORP01 header"));
    }
    let count = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let mut pos = 12_usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 24 > raw.len() {
            return Err(CoreError::ArtifactCorrupted(
                "truncated binary corpus record",
            ));
        }
        let sample_id = u64::from_le_bytes([
            raw[pos],
            raw[pos + 1],
            raw[pos + 2],
            raw[pos + 3],
            raw[pos + 4],
            raw[pos + 5],
            raw[pos + 6],
            raw[pos + 7],
        ]);
        let ts = u64::from_le_bytes([
            raw[pos + 8],
            raw[pos + 9],
            raw[pos + 10],
            raw[pos + 11],
            raw[pos + 12],
            raw[pos + 13],
            raw[pos + 14],
            raw[pos + 15],
        ]);
        let lbl = u32::from_le_bytes([raw[pos + 16], raw[pos + 17], raw[pos + 18], raw[pos + 19]])
            as usize;
        let blen = u32::from_le_bytes([raw[pos + 20], raw[pos + 21], raw[pos + 22], raw[pos + 23]])
            as usize;
        pos += 24;
        if pos + blen > raw.len() {
            return Err(CoreError::ArtifactCorrupted(
                "truncated binary corpus payload",
            ));
        }
        out.push(SecurityTrainingSample {
            sample_id,
            event_group_id: format!("grp-{sample_id}"),
            timestamp_epoch_sec: ts,
            split,
            raw_bytes: raw[pos..pos + blen].to_vec(),
            class_label: lbl,
            positive_pair_bytes: None,
        });
        pos += blen;
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowGroupStats {
    pub num_rows: usize,
    pub min_timestamp_sec: u64,
    pub max_timestamp_sec: u64,
    pub min_label: u32,
    pub max_label: u32,
}

/// Columnar binary table storing separate contiguous columns (`sample_ids`, `timestamps`, `labels`,
/// offset-indexed `event_groups`, offset-indexed `payloads`) plus header statistics & FNV-1a footer!
pub fn encode_columnar_table(samples: &[SecurityTrainingSample]) -> Vec<u8> {
    let n = samples.len();
    let min_ts = samples
        .iter()
        .map(|s| s.timestamp_epoch_sec)
        .min()
        .unwrap_or(0);
    let max_ts = samples
        .iter()
        .map(|s| s.timestamp_epoch_sec)
        .max()
        .unwrap_or(0);
    let min_lbl = samples
        .iter()
        .map(|s| s.class_label as u32)
        .min()
        .unwrap_or(0);
    let max_lbl = samples
        .iter()
        .map(|s| s.class_label as u32)
        .max()
        .unwrap_or(0);

    let mut buf = Vec::new();
    buf.extend_from_slice(COLUMNAR_PARQ_MAGIC);
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    buf.extend_from_slice(&min_ts.to_le_bytes());
    buf.extend_from_slice(&max_ts.to_le_bytes());
    buf.extend_from_slice(&min_lbl.to_le_bytes());
    buf.extend_from_slice(&max_lbl.to_le_bytes());

    // Column 1: sample_id (`n * 8` bytes)
    for s in samples {
        buf.extend_from_slice(&s.sample_id.to_le_bytes());
    }
    // Column 2: timestamp_epoch_sec (`n * 8` bytes)
    for s in samples {
        buf.extend_from_slice(&s.timestamp_epoch_sec.to_le_bytes());
    }
    // Column 3: class_label (`n * 4` bytes)
    for s in samples {
        buf.extend_from_slice(&(s.class_label as u32).to_le_bytes());
    }
    // Column 4: event_group_id offsets (`(n + 1) * 4` bytes) + UTF-8 data blob
    let mut grp_blob = Vec::new();
    buf.extend_from_slice(&0_u32.to_le_bytes());
    for s in samples {
        grp_blob.extend_from_slice(s.event_group_id.as_bytes());
        buf.extend_from_slice(&(grp_blob.len() as u32).to_le_bytes());
    }
    buf.extend_from_slice(&grp_blob);

    // Column 5: payload offsets (`(n + 1) * 4` bytes) + raw payload blob
    let mut pay_blob = Vec::new();
    buf.extend_from_slice(&0_u32.to_le_bytes());
    for s in samples {
        pay_blob.extend_from_slice(&s.raw_bytes);
        buf.extend_from_slice(&(pay_blob.len() as u32).to_le_bytes());
    }
    buf.extend_from_slice(&pay_blob);

    let checksum = fnv1a64(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf
}

/// Scans header statistics in $O(1)$ without touching any column buffers!
pub fn scan_columnar_stats(raw: &[u8]) -> CoreResult<RowGroupStats> {
    if raw.len() < 44 || &raw[..8] != COLUMNAR_PARQ_MAGIC {
        return Err(CoreError::ArtifactCorrupted("invalid TVPARQ01 header"));
    }
    let num_rows = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let min_timestamp_sec = u64::from_le_bytes([
        raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19],
    ]);
    let max_timestamp_sec = u64::from_le_bytes([
        raw[20], raw[21], raw[22], raw[23], raw[24], raw[25], raw[26], raw[27],
    ]);
    let min_label = u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]);
    let max_label = u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]);
    Ok(RowGroupStats {
        num_rows,
        min_timestamp_sec,
        max_timestamp_sec,
        min_label,
        max_label,
    })
}

/// Column projection fast-path: reads `(sample_id, timestamp, class_label)` columns in $O(N)$
/// while completely skipping string/payload decoding!
pub fn project_metadata_columns(raw: &[u8]) -> CoreResult<Vec<(u64, u64, usize)>> {
    let stats = scan_columnar_stats(raw)?;
    verify_footer(raw)?;
    let n = stats.num_rows;
    let meta_bytes = 36_usize
        .checked_add(
            n.checked_mul(20)
                .ok_or(CoreError::ArtifactCorrupted("overflow"))?,
        )
        .ok_or(CoreError::ArtifactCorrupted("overflow"))?;
    if meta_bytes + 8 > raw.len() {
        return Err(CoreError::ArtifactCorrupted("truncated metadata columns"));
    }
    let id_base = 36_usize;
    let ts_base = id_base + n * 8;
    let lbl_base = ts_base + n * 8;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let id = read_u64_at(raw, id_base + i * 8);
        let ts = read_u64_at(raw, ts_base + i * 8);
        let lbl = read_u32_at(raw, lbl_base + i * 4) as usize;
        out.push((id, ts, lbl));
    }
    Ok(out)
}

/// Full columnar decode with timestamp predicate pushdown (`[ts_min, ts_max]` inclusive).
pub fn decode_columnar_filtered(
    raw: &[u8],
    split: DatasetSplit,
    ts_min: u64,
    ts_max: u64,
) -> CoreResult<Vec<SecurityTrainingSample>> {
    let stats = scan_columnar_stats(raw)?;
    verify_footer(raw)?;
    if stats.num_rows == 0 || stats.max_timestamp_sec < ts_min || stats.min_timestamp_sec > ts_max {
        return Ok(Vec::new());
    }
    let n = stats.num_rows;
    let payload_end = raw.len() - 8;
    let id_base = 36_usize;
    let ts_base = id_base + n * 8;
    let lbl_base = ts_base + n * 8;
    let grp_off_base = lbl_base + n * 4;
    let grp_data_base = grp_off_base + (n + 1) * 4;
    if grp_data_base > payload_end {
        return Err(CoreError::ArtifactCorrupted("truncated group offsets"));
    }
    let grp_total = read_u32_at(raw, grp_off_base + n * 4) as usize;
    let pay_off_base = grp_data_base + grp_total;
    let pay_data_base = pay_off_base + (n + 1) * 4;
    if pay_data_base > payload_end {
        return Err(CoreError::ArtifactCorrupted("truncated payload offsets"));
    }
    let pay_total = read_u32_at(raw, pay_off_base + n * 4) as usize;
    if pay_data_base + pay_total != payload_end {
        return Err(CoreError::ArtifactCorrupted(
            "columnar payload size mismatch",
        ));
    }

    let mut out = Vec::new();
    for i in 0..n {
        let ts = read_u64_at(raw, ts_base + i * 8);
        if ts < ts_min || ts > ts_max {
            continue;
        }
        let id = read_u64_at(raw, id_base + i * 8);
        let lbl = read_u32_at(raw, lbl_base + i * 4) as usize;
        let g0 = read_u32_at(raw, grp_off_base + i * 4) as usize;
        let g1 = read_u32_at(raw, grp_off_base + (i + 1) * 4) as usize;
        let p0 = read_u32_at(raw, pay_off_base + i * 4) as usize;
        let p1 = read_u32_at(raw, pay_off_base + (i + 1) * 4) as usize;
        let grp_str = std::str::from_utf8(&raw[grp_data_base + g0..grp_data_base + g1])
            .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in event_group column"))?
            .to_string();
        out.push(SecurityTrainingSample {
            sample_id: id,
            event_group_id: grp_str,
            timestamp_epoch_sec: ts,
            split,
            raw_bytes: raw[pay_data_base + p0..pay_data_base + p1].to_vec(),
            class_label: lbl,
            positive_pair_bytes: None,
        });
    }
    Ok(out)
}

fn verify_footer(raw: &[u8]) -> CoreResult<()> {
    if raw.len() < 44 {
        return Err(CoreError::ArtifactCorrupted("truncated TVPARQ01 stream"));
    }
    let end = raw.len() - 8;
    if fnv1a64(&raw[..end]) != read_u64_at(raw, end) {
        return Err(CoreError::ArtifactCorrupted("TVPARQ01 checksum mismatch"));
    }
    Ok(())
}

fn read_u64_at(raw: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        raw[off],
        raw[off + 1],
        raw[off + 2],
        raw[off + 3],
        raw[off + 4],
        raw[off + 5],
        raw[off + 6],
        raw[off + 7],
    ])
}

fn read_u32_at(raw: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn columnar_table_supports_stats_pushdown_and_zero_payload_metadata_projection() {
        let rows = vec![
            SecurityTrainingSample {
                sample_id: 1,
                event_group_id: "host-a".to_string(),
                timestamp_epoch_sec: 1000,
                split: DatasetSplit::Train,
                raw_bytes: b"sshd ok".to_vec(),
                class_label: 0,
                positive_pair_bytes: None,
            },
            SecurityTrainingSample {
                sample_id: 2,
                event_group_id: "host-b".to_string(),
                timestamp_epoch_sec: 2000,
                split: DatasetSplit::Train,
                raw_bytes: b"sqli alert".to_vec(),
                class_label: 2,
                positive_pair_bytes: None,
            },
        ];
        let bin = encode_columnar_table(&rows);
        let stats = scan_columnar_stats(&bin).unwrap();
        assert_eq!(stats.min_timestamp_sec, 1000);
        assert_eq!(stats.max_timestamp_sec, 2000);

        let proj = project_metadata_columns(&bin).unwrap();
        assert_eq!(proj, vec![(1, 1000, 0), (2, 2000, 2)]);

        // Out-of-range predicate returns empty immediately via RowGroupStats!
        let empty = decode_columnar_filtered(&bin, DatasetSplit::Train, 3000, 4000).unwrap();
        assert!(empty.is_empty());

        let filtered = decode_columnar_filtered(&bin, DatasetSplit::Train, 1500, 2500).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].event_group_id, "host-b");
    }
}
