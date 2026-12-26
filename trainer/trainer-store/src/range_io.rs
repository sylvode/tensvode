//! Bounded positional weight range I/O (`D11`, `§7.2`, `§11`):
//! `WeightRangeReader` trait and `SafeTensorsRangeReader` wrapping
//! [`StreamingSafeTensorsHeader::parse_header_streaming`] + [`StreamingSafeTensorsHeader::read_tensor_slice`]
//! with a strictly bounded open file-handle pool, zero whole-file allocation, and streaming
//! SHA-256 / file-size drift verification (`verify_source_unchanged`).

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use sha2::{Digest, Sha256};
use tensvode_core_dtype::{
    DType, decode_bf16_le_bytes_to_f32, decode_f16_le_bytes_to_f32, fp8_e4m3_to_f32,
    fp8_e5m2_to_f32, ue8m0_to_f32,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_loader_safetensors::StreamingSafeTensorsHeader;

const STREAM_HASH_CHUNK_BYTES: usize = 64 * 1024;

/// Narrow read-only range I/O trait injected into `VersionedHostStore` and `trainer-stream`
/// (`§11`: decouples training store from inference engines and whole-file loaders).
pub trait WeightRangeReader: Send + Sync {
    fn shard_header(&self, shard_rel_path: &str) -> CoreResult<StreamingSafeTensorsHeader>;

    fn read_tensor_bytes(
        &self,
        shard_rel_path: &str,
        tensor_name: &str,
        rel_byte_offset: u64,
        byte_len: usize,
    ) -> CoreResult<Vec<u8>>;

    fn read_tensor_f32(
        &self,
        shard_rel_path: &str,
        tensor_name: &str,
        elem_offset: u64,
        elem_count: usize,
    ) -> CoreResult<Vec<f32>>;

    /// Verifies that no underlying source shard file changed length, header, or content SHA-256
    /// since opening (`D11`, `S02`).
    fn verify_source_unchanged(&self) -> CoreResult<()>;
}

/// Sealed source shard identity captured at open time without loading the file into RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceShardRecord {
    pub shard_rel_path: String,
    pub abs_path: PathBuf,
    pub expected_file_len: u64,
    pub expected_header_sha256: String,
    pub expected_file_sha256: String,
    pub header: StreamingSafeTensorsHeader,
}

#[derive(Debug)]
struct BoundedFilePool {
    max_open_files: usize,
    lru_order: VecDeque<String>,
    handles: BTreeMap<String, File>,
}

impl BoundedFilePool {
    fn new(max_open_files: usize) -> Self {
        Self {
            max_open_files,
            lru_order: VecDeque::with_capacity(max_open_files),
            handles: BTreeMap::new(),
        }
    }

    fn touch_lru(&mut self, key: &str) {
        self.lru_order.retain(|k| k != key);
        self.lru_order.push_back(key.to_string());
    }

    fn acquire_mut<'a>(&'a mut self, key: &str, abs_path: &Path) -> CoreResult<&'a mut File> {
        if !self.handles.contains_key(key) {
            while self.handles.len() >= self.max_open_files {
                if let Some(evict_key) = self.lru_order.pop_front() {
                    self.handles.remove(&evict_key);
                } else {
                    break;
                }
            }
            let file = File::open(abs_path)
                .map_err(|e| CoreError::IoError(format!("failed opening shard `{key}`: {e}")))?;
            self.handles.insert(key.to_string(), file);
        }
        self.touch_lru(key);
        self.handles
            .get_mut(key)
            .ok_or(CoreError::HandlePoisoned("bounded file pool lookup failed"))
    }
}

/// Bounded-FD positional SafeTensors shard range reader (`D11`).
///
/// Never calls `mmap` or `fs::read` on full shard files; reads ONLY the 8-byte header prefix +
/// JSON header during `open`, streams 64 KiB chunks for SHA-256 sealing, and performs exact
/// `Seek + read_exact` slice reads bounded by `max_open_files`.
#[derive(Debug)]
pub struct SafeTensorsRangeReader {
    root_dir: PathBuf,
    shards: BTreeMap<String, SourceShardRecord>,
    pool: Mutex<BoundedFilePool>,
}

fn validate_safe_rel_path(rel: &str) -> CoreResult<()> {
    if rel.trim().is_empty() {
        return Err(CoreError::Config("shard relative path cannot be empty"));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(CoreError::Config(
            "shard path must be relative to model root",
        ));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(CoreError::Config(
                    "parent traversal or non-normal component forbidden in shard path",
                ));
            }
        }
    }
    Ok(())
}

fn compute_streaming_file_and_header_sha256(
    file: &mut File,
    expected_len: u64,
    header_total_bytes: u64,
) -> CoreResult<(String, String)> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| CoreError::IoError(format!("failed seeking shard start: {e}")))?;
    let mut full_hasher = Sha256::new();
    let mut hdr_hasher = Sha256::new();
    let mut buf = vec![0_u8; STREAM_HASH_CHUNK_BYTES];
    let mut total_read = 0_u64;

    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| CoreError::IoError(format!("failed streaming shard hash: {e}")))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        full_hasher.update(chunk);
        if total_read < header_total_bytes {
            let rem_hdr = usize::try_from(header_total_bytes - total_read).unwrap_or(0);
            let hdr_take = rem_hdr.min(n);
            hdr_hasher.update(&chunk[..hdr_take]);
        }
        total_read = total_read
            .checked_add(n as u64)
            .ok_or(CoreError::ArtifactCorrupted(
                "shard byte count u64 overflow",
            ))?;
    }

    if total_read != expected_len {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "SafeTensorsRangeReader",
            format!(
                "short read or concurrent size change: expected {expected_len}, read {total_read}"
            ),
        ));
    }

    let hdr_hex: String = hdr_hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let full_hex: String = full_hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok((hdr_hex, full_hex))
}

pub fn decode_wire_bytes_to_f32_checked(dtype: DType, bytes: &[u8]) -> CoreResult<Vec<f32>> {
    let elem_bytes = dtype.element_bytes();
    if bytes.len() % elem_bytes != 0 {
        return Err(CoreError::InvalidLayout(
            "raw tensor slice byte length is not a multiple of dtype element_bytes",
        ));
    }
    let values: Vec<f32> = match dtype {
        DType::FP32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        DType::FP16 => decode_f16_le_bytes_to_f32(bytes)
            .ok_or(CoreError::ArtifactCorrupted("invalid FP16 byte length"))?,
        DType::BF16 => decode_bf16_le_bytes_to_f32(bytes)
            .ok_or(CoreError::ArtifactCorrupted("invalid BF16 byte length"))?,
        DType::FP8E4M3 => bytes.iter().copied().map(fp8_e4m3_to_f32).collect(),
        DType::FP8E5M2 => bytes.iter().copied().map(fp8_e5m2_to_f32).collect(),
        DType::FP8E8M0 => bytes.iter().copied().map(ue8m0_to_f32).collect(),
        DType::INT8 => bytes.iter().map(|&b| f32::from(b as i8)).collect(),
        DType::INT32 => bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
            .collect(),
    };
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite decoded weight value in range reader",
        ));
    }
    Ok(values)
}

impl SafeTensorsRangeReader {
    pub fn open(
        root_dir: impl Into<PathBuf>,
        shard_rel_paths: &[String],
        max_open_files: usize,
    ) -> CoreResult<Self> {
        if max_open_files == 0 {
            return Err(CoreError::Config(
                "SafeTensorsRangeReader max_open_files must be >= 1",
            ));
        }
        if shard_rel_paths.is_empty() {
            return Err(CoreError::Config(
                "SafeTensorsRangeReader requires at least one shard path",
            ));
        }
        let root = root_dir.into();
        let mut pool = BoundedFilePool::new(max_open_files);
        let mut shards = BTreeMap::new();

        for rel in shard_rel_paths {
            validate_safe_rel_path(rel)?;
            if shards.contains_key(rel) {
                return Err(CoreError::Config(
                    "duplicate shard path in SafeTensorsRangeReader::open",
                ));
            }
            let abs = root.join(rel);
            let meta = fs::metadata(&abs)
                .map_err(|e| CoreError::IoError(format!("failed stat on shard `{rel}`: {e}")))?;
            if !meta.is_file() {
                return Err(CoreError::Config(
                    "SafeTensors shard path is not a regular file",
                ));
            }
            let file_len = meta.len();
            let file = pool.acquire_mut(rel, &abs)?;
            file.seek(SeekFrom::Start(0))
                .map_err(|e| CoreError::IoError(format!("failed seeking shard `{rel}`: {e}")))?;
            let header = StreamingSafeTensorsHeader::parse_header_streaming(file, file_len)?;
            let (hdr_sha256, full_sha256) = compute_streaming_file_and_header_sha256(
                file,
                file_len,
                header.data_section_offset,
            )?;

            shards.insert(
                rel.clone(),
                SourceShardRecord {
                    shard_rel_path: rel.clone(),
                    abs_path: abs,
                    expected_file_len: file_len,
                    expected_header_sha256: hdr_sha256,
                    expected_file_sha256: full_sha256,
                    header,
                },
            );
        }

        Ok(Self {
            root_dir: root,
            shards,
            pool: Mutex::new(pool),
        })
    }

    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn open_handle_count(&self) -> CoreResult<usize> {
        let guard = self
            .pool
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("SafeTensorsRangeReader mutex poisoned"))?;
        Ok(guard.handles.len())
    }

    #[must_use]
    pub fn shard_record(&self, shard_rel_path: &str) -> Option<&SourceShardRecord> {
        self.shards.get(shard_rel_path)
    }
}

impl WeightRangeReader for SafeTensorsRangeReader {
    fn shard_header(&self, shard_rel_path: &str) -> CoreResult<StreamingSafeTensorsHeader> {
        self.shards
            .get(shard_rel_path)
            .map(|r| r.header.clone())
            .ok_or(CoreError::ArtifactCorrupted(
                "requested shard not registered in SafeTensorsRangeReader",
            ))
    }

    fn read_tensor_bytes(
        &self,
        shard_rel_path: &str,
        tensor_name: &str,
        rel_byte_offset: u64,
        byte_len: usize,
    ) -> CoreResult<Vec<u8>> {
        let rec = self
            .shards
            .get(shard_rel_path)
            .ok_or(CoreError::ArtifactCorrupted(
                "requested shard not registered in SafeTensorsRangeReader",
            ))?;
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("SafeTensorsRangeReader mutex poisoned"))?;
        let file = pool.acquire_mut(shard_rel_path, &rec.abs_path)?;
        let cur_len = file
            .metadata()
            .map_err(|e| CoreError::IoError(format!("failed stat on open shard: {e}")))?
            .len();
        if cur_len != rec.expected_file_len {
            return Err(CoreError::ArtifactVerify(
                "source SafeTensors shard file size changed on disk during range read",
            ));
        }
        rec.header
            .read_tensor_slice(file, tensor_name, rel_byte_offset, byte_len)
    }

    fn read_tensor_f32(
        &self,
        shard_rel_path: &str,
        tensor_name: &str,
        elem_offset: u64,
        elem_count: usize,
    ) -> CoreResult<Vec<f32>> {
        let rec = self
            .shards
            .get(shard_rel_path)
            .ok_or(CoreError::ArtifactCorrupted(
                "requested shard not registered in SafeTensorsRangeReader",
            ))?;
        let entry = rec
            .header
            .entries
            .get(tensor_name)
            .ok_or(CoreError::ArtifactCorrupted(
                "requested tensor missing in SafeTensors shard header",
            ))?;
        let elem_bytes = entry.scalar_dtype.element_bytes();
        let rel_byte_offset =
            elem_offset
                .checked_mul(elem_bytes as u64)
                .ok_or(CoreError::InvalidLayout(
                    "elem_offset byte product overflow",
                ))?;
        let byte_len = elem_count
            .checked_mul(elem_bytes)
            .ok_or(CoreError::InvalidLayout("elem_count byte product overflow"))?;
        let raw = self.read_tensor_bytes(shard_rel_path, tensor_name, rel_byte_offset, byte_len)?;
        decode_wire_bytes_to_f32_checked(entry.scalar_dtype, &raw)
    }

    fn verify_source_unchanged(&self) -> CoreResult<()> {
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("SafeTensorsRangeReader mutex poisoned"))?;
        for (rel, rec) in &self.shards {
            let cur_meta = fs::metadata(&rec.abs_path).map_err(|e| {
                CoreError::IoError(format!("source shard `{rel}` missing or unreadable: {e}"))
            })?;
            if cur_meta.len() != rec.expected_file_len {
                return Err(CoreError::ArtifactVerify(
                    "source SafeTensors shard file length drifted from sealed baseline",
                ));
            }
            // Re-open fresh handle to catch unlink + replace on POSIX filesystems!
            pool.handles.remove(rel);
            let file = pool.acquire_mut(rel, &rec.abs_path)?;
            let (hdr_sha, full_sha) = compute_streaming_file_and_header_sha256(
                file,
                rec.expected_file_len,
                rec.header.data_section_offset,
            )?;
            if hdr_sha != rec.expected_header_sha256 || full_sha != rec.expected_file_sha256 {
                return Err(CoreError::ArtifactVerify(
                    "source SafeTensors shard SHA-256 drifted from sealed baseline",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_minimal_safetensors(path: &Path, tensors: &[(&str, &str, &[u64], &[u8])]) {
        let mut entries_json = Vec::new();
        let mut offset = 0_usize;
        for (name, dtype, shape, data) in tensors {
            let end = offset + data.len();
            let shape_str = shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            entries_json.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[{offset},{end}]}}"
            ));
            offset = end;
        }
        let hdr = format!("{{{}}}", entries_json.join(","));
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
        f.sync_all().unwrap();
    }

    #[test]
    fn d11_bounded_fd_pool_positional_slice_reads_oob_rejection_and_source_drift_detection() {
        let dir =
            std::env::temp_dir().join(format!("tv_store_range_io_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let vals_a: [f32; 4] = [1.25, -2.5, 3.75, 0.5];
        let mut bytes_a = Vec::new();
        for v in vals_a {
            bytes_a.extend_from_slice(&v.to_le_bytes());
        }
        let vals_b: [f32; 2] = [10.0, -20.0];
        let mut bytes_b = Vec::new();
        for v in vals_b {
            bytes_b.extend_from_slice(&v.to_le_bytes());
        }

        write_minimal_safetensors(
            &dir.join("s1.safetensors"),
            &[("w_a", "F32", &[2, 2], &bytes_a)],
        );
        write_minimal_safetensors(
            &dir.join("s2.safetensors"),
            &[("w_b", "F32", &[2], &bytes_b)],
        );
        write_minimal_safetensors(
            &dir.join("s3.safetensors"),
            &[("w_c", "F32", &[2], &bytes_b)],
        );

        // Bounded FD pool max_open_files = 2 across 3 shards!
        let reader = SafeTensorsRangeReader::open(
            &dir,
            &[
                "s1.safetensors".into(),
                "s2.safetensors".into(),
                "s3.safetensors".into(),
            ],
            2,
        )
        .unwrap();
        assert!(reader.open_handle_count().unwrap() <= 2);

        // Positional sub-slice read: elements [1..3] of w_a -> [-2.5, 3.75]
        let sub = reader
            .read_tensor_f32("s1.safetensors", "w_a", 1, 2)
            .unwrap();
        assert_eq!(sub, vec![-2.5, 3.75]);
        let sub_b = reader
            .read_tensor_f32("s2.safetensors", "w_b", 0, 2)
            .unwrap();
        assert_eq!(sub_b, vec![10.0, -20.0]);
        let sub_c = reader
            .read_tensor_f32("s3.safetensors", "w_c", 1, 1)
            .unwrap();
        assert_eq!(sub_c, vec![-20.0]);
        assert!(reader.open_handle_count().unwrap() <= 2);

        // Reject OOB slice & path traversal!
        assert!(
            reader
                .read_tensor_f32("s1.safetensors", "w_a", 3, 2)
                .is_err()
        );
        assert!(SafeTensorsRangeReader::open(&dir, &["../escape.safetensors".into()], 2).is_err());

        // Unchanged verification passes before mutation:
        reader.verify_source_unchanged().unwrap();

        // Negative control: mutate 1 byte in s2.safetensors without changing file length -> MUST fail!
        let mut raw_s2 = fs::read(dir.join("s2.safetensors")).unwrap();
        let last = raw_s2.len() - 1;
        raw_s2[last] ^= 0x01;
        fs::write(dir.join("s2.safetensors"), &raw_s2).unwrap();
        assert!(reader.verify_source_unchanged().is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
