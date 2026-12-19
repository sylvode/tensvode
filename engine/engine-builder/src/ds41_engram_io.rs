//! 16 KiB Direct-I/O page-coalesced reader and async double-buffered ping-pong prefetcher for
//! DeepSeek-V4.1's 203 GB SSD-resident Engram embedding tables (`model-00047/00048`).
//!
//! - On macOS (`F_NOCACHE` + `F_RDAHEAD=0`) and Linux (`O_DIRECT` with safe fallback for tmpfs),
//!   random Engram gathers bypass the OS page cache so resident GPU MoE weights are never evicted.
//! - Coalesces all rows within a batch onto 16 KiB aligned page spans (each 16 KiB NVMe page is
//!   read at most once into a 16 KiB-aligned scratch buffer).
//! - [`EngramDoubleBufferPrefetcher`] drives two ping-pong prefetch slots (`L1` / `L14`) so Phase A
//!   SSD I/O + lock-free BLAKE3 Merkle verification overlaps GPU attention and MoE layers.

#![allow(unsafe_code)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::ptr::NonNull;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{bf16_to_f32, f32_to_bf16, fp8_e4m3_to_f32, ue8m0_to_f32};

/// Direct-I/O alignment & page-coalescing granularity (16 KiB matching NVMe / Apple APFS pages).
pub const ENGRAM_DIRECT_IO_PAGE_BYTES: usize = 16_384;
const ENGRAM_WEIGHT_ROW_BYTES: u64 = 256;
const ENGRAM_SCALE_ROW_BYTES: u64 = 8;

/// Heap buffer aligned to [`ENGRAM_DIRECT_IO_PAGE_BYTES`] (`16 KiB`) for `O_DIRECT` / `F_NOCACHE`.
pub struct Aligned16kBuf {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

impl Aligned16kBuf {
    pub fn alloc_zeroed(min_bytes: usize) -> CoreResult<Self> {
        let len = min_bytes
            .max(ENGRAM_DIRECT_IO_PAGE_BYTES)
            .next_multiple_of(ENGRAM_DIRECT_IO_PAGE_BYTES);
        let layout = Layout::from_size_align(len, ENGRAM_DIRECT_IO_PAGE_BYTES).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "Aligned16kBuf::alloc_zeroed",
                "invalid 16 KiB aligned layout",
            )
        })?;
        // SAFETY: `len >= 16384` (non-zero) and alignment is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(CoreError::IoError(
                "Aligned16kBuf allocation failed".to_string(),
            ));
        };
        Ok(Self { ptr, len, layout })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` owns `len` initialized bytes for the lifetime of `self`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `len` bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for Aligned16kBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `layout` match the `alloc_zeroed` call in `Aligned16kBuf::alloc_zeroed`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Direct-I/O file handle (`F_NOCACHE` on macOS, `O_DIRECT` with safe fallback on Linux).
pub struct DirectIoEngramFile {
    file: File,
    file_len: u64,
    direct_io_active: bool,
}

impl DirectIoEngramFile {
    pub fn open(path: &Path) -> CoreResult<Self> {
        #[cfg(target_os = "linux")]
        let (file, direct_io_active) = {
            use std::fs::OpenOptions;
            use std::os::unix::fs::OpenOptionsExt;
            #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
            const O_DIRECT_FLAG: i32 = 0o200_000;
            #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
            const O_DIRECT_FLAG: i32 = 0o40_000;
            match OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT_FLAG)
                .open(path)
            {
                Ok(f) => (f, true),
                Err(_) => {
                    let f = File::open(path).map_err(|err| {
                        CoreError::IoError(format!("open `{}`: {err}", path.display()))
                    })?;
                    (f, false)
                }
            }
        };

        #[cfg(target_os = "macos")]
        let (file, direct_io_active) = {
            use std::os::unix::io::AsRawFd;
            unsafe extern "C" {
                fn fcntl(fd: core::ffi::c_int, cmd: core::ffi::c_int, ...) -> core::ffi::c_int;
            }
            const F_NOCACHE: core::ffi::c_int = 48;
            const F_RDAHEAD: core::ffi::c_int = 45;
            let f = File::open(path)
                .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", path.display())))?;
            let fd = f.as_raw_fd();
            // SAFETY: Valid open fd; advisory OS cache-bypass flags.
            let rc = unsafe {
                let r1 = fcntl(fd, F_NOCACHE, 1 as core::ffi::c_int);
                let _ = fcntl(fd, F_RDAHEAD, 0 as core::ffi::c_int);
                r1
            };
            (f, rc == 0)
        };

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let (file, direct_io_active) = {
            let f = File::open(path)
                .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", path.display())))?;
            (f, false)
        };

        let file_len = file
            .metadata()
            .map_err(|err| CoreError::IoError(format!("stat `{}`: {err}", path.display())))?
            .len();
        Ok(Self {
            file,
            file_len,
            direct_io_active,
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub const fn is_direct_io_active(&self) -> bool {
        self.direct_io_active
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Reads the 16 KiB aligned page starting at `page_off` (clamped at EOF) into `buf`.
    /// Returns the number of valid bytes read from the file.
    pub fn read_aligned_page(&self, page_off: u64, buf: &mut Aligned16kBuf) -> CoreResult<usize> {
        if page_off >= self.file_len {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "DirectIoEngramFile::read_aligned_page",
                format!("page offset {page_off} >= file_len {}", self.file_len),
            ));
        }
        let avail = (self.file_len - page_off).min(ENGRAM_DIRECT_IO_PAGE_BYTES as u64) as usize;
        let dst = buf.as_mut_slice();

        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            // On Linux O_DIRECT, the read length must be a multiple of logical block size (4 KiB/16 KiB)
            // except at EOF where the kernel returns the short valid tail.
            let read_len = if self.direct_io_active && cfg!(target_os = "linux") {
                ENGRAM_DIRECT_IO_PAGE_BYTES
            } else {
                avail
            };
            let mut done = 0_usize;
            while done < avail {
                let n = self
                    .file
                    .read_at(&mut dst[done..read_len], page_off + done as u64)
                    .map_err(|err| {
                        CoreError::quant(
                            QuantErrorCode::IoAlignmentOrShortRead,
                            "DirectIoEngramFile::read_aligned_page",
                            format!("pread @ {} len {read_len}: {err}", page_off + done as u64),
                        )
                    })?;
                if n == 0 {
                    break;
                }
                done = done.saturating_add(n);
            }
            if done < avail {
                return Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "DirectIoEngramFile::read_aligned_page",
                    format!("short page read @ {page_off}: got {done} < {avail}"),
                ));
            }
            Ok(avail)
        }

        #[cfg(not(unix))]
        {
            let _ = (page_off, avail, dst);
            Err(CoreError::Unsupported(
                "DirectIoEngramFile requires Unix pread",
            ))
        }
    }
}

/// Explicit storage path distinguishing HF Direct-I/O shards vs TVQPACK paged containers (`U12`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramReadSourcePath {
    HfDirect16k,
    TvqPackPaged,
    HotLruCache,
}

/// Complete I/O & scheduler telemetry for one Engram table gather (`U12`, `engram-io.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramIoTelemetry {
    pub source_path: EngramReadSourcePath,
    pub worker_cap: usize,
    pub actual_workers_spawned: usize,
    pub requested_rows: usize,
    pub unique_rows: usize,
    pub unique_pages_read: usize,
    pub actual_returned_bytes: usize,
    pub logical_bytes: usize,
    pub direct_io_active: bool,
    pub prefetch_wait_us: u64,
    pub lru_hits: u64,
    pub lru_misses: u64,
}

/// Page-coalesced 16 KiB Direct-I/O gather for `R0` SafeTensors Engram shards (`00047`/`00048`).
///
/// Deduplicates requested `row_ids`, coalesces all weight (`256 B`) and scale (`8 B`) reads onto
/// 16 KiB aligned NVMe pages (reading each unique 16 KiB page at most once), and returns
/// BF16-rounded FP32 values `[row_ids.len() * head_dim]` alongside `(logical_bytes, pages_read)`.
pub fn read_engram_rows_direct_16k(
    w_file: &DirectIoEngramFile,
    w_base_off: u64,
    s_file: &DirectIoEngramFile,
    s_base_off: u64,
    row_count: u64,
    row_ids: &[u64],
    head_dim: usize,
) -> CoreResult<(Vec<f32>, usize, usize)> {
    let (out, tel) = read_engram_rows_direct_16k_with_telemetry(
        w_file, w_base_off, s_file, s_base_off, row_count, row_ids, head_dim, 16,
    )?;
    Ok((out, tel.logical_bytes, tel.unique_pages_read))
}

/// Explicit worker-capped 16 KiB Direct-I/O Engram gather emitting full [`EngramIoTelemetry`] (`U12`).
#[allow(clippy::too_many_arguments)]
pub fn read_engram_rows_direct_16k_with_telemetry(
    w_file: &DirectIoEngramFile,
    w_base_off: u64,
    s_file: &DirectIoEngramFile,
    s_base_off: u64,
    row_count: u64,
    row_ids: &[u64],
    head_dim: usize,
    worker_cap: usize,
) -> CoreResult<(Vec<f32>, EngramIoTelemetry)> {
    let eff_worker_cap = worker_cap.max(1);
    let mut out = vec![0.0_f32; row_ids.len().saturating_mul(head_dim)];
    if row_ids.is_empty() {
        return Ok((
            out,
            EngramIoTelemetry {
                source_path: EngramReadSourcePath::HfDirect16k,
                worker_cap: eff_worker_cap,
                actual_workers_spawned: 0,
                requested_rows: 0,
                unique_rows: 0,
                unique_pages_read: 0,
                actual_returned_bytes: 0,
                logical_bytes: 0,
                direct_io_active: w_file.is_direct_io_active() && s_file.is_direct_io_active(),
                prefetch_wait_us: 0,
                lru_hits: 0,
                lru_misses: 0,
            },
        ));
    }
    let page_sz = ENGRAM_DIRECT_IO_PAGE_BYTES as u64;
    let mask = !(page_sz - 1);
    let rc = row_count.max(1);

    // Collect unique safe row IDs and map needed 16 KiB pages for weights and scales.
    let mut w_pages: BTreeMap<u64, Vec<(usize, u64)>> = BTreeMap::new();
    let mut s_pages: BTreeMap<u64, Vec<(usize, u64)>> = BTreeMap::new();
    let mut unique_rows: Vec<u64> = Vec::with_capacity(row_ids.len());
    let mut row_to_slot: BTreeMap<u64, usize> = BTreeMap::new();
    let mut req_slots: Vec<usize> = Vec::with_capacity(row_ids.len());

    for &rid in row_ids {
        let safe = rid % rc;
        let slot = if let Some(&existing) = row_to_slot.get(&safe) {
            existing
        } else {
            let idx = unique_rows.len();
            unique_rows.push(safe);
            row_to_slot.insert(safe, idx);
            let w_off = w_base_off + safe * ENGRAM_WEIGHT_ROW_BYTES;
            let w_p0 = w_off & mask;
            w_pages.entry(w_p0).or_default().push((idx, w_off));
            let w_end = w_off + ENGRAM_WEIGHT_ROW_BYTES - 1;
            let w_p1 = w_end & mask;
            if w_p1 != w_p0 {
                w_pages.entry(w_p1).or_default().push((idx, w_off));
            }
            let s_off = s_base_off + safe * ENGRAM_SCALE_ROW_BYTES;
            let s_p0 = s_off & mask;
            s_pages.entry(s_p0).or_default().push((idx, s_off));
            let s_end = s_off + ENGRAM_SCALE_ROW_BYTES - 1;
            let s_p1 = s_end & mask;
            if s_p1 != s_p0 {
                s_pages.entry(s_p1).or_default().push((idx, s_off));
            }
            idx
        };
        req_slots.push(slot);
    }

    let n_unique = unique_rows.len();
    let mut w_rows = vec![[0_u8; ENGRAM_WEIGHT_ROW_BYTES as usize]; n_unique];
    let mut s_rows = vec![[0_u8; ENGRAM_SCALE_ROW_BYTES as usize]; n_unique];
    let mut w_copied = vec![0_usize; n_unique];
    let mut s_copied = vec![0_usize; n_unique];
    let mut pages_read = 0_usize;
    let mut actual_returned_bytes = 0_usize;
    let mut max_workers_spawned = 0_usize;

    type LoadedPagesWithWorkers = (Vec<(u64, Vec<u8>)>, usize);
    let read_pages_parallel = |file: &DirectIoEngramFile,
                               pages: &BTreeMap<u64, Vec<(usize, u64)>>|
     -> CoreResult<LoadedPagesWithWorkers> {
        let keys: Vec<u64> = pages.keys().copied().collect();
        if keys.len() <= 2 || eff_worker_cap == 1 {
            let mut buf = Aligned16kBuf::alloc_zeroed(ENGRAM_DIRECT_IO_PAGE_BYTES)?;
            let mut out = Vec::with_capacity(keys.len());
            for page_off in keys {
                let valid = file.read_aligned_page(page_off, &mut buf)?;
                out.push((page_off, buf.as_slice()[..valid].to_vec()));
            }
            return Ok((out, 1));
        }
        type PageBatchResult = CoreResult<Vec<(u64, Vec<u8>)>>;
        let n_workers = keys.len().min(eff_worker_cap);
        let chunk = keys.len().div_ceil(n_workers);
        let parts: Vec<PageBatchResult> = std::thread::scope(|s| {
            let handles: Vec<_> = keys
                .chunks(chunk)
                .map(|sub| {
                    s.spawn(move || {
                        let mut buf = Aligned16kBuf::alloc_zeroed(ENGRAM_DIRECT_IO_PAGE_BYTES)?;
                        let mut local = Vec::with_capacity(sub.len());
                        for &page_off in sub {
                            let valid = file.read_aligned_page(page_off, &mut buf)?;
                            local.push((page_off, buf.as_slice()[..valid].to_vec()));
                        }
                        Ok(local)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(CoreError::IoError(
                            "DirectIoEngramFile worker panicked".to_string(),
                        ))
                    })
                })
                .collect()
        });
        let mut out = Vec::with_capacity(keys.len());
        for p in parts {
            out.extend(p?);
        }
        Ok((out, n_workers))
    };

    let (w_loaded, w_workers) = read_pages_parallel(w_file, &w_pages)?;
    max_workers_spawned = max_workers_spawned.max(w_workers);
    pages_read += w_loaded.len();
    for (_, page_slice) in &w_loaded {
        actual_returned_bytes = actual_returned_bytes.saturating_add(page_slice.len());
    }
    for (page_off, page_slice) in &w_loaded {
        let page_end = *page_off + page_slice.len() as u64;
        if let Some(entries) = w_pages.get(page_off) {
            for &(slot, w_off) in entries {
                let row_end = w_off + ENGRAM_WEIGHT_ROW_BYTES;
                let ov_start = w_off.max(*page_off);
                let ov_end = row_end.min(page_end);
                if ov_end > ov_start {
                    let src_lo = (ov_start - *page_off) as usize;
                    let dst_lo = (ov_start - w_off) as usize;
                    let len = (ov_end - ov_start) as usize;
                    w_rows[slot][dst_lo..dst_lo + len]
                        .copy_from_slice(&page_slice[src_lo..src_lo + len]);
                    w_copied[slot] = w_copied[slot].saturating_add(len);
                }
            }
        }
    }
    for (slot, &got) in w_copied.iter().enumerate() {
        if got != ENGRAM_WEIGHT_ROW_BYTES as usize {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "read_engram_rows_direct_16k",
                format!(
                    "short engram weight read for row {}: got {got} < {} bytes",
                    unique_rows[slot], ENGRAM_WEIGHT_ROW_BYTES
                ),
            ));
        }
    }

    let (s_loaded, s_workers) = read_pages_parallel(s_file, &s_pages)?;
    max_workers_spawned = max_workers_spawned.max(s_workers);
    pages_read += s_loaded.len();
    for (_, page_slice) in &s_loaded {
        actual_returned_bytes = actual_returned_bytes.saturating_add(page_slice.len());
    }
    for (page_off, page_slice) in &s_loaded {
        let page_end = *page_off + page_slice.len() as u64;
        if let Some(entries) = s_pages.get(page_off) {
            for &(slot, s_off) in entries {
                let row_end = s_off + ENGRAM_SCALE_ROW_BYTES;
                let ov_start = s_off.max(*page_off);
                let ov_end = row_end.min(page_end);
                if ov_end > ov_start {
                    let src_lo = (ov_start - *page_off) as usize;
                    let dst_lo = (ov_start - s_off) as usize;
                    let len = (ov_end - ov_start) as usize;
                    s_rows[slot][dst_lo..dst_lo + len]
                        .copy_from_slice(&page_slice[src_lo..src_lo + len]);
                    s_copied[slot] = s_copied[slot].saturating_add(len);
                }
            }
        }
    }
    for (slot, &got) in s_copied.iter().enumerate() {
        if got != ENGRAM_SCALE_ROW_BYTES as usize {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "read_engram_rows_direct_16k",
                format!(
                    "short engram scale read for row {}: got {got} < {} bytes",
                    unique_rows[slot], ENGRAM_SCALE_ROW_BYTES
                ),
            ));
        }
    }

    let mut unique_dequant = vec![0.0_f32; n_unique * head_dim];
    for slot in 0..n_unique {
        dequant_engram_row_256_direct(
            &w_rows[slot],
            &s_rows[slot],
            &mut unique_dequant[slot * head_dim..(slot + 1) * head_dim],
        );
    }
    for (out_i, &slot) in req_slots.iter().enumerate() {
        out[out_i * head_dim..(out_i + 1) * head_dim]
            .copy_from_slice(&unique_dequant[slot * head_dim..(slot + 1) * head_dim]);
    }
    let logical_bytes = row_ids.len() * (ENGRAM_WEIGHT_ROW_BYTES + ENGRAM_SCALE_ROW_BYTES) as usize;
    Ok((
        out,
        EngramIoTelemetry {
            source_path: EngramReadSourcePath::HfDirect16k,
            worker_cap: eff_worker_cap,
            actual_workers_spawned: max_workers_spawned,
            requested_rows: row_ids.len(),
            unique_rows: n_unique,
            unique_pages_read: pages_read,
            actual_returned_bytes,
            logical_bytes,
            direct_io_active: w_file.is_direct_io_active() && s_file.is_direct_io_active(),
            prefetch_wait_us: 0,
            lru_hits: (row_ids.len().saturating_sub(n_unique)) as u64,
            lru_misses: n_unique as u64,
        },
    ))
}

#[inline]
fn dequant_engram_row_256_direct(w_fp8: &[u8], s_ue8m0: &[u8], dst: &mut [f32]) {
    for (g, &s_byte) in s_ue8m0.iter().enumerate().take(8) {
        let scale = ue8m0_to_f32(s_byte);
        let base = g * 32;
        for j in 0..32 {
            let val = fp8_e4m3_to_f32(w_fp8[base + j]) * scale;
            dst[base + j] = bf16_to_f32(f32_to_bf16(val));
        }
    }
}

/// Dequantized Engram rows gathered per token slot in a batch (`None` for image tokens).
pub type PrefetchedEngramBatch = Vec<Option<Vec<f32>>>;
type PrefetchSlot<'scope> = (
    usize,
    std::thread::ScopedJoinHandle<'scope, CoreResult<PrefetchedEngramBatch>>,
);

/// Ping-pong double-buffered async Engram prefetcher (`Slot 0` = active layer `L1`, `Slot 1` =
/// lookahead layer `L14`), overlapping Phase A 16 KiB Direct-I/O + lock-free Merkle verification
/// with concurrent GPU layer execution.
pub struct EngramDoubleBufferPrefetcher<'scope> {
    slots: [Option<PrefetchSlot<'scope>>; 2],
}

impl<'scope> EngramDoubleBufferPrefetcher<'scope> {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            slots: [None, None],
        }
    }

    pub fn spawn_slot<F>(
        &mut self,
        slot_idx: usize,
        layer_id: usize,
        scope: &'scope std::thread::Scope<'scope, '_>,
        f: F,
    ) where
        F: FnOnce() -> CoreResult<PrefetchedEngramBatch> + Send + 'scope,
    {
        let idx = slot_idx & 1;
        let handle = scope.spawn(f);
        self.slots[idx] = Some((layer_id, handle));
    }

    /// Consumes the prefetched buffer for `layer_id` if queued in either ping-pong slot.
    pub fn take_ready(&mut self, layer_id: usize) -> CoreResult<Option<PrefetchedEngramBatch>> {
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|(lid, _)| *lid == layer_id)
                && let Some((_, handle)) = slot.take()
            {
                let res = handle.join().unwrap_or_else(|_| {
                    Err(CoreError::IoError(
                        "Engram double-buffer prefetch worker panicked".to_string(),
                    ))
                })?;
                return Ok(Some(res));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn direct_16k_engram_gather_handles_cross_page_boundaries_and_coalesces_duplicates() {
        let dir = std::env::temp_dir().join(format!("tv_engram_direct16k_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let w_path = dir.join("engram_w.bin");
        let s_path = dir.join("engram_s.bin");

        // 200 rows -> 200 * 256 = 51,200 bytes (> 3 * 16 KiB), plus unaligned SafeTensors header offset 137!
        let w_base = 137_u64;
        let s_base = 83_u64;
        let rows = 200_u64;
        let mut w_blob = vec![0_u8; w_base as usize + (rows * 256) as usize];
        let mut s_blob = vec![0_u8; s_base as usize + (rows * 8) as usize];
        for r in 0..rows as usize {
            let w_off = w_base as usize + r * 256;
            for j in 0..256 {
                // Valid FP8 E4M3 codes (0x38 = 1.0, 0x3C = 1.5, 0xB8 = -1.0, 0x30 = 0.5)
                let pool = [0x38_u8, 0x3C, 0xB8, 0x30];
                w_blob[w_off + j] = pool[(r + j) & 3];
            }
            let s_off = s_base as usize + r * 8;
            for g in 0..8 {
                s_blob[s_off + g] = 125 + ((r + g) % 3) as u8;
            }
        }
        File::create(&w_path).unwrap().write_all(&w_blob).unwrap();
        File::create(&s_path).unwrap().write_all(&s_blob).unwrap();

        let wf = DirectIoEngramFile::open(&w_path).unwrap();
        let sf = DirectIoEngramFile::open(&s_path).unwrap();
        assert_eq!(wf.file_len(), w_blob.len() as u64);
        assert_eq!(sf.file_len(), s_blob.len() as u64);
        #[cfg(target_os = "macos")]
        assert!(wf.is_direct_io_active());
        // Row 63 straddles the first 16 KiB boundary (`137 + 63 * 256 = 16265..16521`)!
        // Duplicate row 63 and adjacent row 62 test coalescing.
        let req = [0_u64, 62, 63, 63, 127, 199];
        let (got, logical_b, pages_read) =
            read_engram_rows_direct_16k(&wf, w_base, &sf, s_base, rows, &req, 256).unwrap();
        assert_eq!(logical_b, req.len() * 264);
        assert!(
            pages_read <= 6,
            "expected page coalescing, got {pages_read}"
        );

        for (i, &rid) in req.iter().enumerate() {
            let mut expected = vec![0.0_f32; 256];
            let wo = w_base as usize + rid as usize * 256;
            let so = s_base as usize + rid as usize * 8;
            dequant_engram_row_256_direct(
                &w_blob[wo..wo + 256],
                &s_blob[so..so + 8],
                &mut expected,
            );
            assert_eq!(&got[i * 256..(i + 1) * 256], expected.as_slice());
        }

        // D04 negative control: truncate last byte of scale row 199 -> MUST fail with row ID!
        let short_s_path = dir.join("engram_s_short.bin");
        File::create(&short_s_path)
            .unwrap()
            .write_all(&s_blob[..s_blob.len() - 1])
            .unwrap();
        let sf_short = DirectIoEngramFile::open(&short_s_path).unwrap();
        let err = read_engram_rows_direct_16k(&wf, w_base, &sf_short, s_base, rows, &[199], 256)
            .unwrap_err();
        assert_eq!(
            err.quant_code(),
            Some(QuantErrorCode::IoAlignmentOrShortRead),
            "D04: truncated scale row must fail closed with IoAlignmentOrShortRead"
        );
        assert!(
            err.to_string().contains("row 199"),
            "D04: error must identify truncated row 199, got: {err}"
        );

        // U12 telemetry checks: explicit worker_cap (1/4/8/16), deduplicated rows, actual bytes.
        for cap in [1_usize, 4, 8, 16] {
            let (got_t, tel) = read_engram_rows_direct_16k_with_telemetry(
                &wf, w_base, &sf, s_base, rows, &req, 256, cap,
            )
            .unwrap();
            assert_eq!(got_t, got);
            assert_eq!(tel.source_path, EngramReadSourcePath::HfDirect16k);
            assert_eq!(tel.worker_cap, cap);
            assert!(tel.actual_workers_spawned >= 1 && tel.actual_workers_spawned <= cap);
            assert_eq!(tel.requested_rows, req.len());
            assert_eq!(tel.unique_rows, req.len() - 1); // duplicate row 63 deduped!
            assert_eq!(tel.lru_hits, 1);
            assert_eq!(tel.lru_misses, (req.len() - 1) as u64);
            assert_eq!(tel.logical_bytes, logical_b);
            assert!(tel.actual_returned_bytes >= tel.logical_bytes);
            assert_eq!(tel.unique_pages_read, pages_read);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
