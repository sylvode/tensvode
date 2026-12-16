//! Bounded background I/O worker pool overlapping Lookahead Expert Scheduling (`LES`)
//! disk reads for layer `L+1` with Metal/CPU compute for layer `L`.
//!
//! Uses only `std::thread` + `Mutex`/`Condvar` + positioned reads (`pread` on Unix)
//! with zero external dependencies and a narrow `#[allow(unsafe_code)]` boundary solely
//! for OS-level Direct-I/O page-cache bypass (`F_NOCACHE=1` + `F_RDAHEAD=0` on macOS/iOS,
//! `POSIX_FADV_DONTNEED` on Linux) plus 4 KiB sector-aligned read telemetry.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::ShardedReadHandle;

use crate::qwen4_expert_pool::{ExpertKey, ExpertTriplePayload, InFlightSlotTicket};

/// 4 KiB NVMe/SSD page alignment boundary used for Direct-I/O expert reads.
pub const DIRECT_IO_PAGE_ALIGN_BYTES: usize = 4096;
const DIRECT_IO_PAGE_ALIGN_U64: u64 = 4096;

/// Snapshot of Direct-I/O cache-bypass, 4 KiB alignment, and single-flight deduplication metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsyncIoMetrics {
    /// Whether OS-level page-cache bypass (`F_NOCACHE=1` on macOS/iOS, `POSIX_FADV_DONTNEED`
    /// on Linux) is active on the underlying shard file descriptor(s).
    pub direct_io_enabled: bool,
    /// Number of 4 KiB sector-aligned physical read operations issued.
    pub aligned_reads: u64,
    /// Number of duplicate in-flight or buffered prefetch requests coalesced without extra I/O.
    pub coalesced_prefetches: u64,
}

/// Pure policy resolver for Direct-I/O cache bypass & 4 KiB alignment:
/// - Explicit `TV_DIRECT_IO=0|false|off|no` disables Direct-I/O.
/// - Explicit `TV_DIRECT_IO=1|true|on|yes` enables Direct-I/O.
/// - Otherwise defaults ON for `StreamingExperts32Gb` (`streaming_default_on == true`)
///   or when `TV_LOW_MEM_32G=1`.
#[must_use]
pub(crate) fn resolve_direct_io_enabled(
    tv_direct_io: Option<&str>,
    tv_low_mem_32g: Option<&str>,
    streaming_default_on: bool,
) -> bool {
    if let Some(raw) = tv_direct_io {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" => return false,
            "1" | "true" | "on" | "yes" => return true,
            _ => {}
        }
    }
    let low_mem = tv_low_mem_32g.is_some_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    });
    streaming_default_on || low_mem
}

/// Evaluates whether Direct-I/O should be enabled from `TV_DIRECT_IO` and `TV_LOW_MEM_32G`.
#[must_use]
pub(crate) fn direct_io_policy_enabled(streaming_default_on: bool) -> bool {
    let direct_env = std::env::var("TV_DIRECT_IO").ok();
    let low_mem_env = std::env::var("TV_LOW_MEM_32G").ok();
    resolve_direct_io_enabled(
        direct_env.as_deref(),
        low_mem_env.as_deref(),
        streaming_default_on,
    )
}

#[cfg(target_os = "linux")]
#[cfg(all(target_env = "gnu", target_pointer_width = "32"))]
type LinuxOffT = i32;
#[cfg(target_os = "linux")]
#[cfg(not(all(target_env = "gnu", target_pointer_width = "32")))]
type LinuxOffT = i64;

/// Configures OS-level Direct-I/O page-cache bypass on `file` so streaming multi-GB MoE experts
/// from SSD does not bloat the unified OS buffer/page cache or trigger VM swap thrashing.
///
/// - macOS / iOS: sets `F_NOCACHE = 1` and disables kernel read-ahead (`F_RDAHEAD = 0`).
/// - Linux: hints `POSIX_FADV_RANDOM` and applies `POSIX_FADV_DONTNEED` over the whole file.
/// - Other targets / unsupported filesystems: fails gracefully and returns `false` without panicking.
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[allow(unsafe_code)]
pub(crate) fn configure_direct_io_no_page_cache(file: &File) -> bool {
    use std::os::fd::AsRawFd;

    const F_RDAHEAD: i32 = 45;
    const F_NOCACHE: i32 = 48;

    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }

    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a valid open file descriptor borrowed from `file`;
    // `F_NOCACHE` accepts a single `i32` flag (`1` enables page-cache bypass).
    let nocache_rc = unsafe { fcntl(fd, F_NOCACHE, 1_i32) };
    if nocache_rc == -1 {
        return false;
    }
    // Best-effort disable kernel read-ahead for random MoE expert seeks.
    // SAFETY: Same live open `fd`; `F_RDAHEAD` accepts a single `i32` flag (`0` disables read-ahead).
    let _ = unsafe { fcntl(fd, F_RDAHEAD, 0_i32) };
    true
}

/// Configures OS-level page-cache eviction on Linux via `posix_fadvise(POSIX_FADV_DONTNEED)`.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
pub(crate) fn configure_direct_io_no_page_cache(file: &File) -> bool {
    use std::os::fd::AsRawFd;

    const POSIX_FADV_RANDOM: i32 = 1;
    const POSIX_FADV_DONTNEED: i32 = 4;

    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: LinuxOffT, len: LinuxOffT, advice: i32) -> i32;
    }

    let fd = file.as_raw_fd();
    // Best-effort disable kernel read-ahead for random MoE expert seeks.
    // SAFETY: `fd` is a valid open file descriptor borrowed from `file`.
    let _ = unsafe { posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM) };
    // SAFETY: `fd` is a valid open file descriptor borrowed from `file`; `(0, 0)` covers all pages.
    unsafe { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0 }
}

/// Fallback for non-Apple, non-Linux targets: returns `false` gracefully without panicking.
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
pub(crate) fn configure_direct_io_no_page_cache(_file: &File) -> bool {
    false
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn evict_page_cache_range(file: &File, aligned_offset: u64, aligned_len: usize) {
    use std::os::fd::AsRawFd;

    const POSIX_FADV_DONTNEED: i32 = 4;

    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: LinuxOffT, len: LinuxOffT, advice: i32) -> i32;
    }

    let Ok(off) = LinuxOffT::try_from(aligned_offset) else {
        return;
    };
    let Ok(len) = LinuxOffT::try_from(aligned_len) else {
        return;
    };
    if len == 0 {
        return;
    }
    // SAFETY: `file.as_raw_fd()` is a live open descriptor and `(off, len)` fit in `off_t`.
    let _ = unsafe { posix_fadvise(file.as_raw_fd(), off, len, POSIX_FADV_DONTNEED) };
}

#[cfg(not(target_os = "linux"))]
fn evict_page_cache_range(_file: &File, _aligned_offset: u64, _aligned_len: usize) {}

/// Rounds `[offset, offset + len)` outward to 4,096-byte page boundaries, returning
/// `(aligned_offset, aligned_len, slice_start)` so direct `pread` / `seek+read` requests
/// issue cleanly aligned 4 KiB SSD I/Os without dirtying OS page cache.
#[must_use]
pub(crate) fn align_read_span_4kib(offset: u64, len: usize) -> (u64, usize, usize) {
    let aligned_offset = offset & !(DIRECT_IO_PAGE_ALIGN_U64 - 1);
    if len == 0 {
        return (aligned_offset, 0, 0);
    }
    let slice_start = (offset - aligned_offset) as usize;
    let span_end = slice_start.saturating_add(len);
    let aligned_len = span_end
        .div_ceil(DIRECT_IO_PAGE_ALIGN_BYTES)
        .saturating_mul(DIRECT_IO_PAGE_ALIGN_BYTES);
    (aligned_offset, aligned_len, slice_start)
}

#[cfg(unix)]
fn read_at_up_to_eof(file: &File, offset: u64, buf: &mut [u8]) -> CoreResult<usize> {
    use std::os::unix::fs::FileExt;

    let mut total = 0_usize;
    while total < buf.len() {
        let pos = offset
            .checked_add(total as u64)
            .ok_or(CoreError::InvalidLayout("aligned read offset overflow"))?;
        match file.read_at(&mut buf[total..], pos) {
            Ok(0) => break,
            Ok(n) => total = total.saturating_add(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(CoreError::IoError(format!(
                    "direct-io aligned pread failed at offset {pos}: {e}"
                )));
            }
        }
    }
    Ok(total)
}

#[cfg(windows)]
fn read_at_up_to_eof(file: &File, offset: u64, buf: &mut [u8]) -> CoreResult<usize> {
    use std::os::windows::fs::FileExt;

    let mut total = 0_usize;
    while total < buf.len() {
        let pos = offset
            .checked_add(total as u64)
            .ok_or(CoreError::InvalidLayout("aligned read offset overflow"))?;
        match file.seek_read(&mut buf[total..], pos) {
            Ok(0) => break,
            Ok(n) => total = total.saturating_add(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(CoreError::IoError(format!(
                    "direct-io aligned seek_read failed at offset {pos}: {e}"
                )));
            }
        }
    }
    Ok(total)
}

#[cfg(not(any(unix, windows)))]
fn read_at_up_to_eof(file: &File, offset: u64, buf: &mut [u8]) -> CoreResult<usize> {
    use std::io::{Read, Seek, SeekFrom};

    let mut cloned = file
        .try_clone()
        .map_err(|e| CoreError::IoError(format!("direct-io file clone failed: {e}")))?;
    cloned
        .seek(SeekFrom::Start(offset))
        .map_err(|e| CoreError::IoError(format!("direct-io seek failed at {offset}: {e}")))?;
    let mut total = 0_usize;
    while total < buf.len() {
        match cloned.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total = total.saturating_add(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(CoreError::IoError(format!(
                    "direct-io aligned read failed at offset {offset}: {e}"
                )));
            }
        }
    }
    Ok(total)
}

/// Reads an exact `[offset, offset + dst.len())` slice from `file` by issuing a 4 KiB
/// sector-aligned positioned read into reusable `scratch`, gracefully tolerating non-4KiB-aligned
/// EOF tails while rejecting true truncation before `offset + dst.len()`.
pub(crate) fn read_file_exact_aligned_4kib(
    file: &File,
    offset: u64,
    dst: &mut [u8],
    direct_io_enabled: bool,
    scratch: &mut Vec<u8>,
) -> CoreResult<usize> {
    if dst.is_empty() {
        return Ok(0);
    }
    let (aligned_offset, aligned_len, slice_start) = align_read_span_4kib(offset, dst.len());
    let slice_end = slice_start
        .checked_add(dst.len())
        .ok_or(CoreError::InvalidLayout("aligned read slice end overflow"))?;
    if slice_end > aligned_len {
        return Err(CoreError::InvalidLayout(
            "aligned read length overflowed 4 KiB span",
        ));
    }
    if scratch.len() < aligned_len {
        scratch.resize(aligned_len, 0);
    }
    let bytes_read = read_at_up_to_eof(file, aligned_offset, &mut scratch[..aligned_len])?;
    if bytes_read < slice_end {
        return Err(CoreError::ArtifactCorrupted(
            "direct-io aligned file read truncated before end of requested range",
        ));
    }
    dst.copy_from_slice(&scratch[slice_start..slice_end]);
    if direct_io_enabled {
        evict_page_cache_range(file, aligned_offset, aligned_len);
    }
    Ok(bytes_read)
}

/// Issues a 4 KiB-aligned read through an opaque [`ShardedReadHandle`] using reusable `scratch`,
/// falling back to exact unaligned read only when the slice touches a non-4KiB-multiple EOF tail.
/// Returns `Ok(true)` when a 4 KiB-aligned I/O was executed, or `Ok(false)` on empty/tail fallback.
pub(crate) fn read_shard_exact_aligned_4kib(
    handle: &ShardedReadHandle,
    shard_idx: usize,
    abs_offset: u64,
    dst: &mut [u8],
    scratch: &mut Vec<u8>,
) -> CoreResult<bool> {
    if dst.is_empty() {
        return Ok(false);
    }
    let (aligned_offset, aligned_len, slice_start) = align_read_span_4kib(abs_offset, dst.len());
    let slice_end = slice_start
        .checked_add(dst.len())
        .ok_or(CoreError::InvalidLayout(
            "aligned shard read slice overflow",
        ))?;
    if slice_end > aligned_len {
        return Err(CoreError::InvalidLayout(
            "aligned shard read length overflow",
        ));
    }
    if aligned_offset == abs_offset && aligned_len == dst.len() {
        handle.read_exact_at_shard(shard_idx, abs_offset, dst)?;
        return Ok(true);
    }
    if scratch.len() < aligned_len {
        scratch.resize(aligned_len, 0);
    }
    match handle.read_exact_at_shard(shard_idx, aligned_offset, &mut scratch[..aligned_len]) {
        Ok(()) => {
            dst.copy_from_slice(&scratch[slice_start..slice_end]);
            Ok(true)
        }
        Err(CoreError::ArtifactCorrupted(_)) => {
            handle.read_exact_at_shard(shard_idx, abs_offset, dst)?;
            Ok(false)
        }
        Err(err) => Err(err),
    }
}

/// Direct-I/O-configured read-only file handle tracking OS cache-bypass status and aligned reads.
#[derive(Debug)]
pub struct DirectIoFile {
    file: File,
    direct_io_enabled: bool,
    aligned_reads: AtomicU64,
}

impl DirectIoFile {
    /// Opens `path` read-only and configures OS Direct-I/O cache bypass when `enable_direct_io`.
    pub fn open(path: &Path, enable_direct_io: bool) -> CoreResult<Self> {
        let file = File::open(path).map_err(|e| {
            CoreError::IoError(format!(
                "failed opening Direct-I/O shard {}: {e}",
                path.display()
            ))
        })?;
        Ok(Self::from_file(file, enable_direct_io))
    }

    /// Wraps an already-open `file`, applying OS Direct-I/O cache bypass when `enable_direct_io`.
    #[must_use]
    pub fn from_file(file: File, enable_direct_io: bool) -> Self {
        let direct_io_enabled = if enable_direct_io {
            configure_direct_io_no_page_cache(&file)
        } else {
            false
        };
        Self {
            file,
            direct_io_enabled,
            aligned_reads: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub const fn direct_io_enabled(&self) -> bool {
        self.direct_io_enabled
    }

    #[must_use]
    pub fn aligned_reads(&self) -> u64 {
        self.aligned_reads.load(Ordering::Relaxed)
    }

    /// Reads exact `[offset, offset + dst.len())` via 4 KiB-aligned positioned I/O into `dst`.
    pub fn read_exact_aligned_4kib(
        &self,
        offset: u64,
        dst: &mut [u8],
        scratch: &mut Vec<u8>,
    ) -> CoreResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let _ =
            read_file_exact_aligned_4kib(&self.file, offset, dst, self.direct_io_enabled, scratch)?;
        self.aligned_reads.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Thread-safe multi-shard Direct-I/O handle wrapping OS page-cache-bypassing [`DirectIoFile`]s.
#[derive(Clone, Debug)]
pub struct DirectIoShardHandle {
    shards: Arc<Vec<DirectIoFile>>,
    direct_io_enabled: bool,
}

impl DirectIoShardHandle {
    /// Opens every shard path in order and applies OS Direct-I/O cache bypass when requested.
    pub fn open_paths(paths: &[PathBuf], enable_direct_io: bool) -> CoreResult<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        for path in paths {
            shards.push(DirectIoFile::open(path, enable_direct_io)?);
        }
        let direct_io_enabled = enable_direct_io
            && !shards.is_empty()
            && shards.iter().all(DirectIoFile::direct_io_enabled);
        Ok(Self {
            shards: Arc::new(shards),
            direct_io_enabled,
        })
    }

    /// Wraps pre-opened shard [`File`] handles, applying OS Direct-I/O cache bypass when requested.
    #[must_use]
    pub fn from_files(files: Vec<File>, enable_direct_io: bool) -> Self {
        let shards: Vec<DirectIoFile> = files
            .into_iter()
            .map(|f| DirectIoFile::from_file(f, enable_direct_io))
            .collect();
        let direct_io_enabled = enable_direct_io
            && !shards.is_empty()
            && shards.iter().all(DirectIoFile::direct_io_enabled);
        Self {
            shards: Arc::new(shards),
            direct_io_enabled,
        }
    }

    #[must_use]
    pub const fn direct_io_enabled(&self) -> bool {
        self.direct_io_enabled
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[must_use]
    pub fn total_aligned_reads(&self) -> u64 {
        self.shards
            .iter()
            .map(DirectIoFile::aligned_reads)
            .fold(0_u64, u64::saturating_add)
    }

    /// Reads `[abs_offset, abs_offset + dst.len())` from `shard_idx` using 4 KiB-aligned Direct-I/O.
    pub fn read_exact_at_shard_aligned(
        &self,
        shard_idx: usize,
        abs_offset: u64,
        dst: &mut [u8],
        scratch: &mut Vec<u8>,
    ) -> CoreResult<()> {
        let shard = self
            .shards
            .get(shard_idx)
            .ok_or(CoreError::ArtifactCorrupted(
                "invalid shard index in DirectIoShardHandle",
            ))?;
        shard.read_exact_aligned_4kib(abs_offset, dst, scratch)
    }
}

/// Validated file-range tuple `(shard_idx, abs_file_offset, byte_len)` for one projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionFileSpan {
    pub shard_idx: usize,
    pub abs_offset: u64,
    pub byte_len: usize,
}

/// Self-contained background disk prefetch job for one MoE expert triple `(gate, up, down)`.
#[derive(Clone, Copy, Debug)]
pub struct AsyncPrefetchJob {
    pub key: ExpertKey,
    pub ticket: InFlightSlotTicket,
    pub gate: ProjectionFileSpan,
    pub up: ProjectionFileSpan,
    pub down: ProjectionFileSpan,
    pub gate_type: u32,
    pub up_type: u32,
    pub down_type: u32,
    pub in_dim: usize,
    pub ffn_dim: usize,
    pub out_dim: usize,
    pub generation: u64,
}

impl AsyncPrefetchJob {
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.gate
            .byte_len
            .saturating_add(self.up.byte_len)
            .saturating_add(self.down.byte_len)
    }
}

/// Result produced by a background I/O worker for one [`AsyncPrefetchJob`].
pub enum AsyncPrefetchOutcome {
    Loaded(ExpertTriplePayload),
    Cancelled,
    Failed(CoreError),
}

/// Completed prefetch record returned to [`crate::ExpertScheduler`] for pool publication.
pub struct CompletedPrefetch {
    pub key: ExpertKey,
    pub ticket: InFlightSlotTicket,
    pub bytes_read: usize,
    pub outcome: AsyncPrefetchOutcome,
}

struct SharedQueueState {
    pending: VecDeque<AsyncPrefetchJob>,
    /// Tracks keys currently queued or actively executing in a worker thread.
    active_keys: BTreeMap<ExpertKey, InFlightSlotTicket>,
    completed: VecDeque<CompletedPrefetch>,
    active_generation: u64,
    shutdown: bool,
}

#[derive(Clone)]
enum PrefetchReadSource {
    Sharded {
        handle: ShardedReadHandle,
        align_4kib: bool,
    },
    DirectFiles(DirectIoShardHandle),
}

impl PrefetchReadSource {
    fn direct_io_enabled(&self) -> bool {
        match self {
            Self::Sharded { .. } => false,
            Self::DirectFiles(handle) => handle.direct_io_enabled(),
        }
    }

    fn read_span(
        &self,
        span: ProjectionFileSpan,
        dst: &mut [u8],
        scratch: &mut Vec<u8>,
    ) -> CoreResult<u64> {
        if dst.is_empty() {
            return Ok(0);
        }
        match self {
            Self::DirectFiles(handle) => {
                handle.read_exact_at_shard_aligned(
                    span.shard_idx,
                    span.abs_offset,
                    dst,
                    scratch,
                )?;
                Ok(1)
            }
            Self::Sharded {
                handle,
                align_4kib: true,
            } => {
                let aligned = read_shard_exact_aligned_4kib(
                    handle,
                    span.shard_idx,
                    span.abs_offset,
                    dst,
                    scratch,
                )?;
                Ok(u64::from(aligned))
            }
            Self::Sharded {
                handle,
                align_4kib: false,
            } => {
                handle.read_exact_at_shard(span.shard_idx, span.abs_offset, dst)?;
                Ok(0)
            }
        }
    }
}

struct SharedWorkerHub {
    state: Mutex<SharedQueueState>,
    work_cv: Condvar,
    done_cv: Condvar,
    direct_io_enabled: bool,
    aligned_reads: AtomicU64,
    coalesced_prefetches: AtomicU64,
}

/// Bounded background I/O worker pool overlapping `L+1` expert reads with `L` compute.
pub struct AsyncExpertPrefetcher {
    hub: Arc<SharedWorkerHub>,
    workers: Vec<JoinHandle<()>>,
    max_queue_depth: usize,
}

impl AsyncExpertPrefetcher {
    /// Spawns `worker_count` (clamped to `1..=4`) background I/O threads sharing `read_handle`,
    /// enabling 4 KiB-aligned reads according to `TV_DIRECT_IO` / `TV_LOW_MEM_32G` policy
    /// (default ON for streaming mode, disableable via `TV_DIRECT_IO=0`).
    pub fn spawn(
        read_handle: ShardedReadHandle,
        worker_count: usize,
        max_queue_depth: usize,
    ) -> CoreResult<Self> {
        let align_4kib = direct_io_policy_enabled(true);
        Self::spawn_with_options(read_handle, worker_count, max_queue_depth, align_4kib)
    }

    /// Spawns `worker_count` (clamped to `1..=4`) background I/O threads sharing `read_handle`
    /// with explicit 4 KiB alignment toggle.
    pub fn spawn_with_options(
        read_handle: ShardedReadHandle,
        worker_count: usize,
        max_queue_depth: usize,
        align_4kib: bool,
    ) -> CoreResult<Self> {
        Self::spawn_source(
            PrefetchReadSource::Sharded {
                handle: read_handle,
                align_4kib,
            },
            worker_count,
            max_queue_depth,
        )
    }

    /// Spawns `worker_count` (clamped to `1..=4`) background I/O threads backed by OS
    /// Direct-I/O-configured [`DirectIoShardHandle`] file descriptors (`F_NOCACHE=1` on macOS/iOS,
    /// `POSIX_FADV_DONTNEED` on Linux) issuing 4 KiB sector-aligned reads.
    pub fn spawn_direct_io(
        direct_shards: DirectIoShardHandle,
        worker_count: usize,
        max_queue_depth: usize,
    ) -> CoreResult<Self> {
        Self::spawn_source(
            PrefetchReadSource::DirectFiles(direct_shards),
            worker_count,
            max_queue_depth,
        )
    }

    fn spawn_source(
        source: PrefetchReadSource,
        worker_count: usize,
        max_queue_depth: usize,
    ) -> CoreResult<Self> {
        let num_workers = worker_count.clamp(1, 4);
        let hub = Arc::new(SharedWorkerHub {
            state: Mutex::new(SharedQueueState {
                pending: VecDeque::new(),
                active_keys: BTreeMap::new(),
                completed: VecDeque::new(),
                active_generation: 1,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            direct_io_enabled: source.direct_io_enabled(),
            aligned_reads: AtomicU64::new(0),
            coalesced_prefetches: AtomicU64::new(0),
        });

        let mut workers = Vec::with_capacity(num_workers);
        for idx in 0..num_workers {
            let hub_clone = Arc::clone(&hub);
            let source_clone = source.clone();
            let join = std::thread::Builder::new()
                .name(format!("tv-les-io-{idx}"))
                .spawn(move || worker_loop(hub_clone, source_clone))
                .map_err(|e| {
                    CoreError::IoError(format!("failed spawning LES background I/O worker: {e}"))
                })?;
            workers.push(join);
        }

        Ok(Self {
            hub,
            workers,
            max_queue_depth: max_queue_depth.max(1),
        })
    }

    /// Returns a snapshot of Direct-I/O and single-flight deduplication metrics.
    #[must_use]
    pub fn metrics(&self) -> AsyncIoMetrics {
        AsyncIoMetrics {
            direct_io_enabled: self.hub.direct_io_enabled,
            aligned_reads: self.hub.aligned_reads.load(Ordering::Relaxed),
            coalesced_prefetches: self.hub.coalesced_prefetches.load(Ordering::Relaxed),
        }
    }

    /// Returns `true` when OS-level page-cache bypass is enabled on the active shard handle(s).
    #[must_use]
    pub fn direct_io_enabled(&self) -> bool {
        self.hub.direct_io_enabled
    }

    /// Returns the total number of 4 KiB-aligned read spans issued by background workers.
    #[must_use]
    pub fn aligned_reads(&self) -> u64 {
        self.hub.aligned_reads.load(Ordering::Relaxed)
    }

    /// Returns the total number of duplicate in-flight/buffered prefetch requests coalesced.
    #[must_use]
    pub fn coalesced_prefetches(&self) -> u64 {
        self.hub.coalesced_prefetches.load(Ordering::Relaxed)
    }

    /// Records a single-flight coalesced prefetch detected prior to queue submission.
    pub(crate) fn record_coalesced_prefetch(&self) {
        self.hub
            .coalesced_prefetches
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Returns the number of jobs currently queued or actively reading in background workers.
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.hub.state.lock().map_or(0, |st| st.active_keys.len())
    }

    /// Returns `true` if `key` is currently queued, reading, or waiting in the completed buffer.
    #[must_use]
    pub fn has_key(&self, key: ExpertKey) -> bool {
        self.hub.state.lock().is_ok_and(|st| {
            st.active_keys.contains_key(&key) || st.completed.iter().any(|c| c.key == key)
        })
    }

    /// Current active cancellation generation.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.hub.state.lock().map_or(1, |st| st.active_generation)
    }

    /// Attempts to enqueue one non-blocking prefetch job. Returns `false` if the queue is full,
    /// shut down, or the key is already tracked (single-flight deduplication increments
    /// `coalesced_prefetches` and issues zero duplicate disk I/O).
    pub fn try_enqueue(&self, mut job: AsyncPrefetchJob) -> bool {
        let Ok(mut st) = self.hub.state.lock() else {
            return false;
        };
        if st.shutdown {
            return false;
        }
        if st.active_keys.contains_key(&job.key) || st.completed.iter().any(|c| c.key == job.key) {
            self.hub
                .coalesced_prefetches
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if st.active_keys.len() >= self.max_queue_depth {
            return false;
        }
        job.generation = st.active_generation;
        st.active_keys.insert(job.key, job.ticket);
        st.pending.push_back(job);
        self.hub.work_cv.notify_one();
        true
    }

    /// Drains all already-completed background prefetches without blocking.
    pub fn drain_completed(&self) -> Vec<CompletedPrefetch> {
        let Ok(mut st) = self.hub.state.lock() else {
            return Vec::new();
        };
        st.completed.drain(..).collect()
    }

    /// If `key` is currently in-flight or already completed in the background queue, waits
    /// strictly until `key` finishes and returns its [`CompletedPrefetch`] so the caller can
    /// promote it directly to demand (`PromotedPrefetch`) with zero duplicate disk I/O.
    pub fn wait_for_key(&self, key: ExpertKey) -> Option<CompletedPrefetch> {
        let Ok(mut st) = self.hub.state.lock() else {
            return None;
        };
        loop {
            if let Some(pos) = st.completed.iter().position(|c| c.key == key) {
                return st.completed.remove(pos);
            }
            if !st.active_keys.contains_key(&key) || st.shutdown {
                return None;
            }
            match self.hub.done_cv.wait(st) {
                Ok(guard) => st = guard,
                Err(_) => return None,
            }
        }
    }

    /// Cancels all queued (not-yet-started) prefetch jobs immediately and waits for any
    /// actively-executing `pread` to finish, returning every completion for pool cleanup.
    pub fn cancel_and_drain_all(&self) -> Vec<CompletedPrefetch> {
        let Ok(mut st) = self.hub.state.lock() else {
            return Vec::new();
        };
        st.active_generation = st.active_generation.wrapping_add(1).max(1);
        while let Some(job) = st.pending.pop_front() {
            st.active_keys.remove(&job.key);
            st.completed.push_back(CompletedPrefetch {
                key: job.key,
                ticket: job.ticket,
                bytes_read: 0,
                outcome: AsyncPrefetchOutcome::Cancelled,
            });
        }
        while !st.active_keys.is_empty() && !st.shutdown {
            match self.hub.done_cv.wait(st) {
                Ok(guard) => st = guard,
                Err(_) => return Vec::new(),
            }
        }
        st.completed.drain(..).collect()
    }
}

impl Drop for AsyncExpertPrefetcher {
    fn drop(&mut self) {
        if let Ok(mut st) = self.hub.state.lock() {
            st.shutdown = true;
            st.active_generation = st.active_generation.wrapping_add(1).max(1);
            st.pending.clear();
            self.hub.work_cv.notify_all();
            self.hub.done_cv.notify_all();
        }
        for join in self.workers.drain(..) {
            let _ = join.join();
        }
    }
}

fn worker_loop(hub: Arc<SharedWorkerHub>, source: PrefetchReadSource) {
    let mut io_scratch = Vec::<u8>::new();
    loop {
        let job = {
            let Ok(mut st) = hub.state.lock() else {
                return;
            };
            loop {
                if st.shutdown {
                    return;
                }
                if let Some(job) = st.pending.pop_front() {
                    break job;
                }
                match hub.work_cv.wait(st) {
                    Ok(guard) => st = guard,
                    Err(_) => return,
                }
            }
        };

        let stale = !hub
            .state
            .lock()
            .is_ok_and(|st| !st.shutdown && job.generation == st.active_generation);

        let completed = if stale {
            CompletedPrefetch {
                key: job.key,
                ticket: job.ticket,
                bytes_read: 0,
                outcome: AsyncPrefetchOutcome::Cancelled,
            }
        } else {
            match execute_job_reads(&source, &job, &mut io_scratch) {
                Ok((payload, aligned_count)) => {
                    if aligned_count > 0 {
                        hub.aligned_reads
                            .fetch_add(aligned_count, Ordering::Relaxed);
                    }
                    let bytes_read = payload.total_bytes();
                    CompletedPrefetch {
                        key: job.key,
                        ticket: job.ticket,
                        bytes_read,
                        outcome: AsyncPrefetchOutcome::Loaded(payload),
                    }
                }
                Err(err) => CompletedPrefetch {
                    key: job.key,
                    ticket: job.ticket,
                    bytes_read: 0,
                    outcome: AsyncPrefetchOutcome::Failed(err),
                },
            }
        };

        if let Ok(mut st) = hub.state.lock() {
            st.active_keys.remove(&job.key);
            st.completed.push_back(completed);
            hub.done_cv.notify_all();
        }
    }
}

fn execute_job_reads(
    source: &PrefetchReadSource,
    job: &AsyncPrefetchJob,
    io_scratch: &mut Vec<u8>,
) -> CoreResult<(ExpertTriplePayload, u64)> {
    let mut gate = vec![0_u8; job.gate.byte_len];
    let mut up = vec![0_u8; job.up.byte_len];
    let mut down = vec![0_u8; job.down.byte_len];

    let mut aligned_count = 0_u64;
    aligned_count =
        aligned_count.saturating_add(source.read_span(job.gate, &mut gate, io_scratch)?);
    aligned_count = aligned_count.saturating_add(source.read_span(job.up, &mut up, io_scratch)?);
    aligned_count =
        aligned_count.saturating_add(source.read_span(job.down, &mut down, io_scratch)?);

    Ok((
        ExpertTriplePayload {
            gate,
            up,
            down,
            gate_type: job.gate_type,
            up_type: job.up_type,
            down_type: job.down_type,
            in_dim: job.in_dim,
            ffn_dim: job.ffn_dim,
            out_dim: job.out_dim,
        },
        aligned_count,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    static TEST_FILE_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn unique_temp_path(label: &str) -> PathBuf {
        let seq = TEST_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "tensvode_direct_io_{label}_{}_{seq}.bin",
            std::process::id()
        ))
    }

    fn make_deterministic_bytes(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5) ^ 0xA5) & 0xFF) as u8)
            .collect()
    }

    fn write_temp_bytes(label: &str, data: &[u8]) -> CoreResult<PathBuf> {
        let path = unique_temp_path(label);
        let mut f = File::create(&path)
            .map_err(|e| CoreError::IoError(format!("failed creating temp file: {e}")))?;
        f.write_all(data)
            .map_err(|e| CoreError::IoError(format!("failed writing temp file: {e}")))?;
        f.sync_all()
            .map_err(|e| CoreError::IoError(format!("failed syncing temp file: {e}")))?;
        Ok(path)
    }

    #[test]
    fn align_read_span_4kib_handles_zero_unaligned_and_multi_page_spans() {
        assert_eq!(align_read_span_4kib(0, 0), (0, 0, 0));
        assert_eq!(align_read_span_4kib(17, 0), (0, 0, 0));
        assert_eq!(align_read_span_4kib(4096, 0), (4096, 0, 0));
        assert_eq!(align_read_span_4kib(5000, 0), (4096, 0, 0));

        assert_eq!(align_read_span_4kib(0, 1), (0, 4096, 0));
        assert_eq!(align_read_span_4kib(0, 4096), (0, 4096, 0));
        assert_eq!(align_read_span_4kib(0, 4097), (0, 8192, 0));
        assert_eq!(align_read_span_4kib(100, 200), (0, 4096, 100));
        assert_eq!(align_read_span_4kib(4095, 2), (0, 8192, 4095));
        assert_eq!(align_read_span_4kib(4096, 4096), (4096, 4096, 0));
        assert_eq!(align_read_span_4kib(5000, 10_000), (4096, 12_288, 904));

        let large_base = 1_u64 << 33;
        assert_eq!(
            align_read_span_4kib(large_base + 123, 8192),
            (large_base, 12_288, 123)
        );

        let samples = [
            (0_u64, 1_usize),
            (13, 257),
            (4095, 2),
            (4096, 4096),
            (4111, 9001),
            (16_383, 12_345),
            (large_base + 4095, 8193),
        ];
        for (offset, len) in samples {
            let (aligned_off, aligned_len, slice_start) = align_read_span_4kib(offset, len);
            assert_eq!(aligned_off % 4096, 0);
            assert_eq!(aligned_len % 4096, 0);
            assert!(aligned_off <= offset);
            assert_eq!(aligned_off + slice_start as u64, offset);
            assert!(slice_start < 4096);
            assert!(slice_start + len <= aligned_len);
            assert!(aligned_len - (slice_start + len) < 4096);
        }
    }

    #[test]
    fn direct_io_f_nocache_configures_real_temp_file_and_reads_4kib_aligned_slice_exact()
    -> CoreResult<()> {
        // 4 full 4 KiB pages + 777-byte partial tail page.
        let payload = make_deterministic_bytes(4 * 4096 + 777);
        let path = write_temp_bytes("aligned_slice", &payload)?;

        let raw_file = File::open(&path)
            .map_err(|e| CoreError::IoError(format!("failed opening raw temp file: {e}")))?;
        let direct_ok = configure_direct_io_no_page_cache(&raw_file);
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux"))]
        assert!(
            direct_ok,
            "configure_direct_io_no_page_cache must succeed on macOS/iOS/Linux regular files"
        );
        #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
        let _ = direct_ok;

        let direct_file = DirectIoFile::open(&path, true)?;
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux"))]
        assert!(
            direct_file.direct_io_enabled(),
            "DirectIoFile must report direct_io_enabled == true on macOS/iOS/Linux"
        );

        let mut scratch = Vec::new();
        let ranges = [
            (13_u64, 257_usize),
            (4095, 2),
            (3900, 600),
            (4111, 9001),
            (4096, 4096),
            (16_500, 661),
        ];
        for (off, len) in ranges {
            let mut got = vec![0_u8; len];
            direct_file.read_exact_aligned_4kib(off, &mut got, &mut scratch)?;
            let start = off as usize;
            assert_eq!(
                got.as_slice(),
                &payload[start..start + len],
                "byte mismatch for aligned read range ({off}, {len})"
            );
        }
        assert_eq!(direct_file.aligned_reads(), ranges.len() as u64);

        // Zero-length read is a clean no-op.
        let mut empty = [];
        direct_file.read_exact_aligned_4kib(123, &mut empty, &mut scratch)?;
        assert_eq!(direct_file.aligned_reads(), ranges.len() as u64);

        // Reading past EOF must fail with ArtifactCorrupted (never silently pad zeros).
        let mut oob = vec![0_u8; 300];
        let oob_res = direct_file.read_exact_aligned_4kib(17_000, &mut oob, &mut scratch);
        assert!(matches!(oob_res, Err(CoreError::ArtifactCorrupted(_))));

        // Disabling Direct-I/O keeps identical read correctness with direct_io_enabled == false.
        let buffered_file = DirectIoFile::open(&path, false)?;
        assert!(!buffered_file.direct_io_enabled());
        let mut check_buf = vec![0_u8; 1024];
        buffered_file.read_exact_aligned_4kib(5000, &mut check_buf, &mut scratch)?;
        assert_eq!(check_buf.as_slice(), &payload[5000..6024]);

        let _ = std::fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn async_prefetch_coalesces_duplicate_inflight_expert_requests() -> CoreResult<()> {
        let payload = make_deterministic_bytes(8 * 4096 + 513);
        let path = write_temp_bytes("coalesce_prefetch", &payload)?;

        let direct_shards = DirectIoShardHandle::open_paths(std::slice::from_ref(&path), true)?;
        let prefetcher = AsyncExpertPrefetcher::spawn_direct_io(direct_shards, 1, 8)?;

        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux"))]
        assert!(
            prefetcher.direct_io_enabled(),
            "AsyncExpertPrefetcher with DirectIoShardHandle must report direct_io_enabled == true"
        );

        let key_a = ExpertKey {
            model_fingerprint: 0xC0DE,
            layer_idx: 2,
            expert_id: 7,
        };
        let key_b = ExpertKey {
            model_fingerprint: 0xC0DE,
            layer_idx: 2,
            expert_id: 11,
        };
        let ticket_a = InFlightSlotTicket {
            slot_idx: 0,
            generation: 1,
            key: key_a,
            is_prefetch: true,
            coalesced: false,
        };
        let ticket_b = InFlightSlotTicket {
            slot_idx: 1,
            generation: 1,
            key: key_b,
            is_prefetch: true,
            coalesced: false,
        };

        let job_a = AsyncPrefetchJob {
            key: key_a,
            ticket: ticket_a,
            gate: ProjectionFileSpan {
                shard_idx: 0,
                abs_offset: 37,
                byte_len: 4300,
            },
            up: ProjectionFileSpan {
                shard_idx: 0,
                abs_offset: 5111,
                byte_len: 3700,
            },
            down: ProjectionFileSpan {
                shard_idx: 0,
                abs_offset: 12_300,
                byte_len: 2900,
            },
            gate_type: 12,
            up_type: 12,
            down_type: 12,
            in_dim: 64,
            ffn_dim: 128,
            out_dim: 64,
            generation: 1,
        };
        let job_b = AsyncPrefetchJob {
            key: key_b,
            ticket: ticket_b,
            gate: ProjectionFileSpan {
                shard_idx: 0,
                abs_offset: 16_401,
                byte_len: 4200,
            },
            up: ProjectionFileSpan {
                shard_idx: 0,
                abs_offset: 21_003,
                byte_len: 5000,
            },
            down: ProjectionFileSpan {
                shard_idx: 0,
                abs_offset: 31_000,
                byte_len: 2281,
            },
            gate_type: 12,
            up_type: 12,
            down_type: 12,
            in_dim: 64,
            ffn_dim: 128,
            out_dim: 64,
            generation: 1,
        };

        // First enqueue succeeds; 4 immediate duplicates coalesce onto the single flight.
        assert!(prefetcher.try_enqueue(job_a));
        for _ in 0..4 {
            assert!(!prefetcher.try_enqueue(job_a));
        }

        // Distinct key enqueues once; duplicate coalesces once.
        assert!(prefetcher.try_enqueue(job_b));
        assert!(!prefetcher.try_enqueue(job_b));

        let Some(done_a) = prefetcher.wait_for_key(key_a) else {
            return Err(CoreError::IoError(
                "missing completion for key_a".to_string(),
            ));
        };
        let Some(done_b) = prefetcher.wait_for_key(key_b) else {
            return Err(CoreError::IoError(
                "missing completion for key_b".to_string(),
            ));
        };

        match done_a.outcome {
            AsyncPrefetchOutcome::Loaded(p) => {
                assert_eq!(p.gate.as_slice(), &payload[37..37 + 4300]);
                assert_eq!(p.up.as_slice(), &payload[5111..5111 + 3700]);
                assert_eq!(p.down.as_slice(), &payload[12_300..12_300 + 2900]);
            }
            _ => {
                return Err(CoreError::IoError(
                    "expected Loaded outcome for key_a".to_string(),
                ));
            }
        }
        match done_b.outcome {
            AsyncPrefetchOutcome::Loaded(p) => {
                assert_eq!(p.gate.as_slice(), &payload[16_401..16_401 + 4200]);
                assert_eq!(p.up.as_slice(), &payload[21_003..21_003 + 5000]);
                assert_eq!(p.down.as_slice(), &payload[31_000..31_000 + 2281]);
            }
            _ => {
                return Err(CoreError::IoError(
                    "expected Loaded outcome for key_b".to_string(),
                ));
            }
        }

        let metrics = prefetcher.metrics();
        assert_eq!(metrics.coalesced_prefetches, 5);
        // Exactly 2 unique jobs * 3 projections = 6 aligned reads (zero duplicate I/O).
        assert_eq!(metrics.aligned_reads, 6);
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux"))]
        assert!(metrics.direct_io_enabled);

        assert_eq!(prefetcher.in_flight_count(), 0);
        assert!(prefetcher.drain_completed().is_empty());

        let _ = std::fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn direct_io_policy_defaults_on_for_streaming_and_respects_tv_direct_io_override() {
        assert!(resolve_direct_io_enabled(None, None, true));
        assert!(resolve_direct_io_enabled(None, Some("1"), false));
        assert!(resolve_direct_io_enabled(None, Some("true"), false));
        assert!(!resolve_direct_io_enabled(Some("0"), Some("1"), true));
        assert!(!resolve_direct_io_enabled(Some("false"), Some("1"), true));
        assert!(!resolve_direct_io_enabled(Some("off"), Some("true"), true));
        assert!(resolve_direct_io_enabled(Some("1"), Some("0"), false));
        assert!(!resolve_direct_io_enabled(None, None, false));
    }
}
