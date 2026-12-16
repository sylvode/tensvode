//! Runtime-loaded NVIDIA NCCL 2.x C ABI (`libnccl.so.2` / `TV_NCCL_DRIVER_LIB`) enabling
//! zero-SDK default builds while binding genuine `ncclCommInitAll`, `ncclGroupStart`/`End`,
//! `ncclAllReduce`, `ncclAllGather`, and `ncclReduceScatter` collectives at runtime.

#![allow(unsafe_code)]

use core::ffi::{c_int, c_void};
use libloading::Library;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

pub const NCCL_SUCCESS: c_int = 0;
pub const NCCL_OP_SUM: c_int = 0;
pub const NCCL_OP_MIN: c_int = 3;
pub const NCCL_TYPE_UINT32: c_int = 3;
pub const NCCL_TYPE_FLOAT32: c_int = 7;
pub const NCCL_TYPE_FLOAT64: c_int = 8;

type NcclGetVersionFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type NcclGetUniqueIdFn = unsafe extern "C" fn(*mut NcclUniqueId) -> c_int;
type NcclCommInitAllFn = unsafe extern "C" fn(*mut usize, c_int, *const c_int) -> c_int;
type NcclCommInitRankFn = unsafe extern "C" fn(*mut usize, c_int, NcclUniqueId, c_int) -> c_int;
type NcclCommDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type NcclGroupStartFn = unsafe extern "C" fn() -> c_int;
type NcclGroupEndFn = unsafe extern "C" fn() -> c_int;
type NcclAllReduceFn =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, c_int, usize, usize) -> c_int;
type NcclAllGatherFn =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, usize, usize) -> c_int;
type NcclReduceScatterFn =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, c_int, usize, usize) -> c_int;

/// Binary-compatible NCCL 2.x `ncclUniqueId` (128 opaque bootstrap bytes) with hex helpers for
/// `TV_NCCL_UNIQUE_ID` multi-node / multi-process communicator rendezvous.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NcclUniqueId {
    pub internal: [u8; 128],
}

impl NcclUniqueId {
    pub const BYTE_LEN: usize = 128;

    #[must_use]
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(Self::BYTE_LEN * 2);
        for &b in &self.internal {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    pub fn from_hex(hex: &str) -> CoreResult<Self> {
        let trimmed = hex.trim();
        if trimmed.len() != Self::BYTE_LEN * 2 {
            return Err(CoreError::Config(
                "NCCL unique ID hex must be exactly 256 hexadecimal characters (128 bytes)",
            ));
        }
        let bytes = trimmed.as_bytes();
        let mut internal = [0_u8; Self::BYTE_LEN];
        for i in 0..Self::BYTE_LEN {
            let hi = decode_hex_nibble(bytes[2 * i])?;
            let lo = decode_hex_nibble(bytes[2 * i + 1])?;
            internal[i] = (hi << 4) | lo;
        }
        Ok(Self { internal })
    }
}

fn decode_hex_nibble(b: u8) -> CoreResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CoreError::Config(
            "invalid hexadecimal character in NCCL unique ID",
        )),
    }
}

pub struct DynamicNcclLibrary {
    _lib: Library,
    nccl_get_version: NcclGetVersionFn,
    nccl_get_unique_id: Option<NcclGetUniqueIdFn>,
    nccl_comm_init_all: NcclCommInitAllFn,
    nccl_comm_init_rank: Option<NcclCommInitRankFn>,
    nccl_comm_destroy: NcclCommDestroyFn,
    nccl_group_start: NcclGroupStartFn,
    nccl_group_end: NcclGroupEndFn,
    nccl_all_reduce: NcclAllReduceFn,
    nccl_all_gather: NcclAllGatherFn,
    nccl_reduce_scatter: NcclReduceScatterFn,
}

impl core::fmt::Debug for DynamicNcclLibrary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicNcclLibrary").finish()
    }
}

unsafe fn load_nccl_sym<T: Copy>(lib: &Library, name: &[u8]) -> CoreResult<T> {
    // SAFETY: Caller passes NUL-terminated NCCL 2.x C ABI symbol names matching `T`.
    let sym = unsafe { lib.get::<T>(name) }
        .map_err(|_| CoreError::Unsupported("missing required NCCL 2.x C ABI symbol"))?;
    Ok(*sym)
}

fn push_nccl_if_exists(path: PathBuf, out: &mut Vec<PathBuf>) {
    if path.exists() && !out.contains(&path) {
        out.push(path);
    }
}

pub(crate) fn scan_python_nccl_paths_in_root(lib_root: &Path, out: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(lib_root) {
        Ok(rd) => rd,
        Err(_) => return,
    };
    let mut py_dirs: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let name_str = fname.to_string_lossy();
        if name_str.starts_with("python3.") {
            py_dirs.push((name_str.into_owned(), entry.path()));
        }
    }
    py_dirs.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, py_dir) in py_dirs {
        for pkg_dir in ["dist-packages", "site-packages"] {
            let cand = py_dir
                .join(pkg_dir)
                .join("nvidia")
                .join("nccl")
                .join("lib")
                .join("libnccl.so.2");
            push_nccl_if_exists(cand, out);
        }
    }
}

pub(crate) fn discover_extra_nccl_paths() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    if let Ok(cuda_dir) = std::env::var("TV_CUDA_LIB_DIR") {
        let trimmed = cuda_dir.trim();
        if !trimmed.is_empty() {
            push_nccl_if_exists(Path::new(trimmed).join("libnccl.so.2"), &mut out);
        }
    }
    if let Ok(ld_paths) = std::env::var("LD_LIBRARY_PATH") {
        for raw_dir in ld_paths.split(':') {
            let trimmed = raw_dir.trim();
            if !trimmed.is_empty() {
                push_nccl_if_exists(Path::new(trimmed).join("libnccl.so.2"), &mut out);
            }
        }
    }
    for env_var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(prefix) = std::env::var(env_var) {
            let trimmed = prefix.trim();
            if !trimmed.is_empty() {
                let lib_dir = Path::new(trimmed).join("lib");
                push_nccl_if_exists(lib_dir.join("libnccl.so.2"), &mut out);
                scan_python_nccl_paths_in_root(&lib_dir, &mut out);
            }
        }
    }
    for root in [
        "/usr/local/lib",
        "/opt/conda/lib",
        "/usr/lib",
        "/opt/venv/lib",
    ] {
        scan_python_nccl_paths_in_root(Path::new(root), &mut out);
    }
    for env_parent in ["/venv", "/opt/conda/envs"] {
        if let Ok(entries) = std::fs::read_dir(env_parent) {
            let mut env_dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            env_dirs.sort();
            for env_dir in env_dirs {
                let lib_dir = env_dir.join("lib");
                push_nccl_if_exists(lib_dir.join("libnccl.so.2"), &mut out);
                scan_python_nccl_paths_in_root(&lib_dir, &mut out);
            }
        }
    }
    out
}

impl DynamicNcclLibrary {
    pub fn open_system_or_env() -> CoreResult<Self> {
        for var in ["TV_NCCL_DRIVER_LIB", "TV_NCCL_LIB", "TV_NCCL_LIB_PATH"] {
            if let Ok(p) = std::env::var(var) {
                if !p.trim().is_empty() {
                    return Self::open_from_path(Path::new(&p));
                }
            }
        }
        let candidates = [
            "libnccl.so.2",
            "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
            "/usr/local/cuda/lib64/libnccl.so.2",
            "/usr/lib64/libnccl.so.2",
            "/usr/lib/aarch64-linux-gnu/libnccl.so.2",
            "/opt/conda/lib/libnccl.so.2",
            "/usr/local/lib/libnccl.so.2",
        ];
        for cand in candidates {
            if let Ok(lib) = Self::open_from_path(Path::new(cand)) {
                return Ok(lib);
            }
        }
        for cand in discover_extra_nccl_paths() {
            if let Ok(lib) = Self::open_from_path(&cand) {
                return Ok(lib);
            }
        }
        Err(CoreError::Unsupported(
            "libnccl.so.2 not present on this host",
        ))
    }

    pub fn open_from_path(path: &Path) -> CoreResult<Self> {
        // SAFETY: Opens `libnccl.so.2` (or a C11 hermetic mock `.so`) via `dlopen`.
        let lib = unsafe { Library::new(path) }
            .map_err(|_| CoreError::Unsupported("unable to dlopen NCCL shared library"))?;
        // SAFETY: All function pointer types match standard `nccl.h` C ABI signatures.
        // Optional multi-node symbols (`ncclGetUniqueId`, `ncclCommInitRank`) degrade gracefully
        // on minimal single-host mocks and only fail closed when invoked.
        unsafe {
            Ok(Self {
                nccl_get_version: load_nccl_sym(&lib, b"ncclGetVersion\0")?,
                nccl_get_unique_id: load_nccl_sym(&lib, b"ncclGetUniqueId\0").ok(),
                nccl_comm_init_all: load_nccl_sym(&lib, b"ncclCommInitAll\0")?,
                nccl_comm_init_rank: load_nccl_sym(&lib, b"ncclCommInitRank\0").ok(),
                nccl_comm_destroy: load_nccl_sym(&lib, b"ncclCommDestroy\0")?,
                nccl_group_start: load_nccl_sym(&lib, b"ncclGroupStart\0")?,
                nccl_group_end: load_nccl_sym(&lib, b"ncclGroupEnd\0")?,
                nccl_all_reduce: load_nccl_sym(&lib, b"ncclAllReduce\0")?,
                nccl_all_gather: load_nccl_sym(&lib, b"ncclAllGather\0")?,
                nccl_reduce_scatter: load_nccl_sym(&lib, b"ncclReduceScatter\0")?,
                _lib: lib,
            })
        }
    }

    pub fn version(&self) -> CoreResult<i32> {
        let mut v: c_int = 0;
        // SAFETY: `&mut v` is a valid `c_int` pointer.
        let rc = unsafe { (self.nccl_get_version)(&mut v) };
        if rc != NCCL_SUCCESS {
            return Err(CoreError::Unsupported("ncclGetVersion failed"));
        }
        Ok(v)
    }

    /// Generates a fresh 128-byte NCCL bootstrap token via `ncclGetUniqueId` for multi-node init.
    pub fn get_unique_id(&self) -> CoreResult<NcclUniqueId> {
        let get_uid = self.nccl_get_unique_id.ok_or(CoreError::Unsupported(
            "ncclGetUniqueId symbol unavailable in loaded NCCL library",
        ))?;
        let mut uid = NcclUniqueId {
            internal: [0_u8; NcclUniqueId::BYTE_LEN],
        };
        // SAFETY: `&mut uid` is a valid 128-byte `ncclUniqueId` out-pointer.
        let rc = unsafe { get_uid(&mut uid) };
        if rc != NCCL_SUCCESS {
            return Err(CoreError::Unsupported("ncclGetUniqueId failed"));
        }
        Ok(uid)
    }

    #[must_use]
    pub const fn has_unique_id_bootstrap(&self) -> bool {
        self.nccl_get_unique_id.is_some() && self.nccl_comm_init_rank.is_some()
    }
}

/// Multi-GPU NCCL communicator group created via `ncclCommInitAll` (single-process multi-GPU)
/// or `ncclCommInitRank` (multi-process / multi-node bootstrap with `NcclUniqueId`).
pub struct NcclCommGroup {
    lib: Arc<DynamicNcclLibrary>,
    comms: Vec<usize>,
    logical_world_size: usize,
    rank_ids: Vec<usize>,
}

impl NcclCommGroup {
    pub fn init_all(lib: Arc<DynamicNcclLibrary>, world_size: usize) -> CoreResult<Self> {
        if world_size == 0 {
            return Err(CoreError::Config("NCCL world_size must be >= 1"));
        }
        let devs: Vec<c_int> = (0..world_size as c_int).collect();
        let mut comms = vec![0_usize; world_size];
        // SAFETY: `comms` and `devs` both have length `world_size`.
        let rc = unsafe {
            (lib.nccl_comm_init_all)(comms.as_mut_ptr(), world_size as c_int, devs.as_ptr())
        };
        if rc != NCCL_SUCCESS {
            return Err(CoreError::Unsupported("ncclCommInitAll failed"));
        }
        Ok(Self {
            lib,
            comms,
            logical_world_size: world_size,
            rank_ids: (0..world_size).collect(),
        })
    }

    /// Initializes a single-process rank communicator in a multi-process / multi-node NCCL world
    /// via `ncclCommInitRank(comm, world_size, unique_id, rank)`.
    pub fn init_rank_with_unique_id(
        lib: Arc<DynamicNcclLibrary>,
        world_size: usize,
        rank: usize,
        unique_id: NcclUniqueId,
    ) -> CoreResult<Self> {
        if world_size == 0 {
            return Err(CoreError::Config("NCCL world_size must be >= 1"));
        }
        if rank >= world_size {
            return Err(CoreError::Config("NCCL rank must be < world_size"));
        }
        let init_rank = lib.nccl_comm_init_rank.ok_or(CoreError::Unsupported(
            "ncclCommInitRank symbol unavailable in loaded NCCL library",
        ))?;
        let mut comm: usize = 0;
        // SAFETY: `&mut comm` receives the initialized `ncclComm_t` handle; `unique_id` matches `ncclUniqueId` ABI.
        let rc = unsafe { init_rank(&mut comm, world_size as c_int, unique_id, rank as c_int) };
        if rc != NCCL_SUCCESS || comm == 0 {
            return Err(CoreError::Unsupported("ncclCommInitRank failed"));
        }
        Ok(Self {
            lib,
            comms: vec![comm],
            logical_world_size: world_size,
            rank_ids: vec![rank],
        })
    }

    #[must_use]
    pub const fn world_size(&self) -> usize {
        self.logical_world_size
    }

    #[must_use]
    pub fn local_rank_count(&self) -> usize {
        self.comms.len()
    }

    #[allow(clippy::too_many_arguments)]
    fn grouped_device_all_reduce_typed<F>(
        &self,
        send_device_ptrs: &[u64],
        recv_device_ptrs: &[u64],
        count: usize,
        datatype: c_int,
        op: c_int,
        per_rank_streams: &[usize],
        err_msg: &'static str,
        mut bind_rank_ctx: F,
    ) -> CoreResult<()>
    where
        F: FnMut(usize) -> CoreResult<()>,
    {
        let n_local = self.comms.len();
        if send_device_ptrs.len() != n_local
            || recv_device_ptrs.len() != n_local
            || per_rank_streams.len() != n_local
        {
            return Err(CoreError::InvalidLayout(
                "device pointer or stream count != local communicator count",
            ));
        }
        if count == 0 {
            return Ok(());
        }
        if send_device_ptrs.contains(&0) || recv_device_ptrs.contains(&0) {
            return Err(CoreError::InvalidLayout(
                "null CUDA device pointer rejected before ncclAllReduce",
            ));
        }
        // SAFETY: Caller supplies live per-rank CUDA device pointers and per-rank streams.
        unsafe {
            if (self.lib.nccl_group_start)() != NCCL_SUCCESS {
                return Err(CoreError::Unsupported("ncclGroupStart failed"));
            }
            for r in 0..n_local {
                if let Err(e) = bind_rank_ctx(r) {
                    let _ = (self.lib.nccl_group_end)();
                    return Err(e);
                }
                let rc = (self.lib.nccl_all_reduce)(
                    send_device_ptrs[r] as *const c_void,
                    recv_device_ptrs[r] as *mut c_void,
                    count,
                    datatype,
                    op,
                    self.comms[r],
                    per_rank_streams[r],
                );
                if rc != NCCL_SUCCESS {
                    let _ = (self.lib.nccl_group_end)();
                    return Err(CoreError::Unsupported(err_msg));
                }
            }
            if (self.lib.nccl_group_end)() != NCCL_SUCCESS {
                return Err(CoreError::Unsupported("ncclGroupEnd failed"));
            }
        }
        Ok(())
    }

    /// Executes grouped `ncclAllReduce(SUM, FP32)` over true per-rank GPU device pointers and
    /// per-rank CUDA streams (`R19`, `S-19`: never passes Rust host `Vec` pointers as GPU memory).
    pub fn grouped_device_all_reduce_sum_f32(
        &self,
        send_device_ptrs: &[u64],
        recv_device_ptrs: &[u64],
        count: usize,
        per_rank_streams: &[usize],
    ) -> CoreResult<()> {
        self.grouped_device_all_reduce_sum_f32_with_ctx(
            send_device_ptrs,
            recv_device_ptrs,
            count,
            per_rank_streams,
            |_| Ok(()),
        )
    }

    /// Variant of [`Self::grouped_device_all_reduce_sum_f32`] that invokes `bind_rank_ctx(r)`
    /// before enqueueing rank `r`'s `ncclAllReduce` inside the NCCL group (required by live
    /// NVIDIA `libnccl.so.2` when one host thread drives multiple GPU primary contexts).
    pub fn grouped_device_all_reduce_sum_f32_with_ctx<F>(
        &self,
        send_device_ptrs: &[u64],
        recv_device_ptrs: &[u64],
        count: usize,
        per_rank_streams: &[usize],
        bind_rank_ctx: F,
    ) -> CoreResult<()>
    where
        F: FnMut(usize) -> CoreResult<()>,
    {
        self.grouped_device_all_reduce_typed(
            send_device_ptrs,
            recv_device_ptrs,
            count,
            NCCL_TYPE_FLOAT32,
            NCCL_OP_SUM,
            per_rank_streams,
            "ncclAllReduce(device, SUM, FP32) failed",
            bind_rank_ctx,
        )
    }

    /// Executes grouped `ncclAllReduce(SUM, FP64)` over true per-rank GPU device pointers for exact
    /// FP64 global token denominator (`D_global`) and loss sum reduction across GPUs.
    pub fn grouped_device_all_reduce_sum_f64(
        &self,
        send_device_ptrs: &[u64],
        recv_device_ptrs: &[u64],
        count: usize,
        per_rank_streams: &[usize],
    ) -> CoreResult<()> {
        self.grouped_device_all_reduce_sum_f64_with_ctx(
            send_device_ptrs,
            recv_device_ptrs,
            count,
            per_rank_streams,
            |_| Ok(()),
        )
    }

    /// Variant of [`Self::grouped_device_all_reduce_sum_f64`] binding per-rank CUDA context before enqueue.
    pub fn grouped_device_all_reduce_sum_f64_with_ctx<F>(
        &self,
        send_device_ptrs: &[u64],
        recv_device_ptrs: &[u64],
        count: usize,
        per_rank_streams: &[usize],
        bind_rank_ctx: F,
    ) -> CoreResult<()>
    where
        F: FnMut(usize) -> CoreResult<()>,
    {
        self.grouped_device_all_reduce_typed(
            send_device_ptrs,
            recv_device_ptrs,
            count,
            NCCL_TYPE_FLOAT64,
            NCCL_OP_SUM,
            per_rank_streams,
            "ncclAllReduce(device, SUM, FP64) failed",
            bind_rank_ctx,
        )
    }

    /// Executes grouped `ncclAllReduce(MIN, UINT32, count=1)` over true per-rank GPU device
    /// pointers for `N09` two-phase pre-/post-reduction unanimous finiteness voting across GPUs.
    pub fn grouped_device_all_reduce_min_u32(
        &self,
        send_device_ptrs: &[u64],
        recv_device_ptrs: &[u64],
        per_rank_streams: &[usize],
    ) -> CoreResult<()> {
        self.grouped_device_all_reduce_min_u32_with_ctx(
            send_device_ptrs,
            recv_device_ptrs,
            per_rank_streams,
            |_| Ok(()),
        )
    }

    /// Variant of [`Self::grouped_device_all_reduce_min_u32`] binding per-rank CUDA context before enqueue.
    pub fn grouped_device_all_reduce_min_u32_with_ctx<F>(
        &self,
        send_device_ptrs: &[u64],
        recv_device_ptrs: &[u64],
        per_rank_streams: &[usize],
        bind_rank_ctx: F,
    ) -> CoreResult<()>
    where
        F: FnMut(usize) -> CoreResult<()>,
    {
        self.grouped_device_all_reduce_typed(
            send_device_ptrs,
            recv_device_ptrs,
            1,
            NCCL_TYPE_UINT32,
            NCCL_OP_MIN,
            per_rank_streams,
            "ncclAllReduce(device, MIN, u32) failed",
            bind_rank_ctx,
        )
    }

    /// Executes grouped `ncclAllReduce(SUM, FP32)` across all ranks in this group on `raw_streams`.
    pub fn grouped_all_reduce_sum_f32(
        &self,
        per_rank_inputs: &[Vec<f32>],
        raw_stream: usize,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let ws = self.comms.len();
        if per_rank_inputs.len() != ws {
            return Err(CoreError::InvalidLayout(
                "per_rank_inputs length != world_size",
            ));
        }
        let len = per_rank_inputs[0].len();
        if per_rank_inputs.iter().any(|v| v.len() != len) {
            return Err(CoreError::InvalidLayout(
                "mismatched tensor length across NCCL ranks",
            ));
        }
        let mut outputs: Vec<Vec<f32>> = (0..ws).map(|_| vec![0.0_f32; len]).collect();

        // SAFETY: Grouped `ncclGroupStart` -> per-rank `ncclAllReduce` -> `ncclGroupEnd` over live buffers.
        unsafe {
            if (self.lib.nccl_group_start)() != NCCL_SUCCESS {
                return Err(CoreError::Unsupported("ncclGroupStart failed"));
            }
            for r in 0..ws {
                let rc = (self.lib.nccl_all_reduce)(
                    per_rank_inputs[r].as_ptr().cast(),
                    outputs[r].as_mut_ptr().cast(),
                    len,
                    NCCL_TYPE_FLOAT32,
                    NCCL_OP_SUM,
                    self.comms[r],
                    raw_stream,
                );
                if rc != NCCL_SUCCESS {
                    let _ = (self.lib.nccl_group_end)();
                    return Err(CoreError::Unsupported("ncclAllReduce failed"));
                }
            }
            if (self.lib.nccl_group_end)() != NCCL_SUCCESS {
                return Err(CoreError::Unsupported("ncclGroupEnd failed"));
            }
        }
        Ok(outputs)
    }

    /// Returns a rank-bound `CollectiveCommunicator` handle for single-rank or peer-synced execution.
    #[must_use]
    pub fn rank_handle(&self, local_idx: usize, raw_stream: usize) -> NcclRankCommunicator {
        NcclRankCommunicator {
            lib: Arc::clone(&self.lib),
            comm: self.comms[local_idx],
            rank: self.rank_ids[local_idx],
            world_size: self.logical_world_size,
            raw_stream,
        }
    }
}

impl Drop for NcclCommGroup {
    fn drop(&mut self) {
        for &c in &self.comms {
            if c != 0 {
                // SAFETY: Each `c` was initialized by `ncclCommInitAll`.
                unsafe {
                    let _ = (self.lib.nccl_comm_destroy)(c);
                }
            }
        }
    }
}

pub struct NcclRankCommunicator {
    lib: Arc<DynamicNcclLibrary>,
    comm: usize,
    rank: usize,
    world_size: usize,
    raw_stream: usize,
}

impl CollectiveCommunicator for NcclRankCommunicator {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let mut out = vec![0.0_f32; local.len()];
        // SAFETY: `local` and `out` have exact length `local.len()`.
        let rc = unsafe {
            (self.lib.nccl_all_reduce)(
                local.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                local.len(),
                NCCL_TYPE_FLOAT32,
                NCCL_OP_SUM,
                self.comm,
                self.raw_stream,
            )
        };
        if rc != NCCL_SUCCESS {
            return Err(CoreError::Unsupported("ncclAllReduce(FP32) failed"));
        }
        Ok(out)
    }

    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        let mut out = vec![0.0_f64; local.len()];
        // SAFETY: `local` and `out` have exact length `local.len()`.
        let rc = unsafe {
            (self.lib.nccl_all_reduce)(
                local.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                local.len(),
                NCCL_TYPE_FLOAT64,
                NCCL_OP_SUM,
                self.comm,
                self.raw_stream,
            )
        };
        if rc != NCCL_SUCCESS {
            return Err(CoreError::Unsupported("ncclAllReduce(FP64) failed"));
        }
        Ok(out)
    }

    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        let mut out: u32 = 0;
        // SAFETY: Single `u32` scalar reduction (`NCCL_OP_MIN`) for post-reduction finiteness voting!
        let rc = unsafe {
            (self.lib.nccl_all_reduce)(
                (&raw const local).cast(),
                (&raw mut out).cast(),
                1,
                NCCL_TYPE_UINT32,
                NCCL_OP_MIN,
                self.comm,
                self.raw_stream,
            )
        };
        if rc != NCCL_SUCCESS {
            return Err(CoreError::Unsupported("ncclAllReduce(MIN, u32) failed"));
        }
        Ok(out)
    }

    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let mut out = vec![0.0_f32; local.len() * self.world_size];
        // SAFETY: `out` is sized `local.len() * self.world_size` per NCCL `sendcount` contract.
        let rc = unsafe {
            (self.lib.nccl_all_gather)(
                local.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                local.len(),
                NCCL_TYPE_FLOAT32,
                self.comm,
                self.raw_stream,
            )
        };
        if rc != NCCL_SUCCESS {
            return Err(CoreError::Unsupported("ncclAllGather(FP32) failed"));
        }
        Ok(out)
    }

    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        if full.len() % self.world_size != 0 {
            return Err(CoreError::InvalidLayout(
                "ncclReduceScatter input length not divisible by world_size",
            ));
        }
        let recv_count = full.len() / self.world_size;
        let mut out = vec![0.0_f32; recv_count];
        // SAFETY: `full` has `recv_count * world_size` floats and `out` has `recv_count` floats.
        let rc = unsafe {
            (self.lib.nccl_reduce_scatter)(
                full.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                recv_count,
                NCCL_TYPE_FLOAT32,
                NCCL_OP_SUM,
                self.comm,
                self.raw_stream,
            )
        };
        if rc != NCCL_SUCCESS {
            return Err(CoreError::Unsupported("ncclReduceScatter(FP32) failed"));
        }
        Ok(out)
    }
}
