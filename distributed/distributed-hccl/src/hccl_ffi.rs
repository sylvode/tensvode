//! Zero-SDK dynamic `dlopen` / `dlsym` FFI bindings for Huawei Ascend HCCL (`libhccl.so` /
//! `TV_HCCL_LIB`), resolving `HcclGetRootInfo`, `HcclCommInitRootInfo`, `HcclCommDestroy`,
//! `HcclAllReduce`, `HcclAllGather`, `HcclReduceScatter`, and `HcclBroadcast` at runtime.

#![allow(unsafe_code)]

use core::ffi::{c_int, c_void};
use std::path::Path;
use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

pub const HCCL_SUCCESS: c_int = 0;
pub const HCCL_ROOT_INFO_BYTES: usize = 4108;
pub const HCCL_DATA_TYPE_FP32: c_int = 4;
pub const HCCL_DATA_TYPE_UINT32: c_int = 9;
pub const HCCL_DATA_TYPE_FP64: c_int = 10;
pub const HCCL_REDUCE_SUM: c_int = 0;
pub const HCCL_REDUCE_MIN: c_int = 3;

/// Opaque root-rank bootstrap descriptor exchanged via `HcclGetRootInfo` / `HcclCommInitRootInfo`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HcclRootInfo {
    pub internal: [u8; HCCL_ROOT_INFO_BYTES],
}

impl Default for HcclRootInfo {
    fn default() -> Self {
        Self {
            internal: [0_u8; HCCL_ROOT_INFO_BYTES],
        }
    }
}

impl core::fmt::Debug for HcclRootInfo {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HcclRootInfo")
            .field("bytes", &HCCL_ROOT_INFO_BYTES)
            .finish()
    }
}

fn check_hccl(rc: c_int, msg: &'static str) -> CoreResult<()> {
    if rc == HCCL_SUCCESS {
        Ok(())
    } else {
        Err(CoreError::Unsupported(msg))
    }
}

fn validate_rank_slices(ws: usize, per_rank: &[Vec<f32>]) -> CoreResult<usize> {
    if per_rank.len() != ws {
        return Err(CoreError::InvalidLayout(
            "per_rank buffer count != world_size",
        ));
    }
    let len = per_rank[0].len();
    if per_rank.iter().any(|v| v.len() != len) {
        return Err(CoreError::InvalidLayout(
            "mismatched tensor length across HCCL ranks",
        ));
    }
    Ok(len)
}

#[cfg(unix)]
mod loader {
    use super::*;
    use core::ffi::c_char;

    type GetRootInfoFn = unsafe extern "C" fn(*mut HcclRootInfo) -> c_int;
    type CommInitFn =
        unsafe extern "C" fn(u32, *const HcclRootInfo, u32, *mut *mut c_void) -> c_int;
    type CommDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type AllReduceFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u64,
        c_int,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int;
    type AllGatherFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u64,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int;
    type ReduceScatterFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u64,
        c_int,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int;
    type BroadcastFn =
        unsafe extern "C" fn(*mut c_void, u64, c_int, u32, *mut c_void, *mut c_void) -> c_int;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    #[cfg(target_os = "macos")]
    const RTLD_NOW_LOCAL: c_int = 0x2 | 0x4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_NOW_LOCAL: c_int = 0x2;

    unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> CoreResult<T> {
        // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
        let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
        if ptr.is_null() {
            return Err(CoreError::Unsupported("missing required HCCL C ABI symbol"));
        }
        // SAFETY: `T` is a C function pointer with identical layout to `*mut c_void`.
        Ok(unsafe { core::mem::transmute_copy(&ptr) })
    }

    /// Dynamically loaded Huawei Ascend HCCL C ABI dispatch table (`libhccl.so`).
    pub struct DynamicHcclLibrary {
        lib_handle: *mut c_void,
        loaded_path: String,
        hccl_get_root_info: GetRootInfoFn,
        hccl_comm_init_root_info: CommInitFn,
        hccl_comm_destroy: CommDestroyFn,
        hccl_all_reduce: AllReduceFn,
        hccl_all_gather: AllGatherFn,
        hccl_reduce_scatter: ReduceScatterFn,
        hccl_broadcast: BroadcastFn,
    }

    // SAFETY: `dlopen` handle and resolved C function pointers are immutable after construction.
    unsafe impl Send for DynamicHcclLibrary {}
    // SAFETY: HCCL C entry points are thread-safe and all fields are immutable after construction.
    unsafe impl Sync for DynamicHcclLibrary {}

    impl Drop for DynamicHcclLibrary {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                // SAFETY: `lib_handle` was returned by `dlopen` and is closed once here.
                let _ = unsafe { dlclose(self.lib_handle) };
                self.lib_handle = core::ptr::null_mut();
            }
        }
    }

    impl core::fmt::Debug for DynamicHcclLibrary {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("DynamicHcclLibrary")
                .field("loaded_path", &self.loaded_path)
                .finish()
        }
    }

    impl DynamicHcclLibrary {
        pub fn open_system_or_env() -> CoreResult<Self> {
            if let Ok(custom) = std::env::var("TV_HCCL_LIB") {
                let trimmed = custom.trim();
                if !trimmed.is_empty() {
                    return Self::open_from_path(Path::new(trimmed));
                }
            }
            let mut candidates: Vec<String> = std::env::var("ASCEND_TOOLKIT_HOME")
                .ok()
                .map(|h| h.trim().trim_end_matches('/').to_string())
                .filter(|h| !h.is_empty())
                .map(|h| format!("{h}/lib64/libhccl.so"))
                .into_iter()
                .collect();
            for p in [
                "/usr/local/Ascend/ascend-toolkit/latest/lib64/libhccl.so",
                "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/libhccl.so",
                "/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/lib64/libhccl.so",
                "libhccl.so",
            ] {
                candidates.push(p.to_string());
            }
            for cand in candidates {
                if let Ok(lib) = Self::open_from_path(Path::new(&cand)) {
                    return Ok(lib);
                }
            }
            Err(CoreError::Unsupported(
                "libhccl.so not present on this host",
            ))
        }

        pub fn open_from_path(path: &Path) -> CoreResult<Self> {
            let path_str = path
                .to_str()
                .ok_or(CoreError::Config("non-UTF-8 HCCL library path"))?;
            let c_path = std::ffi::CString::new(path_str)
                .map_err(|_| CoreError::Config("HCCL library path contains interior NUL"))?;
            // SAFETY: `c_path` is a valid NUL-terminated path passed to POSIX `dlopen`.
            let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW_LOCAL) };
            if handle.is_null() {
                return Err(CoreError::Unsupported(
                    "unable to dlopen HCCL shared library",
                ));
            }
            let res = (|| -> CoreResult<Self> {
                // SAFETY: Symbol names match the stable Huawei CANN `hccl.h` C ABI.
                unsafe {
                    Ok(Self {
                        lib_handle: handle,
                        loaded_path: path.display().to_string(),
                        hccl_get_root_info: load_sym(handle, b"HcclGetRootInfo\0")?,
                        hccl_comm_init_root_info: load_sym(handle, b"HcclCommInitRootInfo\0")?,
                        hccl_comm_destroy: load_sym(handle, b"HcclCommDestroy\0")?,
                        hccl_all_reduce: load_sym(handle, b"HcclAllReduce\0")?,
                        hccl_all_gather: load_sym(handle, b"HcclAllGather\0")?,
                        hccl_reduce_scatter: load_sym(handle, b"HcclReduceScatter\0")?,
                        hccl_broadcast: load_sym(handle, b"HcclBroadcast\0")?,
                    })
                }
            })();
            if res.is_err() {
                // SAFETY: Close `handle` when symbol resolution fails before ownership transfers.
                let _ = unsafe { dlclose(handle) };
            }
            res
        }

        #[must_use]
        pub fn loaded_path(&self) -> &str {
            &self.loaded_path
        }

        pub fn get_root_info(&self) -> CoreResult<HcclRootInfo> {
            let mut info = HcclRootInfo::default();
            // SAFETY: `&raw mut info` points to a valid `HcclRootInfo` buffer.
            check_hccl(
                unsafe { (self.hccl_get_root_info)(&raw mut info) },
                "HcclGetRootInfo failed",
            )?;
            Ok(info)
        }

        pub(super) fn init_comm(
            &self,
            ws: u32,
            info: &HcclRootInfo,
            rank: u32,
        ) -> CoreResult<usize> {
            let mut raw_comm: *mut c_void = core::ptr::null_mut();
            // SAFETY: `info` and `&raw mut raw_comm` are valid pointers matching `HcclCommInitRootInfo`.
            let rc = unsafe {
                (self.hccl_comm_init_root_info)(ws, &raw const *info, rank, &raw mut raw_comm)
            };
            if rc != HCCL_SUCCESS || raw_comm.is_null() {
                return Err(CoreError::Unsupported("HcclCommInitRootInfo failed"));
            }
            Ok(raw_comm as usize)
        }

        pub(super) fn destroy_comm(&self, comm: usize) {
            if comm != 0 {
                // SAFETY: `comm` was returned by `HcclCommInitRootInfo`.
                let _ = unsafe { (self.hccl_comm_destroy)(comm as *mut c_void) };
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn raw_all_reduce(
            &self,
            send: *mut c_void,
            recv: *mut c_void,
            count: u64,
            dtype: c_int,
            op: c_int,
            comm: usize,
            stream: usize,
        ) -> c_int {
            // SAFETY: Caller guarantees valid buffers and element count matching `dtype`.
            unsafe {
                (self.hccl_all_reduce)(
                    send,
                    recv,
                    count,
                    dtype,
                    op,
                    comm as *mut c_void,
                    stream as *mut c_void,
                )
            }
        }
        pub(super) unsafe fn raw_all_gather(
            &self,
            send: *mut c_void,
            recv: *mut c_void,
            send_count: u64,
            dtype: c_int,
            comm: usize,
            stream: usize,
        ) -> c_int {
            // SAFETY: Caller guarantees valid buffers matching `send_count * world_size`.
            unsafe {
                (self.hccl_all_gather)(
                    send,
                    recv,
                    send_count,
                    dtype,
                    comm as *mut c_void,
                    stream as *mut c_void,
                )
            }
        }
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn raw_reduce_scatter(
            &self,
            send: *mut c_void,
            recv: *mut c_void,
            recv_count: u64,
            dtype: c_int,
            op: c_int,
            comm: usize,
            stream: usize,
        ) -> c_int {
            // SAFETY: Caller guarantees valid buffers matching `recv_count * world_size`.
            unsafe {
                (self.hccl_reduce_scatter)(
                    send,
                    recv,
                    recv_count,
                    dtype,
                    op,
                    comm as *mut c_void,
                    stream as *mut c_void,
                )
            }
        }
        pub(super) unsafe fn raw_broadcast(
            &self,
            buf: *mut c_void,
            count: u64,
            dtype: c_int,
            root: u32,
            comm: usize,
            stream: usize,
        ) -> c_int {
            // SAFETY: Caller guarantees `buf` holds `count` elements of `dtype`.
            unsafe {
                (self.hccl_broadcast)(
                    buf,
                    count,
                    dtype,
                    root,
                    comm as *mut c_void,
                    stream as *mut c_void,
                )
            }
        }
    }
}

#[cfg(not(unix))]
mod loader {
    use super::*;
    #[derive(Debug)]
    pub struct DynamicHcclLibrary;
    impl DynamicHcclLibrary {
        pub fn open_system_or_env() -> CoreResult<Self> {
            Err(CoreError::Unsupported("HCCL dlopen requires Unix"))
        }
        pub fn open_from_path(_: &Path) -> CoreResult<Self> {
            Err(CoreError::Unsupported("HCCL dlopen requires Unix"))
        }
        #[must_use]
        pub fn loaded_path(&self) -> &str {
            ""
        }
        pub fn get_root_info(&self) -> CoreResult<HcclRootInfo> {
            Err(CoreError::Unsupported("HCCL dlopen requires Unix"))
        }
        pub(super) fn init_comm(&self, _: u32, _: &HcclRootInfo, _: u32) -> CoreResult<usize> {
            Err(CoreError::Unsupported("HCCL dlopen requires Unix"))
        }
        pub(super) fn destroy_comm(&self, _: usize) {}
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn raw_all_reduce(
            &self,
            _: *mut c_void,
            _: *mut c_void,
            _: u64,
            _: c_int,
            _: c_int,
            _: usize,
            _: usize,
        ) -> c_int {
            1
        }
        pub(super) unsafe fn raw_all_gather(
            &self,
            _: *mut c_void,
            _: *mut c_void,
            _: u64,
            _: c_int,
            _: usize,
            _: usize,
        ) -> c_int {
            1
        }
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn raw_reduce_scatter(
            &self,
            _: *mut c_void,
            _: *mut c_void,
            _: u64,
            _: c_int,
            _: c_int,
            _: usize,
            _: usize,
        ) -> c_int {
            1
        }
        pub(super) unsafe fn raw_broadcast(
            &self,
            _: *mut c_void,
            _: u64,
            _: c_int,
            _: u32,
            _: usize,
            _: usize,
        ) -> c_int {
            1
        }
    }
}

pub use loader::DynamicHcclLibrary;

/// Multi-NPU HCCL communicator group initialized via `HcclGetRootInfo` + `HcclCommInitRootInfo`.
pub struct HcclCommGroup {
    lib: Arc<DynamicHcclLibrary>,
    root_info: HcclRootInfo,
    comms: Vec<usize>,
}

impl HcclCommGroup {
    pub fn init_all(lib: Arc<DynamicHcclLibrary>, world_size: usize) -> CoreResult<Self> {
        if world_size == 0 {
            return Err(CoreError::Config("HCCL world_size must be >= 1"));
        }
        let world_u32 = u32::try_from(world_size)
            .map_err(|_| CoreError::Config("HCCL world_size exceeds u32::MAX"))?;
        let root_info = lib.get_root_info()?;
        let mut comms = Vec::with_capacity(world_size);
        for rank in 0..world_u32 {
            match lib.init_comm(world_u32, &root_info, rank) {
                Ok(comm) => comms.push(comm),
                Err(err) => {
                    for &c in &comms {
                        lib.destroy_comm(c);
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            lib,
            root_info,
            comms,
        })
    }

    #[must_use]
    pub fn world_size(&self) -> usize {
        self.comms.len()
    }

    #[must_use]
    pub const fn root_info(&self) -> &HcclRootInfo {
        &self.root_info
    }

    pub fn grouped_all_reduce_sum_f32(
        &self,
        inputs: &[Vec<f32>],
        stream: usize,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let ws = self.comms.len();
        let len = validate_rank_slices(ws, inputs)?;
        let mut out: Vec<Vec<f32>> = (0..ws).map(|_| vec![0.0_f32; len]).collect();
        for r in 0..ws {
            // SAFETY: `inputs[r]` and `out[r]` both hold `len` `f32` values.
            let rc = unsafe {
                self.lib.raw_all_reduce(
                    inputs[r].as_ptr().cast_mut().cast(),
                    out[r].as_mut_ptr().cast(),
                    len as u64,
                    HCCL_DATA_TYPE_FP32,
                    HCCL_REDUCE_SUM,
                    self.comms[r],
                    stream,
                )
            };
            check_hccl(rc, "HcclAllReduce failed")?;
        }
        Ok(out)
    }

    pub fn grouped_all_gather_f32(
        &self,
        inputs: &[Vec<f32>],
        stream: usize,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let ws = self.comms.len();
        let chunk = validate_rank_slices(ws, inputs)?;
        let mut out: Vec<Vec<f32>> = (0..ws).map(|_| vec![0.0_f32; chunk * ws]).collect();
        for r in 0..ws {
            // SAFETY: `inputs[r]` has `chunk` floats and `out[r]` has `chunk * ws`.
            let rc = unsafe {
                self.lib.raw_all_gather(
                    inputs[r].as_ptr().cast_mut().cast(),
                    out[r].as_mut_ptr().cast(),
                    chunk as u64,
                    HCCL_DATA_TYPE_FP32,
                    self.comms[r],
                    stream,
                )
            };
            check_hccl(rc, "HcclAllGather failed")?;
        }
        Ok(out)
    }

    pub fn grouped_reduce_scatter_sum_f32(
        &self,
        inputs: &[Vec<f32>],
        stream: usize,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let ws = self.comms.len();
        let full_len = validate_rank_slices(ws, inputs)?;
        if full_len % ws != 0 {
            return Err(CoreError::InvalidLayout(
                "HcclReduceScatter length not divisible by world_size",
            ));
        }
        let recv_count = full_len / ws;
        let mut out: Vec<Vec<f32>> = (0..ws).map(|_| vec![0.0_f32; recv_count]).collect();
        for r in 0..ws {
            // SAFETY: `inputs[r]` has `recv_count * ws` floats and `out[r]` has `recv_count`.
            let rc = unsafe {
                self.lib.raw_reduce_scatter(
                    inputs[r].as_ptr().cast_mut().cast(),
                    out[r].as_mut_ptr().cast(),
                    recv_count as u64,
                    HCCL_DATA_TYPE_FP32,
                    HCCL_REDUCE_SUM,
                    self.comms[r],
                    stream,
                )
            };
            check_hccl(rc, "HcclReduceScatter failed")?;
        }
        Ok(out)
    }

    pub fn grouped_broadcast_f32(
        &self,
        buffers: &mut [Vec<f32>],
        root: u32,
        stream: usize,
    ) -> CoreResult<()> {
        let ws = self.comms.len();
        if (root as usize) >= ws {
            return Err(CoreError::Config("HcclBroadcast root rank out of range"));
        }
        let len = validate_rank_slices(ws, buffers)?;
        for (r, buf) in buffers.iter_mut().enumerate() {
            // SAFETY: `buf` has exact length `len` for `HcclBroadcast`.
            let rc = unsafe {
                self.lib.raw_broadcast(
                    buf.as_mut_ptr().cast(),
                    len as u64,
                    HCCL_DATA_TYPE_FP32,
                    root,
                    self.comms[r],
                    stream,
                )
            };
            check_hccl(rc, "HcclBroadcast failed")?;
        }
        Ok(())
    }

    #[must_use]
    pub fn rank_handle(&self, rank: usize, raw_stream: usize) -> HcclRankCommunicator {
        HcclRankCommunicator {
            lib: Arc::clone(&self.lib),
            comm: self.comms[rank],
            rank,
            world_size: self.comms.len(),
            raw_stream,
        }
    }
}

impl Drop for HcclCommGroup {
    fn drop(&mut self) {
        for &c in &self.comms {
            self.lib.destroy_comm(c);
        }
    }
}

/// Rank-bound Huawei Ascend HCCL communicator implementing `CollectiveCommunicator`.
pub struct HcclRankCommunicator {
    lib: Arc<DynamicHcclLibrary>,
    comm: usize,
    rank: usize,
    world_size: usize,
    raw_stream: usize,
}

impl HcclRankCommunicator {
    pub fn broadcast_f32(&self, buf: &mut [f32], root: u32) -> CoreResult<()> {
        if (root as usize) >= self.world_size {
            return Err(CoreError::Config("HcclBroadcast root rank out of range"));
        }
        // SAFETY: `buf` is valid for `buf.len()` `f32` elements.
        let rc = unsafe {
            self.lib.raw_broadcast(
                buf.as_mut_ptr().cast(),
                buf.len() as u64,
                HCCL_DATA_TYPE_FP32,
                root,
                self.comm,
                self.raw_stream,
            )
        };
        check_hccl(rc, "HcclBroadcast(FP32) failed")
    }
}

impl CollectiveCommunicator for HcclRankCommunicator {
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
            self.lib.raw_all_reduce(
                local.as_ptr().cast_mut().cast(),
                out.as_mut_ptr().cast(),
                local.len() as u64,
                HCCL_DATA_TYPE_FP32,
                HCCL_REDUCE_SUM,
                self.comm,
                self.raw_stream,
            )
        };
        check_hccl(rc, "HcclAllReduce(FP32) failed")?;
        Ok(out)
    }

    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        let mut out = vec![0.0_f64; local.len()];
        // SAFETY: `local` and `out` have exact length `local.len()`.
        let rc = unsafe {
            self.lib.raw_all_reduce(
                local.as_ptr().cast_mut().cast(),
                out.as_mut_ptr().cast(),
                local.len() as u64,
                HCCL_DATA_TYPE_FP64,
                HCCL_REDUCE_SUM,
                self.comm,
                self.raw_stream,
            )
        };
        check_hccl(rc, "HcclAllReduce(FP64) failed")?;
        Ok(out)
    }

    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        let mut in_val = local;
        let mut out: u32 = 0;
        // SAFETY: Single `u32` scalar reduction (`HCCL_REDUCE_MIN`) for finiteness voting.
        let rc = unsafe {
            self.lib.raw_all_reduce(
                (&raw mut in_val).cast(),
                (&raw mut out).cast(),
                1,
                HCCL_DATA_TYPE_UINT32,
                HCCL_REDUCE_MIN,
                self.comm,
                self.raw_stream,
            )
        };
        check_hccl(rc, "HcclAllReduce(MIN, u32) failed")?;
        Ok(out)
    }

    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let mut out = vec![0.0_f32; local.len() * self.world_size];
        // SAFETY: `out` is sized `local.len() * self.world_size` per HCCL `sendCount` contract.
        let rc = unsafe {
            self.lib.raw_all_gather(
                local.as_ptr().cast_mut().cast(),
                out.as_mut_ptr().cast(),
                local.len() as u64,
                HCCL_DATA_TYPE_FP32,
                self.comm,
                self.raw_stream,
            )
        };
        check_hccl(rc, "HcclAllGather(FP32) failed")?;
        Ok(out)
    }

    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        if full.len() % self.world_size != 0 {
            return Err(CoreError::InvalidLayout(
                "HcclReduceScatter input length not divisible by world_size",
            ));
        }
        let recv_count = full.len() / self.world_size;
        let mut out = vec![0.0_f32; recv_count];
        // SAFETY: `full` has `recv_count * world_size` floats and `out` has `recv_count` floats.
        let rc = unsafe {
            self.lib.raw_reduce_scatter(
                full.as_ptr().cast_mut().cast(),
                out.as_mut_ptr().cast(),
                recv_count as u64,
                HCCL_DATA_TYPE_FP32,
                HCCL_REDUCE_SUM,
                self.comm,
                self.raw_stream,
            )
        };
        check_hccl(rc, "HcclReduceScatter(FP32) failed")?;
        Ok(out)
    }
}
