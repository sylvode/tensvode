//! Runtime-loaded NVIDIA CUDA Driver API (`libcuda.so.1` / `nvcuda.dll` / `TV_CUDA_DRIVER_LIB`)
//! backed by `libloading` and `cudarc` dynamic symbol resolution so zero CUDA Toolkit headers/libraries
//! are needed at compile time.

#![allow(unsafe_code)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use libloading::Library;
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

use crate::{CudaDeviceProfile, CudaP2pLinkKind, CudaP2pTopology, SmVersion};

pub const CUDA_SUCCESS: c_int = 0;
pub const CUDA_ERROR_NOT_READY: c_int = 600;

type CuInitFn = unsafe extern "C" fn(c_uint) -> c_int;
type CuDriverGetVersionFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CuDeviceGetCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CuDeviceGetFn = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
type CuDeviceComputeCapabilityFn = unsafe extern "C" fn(*mut c_int, *mut c_int, c_int) -> c_int;
type CuDeviceTotalMemV2Fn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
type CuDeviceCanAccessPeerFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type CuMemAllocV2Fn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type CuMemFreeV2Fn = unsafe extern "C" fn(u64) -> c_int;
type CuMemcpyHtoDAsyncV2Fn = unsafe extern "C" fn(u64, *const c_void, usize, usize) -> c_int;
type CuMemcpyDtoHAsyncV2Fn = unsafe extern "C" fn(*mut c_void, u64, usize, usize) -> c_int;
type CuMemsetD8AsyncFn = unsafe extern "C" fn(u64, u8, usize, usize) -> c_int;
type CuStreamCreateFn = unsafe extern "C" fn(*mut usize, c_uint) -> c_int;
type CuStreamSynchronizeFn = unsafe extern "C" fn(usize) -> c_int;
type CuStreamWaitEventFn = unsafe extern "C" fn(usize, usize, c_uint) -> c_int;
type CuStreamDestroyV2Fn = unsafe extern "C" fn(usize) -> c_int;
type CuEventCreateFn = unsafe extern "C" fn(*mut usize, c_uint) -> c_int;
type CuEventRecordFn = unsafe extern "C" fn(usize, usize) -> c_int;
type CuEventQueryFn = unsafe extern "C" fn(usize) -> c_int;
type CuEventSynchronizeFn = unsafe extern "C" fn(usize) -> c_int;
type CuEventElapsedTimeFn = unsafe extern "C" fn(*mut f32, usize, usize) -> c_int;
type CuEventDestroyV2Fn = unsafe extern "C" fn(usize) -> c_int;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut usize, *const c_void) -> c_int;
type CuModuleGetFunctionFn = unsafe extern "C" fn(*mut usize, usize, *const c_char) -> c_int;
type CuModuleUnloadFn = unsafe extern "C" fn(usize) -> c_int;
type CuLaunchKernelFn = unsafe extern "C" fn(
    usize,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    usize,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
type CuGraphLaunchFn = unsafe extern "C" fn(usize, usize) -> c_int;
type CuDevicePrimaryCtxRetainFn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
type CuDevicePrimaryCtxReleaseV2Fn = unsafe extern "C" fn(c_int) -> c_int;
type CuCtxSetCurrentFn = unsafe extern "C" fn(usize) -> c_int;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type CuMemGetInfoV2Fn = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type CuMemcpyDtoDAsyncV2Fn = unsafe extern "C" fn(u64, u64, usize, usize) -> c_int;
type CuStreamBeginCaptureV2Fn = unsafe extern "C" fn(usize, c_uint) -> c_int;
type CuStreamEndCaptureFn = unsafe extern "C" fn(usize, *mut usize) -> c_int;
type CuGraphInstantiateWithFlagsFn = unsafe extern "C" fn(*mut usize, usize, u64) -> c_int;
type CuGraphDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CuGraphExecDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CuCtxEnablePeerAccessFn = unsafe extern "C" fn(usize, c_uint) -> c_int;
type CuMemcpyPeerAsyncFn = unsafe extern "C" fn(u64, usize, u64, usize, usize, usize) -> c_int;

/// Dynamically loaded CUDA Driver API table (`Send + Sync`, keeping `Library` alive for the table's lifetime).
pub struct DynamicCudaDriver {
    _lib: Library,
    loaded_path: String,
    cu_init: CuInitFn,
    cu_driver_get_version: CuDriverGetVersionFn,
    cu_device_get_count: CuDeviceGetCountFn,
    cu_device_get: CuDeviceGetFn,
    cu_device_compute_capability: CuDeviceComputeCapabilityFn,
    cu_device_total_mem_v2: CuDeviceTotalMemV2Fn,
    cu_device_can_access_peer: CuDeviceCanAccessPeerFn,
    cu_mem_alloc_v2: CuMemAllocV2Fn,
    cu_mem_free_v2: CuMemFreeV2Fn,
    cu_memcpy_htod_async_v2: CuMemcpyHtoDAsyncV2Fn,
    cu_memcpy_dtoh_async_v2: CuMemcpyDtoHAsyncV2Fn,
    cu_memset_d8_async: CuMemsetD8AsyncFn,
    cu_stream_create: CuStreamCreateFn,
    cu_stream_synchronize: CuStreamSynchronizeFn,
    cu_stream_wait_event: CuStreamWaitEventFn,
    cu_stream_destroy_v2: CuStreamDestroyV2Fn,
    cu_event_create: CuEventCreateFn,
    cu_event_record: CuEventRecordFn,
    cu_event_query: CuEventQueryFn,
    cu_event_synchronize: Option<CuEventSynchronizeFn>,
    cu_event_elapsed_time: Option<CuEventElapsedTimeFn>,
    cu_event_destroy_v2: CuEventDestroyV2Fn,
    cu_module_load_data: CuModuleLoadDataFn,
    cu_module_get_function: CuModuleGetFunctionFn,
    cu_module_unload: CuModuleUnloadFn,
    cu_launch_kernel: CuLaunchKernelFn,
    cu_graph_launch: CuGraphLaunchFn,
    cu_device_primary_ctx_retain: Option<CuDevicePrimaryCtxRetainFn>,
    cu_device_primary_ctx_release: Option<CuDevicePrimaryCtxReleaseV2Fn>,
    cu_ctx_set_current: Option<CuCtxSetCurrentFn>,
    cu_device_get_name: Option<CuDeviceGetNameFn>,
    cu_mem_get_info_v2: Option<CuMemGetInfoV2Fn>,
    cu_memcpy_dtod_async_v2: Option<CuMemcpyDtoDAsyncV2Fn>,
    cu_stream_begin_capture_v2: Option<CuStreamBeginCaptureV2Fn>,
    cu_stream_end_capture: Option<CuStreamEndCaptureFn>,
    cu_graph_instantiate_with_flags: Option<CuGraphInstantiateWithFlagsFn>,
    cu_graph_destroy: Option<CuGraphDestroyFn>,
    cu_graph_exec_destroy: Option<CuGraphExecDestroyFn>,
    cu_ctx_enable_peer_access: Option<CuCtxEnablePeerAccessFn>,
    cu_memcpy_peer_async: Option<CuMemcpyPeerAsyncFn>,
}

impl core::fmt::Debug for DynamicCudaDriver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicCudaDriver")
            .field("loaded_path", &self.loaded_path)
            .finish()
    }
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> CoreResult<T> {
    // SAFETY: Caller passes NUL-terminated CUDA C ABI symbol names matching `T`'s `extern "C"` signature,
    // and `_lib` outlives all function pointers stored inside `DynamicCudaDriver`.
    let sym = unsafe { lib.get::<T>(name) }
        .map_err(|_| CoreError::Unsupported("missing required CUDA Driver API symbol"))?;
    Ok(*sym)
}

impl DynamicCudaDriver {
    /// Loads `TV_CUDA_DRIVER_LIB` if set, otherwise probes standard `libcuda.so.1` / `nvcuda.dll` paths.
    pub fn open_system_or_env() -> CoreResult<Self> {
        if let Ok(custom) = std::env::var("TV_CUDA_DRIVER_LIB") {
            if !custom.trim().is_empty() {
                return Self::open_from_path(Path::new(&custom));
            }
        }
        let candidates = [
            "libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
            "nvcuda.dll",
        ];
        for cand in candidates {
            if let Ok(drv) = Self::open_from_path(Path::new(cand)) {
                return Ok(drv);
            }
        }
        Err(CoreError::Unsupported(
            "libcuda.so.1 not available on this host",
        ))
    }

    /// Dynamically opens a specific CUDA Driver shared library (or C11 test mock `.so`) and initializes `cuInit(0)`.
    pub fn open_from_path(path: &Path) -> CoreResult<Self> {
        // SAFETY: Loading a dynamic C shared library via `dlopen` and resolving standard CUDA Driver C ABI symbols.
        let lib = unsafe { Library::new(path) }
            .map_err(|_| CoreError::Unsupported("unable to dlopen CUDA driver shared library"))?;

        // SAFETY: Each symbol signature matches NVIDIA's stable CUDA Driver C ABI (`cuda.h`).
        let drv = unsafe {
            Self {
                loaded_path: path.display().to_string(),
                cu_init: load_sym(&lib, b"cuInit\0")?,
                cu_driver_get_version: load_sym(&lib, b"cuDriverGetVersion\0")?,
                cu_device_get_count: load_sym(&lib, b"cuDeviceGetCount\0")?,
                cu_device_get: load_sym(&lib, b"cuDeviceGet\0")?,
                cu_device_compute_capability: load_sym(&lib, b"cuDeviceComputeCapability\0")?,
                cu_device_total_mem_v2: load_sym(&lib, b"cuDeviceTotalMem_v2\0")?,
                cu_device_can_access_peer: load_sym(&lib, b"cuDeviceCanAccessPeer\0")?,
                cu_mem_alloc_v2: load_sym(&lib, b"cuMemAlloc_v2\0")?,
                cu_mem_free_v2: load_sym(&lib, b"cuMemFree_v2\0")?,
                cu_memcpy_htod_async_v2: load_sym(&lib, b"cuMemcpyHtoDAsync_v2\0")?,
                cu_memcpy_dtoh_async_v2: load_sym(&lib, b"cuMemcpyDtoHAsync_v2\0")?,
                cu_memset_d8_async: load_sym(&lib, b"cuMemsetD8Async\0")?,
                cu_stream_create: load_sym(&lib, b"cuStreamCreate\0")?,
                cu_stream_synchronize: load_sym(&lib, b"cuStreamSynchronize\0")?,
                cu_stream_wait_event: load_sym(&lib, b"cuStreamWaitEvent\0")?,
                cu_stream_destroy_v2: load_sym(&lib, b"cuStreamDestroy_v2\0")?,
                cu_event_create: load_sym(&lib, b"cuEventCreate\0")?,
                cu_event_record: load_sym(&lib, b"cuEventRecord\0")?,
                cu_event_query: load_sym(&lib, b"cuEventQuery\0")?,
                cu_event_synchronize: load_sym(&lib, b"cuEventSynchronize\0").ok(),
                cu_event_elapsed_time: load_sym(&lib, b"cuEventElapsedTime\0").ok(),
                cu_event_destroy_v2: load_sym(&lib, b"cuEventDestroy_v2\0")?,
                cu_module_load_data: load_sym(&lib, b"cuModuleLoadData\0")?,
                cu_module_get_function: load_sym(&lib, b"cuModuleGetFunction\0")?,
                cu_module_unload: load_sym(&lib, b"cuModuleUnload\0")?,
                cu_launch_kernel: load_sym(&lib, b"cuLaunchKernel\0")?,
                cu_graph_launch: load_sym(&lib, b"cuGraphLaunch\0")?,
                cu_device_primary_ctx_retain: load_sym(&lib, b"cuDevicePrimaryCtxRetain\0").ok(),
                cu_device_primary_ctx_release: load_sym(&lib, b"cuDevicePrimaryCtxRelease_v2\0")
                    .or_else(|_| load_sym(&lib, b"cuDevicePrimaryCtxRelease\0"))
                    .ok(),
                cu_ctx_set_current: load_sym(&lib, b"cuCtxSetCurrent\0").ok(),
                cu_device_get_name: load_sym(&lib, b"cuDeviceGetName\0").ok(),
                cu_mem_get_info_v2: load_sym(&lib, b"cuMemGetInfo_v2\0").ok(),
                cu_memcpy_dtod_async_v2: load_sym(&lib, b"cuMemcpyDtoDAsync_v2\0").ok(),
                cu_stream_begin_capture_v2: load_sym(&lib, b"cuStreamBeginCapture_v2\0")
                    .or_else(|_| load_sym(&lib, b"cuStreamBeginCapture\0"))
                    .ok(),
                cu_stream_end_capture: load_sym(&lib, b"cuStreamEndCapture\0").ok(),
                cu_graph_instantiate_with_flags: load_sym(&lib, b"cuGraphInstantiateWithFlags\0")
                    .ok(),
                cu_graph_destroy: load_sym(&lib, b"cuGraphDestroy\0").ok(),
                cu_graph_exec_destroy: load_sym(&lib, b"cuGraphExecDestroy\0").ok(),
                cu_ctx_enable_peer_access: load_sym(&lib, b"cuCtxEnablePeerAccess\0").ok(),
                cu_memcpy_peer_async: load_sym(&lib, b"cuMemcpyPeerAsync\0").ok(),
                _lib: lib,
            }
        };

        // SAFETY: `cuInit(0)` initializes the CUDA Driver runtime with flags = 0.
        let rc = unsafe { (drv.cu_init)(0) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuInit(0) returned non-zero CUDA driver status",
            });
        }
        Ok(drv)
    }

    #[must_use]
    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    pub fn driver_version(&self) -> CoreResult<i32> {
        let mut ver: c_int = 0;
        // SAFETY: `&mut ver` is a valid aligned `c_int` out-pointer.
        let rc = unsafe { (self.cu_driver_get_version)(&mut ver) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuDriverGetVersion failed",
            });
        }
        Ok(ver)
    }

    pub fn enumerate_device_profiles(&self) -> CoreResult<Vec<CudaDeviceProfile>> {
        let mut count: c_int = 0;
        // SAFETY: `&mut count` is a valid out-pointer.
        let rc = unsafe { (self.cu_device_get_count)(&mut count) };
        if rc != CUDA_SUCCESS || count <= 0 {
            return Err(CoreError::Unsupported("zero NVIDIA CUDA devices reported"));
        }
        let mut profiles = Vec::with_capacity(count as usize);
        for ordinal in 0..count {
            let mut dev: c_int = 0;
            let mut maj: c_int = 0;
            let mut min: c_int = 0;
            let mut total_bytes: usize = 0;
            // SAFETY: Valid stack pointers passed to `cuDeviceGet`, `cuDeviceComputeCapability`, `cuDeviceTotalMem_v2`.
            let ok = unsafe {
                (self.cu_device_get)(&mut dev, ordinal) == CUDA_SUCCESS
                    && (self.cu_device_compute_capability)(&mut maj, &mut min, dev) == CUDA_SUCCESS
                    && (self.cu_device_total_mem_v2)(&mut total_bytes, dev) == CUDA_SUCCESS
            };
            if !ok {
                return Err(CoreError::DeviceFault {
                    device: DeviceId(ordinal as u16),
                    reason: "failed to query CUDA SM version or total VRAM",
                });
            }
            let sm = SmVersion {
                major: u8::try_from(maj).unwrap_or(8),
                minor: u8::try_from(min).unwrap_or(0),
            };
            let vram_gib = (total_bytes / (1024 * 1024 * 1024)).max(1);
            let mut prof =
                CudaDeviceProfile::for_architecture(DeviceId(ordinal as u16), sm, vram_gib);
            prof.descriptor.total_memory.0 = total_bytes;
            if let Some(hw_name) = self.device_name(ordinal as usize) {
                prof.descriptor.name = format!("{hw_name} ({})", sm.sm_arch_tag());
            }
            profiles.push(prof);
        }
        Ok(profiles)
    }

    pub fn query_p2p_topology(&self, num_devices: usize) -> CoreResult<CudaP2pTopology> {
        let n = num_devices.max(1);
        let mut links = Vec::with_capacity(n * n);
        for src in 0..n {
            for dst in 0..n {
                if src == dst {
                    links.push(CudaP2pLinkKind::SelfLoopback);
                } else {
                    let mut can_access: c_int = 0;
                    // SAFETY: `can_access` is a valid `c_int` pointer.
                    let rc = unsafe {
                        (self.cu_device_can_access_peer)(
                            &mut can_access,
                            src as c_int,
                            dst as c_int,
                        )
                    };
                    if rc == CUDA_SUCCESS && can_access != 0 {
                        links.push(CudaP2pLinkKind::PciePeerDirect);
                    } else {
                        links.push(CudaP2pLinkKind::HostPinnedBounceRequired);
                    }
                }
            }
        }
        Ok(CudaP2pTopology {
            num_devices: n,
            links,
        })
    }

    pub fn alloc_device_bytes(&self, byte_len: usize) -> CoreResult<u64> {
        let mut dptr: u64 = 0;
        // SAFETY: `&mut dptr` receives device pointer of `byte_len.max(256)` bytes.
        let rc = unsafe { (self.cu_mem_alloc_v2)(&mut dptr, byte_len.max(256)) };
        if rc != CUDA_SUCCESS || dptr == 0 {
            return Err(CoreError::ResourceExhausted("cuMemAlloc_v2 failed"));
        }
        Ok(dptr)
    }

    pub fn free_device_bytes(&self, dptr: u64) -> CoreResult<()> {
        if dptr == 0 {
            return Ok(());
        }
        // SAFETY: `dptr` was allocated by `cuMemAlloc_v2` on this driver.
        let rc = unsafe { (self.cu_mem_free_v2)(dptr) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuMemFree_v2 failed",
            });
        }
        Ok(())
    }

    pub fn memcpy_htod_async(
        &self,
        dst_dptr: u64,
        src_host: &[u8],
        raw_stream: usize,
    ) -> CoreResult<()> {
        if src_host.is_empty() {
            return Ok(());
        }
        // SAFETY: `src_host` is valid for `src_host.len()` bytes; `dst_dptr` is device allocation.
        let rc = unsafe {
            (self.cu_memcpy_htod_async_v2)(
                dst_dptr,
                src_host.as_ptr().cast(),
                src_host.len(),
                raw_stream,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuMemcpyHtoDAsync_v2 failed",
            });
        }
        Ok(())
    }

    pub fn memcpy_dtoh_async(
        &self,
        dst_host: &mut [u8],
        src_dptr: u64,
        raw_stream: usize,
    ) -> CoreResult<()> {
        if dst_host.is_empty() {
            return Ok(());
        }
        // SAFETY: `dst_host` is valid mutable buffer for `dst_host.len()` bytes.
        let rc = unsafe {
            (self.cu_memcpy_dtoh_async_v2)(
                dst_host.as_mut_ptr().cast(),
                src_dptr,
                dst_host.len(),
                raw_stream,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuMemcpyDtoHAsync_v2 failed",
            });
        }
        Ok(())
    }

    pub fn memset_d8_async(
        &self,
        dst_dptr: u64,
        val: u8,
        byte_len: usize,
        raw_stream: usize,
    ) -> CoreResult<()> {
        // SAFETY: Enqueues stream-ordered byte fill (`val`) of `byte_len` bytes at `dst_dptr`.
        let rc = unsafe { (self.cu_memset_d8_async)(dst_dptr, val, byte_len, raw_stream) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuMemsetD8Async zeroization failed",
            });
        }
        Ok(())
    }

    pub fn create_stream(&self) -> CoreResult<usize> {
        let mut s: usize = 0;
        // SAFETY: `1` = `CU_STREAM_NON_BLOCKING`.
        let rc = unsafe { (self.cu_stream_create)(&mut s, 1) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuStreamCreate failed",
            });
        }
        Ok(s)
    }

    pub fn synchronize_stream(&self, raw_stream: usize) -> CoreResult<()> {
        // SAFETY: Synchronizes valid `CUstream` handle.
        let rc = unsafe { (self.cu_stream_synchronize)(raw_stream) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuStreamSynchronize failed",
            });
        }
        Ok(())
    }

    pub fn stream_wait_event(&self, raw_stream: usize, raw_event: usize) -> CoreResult<()> {
        // SAFETY: Records hardware cross-stream fence `cuStreamWaitEvent(stream, event, 0)`.
        let rc = unsafe { (self.cu_stream_wait_event)(raw_stream, raw_event, 0) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuStreamWaitEvent failed",
            });
        }
        Ok(())
    }

    pub fn destroy_stream(&self, raw_stream: usize) {
        if raw_stream != 0 {
            // SAFETY: Releases `CUstream` created by `create_stream`.
            unsafe {
                let _ = (self.cu_stream_destroy_v2)(raw_stream);
            }
        }
    }

    pub fn create_event(&self) -> CoreResult<usize> {
        let mut ev: usize = 0;
        // SAFETY: `2` = `CU_EVENT_DISABLE_TIMING` for low-overhead completion fences.
        let rc = unsafe { (self.cu_event_create)(&mut ev, 2) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuEventCreate failed",
            });
        }
        Ok(ev)
    }

    /// Creates a timing-enabled CUDA hardware event (`CU_EVENT_DEFAULT = 0`) for `U10` GPU timing
    /// while leaving [`Self::create_event`] untouched for zero-overhead completion fences.
    pub fn create_timing_event(&self) -> CoreResult<usize> {
        let mut ev: usize = 0;
        // SAFETY: `0` = `CU_EVENT_DEFAULT` enables GPU hardware timestamp recording.
        let rc = unsafe { (self.cu_event_create)(&mut ev, 0) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuEventCreate(CU_EVENT_DEFAULT) failed",
            });
        }
        Ok(ev)
    }

    /// Blocks host until `raw_event` completes on the GPU (`cuEventSynchronize`).
    pub fn synchronize_event(&self, raw_event: usize) -> CoreResult<()> {
        let sym = self.cu_event_synchronize.ok_or(CoreError::Unsupported(
            "cuEventSynchronize symbol unavailable in loaded CUDA driver",
        ))?;
        // SAFETY: Synchronizes valid `CUevent` handle recorded on a CUDA stream.
        let rc = unsafe { sym(raw_event) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuEventSynchronize failed",
            });
        }
        Ok(())
    }

    /// Reads exact GPU hardware elapsed milliseconds between two completed timing-enabled events
    /// (`cuEventElapsedTime`, `U10`), failing closed on non-finite or negative values.
    pub fn event_elapsed_time_ms(&self, start_event: usize, end_event: usize) -> CoreResult<f32> {
        let sym = self.cu_event_elapsed_time.ok_or(CoreError::Unsupported(
            "cuEventElapsedTime symbol unavailable in loaded CUDA driver",
        ))?;
        let mut ms = 0.0_f32;
        // SAFETY: Valid timing-enabled `CUevent` handles recorded on synchronized stream(s).
        let rc = unsafe { sym(&mut ms, start_event, end_event) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuEventElapsedTime failed (ensure timing-enabled events and sync)",
            });
        }
        if !ms.is_finite() || ms < 0.0 {
            return Err(CoreError::NumericalFault(
                "cuEventElapsedTime returned negative or non-finite duration",
            ));
        }
        Ok(ms)
    }

    pub fn record_event(&self, raw_event: usize, raw_stream: usize) -> CoreResult<()> {
        // SAFETY: Records `raw_event` onto `raw_stream`.
        let rc = unsafe { (self.cu_event_record)(raw_event, raw_stream) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuEventRecord failed",
            });
        }
        Ok(())
    }

    pub fn query_event_complete(&self, raw_event: usize) -> CoreResult<bool> {
        // SAFETY: Non-blocking `cuEventQuery` poll driving `EventTracker::poll`.
        let rc = unsafe { (self.cu_event_query)(raw_event) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuEventQuery reported device error",
            })
        }
    }

    pub fn destroy_event(&self, raw_event: usize) {
        if raw_event != 0 {
            // SAFETY: Releases `CUevent` created by `create_event`.
            unsafe {
                let _ = (self.cu_event_destroy_v2)(raw_event);
            }
        }
    }

    /// Loads a NUL-terminated PTX module, resolves `symbol_nul`, launches with `(dptrs, dims, eps)`, and unloads cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ptx_kernel_3ptr_dims(
        &self,
        ptx_nul: &[u8],
        symbol_nul: &[u8],
        grid_x: u32,
        block_x: u32,
        shared_bytes: u32,
        raw_stream: usize,
        mut ptr_a: u64,
        mut ptr_b: u64,
        mut ptr_out: u64,
        mut dim_m: u32,
        mut dim_k: u32,
        mut dim_n: u32,
        mut eps: f32,
    ) -> CoreResult<()> {
        if !ptx_nul.ends_with(b"\0") || !symbol_nul.ends_with(b"\0") {
            return Err(CoreError::InvalidLayout(
                "PTX image and kernel symbol must be NUL-terminated",
            ));
        }
        let mut module: usize = 0;
        // SAFETY: `ptx_nul` is NUL-terminated PTX text.
        let rc_mod = unsafe { (self.cu_module_load_data)(&mut module, ptx_nul.as_ptr().cast()) };
        if rc_mod != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuModuleLoadData failed on PTX image",
            });
        }
        let mut func: usize = 0;
        // SAFETY: `module` is valid and `symbol_nul` is NUL-terminated.
        let rc_fn =
            unsafe { (self.cu_module_get_function)(&mut func, module, symbol_nul.as_ptr().cast()) };
        if rc_fn != CUDA_SUCCESS {
            unsafe {
                let _ = (self.cu_module_unload)(module);
            }
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuModuleGetFunction failed",
            });
        }

        let mut params: [*mut c_void; 7] = [
            (&raw mut ptr_a).cast(),
            (&raw mut ptr_b).cast(),
            (&raw mut ptr_out).cast(),
            (&raw mut dim_m).cast(),
            (&raw mut dim_k).cast(),
            (&raw mut dim_n).cast(),
            (&raw mut eps).cast(),
        ];

        // SAFETY: `params` points to live stack arguments matching the 7-parameter Tensvode PTX ABI.
        let rc_launch = unsafe {
            (self.cu_launch_kernel)(
                func,
                grid_x.max(1),
                1,
                1,
                block_x.max(1),
                1,
                1,
                shared_bytes,
                raw_stream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        // SAFETY: Synchronize before unloading module if stream == 0, or unload after launch completion.
        let _ = unsafe { (self.cu_stream_synchronize)(raw_stream) };
        unsafe {
            let _ = (self.cu_module_unload)(module);
        }
        if rc_launch != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuLaunchKernel failed",
            });
        }
        Ok(())
    }

    pub fn launch_graph_exec(&self, raw_graph_exec: usize, raw_stream: usize) -> CoreResult<()> {
        // SAFETY: Launches instantiated `CUgraphExec` onto `raw_stream`.
        let rc = unsafe { (self.cu_graph_launch)(raw_graph_exec, raw_stream) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuGraphLaunch failed",
            });
        }
        Ok(())
    }

    /// Queries the hardware device name via `cuDeviceGetName` when supported by the loaded driver.
    #[must_use]
    pub fn device_name(&self, ordinal: usize) -> Option<String> {
        let get_name = self.cu_device_get_name?;
        let mut dev: c_int = 0;
        // SAFETY: `dev` is a valid stack output pointer.
        if unsafe { (self.cu_device_get)(&mut dev, ordinal as c_int) } != CUDA_SUCCESS {
            return None;
        }
        let mut buf = [0_u8; 128];
        // SAFETY: `buf` is a 128-byte writable NUL-terminated output buffer.
        if unsafe { get_name(buf.as_mut_ptr().cast(), buf.len() as c_int, dev) } != CUDA_SUCCESS {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
        if name.is_empty() { None } else { Some(name) }
    }

    /// Retains the device primary CUDA context and binds it to the calling thread.
    /// Required on real NVIDIA drivers before `cuMemAlloc_v2` / `cuStreamCreate` / `cuModuleLoadData`.
    pub fn retain_and_set_primary_context(&self, ordinal: usize) -> CoreResult<usize> {
        let Some(retain) = self.cu_device_primary_ctx_retain else {
            return Ok(0);
        };
        let mut dev: c_int = 0;
        // SAFETY: `dev` receives the CUDA device handle for `ordinal`.
        if unsafe { (self.cu_device_get)(&mut dev, ordinal as c_int) } != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(ordinal as u16),
                reason: "cuDeviceGet failed while retaining primary CUDA context",
            });
        }
        let mut ctx: usize = 0;
        // SAFETY: `ctx` receives the retained primary `CUcontext` handle.
        let rc = unsafe { retain(&mut ctx, dev) };
        if rc != CUDA_SUCCESS || ctx == 0 {
            return Err(CoreError::DeviceFault {
                device: DeviceId(ordinal as u16),
                reason: "cuDevicePrimaryCtxRetain failed",
            });
        }
        self.set_current_context(ctx)?;
        Ok(ctx)
    }

    /// Binds an existing `CUcontext` to the calling OS thread (essential for multi-threaded `tv serve`).
    pub fn set_current_context(&self, raw_ctx: usize) -> CoreResult<()> {
        if raw_ctx == 0 {
            return Ok(());
        }
        let Some(set_cur) = self.cu_ctx_set_current else {
            return Ok(());
        };
        // SAFETY: `raw_ctx` is a valid retained primary `CUcontext`.
        let rc = unsafe { set_cur(raw_ctx) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuCtxSetCurrent failed",
            });
        }
        Ok(())
    }

    /// Releases a previously retained primary context for `ordinal`.
    pub fn release_primary_context(&self, ordinal: usize) {
        let Some(release) = self.cu_device_primary_ctx_release else {
            return;
        };
        let mut dev: c_int = 0;
        // SAFETY: Releases reference count acquired by `retain_and_set_primary_context`.
        unsafe {
            if (self.cu_device_get)(&mut dev, ordinal as c_int) == CUDA_SUCCESS {
                let _ = release(dev);
            }
        }
    }

    /// Returns `(free_bytes, total_bytes)` on the active CUDA context when supported.
    #[must_use]
    pub fn mem_info(&self) -> Option<(usize, usize)> {
        let mem_info = self.cu_mem_get_info_v2?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        // SAFETY: Valid stack output pointers.
        if unsafe { mem_info(&mut free_b, &mut total_b) } == CUDA_SUCCESS {
            Some((free_b, total_b))
        } else {
            None
        }
    }

    /// Asynchronous device-to-device byte copy on `raw_stream`.
    pub fn memcpy_dtod_async(
        &self,
        dst_dptr: u64,
        src_dptr: u64,
        byte_len: usize,
        raw_stream: usize,
    ) -> CoreResult<()> {
        if byte_len == 0 {
            return Ok(());
        }
        let copy_fn = self.cu_memcpy_dtod_async_v2.ok_or(CoreError::Unsupported(
            "cuMemcpyDtoDAsync_v2 not exposed by loaded CUDA driver",
        ))?;
        // SAFETY: Caller ensures `dst_dptr` and `src_dptr` hold at least `byte_len` device bytes.
        let rc = unsafe { copy_fn(dst_dptr, src_dptr, byte_len, raw_stream) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuMemcpyDtoDAsync_v2 failed",
            });
        }
        Ok(())
    }

    /// Loads a persistent PTX or CUBIN module (`ptx_or_cubin` must be NUL-terminated for PTX text).
    pub fn load_module(&self, ptx_nul: &[u8]) -> CoreResult<usize> {
        if ptx_nul.is_empty() {
            return Err(CoreError::InvalidLayout("empty CUDA module image"));
        }
        let mut module: usize = 0;
        // SAFETY: `ptx_nul` points to a valid PTX/CUBIN module image.
        let rc = unsafe { (self.cu_module_load_data)(&mut module, ptx_nul.as_ptr().cast()) };
        if rc != CUDA_SUCCESS || module == 0 {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuModuleLoadData failed",
            });
        }
        Ok(module)
    }

    /// Resolves a kernel symbol (`symbol_nul` must end with `\0`) from a loaded `CUmodule`.
    pub fn get_function(&self, module: usize, symbol_nul: &[u8]) -> CoreResult<usize> {
        if module == 0 || !symbol_nul.ends_with(b"\0") {
            return Err(CoreError::InvalidLayout(
                "invalid CUDA module handle or non-NUL kernel symbol",
            ));
        }
        let mut func: usize = 0;
        // SAFETY: `module` is valid and `symbol_nul` is NUL-terminated.
        let rc =
            unsafe { (self.cu_module_get_function)(&mut func, module, symbol_nul.as_ptr().cast()) };
        if rc != CUDA_SUCCESS || func == 0 {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuModuleGetFunction failed",
            });
        }
        Ok(func)
    }

    /// Unloads a persistent `CUmodule`.
    pub fn unload_module(&self, module: usize) {
        if module != 0 {
            // SAFETY: Releases module returned by `load_module`.
            unsafe {
                let _ = (self.cu_module_unload)(module);
            }
        }
    }

    /// Launches a pre-resolved `CUfunction` with arbitrary typed parameter pointers on `raw_stream`.
    ///
    /// # Safety
    /// Every pointer in `kernel_params` must point to a live stack/heap value whose layout matches
    /// the corresponding kernel parameter in `func` until `cuLaunchKernel` returns.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel_raw(
        &self,
        func: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        raw_stream: usize,
        kernel_params: &mut [*mut c_void],
    ) -> CoreResult<()> {
        // SAFETY: Upheld by caller contract.
        let rc = unsafe {
            (self.cu_launch_kernel)(
                func,
                grid[0].max(1),
                grid[1].max(1),
                grid[2].max(1),
                block[0].max(1),
                block[1].max(1),
                block[2].max(1),
                shared_bytes,
                raw_stream,
                kernel_params.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuLaunchKernel failed",
            });
        }
        Ok(())
    }

    /// Returns `true` when all CUDA Graph capture/instantiate/destroy driver symbols resolved.
    #[must_use]
    pub const fn supports_graph_capture(&self) -> bool {
        self.cu_stream_begin_capture_v2.is_some()
            && self.cu_stream_end_capture.is_some()
            && self.cu_graph_instantiate_with_flags.is_some()
            && self.cu_graph_destroy.is_some()
            && self.cu_graph_exec_destroy.is_some()
    }

    /// Begins CUDA stream graph capture (`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1`).
    pub fn stream_begin_capture(&self, raw_stream: usize) -> CoreResult<()> {
        let begin_fn = self
            .cu_stream_begin_capture_v2
            .ok_or(CoreError::Unsupported(
                "cuStreamBeginCapture_v2 not available",
            ))?;
        // SAFETY: Captures subsequent launches on `raw_stream` in thread-local mode.
        let rc = unsafe { begin_fn(raw_stream, 1) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuStreamBeginCapture_v2 failed",
            });
        }
        Ok(())
    }

    /// Ends stream capture and returns the captured `CUgraph` handle.
    pub fn stream_end_capture(&self, raw_stream: usize) -> CoreResult<usize> {
        let end_fn = self
            .cu_stream_end_capture
            .ok_or(CoreError::Unsupported("cuStreamEndCapture not available"))?;
        let mut graph: usize = 0;
        // SAFETY: Completes capture on `raw_stream` and writes `CUgraph`.
        let rc = unsafe { end_fn(raw_stream, &mut graph) };
        if rc != CUDA_SUCCESS || graph == 0 {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuStreamEndCapture failed",
            });
        }
        Ok(graph)
    }

    /// Instantiates a captured `CUgraph` into a replayable `CUgraphExec`.
    pub fn graph_instantiate(&self, raw_graph: usize) -> CoreResult<usize> {
        let inst_fn = self
            .cu_graph_instantiate_with_flags
            .ok_or(CoreError::Unsupported(
                "cuGraphInstantiateWithFlags not available",
            ))?;
        let mut exec: usize = 0;
        // SAFETY: Instantiates `raw_graph` with default flags = 0.
        let rc = unsafe { inst_fn(&mut exec, raw_graph, 0) };
        if rc != CUDA_SUCCESS || exec == 0 {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuGraphInstantiateWithFlags failed",
            });
        }
        Ok(exec)
    }

    pub fn graph_destroy(&self, raw_graph: usize) {
        if raw_graph != 0 {
            if let Some(f) = self.cu_graph_destroy {
                // SAFETY: Releases `CUgraph`.
                unsafe {
                    let _ = f(raw_graph);
                }
            }
        }
    }

    pub fn graph_exec_destroy(&self, raw_exec: usize) {
        if raw_exec != 0 {
            if let Some(f) = self.cu_graph_exec_destroy {
                // SAFETY: Releases `CUgraphExec`.
                unsafe {
                    let _ = f(raw_exec);
                }
            }
        }
    }

    /// Queries whether `src_ordinal` can directly access memory on `peer_ordinal` via P2P.
    pub fn can_access_peer(&self, src_ordinal: usize, peer_ordinal: usize) -> CoreResult<bool> {
        let mut src_dev: c_int = 0;
        let mut peer_dev: c_int = 0;
        // SAFETY: Output pointers are valid stack integers.
        let rc0 = unsafe { (self.cu_device_get)(&mut src_dev, src_ordinal as c_int) };
        let rc1 = unsafe { (self.cu_device_get)(&mut peer_dev, peer_ordinal as c_int) };
        if rc0 != CUDA_SUCCESS || rc1 != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(src_ordinal as u16),
                reason: "cuDeviceGet failed during P2P query",
            });
        }
        let mut can_access: c_int = 0;
        // SAFETY: Queries peer access capability between two valid device handles.
        let rc = unsafe { (self.cu_device_can_access_peer)(&mut can_access, src_dev, peer_dev) };
        if rc != CUDA_SUCCESS {
            return Ok(false);
        }
        Ok(can_access != 0)
    }

    /// Enables direct P2P access from the current CUDA context to `peer_ctx`.
    /// Returns `Ok(true)` if P2P was enabled or already enabled (`CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704`).
    pub fn enable_peer_access(&self, peer_ctx: usize) -> CoreResult<bool> {
        const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;
        let Some(f) = self.cu_ctx_enable_peer_access else {
            return Ok(false);
        };
        if peer_ctx == 0 {
            return Ok(false);
        }
        // SAFETY: Enables P2P access from the thread's current context to `peer_ctx` with flags=0.
        let rc = unsafe { f(peer_ctx, 0) };
        Ok(rc == CUDA_SUCCESS || rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)
    }

    /// Asynchronous GPU-to-GPU peer copy (`cuMemcpyPeerAsync`) between contexts (uses NVLink/PCIe P2P
    /// when enabled, or automatic CUDA driver staging otherwise).
    pub fn memcpy_peer_async(
        &self,
        dst_ptr: u64,
        dst_ctx: usize,
        src_ptr: u64,
        src_ctx: usize,
        byte_len: usize,
        raw_stream: usize,
    ) -> CoreResult<()> {
        let f = self.cu_memcpy_peer_async.ok_or(CoreError::Unsupported(
            "cuMemcpyPeerAsync not available in loaded CUDA driver",
        ))?;
        // SAFETY: Caller guarantees valid device pointers, contexts, byte_len, and stream.
        let rc = unsafe { f(dst_ptr, dst_ctx, src_ptr, src_ctx, byte_len, raw_stream) };
        if rc != CUDA_SUCCESS {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "cuMemcpyPeerAsync failed",
            });
        }
        Ok(())
    }
}

/// Optional `cudarc` dynamic-loading probe (`cudarc::driver::result::init`) verifying `cudarc` FFI readiness.
#[must_use]
pub fn probe_cudarc_dynamic_init() -> bool {
    std::panic::catch_unwind(|| cudarc::driver::result::init().is_ok()).unwrap_or(false)
}
