//! Zero-SDK dynamic `dlopen` / `dlsym` FFI bindings for Intel oneAPI Level Zero
//! (`libze_loader.so.1` / `TV_INTEL_ZE_LIB`) covering Unified Memory (`zeMemAllocShared`),
//! discrete device memory (`zeMemAllocDevice`), immediate command lists, buffer zeroization
//! (`zeCommandListAppendMemoryFill`), and optional XMX compute kernels.

#![allow(unsafe_code)]

use core::ffi::{c_char, c_int, c_void};
#[cfg(unix)]
use std::ffi::{CStr, CString};
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

pub const ZE_RESULT_SUCCESS: u32 = 0;
pub const ZE_INIT_FLAG_GPU_ONLY: u32 = 1;
pub const ZE_DEVICE_PROPERTY_FLAG_INTEGRATED: u32 = 1;
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0x0000_0001;
pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x0000_0003;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0x0000_0007;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x0000_000E;
pub const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x0000_000F;
pub const ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS: u32 = 1;
pub const ZE_COMMAND_QUEUE_PRIORITY_NORMAL: u32 = 0;
pub const ZE_MAX_DEVICE_NAME: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZeContextDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZeCommandQueueDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: u32,
    pub mode: u32,
    pub priority: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZeDeviceMemAllocDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub ordinal: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZeHostMemAllocDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

/// Level Zero `ze_device_properties_t` C ABI layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZeDeviceProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub device_type: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub flags: u32,
    pub subdevice_id: u32,
    pub core_clock_rate: u32,
    pub max_mem_alloc_size: u64,
    pub max_hardware_contexts: u32,
    pub max_command_queue_priority: u32,
    pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32,
    pub num_eus_per_subslice: u32,
    pub num_subslices_per_slice: u32,
    pub num_slices: u32,
    pub timer_resolution: u64,
    pub timestamp_valid_bits: u32,
    pub kernel_timestamp_valid_bits: u32,
    pub uuid: [u8; 16],
    pub name: [c_char; ZE_MAX_DEVICE_NAME],
}

impl Default for ZeDeviceProperties {
    fn default() -> Self {
        // SAFETY: `ZeDeviceProperties` is a plain-old-data C struct where all-zero bits are valid.
        let mut props: Self = unsafe { core::mem::zeroed() };
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        props
    }
}

/// Opaque handle wrapping a Level Zero C pointer (`ze_context_handle_t`, command list, or USM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeHandle(usize);

#[cfg(unix)]
impl ZeHandle {
    #[must_use]
    const fn as_mut_ptr(self) -> *mut c_void {
        self.0 as *mut c_void
    }
    #[must_use]
    const fn as_const_ptr(self) -> *const c_void {
        self.0 as *const c_void
    }
}

/// Parsed safe metadata for a probed Intel Level Zero GPU device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub vendor_id: u32,
    pub pci_device_id: u32,
    pub integrated_unified_memory: bool,
    pub max_mem_alloc_size: u64,
    pub core_clock_mhz: u32,
    pub eu_simd_width: u32,
    pub total_eus: u32,
}

/// Opaque Send+Sync handle pairing a Level Zero driver, device pointer, and safe metadata.
#[derive(Clone, Debug)]
pub struct ZeEnumeratedDevice {
    driver_handle: usize,
    device_handle: usize,
    pub info: ZeDeviceInfo,
}

#[cfg(unix)]
impl ZeEnumeratedDevice {
    #[must_use]
    const fn driver_ptr(&self) -> *mut c_void {
        self.driver_handle as *mut c_void
    }
    #[must_use]
    const fn device_ptr(&self) -> *mut c_void {
        self.device_handle as *mut c_void
    }
}

#[cfg(unix)]
mod unix_loader {
    use super::*;

    type ZeInitFn = unsafe extern "C" fn(u32) -> u32;
    type ZeDriverGetFn = unsafe extern "C" fn(*mut u32, *mut *mut c_void) -> u32;
    type ZeDeviceGetFn = unsafe extern "C" fn(*mut c_void, *mut u32, *mut *mut c_void) -> u32;
    type ZeDeviceGetPropsFn = unsafe extern "C" fn(*mut c_void, *mut ZeDeviceProperties) -> u32;
    type ZeContextCreateFn =
        unsafe extern "C" fn(*mut c_void, *const ZeContextDesc, *mut *mut c_void) -> u32;
    type ZeHandleDestroyFn = unsafe extern "C" fn(*mut c_void) -> u32;
    type ZeCmdListCreateImmFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const ZeCommandQueueDesc,
        *mut *mut c_void,
    ) -> u32;
    type ZeMemAllocDeviceFn = unsafe extern "C" fn(
        *mut c_void,
        *const ZeDeviceMemAllocDesc,
        usize,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> u32;
    type ZeMemAllocSharedFn = unsafe extern "C" fn(
        *mut c_void,
        *const ZeDeviceMemAllocDesc,
        *const ZeHostMemAllocDesc,
        usize,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> u32;
    type ZeMemFreeFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;
    type ZeCmdListCopyFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        u32,
        *mut *mut c_void,
    ) -> u32;
    type ZeCmdListFillFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        usize,
        usize,
        *mut c_void,
        u32,
        *mut *mut c_void,
    ) -> u32;
    type ZeCmdListHostSyncFn = unsafe extern "C" fn(*mut c_void, u64) -> u32;
    type TvZeMatmulF32Fn =
        unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, u32, u32, u32) -> u32;
    type TvZeRmsNormF32Fn =
        unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, u32, u32, f32) -> u32;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    #[cfg(target_os = "macos")]
    const RTLD_NOW_LOCAL: c_int = 0x2 | 0x4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_NOW_LOCAL: c_int = 0x2;

    unsafe fn load_req<T: Copy>(handle: *mut c_void, name: &[u8]) -> CoreResult<T> {
        // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
        let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
        if ptr.is_null() {
            return Err(CoreError::Unsupported(
                "missing required Intel Level Zero C ABI symbol",
            ));
        }
        // SAFETY: `T` is a C function pointer matching pointer width of `*mut c_void`.
        Ok(unsafe { core::mem::transmute_copy(&ptr) })
    }

    unsafe fn load_opt<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
        // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated ASCII.
        let ptr = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
        // SAFETY: `T` is a C function pointer matching pointer width of `*mut c_void`.
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { core::mem::transmute_copy(&ptr) })
        }
    }

    fn check_ze(rc: u32, device: u16, reason: &'static str) -> CoreResult<()> {
        if rc == ZE_RESULT_SUCCESS {
            Ok(())
        } else {
            Err(CoreError::DeviceFault {
                device: DeviceId(device),
                reason,
            })
        }
    }

    /// Dynamically loaded Intel Level Zero (`libze_loader.so.1`) C ABI dispatch table.
    pub struct DynamicLevelZeroDriver {
        lib_handle: *mut c_void,
        loaded_path: String,
        ze_init: ZeInitFn,
        ze_driver_get: ZeDriverGetFn,
        ze_device_get: ZeDeviceGetFn,
        ze_device_get_properties: ZeDeviceGetPropsFn,
        ze_context_create: ZeContextCreateFn,
        ze_context_destroy: ZeHandleDestroyFn,
        ze_cmd_list_create_imm: ZeCmdListCreateImmFn,
        ze_cmd_list_destroy: ZeHandleDestroyFn,
        ze_mem_alloc_device: ZeMemAllocDeviceFn,
        ze_mem_alloc_shared: ZeMemAllocSharedFn,
        ze_mem_free: ZeMemFreeFn,
        ze_cmd_list_append_copy: ZeCmdListCopyFn,
        ze_cmd_list_append_fill: ZeCmdListFillFn,
        ze_cmd_list_host_sync: ZeCmdListHostSyncFn,
        tv_ze_matmul_f32: Option<TvZeMatmulF32Fn>,
        tv_ze_rmsnorm_f32: Option<TvZeRmsNormF32Fn>,
    }

    // SAFETY: Level Zero driver function pointers and library handle are process-wide and thread-safe.
    unsafe impl Send for DynamicLevelZeroDriver {}
    // SAFETY: Level Zero C ABI entry points are re-entrant across host threads.
    unsafe impl Sync for DynamicLevelZeroDriver {}

    impl Drop for DynamicLevelZeroDriver {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                // SAFETY: `lib_handle` was obtained from `dlopen` and is closed exactly once on drop.
                let _ = unsafe { dlclose(self.lib_handle) };
                self.lib_handle = core::ptr::null_mut();
            }
        }
    }

    impl DynamicLevelZeroDriver {
        /// Attempts to load `TV_INTEL_ZE_LIB` or standard system `libze_loader` shared libraries.
        pub fn open_system() -> CoreResult<Self> {
            let mut candidates = Vec::new();
            if let Ok(custom) = std::env::var("TV_INTEL_ZE_LIB") {
                if !custom.is_empty() {
                    candidates.push(custom);
                }
            }
            for name in [
                "libze_loader.so.1",
                "libze_loader.so",
                "/usr/lib/x86_64-linux-gnu/libze_loader.so.1",
                "libze_loader.dylib",
            ] {
                candidates.push(name.to_string());
            }
            for cand in &candidates {
                if let Ok(drv) = Self::open_path(Path::new(cand)) {
                    return Ok(drv);
                }
            }
            Err(CoreError::Unsupported(
                "Intel Level Zero runtime (libze_loader.so.1) not found on host",
            ))
        }

        /// Loads a specific Level Zero shared library path via `dlopen` and initializes the GPU driver.
        pub fn open_path(path: &Path) -> CoreResult<Self> {
            let path_str = path.to_string_lossy().into_owned();
            let c_path = CString::new(path_str.as_str())
                .map_err(|_| CoreError::Config("Level Zero library path contains interior NUL"))?;
            // SAFETY: `c_path` is a valid NUL-terminated path string.
            let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW_LOCAL) };
            if handle.is_null() {
                return Err(CoreError::Unsupported(
                    "dlopen failed for Intel Level Zero library",
                ));
            }
            let res = (|| -> CoreResult<Self> {
                // SAFETY: `handle` is a valid `dlopen` handle for the shared library.
                let ze_init: ZeInitFn = unsafe { load_req(handle, b"zeInit\0") }?;
                let ze_driver_get: ZeDriverGetFn = unsafe { load_req(handle, b"zeDriverGet\0") }?;
                let ze_device_get: ZeDeviceGetFn = unsafe { load_req(handle, b"zeDeviceGet\0") }?;
                let ze_device_get_properties: ZeDeviceGetPropsFn =
                    unsafe { load_req(handle, b"zeDeviceGetProperties\0") }?;
                let ze_context_create: ZeContextCreateFn =
                    unsafe { load_req(handle, b"zeContextCreate\0") }?;
                let ze_context_destroy: ZeHandleDestroyFn =
                    unsafe { load_req(handle, b"zeContextDestroy\0") }?;
                let ze_cmd_list_create_imm: ZeCmdListCreateImmFn =
                    unsafe { load_req(handle, b"zeCommandListCreateImmediate\0") }?;
                let ze_cmd_list_destroy: ZeHandleDestroyFn =
                    unsafe { load_req(handle, b"zeCommandListDestroy\0") }?;
                let ze_mem_alloc_device: ZeMemAllocDeviceFn =
                    unsafe { load_req(handle, b"zeMemAllocDevice\0") }?;
                let ze_mem_alloc_shared: ZeMemAllocSharedFn =
                    unsafe { load_req(handle, b"zeMemAllocShared\0") }?;
                let ze_mem_free: ZeMemFreeFn = unsafe { load_req(handle, b"zeMemFree\0") }?;
                let ze_cmd_list_append_copy: ZeCmdListCopyFn =
                    unsafe { load_req(handle, b"zeCommandListAppendMemoryCopy\0") }?;
                let ze_cmd_list_append_fill: ZeCmdListFillFn =
                    unsafe { load_req(handle, b"zeCommandListAppendMemoryFill\0") }?;
                let ze_cmd_list_host_sync: ZeCmdListHostSyncFn =
                    unsafe { load_req(handle, b"zeCommandListHostSynchronize\0") }?;
                let tv_ze_matmul_f32 = unsafe { load_opt(handle, b"tv_ze_matmul_f32\0") };
                let tv_ze_rmsnorm_f32 = unsafe { load_opt(handle, b"tv_ze_rmsnorm_f32\0") };
                // SAFETY: `ze_init` is a valid Level Zero `zeInit` function pointer.
                check_ze(
                    unsafe { ze_init(ZE_INIT_FLAG_GPU_ONLY) },
                    0,
                    "zeInit(ZE_INIT_FLAG_GPU_ONLY) failed",
                )?;
                Ok(Self {
                    lib_handle: handle,
                    loaded_path: path_str,
                    ze_init,
                    ze_driver_get,
                    ze_device_get,
                    ze_device_get_properties,
                    ze_context_create,
                    ze_context_destroy,
                    ze_cmd_list_create_imm,
                    ze_cmd_list_destroy,
                    ze_mem_alloc_device,
                    ze_mem_alloc_shared,
                    ze_mem_free,
                    ze_cmd_list_append_copy,
                    ze_cmd_list_append_fill,
                    ze_cmd_list_host_sync,
                    tv_ze_matmul_f32,
                    tv_ze_rmsnorm_f32,
                })
            })();
            if res.is_err() {
                // SAFETY: Close leaked `dlopen` handle on initialization failure.
                let _ = unsafe { dlclose(handle) };
            }
            res
        }

        #[must_use]
        pub fn loaded_path(&self) -> &str {
            &self.loaded_path
        }
        #[must_use]
        pub fn has_xmx_matmul(&self) -> bool {
            self.tv_ze_matmul_f32.is_some()
        }
        #[must_use]
        pub fn has_xmx_rmsnorm(&self) -> bool {
            self.tv_ze_rmsnorm_f32.is_some()
        }

        pub fn reinit_gpu(&self) -> CoreResult<()> {
            // SAFETY: `ze_init` is a valid Level Zero C ABI symbol.
            check_ze(
                unsafe { (self.ze_init)(ZE_INIT_FLAG_GPU_ONLY) },
                0,
                "zeInit failed",
            )
        }

        /// Enumerates all Intel Level Zero GPU devices across available drivers.
        pub fn enumerate_devices(&self) -> CoreResult<Vec<ZeEnumeratedDevice>> {
            let mut drv_count: u32 = 0;
            // SAFETY: Query driver count with null handle buffer per Level Zero spec.
            check_ze(
                unsafe { (self.ze_driver_get)(&mut drv_count, core::ptr::null_mut()) },
                0,
                "zeDriverGet(count) failed",
            )?;
            if drv_count == 0 {
                return Ok(Vec::new());
            }
            let mut drivers = vec![core::ptr::null_mut(); drv_count as usize];
            // SAFETY: `drivers` has capacity for `drv_count` driver handles.
            check_ze(
                unsafe { (self.ze_driver_get)(&mut drv_count, drivers.as_mut_ptr()) },
                0,
                "zeDriverGet(handles) failed",
            )?;

            let mut out = Vec::new();
            for &drv in drivers.iter().take(drv_count as usize) {
                if drv.is_null() {
                    continue;
                }
                let mut dev_count: u32 = 0;
                // SAFETY: Query device count for valid `drv` handle.
                check_ze(
                    unsafe { (self.ze_device_get)(drv, &mut dev_count, core::ptr::null_mut()) },
                    0,
                    "zeDeviceGet(count) failed",
                )?;
                if dev_count == 0 {
                    continue;
                }
                let mut devs = vec![core::ptr::null_mut(); dev_count as usize];
                // SAFETY: `devs` has capacity for `dev_count` device handles.
                check_ze(
                    unsafe { (self.ze_device_get)(drv, &mut dev_count, devs.as_mut_ptr()) },
                    0,
                    "zeDeviceGet(handles) failed",
                )?;
                for &dev in devs.iter().take(dev_count as usize) {
                    if dev.is_null() {
                        continue;
                    }
                    let mut props = ZeDeviceProperties::default();
                    // SAFETY: `dev` is a valid device handle and `props` is initialized.
                    check_ze(
                        unsafe { (self.ze_device_get_properties)(dev, &mut props) },
                        0,
                        "zeDeviceGetProperties failed",
                    )?;
                    props.name[ZE_MAX_DEVICE_NAME - 1] = 0;
                    // SAFETY: `props.name` is guaranteed NUL-terminated.
                    let name = unsafe { CStr::from_ptr(props.name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    let total_eus = props
                        .num_eus_per_subslice
                        .saturating_mul(props.num_subslices_per_slice)
                        .saturating_mul(props.num_slices);
                    let ordinal = out.len();
                    out.push(ZeEnumeratedDevice {
                        driver_handle: drv as usize,
                        device_handle: dev as usize,
                        info: ZeDeviceInfo {
                            ordinal,
                            name,
                            vendor_id: props.vendor_id,
                            pci_device_id: props.device_id,
                            integrated_unified_memory: (props.flags
                                & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)
                                != 0,
                            max_mem_alloc_size: props.max_mem_alloc_size,
                            core_clock_mhz: props.core_clock_rate,
                            eu_simd_width: props.physical_eu_simd_width,
                            total_eus,
                        },
                    });
                }
            }
            Ok(out)
        }

        pub fn create_context(&self, dev: &ZeEnumeratedDevice) -> CoreResult<ZeHandle> {
            let desc = ZeContextDesc {
                stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
                p_next: core::ptr::null(),
                flags: 0,
            };
            let mut ctx = core::ptr::null_mut();
            // SAFETY: `dev.driver_ptr()` is a valid Level Zero driver handle.
            check_ze(
                unsafe { (self.ze_context_create)(dev.driver_ptr(), &desc, &mut ctx) },
                dev.info.ordinal as u16,
                "zeContextCreate failed",
            )?;
            Ok(ZeHandle(ctx as usize))
        }

        pub fn destroy_context(&self, ctx: ZeHandle) -> CoreResult<()> {
            // SAFETY: `ctx` was created by `zeContextCreate`.
            check_ze(
                unsafe { (self.ze_context_destroy)(ctx.as_mut_ptr()) },
                0,
                "zeContextDestroy failed",
            )
        }

        pub fn create_immediate_command_list(
            &self,
            ctx: ZeHandle,
            dev: &ZeEnumeratedDevice,
        ) -> CoreResult<ZeHandle> {
            let qdesc = ZeCommandQueueDesc {
                stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                p_next: core::ptr::null(),
                ordinal: 0,
                index: 0,
                flags: 0,
                mode: ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
                priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
            };
            let mut cl = core::ptr::null_mut();
            // SAFETY: `ctx` and `dev.device_ptr()` are valid Level Zero handles.
            check_ze(
                unsafe {
                    (self.ze_cmd_list_create_imm)(
                        ctx.as_mut_ptr(),
                        dev.device_ptr(),
                        &qdesc,
                        &mut cl,
                    )
                },
                dev.info.ordinal as u16,
                "zeCommandListCreateImmediate failed",
            )?;
            Ok(ZeHandle(cl as usize))
        }

        pub fn destroy_command_list(&self, cmd_list: ZeHandle) -> CoreResult<()> {
            // SAFETY: `cmd_list` was created by `zeCommandListCreateImmediate`.
            check_ze(
                unsafe { (self.ze_cmd_list_destroy)(cmd_list.as_mut_ptr()) },
                0,
                "zeCommandListDestroy failed",
            )
        }

        pub fn alloc_device(
            &self,
            ctx: ZeHandle,
            dev: &ZeEnumeratedDevice,
            size: usize,
            alignment: usize,
        ) -> CoreResult<ZeHandle> {
            let ddesc = ZeDeviceMemAllocDesc {
                stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
                p_next: core::ptr::null(),
                flags: 0,
                ordinal: 0,
            };
            let mut ptr = core::ptr::null_mut();
            // SAFETY: `ctx` and `dev.device_ptr()` are valid handles and `size > 0`.
            check_ze(
                unsafe {
                    (self.ze_mem_alloc_device)(
                        ctx.as_mut_ptr(),
                        &ddesc,
                        size,
                        alignment,
                        dev.device_ptr(),
                        &mut ptr,
                    )
                },
                dev.info.ordinal as u16,
                "zeMemAllocDevice failed",
            )?;
            Ok(ZeHandle(ptr as usize))
        }

        pub fn alloc_shared(
            &self,
            ctx: ZeHandle,
            dev: &ZeEnumeratedDevice,
            size: usize,
            alignment: usize,
        ) -> CoreResult<ZeHandle> {
            let ddesc = ZeDeviceMemAllocDesc {
                stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
                p_next: core::ptr::null(),
                flags: 0,
                ordinal: 0,
            };
            let hdesc = ZeHostMemAllocDesc {
                stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
                p_next: core::ptr::null(),
                flags: 0,
            };
            let mut ptr = core::ptr::null_mut();
            // SAFETY: `ctx` and `dev.device_ptr()` are valid handles for Unified Shared Memory.
            check_ze(
                unsafe {
                    (self.ze_mem_alloc_shared)(
                        ctx.as_mut_ptr(),
                        &ddesc,
                        &hdesc,
                        size,
                        alignment,
                        dev.device_ptr(),
                        &mut ptr,
                    )
                },
                dev.info.ordinal as u16,
                "zeMemAllocShared failed",
            )?;
            Ok(ZeHandle(ptr as usize))
        }

        pub fn free_mem(&self, ctx: ZeHandle, ptr: ZeHandle) -> CoreResult<()> {
            // SAFETY: `ptr` was allocated via `zeMemAllocDevice` or `zeMemAllocShared` under `ctx`.
            check_ze(
                unsafe { (self.ze_mem_free)(ctx.as_mut_ptr(), ptr.as_mut_ptr()) },
                0,
                "zeMemFree failed",
            )
        }

        pub fn memcpy_h2d_f32(
            &self,
            cmd_list: ZeHandle,
            dst: ZeHandle,
            src: &[f32],
        ) -> CoreResult<()> {
            let bytes = core::mem::size_of_val(src);
            // SAFETY: `dst` has at least `bytes` allocated in Level Zero USM; `src` is valid.
            check_ze(
                unsafe {
                    (self.ze_cmd_list_append_copy)(
                        cmd_list.as_mut_ptr(),
                        dst.as_mut_ptr(),
                        src.as_ptr().cast::<c_void>(),
                        bytes,
                        core::ptr::null_mut(),
                        0,
                        core::ptr::null_mut(),
                    )
                },
                0,
                "zeCommandListAppendMemoryCopy(H2D) failed",
            )
        }

        pub fn memcpy_d2h_f32(
            &self,
            cmd_list: ZeHandle,
            dst: &mut [f32],
            src: ZeHandle,
        ) -> CoreResult<()> {
            let bytes = core::mem::size_of_val(dst);
            // SAFETY: `dst` is writable for `bytes` bytes and `src` is a valid USM allocation.
            check_ze(
                unsafe {
                    (self.ze_cmd_list_append_copy)(
                        cmd_list.as_mut_ptr(),
                        dst.as_mut_ptr().cast::<c_void>(),
                        src.as_const_ptr(),
                        bytes,
                        core::ptr::null_mut(),
                        0,
                        core::ptr::null_mut(),
                    )
                },
                0,
                "zeCommandListAppendMemoryCopy(D2H) failed",
            )
        }

        /// Zeroizes a Level Zero device or shared USM buffer via `zeCommandListAppendMemoryFill`.
        pub fn zeroize_mem(
            &self,
            cmd_list: ZeHandle,
            ptr: ZeHandle,
            size: usize,
        ) -> CoreResult<()> {
            let zero: u8 = 0;
            // SAFETY: `ptr` is valid for `size` bytes and `&zero` is a valid 1-byte fill pattern.
            check_ze(
                unsafe {
                    (self.ze_cmd_list_append_fill)(
                        cmd_list.as_mut_ptr(),
                        ptr.as_mut_ptr(),
                        core::ptr::addr_of!(zero).cast::<c_void>(),
                        1,
                        size,
                        core::ptr::null_mut(),
                        0,
                        core::ptr::null_mut(),
                    )
                },
                0,
                "zeCommandListAppendMemoryFill(zeroize) failed",
            )
        }

        pub fn host_synchronize(&self, cmd_list: ZeHandle) -> CoreResult<()> {
            // SAFETY: `cmd_list` is a valid Level Zero immediate command list.
            check_ze(
                unsafe { (self.ze_cmd_list_host_sync)(cmd_list.as_mut_ptr(), u64::MAX) },
                0,
                "zeCommandListHostSynchronize failed",
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub fn exec_matmul_f32(
            &self,
            cmd_list: ZeHandle,
            a: ZeHandle,
            b: ZeHandle,
            c: ZeHandle,
            m: u32,
            k: u32,
            n: u32,
        ) -> CoreResult<()> {
            let func = self.tv_ze_matmul_f32.ok_or(CoreError::Unsupported(
                "tv_ze_matmul_f32 symbol not present",
            ))?;
            // SAFETY: USM buffers `a`, `b`, `c` match `m x k`, `k x n`, `m x n` FP32 elements.
            check_ze(
                unsafe {
                    func(
                        cmd_list.as_mut_ptr(),
                        a.as_const_ptr().cast::<f32>(),
                        b.as_const_ptr().cast::<f32>(),
                        c.as_mut_ptr().cast::<f32>(),
                        m,
                        k,
                        n,
                    )
                },
                0,
                "tv_ze_matmul_f32 failed",
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub fn exec_rmsnorm_f32(
            &self,
            cmd_list: ZeHandle,
            x: ZeHandle,
            w: ZeHandle,
            out: ZeHandle,
            rows: u32,
            hidden: u32,
            eps: f32,
        ) -> CoreResult<()> {
            let func = self.tv_ze_rmsnorm_f32.ok_or(CoreError::Unsupported(
                "tv_ze_rmsnorm_f32 symbol not present",
            ))?;
            // SAFETY: USM buffers `x`, `w`, `out` match `rows x hidden` and `hidden` FP32 elements.
            check_ze(
                unsafe {
                    func(
                        cmd_list.as_mut_ptr(),
                        x.as_const_ptr().cast::<f32>(),
                        w.as_const_ptr().cast::<f32>(),
                        out.as_mut_ptr().cast::<f32>(),
                        rows,
                        hidden,
                        eps,
                    )
                },
                0,
                "tv_ze_rmsnorm_f32 failed",
            )
        }

        fn with_usm_triplet<F>(
            &self,
            dev: &ZeEnumeratedDevice,
            use_shared: bool,
            sizes: [usize; 3],
            f: F,
        ) -> CoreResult<Vec<f32>>
        where
            F: FnOnce(ZeHandle, [ZeHandle; 3]) -> CoreResult<Vec<f32>>,
        {
            let ctx = self.create_context(dev)?;
            let cmd_list = match self.create_immediate_command_list(ctx, dev) {
                Ok(cl) => cl,
                Err(e) => {
                    let _ = self.destroy_context(ctx);
                    return Err(e);
                }
            };
            let mut allocated = Vec::with_capacity(3);
            let res = (|| -> CoreResult<Vec<f32>> {
                for sz in sizes {
                    let h = if use_shared {
                        self.alloc_shared(ctx, dev, sz, 64)?
                    } else {
                        self.alloc_device(ctx, dev, sz, 64)?
                    };
                    allocated.push((h, sz));
                }
                f(cmd_list, [allocated[0].0, allocated[1].0, allocated[2].0])
            })();
            for (ptr, sz) in allocated {
                let _ = self.zeroize_mem(cmd_list, ptr, sz);
                let _ = self.host_synchronize(cmd_list);
                let _ = self.free_mem(ctx, ptr);
            }
            let _ = self.destroy_command_list(cmd_list);
            let _ = self.destroy_context(ctx);
            res
        }

        /// End-to-end Level Zero MatMul: alloc (Shared/Device USM) -> H2D -> kernel -> sync -> D2H -> zeroize -> free.
        #[allow(clippy::too_many_arguments)]
        pub fn run_matmul_f32(
            &self,
            dev: &ZeEnumeratedDevice,
            use_shared_usm: bool,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
        ) -> CoreResult<Vec<f32>> {
            let c_len = m.saturating_mul(n);
            let sizes = [
                core::mem::size_of_val(a).max(4),
                core::mem::size_of_val(b).max(4),
                c_len.saturating_mul(4).max(4),
            ];
            self.with_usm_triplet(dev, use_shared_usm, sizes, |cl, [da, db, dc]| {
                self.memcpy_h2d_f32(cl, da, a)?;
                self.memcpy_h2d_f32(cl, db, b)?;
                self.exec_matmul_f32(cl, da, db, dc, m as u32, k as u32, n as u32)?;
                self.host_synchronize(cl)?;
                let mut out = vec![0.0_f32; c_len];
                self.memcpy_d2h_f32(cl, &mut out, dc)?;
                self.host_synchronize(cl)?;
                Ok(out)
            })
        }

        /// End-to-end Level Zero RMSNorm lifecycle with USM zeroization before release.
        pub fn run_rmsnorm_f32(
            &self,
            dev: &ZeEnumeratedDevice,
            use_shared_usm: bool,
            x: &[f32],
            weight: &[f32],
            eps: f32,
            hidden: usize,
        ) -> CoreResult<Vec<f32>> {
            let rows = x.len() / hidden;
            let x_bytes = core::mem::size_of_val(x).max(4);
            let sizes = [x_bytes, core::mem::size_of_val(weight).max(4), x_bytes];
            self.with_usm_triplet(dev, use_shared_usm, sizes, |cl, [dx, dw, dout]| {
                self.memcpy_h2d_f32(cl, dx, x)?;
                self.memcpy_h2d_f32(cl, dw, weight)?;
                self.exec_rmsnorm_f32(cl, dx, dw, dout, rows as u32, hidden as u32, eps)?;
                self.host_synchronize(cl)?;
                let mut out = vec![0.0_f32; x.len()];
                self.memcpy_d2h_f32(cl, &mut out, dout)?;
                self.host_synchronize(cl)?;
                Ok(out)
            })
        }
    }
}

#[cfg(unix)]
pub use unix_loader::DynamicLevelZeroDriver;

/// Non-Unix zero-SDK stub for platforms without POSIX `dlopen`.
#[cfg(not(unix))]
pub struct DynamicLevelZeroDriver;

#[cfg(not(unix))]
impl DynamicLevelZeroDriver {
    pub fn open_system() -> CoreResult<Self> {
        Err(CoreError::Unsupported(
            "Intel Level Zero dynamic dlopen requires Unix",
        ))
    }
    pub fn open_path(_path: &Path) -> CoreResult<Self> {
        Err(CoreError::Unsupported(
            "Intel Level Zero dynamic dlopen requires Unix",
        ))
    }
    #[must_use]
    pub fn loaded_path(&self) -> &str {
        ""
    }
    #[must_use]
    pub fn has_xmx_matmul(&self) -> bool {
        false
    }
    #[must_use]
    pub fn has_xmx_rmsnorm(&self) -> bool {
        false
    }
    pub fn enumerate_devices(&self) -> CoreResult<Vec<ZeEnumeratedDevice>> {
        Ok(Vec::new())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn run_matmul_f32(
        &self,
        _dev: &ZeEnumeratedDevice,
        _use_shared_usm: bool,
        _a: &[f32],
        _b: &[f32],
        _m: usize,
        _k: usize,
        _n: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "Intel Level Zero dynamic dlopen requires Unix",
        ))
    }
    pub fn run_rmsnorm_f32(
        &self,
        _dev: &ZeEnumeratedDevice,
        _use_shared_usm: bool,
        _x: &[f32],
        _weight: &[f32],
        _eps: f32,
        _hidden: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "Intel Level Zero dynamic dlopen requires Unix",
        ))
    }
}
