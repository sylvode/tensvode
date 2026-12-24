//! Ordinal-scoped RAII HIP module wrapper (`hipModuleLoadData` / `hipModuleGetFunction` /
//! `hipModuleLaunchKernel` / `hipModuleUnload`) with `HipEvent`-timed completion tracking and
//! per-kernel `(kernel_name, code_sha256_hex)` audit digests.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult};

use crate::hip_ffi::DynamicHipDriver;
use crate::hip_queue::{HipEvent, HipStream, combine_primary_and_cleanup};
use crate::kernel_cache::RocmLoadedKernelDigest;

/// Concrete 3D grid/block launch geometry validated before touching `hipModuleLaunchKernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipKernelLaunchConfig {
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub shared_mem_bytes: u32,
}

impl HipKernelLaunchConfig {
    pub fn new_1d(grid_x: u32, block_x: u32, shared_mem_bytes: u32) -> CoreResult<Self> {
        let cfg = Self {
            grid_dim: [grid_x, 1, 1],
            block_dim: [block_x, 1, 1],
            shared_mem_bytes,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn new_2d(
        grid_x: u32,
        grid_y: u32,
        block_x: u32,
        block_y: u32,
        shared_mem_bytes: u32,
    ) -> CoreResult<Self> {
        let cfg = Self {
            grid_dim: [grid_x, grid_y, 1],
            block_dim: [block_x, block_y, 1],
            shared_mem_bytes,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.grid_dim.contains(&0) || self.block_dim.contains(&0) {
            return Err(CoreError::InvalidLayout(
                "HIP kernel launch grid_dim and block_dim components must all be >= 1",
            ));
        }
        let threads = u64::from(self.block_dim[0])
            .saturating_mul(u64::from(self.block_dim[1]))
            .saturating_mul(u64::from(self.block_dim[2]));
        if threads > 1024 {
            return Err(CoreError::InvalidLayout(
                "HIP kernel launch block thread count exceeds 1024",
            ));
        }
        Ok(())
    }
}

/// Verified event-synchronized kernel launch measurement returned by [`HipModule::launch_timed`].
#[derive(Clone, Debug, PartialEq)]
pub struct HipTimedKernelLaunch {
    pub kernel_name: String,
    pub code_sha256_hex: String,
    pub stream_handle: u64,
    pub start_event_handle: u64,
    pub end_event_handle: u64,
    pub elapsed_ms: f32,
}

/// Loaded HIP code object module owning `hipModule_t`, resolved `hipFunction_t` handles,
/// and content SHA-256 provenance on a specific device ordinal.
#[cfg(unix)]
#[derive(Debug)]
pub struct HipModule {
    driver: Arc<DynamicHipDriver>,
    ordinal: u16,
    raw_module: usize,
    module_label: String,
    arch_tag: String,
    cache_key_sha256: String,
    code_sha256: String,
    cache_hit: bool,
    functions: BTreeMap<String, usize>,
    closed: bool,
}

#[cfg(unix)]
impl HipModule {
    /// Loads `code_bytes` onto `ordinal` via `hipModuleLoadData` and resolves every entry point
    /// in `kernel_names` fail-closed (unloading the module automatically if any symbol is missing).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        driver: Arc<DynamicHipDriver>,
        ordinal: u16,
        module_label: impl Into<String>,
        arch_tag: impl Into<String>,
        code_bytes: &[u8],
        cache_key_sha256: impl Into<String>,
        code_sha256: impl Into<String>,
        cache_hit: bool,
        kernel_names: &[&str],
    ) -> CoreResult<Self> {
        if code_bytes.is_empty() || kernel_names.is_empty() {
            return Err(CoreError::InvalidLayout(
                "HipModule::load requires non-empty code_bytes and kernel_names",
            ));
        }
        driver.validate_ordinal(ordinal)?;
        let raw_module = driver.module_load_data_scoped(ordinal, code_bytes)?;
        let mut module = Self {
            driver,
            ordinal,
            raw_module,
            module_label: module_label.into(),
            arch_tag: arch_tag.into(),
            cache_key_sha256: cache_key_sha256.into(),
            code_sha256: code_sha256.into(),
            cache_hit,
            functions: BTreeMap::new(),
            closed: false,
        };
        for &kname in kernel_names {
            let fn_handle = module
                .driver
                .module_get_function_scoped(ordinal, raw_module, kname)?;
            module.functions.insert(kname.to_string(), fn_handle);
        }
        Ok(module)
    }

    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    #[must_use]
    pub fn module_label(&self) -> &str {
        &self.module_label
    }

    #[must_use]
    pub fn code_sha256(&self) -> &str {
        &self.code_sha256
    }

    #[must_use]
    pub fn cache_key_sha256(&self) -> &str {
        &self.cache_key_sha256
    }

    #[must_use]
    pub const fn cache_hit(&self) -> bool {
        self.cache_hit
    }

    /// Returns `(kernel_name, code_sha256_hex)` pairs for every resolved kernel in this module.
    #[must_use]
    pub fn kernel_sha256_pairs(&self) -> Vec<(String, String)> {
        self.functions
            .keys()
            .map(|k| (k.clone(), self.code_sha256.clone()))
            .collect()
    }

    /// Builds a structured [`RocmLoadedKernelDigest`] audit entry for load-plan tracking.
    #[must_use]
    pub fn audit_digest(&self) -> RocmLoadedKernelDigest {
        RocmLoadedKernelDigest {
            module_label: self.module_label.clone(),
            arch_tag: self.arch_tag.clone(),
            cache_key_sha256: self.cache_key_sha256.clone(),
            code_sha256: self.code_sha256.clone(),
            kernel_names: self.functions.keys().cloned().collect(),
            cache_hit: self.cache_hit,
        }
    }

    pub fn function_handle(&self, kernel_name: &str) -> CoreResult<usize> {
        self.functions.get(kernel_name).copied().ok_or_else(|| {
            CoreError::IoError(format!(
                "kernel `{kernel_name}` is not registered in HIP module `{}`",
                self.module_label
            ))
        })
    }

    /// Enqueues a kernel launch onto `stream` without creating per-launch events (useful inside
    /// multi-kernel sequences gated by a surrounding `HipEvent` pair).
    ///
    /// # Safety
    /// `params` entries must match `kernel_name`'s exact C parameter ABI for the duration of the call.
    pub unsafe fn launch_on_stream(
        &self,
        kernel_name: &str,
        cfg: HipKernelLaunchConfig,
        stream: &HipStream,
        params: &mut [*mut c_void],
    ) -> CoreResult<()> {
        if stream.ordinal() != self.ordinal {
            return Err(CoreError::Config(
                "HipModule::launch_on_stream stream ordinal mismatch",
            ));
        }
        cfg.validate()?;
        let func = self.function_handle(kernel_name)?;
        // SAFETY: Caller upholds `params` ABI contract for `func`.
        unsafe {
            self.driver.module_launch_kernel_scoped(
                self.ordinal,
                func,
                cfg.grid_dim,
                cfg.block_dim,
                cfg.shared_mem_bytes,
                stream.raw_handle(),
                params,
            )
        }
    }

    /// Launches `kernel_name` wrapped by `start` and `end` [`HipEvent`]s, synchronizes `end`,
    /// measures hardware elapsed time, and destroys both events in reverse order.
    ///
    /// # Safety
    /// `params` entries must match `kernel_name`'s exact C parameter ABI for the duration of the call.
    pub unsafe fn launch_timed(
        &self,
        kernel_name: &str,
        cfg: HipKernelLaunchConfig,
        stream: &HipStream,
        params: &mut [*mut c_void],
    ) -> CoreResult<HipTimedKernelLaunch> {
        if stream.ordinal() != self.ordinal {
            return Err(CoreError::Config(
                "HipModule::launch_timed stream ordinal mismatch",
            ));
        }
        cfg.validate()?;
        let func = self.function_handle(kernel_name)?;

        let mut ev_start = HipEvent::new(Arc::clone(&self.driver), self.ordinal)?;
        let mut ev_end = HipEvent::new(Arc::clone(&self.driver), self.ordinal)?;
        let start_handle = ev_start.raw_handle() as u64;
        let end_handle = ev_end.raw_handle() as u64;

        let op_res = (|| -> CoreResult<f32> {
            ev_start.record(stream)?;
            // SAFETY: Caller upholds `params` ABI contract for `func`.
            unsafe {
                self.driver.module_launch_kernel_scoped(
                    self.ordinal,
                    func,
                    cfg.grid_dim,
                    cfg.block_dim,
                    cfg.shared_mem_bytes,
                    stream.raw_handle(),
                    params,
                )?;
            }
            ev_end.record(stream)?;
            ev_end.synchronize()?;
            ev_end.elapsed_ms_since(&ev_start)
        })();

        let mut cleanup_errs = Vec::new();
        if let Err(e) = ev_end.close() {
            cleanup_errs.push(e);
        }
        if let Err(e) = ev_start.close() {
            cleanup_errs.push(e);
        }
        let elapsed_ms = combine_primary_and_cleanup(op_res, cleanup_errs)?;

        Ok(HipTimedKernelLaunch {
            kernel_name: kernel_name.to_string(),
            code_sha256_hex: self.code_sha256.clone(),
            stream_handle: stream.raw_handle() as u64,
            start_event_handle: start_handle,
            end_event_handle: end_handle,
            elapsed_ms,
        })
    }

    /// Explicitly unloads the HIP module, isolating the handle if `hipModuleUnload` fails.
    pub fn close(mut self) -> CoreResult<()> {
        self.closed = true;
        let handle = self.raw_module;
        self.raw_module = 0;
        self.functions.clear();
        self.driver.module_unload_scoped(self.ordinal, handle)
    }
}

#[cfg(unix)]
impl Drop for HipModule {
    fn drop(&mut self) {
        if !self.closed && self.raw_module != 0 {
            let handle = self.raw_module;
            self.raw_module = 0;
            self.closed = true;
            self.functions.clear();
            let _ = self.driver.module_unload_scoped(self.ordinal, handle);
        }
    }
}
