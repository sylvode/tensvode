//! Zero-sync 40-layer CUDA single-stream pipeline & CUDA Graph capture/invalidation controller
//! for DeepSeek-V4.1 (`DS41`), mirroring Apple Metal Phase 2E (`Ds41MetalVerifyPipe`).
//!
//! Guarantees strict hardware lifetime safety across:
//! - Single-stream 40-layer capture (`cuStreamBeginCapture` -> `cuStreamEndCapture` -> `cuGraphInstantiate`)
//! - Device-cursor replay (`d_step_pos`) across advancing decode positions with zero recapture
//! - Atomic invalidation + stream drain before `cuGraphExecDestroy` on:
//!   1. Session truncation / speculative rollback (`on_truncate_or_rollback`)
//!   2. Dynamic KV cache capacity expansion (`on_kv_capacity_resize`, up to `1,048,576` 1M baseline)
//!   3. Layer-plan / batch-bucket changes and bounded LRU eviction

#![allow(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_cuda_device::DynamicCudaDriver;

use super::CUDA_DS41_MAX_BATCH;

/// Mandatory 1M (`1,048,576` tokens) context baseline ceiling for CUDA DS41 KV caches.
pub const CUDA_DS41_CONTEXT_BASELINE_1M: usize = 1_048_576;
/// Default DeepSeek-V4.1 backbone layer depth (`40` layers).
pub const CUDA_DS41_DEFAULT_LAYERS: usize = 40;
/// Default initial dynamic KV capacity before geometric growth toward `1M`.
pub const CUDA_DS41_INITIAL_KV_CAPACITY: usize = 4_096;

/// Configuration for [`CudaDs41SingleStreamPipe`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDs41SingleStreamConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub sliding_window: usize,
    pub max_context_tokens: usize,
    pub initial_kv_capacity: usize,
    pub enable_cuda_graph: bool,
    pub max_cached_graphs: usize,
}

impl Default for CudaDs41SingleStreamConfig {
    fn default() -> Self {
        Self {
            num_layers: CUDA_DS41_DEFAULT_LAYERS,
            hidden_size: 5_120,
            sliding_window: 512,
            max_context_tokens: CUDA_DS41_CONTEXT_BASELINE_1M,
            initial_kv_capacity: CUDA_DS41_INITIAL_KV_CAPACITY,
            enable_cuda_graph: true,
            max_cached_graphs: 8,
        }
    }
}

impl CudaDs41SingleStreamConfig {
    pub fn validate(&self) -> CoreResult<()> {
        if self.num_layers == 0 || self.hidden_size == 0 || self.sliding_window == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamConfig::validate",
                "num_layers, hidden_size, and sliding_window must be >= 1",
            ));
        }
        if self.max_context_tokens == 0 || self.max_context_tokens > CUDA_DS41_CONTEXT_BASELINE_1M {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamConfig::validate",
                format!(
                    "max_context_tokens ({}) must be in 1..={CUDA_DS41_CONTEXT_BASELINE_1M}",
                    self.max_context_tokens
                ),
            ));
        }
        if self.initial_kv_capacity == 0 || self.initial_kv_capacity > self.max_context_tokens {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamConfig::validate",
                "initial_kv_capacity must be in 1..=max_context_tokens",
            ));
        }
        if self.max_cached_graphs == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamConfig::validate",
                "max_cached_graphs must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Cache key uniquely identifying a captured 40L single-stream CUDA Graph executable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CudaDs41GraphKey {
    pub batch_bucket: usize,
    pub num_layers: usize,
    pub kv_capacity_epoch: u64,
    pub truncate_epoch: u64,
    pub plan_fingerprint: u64,
}

/// Cause recorded whenever captured CUDA Graphs are drained and destroyed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaDs41GraphInvalidationReason {
    TruncateOrRollback,
    DynamicKvResize,
    PlanFingerprintChanged,
    LruEviction,
    Shutdown,
}

/// Telemetry counters exposed by [`CudaDs41SingleStreamPipe`] and [`CudaDs41GraphCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaDs41GraphStats {
    pub captures: u64,
    pub replays: u64,
    pub eager_steps: u64,
    pub invalidations_truncate: u64,
    pub invalidations_kv_resize: u64,
    pub invalidations_plan_change: u64,
    pub lru_evictions: u64,
    pub active_graphs: usize,
    pub current_kv_capacity: usize,
    pub kv_capacity_epoch: u64,
    pub truncate_epoch: u64,
}

/// Low-level CUDA stream & Graph capture driver operations (implemented by live
/// [`LiveCudaDriverGraphOps`] and hermetic unit-test mocks).
pub trait CudaDs41GraphOps {
    fn supports_graph_capture(&self) -> bool;
    fn synchronize_stream(&self, stream: usize) -> CoreResult<()>;
    fn stream_begin_capture(&self, stream: usize) -> CoreResult<()>;
    fn stream_end_capture(&self, stream: usize) -> CoreResult<usize>;
    fn graph_instantiate(&self, graph: usize) -> CoreResult<usize>;
    fn graph_destroy(&self, graph: usize);
    fn graph_exec_destroy(&self, exec: usize);
    fn launch_graph_exec(&self, exec: usize, stream: usize) -> CoreResult<()>;
}

/// Live NVIDIA CUDA Driver (`libcuda.so`) adapter implementing [`CudaDs41GraphOps`].
pub struct LiveCudaDriverGraphOps<'a> {
    driver: &'a DynamicCudaDriver,
}

impl<'a> LiveCudaDriverGraphOps<'a> {
    #[must_use]
    pub const fn new(driver: &'a DynamicCudaDriver) -> Self {
        Self { driver }
    }
}

impl CudaDs41GraphOps for LiveCudaDriverGraphOps<'_> {
    fn supports_graph_capture(&self) -> bool {
        self.driver.supports_graph_capture()
    }

    fn synchronize_stream(&self, stream: usize) -> CoreResult<()> {
        self.driver.synchronize_stream(stream)
    }

    fn stream_begin_capture(&self, stream: usize) -> CoreResult<()> {
        self.driver.stream_begin_capture(stream)
    }

    fn stream_end_capture(&self, stream: usize) -> CoreResult<usize> {
        self.driver.stream_end_capture(stream)
    }

    fn graph_instantiate(&self, graph: usize) -> CoreResult<usize> {
        self.driver.graph_instantiate(graph)
    }

    fn graph_destroy(&self, graph: usize) {
        self.driver.graph_destroy(graph);
    }

    fn graph_exec_destroy(&self, exec: usize) {
        self.driver.graph_exec_destroy(exec);
    }

    fn launch_graph_exec(&self, exec: usize, stream: usize) -> CoreResult<()> {
        self.driver.launch_graph_exec(exec, stream)
    }
}

/// Bounded LRU cache of captured `CUgraphExec` handles with mandatory stream-drain before destroy.
pub struct CudaDs41GraphCache {
    max_entries: usize,
    entries: HashMap<CudaDs41GraphKey, usize>,
    lru: VecDeque<CudaDs41GraphKey>,
    captures: u64,
    replays: u64,
    invalidations_truncate: u64,
    invalidations_kv_resize: u64,
    invalidations_plan_change: u64,
    lru_evictions: u64,
}

impl CudaDs41GraphCache {
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            lru: VecDeque::new(),
            captures: 0,
            replays: 0,
            invalidations_truncate: 0,
            invalidations_kv_resize: 0,
            invalidations_plan_change: 0,
            lru_evictions: 0,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Replays a cached graph for `key` if present, or captures `enqueue_fn` into a new graph,
    /// caches it, and launches it on `stream` with zero intermediate host syncs.
    pub fn replay_or_capture<O, F>(
        &mut self,
        ops: &O,
        stream: usize,
        key: CudaDs41GraphKey,
        enqueue_fn: F,
    ) -> CoreResult<bool>
    where
        O: CudaDs41GraphOps,
        F: FnOnce() -> CoreResult<()>,
    {
        if let Some(&exec) = self.entries.get(&key) {
            self.touch_lru(key);
            ops.launch_graph_exec(exec, stream)?;
            self.replays = self.replays.saturating_add(1);
            return Ok(true);
        }

        // Drain stream before capture so captured nodes start from a quiescent single-stream state.
        ops.synchronize_stream(stream)?;
        ops.stream_begin_capture(stream)?;
        let enq_res = enqueue_fn();
        let graph = ops.stream_end_capture(stream)?;
        if let Err(err) = enq_res {
            ops.graph_destroy(graph);
            return Err(err);
        }
        let exec = match ops.graph_instantiate(graph) {
            Ok(e) => {
                ops.graph_destroy(graph);
                e
            }
            Err(err) => {
                ops.graph_destroy(graph);
                return Err(err);
            }
        };

        self.evict_if_full(ops, stream)?;
        self.entries.insert(key, exec);
        self.lru.push_back(key);
        self.captures = self.captures.saturating_add(1);
        ops.launch_graph_exec(exec, stream)?;
        Ok(false)
    }

    /// Drains `stream` and destroys all cached `CUgraphExec` handles, recording the invalidation cause.
    pub fn invalidate_all<O: CudaDs41GraphOps>(
        &mut self,
        ops: &O,
        stream: usize,
        reason: CudaDs41GraphInvalidationReason,
    ) -> CoreResult<usize> {
        let destroyed = self.entries.len();
        if destroyed > 0 {
            // Mandatory stream drain prevents destroying an in-flight CUgraphExec or its pinned KV pointers.
            ops.synchronize_stream(stream)?;
            for (_, exec) in self.entries.drain() {
                ops.graph_exec_destroy(exec);
            }
            self.lru.clear();
        }
        match reason {
            CudaDs41GraphInvalidationReason::TruncateOrRollback => {
                self.invalidations_truncate = self.invalidations_truncate.saturating_add(1);
            }
            CudaDs41GraphInvalidationReason::DynamicKvResize => {
                self.invalidations_kv_resize = self.invalidations_kv_resize.saturating_add(1);
            }
            CudaDs41GraphInvalidationReason::PlanFingerprintChanged => {
                self.invalidations_plan_change = self.invalidations_plan_change.saturating_add(1);
            }
            CudaDs41GraphInvalidationReason::LruEviction
            | CudaDs41GraphInvalidationReason::Shutdown => {}
        }
        Ok(destroyed)
    }

    fn touch_lru(&mut self, key: CudaDs41GraphKey) {
        if let Some(pos) = self.lru.iter().position(|&k| k == key) {
            self.lru.remove(pos);
        }
        self.lru.push_back(key);
    }

    fn evict_if_full<O: CudaDs41GraphOps>(&mut self, ops: &O, stream: usize) -> CoreResult<()> {
        while self.entries.len() >= self.max_entries {
            let Some(old_key) = self.lru.pop_front() else {
                break;
            };
            if let Some(old_exec) = self.entries.remove(&old_key) {
                ops.synchronize_stream(stream)?;
                ops.graph_exec_destroy(old_exec);
                self.lru_evictions = self.lru_evictions.saturating_add(1);
            }
        }
        Ok(())
    }
}

/// Zero-sync 40-layer CUDA single-stream & CUDA Graph execution controller for DS41.
///
/// Tracks device-side `step_pos`, ping-pong `h4` buffer polarity, dynamic KV capacity expansion
/// (`4096 -> 1,048,576`), and strict truncate/rollback/resize invalidation & recapture.
pub struct CudaDs41SingleStreamPipe {
    cfg: CudaDs41SingleStreamConfig,
    stream: usize,
    step_pos: usize,
    h4_flip: bool,
    kv_capacity_slots: usize,
    kv_capacity_epoch: u64,
    truncate_epoch: u64,
    last_plan_fingerprint: Option<u64>,
    eager_steps: u64,
    cache: CudaDs41GraphCache,
}

impl CudaDs41SingleStreamPipe {
    pub fn new(cfg: CudaDs41SingleStreamConfig, stream: usize) -> CoreResult<Self> {
        cfg.validate()?;
        let max_cached = cfg.max_cached_graphs;
        let init_kv = cfg.initial_kv_capacity;
        Ok(Self {
            cfg,
            stream,
            step_pos: 0,
            h4_flip: false,
            kv_capacity_slots: init_kv,
            kv_capacity_epoch: 0,
            truncate_epoch: 0,
            last_plan_fingerprint: None,
            eager_steps: 0,
            cache: CudaDs41GraphCache::new(max_cached),
        })
    }

    #[must_use]
    pub const fn config(&self) -> &CudaDs41SingleStreamConfig {
        &self.cfg
    }

    #[must_use]
    pub const fn step_pos(&self) -> usize {
        self.step_pos
    }

    #[must_use]
    pub const fn h4_flip(&self) -> bool {
        self.h4_flip
    }

    #[must_use]
    pub fn stats(&self) -> CudaDs41GraphStats {
        CudaDs41GraphStats {
            captures: self.cache.captures,
            replays: self.cache.replays,
            eager_steps: self.eager_steps,
            invalidations_truncate: self.cache.invalidations_truncate,
            invalidations_kv_resize: self.cache.invalidations_kv_resize,
            invalidations_plan_change: self.cache.invalidations_plan_change,
            lru_evictions: self.cache.lru_evictions,
            active_graphs: self.cache.len(),
            current_kv_capacity: self.kv_capacity_slots,
            kv_capacity_epoch: self.kv_capacity_epoch,
            truncate_epoch: self.truncate_epoch,
        }
    }

    /// Computes the next geometric KV capacity up to `self.cfg.max_context_tokens` (1M baseline).
    #[must_use]
    pub fn next_kv_capacity_for(&self, needed_tokens: usize) -> usize {
        let mut cap = self.kv_capacity_slots.max(1);
        while cap < needed_tokens && cap < self.cfg.max_context_tokens {
            cap = cap.saturating_mul(2).min(self.cfg.max_context_tokens);
        }
        cap.min(self.cfg.max_context_tokens)
    }

    /// Ensures KV capacity covers `needed_tokens` (up to `1,048,576`). When growth is required,
    /// drains the stream, destroys stale CUDA Graphs, bumps `kv_capacity_epoch`, and returns
    /// `Ok(Some(new_capacity))` so the caller reallocates device KV buffers safely before recapture.
    pub fn ensure_kv_capacity_for_pos<O: CudaDs41GraphOps>(
        &mut self,
        ops: &O,
        needed_tokens: usize,
    ) -> CoreResult<Option<usize>> {
        if needed_tokens > self.cfg.max_context_tokens {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamPipe::ensure_kv_capacity_for_pos",
                format!(
                    "requested KV length {needed_tokens} exceeds 1M baseline {}",
                    self.cfg.max_context_tokens
                ),
            ));
        }
        if needed_tokens <= self.kv_capacity_slots {
            return Ok(None);
        }
        let next_cap = self.next_kv_capacity_for(needed_tokens);
        self.on_kv_capacity_resize(ops, next_cap)?;
        Ok(Some(next_cap))
    }

    /// Invalidates & destroys all captured CUDA Graphs after session truncation or speculative
    /// rollback to `new_pos`, bumping `truncate_epoch` so stale slot graphs can never replay.
    pub fn on_truncate_or_rollback<O: CudaDs41GraphOps>(
        &mut self,
        ops: &O,
        new_pos: usize,
    ) -> CoreResult<usize> {
        if new_pos > self.cfg.max_context_tokens {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamPipe::on_truncate_or_rollback",
                "rollback position exceeds max_context_tokens",
            ));
        }
        let destroyed = self.cache.invalidate_all(
            ops,
            self.stream,
            CudaDs41GraphInvalidationReason::TruncateOrRollback,
        )?;
        self.truncate_epoch = self.truncate_epoch.saturating_add(1);
        self.step_pos = new_pos;
        Ok(destroyed)
    }

    /// Invalidates & destroys all captured CUDA Graphs when KV buffers grow/reallocate to
    /// `new_capacity_slots`, bumping `kv_capacity_epoch` to prevent dangling-pointer replay.
    pub fn on_kv_capacity_resize<O: CudaDs41GraphOps>(
        &mut self,
        ops: &O,
        new_capacity_slots: usize,
    ) -> CoreResult<usize> {
        if new_capacity_slots == 0 || new_capacity_slots > self.cfg.max_context_tokens {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamPipe::on_kv_capacity_resize",
                format!(
                    "new_capacity_slots ({new_capacity_slots}) out of 1..={}",
                    self.cfg.max_context_tokens
                ),
            ));
        }
        let destroyed = self.cache.invalidate_all(
            ops,
            self.stream,
            CudaDs41GraphInvalidationReason::DynamicKvResize,
        )?;
        self.kv_capacity_slots = new_capacity_slots;
        self.kv_capacity_epoch = self.kv_capacity_epoch.saturating_add(1);
        Ok(destroyed)
    }

    /// Executes one zero-sync 40-layer single-stream step for `m_tokens` (`1..=8`) at `step_pos`:
    /// 1. Validates 1M ceiling & dynamically expands KV capacity (auto-invalidating graphs if grown).
    /// 2. If `plan_fingerprint` changed (e.g., layer routing/quantization hot-swap), invalidates stale graphs.
    /// 3. Launches via captured `CUgraphExec` (replaying on hit, capturing on miss), or falls back to
    ///    eager single-stream execution if CUDA Graph capture is disabled or unsupported by the driver.
    ///
    /// Returns `Ok(true)` if executed via CUDA Graph replay, `Ok(false)` on capture or eager step.
    pub fn execute_single_stream_step<O, F>(
        &mut self,
        ops: &O,
        m_tokens: usize,
        step_pos: usize,
        plan_fingerprint: u64,
        enqueue_40l_fn: F,
    ) -> CoreResult<bool>
    where
        O: CudaDs41GraphOps,
        F: FnOnce(usize, usize) -> CoreResult<()>,
    {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamPipe::execute_single_stream_step",
                format!("m_tokens ({m_tokens}) must be in 1..={CUDA_DS41_MAX_BATCH}"),
            ));
        }
        let end_pos = step_pos.checked_add(m_tokens).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41SingleStreamPipe::execute_single_stream_step",
                "step_pos + m_tokens overflow",
            )
        })?;
        let _ = self.ensure_kv_capacity_for_pos(ops, end_pos)?;

        if let Some(prev_fp) = self.last_plan_fingerprint
            && prev_fp != plan_fingerprint
        {
            let _ = self.cache.invalidate_all(
                ops,
                self.stream,
                CudaDs41GraphInvalidationReason::PlanFingerprintChanged,
            )?;
        }
        self.last_plan_fingerprint = Some(plan_fingerprint);
        self.step_pos = step_pos;

        let replayed = if self.cfg.enable_cuda_graph && ops.supports_graph_capture() {
            let key = CudaDs41GraphKey {
                batch_bucket: m_tokens,
                num_layers: self.cfg.num_layers,
                kv_capacity_epoch: self.kv_capacity_epoch,
                truncate_epoch: self.truncate_epoch,
                plan_fingerprint,
            };
            let n_layers = self.cfg.num_layers;
            self.cache
                .replay_or_capture(ops, self.stream, key, || enqueue_40l_fn(n_layers, m_tokens))?
        } else {
            enqueue_40l_fn(self.cfg.num_layers, m_tokens)?;
            self.eager_steps = self.eager_steps.saturating_add(1);
            false
        };

        self.step_pos = end_pos;
        if self.cfg.num_layers % 2 == 1 {
            self.h4_flip = !self.h4_flip;
        }
        Ok(replayed)
    }

    /// Drains stream and destroys all cached `CUgraphExec` handles cleanly on teardown.
    pub fn shutdown<O: CudaDs41GraphOps>(&mut self, ops: &O) -> CoreResult<usize> {
        self.cache
            .invalidate_all(ops, self.stream, CudaDs41GraphInvalidationReason::Shutdown)
    }
}

/// Live NVIDIA GPU-bound 40-layer single-stream + CUDA Graph session holding device `d_step_pos`.
pub struct CudaDs41LiveSingleStreamSession {
    driver: Arc<DynamicCudaDriver>,
    ctx: usize,
    stream: usize,
    d_step_pos: u64,
    pipe: CudaDs41SingleStreamPipe,
}

unsafe impl Send for CudaDs41LiveSingleStreamSession {}

impl CudaDs41LiveSingleStreamSession {
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        ctx: usize,
        stream: usize,
        cfg: CudaDs41SingleStreamConfig,
    ) -> CoreResult<Self> {
        driver.set_current_context(ctx)?;
        let d_step_pos = driver.alloc_device_bytes(16)?;
        let pipe = match CudaDs41SingleStreamPipe::new(cfg, stream) {
            Ok(p) => p,
            Err(err) => {
                let _ = driver.free_device_bytes(d_step_pos);
                return Err(err);
            }
        };
        Ok(Self {
            driver,
            ctx,
            stream,
            d_step_pos,
            pipe,
        })
    }

    #[must_use]
    pub const fn device_step_pos_ptr(&self) -> u64 {
        self.d_step_pos
    }

    #[must_use]
    pub fn stats(&self) -> CudaDs41GraphStats {
        self.pipe.stats()
    }

    /// Uploads `step_pos` asynchronously to device `d_step_pos` so replayed graphs read fresh slots.
    pub fn update_device_step_pos(&self, step_pos: usize) -> CoreResult<()> {
        self.driver.set_current_context(self.ctx)?;
        let pos_u32 = u32::try_from(step_pos).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41LiveSingleStreamSession::update_device_step_pos",
                "step_pos exceeds u32::MAX",
            )
        })?;
        self.driver
            .memcpy_htod_async(self.d_step_pos, &pos_u32.to_le_bytes(), self.stream)
    }

    /// Drains stream and invalidates captured graphs on session rollback / truncation.
    pub fn on_truncate_or_rollback(&mut self, new_pos: usize) -> CoreResult<usize> {
        self.driver.set_current_context(self.ctx)?;
        let ops = LiveCudaDriverGraphOps::new(&self.driver);
        let n = self.pipe.on_truncate_or_rollback(&ops, new_pos)?;
        self.update_device_step_pos(new_pos)?;
        Ok(n)
    }

    /// Drains stream and invalidates captured graphs when KV capacity resizes toward 1M.
    pub fn on_kv_capacity_resize(&mut self, new_capacity_slots: usize) -> CoreResult<usize> {
        self.driver.set_current_context(self.ctx)?;
        let ops = LiveCudaDriverGraphOps::new(&self.driver);
        self.pipe.on_kv_capacity_resize(&ops, new_capacity_slots)
    }

    /// Executes one 40L single-stream step via CUDA Graph replay/capture on the live driver.
    pub fn execute_step<F>(
        &mut self,
        m_tokens: usize,
        step_pos: usize,
        plan_fingerprint: u64,
        enqueue_40l_fn: F,
    ) -> CoreResult<bool>
    where
        F: FnOnce(usize, usize) -> CoreResult<()>,
    {
        self.driver.set_current_context(self.ctx)?;
        self.update_device_step_pos(step_pos)?;
        let ops = LiveCudaDriverGraphOps::new(&self.driver);
        self.pipe.execute_single_stream_step(
            &ops,
            m_tokens,
            step_pos,
            plan_fingerprint,
            enqueue_40l_fn,
        )
    }
}

impl Drop for CudaDs41LiveSingleStreamSession {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.ctx);
        let ops = LiveCudaDriverGraphOps::new(&self.driver);
        let _ = self.pipe.shutdown(&ops);
        if self.d_step_pos != 0 {
            let _ = self.driver.free_device_bytes(self.d_step_pos);
            self.d_step_pos = 0;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Default)]
    struct MockGraphDriver {
        capture_supported: bool,
        next_graph: RefCell<usize>,
        next_exec: RefCell<usize>,
        live_graphs: RefCell<Vec<usize>>,
        live_execs: RefCell<Vec<usize>>,
        sync_count: RefCell<usize>,
        launch_count: RefCell<usize>,
        fail_instantiate: bool,
    }

    impl MockGraphDriver {
        fn new(capture_supported: bool) -> Self {
            Self {
                capture_supported,
                next_graph: RefCell::new(100),
                next_exec: RefCell::new(500),
                ..Self::default()
            }
        }
    }

    impl CudaDs41GraphOps for MockGraphDriver {
        fn supports_graph_capture(&self) -> bool {
            self.capture_supported
        }

        fn synchronize_stream(&self, _stream: usize) -> CoreResult<()> {
            *self.sync_count.borrow_mut() += 1;
            Ok(())
        }

        fn stream_begin_capture(&self, _stream: usize) -> CoreResult<()> {
            Ok(())
        }

        fn stream_end_capture(&self, _stream: usize) -> CoreResult<usize> {
            let mut g = self.next_graph.borrow_mut();
            *g += 1;
            let id = *g;
            self.live_graphs.borrow_mut().push(id);
            Ok(id)
        }

        fn graph_instantiate(&self, _graph: usize) -> CoreResult<usize> {
            if self.fail_instantiate {
                return Err(CoreError::Unsupported("simulated instantiate failure"));
            }
            let mut e = self.next_exec.borrow_mut();
            *e += 1;
            let id = *e;
            self.live_execs.borrow_mut().push(id);
            Ok(id)
        }

        fn graph_destroy(&self, graph: usize) {
            self.live_graphs.borrow_mut().retain(|&x| x != graph);
        }

        fn graph_exec_destroy(&self, exec: usize) {
            self.live_execs.borrow_mut().retain(|&x| x != exec);
        }

        fn launch_graph_exec(&self, exec: usize, _stream: usize) -> CoreResult<()> {
            assert!(
                self.live_execs.borrow().contains(&exec),
                "attempted launch of destroyed/stale CUgraphExec {exec}"
            );
            *self.launch_count.borrow_mut() += 1;
            Ok(())
        }
    }

    #[test]
    fn cuda_40l_single_stream_graph_capture_replay_truncate_and_1m_dynamic_kv_invalidation() {
        let drv = MockGraphDriver::new(true);
        let cfg = CudaDs41SingleStreamConfig {
            num_layers: 40,
            initial_kv_capacity: 4_096,
            max_context_tokens: CUDA_DS41_CONTEXT_BASELINE_1M,
            max_cached_graphs: 2,
            ..CudaDs41SingleStreamConfig::default()
        };
        let mut pipe = CudaDs41SingleStreamPipe::new(cfg, 0xCAFE).unwrap();

        // 1. First M=1 step captures 40L graph; subsequent advancing steps replay with 0 recaptures!
        let mut captured_layers = 0_usize;
        let hit0 = pipe
            .execute_single_stream_step(&drv, 1, 10, 0xABCD, |n_layers, m| {
                captured_layers = n_layers;
                assert_eq!(m, 1);
                Ok(())
            })
            .unwrap();
        assert!(!hit0);
        assert_eq!(captured_layers, 40);
        for pos in 11..15 {
            let hit = pipe
                .execute_single_stream_step(&drv, 1, pos, 0xABCD, |_, _| {
                    panic!("replay must not re-enqueue 40L body")
                })
                .unwrap();
            assert!(hit);
        }
        assert_eq!(pipe.stats().captures, 1);
        assert_eq!(pipe.stats().replays, 4);

        // 2. Speculative M=6 verify bucket caches separately without evicting M=1 (`max_cached=2`).
        let hit_m6 = pipe
            .execute_single_stream_step(&drv, 6, 15, 0xABCD, |n, m| {
                assert_eq!((n, m), (40, 6));
                Ok(())
            })
            .unwrap();
        assert!(!hit_m6);
        assert_eq!(pipe.stats().active_graphs, 2);
        assert_eq!(drv.live_execs.borrow().len(), 2);

        // 3. Truncate / rollback invalidates & drains ALL stale graphs, bumps truncate_epoch, and rebuilds cleanly!
        let destroyed = pipe.on_truncate_or_rollback(&drv, 12).unwrap();
        assert_eq!(destroyed, 2);
        assert!(drv.live_execs.borrow().is_empty());
        assert_eq!(pipe.stats().truncate_epoch, 1);
        assert_eq!(pipe.stats().invalidations_truncate, 1);

        let hit_after_rb = pipe
            .execute_single_stream_step(&drv, 6, 12, 0xABCD, |_, _| Ok(()))
            .unwrap();
        assert!(!hit_after_rb, "must recapture after rollback invalidation");
        assert_eq!(pipe.stats().captures, 3);

        // 4. Dynamic KV expansion (4096 -> 32768 -> 1,048,576) auto-invalidates stale KV pointer graphs!
        let hit_32k = pipe
            .execute_single_stream_step(&drv, 6, 32_764, 0xABCD, |_, _| Ok(()))
            .unwrap();
        assert!(!hit_32k);
        assert_eq!(pipe.stats().current_kv_capacity, 65_536);
        assert_eq!(pipe.stats().kv_capacity_epoch, 1);
        assert_eq!(pipe.stats().invalidations_kv_resize, 1);
        assert_eq!(drv.live_execs.borrow().len(), 1);

        let hit_1m = pipe
            .execute_single_stream_step(
                &drv,
                1,
                CUDA_DS41_CONTEXT_BASELINE_1M - 1,
                0xABCD,
                |_, _| Ok(()),
            )
            .unwrap();
        assert!(!hit_1m);
        assert_eq!(
            pipe.stats().current_kv_capacity,
            CUDA_DS41_CONTEXT_BASELINE_1M
        );
        assert_eq!(pipe.stats().kv_capacity_epoch, 2);

        // 5. Exceeding 1M context baseline fails closed with BlockGeometry!
        let err = pipe
            .execute_single_stream_step(
                &drv,
                2,
                CUDA_DS41_CONTEXT_BASELINE_1M - 1,
                0xABCD,
                |_, _| Ok(()),
            )
            .unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::BlockGeometry));

        // 6. Clean shutdown destroys every live CUgraphExec & CUgraph handle (zero leaks!).
        pipe.shutdown(&drv).unwrap();
        assert!(drv.live_execs.borrow().is_empty());
        assert!(drv.live_graphs.borrow().is_empty());
    }

    #[test]
    fn cuda_graph_capture_failure_and_eager_fallback_leak_zero_handles() {
        // Eager fallback when driver lacks capture support.
        let eager_drv = MockGraphDriver::new(false);
        let mut pipe =
            CudaDs41SingleStreamPipe::new(CudaDs41SingleStreamConfig::default(), 1).unwrap();
        let mut ran = 0;
        let hit = pipe
            .execute_single_stream_step(&eager_drv, 1, 0, 1, |_, _| {
                ran += 1;
                Ok(())
            })
            .unwrap();
        assert!(!hit);
        assert_eq!(ran, 1);
        assert_eq!(pipe.stats().eager_steps, 1);
        assert_eq!(pipe.stats().captures, 0);

        // Capture error cleans up raw CUgraph cleanly.
        let mut bad_drv = MockGraphDriver::new(true);
        bad_drv.fail_instantiate = true;
        let mut pipe2 =
            CudaDs41SingleStreamPipe::new(CudaDs41SingleStreamConfig::default(), 2).unwrap();
        assert!(
            pipe2
                .execute_single_stream_step(&bad_drv, 1, 0, 1, |_, _| Ok(()))
                .is_err()
        );
        assert!(bad_drv.live_graphs.borrow().is_empty());
        assert!(bad_drv.live_execs.borrow().is_empty());
    }
}
