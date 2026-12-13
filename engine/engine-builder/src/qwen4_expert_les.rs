//! Clean-room Lookahead Expert Scheduling (`LES`) + I/O admission controller for
//! `Qwen4ExpGgufEngine` streaming MoE execution.
//!
//! Strictly separates real demand reads from speculative lookahead prefetches,
//! always preserves demand bandwidth capacity, and guarantees that the actual
//! layer router output remains the sole mathematical authority for compute.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::ShardedGgufReader;

use crate::qwen4_expert_async_io::{
    AsyncExpertPrefetcher, AsyncPrefetchJob, AsyncPrefetchOutcome, CompletedPrefetch,
    ProjectionFileSpan,
};
use crate::qwen4_expert_pool::{
    ExecutionBackendKind, ExpertKey, ExpertPool, ExpertProjection, ExpertSource,
    ExpertStreamingMetrics, ExpertTriplePayload, ReclaimOutcome, StreamingScratchBuffers,
};
use crate::qwen4_gguf::{
    QuantizedGgmlMatrix, StreamingMoeSlabRef, matvec_quantized, moe_single_expert_matvec_into,
    silu_f32,
};
use crate::qwen4_math::select_top_k_softmax_first;

/// Independent toggle controlling cross-layer Lookahead Expert Scheduling (LES).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookaheadMode {
    /// No lookahead prediction or prefetching (pure demand streaming / cache baseline).
    Off,
    /// Computes next-layer router predictions and logs hit-rate & prediction latency
    /// without issuing any speculative I/O reads.
    ShadowObserve,
    /// Runs 1-layer lookahead prefetching into `ExpertPool` subject to I/O admission limits.
    ActiveOneLayer,
}

impl LookaheadMode {
    /// Parses `TV_EXPERT_LES` (`off` | `shadow` | `1layer`), defaulting to `Off`.
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var("TV_EXPERT_LES")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "shadow" | "observe" => Self::ShadowObserve,
            "1" | "1layer" | "active" | "true" => Self::ActiveOneLayer,
            _ => Self::Off,
        }
    }
}

/// Priority classification for expert I/O admission control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoAdmissionClass {
    /// Real routed expert required by the active layer.
    Demand,
    /// Speculative lookahead prefetch for the next layer.
    Prefetch,
    /// Previously in-flight prefetch promoted to real demand upon router match.
    PromotedPrefetch,
}

/// Dual byte- and concurrency-throttled admission controller reserving demand capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoAdmissionController {
    pub max_concurrent_io: usize,
    pub reserved_demand_slots: usize,
    pub max_prefetch_bytes_per_step: usize,
    active_demand_io: usize,
    active_prefetch_io: usize,
    prefetch_bytes_this_step: usize,
}

impl IoAdmissionController {
    #[must_use]
    pub fn new(
        max_concurrent_io: usize,
        reserved_demand_slots: usize,
        max_prefetch_bytes_per_step: usize,
    ) -> Self {
        let cap = max_concurrent_io.max(1);
        let reserved = reserved_demand_slots.clamp(1, cap);
        Self {
            max_concurrent_io: cap,
            reserved_demand_slots: reserved,
            max_prefetch_bytes_per_step,
            active_demand_io: 0,
            active_prefetch_io: 0,
            prefetch_bytes_this_step: 0,
        }
    }

    pub fn begin_step(&mut self) {
        self.prefetch_bytes_this_step = 0;
    }

    /// Checks and reserves an I/O slot for `class`. Demand always has reserved capacity;
    /// prefetch cannot consume demand-reserved slots or exceed per-step byte ceiling.
    pub fn try_admit(&mut self, class: IoAdmissionClass, bytes: usize, shrinking: bool) -> bool {
        let total_active = self
            .active_demand_io
            .saturating_add(self.active_prefetch_io);
        match class {
            IoAdmissionClass::Demand | IoAdmissionClass::PromotedPrefetch => {
                if total_active < self.max_concurrent_io
                    || self.active_demand_io < self.reserved_demand_slots
                {
                    self.active_demand_io = self.active_demand_io.saturating_add(1);
                    true
                } else {
                    false
                }
            }
            IoAdmissionClass::Prefetch => {
                if shrinking {
                    return false;
                }
                let prefetch_cap = self
                    .max_concurrent_io
                    .saturating_sub(self.reserved_demand_slots);
                if prefetch_cap == 0 || self.active_prefetch_io >= prefetch_cap {
                    return false;
                }
                if total_active >= self.max_concurrent_io {
                    return false;
                }
                if self.prefetch_bytes_this_step.saturating_add(bytes)
                    > self.max_prefetch_bytes_per_step
                {
                    return false;
                }
                self.active_prefetch_io = self.active_prefetch_io.saturating_add(1);
                self.prefetch_bytes_this_step = self.prefetch_bytes_this_step.saturating_add(bytes);
                true
            }
        }
    }

    pub fn release(&mut self, class: IoAdmissionClass) {
        match class {
            IoAdmissionClass::Demand | IoAdmissionClass::PromotedPrefetch => {
                self.active_demand_io = self.active_demand_io.saturating_sub(1);
            }
            IoAdmissionClass::Prefetch => {
                self.active_prefetch_io = self.active_prefetch_io.saturating_sub(1);
            }
        }
    }

    /// Promotes an active prefetch slot into a demand slot without adding total concurrency.
    pub fn promote_prefetch(&mut self) {
        if self.active_prefetch_io > 0 {
            self.active_prefetch_io -= 1;
            self.active_demand_io = self.active_demand_io.saturating_add(1);
        }
    }
}

/// References to one layer's three streaming MoE projection slabs.
pub struct StreamingLayerSlabs<'a> {
    pub layer_idx: usize,
    pub gate: &'a StreamingMoeSlabRef,
    pub up: &'a StreamingMoeSlabRef,
    pub down: &'a StreamingMoeSlabRef,
}

/// Optional next-layer lookahead target (router + streaming slabs).
pub struct NextLayerLookahead<'a> {
    pub router: &'a QuantizedGgmlMatrix,
    pub slabs: StreamingLayerSlabs<'a>,
    pub top_k: usize,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_metal_core::{DeviceExpertKey, DeviceExpertMap};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
struct PersistentMetalExpertMaps {
    max_slots: usize,
    gate: Option<DeviceExpertMap>,
    up: Option<DeviceExpertMap>,
    down: Option<DeviceExpertMap>,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
impl PersistentMetalExpertMaps {
    fn new(max_slots: usize) -> Self {
        Self {
            max_slots: max_slots.clamp(1, 64),
            gate: None,
            up: None,
            down: None,
        }
    }

    fn clear_under_pressure(&mut self) {
        if let Some(m) = &mut self.gate {
            let _ = m.notify_memory_pressure();
        }
        if let Some(m) = &mut self.up {
            let _ = m.notify_memory_pressure();
        }
        if let Some(m) = &mut self.down {
            let _ = m.notify_memory_pressure();
        }
    }

    fn ensure_map(
        slot: &mut Option<DeviceExpertMap>,
        ggml_type: u32,
        in_dim: usize,
        out_dim: usize,
        cap: usize,
    ) -> Option<&mut DeviceExpertMap> {
        let needs_new = slot
            .as_ref()
            .is_none_or(|m| !m.matches_shape(ggml_type, in_dim, out_dim));
        if needs_new {
            let created = DeviceExpertMap::new(cap, ggml_type, in_dim, out_dim).ok()?;
            if !created.has_persistent_metal_slab() {
                return None;
            }
            *slot = Some(created);
        }
        slot.as_mut()
    }

    #[allow(clippy::too_many_arguments)]
    fn try_eval_single(
        &mut self,
        model_fingerprint: u64,
        layer_idx: usize,
        expert_id: u32,
        gate_raw: &[u8],
        up_raw: &[u8],
        down_raw: &[u8],
        slabs: &StreamingLayerSlabs<'_>,
        x: &[f32],
        weight: f32,
        gate_out: &mut [f32],
        up_out: &mut [f32],
        act_buf: &mut [f32],
        down_out: &mut [f32],
        acc_out: &mut [f32],
    ) -> Option<CoreResult<bool>> {
        let cap = self.max_slots;
        let g_map = Self::ensure_map(
            &mut self.gate,
            slabs.gate.ggml_type,
            slabs.gate.in_dim,
            slabs.gate.out_dim,
            cap,
        )?;
        let g_key = DeviceExpertKey {
            model_fingerprint,
            layer_idx,
            expert_id,
            proj_tag: 0,
        };
        let gpu_g = match g_map.execute_single_expert_into(g_key, gate_raw, x, 1.0_f32, gate_out) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };

        let u_map = Self::ensure_map(
            &mut self.up,
            slabs.up.ggml_type,
            slabs.up.in_dim,
            slabs.up.out_dim,
            cap,
        )?;
        let u_key = DeviceExpertKey {
            model_fingerprint,
            layer_idx,
            expert_id,
            proj_tag: 1,
        };
        let gpu_u = match u_map.execute_single_expert_into(u_key, up_raw, x, 1.0_f32, up_out) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };

        for ((dst, &g), &u) in act_buf.iter_mut().zip(gate_out.iter()).zip(up_out.iter()) {
            *dst = silu_f32(g) * u;
        }

        let d_map = Self::ensure_map(
            &mut self.down,
            slabs.down.ggml_type,
            slabs.down.in_dim,
            slabs.down.out_dim,
            cap,
        )?;
        let d_key = DeviceExpertKey {
            model_fingerprint,
            layer_idx,
            expert_id,
            proj_tag: 2,
        };
        let gpu_d =
            match d_map.execute_single_expert_into(d_key, down_raw, act_buf, weight, down_out) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };

        for (o, &d) in acc_out.iter_mut().zip(down_out.iter()) {
            *o += d;
        }
        Some(Ok(gpu_g && gpu_u && gpu_d))
    }
}

/// Coordinates reusable scratch buffers, bounded `ExpertPool`, I/O admission, and optional
/// 1-layer Lookahead Expert Scheduling (`LES`) for streaming Qwen4 MoE layers.
pub struct ExpertScheduler {
    source: ExpertSource,
    pool: Option<ExpertPool>,
    admission: IoAdmissionController,
    lookahead_mode: LookaheadMode,
    scratch: StreamingScratchBuffers,
    metrics: ExpertStreamingMetrics,
    shadow_predictions: BTreeMap<usize, BTreeSet<u32>>,
    prefetcher: Option<AsyncExpertPrefetcher>,
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    metal_maps: PersistentMetalExpertMaps,
}

impl ExpertScheduler {
    /// Creates a reusable-buffer-only scheduler (`pool = None`, WP-B zero-alloc streaming).
    #[must_use]
    pub fn new_reuse_only(model_fingerprint: u64, scratch: StreamingScratchBuffers) -> Self {
        Self {
            source: ExpertSource::new(model_fingerprint),
            pool: None,
            admission: IoAdmissionController::new(4, 2, 0),
            lookahead_mode: LookaheadMode::Off,
            scratch,
            metrics: ExpertStreamingMetrics::default(),
            shadow_predictions: BTreeMap::new(),
            prefetcher: None,
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            metal_maps: PersistentMetalExpertMaps::new(16),
        }
    }

    /// Creates a bounded-pool scheduler with optional LES (`WP-C` + `WP-D`).
    pub fn new_pooled(
        model_fingerprint: u64,
        max_slots: usize,
        max_bytes: usize,
        lookahead_mode: LookaheadMode,
        scratch: StreamingScratchBuffers,
    ) -> CoreResult<Self> {
        let pool = ExpertPool::new(model_fingerprint, max_slots, max_bytes)?;
        let max_prefetch_bytes = (max_bytes / 2).max(1);
        Ok(Self {
            source: ExpertSource::new(model_fingerprint),
            pool: Some(pool),
            admission: IoAdmissionController::new(10, 2, max_prefetch_bytes),
            lookahead_mode,
            scratch,
            metrics: ExpertStreamingMetrics::default(),
            shadow_predictions: BTreeMap::new(),
            prefetcher: None,
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            metal_maps: PersistentMetalExpertMaps::new(max_slots.min(32)),
        })
    }

    #[must_use]
    pub const fn lookahead_mode(&self) -> LookaheadMode {
        self.lookahead_mode
    }

    pub fn set_lookahead_mode(&mut self, mode: LookaheadMode) {
        self.lookahead_mode = mode;
    }

    #[must_use]
    pub fn metrics(&self) -> &ExpertStreamingMetrics {
        &self.metrics
    }

    #[must_use]
    pub fn scratch(&self) -> &StreamingScratchBuffers {
        &self.scratch
    }

    #[must_use]
    pub fn pool(&self) -> Option<&ExpertPool> {
        self.pool.as_ref()
    }

    pub fn pool_mut(&mut self) -> Option<&mut ExpertPool> {
        self.pool.as_mut()
    }

    pub fn begin_decode_step(&mut self) {
        self.admission.begin_step();
        if let Some(pool) = &mut self.pool {
            pool.on_step_tick();
        }
    }

    /// Applies OS memory pressure (`onTrimMemory` / iOS warning) directly to the live `ExpertPool`
    /// and persistent Metal device expert slab maps.
    pub fn notify_memory_pressure(&mut self, target_free_bytes: usize) -> ReclaimOutcome {
        self.cancel_and_drain_prefetches();
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        self.metal_maps.clear_under_pressure();
        if let Some(pool) = &mut self.pool {
            pool.shrink_under_pressure(target_free_bytes, &mut self.metrics)
        } else {
            ReclaimOutcome::FailedInsufficientFreeable
        }
    }

    /// Drains any completed asynchronous background prefetches into `ExpertPool` without blocking.
    pub fn drain_completed_prefetches(&mut self) {
        let completed = match &self.prefetcher {
            Some(pf) => pf.drain_completed(),
            None => return,
        };
        for item in completed {
            self.apply_completed_prefetch(item, false);
        }
    }

    /// Cancels all queued async prefetches and drains any in-flight reads before pool shrink/eviction.
    pub fn cancel_and_drain_prefetches(&mut self) {
        let completed = match &self.prefetcher {
            Some(pf) => pf.cancel_and_drain_all(),
            None => return,
        };
        for item in completed {
            self.apply_completed_prefetch(item, false);
        }
    }

    fn apply_completed_prefetch(
        &mut self,
        item: CompletedPrefetch,
        acquire_lease_immediately: bool,
    ) -> Option<crate::qwen4_expert_pool::ExpertSlotLease> {
        self.admission.release(IoAdmissionClass::Prefetch);
        let pool = self.pool.as_mut()?;
        match item.outcome {
            AsyncPrefetchOutcome::Loaded(payload) => {
                self.metrics.physical_reads = self.metrics.physical_reads.saturating_add(3);
                self.metrics.physical_bytes_read = self
                    .metrics
                    .physical_bytes_read
                    .saturating_add(item.bytes_read as u64);
                let lease = pool
                    .publish_complete(
                        item.ticket,
                        payload,
                        acquire_lease_immediately,
                        &mut self.metrics,
                    )
                    .ok()
                    .flatten();
                self.metrics.peak_pool_bytes =
                    self.metrics.peak_pool_bytes.max(pool.peak_total_bytes());
                lease
            }
            AsyncPrefetchOutcome::Cancelled | AsyncPrefetchOutcome::Failed(_) => {
                pool.fail_load(item.ticket);
                None
            }
        }
    }

    fn ensure_prefetcher(&mut self, reader: &ShardedGgufReader) -> bool {
        if self.prefetcher.is_some() {
            return true;
        }
        let max_q = self
            .pool
            .as_ref()
            .map_or(0, |p| p.max_slots().saturating_sub(2).min(16));
        if max_q == 0 {
            return false;
        }
        if let Ok(handle) = reader.clone_read_handle() {
            if let Ok(pf) = AsyncExpertPrefetcher::spawn(handle, 2, max_q) {
                self.prefetcher = Some(pf);
                return true;
            }
        }
        false
    }

    /// Executes one streaming MoE layer with exact per-expert SwiGLU math order:
    /// `out += weight * down(silu(gate(x)) * up(x))`, using borrowed slices and zero
    /// per-expert temporary heap allocations.
    pub fn execute_moe_layer(
        &mut self,
        reader: &ShardedGgufReader,
        slabs: &StreamingLayerSlabs<'_>,
        x: &[f32],
        expert_ids: &[u32],
        expert_weights: &[f32],
        next_layer: Option<&NextLayerLookahead<'_>>,
    ) -> CoreResult<Vec<f32>> {
        if expert_ids.len() != expert_weights.len() {
            return Err(CoreError::InvalidLayout(
                "ExpertScheduler: expert_ids and expert_weights length mismatch",
            ));
        }

        // 1) Drain any background prefetches completed during layer L-1 into ExpertPool.
        self.drain_completed_prefetches();

        // 2) Record shadow/active prediction accuracy against actual router selection.
        if let Some(predicted) = self.shadow_predictions.remove(&slabs.layer_idx) {
            for &eid in expert_ids {
                self.metrics.prefetch_predictions =
                    self.metrics.prefetch_predictions.saturating_add(1);
                if predicted.contains(&eid) {
                    self.metrics.prefetch_prediction_hits =
                        self.metrics.prefetch_prediction_hits.saturating_add(1);
                }
            }
        }

        // 3) Kick off NON-BLOCKING async 1-layer lookahead for layer L+1 BEFORE computing layer L,
        //    so background `pread` threads overlap with layer L's Metal/CPU compute!
        let mut launched_async_lookahead = false;
        if self.lookahead_mode != LookaheadMode::Off {
            if let Some(next) = next_layer {
                let can_overlap = self
                    .pool
                    .as_ref()
                    .is_some_and(|p| p.max_slots() >= expert_ids.len().saturating_add(2));
                if self.lookahead_mode == LookaheadMode::ShadowObserve || can_overlap {
                    self.run_one_layer_lookahead(reader, x, next, can_overlap)?;
                    launched_async_lookahead = true;
                }
            }
        }

        let out_dim = slabs.down.out_dim;
        let mut out = vec![0.0_f32; out_dim];

        self.metrics.quant_types_seen.insert(slabs.gate.ggml_type);
        self.metrics.quant_types_seen.insert(slabs.up.ggml_type);
        self.metrics.quant_types_seen.insert(slabs.down.ggml_type);

        // Process experts sequentially in router order (automatically supports pool_slots < top_k,
        // including pool_slots == 1, with zero deadlock and zero lease leaks).
        for (&eid, &weight) in expert_ids.iter().zip(expert_weights.iter()) {
            let gate_len = usize::try_from(slabs.gate.expert_stride_bytes)
                .map_err(|_| CoreError::InvalidLayout("gate expert stride exceeds usize"))?;
            let up_len = usize::try_from(slabs.up.expert_stride_bytes)
                .map_err(|_| CoreError::InvalidLayout("up expert stride exceeds usize"))?;
            let down_len = usize::try_from(slabs.down.expert_stride_bytes)
                .map_err(|_| CoreError::InvalidLayout("down expert stride exceeds usize"))?;
            let triple_bytes = gate_len.saturating_add(up_len).saturating_add(down_len);

            self.metrics.logical_reads = self.metrics.logical_reads.saturating_add(3);
            self.metrics.logical_bytes_read = self
                .metrics
                .logical_bytes_read
                .saturating_add(triple_bytes as u64);

            StreamingScratchBuffers::ensure_f32_cap(
                &mut self.scratch.gate_out,
                slabs.gate.out_dim,
                &mut self.scratch.scratch_reallocs,
            );
            StreamingScratchBuffers::ensure_f32_cap(
                &mut self.scratch.up_out,
                slabs.up.out_dim,
                &mut self.scratch.scratch_reallocs,
            );
            StreamingScratchBuffers::ensure_f32_cap(
                &mut self.scratch.act_buf,
                slabs.gate.out_dim,
                &mut self.scratch.scratch_reallocs,
            );
            StreamingScratchBuffers::ensure_f32_cap(
                &mut self.scratch.down_out,
                out_dim,
                &mut self.scratch.scratch_reallocs,
            );

            let key = ExpertKey {
                model_fingerprint: self.source.model_fingerprint(),
                layer_idx: slabs.layer_idx,
                expert_id: eid,
            };

            let used_pool = if self.pool.is_some() {
                self.drain_completed_prefetches();
                let ready_lease = self
                    .pool
                    .as_mut()
                    .and_then(|p| p.try_acquire_ready(key, &mut self.metrics));

                let lease = if let Some(hit_lease) = ready_lease {
                    hit_lease
                } else {
                    // Check whether `key` is currently in-flight in the async background prefetcher:
                    // if so, promote it to demand (`PromotedPrefetch`) and wait ONLY for its tail!
                    let promoted_lease =
                        if self.prefetcher.as_ref().is_some_and(|pf| pf.has_key(key)) {
                            let t_wait = Instant::now();
                            let awaited =
                                self.prefetcher.as_ref().and_then(|pf| pf.wait_for_key(key));
                            self.metrics.read_wait_ns = self
                                .metrics
                                .read_wait_ns
                                .saturating_add(t_wait.elapsed().as_nanos() as u64);
                            if let Some(done) = awaited {
                                self.metrics.prefetch_promoted =
                                    self.metrics.prefetch_promoted.saturating_add(1);
                                self.apply_completed_prefetch(done, true)
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                    if let Some(lease) = promoted_lease {
                        lease
                    } else {
                        let ticket = {
                            let first_try = self
                                .pool
                                .as_mut()
                                .map(|p| p.begin_load(key, triple_bytes, false, &mut self.metrics));
                            match first_try {
                                Some(Ok(t)) => t,
                                Some(Err(_)) if self.prefetcher.is_some() => {
                                    // Free any in-flight prefetch reservations and retry demand load.
                                    self.cancel_and_drain_prefetches();
                                    let Some(pool) = self.pool.as_mut() else {
                                        return Err(CoreError::InvalidLayout(
                                            "ExpertPool missing during retry",
                                        ));
                                    };
                                    pool.begin_load(key, triple_bytes, false, &mut self.metrics)?
                                }
                                Some(Err(e)) => return Err(e),
                                None => {
                                    return Err(CoreError::InvalidLayout(
                                        "ExpertPool missing during demand load",
                                    ));
                                }
                            }
                        };
                        let t_io = Instant::now();
                        let loaded = load_triple_payload(
                            &self.source,
                            reader,
                            slabs,
                            eid,
                            gate_len,
                            up_len,
                            down_len,
                        );
                        self.metrics.read_wait_ns = self
                            .metrics
                            .read_wait_ns
                            .saturating_add(t_io.elapsed().as_nanos() as u64);
                        let Some(pool) = self.pool.as_mut() else {
                            return Err(CoreError::InvalidLayout(
                                "ExpertPool missing during publish",
                            ));
                        };
                        match loaded {
                            Ok(payload) => {
                                self.metrics.physical_reads =
                                    self.metrics.physical_reads.saturating_add(3);
                                self.metrics.physical_bytes_read = self
                                    .metrics
                                    .physical_bytes_read
                                    .saturating_add(triple_bytes as u64);
                                let Some(lease) = pool.publish_complete(
                                    ticket,
                                    payload,
                                    true,
                                    &mut self.metrics,
                                )?
                                else {
                                    return Err(CoreError::IoError(
                                        "ExpertPool dropped active demand completion unexpectedly"
                                            .to_string(),
                                    ));
                                };
                                lease
                            }
                            Err(err) => {
                                pool.fail_load(ticket);
                                return Err(err);
                            }
                        }
                    }
                };
                if let Some(pool) = self.pool.as_mut() {
                    self.metrics.peak_pool_bytes =
                        self.metrics.peak_pool_bytes.max(pool.peak_total_bytes());

                    let t_comp = Instant::now();
                    let eval_res = (|| -> CoreResult<()> {
                        let payload = pool.get_payload(lease).ok_or(CoreError::InvalidLayout(
                            "ExpertPool missing payload for leased slot",
                        ))?;
                        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
                        let metal_try = self.metal_maps.try_eval_single(
                            self.source.model_fingerprint(),
                            slabs.layer_idx,
                            eid,
                            &payload.gate,
                            &payload.up,
                            &payload.down,
                            slabs,
                            x,
                            weight,
                            &mut self.scratch.gate_out[..slabs.gate.out_dim],
                            &mut self.scratch.up_out[..slabs.up.out_dim],
                            &mut self.scratch.act_buf[..slabs.gate.out_dim],
                            &mut self.scratch.down_out[..out_dim],
                            &mut out,
                        );
                        #[cfg(not(all(
                            any(target_os = "macos", target_os = "ios"),
                            feature = "metal"
                        )))]
                        let metal_try: Option<CoreResult<bool>> = None;

                        let used_gpu = match metal_try {
                            Some(res) => res?,
                            None => eval_single_expert_borrowed(
                                &payload.gate,
                                &payload.up,
                                &payload.down,
                                slabs,
                                x,
                                weight,
                                &mut self.scratch.gate_out[..slabs.gate.out_dim],
                                &mut self.scratch.up_out[..slabs.up.out_dim],
                                &mut self.scratch.act_buf[..slabs.gate.out_dim],
                                &mut self.scratch.down_out[..out_dim],
                                &mut out,
                            )?,
                        };
                        record_dispatch_backend(&mut self.metrics, used_gpu);
                        Ok(())
                    })();
                    pool.release_lease(lease);
                    self.metrics.compute_ns = self
                        .metrics
                        .compute_ns
                        .saturating_add(t_comp.elapsed().as_nanos() as u64);
                    eval_res?;
                }
                true
            } else {
                false
            };

            if !used_pool {
                // WP-B zero-temp-alloc direct reusable-buffer streaming path.
                let prev_reallocs = self.scratch.scratch_reallocs;
                StreamingScratchBuffers::ensure_raw_cap(
                    &mut self.scratch.gate_raw,
                    gate_len,
                    &mut self.scratch.scratch_reallocs,
                );
                StreamingScratchBuffers::ensure_raw_cap(
                    &mut self.scratch.up_raw,
                    up_len,
                    &mut self.scratch.scratch_reallocs,
                );
                StreamingScratchBuffers::ensure_raw_cap(
                    &mut self.scratch.down_raw,
                    down_len,
                    &mut self.scratch.scratch_reallocs,
                );
                self.metrics.temp_expert_allocs = self
                    .metrics
                    .temp_expert_allocs
                    .saturating_add(self.scratch.scratch_reallocs.saturating_sub(prev_reallocs));

                let t_io = Instant::now();
                self.source.read_expert_into(
                    reader,
                    slabs.layer_idx,
                    eid,
                    ExpertProjection::Gate,
                    slabs.gate,
                    &mut self.scratch.gate_raw[..gate_len],
                )?;
                self.source.read_expert_into(
                    reader,
                    slabs.layer_idx,
                    eid,
                    ExpertProjection::Up,
                    slabs.up,
                    &mut self.scratch.up_raw[..up_len],
                )?;
                self.source.read_expert_into(
                    reader,
                    slabs.layer_idx,
                    eid,
                    ExpertProjection::Down,
                    slabs.down,
                    &mut self.scratch.down_raw[..down_len],
                )?;
                self.metrics.read_wait_ns = self
                    .metrics
                    .read_wait_ns
                    .saturating_add(t_io.elapsed().as_nanos() as u64);
                self.metrics.physical_reads = self.metrics.physical_reads.saturating_add(3);
                self.metrics.physical_bytes_read = self
                    .metrics
                    .physical_bytes_read
                    .saturating_add(triple_bytes as u64);

                let t_comp = Instant::now();
                #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
                let metal_try = self.metal_maps.try_eval_single(
                    self.source.model_fingerprint(),
                    slabs.layer_idx,
                    eid,
                    &self.scratch.gate_raw[..gate_len],
                    &self.scratch.up_raw[..up_len],
                    &self.scratch.down_raw[..down_len],
                    slabs,
                    x,
                    weight,
                    &mut self.scratch.gate_out[..slabs.gate.out_dim],
                    &mut self.scratch.up_out[..slabs.up.out_dim],
                    &mut self.scratch.act_buf[..slabs.gate.out_dim],
                    &mut self.scratch.down_out[..out_dim],
                    &mut out,
                );
                #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
                let metal_try: Option<CoreResult<bool>> = None;

                let used_gpu = match metal_try {
                    Some(res) => res?,
                    None => eval_single_expert_borrowed(
                        &self.scratch.gate_raw[..gate_len],
                        &self.scratch.up_raw[..up_len],
                        &self.scratch.down_raw[..down_len],
                        slabs,
                        x,
                        weight,
                        &mut self.scratch.gate_out[..slabs.gate.out_dim],
                        &mut self.scratch.up_out[..slabs.up.out_dim],
                        &mut self.scratch.act_buf[..slabs.gate.out_dim],
                        &mut self.scratch.down_out[..out_dim],
                        &mut out,
                    )?,
                };
                record_dispatch_backend(&mut self.metrics, used_gpu);
                self.metrics.compute_ns = self
                    .metrics
                    .compute_ns
                    .saturating_add(t_comp.elapsed().as_nanos() as u64);
            }
        }

        // Optional 1-layer Lookahead fallback for tiny pools (< top_k + 2 slots) where async
        // overlap was deferred until after layer L completed to preserve zero-deadlock.
        if !launched_async_lookahead && self.lookahead_mode != LookaheadMode::Off {
            if let Some(next) = next_layer {
                self.run_one_layer_lookahead(reader, x, next, false)?;
            }
        }

        Ok(out)
    }

    fn run_one_layer_lookahead(
        &mut self,
        reader: &ShardedGgufReader,
        proxy_hidden: &[f32],
        next: &NextLayerLookahead<'_>,
        async_overlap: bool,
    ) -> CoreResult<()> {
        if proxy_hidden.len() != next.router.in_dim {
            return Ok(());
        }
        let t_pred = Instant::now();
        let next_logits = matvec_quantized(next.router, proxy_hidden)?;
        let (pred_ids, _) = select_top_k_softmax_first(&next_logits, next.top_k);
        self.metrics.prefetch_predict_ns = self
            .metrics
            .prefetch_predict_ns
            .saturating_add(t_pred.elapsed().as_nanos() as u64);

        let pred_set: BTreeSet<u32> = pred_ids.iter().copied().collect();
        self.shadow_predictions
            .insert(next.slabs.layer_idx, pred_set);

        if self.lookahead_mode != LookaheadMode::ActiveOneLayer {
            return Ok(());
        }
        let shrinking = match &self.pool {
            Some(p) => p.reclaim_policy().shrinking || p.reclaim_policy().prefetch_paused,
            None => return Ok(()),
        };
        if shrinking {
            return Ok(());
        }

        let gate_len = usize::try_from(next.slabs.gate.expert_stride_bytes).unwrap_or(0);
        let up_len = usize::try_from(next.slabs.up.expert_stride_bytes).unwrap_or(0);
        let down_len = usize::try_from(next.slabs.down.expert_stride_bytes).unwrap_or(0);
        let triple_bytes = gate_len.saturating_add(up_len).saturating_add(down_len);
        if triple_bytes == 0 {
            return Ok(());
        }

        let use_async = async_overlap && self.ensure_prefetcher(reader);
        for &eid in &pred_ids {
            let key = ExpertKey {
                model_fingerprint: self.source.model_fingerprint(),
                layer_idx: next.slabs.layer_idx,
                expert_id: eid,
            };
            if self.pool.as_ref().is_some_and(|p| p.contains_ready(key))
                || self.prefetcher.as_ref().is_some_and(|pf| pf.has_key(key))
            {
                continue;
            }
            if !self
                .admission
                .try_admit(IoAdmissionClass::Prefetch, triple_bytes, shrinking)
            {
                break;
            }
            let ticket_res = match &mut self.pool {
                Some(pool) => pool.begin_load(key, triple_bytes, true, &mut self.metrics),
                None => {
                    self.admission.release(IoAdmissionClass::Prefetch);
                    break;
                }
            };
            match ticket_res {
                Ok(ticket) if !ticket.coalesced => {
                    if use_async {
                        let resolved = resolve_triple_spans(
                            &self.source,
                            reader,
                            &next.slabs,
                            eid,
                            gate_len,
                            up_len,
                            down_len,
                        );
                        let enqueued = match resolved {
                            Ok((gate, up, down)) => {
                                let pref_gen = self
                                    .prefetcher
                                    .as_ref()
                                    .map_or(1, AsyncExpertPrefetcher::generation);
                                let job = AsyncPrefetchJob {
                                    key,
                                    ticket,
                                    gate,
                                    up,
                                    down,
                                    gate_type: next.slabs.gate.ggml_type,
                                    up_type: next.slabs.up.ggml_type,
                                    down_type: next.slabs.down.ggml_type,
                                    in_dim: next.slabs.gate.in_dim,
                                    ffn_dim: next.slabs.gate.out_dim,
                                    out_dim: next.slabs.down.out_dim,
                                    generation: pref_gen,
                                };
                                self.prefetcher
                                    .as_ref()
                                    .is_some_and(|pf| pf.try_enqueue(job))
                            }
                            Err(_) => false,
                        };
                        if !enqueued {
                            if let Some(pool) = &mut self.pool {
                                pool.fail_load(ticket);
                            }
                            self.admission.release(IoAdmissionClass::Prefetch);
                        }
                    } else {
                        let loaded = load_triple_payload(
                            &self.source,
                            reader,
                            &next.slabs,
                            eid,
                            gate_len,
                            up_len,
                            down_len,
                        );
                        if let Some(pool) = &mut self.pool {
                            match loaded {
                                Ok(payload) => {
                                    self.metrics.physical_reads =
                                        self.metrics.physical_reads.saturating_add(3);
                                    self.metrics.physical_bytes_read = self
                                        .metrics
                                        .physical_bytes_read
                                        .saturating_add(triple_bytes as u64);
                                    let _ = pool.publish_complete(
                                        ticket,
                                        payload,
                                        false,
                                        &mut self.metrics,
                                    );
                                    self.metrics.peak_pool_bytes =
                                        self.metrics.peak_pool_bytes.max(pool.peak_total_bytes());
                                }
                                Err(_) => {
                                    pool.fail_load(ticket);
                                }
                            }
                        }
                        self.admission.release(IoAdmissionClass::Prefetch);
                    }
                }
                _ => {
                    self.admission.release(IoAdmissionClass::Prefetch);
                }
            }
        }

        Ok(())
    }
}

fn resolve_triple_spans(
    source: &ExpertSource,
    reader: &ShardedGgufReader,
    slabs: &StreamingLayerSlabs<'_>,
    expert_id: u32,
    gate_len: usize,
    up_len: usize,
    down_len: usize,
) -> CoreResult<(ProjectionFileSpan, ProjectionFileSpan, ProjectionFileSpan)> {
    let g_range = source.resolve_range(
        slabs.layer_idx,
        expert_id,
        ExpertProjection::Gate,
        slabs.gate,
    )?;
    let u_range =
        source.resolve_range(slabs.layer_idx, expert_id, ExpertProjection::Up, slabs.up)?;
    let d_range = source.resolve_range(
        slabs.layer_idx,
        expert_id,
        ExpertProjection::Down,
        slabs.down,
    )?;
    let (g_shard, g_abs) =
        reader.resolve_tensor_subrange(&slabs.gate.tensor_name, g_range.byte_offset, gate_len)?;
    let (u_shard, u_abs) =
        reader.resolve_tensor_subrange(&slabs.up.tensor_name, u_range.byte_offset, up_len)?;
    let (d_shard, d_abs) =
        reader.resolve_tensor_subrange(&slabs.down.tensor_name, d_range.byte_offset, down_len)?;
    Ok((
        ProjectionFileSpan {
            shard_idx: g_shard,
            abs_offset: g_abs,
            byte_len: gate_len,
        },
        ProjectionFileSpan {
            shard_idx: u_shard,
            abs_offset: u_abs,
            byte_len: up_len,
        },
        ProjectionFileSpan {
            shard_idx: d_shard,
            abs_offset: d_abs,
            byte_len: down_len,
        },
    ))
}

fn load_triple_payload(
    source: &ExpertSource,
    reader: &ShardedGgufReader,
    slabs: &StreamingLayerSlabs<'_>,
    expert_id: u32,
    gate_len: usize,
    up_len: usize,
    down_len: usize,
) -> CoreResult<ExpertTriplePayload> {
    let mut gate = vec![0_u8; gate_len];
    let mut up = vec![0_u8; up_len];
    let mut down = vec![0_u8; down_len];
    source.read_expert_into(
        reader,
        slabs.layer_idx,
        expert_id,
        ExpertProjection::Gate,
        slabs.gate,
        &mut gate,
    )?;
    source.read_expert_into(
        reader,
        slabs.layer_idx,
        expert_id,
        ExpertProjection::Up,
        slabs.up,
        &mut up,
    )?;
    source.read_expert_into(
        reader,
        slabs.layer_idx,
        expert_id,
        ExpertProjection::Down,
        slabs.down,
        &mut down,
    )?;
    Ok(ExpertTriplePayload {
        gate,
        up,
        down,
        gate_type: slabs.gate.ggml_type,
        up_type: slabs.up.ggml_type,
        down_type: slabs.down.ggml_type,
        in_dim: slabs.gate.in_dim,
        ffn_dim: slabs.gate.out_dim,
        out_dim: slabs.down.out_dim,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_single_expert_borrowed(
    gate_raw: &[u8],
    up_raw: &[u8],
    down_raw: &[u8],
    slabs: &StreamingLayerSlabs<'_>,
    x: &[f32],
    weight: f32,
    gate_out: &mut [f32],
    up_out: &mut [f32],
    act_buf: &mut [f32],
    down_out: &mut [f32],
    acc_out: &mut [f32],
) -> CoreResult<bool> {
    let gpu_g = moe_single_expert_matvec_into(
        slabs.gate.ggml_type,
        slabs.gate.in_dim,
        slabs.gate.out_dim,
        gate_raw,
        x,
        1.0_f32,
        gate_out,
    )?;
    let gpu_u = moe_single_expert_matvec_into(
        slabs.up.ggml_type,
        slabs.up.in_dim,
        slabs.up.out_dim,
        up_raw,
        x,
        1.0_f32,
        up_out,
    )?;
    for ((dst, &g), &u) in act_buf.iter_mut().zip(gate_out.iter()).zip(up_out.iter()) {
        *dst = silu_f32(g) * u;
    }
    let gpu_d = moe_single_expert_matvec_into(
        slabs.down.ggml_type,
        slabs.down.in_dim,
        slabs.down.out_dim,
        down_raw,
        act_buf,
        weight,
        down_out,
    )?;
    for (o, &d) in acc_out.iter_mut().zip(down_out.iter()) {
        *o += d;
    }
    Ok(gpu_g && gpu_u && gpu_d)
}

fn record_dispatch_backend(metrics: &mut ExpertStreamingMetrics, used_gpu: bool) {
    if used_gpu {
        metrics.metal_streaming_dispatches = metrics.metal_streaming_dispatches.saturating_add(1);
        metrics.active_backend = Some(ExecutionBackendKind::HybridMetalStreaming);
    } else {
        metrics.cpu_streaming_dispatches = metrics.cpu_streaming_dispatches.saturating_add(1);
        if metrics.active_backend.is_none() {
            metrics.active_backend = Some(ExecutionBackendKind::CpuQuantStreaming);
        }
    }
}
