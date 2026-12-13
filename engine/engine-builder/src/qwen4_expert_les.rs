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
            admission: IoAdmissionController::new(4, 2, max_prefetch_bytes),
            lookahead_mode,
            scratch,
            metrics: ExpertStreamingMetrics::default(),
            shadow_predictions: BTreeMap::new(),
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

    /// Applies OS memory pressure (`onTrimMemory` / iOS warning) directly to the live `ExpertPool`.
    pub fn notify_memory_pressure(&mut self, target_free_bytes: usize) -> ReclaimOutcome {
        if let Some(pool) = &mut self.pool {
            pool.shrink_under_pressure(target_free_bytes, &mut self.metrics)
        } else {
            ReclaimOutcome::FailedInsufficientFreeable
        }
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

        // Record shadow/active prediction accuracy against actual router selection.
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

            let used_pool = if let Some(pool) = &mut self.pool {
                let lease = if let Some(hit_lease) = pool.try_acquire_ready(key, &mut self.metrics)
                {
                    hit_lease
                } else {
                    let ticket = pool.begin_load(key, triple_bytes, false, &mut self.metrics)?;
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
                    match loaded {
                        Ok(payload) => {
                            self.metrics.physical_reads =
                                self.metrics.physical_reads.saturating_add(3);
                            self.metrics.physical_bytes_read = self
                                .metrics
                                .physical_bytes_read
                                .saturating_add(triple_bytes as u64);
                            let Some(lease) =
                                pool.publish_complete(ticket, payload, true, &mut self.metrics)?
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
                };
                self.metrics.peak_pool_bytes =
                    self.metrics.peak_pool_bytes.max(pool.peak_total_bytes());

                let t_comp = Instant::now();
                let eval_res = (|| -> CoreResult<()> {
                    let payload = pool.get_payload(lease).ok_or(CoreError::InvalidLayout(
                        "ExpertPool missing payload for leased slot",
                    ))?;
                    let used_gpu = eval_single_expert_borrowed(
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
                    )?;
                    record_dispatch_backend(&mut self.metrics, used_gpu);
                    Ok(())
                })();
                pool.release_lease(lease);
                self.metrics.compute_ns = self
                    .metrics
                    .compute_ns
                    .saturating_add(t_comp.elapsed().as_nanos() as u64);
                eval_res?;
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
                let used_gpu = eval_single_expert_borrowed(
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
                )?;
                record_dispatch_backend(&mut self.metrics, used_gpu);
                self.metrics.compute_ns = self
                    .metrics
                    .compute_ns
                    .saturating_add(t_comp.elapsed().as_nanos() as u64);
            }
        }

        // Optional 1-layer Lookahead Expert Scheduling (`ShadowObserve` or `ActiveOneLayer`).
        if self.lookahead_mode != LookaheadMode::Off {
            if let Some(next) = next_layer {
                self.run_one_layer_lookahead(reader, x, next)?;
            }
        }

        Ok(out)
    }

    fn run_one_layer_lookahead(
        &mut self,
        reader: &ShardedGgufReader,
        proxy_hidden: &[f32],
        next: &NextLayerLookahead<'_>,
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
        let Some(pool) = &mut self.pool else {
            return Ok(());
        };
        let shrinking = pool.reclaim_policy().shrinking || pool.reclaim_policy().prefetch_paused;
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

        for &eid in &pred_ids {
            let key = ExpertKey {
                model_fingerprint: self.source.model_fingerprint(),
                layer_idx: next.slabs.layer_idx,
                expert_id: eid,
            };
            if !self
                .admission
                .try_admit(IoAdmissionClass::Prefetch, triple_bytes, shrinking)
            {
                break;
            }
            let ticket_res = pool.begin_load(key, triple_bytes, true, &mut self.metrics);
            match ticket_res {
                Ok(ticket) if !ticket.coalesced => {
                    let loaded = load_triple_payload(
                        &self.source,
                        reader,
                        &next.slabs,
                        eid,
                        gate_len,
                        up_len,
                        down_len,
                    );
                    match loaded {
                        Ok(payload) => {
                            self.metrics.physical_reads =
                                self.metrics.physical_reads.saturating_add(3);
                            self.metrics.physical_bytes_read = self
                                .metrics
                                .physical_bytes_read
                                .saturating_add(triple_bytes as u64);
                            let _ =
                                pool.publish_complete(ticket, payload, false, &mut self.metrics);
                            self.metrics.peak_pool_bytes =
                                self.metrics.peak_pool_bytes.max(pool.peak_total_bytes());
                        }
                        Err(_) => {
                            pool.fail_load(ticket);
                        }
                    }
                }
                _ => {}
            }
            self.admission.release(IoAdmissionClass::Prefetch);
        }

        Ok(())
    }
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
