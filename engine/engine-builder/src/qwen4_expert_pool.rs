//! Clean-room bounded MoE expert pool, validated source indexing, reclaim policy,
//! mobile memory-budget planner, and streaming telemetry for `Qwen4ExpGgufEngine`.
//!
//! Keeps read-only model weights strictly separated from user KV/recurrent session state
//! while sharing a single explicit memory-budget accounting formula.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0, ShardedGgufReader,
};

use crate::qwen4_gguf::StreamingMoeSlabRef;

/// Identifies a unique logical MoE expert across a specific model fingerprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey {
    pub model_fingerprint: u64,
    pub layer_idx: usize,
    pub expert_id: u32,
}

/// Which projection inside a Qwen4 SwiGLU MoE expert is addressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertProjection {
    Gate,
    Up,
    Down,
}

impl ExpertProjection {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

/// Validated byte range for one expert projection inside a sharded GGUF tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertByteRange {
    pub tensor_name: String,
    pub byte_offset: u64,
    pub byte_len: usize,
    pub ggml_type: u32,
    pub in_dim: usize,
    pub out_dim: usize,
}

/// Validated source adapter resolving `(layer, expert, projection)` to exact checked GGUF ranges.
#[derive(Clone, Debug)]
pub struct ExpertSource {
    model_fingerprint: u64,
}

impl ExpertSource {
    #[must_use]
    pub const fn new(model_fingerprint: u64) -> Self {
        Self { model_fingerprint }
    }

    #[must_use]
    pub const fn model_fingerprint(&self) -> u64 {
        self.model_fingerprint
    }

    /// Resolves and bounds-checks the byte range for a single expert in `slab`.
    pub fn resolve_range(
        &self,
        layer_idx: usize,
        expert_id: u32,
        proj: ExpertProjection,
        slab: &StreamingMoeSlabRef,
    ) -> CoreResult<ExpertByteRange> {
        if (expert_id as usize) >= slab.num_experts {
            return Err(CoreError::InvalidLayout(
                "ExpertSource: expert_id out of bounds for slab",
            ));
        }
        let byte_len = usize::try_from(slab.expert_stride_bytes)
            .map_err(|_| CoreError::InvalidLayout("ExpertSource: expert stride exceeds usize"))?;
        if byte_len == 0 {
            return Err(CoreError::InvalidLayout(
                "ExpertSource: zero-byte expert stride",
            ));
        }
        let byte_offset = (expert_id as u64)
            .checked_mul(slab.expert_stride_bytes)
            .ok_or(CoreError::InvalidLayout(
                "ExpertSource: expert byte offset overflow",
            ))?;
        let end_offset =
            byte_offset
                .checked_add(slab.expert_stride_bytes)
                .ok_or(CoreError::InvalidLayout(
                    "ExpertSource: expert end offset overflow",
                ))?;
        let slab_total = slab
            .expert_stride_bytes
            .checked_mul(slab.num_experts as u64)
            .ok_or(CoreError::InvalidLayout(
                "ExpertSource: slab total byte length overflow",
            ))?;
        if end_offset > slab_total {
            return Err(CoreError::IoError(format!(
                "expert range out of bounds: layer={layer_idx} expert={expert_id} proj={} offset={byte_offset} len={byte_len} slab_total={slab_total}",
                proj.as_str()
            )));
        }
        Ok(ExpertByteRange {
            tensor_name: slab.tensor_name.clone(),
            byte_offset,
            byte_len,
            ggml_type: slab.ggml_type,
            in_dim: slab.in_dim,
            out_dim: slab.out_dim,
        })
    }

    /// Reads an expert projection directly into caller-owned `dst` (zero temporary allocation),
    /// reporting structured context `(layer, expert, proj, offset, len)` on failure or truncation.
    pub fn read_expert_into(
        &self,
        reader: &ShardedGgufReader,
        layer_idx: usize,
        expert_id: u32,
        proj: ExpertProjection,
        slab: &StreamingMoeSlabRef,
        dst: &mut [u8],
    ) -> CoreResult<ExpertByteRange> {
        let range = self.resolve_range(layer_idx, expert_id, proj, slab)?;
        if dst.len() != range.byte_len {
            return Err(CoreError::InvalidLayout(
                "ExpertSource: destination buffer length does not match expert byte stride",
            ));
        }
        reader
            .read_tensor_subrange_into(&range.tensor_name, range.byte_offset, dst)
            .map_err(|e| {
                CoreError::IoError(format!(
                    "expert read failed: layer={layer_idx} expert={expert_id} proj={} tensor={} offset={} len={}: {e}",
                    proj.as_str(),
                    range.tensor_name,
                    range.byte_offset,
                    range.byte_len
                ))
            })?;
        Ok(range)
    }
}

/// Reusable per-context working buffers eliminating per-expert temporary heap allocations.
#[derive(Clone, Debug, Default)]
pub struct StreamingScratchBuffers {
    pub gate_raw: Vec<u8>,
    pub up_raw: Vec<u8>,
    pub down_raw: Vec<u8>,
    pub gate_out: Vec<f32>,
    pub up_out: Vec<f32>,
    pub act_buf: Vec<f32>,
    pub down_out: Vec<f32>,
    pub row_decode_buf: Vec<f32>,
    pub scratch_reallocs: u64,
}

impl StreamingScratchBuffers {
    /// Pre-sizes all scratch buffers to the worst-case expert footprint across all layers
    /// so the steady-state decode hot loop performs zero temporary allocations.
    pub fn preallocate(
        max_gate_bytes: usize,
        max_up_bytes: usize,
        max_down_bytes: usize,
        max_ffn_dim: usize,
        max_hidden_dim: usize,
    ) -> Self {
        Self {
            gate_raw: vec![0_u8; max_gate_bytes],
            up_raw: vec![0_u8; max_up_bytes],
            down_raw: vec![0_u8; max_down_bytes],
            gate_out: vec![0.0_f32; max_ffn_dim],
            up_out: vec![0.0_f32; max_ffn_dim],
            act_buf: vec![0.0_f32; max_ffn_dim],
            down_out: vec![0.0_f32; max_hidden_dim],
            row_decode_buf: vec![0.0_f32; max_ffn_dim.max(max_hidden_dim)],
            scratch_reallocs: 0,
        }
    }

    pub(crate) fn ensure_raw_cap(buf: &mut Vec<u8>, needed: usize, reallocs: &mut u64) {
        if buf.len() < needed {
            buf.resize(needed, 0);
            *reallocs = reallocs.saturating_add(1);
        }
    }

    pub(crate) fn ensure_f32_cap(buf: &mut Vec<f32>, needed: usize, reallocs: &mut u64) {
        if buf.len() < needed {
            buf.resize(needed, 0.0);
            *reallocs = reallocs.saturating_add(1);
        }
    }
}

/// Active execution backend reported by streaming telemetry and mobile diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionBackendKind {
    FullResidentMetal,
    FullResidentCuda,
    HybridMetalStreaming,
    CpuQuantStreaming,
    CpuFullResident,
}

impl ExecutionBackendKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullResidentMetal => "metal-full-resident",
            Self::FullResidentCuda => "cuda-full-resident",
            Self::HybridMetalStreaming => "metal-hybrid-streaming",
            Self::CpuQuantStreaming => "cpu-quant-streaming",
            Self::CpuFullResident => "cpu-full-resident",
        }
    }
}

/// Format-by-backend support declaration (honestly distinguishing CPU, Metal, and Vulkan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantBackendSupportRow {
    pub ggml_type: u32,
    pub format_name: &'static str,
    pub cpu_supported: bool,
    pub metal_resident_fused: bool,
    pub metal_streaming_fused: bool,
    pub vulkan_supported: bool,
}

/// Explicit quantization and backend support matrix for diagnostics and QA gating.
#[must_use]
pub fn quant_backend_support_matrix() -> Vec<QuantBackendSupportRow> {
    let metal_compiled = cfg!(all(
        any(target_os = "macos", target_os = "ios"),
        feature = "metal"
    ));
    vec![
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_Q2_K,
            format_name: "Q2_K",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: metal_compiled,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_Q3_K,
            format_name: "Q3_K",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: metal_compiled,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_Q4_K,
            format_name: "Q4_K",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: metal_compiled,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_Q5_K,
            format_name: "Q5_K",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: metal_compiled,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_Q6_K,
            format_name: "Q6_K",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: metal_compiled,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_IQ4_XS,
            format_name: "IQ4_XS",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: metal_compiled,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_Q8_0,
            format_name: "Q8_0",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: false,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_Q4_0,
            format_name: "Q4_0",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: false,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_IQ4_NL,
            format_name: "IQ4_NL",
            cpu_supported: true,
            metal_resident_fused: false,
            metal_streaming_fused: false,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_F16,
            format_name: "F16",
            cpu_supported: true,
            metal_resident_fused: false,
            metal_streaming_fused: false,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_BF16,
            format_name: "BF16",
            cpu_supported: true,
            metal_resident_fused: false,
            metal_streaming_fused: false,
            vulkan_supported: false,
        },
        QuantBackendSupportRow {
            ggml_type: GGML_TYPE_F32,
            format_name: "F32",
            cpu_supported: true,
            metal_resident_fused: metal_compiled,
            metal_streaming_fused: false,
            vulkan_supported: false,
        },
    ]
}

/// Returns human-readable name for a GGML quantization type code.
#[must_use]
pub const fn ggml_type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_BF16 => "BF16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q8_0 => "Q8_0",
        GGML_TYPE_Q2_K => "Q2_K",
        GGML_TYPE_Q3_K => "Q3_K",
        GGML_TYPE_Q4_K => "Q4_K",
        GGML_TYPE_Q5_K => "Q5_K",
        GGML_TYPE_Q6_K => "Q6_K",
        GGML_TYPE_IQ4_NL => "IQ4_NL",
        GGML_TYPE_IQ4_XS => "IQ4_XS",
        _ => "UNKNOWN",
    }
}

/// Counters tracking logical vs physical reads, cache hits, prefetch quality, and allocations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpertStreamingMetrics {
    pub logical_reads: u64,
    pub logical_bytes_read: u64,
    pub physical_reads: u64,
    pub physical_bytes_read: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub coalesced_demands: u64,
    pub prefetch_issued: u64,
    pub prefetch_promoted: u64,
    pub prefetch_hits_on_time: u64,
    pub prefetch_hits_late: u64,
    pub prefetch_wasted_bytes: u64,
    pub prefetch_total_bytes: u64,
    pub prefetch_predictions: u64,
    pub prefetch_prediction_hits: u64,
    pub prefetch_predict_ns: u64,
    pub stale_completions_dropped: u64,
    pub temp_expert_allocs: u64,
    pub read_wait_ns: u64,
    pub compute_ns: u64,
    pub reclaim_events: u64,
    pub reclaim_bytes_freed: u64,
    pub peak_pool_bytes: usize,
    pub metal_streaming_dispatches: u64,
    pub cpu_streaming_dispatches: u64,
    pub active_backend: Option<ExecutionBackendKind>,
    pub quant_types_seen: BTreeSet<u32>,
}

impl ExpertStreamingMetrics {
    /// Prefetch waste ratio: unused prefetched bytes divided by total prefetched bytes.
    #[must_use]
    pub fn prefetch_waste_ratio(&self) -> f64 {
        if self.prefetch_total_bytes == 0 {
            0.0
        } else {
            (self.prefetch_wasted_bytes as f64) / (self.prefetch_total_bytes as f64)
        }
    }

    /// Cache hit rate over all expert demand lookups.
    #[must_use]
    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.cache_hits.saturating_add(self.cache_misses);
        if total == 0 {
            0.0
        } else {
            (self.cache_hits as f64) / (total as f64)
        }
    }
}

/// Explicit memory-budget breakdown following:
/// `expert_cache_avail = app_budget - fixed_resident - kv_and_recurrent - scratch - inflight - draft - safety_margin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MobileMemoryBudgetInput {
    pub app_budget_bytes: usize,
    pub fixed_resident_bytes: usize,
    pub kv_and_recurrent_bytes: usize,
    pub compute_scratch_bytes: usize,
    pub inflight_io_and_device_bytes: usize,
    pub draft_model_bytes: usize,
    pub safety_margin_bytes: usize,
    pub single_expert_bytes: usize,
    pub top_k: usize,
}

/// Degradation actions chosen when the initial memory budget cannot fit the minimum execution group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MobileMemoryBudgetPlan {
    pub expert_cache_available_bytes: usize,
    pub expert_cache_slots: usize,
    pub draft_disabled: bool,
    pub reduced_concurrency_and_context: bool,
    pub grouped_execution_required: bool,
}

impl MobileMemoryBudgetInput {
    /// Computes the feasible expert cache capacity or returns `CoreError::ResourceExhausted`
    /// if even one single expert cannot fit after disabling draft and reducing context overhead.
    pub fn plan(&self) -> CoreResult<MobileMemoryBudgetPlan> {
        let min_expert = self.single_expert_bytes.max(1);
        let mut draft = self.draft_model_bytes;
        let mut kv = self.kv_and_recurrent_bytes;
        let mut draft_disabled = false;
        let mut reduced_ctx = false;

        let compute_avail = |d: usize, k: usize| -> usize {
            let committed = self
                .fixed_resident_bytes
                .saturating_add(k)
                .saturating_add(self.compute_scratch_bytes)
                .saturating_add(self.inflight_io_and_device_bytes)
                .saturating_add(d)
                .saturating_add(self.safety_margin_bytes);
            self.app_budget_bytes.saturating_sub(committed)
        };

        let mut avail = compute_avail(draft, kv);
        if avail < min_expert && draft > 0 {
            draft = 0;
            draft_disabled = true;
            avail = compute_avail(draft, kv);
        }
        if avail < min_expert && kv > 0 {
            kv /= 2;
            reduced_ctx = true;
            avail = compute_avail(draft, kv);
        }
        if avail < min_expert {
            return Err(CoreError::ResourceExhausted(
                "mobile memory budget cannot fit even one active MoE expert after disabling draft and halving KV budget",
            ));
        }
        let slots = (avail / min_expert).max(1);
        Ok(MobileMemoryBudgetPlan {
            expert_cache_available_bytes: avail,
            expert_cache_slots: slots,
            draft_disabled,
            reduced_concurrency_and_context: reduced_ctx,
            grouped_execution_required: slots < self.top_k.max(1),
        })
    }
}

/// Lifecycle state of one physical slot inside `ExpertPool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertSlotState {
    Free,
    Loading,
    Ready,
    InUse,
    Reclaimable,
}

/// Complete triple-projection payload for one MoE expert.
#[derive(Clone, Debug, Default)]
pub struct ExpertTriplePayload {
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub gate_type: u32,
    pub up_type: u32,
    pub down_type: u32,
    pub in_dim: usize,
    pub ffn_dim: usize,
    pub out_dim: usize,
}

impl ExpertTriplePayload {
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.gate
            .len()
            .saturating_add(self.up.len())
            .saturating_add(self.down.len())
    }
}

/// Outcome of a memory-pressure reclaim cycle with explicit cooldown hysteresis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimOutcome {
    Reclaimed { slots: usize, bytes: usize },
    DeferredDeviceInFlight { blocked_slots: usize },
    CooldownActive { remaining_steps: u32 },
    Restored,
    FailedInsufficientFreeable,
}

/// Cooldown-aware reclaim policy preventing rapid shrink/grow thrashing under pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReclaimPolicy {
    pub cooldown_steps_default: u32,
    pub cooldown_remaining: u32,
    pub shrinking: bool,
    pub prefetch_paused: bool,
    pub reclaim_count: u64,
    pub restore_count: u64,
    pub failed_count: u64,
}

impl Default for ReclaimPolicy {
    fn default() -> Self {
        Self {
            cooldown_steps_default: 4,
            cooldown_remaining: 0,
            shrinking: false,
            prefetch_paused: false,
            reclaim_count: 0,
            restore_count: 0,
            failed_count: 0,
        }
    }
}

impl ReclaimPolicy {
    pub fn on_step_tick(&mut self) {
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            if self.cooldown_remaining == 0 && !self.shrinking {
                self.prefetch_paused = false;
            }
        }
    }

    pub fn request_restore(&mut self) -> ReclaimOutcome {
        if self.cooldown_remaining > 0 {
            return ReclaimOutcome::CooldownActive {
                remaining_steps: self.cooldown_remaining,
            };
        }
        self.shrinking = false;
        self.prefetch_paused = false;
        self.restore_count = self.restore_count.saturating_add(1);
        ReclaimOutcome::Restored
    }
}

/// Handle representing an active read/compute lease on a physical slot in `ExpertPool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSlotLease {
    pub slot_idx: usize,
    pub generation: u64,
    pub key: ExpertKey,
}

/// Ticket for an in-flight expert load (demand or prefetch), tracking coalesced waiters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InFlightSlotTicket {
    pub slot_idx: usize,
    pub generation: u64,
    pub key: ExpertKey,
    pub is_prefetch: bool,
    pub coalesced: bool,
}

struct PhysicalExpertSlot {
    state: ExpertSlotState,
    key: Option<ExpertKey>,
    generation: u64,
    snapshot_generation: u64,
    reader_leases: usize,
    device_leases: usize,
    waiters: usize,
    is_prefetch: bool,
    used_since_load: bool,
    lru_tick: u64,
    reserved_bytes: usize,
    payload: ExpertTriplePayload,
}

impl PhysicalExpertSlot {
    fn new_empty() -> Self {
        Self {
            state: ExpertSlotState::Free,
            key: None,
            generation: 1,
            snapshot_generation: 1,
            reader_leases: 0,
            device_leases: 0,
            waiters: 0,
            is_prefetch: false,
            used_since_load: false,
            lru_tick: 0,
            reserved_bytes: 0,
            payload: ExpertTriplePayload::default(),
        }
    }

    fn is_pinned(&self) -> bool {
        self.reader_leases > 0 || self.device_leases > 0 || self.state == ExpertSlotState::Loading
    }
}

/// Bounded physical slot pool for MoE expert weights with generation guards, waiter coalescing,
/// device-lease protection, and memory-pressure reclaim with cooldown.
pub struct ExpertPool {
    model_fingerprint: u64,
    snapshot_generation: u64,
    retired_up_to_generation: u64,
    identity: Option<crate::qwen4_pool_parity::ExpertPoolIdentity>,
    max_bytes: usize,
    slots: Vec<PhysicalExpertSlot>,
    key_index: BTreeMap<ExpertKey, usize>,
    allocated_bytes: usize,
    in_flight_bytes: usize,
    peak_total_bytes: usize,
    clock: u64,
    policy: ReclaimPolicy,
}

impl ExpertPool {
    /// Creates a bounded expert pool with `max_slots >= 1` and byte ceiling `max_bytes`.
    pub fn new(model_fingerprint: u64, max_slots: usize, max_bytes: usize) -> CoreResult<Self> {
        if max_slots == 0 || max_bytes == 0 {
            return Err(CoreError::Config(
                "ExpertPool requires max_slots >= 1 and max_bytes > 0",
            ));
        }
        let mut slots = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            slots.push(PhysicalExpertSlot::new_empty());
        }
        Ok(Self {
            model_fingerprint,
            snapshot_generation: 1,
            retired_up_to_generation: 0,
            identity: None,
            max_bytes,
            slots,
            key_index: BTreeMap::new(),
            allocated_bytes: 0,
            in_flight_bytes: 0,
            peak_total_bytes: 0,
            clock: 0,
            policy: ReclaimPolicy::default(),
        })
    }

    /// Creates a bounded expert pool bound to a full content/surgery/generation/isolation
    /// [`crate::qwen4_pool_parity::ExpertPoolIdentity`] (`A3.07`).
    pub fn new_with_identity(
        identity: crate::qwen4_pool_parity::ExpertPoolIdentity,
        max_slots: usize,
        max_bytes: usize,
    ) -> CoreResult<Self> {
        if identity.snapshot_generation == 0 {
            return Err(CoreError::Config(
                "ExpertPoolIdentity snapshot_generation must be >= 1",
            ));
        }
        let fp = identity.derive_fingerprint_u64();
        let mut pool = Self::new(fp, max_slots, max_bytes)?;
        pool.snapshot_generation = identity.snapshot_generation;
        pool.identity = Some(identity);
        Ok(pool)
    }

    #[must_use]
    pub const fn snapshot_generation(&self) -> u64 {
        self.snapshot_generation
    }

    #[must_use]
    pub fn identity(&self) -> Option<&crate::qwen4_pool_parity::ExpertPoolIdentity> {
        self.identity.as_ref()
    }

    #[must_use]
    pub const fn model_fingerprint(&self) -> u64 {
        self.model_fingerprint
    }

    #[must_use]
    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[must_use]
    pub const fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    #[must_use]
    pub const fn in_flight_bytes(&self) -> usize {
        self.in_flight_bytes
    }

    #[must_use]
    pub const fn total_committed_bytes(&self) -> usize {
        self.allocated_bytes.saturating_add(self.in_flight_bytes)
    }

    #[must_use]
    pub const fn peak_total_bytes(&self) -> usize {
        self.peak_total_bytes
    }

    #[must_use]
    pub const fn reclaim_policy(&self) -> ReclaimPolicy {
        self.policy
    }

    #[must_use]
    pub fn total_active_leases(&self) -> usize {
        self.slots
            .iter()
            .map(|s| s.reader_leases.saturating_add(s.device_leases))
            .sum()
    }

    #[must_use]
    pub fn slot_state(&self, slot_idx: usize) -> Option<ExpertSlotState> {
        self.slots.get(slot_idx).map(|s| s.state)
    }

    #[must_use]
    pub fn slot_generation(&self, slot_idx: usize) -> Option<u64> {
        self.slots.get(slot_idx).map(|s| s.generation)
    }

    #[must_use]
    pub fn get_payload(&self, lease: ExpertSlotLease) -> Option<&ExpertTriplePayload> {
        let slot = self.slots.get(lease.slot_idx)?;
        if slot.generation != lease.generation || slot.key != Some(lease.key) {
            return None;
        }
        if !matches!(slot.state, ExpertSlotState::InUse | ExpertSlotState::Ready) {
            return None;
        }
        Some(&slot.payload)
    }

    pub fn on_step_tick(&mut self) {
        self.policy.on_step_tick();
    }

    /// Returns `true` if `key` is already resident (`Ready` or `InUse`) in the pool.
    #[must_use]
    pub fn contains_ready(&self, key: ExpertKey) -> bool {
        if key.model_fingerprint != self.model_fingerprint {
            return false;
        }
        let Some(&slot_idx) = self.key_index.get(&key) else {
            return false;
        };
        let Some(slot) = self.slots.get(slot_idx) else {
            return false;
        };
        matches!(slot.state, ExpertSlotState::Ready | ExpertSlotState::InUse)
            && slot.key == Some(key)
    }

    /// Tries to acquire an existing `Ready`/`InUse` slot for `key`.
    pub fn try_acquire_ready(
        &mut self,
        key: ExpertKey,
        metrics: &mut ExpertStreamingMetrics,
    ) -> Option<ExpertSlotLease> {
        if key.model_fingerprint != self.model_fingerprint {
            return None;
        }
        let &slot_idx = self.key_index.get(&key)?;
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        let slot = &mut self.slots[slot_idx];
        if !matches!(
            slot.state,
            ExpertSlotState::Ready | ExpertSlotState::InUse | ExpertSlotState::Reclaimable
        ) {
            return None;
        }
        slot.state = ExpertSlotState::InUse;
        slot.reader_leases = slot.reader_leases.saturating_add(1);
        slot.lru_tick = tick;
        if slot.is_prefetch && !slot.used_since_load {
            metrics.prefetch_hits_on_time = metrics.prefetch_hits_on_time.saturating_add(1);
        }
        slot.used_since_load = true;
        metrics.cache_hits = metrics.cache_hits.saturating_add(1);
        Some(ExpertSlotLease {
            slot_idx,
            generation: slot.generation,
            key,
        })
    }

    /// Reserves a slot for an asynchronous or synchronous load, coalescing duplicate keys
    /// onto an existing `Loading` slot and promoting in-flight prefetches to demand!
    pub fn begin_load(
        &mut self,
        key: ExpertKey,
        estimated_bytes: usize,
        is_prefetch: bool,
        metrics: &mut ExpertStreamingMetrics,
    ) -> CoreResult<InFlightSlotTicket> {
        if key.model_fingerprint != self.model_fingerprint {
            return Err(CoreError::Config(
                "ExpertPool model_fingerprint mismatch on begin_load",
            ));
        }
        if is_prefetch && (self.policy.prefetch_paused || self.policy.shrinking) {
            return Err(CoreError::ResourceExhausted(
                "ExpertPool prefetch paused under memory pressure",
            ));
        }
        if estimated_bytes > self.max_bytes {
            return Err(CoreError::ResourceExhausted(
                "single expert exceeds ExpertPool max_bytes ceiling",
            ));
        }

        // Coalesce if this key is already Loading in-flight.
        if let Some(&slot_idx) = self.key_index.get(&key) {
            let slot = &mut self.slots[slot_idx];
            if slot.state == ExpertSlotState::Loading {
                slot.waiters = slot.waiters.saturating_add(1);
                if !is_prefetch && slot.is_prefetch {
                    // Promote in-flight prefetch to real demand!
                    slot.is_prefetch = false;
                    metrics.prefetch_promoted = metrics.prefetch_promoted.saturating_add(1);
                    metrics.prefetch_hits_late = metrics.prefetch_hits_late.saturating_add(1);
                } else if !is_prefetch {
                    metrics.coalesced_demands = metrics.coalesced_demands.saturating_add(1);
                }
                return Ok(InFlightSlotTicket {
                    slot_idx,
                    generation: slot.generation,
                    key,
                    is_prefetch: slot.is_prefetch,
                    coalesced: true,
                });
            }
        }

        // Make room within both slot count and byte ceiling (`allocated + in_flight + new <= max_bytes`).
        let slot_idx = self.evict_for_reservation(estimated_bytes, metrics)?;
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        let slot = &mut self.slots[slot_idx];
        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.snapshot_generation = self.snapshot_generation;
        slot.state = ExpertSlotState::Loading;
        slot.key = Some(key);
        slot.reader_leases = 0;
        slot.device_leases = 0;
        slot.waiters = 1;
        slot.is_prefetch = is_prefetch;
        slot.used_since_load = false;
        slot.lru_tick = tick;
        slot.reserved_bytes = estimated_bytes;
        let slot_gen = slot.generation;

        self.key_index.insert(key, slot_idx);
        self.in_flight_bytes = self.in_flight_bytes.saturating_add(estimated_bytes);
        self.update_peak();

        if is_prefetch {
            metrics.prefetch_issued = metrics.prefetch_issued.saturating_add(1);
            metrics.prefetch_total_bytes = metrics
                .prefetch_total_bytes
                .saturating_add(estimated_bytes as u64);
        } else {
            metrics.cache_misses = metrics.cache_misses.saturating_add(1);
        }

        Ok(InFlightSlotTicket {
            slot_idx,
            generation: slot_gen,
            key,
            is_prefetch,
            coalesced: false,
        })
    }

    /// Cancels one waiter on an in-flight load. Only aborts and frees the slot once the
    /// final waiter leaves (`waiters == 0`), keeping shared loads alive for other waiters.
    pub fn cancel_waiter(&mut self, ticket: InFlightSlotTicket) -> bool {
        let Some(slot) = self.slots.get_mut(ticket.slot_idx) else {
            return false;
        };
        if slot.generation != ticket.generation
            || slot.key != Some(ticket.key)
            || slot.state != ExpertSlotState::Loading
        {
            return false;
        }
        slot.waiters = slot.waiters.saturating_sub(1);
        if slot.waiters == 0 {
            self.in_flight_bytes = self.in_flight_bytes.saturating_sub(slot.reserved_bytes);
            self.key_index.remove(&ticket.key);
            slot.state = ExpertSlotState::Free;
            slot.key = None;
            slot.reserved_bytes = 0;
            slot.generation = slot.generation.wrapping_add(1).max(1);
            return true;
        }
        false
    }

    /// Atomically publishes a complete, verified 3-projection expert payload into `slot_idx`.
    /// Rejects stale completions whose `(model_fingerprint, slot_idx, generation)` no longer match.
    pub fn publish_complete(
        &mut self,
        ticket: InFlightSlotTicket,
        payload: ExpertTriplePayload,
        acquire_lease_immediately: bool,
        metrics: &mut ExpertStreamingMetrics,
    ) -> CoreResult<Option<ExpertSlotLease>> {
        if ticket.key.model_fingerprint != self.model_fingerprint {
            metrics.stale_completions_dropped = metrics.stale_completions_dropped.saturating_add(1);
            return Ok(None);
        }
        let Some(slot) = self.slots.get_mut(ticket.slot_idx) else {
            metrics.stale_completions_dropped = metrics.stale_completions_dropped.saturating_add(1);
            return Ok(None);
        };
        if slot.generation != ticket.generation
            || slot.key != Some(ticket.key)
            || slot.state != ExpertSlotState::Loading
        {
            metrics.stale_completions_dropped = metrics.stale_completions_dropped.saturating_add(1);
            return Ok(None);
        }

        let actual_bytes = payload.total_bytes();
        let old_reserved = slot.reserved_bytes;
        slot.reserved_bytes = actual_bytes;
        slot.payload = payload;
        slot.waiters = 0;

        let lease_opt = if acquire_lease_immediately {
            slot.state = ExpertSlotState::InUse;
            slot.reader_leases = slot.reader_leases.saturating_add(1);
            slot.used_since_load = true;
            Some(ExpertSlotLease {
                slot_idx: ticket.slot_idx,
                generation: slot.generation,
                key: ticket.key,
            })
        } else {
            slot.state = ExpertSlotState::Ready;
            None
        };

        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(old_reserved);
        self.allocated_bytes = self.allocated_bytes.saturating_add(actual_bytes);
        self.update_peak();

        Ok(lease_opt)
    }

    /// Aborts a failed load cleanly without publishing any partial projection bytes.
    pub fn fail_load(&mut self, ticket: InFlightSlotTicket) {
        let Some(slot) = self.slots.get_mut(ticket.slot_idx) else {
            return;
        };
        if slot.generation != ticket.generation
            || slot.key != Some(ticket.key)
            || slot.state != ExpertSlotState::Loading
        {
            return;
        }
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(slot.reserved_bytes);
        self.key_index.remove(&ticket.key);
        slot.state = ExpertSlotState::Free;
        slot.key = None;
        slot.waiters = 0;
        slot.reserved_bytes = 0;
        slot.payload.gate.clear();
        slot.payload.up.clear();
        slot.payload.down.clear();
        slot.generation = slot.generation.wrapping_add(1).max(1);
    }

    /// Acquires an additional GPU/device submission lease pinning this slot until command completion.
    pub fn acquire_device_lease(&mut self, lease: ExpertSlotLease) -> CoreResult<()> {
        let slot = self
            .slots
            .get_mut(lease.slot_idx)
            .ok_or(CoreError::InvalidLayout("device lease slot out of range"))?;
        if slot.generation != lease.generation || slot.key != Some(lease.key) {
            return Err(CoreError::InvalidLayout(
                "stale generation on acquire_device_lease",
            ));
        }
        slot.device_leases = slot.device_leases.saturating_add(1);
        slot.state = ExpertSlotState::InUse;
        Ok(())
    }

    /// Releases a GPU/device submission lease once the device command buffer finishes.
    pub fn release_device_lease(&mut self, lease: ExpertSlotLease) {
        if let Some(slot) = self.slots.get_mut(lease.slot_idx) {
            if slot.generation == lease.generation && slot.key == Some(lease.key) {
                slot.device_leases = slot.device_leases.saturating_sub(1);
                if slot.reader_leases == 0
                    && slot.device_leases == 0
                    && slot.state == ExpertSlotState::InUse
                {
                    slot.state = if self.policy.shrinking {
                        ExpertSlotState::Reclaimable
                    } else {
                        ExpertSlotState::Ready
                    };
                }
            }
        }
    }

    /// Releases a CPU/reader lease on a slot.
    pub fn release_lease(&mut self, lease: ExpertSlotLease) {
        if let Some(slot) = self.slots.get_mut(lease.slot_idx) {
            if slot.generation == lease.generation && slot.key == Some(lease.key) {
                slot.reader_leases = slot.reader_leases.saturating_sub(1);
                if slot.reader_leases == 0
                    && slot.device_leases == 0
                    && slot.state == ExpertSlotState::InUse
                {
                    slot.state = if self.policy.shrinking {
                        ExpertSlotState::Reclaimable
                    } else {
                        ExpertSlotState::Ready
                    };
                }
            }
        }
    }

    /// Reclaims zero-lease cached slots under OS memory pressure (`onTrimMemory` / iOS warning),
    /// pausing prefetch first and never freeing slots pinned by active reader or device leases.
    pub fn shrink_under_pressure(
        &mut self,
        target_free_bytes: usize,
        metrics: &mut ExpertStreamingMetrics,
    ) -> ReclaimOutcome {
        self.policy.shrinking = true;
        self.policy.prefetch_paused = true;
        self.policy.cooldown_remaining = self.policy.cooldown_steps_default;

        let mut reclaimed_slots = 0_usize;
        let mut reclaimed_bytes = 0_usize;
        let mut blocked_slots = 0_usize;

        // Evict LRU unpinned slots until target_free_bytes is satisfied or none remain.
        loop {
            if target_free_bytes > 0 && reclaimed_bytes >= target_free_bytes {
                break;
            }
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    matches!(
                        s.state,
                        ExpertSlotState::Ready | ExpertSlotState::Reclaimable
                    ) && !s.is_pinned()
                })
                .min_by_key(|(_, s)| s.lru_tick)
                .map(|(i, _)| i);
            let Some(idx) = victim else {
                break;
            };
            let freed = self.evict_slot_unpinned(idx, metrics);
            reclaimed_slots += 1;
            reclaimed_bytes = reclaimed_bytes.saturating_add(freed);
        }

        for s in &self.slots {
            if s.device_leases > 0 || s.reader_leases > 0 {
                blocked_slots += 1;
            }
        }

        if reclaimed_slots > 0 {
            self.policy.reclaim_count = self.policy.reclaim_count.saturating_add(1);
            metrics.reclaim_events = metrics.reclaim_events.saturating_add(1);
            metrics.reclaim_bytes_freed = metrics
                .reclaim_bytes_freed
                .saturating_add(reclaimed_bytes as u64);
            ReclaimOutcome::Reclaimed {
                slots: reclaimed_slots,
                bytes: reclaimed_bytes,
            }
        } else if blocked_slots > 0 {
            ReclaimOutcome::DeferredDeviceInFlight { blocked_slots }
        } else {
            self.policy.failed_count = self.policy.failed_count.saturating_add(1);
            ReclaimOutcome::FailedInsufficientFreeable
        }
    }

    /// Requests leaving shrink mode after memory pressure subsides (subject to cooldown).
    pub fn request_restore(&mut self) -> ReclaimOutcome {
        self.policy.request_restore()
    }

    /// Atomically pins a batch of already-resident expert slots (`A3.07`).
    ///
    /// If ANY key in `keys` is missing, has a mismatched fingerprint, or is not ready,
    /// ALL leases acquired earlier in this batch are rolled back cleanly (zero leaked leases!).
    pub fn acquire_ready_batch_atomic(
        &mut self,
        keys: &[ExpertKey],
        metrics: &mut ExpertStreamingMetrics,
    ) -> CoreResult<Vec<ExpertSlotLease>> {
        let mut acquired = Vec::with_capacity(keys.len());
        let saved_hits = metrics.cache_hits;
        let saved_pf_hits = metrics.prefetch_hits_on_time;
        for &key in keys {
            if let Some(lease) = self.try_acquire_ready(key, metrics) {
                acquired.push(lease);
            } else {
                for lease in acquired {
                    self.release_lease(lease);
                }
                metrics.cache_hits = saved_hits;
                metrics.prefetch_hits_on_time = saved_pf_hits;
                return Err(CoreError::ResourceExhausted(
                    "atomic batch acquire failed; rolled back all partial slot pins",
                ));
            }
        }
        Ok(acquired)
    }

    /// Atomically reserves a batch of slots for loading (`A3.07`).
    ///
    /// If ANY reservation in `requests` fails (capacity exhausted, all slots pinned, or
    /// fingerprint mismatch), EVERY reservation acquired earlier in this batch is cancelled
    /// cleanly so ZERO slots and ZERO `in_flight_bytes` are leaked!
    pub fn begin_load_batch_atomic(
        &mut self,
        requests: &[(ExpertKey, usize)],
        is_prefetch: bool,
        metrics: &mut ExpertStreamingMetrics,
    ) -> CoreResult<Vec<InFlightSlotTicket>> {
        let mut tickets = Vec::with_capacity(requests.len());
        for &(key, est_bytes) in requests {
            match self.begin_load(key, est_bytes, is_prefetch, metrics) {
                Ok(ticket) => tickets.push(ticket),
                Err(err) => {
                    for ticket in tickets.into_iter().rev() {
                        self.cancel_waiter(ticket);
                    }
                    return Err(err);
                }
            }
        }
        Ok(tickets)
    }

    /// Rotates the pool onto a strictly newer snapshot identity (`A3.07`).
    ///
    /// Existing in-flight requests holding leases on an older generation KEEP their exact slots
    /// and payloads untouched until they release their leases; unpinned older-generation slots
    /// become `Reclaimable` and new acquisitions miss cleanly onto the new fingerprint.
    pub fn rotate_snapshot_identity(
        &mut self,
        new_identity: crate::qwen4_pool_parity::ExpertPoolIdentity,
    ) -> CoreResult<u64> {
        if new_identity.snapshot_generation <= self.snapshot_generation {
            return Err(CoreError::InvalidLayout(
                "rotate_snapshot_identity requires strictly increasing snapshot_generation",
            ));
        }
        let new_fp = new_identity.derive_fingerprint_u64();
        let new_gen = new_identity.snapshot_generation;
        for slot in &mut self.slots {
            if slot.snapshot_generation < new_gen
                && !slot.is_pinned()
                && slot.state == ExpertSlotState::Ready
            {
                slot.state = ExpertSlotState::Reclaimable;
            }
        }
        self.snapshot_generation = new_gen;
        self.model_fingerprint = new_fp;
        self.identity = Some(new_identity);
        Ok(new_fp)
    }

    /// Generation-fenced retirement of obsolete snapshot generations (`A3.07`).
    ///
    /// - Strictly REJECTS stale/duplicate retire calls (`target_generation <= retired_up_to_generation`
    ///   or `target_generation == 0`) or future generations (`target_generation > snapshot_generation`).
    /// - NEVER evicts slots belonging to a newer generation (`slot.snapshot_generation > target_generation`).
    /// - NEVER evicts slots currently pinned by old in-flight requests (`reader_leases > 0 || device_leases > 0`).
    pub fn retire_generation(
        &mut self,
        target_generation: u64,
        metrics: &mut ExpertStreamingMetrics,
    ) -> CoreResult<usize> {
        if target_generation == 0 || target_generation <= self.retired_up_to_generation {
            return Err(CoreError::InvalidLayout(
                "stale snapshot generation retire rejected",
            ));
        }
        if target_generation > self.snapshot_generation {
            return Err(CoreError::InvalidLayout(
                "cannot retire future snapshot generation",
            ));
        }
        let mut evicted = 0_usize;
        let victim_indices: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.state != ExpertSlotState::Free
                    && s.snapshot_generation <= target_generation
                    && !s.is_pinned()
            })
            .map(|(idx, _)| idx)
            .collect();
        for idx in victim_indices {
            self.evict_slot_unpinned(idx, metrics);
            evicted += 1;
        }
        self.retired_up_to_generation = target_generation;
        Ok(evicted)
    }

    /// Generation-fenced single-slot retirement (`A3.07`): rejects stale slot generation tokens
    /// so a late retire can NEVER evict a newer generation occupying the same physical slot.
    pub fn retire_slot_fenced(
        &mut self,
        slot_idx: usize,
        expected_slot_generation: u64,
        metrics: &mut ExpertStreamingMetrics,
    ) -> CoreResult<bool> {
        let slot = self
            .slots
            .get(slot_idx)
            .ok_or(CoreError::InvalidLayout("retire_slot_fenced slot out of range"))?;
        if slot.generation != expected_slot_generation {
            return Err(CoreError::InvalidLayout(
                "stale slot generation retire rejected",
            ));
        }
        if slot.is_pinned() {
            return Ok(false);
        }
        if slot.state == ExpertSlotState::Free {
            return Ok(false);
        }
        self.evict_slot_unpinned(slot_idx, metrics);
        Ok(true)
    }

    fn update_peak(&mut self) {
        let total = self.total_committed_bytes();
        if total > self.peak_total_bytes {
            self.peak_total_bytes = total;
        }
    }

    fn evict_slot_unpinned(&mut self, idx: usize, metrics: &mut ExpertStreamingMetrics) -> usize {
        let slot = &mut self.slots[idx];
        let freed = slot.reserved_bytes;
        if slot.is_prefetch && !slot.used_since_load {
            metrics.prefetch_wasted_bytes =
                metrics.prefetch_wasted_bytes.saturating_add(freed as u64);
        }
        if let Some(old_key) = slot.key.take() {
            self.key_index.remove(&old_key);
        }
        self.allocated_bytes = self.allocated_bytes.saturating_sub(freed);
        slot.reserved_bytes = 0;
        slot.state = ExpertSlotState::Free;
        slot.is_prefetch = false;
        slot.used_since_load = false;
        slot.waiters = 0;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        freed
    }

    fn evict_for_reservation(
        &mut self,
        needed_bytes: usize,
        metrics: &mut ExpertStreamingMetrics,
    ) -> CoreResult<usize> {
        while self.total_committed_bytes().saturating_add(needed_bytes) > self.max_bytes {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    matches!(
                        s.state,
                        ExpertSlotState::Ready | ExpertSlotState::Reclaimable
                    ) && !s.is_pinned()
                })
                .min_by_key(|(_, s)| s.lru_tick)
                .map(|(i, _)| i);
            let Some(idx) = victim else {
                return Err(CoreError::ResourceExhausted(
                    "ExpertPool byte ceiling exhausted with all slots pinned",
                ));
            };
            self.evict_slot_unpinned(idx, metrics);
        }

        if let Some((idx, _)) = self
            .slots
            .iter()
            .enumerate()
            .find(|(_, s)| s.state == ExpertSlotState::Free)
        {
            return Ok(idx);
        }

        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                matches!(
                    s.state,
                    ExpertSlotState::Ready | ExpertSlotState::Reclaimable
                ) && !s.is_pinned()
            })
            .min_by_key(|(_, s)| s.lru_tick)
            .map(|(i, _)| i)
            .ok_or(CoreError::ResourceExhausted(
                "ExpertPool has zero freeable slots (all slots pinned)",
            ))?;
        self.evict_slot_unpinned(victim, metrics);
        Ok(victim)
    }
}
