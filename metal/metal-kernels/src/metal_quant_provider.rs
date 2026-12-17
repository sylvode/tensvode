//! Metal quantization execution provider, `bytesNoCopy` 16 KiB + `MTLSharedEvent` lease guards,
//! Apple M5 Metal 4 NAX vs M1..M4 `simdgroup_matrix` dispatch selector, Gemma 4 variable-FFN
//! binding validation, and Qwen 3.5 multi-slot lease checks (`Q28`, `Q50`, `Q75`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_codec::Ih4Rate;

use crate::metal_apple_plan::{AppleHardwareCapabilities, AppleSiliconGpuTier};
pub use crate::metal_ds_quant_gpu::{
    MetalLiveQuantDispatchReceipt, compile_all_ds_quant_msl_pipelines,
    dispatch_metal_a8_hadamard_w4_gemv_live, dispatch_metal_ih4_swar_gemv_live,
    dispatch_metal_iq2_s_gemv_live, dispatch_metal_mxfp4_ue8m0_gemv_live,
    dispatch_metal_pair_gemv_live,
};
use crate::metal_ds_quant_msl::ds_quant_msl_catalog;

/// Mandatory Apple Silicon VM page alignment for Metal `bytesNoCopy` mappings (`16 KiB`).
pub const METAL_BYTES_NO_COPY_PAGE_ALIGN: usize = 16_384;

/// Validates Apple Silicon `16 KiB` `bytesNoCopy` buffer alignment and length invariants (`Q50`).
///
/// Rejects alignment `< 16384`, non-power-of-two alignment, misaligned `base_addr`, zero length,
/// or length not divisible by `16384` with [`QuantErrorCode::IoAlignmentOrShortRead`] (exit 63).
pub fn validate_bytes_no_copy_alignment(
    base_addr: usize,
    byte_len: usize,
    alignment_bytes: usize,
) -> CoreResult<()> {
    if alignment_bytes < METAL_BYTES_NO_COPY_PAGE_ALIGN || !alignment_bytes.is_power_of_two() {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "validate_bytes_no_copy_alignment",
            format!(
                "Metal bytesNoCopy alignment {alignment_bytes} < required {METAL_BYTES_NO_COPY_PAGE_ALIGN} B"
            ),
        ));
    }
    if base_addr == 0 || !base_addr.is_multiple_of(alignment_bytes) {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "validate_bytes_no_copy_alignment",
            format!(
                "Metal bytesNoCopy base_addr 0x{base_addr:x} must be non-null and aligned to {alignment_bytes} B"
            ),
        ));
    }
    if byte_len == 0 || !byte_len.is_multiple_of(alignment_bytes) {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "validate_bytes_no_copy_alignment",
            format!(
                "Metal bytesNoCopy byte_len {byte_len} must be a positive multiple of {alignment_bytes} B"
            ),
        ));
    }
    Ok(())
}

/// Logical role of a GPU buffer tracked by [`MetalBufferLeaseGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalBufferKind {
    BytesNoCopyWeights,
    StreamingExpert,
    RecurrentOrKvSlot,
    SharedScratch,
}

/// Registered pinned buffer metadata inside [`MetalBufferLeaseGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalPinnedBufferRecord {
    pub buffer_id: u64,
    pub kind: MetalBufferKind,
    pub base_addr: usize,
    pub byte_len: usize,
    pub alignment_bytes: usize,
}

/// Active `MTLSharedEvent` completion lease pinning a Metal buffer until `target_value` (`Q50`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MetalSharedEventLease {
    pub lease_id: u64,
    pub buffer_id: u64,
    pub target_value: u64,
    pub slot_id: Option<u32>,
    pub kind: MetalBufferKind,
}

/// Enforces `16 KiB` `bytesNoCopy` weight alignment and `MTLSharedEvent` fence pinning across
/// static weight mappings, streaming MoE experts, and concurrent multi-slot KV/recurrent buffers (`Q50`).
#[derive(Clone, Debug, Default)]
pub struct MetalBufferLeaseGuard {
    signaled_event_value: u64,
    next_lease_id: u64,
    buffers: BTreeMap<u64, MetalPinnedBufferRecord>,
    active_leases: BTreeMap<u64, MetalSharedEventLease>,
}

impl MetalBufferLeaseGuard {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn signaled_event_value(&self) -> u64 {
        self.signaled_event_value
    }

    #[must_use]
    pub fn active_lease_count(&self) -> usize {
        self.active_leases.len()
    }

    #[must_use]
    pub fn registered_buffer_count(&self) -> usize {
        self.buffers.len()
    }

    /// Registers a `16 KiB`-aligned `bytesNoCopy` weight or streaming expert buffer.
    ///
    /// Fails with [`QuantErrorCode::IoAlignmentOrShortRead`] (exit 63) if alignment `< 16384`
    /// or geometry is misaligned, and [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64) on
    /// duplicate `buffer_id`.
    pub fn register_bytes_no_copy_buffer(
        &mut self,
        buffer_id: u64,
        base_addr: usize,
        byte_len: usize,
        alignment_bytes: usize,
        kind: MetalBufferKind,
    ) -> CoreResult<()> {
        validate_bytes_no_copy_alignment(base_addr, byte_len, alignment_bytes)?;
        if self.buffers.contains_key(&buffer_id) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MetalBufferLeaseGuard::register_bytes_no_copy_buffer",
                format!("duplicate Metal buffer_id {buffer_id} already registered"),
            ));
        }
        self.buffers.insert(
            buffer_id,
            MetalPinnedBufferRecord {
                buffer_id,
                kind,
                base_addr,
                byte_len,
                alignment_bytes,
            },
        );
        Ok(())
    }

    /// Pins a registered buffer until `MTLSharedEvent` signaled value reaches `target_value`.
    pub fn pin_until_shared_event(
        &mut self,
        buffer_id: u64,
        target_value: u64,
        slot_id: Option<u32>,
    ) -> CoreResult<MetalSharedEventLease> {
        let Some(rec) = self.buffers.get(&buffer_id) else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MetalBufferLeaseGuard::pin_until_shared_event",
                format!("cannot pin unregistered Metal buffer_id {buffer_id}"),
            ));
        };
        if target_value == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MetalBufferLeaseGuard::pin_until_shared_event",
                "MTLSharedEvent target_value must be >= 1",
            ));
        }
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        let lease = MetalSharedEventLease {
            lease_id: self.next_lease_id,
            buffer_id,
            target_value,
            slot_id,
            kind: rec.kind,
        };
        self.active_leases.insert(lease.lease_id, lease);
        Ok(lease)
    }

    /// Advances the observed GPU `MTLSharedEvent` signaled value monotonically and retires all
    /// completed leases whose `target_value <= new_signaled_value`.
    pub fn advance_shared_event(&mut self, new_signaled_value: u64) -> CoreResult<usize> {
        if new_signaled_value < self.signaled_event_value {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MetalBufferLeaseGuard::advance_shared_event",
                format!(
                    "non-monotonic MTLSharedEvent regression {new_signaled_value} < {}",
                    self.signaled_event_value
                ),
            ));
        }
        self.signaled_event_value = new_signaled_value;
        let retired: Vec<u64> = self
            .active_leases
            .iter()
            .filter(|(_, lease)| lease.target_value <= new_signaled_value)
            .map(|(&id, _)| id)
            .collect();
        for id in &retired {
            self.active_leases.remove(id);
        }
        Ok(retired.len())
    }

    /// Returns `true` if `buffer_id` currently has any uncompleted `MTLSharedEvent` lease.
    #[must_use]
    pub fn is_buffer_pinned(&self, buffer_id: u64) -> bool {
        self.active_leases
            .values()
            .any(|l| l.buffer_id == buffer_id && self.signaled_event_value < l.target_value)
    }

    /// Returns the maximum active `target_value` pinning `buffer_id`, if any.
    #[must_use]
    pub fn max_pinned_target_for_buffer(&self, buffer_id: u64) -> Option<u64> {
        self.active_leases
            .values()
            .filter(|l| l.buffer_id == buffer_id && self.signaled_event_value < l.target_value)
            .map(|l| l.target_value)
            .max()
    }

    /// Attempts to release a specific lease early; fails with `SnapshotLeaseConflict` (exit 64)
    /// whenever `signaled_event_value < lease.target_value`.
    pub fn try_release_lease(&mut self, lease: &MetalSharedEventLease) -> CoreResult<()> {
        if self.signaled_event_value < lease.target_value {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MetalBufferLeaseGuard::try_release_lease",
                format!(
                    "cannot release lease {} on buffer {} before MTLSharedEvent reaches {} (current={})",
                    lease.lease_id, lease.buffer_id, lease.target_value, self.signaled_event_value
                ),
            ));
        }
        self.active_leases.remove(&lease.lease_id);
        Ok(())
    }

    /// Attempts to evict/reclaim `buffer_id`.
    ///
    /// Fails closed with [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64) if ANY active lease
    /// still pins `buffer_id` beyond `signaled_event_value`.
    pub fn try_evict_buffer(&mut self, buffer_id: u64) -> CoreResult<MetalPinnedBufferRecord> {
        if let Some(pending_target) = self.max_pinned_target_for_buffer(buffer_id) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MetalBufferLeaseGuard::try_evict_buffer",
                format!(
                    "early eviction refused for Metal buffer {buffer_id}: MTLSharedEvent signaled {} < target {pending_target}",
                    self.signaled_event_value
                ),
            ));
        }
        self.buffers.remove(&buffer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MetalBufferLeaseGuard::try_evict_buffer",
                format!("Metal buffer {buffer_id} not registered"),
            )
        })
    }
}

/// Matrix execution path selected for Apple Silicon GPUs (`M1..M4` vs `M5+ Metal 4 NAX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalMatrixDispatchMode {
    SimdgroupMatrix,
    Metal4Nax,
}

/// Selected Metal matrix kernel dispatch contract (`Q28`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalMatrixDispatchPlan {
    pub mode: MetalMatrixDispatchMode,
    pub tier: AppleSiliconGpuTier,
    pub compile_define: &'static str,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
}

/// Pure, deterministic Apple Silicon matrix dispatch selector (`TV_USE_METAL4_NAX` env-aware).
///
/// - `M1..M4` (`Apple7M1`, `Apple8M2`, `Apple9M3M4`): selects [`MetalMatrixDispatchMode::SimdgroupMatrix`];
///   refuses forced `TV_USE_METAL4_NAX=1` with [`QuantErrorCode::KernelUnsupported`] (exit 60).
/// - `M5+` (`Apple10M5Plus` with Metal 4): selects [`MetalMatrixDispatchMode::Metal4Nax`] by
///   default or when `TV_USE_METAL4_NAX=1`, and falls back to `SimdgroupMatrix` when `TV_USE_METAL4_NAX=0`.
pub fn select_metal_matrix_dispatch_with_env(
    caps: &AppleHardwareCapabilities,
    tv_use_metal4_nax: Option<&str>,
) -> CoreResult<MetalMatrixDispatchPlan> {
    if caps.tier == AppleSiliconGpuTier::Fallback {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "select_metal_matrix_dispatch",
            "Metal matrix dispatch requires Apple Silicon GPU tier (Apple7..Apple10)",
        ));
    }

    let hw_nax_capable = caps.tier >= AppleSiliconGpuTier::Apple10M5Plus && caps.supports_metal4;
    let normalized = tv_use_metal4_nax.map(|s| s.trim().to_ascii_lowercase());
    let mode = match normalized.as_deref() {
        Some("0" | "false" | "off" | "no") => MetalMatrixDispatchMode::SimdgroupMatrix,
        Some("1" | "true" | "on" | "yes" | "force" | "require") => {
            if !hw_nax_capable {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "select_metal_matrix_dispatch",
                    format!(
                        "TV_USE_METAL4_NAX=1 requires Apple10/M5+ Metal 4 GPU, got tier={} metal4={}",
                        caps.tier.as_str(),
                        caps.supports_metal4
                    ),
                ));
            }
            MetalMatrixDispatchMode::Metal4Nax
        }
        None | Some("" | "auto") => {
            if hw_nax_capable && caps.supports_metal4_nax {
                MetalMatrixDispatchMode::Metal4Nax
            } else {
                MetalMatrixDispatchMode::SimdgroupMatrix
            }
        }
        Some(other) => {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "select_metal_matrix_dispatch",
                format!("unrecognized TV_USE_METAL4_NAX value `{other}`"),
            ));
        }
    };

    let (compile_define, tile_m, tile_n, tile_k) = match mode {
        MetalMatrixDispatchMode::Metal4Nax => ("TV_USE_METAL4_NAX=1", 64, 64, 32),
        MetalMatrixDispatchMode::SimdgroupMatrix => ("TV_USE_SIMDGROUP_MATRIX=1", 32, 32, 16),
    };
    Ok(MetalMatrixDispatchPlan {
        mode,
        tier: caps.tier,
        compile_define,
        tile_m,
        tile_n,
        tile_k,
    })
}

/// Selects Metal matrix dispatch mode reading `TV_USE_METAL4_NAX` (or legacy `TV_METAL4_NAX`).
pub fn select_metal_matrix_dispatch(
    caps: &AppleHardwareCapabilities,
) -> CoreResult<MetalMatrixDispatchPlan> {
    let env_val = std::env::var("TV_USE_METAL4_NAX")
        .ok()
        .or_else(|| std::env::var("TV_METAL4_NAX").ok());
    select_metal_matrix_dispatch_with_env(caps, env_val.as_deref())
}

/// Execution tier classification for 2D `OutPair` VQ (`tv.ds_pair_v1`, `b in 1..=9`, `Q75`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalPairExecutionTier {
    /// `b <= 6` (`<= 64` entries / `<= 256 B`): threadgroup-staged fused register kernel.
    Fused,
    /// `b >= 7` (`128..=512` entries / `512..=2048 B`): device-tiled path tracking shared-mem contention.
    DeviceTile,
}

/// Detailed `OutPair` tiering and shared-memory contention report (`Q75`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalPairTierClassification {
    pub bits_per_pair: u8,
    pub codebook_entries: usize,
    pub codebook_bytes: usize,
    pub tier: MetalPairExecutionTier,
    pub shared_mem_contention_tracked: bool,
    pub index_bit_width: u8,
}

/// Classifies `OutPair` bit width `b in 1..=9` into `Fused` (`b <= 6`) vs `DeviceTile` (`b >= 7`)
/// and strictly enforces 16-bit `ushort` index width so `b == 9` never truncates to `uchar`.
pub fn classify_metal_pair_tier(
    bits_per_pair: u8,
    index_bit_width: u8,
) -> CoreResult<MetalPairTierClassification> {
    if !(1..=9).contains(&bits_per_pair) {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "classify_metal_pair_tier",
            format!("OutPair bits_per_pair must be in 1..=9, got {bits_per_pair}"),
        ));
    }
    if index_bit_width < 16 {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "classify_metal_pair_tier",
            format!(
                "OutPair b={bits_per_pair} requires 16-bit ushort index (got {index_bit_width}-bit; b=9 must never truncate to uchar)"
            ),
        ));
    }
    let codebook_entries = 1_usize << usize::from(bits_per_pair);
    let codebook_bytes = codebook_entries * 4;
    let (tier, contention) = if bits_per_pair <= 6 {
        (MetalPairExecutionTier::Fused, false)
    } else {
        (MetalPairExecutionTier::DeviceTile, true)
    };
    Ok(MetalPairTierClassification {
        bits_per_pair,
        codebook_entries,
        codebook_bytes,
        tier,
        shared_mem_contention_tracked: contention,
        index_bit_width,
    })
}

/// Quantization format variants bindable on Metal quantized projections (`Q28`, `Q50`, `Q75`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalQuantFormatKind {
    Ih4Swar(Ih4Rate),
    OutPair { bits_per_pair: u8 },
    A8HadamardW4,
    Mxfp4Ue8m0,
    Iq2S,
    Q4_0,
    Q4K,
    Q6K,
    Q8_0,
}

impl MetalQuantFormatKind {
    /// Minimum column alignment (in elements) required for this quantized format.
    #[must_use]
    pub const fn block_alignment_elems(self) -> usize {
        match self {
            Self::Ih4Swar(_) => 4,
            Self::OutPair { .. } => 1,
            Self::Mxfp4Ue8m0 => 2,
            Self::A8HadamardW4 | Self::Q4_0 | Self::Q8_0 => 32,
            Self::Iq2S | Self::Q4K | Self::Q6K => 256,
        }
    }

    /// Canonical MSL kernel entry point backing this format.
    #[must_use]
    pub const fn msl_entry_point(self) -> &'static str {
        match self {
            Self::Ih4Swar(_) => "tv_ds_ih4_swar_gemv_f16_f32",
            Self::OutPair { .. } => "tv_ds_pair_gemv_f16_f32",
            Self::A8HadamardW4 => "tv_a8_hadamard_w4_gemv",
            Self::Mxfp4Ue8m0 => "tv_mxfp4_ue8m0_gemv",
            Self::Iq2S => "tv_iq2_s_gemv",
            Self::Q4_0 => "tv_msl_gemv_q4_0_simd",
            Self::Q4K => "tv_g4_ffn_geglu_q4_k",
            Self::Q6K => "tv_g4_ffn_geglu_q6_k",
            Self::Q8_0 => "tv_msl_q8_0_dequant_gemv",
        }
    }
}

/// One quantized FFN projection binding (`gate`, `up`, or `down`) for Gemma 4 variable-FFN layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4FfnProjectionBinding {
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub format: MetalQuantFormatKind,
    pub buffer_id: u64,
    pub base_addr: usize,
    pub byte_len: usize,
    pub bytes_no_copy: bool,
}

/// Per-layer Gemma 4 variable-FFN quantized weight binding (`Q50`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4VarFfnLayerBinding {
    pub layer_idx: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub gate: Gemma4FfnProjectionBinding,
    pub up: Gemma4FfnProjectionBinding,
    pub down: Gemma4FfnProjectionBinding,
}

/// Validates heterogeneous per-layer Gemma 4 variable-FFN quantized bindings (`Q50`).
///
/// Allows distinct `ffn_dim` per layer while enforcing:
/// - `gate` and `up` shape `[ffn_dim, hidden_dim]` and `down` shape `[hidden_dim, ffn_dim]`
///   (`ProjectionDesync`, exit 55 on mismatch),
/// - quantization block column alignment (`BlockGeometry`, exit 52),
/// - `OutPair` codebook validity (`CodebookInvalid`, exit 57),
/// - `16 KiB` `bytesNoCopy` page alignment when zero-copy mapped (`IoAlignmentOrShortRead`, exit 63).
pub fn validate_gemma4_variable_ffn_bindings(
    layers: &[Gemma4VarFfnLayerBinding],
) -> CoreResult<()> {
    if layers.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_gemma4_variable_ffn_bindings",
            "Gemma 4 variable-FFN binding list must be non-empty",
        ));
    }
    for layer in layers {
        if layer.hidden_dim == 0 || layer.ffn_dim == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_gemma4_variable_ffn_bindings",
                format!("layer {} has zero hidden_dim or ffn_dim", layer.layer_idx),
            ));
        }
        if layer.gate.rows != layer.ffn_dim
            || layer.gate.cols != layer.hidden_dim
            || layer.up.rows != layer.ffn_dim
            || layer.up.cols != layer.hidden_dim
            || layer.down.rows != layer.hidden_dim
            || layer.down.cols != layer.ffn_dim
        {
            return Err(CoreError::quant(
                QuantErrorCode::ProjectionDesync,
                "validate_gemma4_variable_ffn_bindings",
                format!(
                    "layer {} gate/up/down FFN dimensions desynced (hidden={}, ffn={}, gate=[{},{}], up=[{},{}], down=[{},{}])",
                    layer.layer_idx,
                    layer.hidden_dim,
                    layer.ffn_dim,
                    layer.gate.rows,
                    layer.gate.cols,
                    layer.up.rows,
                    layer.up.cols,
                    layer.down.rows,
                    layer.down.cols,
                ),
            ));
        }
        for proj in [&layer.gate, &layer.up, &layer.down] {
            if let MetalQuantFormatKind::OutPair { bits_per_pair } = proj.format {
                let _ = classify_metal_pair_tier(bits_per_pair, 16)?;
            }
            let align = proj.format.block_alignment_elems();
            if !proj.cols.is_multiple_of(align) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "validate_gemma4_variable_ffn_bindings",
                    format!(
                        "layer {} projection `{}` cols={} not divisible by format alignment {align}",
                        layer.layer_idx, proj.name, proj.cols
                    ),
                ));
            }
            if proj.bytes_no_copy {
                validate_bytes_no_copy_alignment(
                    proj.base_addr,
                    proj.byte_len,
                    METAL_BYTES_NO_COPY_PAGE_ALIGN,
                )?;
            }
        }
    }
    Ok(())
}

/// Active Qwen 3.5 decode slot lease binding for concurrent continuous batching (`Q50`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35SlotLeaseBinding {
    pub slot_id: u32,
    pub recurrent_state_buf_id: u64,
    pub kv_cache_buf_id: u64,
    pub target_event_value: u64,
}

/// Verifies Qwen 3.5 multi-slot continuous-batch lease safety across `guard` (`Q50`).
///
/// Ensures every active slot ID is unique and in-bounds, every per-slot recurrent/KV buffer is
/// actively pinned past `guard.signaled_event_value()`, and all shared quantized weight buffers
/// remain pinned at least up to the highest `target_event_value` across the batch.
pub fn validate_qwen35_multislot_leases(
    guard: &MetalBufferLeaseGuard,
    max_slots: usize,
    shared_weight_buf_ids: &[u64],
    slots: &[Qwen35SlotLeaseBinding],
) -> CoreResult<u64> {
    if max_slots == 0 || slots.is_empty() || slots.len() > max_slots {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_qwen35_multislot_leases",
            format!(
                "invalid Qwen 3.5 active slot count {} for max_slots={max_slots}",
                slots.len()
            ),
        ));
    }
    if shared_weight_buf_ids.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_qwen35_multislot_leases",
            "shared_weight_buf_ids must be non-empty",
        ));
    }

    let mut seen_slots = BTreeSet::new();
    let mut max_target = 0_u64;
    for slot in slots {
        if (slot.slot_id as usize) >= max_slots {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_qwen35_multislot_leases",
                format!("slot_id {} >= max_slots {max_slots}", slot.slot_id),
            ));
        }
        if !seen_slots.insert(slot.slot_id) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "validate_qwen35_multislot_leases",
                format!(
                    "duplicate Qwen 3.5 slot_id {} in active batch",
                    slot.slot_id
                ),
            ));
        }
        if slot.target_event_value <= guard.signaled_event_value() {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "validate_qwen35_multislot_leases",
                format!(
                    "slot {} target_event_value {} already elapsed (signaled={})",
                    slot.slot_id,
                    slot.target_event_value,
                    guard.signaled_event_value()
                ),
            ));
        }
        for (label, buf_id) in [
            ("recurrent_state", slot.recurrent_state_buf_id),
            ("kv_cache", slot.kv_cache_buf_id),
        ] {
            let pinned = guard.max_pinned_target_for_buffer(buf_id).unwrap_or(0);
            if pinned < slot.target_event_value {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "validate_qwen35_multislot_leases",
                    format!(
                        "slot {} {label} buffer {buf_id} pinned target {pinned} < required {}",
                        slot.slot_id, slot.target_event_value
                    ),
                ));
            }
        }
        max_target = max_target.max(slot.target_event_value);
    }

    for &w_buf_id in shared_weight_buf_ids {
        let pinned = guard.max_pinned_target_for_buffer(w_buf_id).unwrap_or(0);
        if pinned < max_target {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "validate_qwen35_multislot_leases",
                format!(
                    "shared weight buffer {w_buf_id} pinned target {pinned} < batch max target {max_target}"
                ),
            ));
        }
    }
    Ok(max_target)
}

/// Returns the list of all DeepSeek / unified-quant Metal MSL entry points supported by this provider.
#[must_use]
pub fn metal_ds_quant_entry_points() -> Vec<&'static str> {
    ds_quant_msl_catalog()
        .iter()
        .map(|spec| spec.entry_point)
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::metal_ds_quant_msl::{
        MSL_DS_IH4_SWAR_GEMV_SOURCE, MSL_DS_PAIR_GEMV_SOURCE, verify_ih4_msl_zero_lut,
        verify_pair_msl_u16_index,
    };
    #[cfg(all(target_os = "macos", feature = "metal"))]
    use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
    #[cfg(all(target_os = "macos", feature = "metal"))]
    use tensvode_quant_codec::{bits_pack_lsb0, decode_iq2_s_blocks};
    use tensvode_quant_codec::{
        decode_ds_mxfp4_block, encode_ds_mxfp4_block, encode_ih4_swar, ih4_swar_dot_f32,
    };

    #[test]
    fn t_q28_pos() {
        // 1) M1..M4 default to simdgroup_matrix; M5+ Metal 4 selects Metal4Nax (env-overridable).
        let m1 = AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple7M1, 16, false);
        let m4 = AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple9M3M4, 48, true);
        let m5 =
            AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple10M5Plus, 128, true);

        let p_m1 = select_metal_matrix_dispatch_with_env(&m1, None).unwrap();
        assert_eq!(p_m1.mode, MetalMatrixDispatchMode::SimdgroupMatrix);
        let p_m4 = select_metal_matrix_dispatch_with_env(&m4, None).unwrap();
        assert_eq!(p_m4.mode, MetalMatrixDispatchMode::SimdgroupMatrix);
        let p_m5_auto = select_metal_matrix_dispatch_with_env(&m5, None).unwrap();
        assert_eq!(p_m5_auto.mode, MetalMatrixDispatchMode::Metal4Nax);
        assert_eq!(p_m5_auto.compile_define, "TV_USE_METAL4_NAX=1");
        let p_m5_force = select_metal_matrix_dispatch_with_env(&m5, Some("1")).unwrap();
        assert_eq!(p_m5_force.mode, MetalMatrixDispatchMode::Metal4Nax);
        let p_m5_optout = select_metal_matrix_dispatch_with_env(&m5, Some("0")).unwrap();
        assert_eq!(p_m5_optout.mode, MetalMatrixDispatchMode::SimdgroupMatrix);

        // 2) All 5 DeepSeek / unified-quant MSL kernels are registered.
        let entries = metal_ds_quant_entry_points();
        assert_eq!(
            entries,
            vec![
                "tv_ds_ih4_swar_gemv_f16_f32",
                "tv_ds_pair_gemv_f16_f32",
                "tv_a8_hadamard_w4_gemv",
                "tv_mxfp4_ue8m0_gemv",
                "tv_iq2_s_gemv",
            ]
        );

        // 3) Live Metal GPU compilation + MXFP4 / IQ2_S / A8-Hadamard execution when metal feature is active.
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let compiled = compile_all_ds_quant_msl_pipelines().unwrap();
            assert_eq!(compiled.len(), 5);
            for (name, max_tg) in &compiled {
                assert!(*max_tg >= 128, "pipeline {name} max_tg={max_tg}");
            }

            // Verify IQ2_S live GPU parity against tensvode_quant_codec::decode_iq2_s_blocks.
            let mut iq2_blk = [0_u8; 82];
            iq2_blk[0..2].copy_from_slice(&f32_to_f16(0.25_f32).to_le_bytes());
            for i in 0..32 {
                iq2_blk[2 + i] = ((i * 17 + 3) & 0xFF) as u8;
                iq2_blk[34 + i] = ((i * 29 + 5) & 0xFF) as u8;
            }
            for i in 0..8 {
                iq2_blk[66 + i] = ((i * 7 + 1) & 0xFF) as u8;
                iq2_blk[74 + i] = (0x21 + (i as u8) * 0x11) & 0x77;
            }
            let x_iq2: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.03 - 3.0) * 0.25).collect();
            let decoded_iq2 = decode_iq2_s_blocks(&iq2_blk, 256).unwrap();
            let ref_dot: f32 = decoded_iq2
                .iter()
                .zip(x_iq2.iter())
                .map(|(w, xv)| w * xv)
                .sum();
            let iq2_rcpt = dispatch_metal_iq2_s_gemv_live(&iq2_blk, &x_iq2, 1, 256).unwrap();
            assert!(iq2_rcpt.completed_event_value > 0);
            assert!(
                (iq2_rcpt.output[0] - ref_dot).abs() <= 1e-3,
                "IQ2_S GPU mismatch: got={} ref={ref_dot}",
                iq2_rcpt.output[0]
            );

            // Verify A8 Hadamard W4 live GPU dispatch (both FP8+UE8M0 and INT8 modes) with exact
            // CPU reference numerical parity (`A4-M3`).
            let mut w4 = vec![0_u8; 2 * 2 * 18];
            for row in 0..2 {
                for b in 0..2 {
                    let off = (row * 2 + b) * 18;
                    w4[off..off + 2].copy_from_slice(&f32_to_f16(0.5_f32).to_le_bytes());
                    w4[off + 2..off + 18].fill(if row == 0 { 0x9A } else { 0x67 });
                }
            }
            let x_a8: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).sin() * 2.5).collect();
            let signs = [0xAA_u8; 8];
            let cpu_ref_a8 = |act_mode: u32, use_signs: bool| -> Vec<f32> {
                let mut ref_out = vec![0.0_f32; 2];
                for (row, slot) in ref_out.iter_mut().enumerate() {
                    let mut acc = 0.0_f32;
                    for b in 0..2 {
                        let mut x_rot = [0.0_f32; 32];
                        for (lane, dst) in x_rot.iter_mut().enumerate() {
                            let col = b * 32 + lane;
                            let mut xv = x_a8[col];
                            if use_signs && ((signs[col >> 3] >> (col & 7)) & 1) != 0 {
                                xv = -xv;
                            }
                            *dst = xv;
                        }
                        let mut step = 1_usize;
                        while step < 32 {
                            for i in 0..32 {
                                if (i & step) == 0 {
                                    let a = x_rot[i];
                                    let bv = x_rot[i | step];
                                    x_rot[i] = a + bv;
                                    x_rot[i | step] = a - bv;
                                }
                            }
                            step <<= 1;
                        }
                        for v in &mut x_rot {
                            *v *= 0.176_776_7_f32;
                        }
                        let amax = x_rot.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                        let off = (row * 2 + b) * 18;
                        let d_w = tensvode_core_dtype::f16_to_f32(u16::from_le_bytes([
                            w4[off],
                            w4[off + 1],
                        ]));
                        for lane in 0..32 {
                            let x_q = if act_mode == 0 {
                                let a = amax.max(1e-4);
                                let s_u8 =
                                    tensvode_core_dtype::f32_to_ue8m0_ceil_pow2(a / 448.0).unwrap();
                                let s_act = tensvode_core_dtype::ue8m0_to_f32(s_u8);
                                let q8 = tensvode_core_dtype::f32_to_fp8_e4m3(
                                    (x_rot[lane] / s_act).clamp(-448.0, 448.0),
                                );
                                tensvode_core_dtype::fp8_e4m3_to_f32(q8) * s_act
                            } else {
                                let s_act = amax / 127.0;
                                let q_i = if s_act > 0.0 {
                                    (x_rot[lane] / s_act).round_ties_even().clamp(-127.0, 127.0)
                                } else {
                                    0.0
                                };
                                q_i * s_act
                            };
                            let packed = w4[off + 2 + (lane & 15)];
                            let nib = if lane < 16 {
                                packed & 0x0F
                            } else {
                                (packed >> 4) & 0x0F
                            };
                            let w = d_w * ((i32::from(nib) - 8) as f32);
                            acc += w * x_q;
                        }
                    }
                    *slot = acc;
                }
                ref_out
            };

            let fp8_rcpt =
                dispatch_metal_a8_hadamard_w4_gemv_live(&w4, &x_a8, &signs, 2, 64, 0, true)
                    .unwrap();
            assert!(fp8_rcpt.completed_event_value > 0);
            let ref_fp8 = cpu_ref_a8(0, true);
            for (r, (&got, &exp)) in fp8_rcpt.output.iter().zip(ref_fp8.iter()).enumerate() {
                assert!(
                    got.is_finite() && (got - exp).abs() <= 1e-2,
                    "A8 Hadamard FP8 row {r} mismatch: got={got} ref={exp}"
                );
            }
            let i8_rcpt =
                dispatch_metal_a8_hadamard_w4_gemv_live(&w4, &x_a8, &signs, 2, 64, 1, false)
                    .unwrap();
            assert!(i8_rcpt.completed_event_value > 0);
            let ref_i8 = cpu_ref_a8(1, false);
            for (r, (&got, &exp)) in i8_rcpt.output.iter().zip(ref_i8.iter()).enumerate() {
                assert!(
                    got.is_finite() && (got - exp).abs() <= 1e-2,
                    "A8 Hadamard INT8 row {r} mismatch: got={got} ref={exp}"
                );
            }
        }
    }

    #[test]
    fn t_q28_neg() {
        // Forcing Metal 4 NAX on M1..M4 or Fallback MUST fail closed with KernelUnsupported (60).
        for caps in [
            AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Fallback, 16, false),
            AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple7M1, 16, false),
            AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple8M2, 32, false),
            AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple9M3M4, 48, true),
        ] {
            let err = select_metal_matrix_dispatch_with_env(&caps, Some("1")).unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        // MXFP4 UE8M0 0xFF (NaN) scale MUST be rejected with ScaleUnderflowOrNan (53).
        let bad_mxfp4 =
            dispatch_metal_mxfp4_ue8m0_gemv_live(&[0xD5; 16], &[0xFF], &[1.0; 32], 1, 32);
        let err = bad_mxfp4.unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::ScaleUnderflowOrNan));
        assert_eq!(err.cli_exit_code(), 53);
    }

    #[test]
    fn t_q50_pos() {
        // 1) 16 KiB bytesNoCopy weight & streaming expert buffers stay pinned until MTLSharedEvent target.
        let mut guard = MetalBufferLeaseGuard::new();
        guard
            .register_bytes_no_copy_buffer(
                100,
                0x0010_0000,
                65_536,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::BytesNoCopyWeights,
            )
            .unwrap();
        guard
            .register_bytes_no_copy_buffer(
                101,
                0x0012_0000,
                32_768,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::StreamingExpert,
            )
            .unwrap();
        let lease_w = guard.pin_until_shared_event(100, 5, None).unwrap();
        let lease_e = guard.pin_until_shared_event(101, 5, Some(0)).unwrap();
        assert!(guard.is_buffer_pinned(100));
        assert!(guard.is_buffer_pinned(101));

        assert_eq!(guard.advance_shared_event(4).unwrap(), 0);
        assert!(guard.is_buffer_pinned(100));
        assert_eq!(guard.advance_shared_event(5).unwrap(), 2);
        guard.try_release_lease(&lease_w).unwrap();
        guard.try_release_lease(&lease_e).unwrap();
        assert!(!guard.is_buffer_pinned(100));
        assert_eq!(guard.try_evict_buffer(100).unwrap().buffer_id, 100);
        assert_eq!(guard.try_evict_buffer(101).unwrap().buffer_id, 101);

        // 2) Gemma 4 variable-FFN bindings allow heterogeneous ffn_dim across layers.
        let mk_proj = |name, rows, cols, fmt, id| Gemma4FfnProjectionBinding {
            name,
            rows,
            cols,
            format: fmt,
            buffer_id: id,
            base_addr: 0x0020_0000 + (id as usize) * 65_536,
            byte_len: 65_536,
            bytes_no_copy: true,
        };
        let layers = vec![
            Gemma4VarFfnLayerBinding {
                layer_idx: 0,
                hidden_dim: 256,
                ffn_dim: 512,
                gate: mk_proj("gate", 512, 256, MetalQuantFormatKind::Mxfp4Ue8m0, 1),
                up: mk_proj("up", 512, 256, MetalQuantFormatKind::Mxfp4Ue8m0, 2),
                down: mk_proj(
                    "down",
                    256,
                    512,
                    MetalQuantFormatKind::Ih4Swar(Ih4Rate::Bpw30),
                    3,
                ),
            },
            Gemma4VarFfnLayerBinding {
                layer_idx: 1,
                hidden_dim: 256,
                ffn_dim: 1024,
                gate: mk_proj("gate", 1024, 256, MetalQuantFormatKind::Iq2S, 4),
                up: mk_proj("up", 1024, 256, MetalQuantFormatKind::Iq2S, 5),
                down: mk_proj(
                    "down",
                    256,
                    1024,
                    MetalQuantFormatKind::OutPair { bits_per_pair: 9 },
                    6,
                ),
            },
        ];
        validate_gemma4_variable_ffn_bindings(&layers).unwrap();

        // 3) Qwen 3.5 multi-slot continuous batch leases pin per-slot state + shared weights.
        for (id, kind) in [
            (200, MetalBufferKind::BytesNoCopyWeights),
            (201, MetalBufferKind::RecurrentOrKvSlot),
            (202, MetalBufferKind::RecurrentOrKvSlot),
            (203, MetalBufferKind::RecurrentOrKvSlot),
            (204, MetalBufferKind::RecurrentOrKvSlot),
        ] {
            guard
                .register_bytes_no_copy_buffer(
                    id,
                    0x0040_0000 + (id as usize) * 16_384,
                    16_384,
                    METAL_BYTES_NO_COPY_PAGE_ALIGN,
                    kind,
                )
                .unwrap();
        }
        let _ = guard.pin_until_shared_event(200, 12, None).unwrap();
        let _ = guard.pin_until_shared_event(201, 10, Some(0)).unwrap();
        let _ = guard.pin_until_shared_event(202, 10, Some(0)).unwrap();
        let _ = guard.pin_until_shared_event(203, 12, Some(1)).unwrap();
        let _ = guard.pin_until_shared_event(204, 12, Some(1)).unwrap();

        let max_t = validate_qwen35_multislot_leases(
            &guard,
            8,
            &[200],
            &[
                Qwen35SlotLeaseBinding {
                    slot_id: 0,
                    recurrent_state_buf_id: 201,
                    kv_cache_buf_id: 202,
                    target_event_value: 10,
                },
                Qwen35SlotLeaseBinding {
                    slot_id: 1,
                    recurrent_state_buf_id: 203,
                    kv_cache_buf_id: 204,
                    target_event_value: 12,
                },
            ],
        )
        .unwrap();
        assert_eq!(max_t, 12);
    }

    #[test]
    fn t_q50_neg() {
        let mut guard = MetalBufferLeaseGuard::new();

        // 1) Unaligned bytesNoCopy buffer (< 16384 alignment or 4 KiB address) -> IoAlignmentOrShortRead (63).
        let e_align = guard
            .register_bytes_no_copy_buffer(
                1,
                0x0010_0000,
                16_384,
                4_096,
                MetalBufferKind::BytesNoCopyWeights,
            )
            .unwrap_err();
        assert_eq!(
            e_align.quant_code(),
            Some(QuantErrorCode::IoAlignmentOrShortRead)
        );
        assert_eq!(e_align.cli_exit_code(), 63);

        let e_addr = guard
            .register_bytes_no_copy_buffer(
                2,
                0x0010_1000,
                16_384,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::StreamingExpert,
            )
            .unwrap_err();
        assert_eq!(
            e_addr.quant_code(),
            Some(QuantErrorCode::IoAlignmentOrShortRead)
        );
        assert_eq!(e_addr.cli_exit_code(), 63);

        // 2) Early eviction before MTLSharedEvent reaches target_value -> SnapshotLeaseConflict (64).
        guard
            .register_bytes_no_copy_buffer(
                10,
                0x0010_0000,
                16_384,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::StreamingExpert,
            )
            .unwrap();
        let lease = guard.pin_until_shared_event(10, 9, Some(0)).unwrap();
        guard.advance_shared_event(8).unwrap();
        let e_evict = guard.try_evict_buffer(10).unwrap_err();
        assert_eq!(
            e_evict.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(e_evict.cli_exit_code(), 64);
        let e_rel = guard.try_release_lease(&lease).unwrap_err();
        assert_eq!(
            e_rel.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );

        // 3) Gemma 4 gate/up/down FFN dimension desync -> ProjectionDesync (55).
        let bad_gemma = Gemma4VarFfnLayerBinding {
            layer_idx: 3,
            hidden_dim: 256,
            ffn_dim: 512,
            gate: Gemma4FfnProjectionBinding {
                name: "gate",
                rows: 512,
                cols: 256,
                format: MetalQuantFormatKind::Mxfp4Ue8m0,
                buffer_id: 1,
                base_addr: 0x0010_0000,
                byte_len: 16_384,
                bytes_no_copy: true,
            },
            up: Gemma4FfnProjectionBinding {
                name: "up",
                rows: 768, // mismatched!
                cols: 256,
                format: MetalQuantFormatKind::Mxfp4Ue8m0,
                buffer_id: 2,
                base_addr: 0x0011_0000,
                byte_len: 16_384,
                bytes_no_copy: true,
            },
            down: Gemma4FfnProjectionBinding {
                name: "down",
                rows: 256,
                cols: 512,
                format: MetalQuantFormatKind::Mxfp4Ue8m0,
                buffer_id: 3,
                base_addr: 0x0012_0000,
                byte_len: 16_384,
                bytes_no_copy: true,
            },
        };
        let e_desync = validate_gemma4_variable_ffn_bindings(&[bad_gemma]).unwrap_err();
        assert_eq!(
            e_desync.quant_code(),
            Some(QuantErrorCode::ProjectionDesync)
        );
        assert_eq!(e_desync.cli_exit_code(), 55);

        // 4) Qwen 3.5 duplicate slot / under-pinned shared weight -> SnapshotLeaseConflict (64).
        guard
            .register_bytes_no_copy_buffer(
                20,
                0x0020_0000,
                16_384,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::RecurrentOrKvSlot,
            )
            .unwrap();
        let _ = guard.pin_until_shared_event(20, 15, Some(0)).unwrap();
        let e_q35 = validate_qwen35_multislot_leases(
            &guard,
            4,
            &[10], // pinned only to 9, while slot needs 15!
            &[Qwen35SlotLeaseBinding {
                slot_id: 0,
                recurrent_state_buf_id: 20,
                kv_cache_buf_id: 20,
                target_event_value: 15,
            }],
        )
        .unwrap_err();
        assert_eq!(
            e_q35.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(e_q35.cli_exit_code(), 64);
    }

    #[test]
    fn t_q75_metal_pos() {
        // 1) Static zero-LUT & u16-index shader invariants.
        verify_ih4_msl_zero_lut(MSL_DS_IH4_SWAR_GEMV_SOURCE).unwrap();
        verify_pair_msl_u16_index(MSL_DS_PAIR_GEMV_SOURCE).unwrap();

        // 2) OutPair tiering: b <= 6 => Fused, b >= 7 => DeviceTile (shared-mem contention tracked).
        for b in 1..=6_u8 {
            let info = classify_metal_pair_tier(b, 16).unwrap();
            assert_eq!(info.tier, MetalPairExecutionTier::Fused);
            assert!(!info.shared_mem_contention_tracked);
            assert_eq!(info.codebook_entries, 1_usize << b);
        }
        for b in 7..=9_u8 {
            let info = classify_metal_pair_tier(b, 16).unwrap();
            assert_eq!(info.tier, MetalPairExecutionTier::DeviceTile);
            assert!(info.shared_mem_contention_tracked);
            assert_eq!(info.codebook_entries, 1_usize << b);
        }

        // 3) All 9 IH-4 rates B_4 in {2..=18} encode and dot cleanly against codec.
        let weights: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.21).cos() * 0.75).collect();
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
        for rate in Ih4Rate::ALL {
            let enc = encode_ih4_swar(&weights, rate, 32).unwrap();
            let dot = ih4_swar_dot_f32(&enc, &x).unwrap();
            assert!(dot.is_finite());
        }

        // 4) Run live Apple Silicon Metal GPU execution when `feature = "metal"` is enabled!
        #[cfg(all(target_os = "macos", feature = "metal"))]
        run_live_m5_gpu_ih4_mxfp4_and_pair_verification();
    }

    #[test]
    fn t_q75_metal_neg() {
        // Invalid IH-4 rate B_4 -> UnknownFormat (50).
        for bad_b4 in [0_u8, 1, 3, 19, 20] {
            let err = Ih4Rate::from_bits_per_4(bad_b4).unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::UnknownFormat));
            assert_eq!(err.cli_exit_code(), 50);
        }
        // Invalid OutPair bits_per_pair or b=9 truncated to u8 (8-bit index) -> CodebookInvalid (57).
        for bad_b in [0_u8, 10, 16] {
            let err = classify_metal_pair_tier(bad_b, 16).unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::CodebookInvalid));
            assert_eq!(err.cli_exit_code(), 57);
        }
        let trunc_err = classify_metal_pair_tier(9, 8).unwrap_err();
        assert_eq!(
            trunc_err.quant_code(),
            Some(QuantErrorCode::CodebookInvalid)
        );
        assert_eq!(trunc_err.cli_exit_code(), 57);
    }

    #[test]
    fn metal_ds_quant_live_gpu_ih4_swar_and_mxfp4_parity() {
        // Runs codec/contract checks under `--no-default-features` AND executes live Apple M5 Max
        // Metal GPU pipelines with MTLCommandBuffer + MTLSharedEvent when `--features metal`!
        verify_ih4_msl_zero_lut(MSL_DS_IH4_SWAR_GEMV_SOURCE).unwrap();
        verify_pair_msl_u16_index(MSL_DS_PAIR_GEMV_SOURCE).unwrap();

        let (mxfp4_packed, mxfp4_scales) =
            encode_ds_mxfp4_block(&[6.0, -6.0, 1.5, -0.5], 1, 4).unwrap();
        let decoded = decode_ds_mxfp4_block(&mxfp4_packed, &mxfp4_scales, 1, 4).unwrap();
        assert_eq!(decoded.len(), 4);

        #[cfg(all(target_os = "macos", feature = "metal"))]
        run_live_m5_gpu_ih4_mxfp4_and_pair_verification();
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn run_live_m5_gpu_ih4_mxfp4_and_pair_verification() {
        // 1) Live Apple M5 Max Metal GPU compilation & execution of `tv_ds_ih4_swar_gemv_f16_f32`
        //    across ALL 9 half-bit rates B_4 in {2, 4, 6, 8, 10, 12, 14, 16, 18} with MTLSharedEvent
        //    + MetalBufferLeaseGuard pinning + parity against tensvode_quant_codec::ih4_swar_dot_f32!
        let rows = 4_usize;
        let cols = 128_usize;
        let x_raw: Vec<f32> = (0..cols)
            .map(|i| (((i % 13) as f32) - 6.0) * 0.125)
            .collect();
        let x_f16: Vec<u16> = x_raw.iter().map(|&v| f32_to_f16(v)).collect();
        let x_f16_exact: Vec<f32> = x_f16.iter().map(|&h| f16_to_f32(h)).collect();

        let mut lease_guard = MetalBufferLeaseGuard::new();
        for rate in Ih4Rate::ALL {
            let mut row_tensors = Vec::with_capacity(rows);
            let mut ref_dots = Vec::with_capacity(rows);
            for r in 0..rows {
                let w: Vec<f32> = (0..cols)
                    .map(|c| {
                        let phase = ((r * 31 + c * 7) as f32) * 0.11;
                        phase.sin() * 0.8 + (phase * 0.5).cos() * 0.3
                    })
                    .collect();
                let enc = encode_ih4_swar(&w, rate, 32).unwrap();
                ref_dots.push(ih4_swar_dot_f32(&enc, &x_f16_exact).unwrap());
                row_tensors.push(enc);
            }

            let receipt =
                dispatch_metal_ih4_swar_gemv_live(&row_tensors, &x_f16, Some(&mut lease_guard))
                    .unwrap();
            assert_eq!(receipt.kernel_entry, "tv_ds_ih4_swar_gemv_f16_f32");
            assert!(receipt.command_buffer_id > 0);
            assert!(receipt.completed_event_value >= receipt.target_event_value);
            assert!(receipt.completed_event_value > 0);
            assert_eq!(receipt.output.len(), rows);
            assert_eq!(lease_guard.active_lease_count(), 0);
            for (r, (&got, &expected)) in receipt.output.iter().zip(ref_dots.iter()).enumerate() {
                let err = (got - expected).abs();
                assert!(
                    err <= 1e-4,
                    "live Metal GPU IH-4 rate={rate:?} row={r} mismatch: got={got} expected={expected} err={err}"
                );
            }
        }

        // 2) Live Apple M5 Max Metal GPU compilation & execution of `tv_mxfp4_ue8m0_gemv`
        //    with parity against tensvode_quant_codec::decode_ds_mxfp4_block (including DS.10 0xD5/128)!
        let mx_rows = 4_usize;
        let mx_cols = 64_usize;
        let w_f32: Vec<f32> = (0..mx_rows * mx_cols)
            .map(|idx| (((idx * 19 + 3) % 23) as f32 - 11.0) * 0.25)
            .collect();
        let (mut mx_packed, mut mx_scales) =
            encode_ds_mxfp4_block(&w_f32, mx_rows, mx_cols).unwrap();
        // Inject DS.10 canonical check byte 0xD5 with UE8M0=128 -> (6.0, -6.0) in row 0, cols 0..2.
        mx_packed[0] = 0xD5;
        mx_scales[0] = 128;

        let mx_decoded = decode_ds_mxfp4_block(&mx_packed, &mx_scales, mx_rows, mx_cols).unwrap();
        assert_eq!(mx_decoded[0], 6.0);
        assert_eq!(mx_decoded[1], -6.0);
        let x_mx: Vec<f32> = (0..mx_cols)
            .map(|c| (((c * 5 + 1) % 11) as f32 - 5.0) * 0.3)
            .collect();
        let mut mx_ref = vec![0.0_f32; mx_rows];
        for r in 0..mx_rows {
            let mut acc = 0.0_f32;
            for c in 0..mx_cols {
                acc += mx_decoded[r * mx_cols + c] * x_mx[c];
            }
            mx_ref[r] = acc;
        }
        let mx_rcpt =
            dispatch_metal_mxfp4_ue8m0_gemv_live(&mx_packed, &mx_scales, &x_mx, mx_rows, mx_cols)
                .unwrap();
        assert_eq!(mx_rcpt.kernel_entry, "tv_mxfp4_ue8m0_gemv");
        assert!(mx_rcpt.command_buffer_id > 0);
        assert!(mx_rcpt.completed_event_value > 0);
        assert_eq!(mx_rcpt.output.len(), mx_rows);
        for (r, (&got, &expected)) in mx_rcpt.output.iter().zip(mx_ref.iter()).enumerate() {
            let err = (got - expected).abs();
            assert!(
                err <= 1e-4,
                "live Metal GPU MXFP4 row={r} mismatch: got={got} expected={expected} err={err}"
            );
        }

        // 3) Live Apple M5 Max Metal GPU execution of `tv_ds_pair_gemv_f16_f32` at b=9 (512 centroids)
        //    proving indices > 255 (e.g. 300, 511) are NEVER truncated to u8!
        let p_rows = 3_usize; // odd row count exercises trailing-row mask too
        let p_cols = 16_usize;
        let b = 9_u8;
        let codebook: Vec<[u16; 2]> = (0..512_usize)
            .map(|i| {
                let c0 = ((i as f32) - 256.0) * 0.01;
                let c1 = (255.0 - (i as f32)) * 0.01;
                [f32_to_f16(c0), f32_to_f16(c1)]
            })
            .collect();
        let indices_u32: Vec<u32> = (0..(p_rows.div_ceil(2) * p_cols))
            .map(|i| match i % 4 {
                0 => 511,
                1 => 300,
                2 => 256,
                _ => 42,
            })
            .collect();
        let packed_idx = bits_pack_lsb0(&indices_u32, b).unwrap();
        let row_scales = [f32_to_f16(1.5), f32_to_f16(0.75), f32_to_f16(2.0)];
        let x_pair_f16: Vec<u16> = (0..p_cols)
            .map(|c| f32_to_f16(((c as f32) - 7.5) * 0.25))
            .collect();
        let pair_rcpt = dispatch_metal_pair_gemv_live(
            &packed_idx,
            &codebook,
            &row_scales,
            &x_pair_f16,
            p_rows,
            p_cols,
            b,
        )
        .unwrap();
        assert_eq!(pair_rcpt.kernel_entry, "tv_ds_pair_gemv_f16_f32");
        assert!(pair_rcpt.completed_event_value > 0);
        for p in 0..p_rows.div_ceil(2) {
            let r0 = p * 2;
            let r1 = r0 + 1;
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            for k in 0..p_cols {
                let idx = indices_u32[p * p_cols + k] as usize;
                let xv = f16_to_f32(x_pair_f16[k]);
                s0 += f16_to_f32(codebook[idx][0]) * xv;
                s1 += f16_to_f32(codebook[idx][1]) * xv;
            }
            let exp0 = s0 * f16_to_f32(row_scales[r0]);
            assert!((pair_rcpt.output[r0] - exp0).abs() <= 1e-3);
            if r1 < p_rows {
                let exp1 = s1 * f16_to_f32(row_scales[r1]);
                assert!((pair_rcpt.output[r1] - exp1).abs() <= 1e-3);
            }
        }
    }
}
