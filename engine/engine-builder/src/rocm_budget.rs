//! Dual device + host checked memory budget planner for AMD ROCm / HIP execution of
//! `Inkling-2` TVQPACK v5 packages (`D09`, `D16`, `D17`).
//!
//! Accounts separately and without silent overflow (`checked_add` / `checked_mul`) across:
//! 1. `weights_vram_bytes` (`Resident` full slabs + BF16 dense projections vs `Streamed` shared
//!    embeddings/LM-head + 2-layer double-buffered DMA staging ring vs `UMA` physical pages),
//! 2. `global_kv_bytes` (`8` effective global slots across 3 passes for physical layers `5,11,17,23`),
//! 3. `swa_kv_bytes` (`40` effective SWA ring slots capped at `sliding_window_size = 1024` +
//!    causal short-convolution history buffers),
//! 4. `workspace_and_jit_bytes` (temporary GEMM/MoE/attention scratch + HIPRTC module buffer),
//! 5. `driver_reserve_bytes`,
//! 6. `host_rss_and_pinned_bytes` (host working set + `hipHostMalloc` pinned DMA staging buffers),
//! 7. `hotswap_dual_gen_vram_bytes` (`2x` model weights + active KV during atomic hot-swap staging).
//!
//! Bridges directly into [`tensvode_quant_lowering::MemoryTimelineLedger`] so discrete GPUs
//! (`MI300X` 192 GiB, `Radeon AI PRO R9700` 32 GiB, `RX 9070 XT` 16 GiB) and unified-memory APUs
//! (`Ryzen AI Max+ 395 / Strix Halo` `gfx1151`) obey identical phase-peak feasibility invariants,
//! never double-count verified zero-copy UMA slabs, and never add `system_ram + gpu_vram`.

use serde::{Deserialize, Serialize};
use tensvode_backend_core::DeviceExecutionMode;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_lowering::{
    ExecutionPhase, MemoryAllocation, MemoryDomainCeiling, MemoryDomainId, MemoryTimelineLedger,
};

use crate::inkling2_group_quant::{INKLING2_QUANT_GROUP_SIZE, Inkling2ExpertQuantFormat};
use crate::inkling2_native_bridge::{Inkling2TopologySpec, Inkling2WorkingWeights};

/// Bytes in 1 MiB (`1,048,576`).
pub const ROCM_MIB: u64 = 1024 * 1024;
/// Bytes in 1 GiB (`1,073,741,824`).
pub const ROCM_GIB: u64 = 1024 * 1024 * 1024;

/// Default temporary GEMM/MoE/GQA workspace + HIPRTC code-object scratch (`256 MiB`).
pub const DEFAULT_ROCM_WORKSPACE_AND_JIT_BYTES: u64 = 256 * ROCM_MIB;
/// Default discrete-GPU HIP runtime / page-table safety reserve (`512 MiB`).
pub const DEFAULT_ROCM_DISCRETE_DRIVER_RESERVE_BYTES: u64 = 512 * ROCM_MIB;
/// Default unified-memory APU OS + Zen 5 CPU working-set safety reserve (`8 GiB`).
pub const DEFAULT_STRIX_HALO_OS_CPU_RESERVE_BYTES: u64 = 8 * ROCM_GIB;
/// Default host OS/process reserve on discrete-GPU servers (`4 GiB`).
pub const DEFAULT_HOST_SYSTEM_RESERVE_BYTES: u64 = 4 * ROCM_GIB;

fn checked_add(lhs: u64, rhs: u64, ctx: &'static str) -> CoreResult<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| CoreError::quant(QuantErrorCode::BlockGeometry, "rocm_budget", ctx))
}

fn checked_mul(lhs: u64, rhs: u64, ctx: &'static str) -> CoreResult<u64> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| CoreError::quant(QuantErrorCode::BlockGeometry, "rocm_budget", ctx))
}

/// Hardware memory topology profile for an AMD ROCm discrete GPU or unified-memory APU (`D09`/`D16`/`D17`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmHardwareBudgetProfile {
    pub sku_label: String,
    pub arch_tag: String,
    pub device_ordinal: u16,
    pub wavefront_width: u32,
    pub is_unified_memory_apu: bool,
    /// Total device VRAM (discrete GPU) or GPU/GTT allocatable ceiling (UMA APU).
    pub device_total_vram_bytes: u64,
    /// Measured free device VRAM (`hipMemGetInfo`), or `None` when unmeasured in static planning.
    pub measured_device_free_bytes: Option<u64>,
    /// Total host physical RAM (for UMA APUs, this is the ONE shared physical LPDDR5X pool).
    pub host_total_ram_bytes: u64,
    /// Measured available host RAM, or `None` when unmeasured in static planning.
    pub measured_host_avail_bytes: Option<u64>,
    /// For UMA APUs (`gfx1151`), maximum GPU/GTT-addressable aperture bytes within `host_total_ram_bytes`.
    pub uma_gpu_allocatable_ceiling_bytes: Option<u64>,
    /// HIP driver / KFD / page-table reserve on the accelerator domain.
    pub driver_reserve_bytes: u64,
    /// Host OS / CPU reserve on the host or unified physical RAM domain.
    pub host_os_reserve_bytes: u64,
}

impl RocmHardwareBudgetProfile {
    /// AMD Instinct MI300X (`gfx942`, Wave64, `192 GiB` HBM3 + `512 GiB` host RAM).
    #[must_use]
    pub fn mi300x_192gib(
        device_ordinal: u16,
        measured_device_free_bytes: Option<u64>,
        measured_host_avail_bytes: Option<u64>,
    ) -> Self {
        Self {
            sku_label: "AMD Instinct MI300X (192 GiB HBM3)".to_string(),
            arch_tag: "gfx942".to_string(),
            device_ordinal,
            wavefront_width: 64,
            is_unified_memory_apu: false,
            device_total_vram_bytes: 192 * ROCM_GIB,
            measured_device_free_bytes,
            host_total_ram_bytes: 512 * ROCM_GIB,
            measured_host_avail_bytes,
            uma_gpu_allocatable_ceiling_bytes: None,
            driver_reserve_bytes: DEFAULT_ROCM_DISCRETE_DRIVER_RESERVE_BYTES,
            host_os_reserve_bytes: DEFAULT_HOST_SYSTEM_RESERVE_BYTES,
        }
    }

    /// AMD Radeon AI PRO R9700 (`gfx1201`, Wave32, `32 GiB` GDDR6 + `128 GiB` host RAM).
    #[must_use]
    pub fn radeon_pro_r9700_32gib(
        device_ordinal: u16,
        measured_device_free_bytes: Option<u64>,
        measured_host_avail_bytes: Option<u64>,
    ) -> Self {
        Self {
            sku_label: "AMD Radeon AI PRO R9700 (32 GiB)".to_string(),
            arch_tag: "gfx1201".to_string(),
            device_ordinal,
            wavefront_width: 32,
            is_unified_memory_apu: false,
            device_total_vram_bytes: 32 * ROCM_GIB,
            measured_device_free_bytes,
            host_total_ram_bytes: 128 * ROCM_GIB,
            measured_host_avail_bytes,
            uma_gpu_allocatable_ceiling_bytes: None,
            driver_reserve_bytes: DEFAULT_ROCM_DISCRETE_DRIVER_RESERVE_BYTES,
            host_os_reserve_bytes: DEFAULT_HOST_SYSTEM_RESERVE_BYTES,
        }
    }

    /// AMD Radeon RX 9070 XT (`gfx1201`, Wave32, `16 GiB` GDDR6 + `64 GiB` host RAM).
    #[must_use]
    pub fn rx_9070_xt_16gib(
        device_ordinal: u16,
        measured_device_free_bytes: Option<u64>,
        measured_host_avail_bytes: Option<u64>,
    ) -> Self {
        Self {
            sku_label: "AMD Radeon RX 9070 XT (16 GiB)".to_string(),
            arch_tag: "gfx1201".to_string(),
            device_ordinal,
            wavefront_width: 32,
            is_unified_memory_apu: false,
            device_total_vram_bytes: 16 * ROCM_GIB,
            measured_device_free_bytes,
            host_total_ram_bytes: 64 * ROCM_GIB,
            measured_host_avail_bytes,
            uma_gpu_allocatable_ceiling_bytes: None,
            driver_reserve_bytes: DEFAULT_ROCM_DISCRETE_DRIVER_RESERVE_BYTES,
            host_os_reserve_bytes: DEFAULT_HOST_SYSTEM_RESERVE_BYTES,
        }
    }

    /// AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151` Strix Halo UMA).
    ///
    /// Models ONE unified physical RAM pool (`unified_physical_ram_bytes`) plus an independent
    /// GPU/GTT allocatable aperture cap (`gpu_gtt_allocatable_bytes`), NEVER adding the two pools.
    #[must_use]
    pub fn strix_halo_uma(
        device_ordinal: u16,
        unified_physical_ram_bytes: u64,
        gpu_gtt_allocatable_bytes: u64,
        measured_unified_avail_bytes: Option<u64>,
        measured_gpu_free_bytes: Option<u64>,
    ) -> Self {
        let clamped_gtt = gpu_gtt_allocatable_bytes.min(unified_physical_ram_bytes);
        Self {
            sku_label: "AMD Ryzen AI Max+ 395 / Radeon 8060S (Strix Halo UMA)".to_string(),
            arch_tag: "gfx1151".to_string(),
            device_ordinal,
            wavefront_width: 32,
            is_unified_memory_apu: true,
            device_total_vram_bytes: clamped_gtt,
            measured_device_free_bytes: measured_gpu_free_bytes,
            host_total_ram_bytes: unified_physical_ram_bytes,
            measured_host_avail_bytes: measured_unified_avail_bytes,
            uma_gpu_allocatable_ceiling_bytes: Some(clamped_gtt),
            driver_reserve_bytes: DEFAULT_ROCM_DISCRETE_DRIVER_RESERVE_BYTES,
            host_os_reserve_bytes: DEFAULT_STRIX_HALO_OS_CPU_RESERVE_BYTES,
        }
    }
}

/// Exact weight byte breakdown derived from an `Inkling-2` TVQPACK v5 package or working weights.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmWeightFootprintSpec {
    /// Total packed MoE expert code + FP16 group-scale bytes across all physical layers.
    pub total_expert_slab_bytes: u64,
    /// Maximum single-physical-layer expert + dense projection bytes (used for 2-layer DMA ring).
    pub max_single_layer_bytes: u64,
    /// Always-resident non-layer GPU bytes (`embed_tokens` + `lm_head` + `final_norm` + loop controllers).
    pub shared_global_vram_bytes: u64,
    /// Sum of per-layer dense attention/router/conv/norm/bias bytes across all physical layers on device.
    pub all_layers_dense_vram_bytes: u64,
    /// Host RAM working-set bytes required to hold compact packed slabs + metadata on host.
    pub host_package_working_set_bytes: u64,
    /// Physical layer count.
    pub physical_layers: usize,
}

impl RocmWeightFootprintSpec {
    /// Computes exact byte footprint from [`Inkling2TopologySpec`] and an [`Inkling2ExpertQuantFormat`],
    /// optionally anchored to observed `actual_payload_bytes`, `actual_packed_bytes`, and
    /// `actual_scale_bytes` from a verified TVQPACK v5 package header/manifest BEFORE full upload.
    pub fn from_topology_and_slabs(
        spec: &Inkling2TopologySpec,
        default_format: Inkling2ExpertQuantFormat,
        observed_expert_packed_and_scale_bytes: Option<u64>,
        observed_payload_bytes: Option<u64>,
        dense_device_elem_bytes: u64,
    ) -> CoreResult<Self> {
        spec.validate()?;
        let dense_b = dense_device_elem_bytes.clamp(2, 4);
        let h = spec.hidden_size as u64;
        let q_dim = spec.q_dim() as u64;
        let kv_dim = spec.kv_dim() as u64;
        let n_layers = spec.num_hidden_layers as u64;
        let n_exp = spec.n_routed_experts as u64;
        let inter = spec.intermediate_size as u64;
        let vocab = spec.vocab_size as u64;
        let n_heads = spec.num_attention_heads as u64;
        let n_kv = spec.num_key_value_heads as u64;
        let n_conv = spec.sconv_kernel_size.max(1) as u64;
        let d_rel = 4_u64;

        // Per-layer MoE expert scalars: n_exp * (2*inter*h + h*inter) = n_exp * 3 * inter * h.
        let w13_elems = checked_mul(checked_mul(2, inter, "2*inter")?, h, "w13_elems")?;
        let w2_elems = checked_mul(h, inter, "w2_elems")?;
        let w13_packed_one = default_format.packed_bytes_for_elems(w13_elems as usize) as u64;
        let w2_packed_one = default_format.packed_bytes_for_elems(w2_elems as usize) as u64;
        let w13_scales_one = checked_mul(
            w13_elems.div_ceil(INKLING2_QUANT_GROUP_SIZE as u64),
            2,
            "w13_scales_one",
        )?;
        let w2_scales_one = checked_mul(
            w2_elems.div_ceil(INKLING2_QUANT_GROUP_SIZE as u64),
            2,
            "w2_scales_one",
        )?;
        let one_layer_expert_bytes = checked_mul(
            n_exp,
            checked_add(
                checked_add(w13_packed_one, w13_scales_one, "w13_total_one")?,
                checked_add(w2_packed_one, w2_scales_one, "w2_total_one")?,
                "exp_total_one",
            )?,
            "one_layer_expert_bytes",
        )?;
        let computed_total_expert =
            checked_mul(n_layers, one_layer_expert_bytes, "total_expert_slab_bytes")?;
        let total_expert_slab_bytes =
            observed_expert_packed_and_scale_bytes.unwrap_or(computed_total_expert);
        let per_layer_expert = if n_layers > 0 {
            total_expert_slab_bytes
                .div_ceil(n_layers)
                .max(one_layer_expert_bytes)
        } else {
            one_layer_expert_bytes
        };

        // Shared global weights: embed_tokens + lm_head (BF16/FP32 on device) + norms/loop controllers.
        let vocab_h = checked_mul(vocab, h, "vocab*h")?;
        let embed_dev = checked_mul(vocab_h, dense_b, "embed_dev")?;
        let lm_head_dev = checked_mul(vocab_h, dense_b, "lm_head_dev")?;
        let core_layers = spec.loop_end.saturating_sub(spec.loop_start) as u64;
        let rank = spec.gate_rank.max(1) as u64;
        // 4 controllers per core layer: down [rank, 2h] + gain [h, rank] + forget [h, rank] = 4*rank*h.
        let ctrl_elems_per_core = checked_mul(4, checked_mul(4 * rank, h, "4*rank*h")?, "ctrls")?;
        let loop_dev = checked_mul(
            core_layers,
            checked_add(
                checked_mul(ctrl_elems_per_core, dense_b, "ctrl_dev")?,
                checked_mul(4 * h, 4, "msg_query_f32")?,
                "core_loop_bytes",
            )?,
            "loop_dev",
        )?;
        let global_norms_f32 = checked_mul(3 * h, 4, "global_norms")?;
        let shared_global_vram_bytes = checked_add(
            checked_add(embed_dev, lm_head_dev, "embed+lm")?,
            checked_add(loop_dev, global_norms_f32, "loop+norms")?,
            "shared_global_vram_bytes",
        )?;

        // Per-layer dense weights: wq [q,h], wk [kv,h], wv [kv,h], wo [h,q], gate [q,h],
        // sink [n_heads,h], rel [n_heads*d_rel,h], router [n_exp,h], global k/v_conv_proj, plus FP32 norms/convs.
        let dense_proj_elems = checked_add(
            checked_mul(
                3 * q_dim + 2 * kv_dim + n_heads * (1 + d_rel) + n_exp,
                h,
                "proj_elems",
            )?,
            checked_mul(2 * n_kv * n_conv, h, "conv_proj_elems")?,
            "layer_dense_proj_elems",
        )?;
        let one_layer_dense_bytes = checked_add(
            checked_mul(dense_proj_elems, dense_b, "one_layer_dense_bf16")?,
            checked_mul(
                8 * h + 2 * kv_dim * n_conv + 2 * h * n_conv + q_dim + n_exp + 256,
                4,
                "one_layer_1d_f32",
            )?,
            "one_layer_dense_bytes",
        )?;
        let all_layers_dense_vram_bytes =
            checked_mul(n_layers, one_layer_dense_bytes, "all_layers_dense")?;
        let max_single_layer_bytes = checked_add(
            per_layer_expert,
            one_layer_dense_bytes,
            "max_single_layer_bytes",
        )?;

        // Host working set holds packed slabs + FP32 dense/embed/lm_head (~payload size).
        let computed_host_ws = checked_add(
            total_expert_slab_bytes,
            checked_add(
                checked_mul(2 * vocab_h, 4, "host_embed_lm_f32")?,
                checked_mul(all_layers_dense_vram_bytes, 2, "host_dense_f32_approx")?,
                "host_non_expert",
            )?,
            "computed_host_ws",
        )?;
        let host_package_working_set_bytes = observed_payload_bytes
            .unwrap_or(computed_host_ws)
            .max(total_expert_slab_bytes);

        Ok(Self {
            total_expert_slab_bytes,
            max_single_layer_bytes,
            shared_global_vram_bytes,
            all_layers_dense_vram_bytes,
            host_package_working_set_bytes,
            physical_layers: spec.num_hidden_layers,
        })
    }

    /// Computes exact byte footprint directly from loaded [`Inkling2WorkingWeights`].
    pub fn from_working_weights(
        weights: &Inkling2WorkingWeights,
        dense_device_elem_bytes: u64,
    ) -> CoreResult<Self> {
        let mut expert_bytes = 0_u64;
        let mut fmt = Inkling2ExpertQuantFormat::Group32Q4;
        for l in &weights.layers {
            if let Some(ref s13) = l.packed_w13 {
                fmt = s13.format;
                let s13_b = checked_add(
                    s13.packed_bytes().len() as u64,
                    (s13.scales_u16().len() as u64) * 2,
                    "s13_bytes",
                )?;
                expert_bytes = checked_add(expert_bytes, s13_b, "expert_bytes_w13")?;
            }
            if let Some(ref s2) = l.packed_w2 {
                let s2_b = checked_add(
                    s2.packed_bytes().len() as u64,
                    (s2.scales_u16().len() as u64) * 2,
                    "s2_bytes",
                )?;
                expert_bytes = checked_add(expert_bytes, s2_b, "expert_bytes_w2")?;
            }
        }
        Self::from_topology_and_slabs(
            &weights.spec,
            fmt,
            (expert_bytes > 0).then_some(expert_bytes),
            None,
            dense_device_elem_bytes,
        )
    }
}

mod serde_device_exec_mode {
    use serde::{Deserialize, Deserializer, Serializer};
    use tensvode_backend_core::DeviceExecutionMode;

    pub(super) fn serialize<S: Serializer>(
        mode: &DeviceExecutionMode,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(mode.as_str())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<DeviceExecutionMode, D::Error> {
        let raw = String::deserialize(deserializer)?;
        DeviceExecutionMode::parse_strict(&raw).map_err(serde::de::Error::custom)
    }
}

/// Complete input contract for [`evaluate_rocm_inkling2_budget`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RocmExecutionBudgetInput {
    pub hardware: RocmHardwareBudgetProfile,
    pub topology: Inkling2TopologySpec,
    /// Optional explicit per-layer `is_swa` flags (`len == num_hidden_layers`). Defaults to
    /// `(layer_idx + 1) % attn_res_block_size != 0` (`[5, 11, 17, 23]` global for 24L Mini).
    pub layer_is_swa: Option<Vec<bool>>,
    pub weights: RocmWeightFootprintSpec,
    #[serde(with = "serde_device_exec_mode")]
    pub execution_mode: DeviceExecutionMode,
    /// Active sequence token budget (`4_096`, `32_768`, `131_072`, `524_288`, `1_048_576`, ...).
    pub max_context_tokens: u64,
    /// Concurrent active sequence batch (`1` for single-slot inference).
    pub concurrent_sequences: u64,
    /// Bytes per KV cache element on device (`4` for FP32, `2` for BF16/FP16).
    pub kv_elem_bytes: u64,
    /// Temporary GEMM/MoE/attention scratch + HIPRTC module buffer bytes.
    pub workspace_and_jit_bytes: u64,
    /// Additional resident L1 prefix-cache budget on device/host (`0` when disabled).
    pub prefix_cache_reserve_bytes: u64,
    /// Number of double-buffered GPU layer slots in `DeviceExecutionMode::Streamed` (`>= 2`).
    pub streamed_staging_layers: u64,
    /// On UMA APUs (`gfx1151`), `true` only when `hipHostMallocMapped` -> `hipHostGetDevicePointer`
    /// zero-copy mapping is verified; `false` charges both host and GPU copies during `ColdLoad`.
    pub uma_zero_copy_mapped: bool,
    /// When `true`, requires `HotSwapDualResidentPeak` (`2x` model weights + active KV) to fit.
    pub require_hotswap_dual_resident: bool,
    /// When `true` (strict live-hardware admission), fails closed if `measured_device_free_bytes`
    /// or `measured_host_avail_bytes` is `None`.
    pub require_measured_free_memory: bool,
}

/// Exact checked memory breakdown and feasibility verdict returned by [`evaluate_rocm_inkling2_budget`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmMemoryBudgetBreakdown {
    pub execution_mode_label: &'static str,
    pub is_unified_memory_apu: bool,
    pub uma_zero_copy_mapped: bool,
    pub effective_global_slots: u64,
    pub effective_swa_slots: u64,
    pub weights_vram_bytes: u64,
    pub streamed_ring_vram_bytes: u64,
    pub global_kv_bytes: u64,
    pub swa_ring_only_bytes: u64,
    pub short_conv_state_bytes: u64,
    pub swa_kv_bytes: u64,
    /// `global_kv_bytes + swa_ring_only_bytes` (matches `observed-v5.json` exact logical KV table).
    pub logical_kv_excluding_overheads_bytes: u64,
    pub workspace_and_jit_bytes: u64,
    pub prefix_cache_reserve_bytes: u64,
    pub driver_reserve_bytes: u64,
    pub host_rss_and_pinned_bytes: u64,
    pub single_gen_steady_vram_required_bytes: u64,
    pub cold_load_peak_bytes: u64,
    pub hotswap_dual_gen_vram_bytes: u64,
    pub effective_device_ceiling_bytes: u64,
    pub effective_host_ceiling_bytes: u64,
    pub deduplicated_uma_bytes: u64,
    pub single_gen_admitted: bool,
    pub hotswap_dual_gen_admitted: bool,
    pub admitted: bool,
    pub max_deficit_bytes: u64,
    pub rejection_reason: Option<String>,
}

/// Computes effective `(global_slots, swa_slots)` across all `num_passes` loop iterations.
pub fn count_effective_kv_slots(
    spec: &Inkling2TopologySpec,
    layer_is_swa: Option<&[bool]>,
) -> CoreResult<(u64, u64)> {
    spec.validate()?;
    let n_phys = spec.num_hidden_layers;
    if let Some(flags) = layer_is_swa
        && flags.len() != n_phys
    {
        return Err(CoreError::InvalidLayout(
            "layer_is_swa length does not match Inkling2TopologySpec::num_hidden_layers",
        ));
    }
    let block = spec.attn_res_block_size.max(1);
    let is_layer_swa = |ip: usize| -> bool {
        layer_is_swa
            .and_then(|f| f.get(ip).copied())
            .unwrap_or((ip + 1) % block != 0)
    };
    let schedule = spec.execution_schedule(spec.num_passes.max(1));
    let mut swa = 0_u64;
    let mut global = 0_u64;
    for (ip, _) in schedule {
        if is_layer_swa(ip) {
            swa += 1;
        } else {
            global += 1;
        }
    }
    Ok((global, swa))
}

/// Evaluates the checked dual device + host memory budget (`D09`) via [`MemoryTimelineLedger`].
pub fn evaluate_rocm_inkling2_budget(
    input: &RocmExecutionBudgetInput,
) -> CoreResult<RocmMemoryBudgetBreakdown> {
    input.topology.validate()?;
    if input.concurrent_sequences == 0 || input.max_context_tokens == 0 {
        return Err(CoreError::Config(
            "concurrent_sequences and max_context_tokens must be >= 1",
        ));
    }
    if !matches!(input.kv_elem_bytes, 2 | 4) {
        return Err(CoreError::Config(
            "ROCm KV cache element byte width must be 2 (BF16/FP16) or 4 (FP32)",
        ));
    }
    if input.require_measured_free_memory
        && (input.hardware.measured_device_free_bytes.is_none()
            || input.hardware.measured_host_avail_bytes.is_none())
    {
        return Err(CoreError::quant(
            QuantErrorCode::BudgetInfeasible,
            "evaluate_rocm_inkling2_budget",
            "strict hardware admission requires measured device free bytes and host available RAM",
        ));
    }

    let (effective_global_slots, effective_swa_slots) =
        count_effective_kv_slots(&input.topology, input.layer_is_swa.as_deref())?;

    // 1. Exact KV + short-conv accounting.
    let kv_dim = input.topology.kv_dim() as u64;
    let bytes_per_slot_tok = checked_mul(
        input.concurrent_sequences,
        checked_mul(
            2,
            checked_mul(kv_dim, input.kv_elem_bytes, "kv_dim*elem")?,
            "2*kv_dim*elem",
        )?,
        "B*2*kv_dim*elem",
    )?;
    let global_kv_bytes = checked_mul(
        effective_global_slots,
        checked_mul(input.max_context_tokens, bytes_per_slot_tok, "T*slot_tok")?,
        "global_kv_bytes",
    )?;
    let swa_win = input
        .max_context_tokens
        .min(input.topology.sliding_window_size.max(1) as u64);
    let swa_ring_only_bytes = checked_mul(
        effective_swa_slots,
        checked_mul(swa_win, bytes_per_slot_tok, "swa_win*slot_tok")?,
        "swa_ring_only_bytes",
    )?;
    let logical_kv_excluding_overheads_bytes = checked_add(
        global_kv_bytes,
        swa_ring_only_bytes,
        "logical_kv_excluding_overheads_bytes",
    )?;

    let hist_taps = input.topology.sconv_kernel_size.max(1).saturating_sub(1) as u64;
    let h = input.topology.hidden_size as u64;
    let conv_elems_per_slot = checked_mul(2 * kv_dim + 2 * h, hist_taps, "conv_elems_per_slot")?;
    let total_slots = checked_add(effective_global_slots, effective_swa_slots, "total_slots")?;
    let short_conv_state_bytes = checked_mul(
        input.concurrent_sequences,
        checked_mul(
            total_slots,
            checked_mul(conv_elems_per_slot, 4, "conv_f32_bytes")?,
            "slots*conv_bytes",
        )?,
        "short_conv_state_bytes",
    )?;
    let swa_kv_bytes = checked_add(
        swa_ring_only_bytes,
        short_conv_state_bytes,
        "swa_kv_plus_conv_bytes",
    )?;
    let total_kv_bytes = checked_add(global_kv_bytes, swa_kv_bytes, "total_kv_bytes")?;

    // 2. Weights & host pinned/RSS bytes by execution mode (`Resident` vs `Streamed` vs `Hybrid`).
    let full_device_weights = checked_add(
        input.weights.shared_global_vram_bytes,
        checked_add(
            input.weights.total_expert_slab_bytes,
            input.weights.all_layers_dense_vram_bytes,
            "slabs+dense",
        )?,
        "full_device_weights",
    )?;

    let staging_slots = input.streamed_staging_layers.max(2);
    let streamed_ring_vram_bytes = match input.execution_mode {
        DeviceExecutionMode::Streamed => checked_mul(
            staging_slots,
            input.weights.max_single_layer_bytes,
            "streamed_ring_vram_bytes",
        )?,
        DeviceExecutionMode::Resident | DeviceExecutionMode::Hybrid => 0,
    };

    let weights_vram_bytes = match input.execution_mode {
        DeviceExecutionMode::Resident | DeviceExecutionMode::Hybrid => full_device_weights,
        DeviceExecutionMode::Streamed => checked_add(
            input.weights.shared_global_vram_bytes,
            streamed_ring_vram_bytes,
            "streamed_weights_vram_bytes",
        )?,
    };

    let pinned_staging_host_bytes = match input.execution_mode {
        DeviceExecutionMode::Streamed => checked_add(
            input.weights.host_package_working_set_bytes,
            streamed_ring_vram_bytes,
            "streamed_host_pinned_slabs_plus_ring",
        )?,
        DeviceExecutionMode::Resident => {
            // During ColdLoad, host holds one layer/chunk buffer (~max_single_layer_bytes) if
            // promoted/dropped after upload, or host working set when retained.
            checked_add(
                input.weights.max_single_layer_bytes,
                256 * ROCM_MIB,
                "resident_host_working_set",
            )?
        }
        DeviceExecutionMode::Hybrid => input.weights.host_package_working_set_bytes,
    };
    let host_rss_and_pinned_bytes = checked_add(
        pinned_staging_host_bytes,
        input.prefix_cache_reserve_bytes,
        "host_rss_and_pinned_bytes",
    )?;

    // 3. Build MemoryTimelineLedger across discrete (`rocm{N}` + `host_rss`) or unified (`uma0`).
    let steady_phases = vec![
        ExecutionPhase::ColdLoad,
        ExecutionPhase::PrefillPeak,
        ExecutionPhase::MultiSlotDecodePeak,
        ExecutionPhase::HotSwapDualResidentPeak,
    ];
    let active_kv_phases = vec![
        ExecutionPhase::PrefillPeak,
        ExecutionPhase::MultiSlotDecodePeak,
        ExecutionPhase::HotSwapDualResidentPeak,
    ];

    let effective_device_ceiling_bytes = input
        .hardware
        .measured_device_free_bytes
        .unwrap_or(input.hardware.device_total_vram_bytes)
        .min(input.hardware.device_total_vram_bytes);
    let effective_host_ceiling_bytes = input
        .hardware
        .measured_host_avail_bytes
        .unwrap_or(input.hardware.host_total_ram_bytes)
        .min(input.hardware.host_total_ram_bytes);

    let mut ledger = MemoryTimelineLedger::new();
    let ceilings: Vec<MemoryDomainCeiling>;

    if input.hardware.is_unified_memory_apu {
        // Strix Halo (`gfx1151`): ONE unified physical pool (`uma0`).
        // NEVER add `host_total_ram_bytes + device_total_vram_bytes`!
        let uma_dom = MemoryDomainId::uma0();
        let unified_reserve = checked_add(
            input.hardware.host_os_reserve_bytes,
            input.hardware.driver_reserve_bytes,
            "uma_combined_reserve",
        )?;
        ceilings = vec![MemoryDomainCeiling {
            domain: uma_dom.clone(),
            ceiling_bytes: effective_host_ceiling_bytes,
            reserve_bytes: unified_reserve,
        }];

        let phys_tag = input
            .uma_zero_copy_mapped
            .then(|| "uma_ink2_v5_weights".to_string());
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "gpu_weights_view".to_string(),
            domain: uma_dom.clone(),
            bytes: weights_vram_bytes,
            phases: steady_phases.clone(),
            shared_uma_physical_id: phys_tag.clone(),
            role: "weights".to_string(),
        })?;
        // Host package view: if zero-copy mapped, shares physical pages (`deduplicated_bytes`);
        // if explicit H2D copy (`!uma_zero_copy_mapped`), occupies distinct physical pages during ColdLoad
        // (and steady state if Hybrid/Streamed retains host slabs).
        let host_view_phases = if input.uma_zero_copy_mapped
            || matches!(
                input.execution_mode,
                DeviceExecutionMode::Streamed | DeviceExecutionMode::Hybrid
            ) {
            steady_phases.clone()
        } else {
            vec![ExecutionPhase::ColdLoad]
        };
        let host_view_bytes = if input.uma_zero_copy_mapped {
            weights_vram_bytes
        } else {
            input.weights.host_package_working_set_bytes
        };
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "host_weights_view".to_string(),
            domain: uma_dom.clone(),
            bytes: host_view_bytes,
            phases: host_view_phases,
            shared_uma_physical_id: phys_tag,
            role: "host_weights".to_string(),
        })?;
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "kv_and_short_conv".to_string(),
            domain: uma_dom.clone(),
            bytes: total_kv_bytes,
            phases: active_kv_phases.clone(),
            shared_uma_physical_id: None,
            role: "kv_cache".to_string(),
        })?;
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "workspace_and_hiprtc".to_string(),
            domain: uma_dom.clone(),
            bytes: checked_add(
                input.workspace_and_jit_bytes,
                input.prefix_cache_reserve_bytes,
                "uma_ws_plus_prefix",
            )?,
            phases: steady_phases,
            shared_uma_physical_id: None,
            role: "workspace".to_string(),
        })?;
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "hotswap_candidate_weights".to_string(),
            domain: uma_dom,
            bytes: weights_vram_bytes,
            phases: vec![ExecutionPhase::HotSwapDualResidentPeak],
            shared_uma_physical_id: None,
            role: "hotswap_staging".to_string(),
        })?;
    } else {
        // Discrete GPU (`MI300X`, `R9700`, `RX 9070 XT`): independent `rocm{ordinal}` + `host_rss`.
        let gpu_dom = MemoryDomainId::rocm(u32::from(input.hardware.device_ordinal));
        let host_dom = MemoryDomainId::host_rss();
        ceilings = vec![
            MemoryDomainCeiling {
                domain: gpu_dom.clone(),
                ceiling_bytes: effective_device_ceiling_bytes,
                reserve_bytes: input.hardware.driver_reserve_bytes,
            },
            MemoryDomainCeiling {
                domain: host_dom.clone(),
                ceiling_bytes: effective_host_ceiling_bytes,
                reserve_bytes: input.hardware.host_os_reserve_bytes,
            },
        ];

        ledger.add_allocation(MemoryAllocation {
            allocation_id: "vram_weights".to_string(),
            domain: gpu_dom.clone(),
            bytes: weights_vram_bytes,
            phases: steady_phases.clone(),
            shared_uma_physical_id: None,
            role: "weights".to_string(),
        })?;
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "vram_kv_and_short_conv".to_string(),
            domain: gpu_dom.clone(),
            bytes: total_kv_bytes,
            phases: active_kv_phases,
            shared_uma_physical_id: None,
            role: "kv_cache".to_string(),
        })?;
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "vram_workspace_and_hiprtc".to_string(),
            domain: gpu_dom.clone(),
            bytes: input.workspace_and_jit_bytes,
            phases: steady_phases.clone(),
            shared_uma_physical_id: None,
            role: "workspace".to_string(),
        })?;
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "vram_hotswap_candidate_weights".to_string(),
            domain: gpu_dom,
            bytes: weights_vram_bytes,
            phases: vec![ExecutionPhase::HotSwapDualResidentPeak],
            shared_uma_physical_id: None,
            role: "hotswap_staging".to_string(),
        })?;

        // Host domain: ColdLoad holds streaming/decode working buffers; steady phases hold pinned ring or RSS.
        ledger.add_allocation(MemoryAllocation {
            allocation_id: "host_working_and_pinned".to_string(),
            domain: host_dom,
            bytes: host_rss_and_pinned_bytes,
            phases: steady_phases,
            shared_uma_physical_id: None,
            role: "host_pinned".to_string(),
        })?;
    }

    let report = ledger.evaluate(&ceilings)?;
    let primary_dom = if input.hardware.is_unified_memory_apu {
        MemoryDomainId::uma0()
    } else {
        MemoryDomainId::rocm(u32::from(input.hardware.device_ordinal))
    };

    let phase_req = |dom: &MemoryDomainId, ph: ExecutionPhase| -> u64 {
        report
            .phase_matrix
            .get(&(dom.clone(), ph))
            .map_or(0, |u| u.required_bytes)
    };
    let phase_def = |dom: &MemoryDomainId, ph: ExecutionPhase| -> u64 {
        report
            .phase_matrix
            .get(&(dom.clone(), ph))
            .map_or(0, |u| u.deficit_bytes)
    };

    let cold_load_peak_bytes = phase_req(&primary_dom, ExecutionPhase::ColdLoad);
    let single_gen_steady_vram_required_bytes =
        phase_req(&primary_dom, ExecutionPhase::PrefillPeak)
            .max(phase_req(&primary_dom, ExecutionPhase::MultiSlotDecodePeak));
    let hotswap_dual_gen_vram_bytes =
        phase_req(&primary_dom, ExecutionPhase::HotSwapDualResidentPeak);

    // Check non-hotswap phases across ALL domains (both GPU/UMA and Host).
    let mut single_gen_deficit = 0_u64;
    let mut single_gen_worst: Option<(String, ExecutionPhase, u64, u64)> = None;
    for ((dom, ph), usage) in &report.phase_matrix {
        if *ph == ExecutionPhase::HotSwapDualResidentPeak {
            continue;
        }
        if usage.deficit_bytes > single_gen_deficit {
            single_gen_deficit = usage.deficit_bytes;
            single_gen_worst = Some((
                dom.as_str().to_string(),
                *ph,
                usage.required_bytes,
                usage.ceiling_bytes,
            ));
        }
    }

    // For UMA APUs, ALSO enforce the independent GPU/GTT allocatable aperture cap (`device_total_vram_bytes`)
    // against GPU-visible allocations (`weights_vram_bytes + total_kv_bytes + workspace + driver_reserve`).
    let gpu_aperture_single_req = checked_add(
        checked_add(weights_vram_bytes, total_kv_bytes, "gpu_w+kv")?,
        checked_add(
            input.workspace_and_jit_bytes,
            input.hardware.driver_reserve_bytes,
            "gpu_ws+drv",
        )?,
        "gpu_aperture_single_req",
    )?;
    let gpu_aperture_hotswap_req = checked_add(
        gpu_aperture_single_req,
        weights_vram_bytes,
        "gpu_aperture_hotswap_req",
    )?;
    if input.hardware.is_unified_memory_apu
        && gpu_aperture_single_req > effective_device_ceiling_bytes
    {
        let gtt_def = gpu_aperture_single_req - effective_device_ceiling_bytes;
        if gtt_def > single_gen_deficit {
            single_gen_deficit = gtt_def;
            single_gen_worst = Some((
                "uma0:gpu_gtt_aperture".to_string(),
                ExecutionPhase::PrefillPeak,
                gpu_aperture_single_req,
                effective_device_ceiling_bytes,
            ));
        }
    }

    let single_gen_admitted = single_gen_deficit == 0;
    let mut hotswap_deficit = report.max_deficit_bytes.max(single_gen_deficit);
    if input.hardware.is_unified_memory_apu
        && gpu_aperture_hotswap_req > effective_device_ceiling_bytes
    {
        hotswap_deficit =
            hotswap_deficit.max(gpu_aperture_hotswap_req - effective_device_ceiling_bytes);
    }
    let hotswap_dual_gen_admitted = single_gen_admitted
        && hotswap_deficit == 0
        && phase_def(&primary_dom, ExecutionPhase::HotSwapDualResidentPeak) == 0;

    let admitted = if input.require_hotswap_dual_resident {
        hotswap_dual_gen_admitted
    } else {
        single_gen_admitted
    };
    let active_deficit = if input.require_hotswap_dual_resident {
        hotswap_deficit
    } else {
        single_gen_deficit
    };

    let rejection_reason = if admitted {
        None
    } else if input.require_hotswap_dual_resident && single_gen_admitted {
        Some(format!(
            "atomic hot-swap dual-resident peak requires {} B > ceiling {} B on `{}` (deficit {} B)",
            hotswap_dual_gen_vram_bytes.max(gpu_aperture_hotswap_req),
            effective_device_ceiling_bytes,
            input.hardware.sku_label,
            active_deficit
        ))
    } else if let Some((dom_name, ph, req, ceil)) = single_gen_worst {
        Some(format!(
            "domain `{dom_name}` phase `{ph}` requires {req} B > ceiling {ceil} B on `{}` (mode `{}`, deficit {active_deficit} B)",
            input.hardware.sku_label,
            input.execution_mode.as_str()
        ))
    } else {
        Some(format!(
            "ROCm memory budget infeasible on `{}` (deficit {active_deficit} B)",
            input.hardware.sku_label
        ))
    };

    Ok(RocmMemoryBudgetBreakdown {
        execution_mode_label: input.execution_mode.as_str(),
        is_unified_memory_apu: input.hardware.is_unified_memory_apu,
        uma_zero_copy_mapped: input.hardware.is_unified_memory_apu && input.uma_zero_copy_mapped,
        effective_global_slots,
        effective_swa_slots,
        weights_vram_bytes,
        streamed_ring_vram_bytes,
        global_kv_bytes,
        swa_ring_only_bytes,
        short_conv_state_bytes,
        swa_kv_bytes,
        logical_kv_excluding_overheads_bytes,
        workspace_and_jit_bytes: input.workspace_and_jit_bytes,
        prefix_cache_reserve_bytes: input.prefix_cache_reserve_bytes,
        driver_reserve_bytes: input.hardware.driver_reserve_bytes,
        host_rss_and_pinned_bytes,
        single_gen_steady_vram_required_bytes: single_gen_steady_vram_required_bytes
            .max(gpu_aperture_single_req),
        cold_load_peak_bytes,
        hotswap_dual_gen_vram_bytes: hotswap_dual_gen_vram_bytes.max(gpu_aperture_hotswap_req),
        effective_device_ceiling_bytes,
        effective_host_ceiling_bytes,
        deduplicated_uma_bytes: report.total_deduplicated_bytes,
        single_gen_admitted,
        hotswap_dual_gen_admitted,
        admitted,
        max_deficit_bytes: active_deficit,
        rejection_reason,
    })
}

/// Enforces [`evaluate_rocm_inkling2_budget`] fail-closed, returning
/// `CoreError::quant(QuantErrorCode::BudgetInfeasible, ...)` BEFORE any device weight upload.
pub fn enforce_rocm_inkling2_budget(
    input: &RocmExecutionBudgetInput,
) -> CoreResult<RocmMemoryBudgetBreakdown> {
    let breakdown = evaluate_rocm_inkling2_budget(input)?;
    if !breakdown.admitted {
        return Err(CoreError::quant(
            QuantErrorCode::BudgetInfeasible,
            "enforce_rocm_inkling2_budget",
            breakdown
                .rejection_reason
                .clone()
                .unwrap_or_else(|| "ROCm execution memory budget exceeded".to_string()),
        ));
    }
    Ok(breakdown)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn package_a_q4_weights(spec: &Inkling2TopologySpec) -> RocmWeightFootprintSpec {
        // Exact observed Package A (`h100-063-inkling2-instruct`) byte counts from `observed-v5.json`.
        RocmWeightFootprintSpec::from_topology_and_slabs(
            spec,
            Inkling2ExpertQuantFormat::Group32Q4,
            Some(12_230_590_464 + 1_528_823_808),
            Some(20_197_804_353),
            2,
        )
        .unwrap()
    }

    fn standalone_q2_weights(spec: &Inkling2TopologySpec) -> RocmWeightFootprintSpec {
        RocmWeightFootprintSpec::from_topology_and_slabs(
            spec,
            Inkling2ExpertQuantFormat::Group32Q2,
            None,
            None,
            2,
        )
        .unwrap()
    }

    fn make_input(
        hardware: RocmHardwareBudgetProfile,
        weights: RocmWeightFootprintSpec,
        mode: DeviceExecutionMode,
        max_context_tokens: u64,
        kv_elem_bytes: u64,
    ) -> RocmExecutionBudgetInput {
        RocmExecutionBudgetInput {
            hardware,
            topology: Inkling2TopologySpec::official_mini_128e(),
            layer_is_swa: None,
            weights,
            execution_mode: mode,
            max_context_tokens,
            concurrent_sequences: 1,
            kv_elem_bytes,
            workspace_and_jit_bytes: DEFAULT_ROCM_WORKSPACE_AND_JIT_BYTES,
            prefix_cache_reserve_bytes: 0,
            streamed_staging_layers: 2,
            uma_zero_copy_mapped: true,
            require_hotswap_dual_resident: false,
            require_measured_free_memory: false,
        }
    }

    #[test]
    fn exact_kv_table_matches_observed_v5_and_mi300x_192gib_admits_resident_hotswap_and_1m_kv() {
        let spec = Inkling2TopologySpec::official_mini_128e();
        let w_q4 = package_a_q4_weights(&spec);
        assert_eq!(w_q4.total_expert_slab_bytes, 13_759_414_272);

        // Verify all 5 canonical context points against `observed-v5.json` bit-for-bit.
        let expected_f32_kv = [
            (4_096_u64, 603_979_776_u64),
            (32_768, 2_483_027_968),
            (131_072, 8_925_478_912),
            (524_288, 34_695_282_688),
            (1_048_576, 69_055_021_056),
        ];
        for (tokens, exp_bytes) in expected_f32_kv {
            let hw = RocmHardwareBudgetProfile::mi300x_192gib(0, None, None);
            let mut inp = make_input(hw, w_q4.clone(), DeviceExecutionMode::Resident, tokens, 4);
            inp.require_hotswap_dual_resident = true;
            let rep = enforce_rocm_inkling2_budget(&inp).unwrap();
            assert_eq!(rep.effective_global_slots, 8);
            assert_eq!(rep.effective_swa_slots, 40);
            assert_eq!(
                rep.logical_kv_excluding_overheads_bytes, exp_bytes,
                "T={tokens} logical FP32 KV mismatch"
            );
            assert!(rep.single_gen_admitted);
            assert!(rep.hotswap_dual_gen_admitted);
            assert!(rep.admitted);
        }

        // Verify BF16 1M KV is exactly half of FP32 logical KV (`34,527,510,528 B`).
        let hw = RocmHardwareBudgetProfile::mi300x_192gib(0, None, None);
        let inp_bf16 = make_input(hw, w_q4, DeviceExecutionMode::Resident, 1_048_576, 2);
        let rep_bf16 = enforce_rocm_inkling2_budget(&inp_bf16).unwrap();
        assert_eq!(
            rep_bf16.logical_kv_excluding_overheads_bytes,
            34_527_510_528
        );
    }

    #[test]
    fn r9700_32gib_admits_single_gen_resident_and_rejects_hotswap_dual_gen_and_unpaged_1m_kv() {
        let spec = Inkling2TopologySpec::official_mini_128e();
        let w_q4 = package_a_q4_weights(&spec);
        let hw = RocmHardwareBudgetProfile::radeon_pro_r9700_32gib(0, None, None);

        // 1. Single-generation 32K context Resident fits in 32 GiB.
        let single_32k = make_input(
            hw.clone(),
            w_q4.clone(),
            DeviceExecutionMode::Resident,
            32_768,
            4,
        );
        let rep = enforce_rocm_inkling2_budget(&single_32k).unwrap();
        assert!(rep.single_gen_admitted);
        assert!(
            !rep.hotswap_dual_gen_admitted,
            "2x Q4 weights (>33 GiB) must NOT fit in 32 GiB"
        );

        // 2. Requesting atomic hot-swap dual residency on 32 GiB MUST fail closed before swap.
        let mut hotswap_req = single_32k;
        hotswap_req.require_hotswap_dual_resident = true;
        let err = enforce_rocm_inkling2_budget(&hotswap_req).unwrap_err();
        assert!(
            err.to_string().contains("hot-swap")
                || err.to_string().contains("BudgetInfeasible")
                || err.to_string().contains("ceiling")
        );

        // 3. Unpaged 1M resident KV (64.3 GiB FP32 / 32.2 GiB BF16) + 16.9 GiB weights MUST reject on 32 GiB.
        let unpaged_1m = make_input(hw, w_q4, DeviceExecutionMode::Resident, 1_048_576, 2);
        assert!(enforce_rocm_inkling2_budget(&unpaged_1m).is_err());
    }

    #[test]
    fn rx_9070_xt_16gib_rejects_q4_resident_pre_upload_and_admits_streamed_double_buffer_or_q2() {
        let spec = Inkling2TopologySpec::official_mini_128e();
        let w_q4 = package_a_q4_weights(&spec);
        let hw = RocmHardwareBudgetProfile::rx_9070_xt_16gib(0, None, None);

        // 1. 18.81 GiB Q4 package in Resident mode MUST fail closed BEFORE device upload.
        let q4_res = make_input(
            hw.clone(),
            w_q4.clone(),
            DeviceExecutionMode::Resident,
            4_096,
            4,
        );
        let res_eval = evaluate_rocm_inkling2_budget(&q4_res).unwrap();
        assert!(!res_eval.admitted);
        assert!(res_eval.max_deficit_bytes > 0);
        assert!(enforce_rocm_inkling2_budget(&q4_res).is_err());

        // 2. 18.81 GiB Q4 package in Streamed mode (2-layer double-buffered DMA ring < 4 GiB VRAM) PASSES!
        let q4_stream = make_input(
            hw.clone(),
            w_q4.clone(),
            DeviceExecutionMode::Streamed,
            32_768,
            4,
        );
        let stream_rep = enforce_rocm_inkling2_budget(&q4_stream).unwrap();
        assert!(
            stream_rep.weights_vram_bytes < 4 * ROCM_GIB,
            "streamed VRAM weights ({}) must stay < 4 GiB",
            stream_rep.weights_vram_bytes
        );
        assert!(stream_rep.streamed_ring_vram_bytes > 1_000_000_000);
        assert!(stream_rep.host_rss_and_pinned_bytes > 20_000_000_000);

        // Negative control on Host RAM in Streamed mode: if host only has 12 GiB free, Streamed MUST fail closed!
        let tight_host_hw = RocmHardwareBudgetProfile::rx_9070_xt_16gib(
            0,
            Some(15 * ROCM_GIB),
            Some(12 * ROCM_GIB),
        );
        let tight_stream = make_input(tight_host_hw, w_q4, DeviceExecutionMode::Streamed, 4_096, 4);
        assert!(enforce_rocm_inkling2_budget(&tight_stream).is_err());

        // 3. Standalone Group32Q2 (`7.12 GiB` expert slabs, `~10.3 GiB` total GPU weights) Resident PASSES on 16 GiB!
        let w_q2 = standalone_q2_weights(&spec);
        assert_eq!(w_q2.total_expert_slab_bytes, 7_644_119_040);
        let q2_res = make_input(hw, w_q2, DeviceExecutionMode::Resident, 4_096, 4);
        let q2_rep = enforce_rocm_inkling2_budget(&q2_res).unwrap();
        assert!(q2_rep.admitted);
        assert!(q2_rep.single_gen_steady_vram_required_bytes < 16 * ROCM_GIB);
    }

    #[test]
    fn strix_halo_gfx1151_uma_deduplicates_verified_zero_copy_and_never_adds_ram_plus_vram() {
        let spec = Inkling2TopologySpec::official_mini_128e();
        let w_q4 = package_a_q4_weights(&spec);

        // 1. 64 GiB unified physical RAM with 48 GiB GTT aperture:
        //    - With verified zero-copy (`uma_zero_copy_mapped = true`), weights (~16.9 GiB) are charged ONCE -> PASSES.
        //    - Without zero-copy (`uma_zero_copy_mapped = false`) on a tight 38 GiB free unified pool,
        //      charging BOTH host copy (18.81 GiB) + GPU copy (16.9 GiB) + 8.5 GiB OS/driver reserve (> 44 GiB) -> REJECTS!
        let apu_38g_free = RocmHardwareBudgetProfile::strix_halo_uma(
            0,
            64 * ROCM_GIB,
            48 * ROCM_GIB,
            Some(38 * ROCM_GIB),
            Some(38 * ROCM_GIB),
        );
        let mut zc_inp = make_input(
            apu_38g_free.clone(),
            w_q4.clone(),
            DeviceExecutionMode::Resident,
            4_096,
            4,
        );
        zc_inp.uma_zero_copy_mapped = true;
        let zc_rep = enforce_rocm_inkling2_budget(&zc_inp).unwrap();
        assert!(zc_rep.deduplicated_uma_bytes >= w_q4.total_expert_slab_bytes);
        assert_eq!(zc_rep.effective_host_ceiling_bytes, 38 * ROCM_GIB);

        let mut copy_inp = zc_inp;
        copy_inp.uma_zero_copy_mapped = false;
        assert!(
            enforce_rocm_inkling2_budget(&copy_inp).is_err(),
            "unmapped explicit-copy APU ColdLoad must charge both host and GPU copies without false zero-copy credit"
        );

        // 2. Anti-addition proof: 32 GiB total unified physical RAM + 24 GiB GTT aperture.
        //    If a broken planner added 32 + 24 = 56 GiB, hot-swap dual resident (~35+ GiB) would pass.
        //    Honest single-pool UMA MUST reject!
        let apu_32g =
            RocmHardwareBudgetProfile::strix_halo_uma(0, 32 * ROCM_GIB, 24 * ROCM_GIB, None, None);
        let mut dual_on_32g = make_input(
            apu_32g,
            w_q4.clone(),
            DeviceExecutionMode::Resident,
            4_096,
            4,
        );
        dual_on_32g.require_hotswap_dual_resident = true;
        assert!(enforce_rocm_inkling2_budget(&dual_on_32g).is_err());

        // 3. GTT aperture cap proof: 128 GiB physical RAM, but BIOS/GTT limits GPU aperture to 16 GiB -> MUST reject Q4 Resident!
        let apu_16g_gtt =
            RocmHardwareBudgetProfile::strix_halo_uma(0, 128 * ROCM_GIB, 16 * ROCM_GIB, None, None);
        let gtt_blocked = make_input(apu_16g_gtt, w_q4, DeviceExecutionMode::Resident, 4_096, 4);
        assert!(enforce_rocm_inkling2_budget(&gtt_blocked).is_err());

        // 4. Strict live-hardware mode rejects missing measured free memory.
        let apu_unmeasured =
            RocmHardwareBudgetProfile::strix_halo_uma(0, 128 * ROCM_GIB, 96 * ROCM_GIB, None, None);
        let mut strict_inp = make_input(
            apu_unmeasured,
            standalone_q2_weights(&spec),
            DeviceExecutionMode::Resident,
            4_096,
            4,
        );
        strict_inp.require_measured_free_memory = true;
        assert!(enforce_rocm_inkling2_budget(&strict_inp).is_err());
    }
}
