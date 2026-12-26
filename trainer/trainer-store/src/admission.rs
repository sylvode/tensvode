//! Stage-aware physical memory admission planner, checked arithmetic, tensor/shard/slot
//! pre-validation (`V04`), and `10x` dataset / `2x` layer scaling audit (`D10`, `§7.3`, `§7.4`, `V11`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensvode_backend_core::BackendKind;
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_safetensors::MAX_SAFETENSORS_HEADER_BYTES;

pub const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Returns `true` when `backend` uses a unified CPU+GPU physical memory pool (`Apple Metal UMA`, `§7.4`).
#[must_use]
pub const fn backend_uses_unified_memory_pool(backend: BackendKind) -> bool {
    matches!(backend, BackendKind::Metal)
}

/// Lifecycle stages across which simultaneous live physical allocations are bounded (`§7.4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionStage {
    Init,
    Forward,
    Recompute,
    Backward,
    Reduce,
    Candidate,
    Save,
    Restore,
}

impl AdmissionStage {
    pub const ALL: [Self; 8] = [
        Self::Init,
        Self::Forward,
        Self::Recompute,
        Self::Backward,
        Self::Reduce,
        Self::Candidate,
        Self::Save,
        Self::Restore,
    ];
}

#[inline]
pub fn checked_add_u64(a: u64, b: u64, msg: &'static str) -> CoreResult<u64> {
    a.checked_add(b).ok_or(CoreError::ResourceExhausted(msg))
}

#[inline]
pub fn checked_mul_u64(a: u64, b: u64, msg: &'static str) -> CoreResult<u64> {
    a.checked_mul(b).ok_or(CoreError::ResourceExhausted(msg))
}

#[inline]
pub fn mib_to_bytes_checked(mib: u64) -> CoreResult<u64> {
    checked_mul_u64(mib, BYTES_PER_MIB, "MiB to byte conversion overflowed u64")
}

/// FP32 host trainable state byte accounting (`§7.4`):
/// `16 * P` bytes base (`master + m + v + grad`), plus `12 * U` bytes when staging RAM candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainableHostByteBreakdown {
    pub trainable_params_p: u64,
    pub updated_params_u: u64,
    pub base_16p_bytes: u64,
    pub ram_candidate_12u_bytes: u64,
    pub total_peak_bytes: u64,
}

pub fn compute_trainable_host_state_bytes(
    trainable_params_p: u64,
    updated_params_u: u64,
    candidate_in_ram: bool,
) -> CoreResult<TrainableHostByteBreakdown> {
    if updated_params_u > trainable_params_p {
        return Err(CoreError::Config(
            "updated_params_u cannot exceed trainable_params_p",
        ));
    }
    let base_16p_bytes = checked_mul_u64(
        trainable_params_p,
        16,
        "16 * P base trainable host byte calculation overflowed u64",
    )?;
    let ram_candidate_12u_bytes = if candidate_in_ram {
        checked_mul_u64(
            updated_params_u,
            12,
            "12 * U RAM candidate byte calculation overflowed u64",
        )?
    } else {
        0
    };
    let total_peak_bytes = checked_add_u64(
        base_16p_bytes,
        ram_candidate_12u_bytes,
        "16 * P + 12 * U total trainable RAM byte sum overflowed u64",
    )?;
    Ok(TrainableHostByteBreakdown {
        trainable_params_p,
        updated_params_u,
        base_16p_bytes,
        ram_candidate_12u_bytes,
        total_peak_bytes,
    })
}

/// Checked-arithmetic activation checkpoint budget planner (`V04`, matching
/// `tensvode_autodiff_checkpoint::plan_activation_checkpoints`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionActivationPlan {
    pub num_layers: usize,
    pub checkpointed_layer_mask: Vec<bool>,
    pub estimated_peak_bytes: u64,
}

pub fn plan_checked_activation_checkpoints(
    num_layers: usize,
    bytes_per_layer_full: usize,
    bytes_per_boundary: usize,
    activation_budget_bytes: usize,
) -> CoreResult<AdmissionActivationPlan> {
    if num_layers == 0 || bytes_per_boundary > bytes_per_layer_full {
        return Err(CoreError::InvalidLayout(
            "invalid layer count or boundary bytes > full layer bytes",
        ));
    }
    let scratch_delta =
        bytes_per_layer_full
            .checked_sub(bytes_per_boundary)
            .ok_or(CoreError::InvalidLayout(
                "boundary bytes exceeded full layer bytes",
            ))?;
    let min_retained =
        num_layers
            .checked_mul(bytes_per_boundary)
            .ok_or(CoreError::ResourceExhausted(
                "all-checkpointed boundary byte product overflowed usize",
            ))?;
    let min_peak = min_retained
        .checked_add(scratch_delta)
        .ok_or(CoreError::ResourceExhausted(
            "all-checkpointed peak byte sum overflowed usize",
        ))?;
    if num_layers > 1_048_576 || min_peak > activation_budget_bytes {
        return Err(CoreError::ResourceExhausted(
            "activation budget insufficient even with all layers checkpointed",
        ));
    }

    let mut mask = vec![false; num_layers];
    for idx in (0..num_layers).rev() {
        let mut retained = 0_usize;
        for &ckpt in &mask {
            let add = if ckpt {
                bytes_per_boundary
            } else {
                bytes_per_layer_full
            };
            retained = retained
                .checked_add(add)
                .ok_or(CoreError::ResourceExhausted(
                    "activation checkpoint byte accumulation overflowed usize",
                ))?;
        }
        let recompute_scratch = if mask.iter().any(|&c| c) {
            scratch_delta
        } else {
            0
        };
        let candidate_peak =
            retained
                .checked_add(recompute_scratch)
                .ok_or(CoreError::ResourceExhausted(
                    "activation checkpoint peak calculation overflowed usize",
                ))?;
        if candidate_peak <= activation_budget_bytes {
            let peak_u64 = u64::try_from(candidate_peak).map_err(|_| {
                CoreError::ResourceExhausted("activation peak usize to u64 overflow")
            })?;
            return Ok(AdmissionActivationPlan {
                num_layers,
                checkpointed_layer_mask: mask,
                estimated_peak_bytes: peak_u64,
            });
        }
        mask[idx] = true;
    }

    if min_peak > activation_budget_bytes {
        return Err(CoreError::ResourceExhausted(
            "activation budget insufficient even with all layers checkpointed",
        ));
    }
    let peak_u64 = u64::try_from(min_peak)
        .map_err(|_| CoreError::ResourceExhausted("activation peak usize to u64 overflow"))?;
    Ok(AdmissionActivationPlan {
        num_layers,
        checkpointed_layer_mask: mask,
        estimated_peak_bytes: peak_u64,
    })
}

/// Pre-allocation tensor shape, empty-tensor, and `u64` offset validator (`V04`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorStoragePrecheckSpec {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub allow_empty: bool,
    pub rel_offset: u64,
}

pub fn validate_tensor_shape_and_offset(
    spec: &TensorStoragePrecheckSpec,
    max_tensor_numel: u64,
    data_section_limit: Option<u64>,
) -> CoreResult<u64> {
    if spec.name.trim().is_empty() {
        return Err(CoreError::Config("tensor name cannot be empty"));
    }
    if spec.shape.is_empty() {
        return Err(CoreError::InvalidLayout(
            "scalar/empty-rank shape rejected in parameter storage precheck",
        ));
    }
    if spec.shape.contains(&0) {
        if !spec.allow_empty {
            return Err(CoreError::InvalidLayout(
                "empty zero-element tensor rejected by strict parameter rule",
            ));
        }
        return Ok(0);
    }
    let numel = spec
        .shape
        .iter()
        .copied()
        .try_fold(1_u64, u64::checked_mul)
        .ok_or(CoreError::ResourceExhausted(
            "tensor shape product overflowed u64",
        ))?;
    if numel > max_tensor_numel {
        return Err(CoreError::ResourceExhausted(
            "tensor numel exceeds max_tensor_numel ceiling",
        ));
    }
    let byte_len = checked_mul_u64(
        numel,
        spec.dtype.element_bytes() as u64,
        "tensor byte length overflowed u64",
    )?;
    let end_offset = checked_add_u64(
        spec.rel_offset,
        byte_len,
        "tensor data_offsets end overflowed u64",
    )?;
    if let Some(limit) = data_section_limit
        && end_offset > limit
    {
        return Err(CoreError::ResourceExhausted(
            "tensor end offset exceeds shard data section limit",
        ));
    }
    Ok(byte_len)
}

/// Validates single-tensor vs shard ceiling AND total shard-including-8B-length-and-JSON-header
/// ceiling (`V04`).
pub fn validate_shard_with_header_ceiling(
    tensor_byte_lens: &[u64],
    header_bytes: u64,
    max_shard_bytes: u64,
) -> CoreResult<u64> {
    if tensor_byte_lens.is_empty() {
        return Err(CoreError::InvalidLayout(
            "shard must contain at least one tensor",
        ));
    }
    if header_bytes == 0 || header_bytes > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(CoreError::InvalidLayout(
            "shard header_bytes must lie in 1..=16 MiB",
        ));
    }
    if max_shard_bytes == 0 {
        return Err(CoreError::Config("max_shard_bytes must be > 0"));
    }
    let framing_overhead = checked_add_u64(8, header_bytes, "shard header framing overflow")?;
    let mut total_bytes = framing_overhead;
    for &t_len in tensor_byte_lens {
        if t_len == 0 {
            return Err(CoreError::InvalidLayout(
                "zero-byte tensor forbidden in shard",
            ));
        }
        if t_len > max_shard_bytes {
            return Err(CoreError::ResourceExhausted(
                "single tensor byte length exceeds target shard ceiling",
            ));
        }
        let single_with_hdr = checked_add_u64(
            framing_overhead,
            t_len,
            "single tensor + header byte sum overflowed u64",
        )?;
        if single_with_hdr > max_shard_bytes {
            return Err(CoreError::ResourceExhausted(
                "single tensor plus shard header exceeds target shard ceiling",
            ));
        }
        total_bytes = checked_add_u64(
            total_bytes,
            t_len,
            "cumulative shard byte sum overflowed u64",
        )?;
    }
    if total_bytes > max_shard_bytes {
        return Err(CoreError::ResourceExhausted(
            "shard payload plus 8-byte prefix and JSON header exceeds max_shard_bytes",
        ));
    }
    Ok(total_bytes)
}

/// Plan-time slicing decision when a single expert or LM head is compared against `weight_slot`
/// capacity (`§7.3` bullet 5, `V04`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotSlicePlan {
    pub unit_name: String,
    pub total_bytes: u64,
    pub num_slices: usize,
    pub slice_axis: Option<usize>,
    pub max_slice_axis_extent: u64,
    pub max_slice_bytes: u64,
}

pub fn plan_weight_slot_slicing(
    unit_name: &str,
    shape: &[u64],
    dtype: DType,
    slot_capacity_bytes: u64,
    provably_equiv_axis: Option<usize>,
    axis_elem_alignment: u64,
) -> CoreResult<SlotSlicePlan> {
    if slot_capacity_bytes == 0 {
        return Err(CoreError::Config("slot_capacity_bytes must be > 0"));
    }
    let total_bytes = validate_tensor_shape_and_offset(
        &TensorStoragePrecheckSpec {
            name: unit_name.to_string(),
            dtype,
            shape: shape.to_vec(),
            allow_empty: false,
            rel_offset: 0,
        },
        u64::MAX / (dtype.element_bytes().max(1) as u64),
        None,
    )?;
    if total_bytes <= slot_capacity_bytes {
        return Ok(SlotSlicePlan {
            unit_name: unit_name.to_string(),
            total_bytes,
            num_slices: 1,
            slice_axis: None,
            max_slice_axis_extent: shape[0],
            max_slice_bytes: total_bytes,
        });
    }

    let axis = provably_equiv_axis.ok_or(CoreError::ResourceExhausted(
        "single expert/head exceeds weight_slot capacity and has no provably equivalent slice axis",
    ))?;
    if axis >= shape.len() {
        return Err(CoreError::InvalidLayout(
            "provably_equiv_axis out of range for tensor shape",
        ));
    }
    let align = axis_elem_alignment.max(1);
    let axis_dim = shape[axis];
    if axis_dim % align != 0 {
        return Err(CoreError::InvalidLayout(
            "slice axis dimension is not aligned to required block boundary",
        ));
    }

    let mut inner_elems = 1_u64;
    for (idx, &d) in shape.iter().enumerate() {
        if idx != axis {
            inner_elems = checked_mul_u64(inner_elems, d, "slice inner element product overflow")?;
        }
    }
    let bytes_per_axis_unit = checked_mul_u64(
        inner_elems,
        dtype.element_bytes() as u64,
        "bytes_per_axis_unit overflow",
    )?;
    let min_aligned_slice_bytes = checked_mul_u64(
        bytes_per_axis_unit,
        align,
        "min_aligned_slice_bytes overflow",
    )?;
    if min_aligned_slice_bytes > slot_capacity_bytes {
        return Err(CoreError::ResourceExhausted(
            "single aligned slice along equivalent axis still exceeds weight_slot capacity",
        ));
    }

    let max_aligned_blocks_per_slice = slot_capacity_bytes / min_aligned_slice_bytes;
    let max_slice_axis_extent = checked_mul_u64(
        max_aligned_blocks_per_slice,
        align,
        "max_slice_axis_extent overflow",
    )?
    .min(axis_dim);
    let num_slices_u64 = axis_dim.div_ceil(max_slice_axis_extent);
    let num_slices = usize::try_from(num_slices_u64)
        .map_err(|_| CoreError::ResourceExhausted("num_slices usize overflow"))?;
    let max_slice_bytes = checked_mul_u64(
        max_slice_axis_extent,
        bytes_per_axis_unit,
        "max_slice_bytes overflow",
    )?;

    Ok(SlotSlicePlan {
        unit_name: unit_name.to_string(),
        total_bytes,
        num_slices,
        slice_axis: Some(axis),
        max_slice_axis_extent,
        max_slice_bytes,
    })
}

/// Complete stage-aware memory admission input across host RAM, pinned subset, per-GPU HBM,
/// multi-rank single-host shared RAM, and Apple Silicon UMA unified memory (`D10`, `§7.4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageMemoryAdmissionInput {
    pub world_size_on_host: usize,
    pub is_unified_memory: bool,
    pub host_total_bytes: u64,
    pub pinned_subset_limit_bytes: u64,
    pub device_each_bytes: u64,
    pub device_reserve_bytes: u64,
    pub trainable_params_per_rank: u64,
    pub updated_params_per_rank: u64,
    pub candidate_in_ram: bool,
    pub ssd_candidate_chunk_ram_bytes: u64,
    pub frozen_host_resident_bytes: u64,
    pub pinned_pool_bytes_per_rank: u64,
    pub host_workspace_bytes_per_rank: u64,
    pub weight_slot_count: usize,
    pub weight_slot_bytes: u64,
    pub grad_slab_count: usize,
    pub grad_slab_bytes: u64,
    pub persistent_device_bytes: u64,
    pub forward_boundary_activation_bytes: u64,
    pub recompute_scratch_activation_bytes: u64,
    pub backward_grad_workspace_bytes: u64,
    pub comm_bucket_device_bytes: u64,
    pub comm_bucket_host_bytes: u64,
    pub checkpoint_io_buffer_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagePeakRecord {
    pub stage: AdmissionStage,
    pub host_live_bytes: u64,
    pub pinned_live_bytes: u64,
    pub per_device_live_bytes: u64,
    pub unified_physical_live_bytes: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageMemoryAdmissionReport {
    pub trainable_breakdown_per_rank: TrainableHostByteBreakdown,
    pub usable_device_each_bytes: u64,
    pub stages: BTreeMap<AdmissionStage, StagePeakRecord>,
    pub max_host_live_bytes: u64,
    pub max_pinned_live_bytes: u64,
    pub max_per_device_live_bytes: u64,
    pub max_unified_live_bytes: Option<u64>,
    pub dominant_host_stage: AdmissionStage,
    pub dominant_device_stage: AdmissionStage,
}

/// Evaluates simultaneous live physical memory peaks across all 8 lifecycle stages (`D10`, `§7.4`).
///
/// Key invariants enforced fail-closed:
/// 1. `pinned_subset_limit_bytes <= host_total_bytes` — pinned RAM is a strict SUBSET of host RAM
///    (included inside `host_live_bytes`, never added to `host_total_bytes`!).
/// 2. Multi-rank single-host shares ONE `host_total_bytes` ceiling (never `host_total * world_size`).
/// 3. When `is_unified_memory` is `true` (Apple Silicon UMA), CPU + GPU allocations share ONE
///    physical pool `host_total_bytes` and cannot double-count physical pages!
pub fn evaluate_stage_memory_admission(
    input: &StageMemoryAdmissionInput,
) -> CoreResult<StageMemoryAdmissionReport> {
    if input.world_size_on_host == 0 {
        return Err(CoreError::Config("world_size_on_host must be >= 1"));
    }
    if input.host_total_bytes == 0
        || input.pinned_subset_limit_bytes > input.host_total_bytes
        || input.device_each_bytes == 0
        || input.device_reserve_bytes >= input.device_each_bytes
    {
        return Err(CoreError::Config(
            "invalid memory limits (pinned_subset_limit_bytes must be <= host_total_bytes and device_reserve_bytes < device_each_bytes)",
        ));
    }
    if input.weight_slot_count == 0 || input.grad_slab_count == 0 {
        return Err(CoreError::Config(
            "weight_slot_count and grad_slab_count must be >= 1",
        ));
    }

    let world_u64 = u64::try_from(input.world_size_on_host)
        .map_err(|_| CoreError::ResourceExhausted("world_size_on_host u64 overflow"))?;
    let usable_device_each_bytes = input
        .device_each_bytes
        .checked_sub(input.device_reserve_bytes)
        .ok_or(CoreError::Config(
            "device_reserve_bytes >= device_each_bytes",
        ))?;

    let per_rank_trainable = compute_trainable_host_state_bytes(
        input.trainable_params_per_rank,
        input.updated_params_per_rank,
        input.candidate_in_ram,
    )?;

    // Multi-rank single-host shared RAM aggregation (`§7.4`: never multiply host limit by world_size!)
    let total_pinned_live = checked_mul_u64(
        input.pinned_pool_bytes_per_rank,
        world_u64,
        "multi-rank pinned pool byte product overflowed u64",
    )?;
    if total_pinned_live > input.pinned_subset_limit_bytes {
        return Err(CoreError::ResourceExhausted(
            "aggregate pinned pool across local ranks exceeds pinned_subset_limit_bytes",
        ));
    }

    let host_trainable_base_all_ranks = checked_mul_u64(
        per_rank_trainable.base_16p_bytes,
        world_u64,
        "multi-rank 16*P host state overflowed u64",
    )?;
    let host_workspace_all_ranks = checked_mul_u64(
        input.host_workspace_bytes_per_rank,
        world_u64,
        "multi-rank host workspace overflowed u64",
    )?;
    let host_comm_all_ranks = checked_mul_u64(
        input.comm_bucket_host_bytes,
        world_u64,
        "multi-rank host comm bucket overflowed u64",
    )?;
    let host_candidate_delta_all_ranks = if input.candidate_in_ram {
        checked_mul_u64(
            per_rank_trainable.ram_candidate_12u_bytes,
            world_u64,
            "multi-rank 12*U RAM candidate overflowed u64",
        )?
    } else {
        checked_mul_u64(
            input.ssd_candidate_chunk_ram_bytes,
            world_u64,
            "multi-rank SSD candidate staging buffer overflowed u64",
        )?
    };

    // Pinned pages ARE part of host physical RAM!
    let host_steady_base = checked_add_u64(
        input.frozen_host_resident_bytes,
        checked_add_u64(
            host_trainable_base_all_ranks,
            total_pinned_live,
            "host base + pinned sum overflowed u64",
        )?,
        "host steady base sum overflowed u64",
    )?;

    let slots_u64 = u64::try_from(input.weight_slot_count)
        .map_err(|_| CoreError::ResourceExhausted("weight_slot_count u64 overflow"))?;
    let slabs_u64 = u64::try_from(input.grad_slab_count)
        .map_err(|_| CoreError::ResourceExhausted("grad_slab_count u64 overflow"))?;
    let device_weight_slots_bytes = checked_mul_u64(
        slots_u64,
        input.weight_slot_bytes,
        "device weight slots byte product overflowed u64",
    )?;
    let device_grad_slabs_bytes = checked_mul_u64(
        slabs_u64,
        input.grad_slab_bytes,
        "device grad slabs byte product overflowed u64",
    )?;
    let device_stream_steady = checked_add_u64(
        input.persistent_device_bytes,
        device_weight_slots_bytes,
        "persistent + weight slots device byte sum overflowed u64",
    )?;

    let build_stage = |stage: AdmissionStage,
                       host_extra: u64,
                       pinned_active: u64,
                       dev_live: u64|
     -> CoreResult<StagePeakRecord> {
        if pinned_active > input.pinned_subset_limit_bytes {
            return Err(CoreError::ResourceExhausted(
                "stage pinned live bytes exceeded pinned_subset_limit_bytes",
            ));
        }
        let host_live = checked_add_u64(
            host_steady_base,
            host_extra,
            "stage host_live_bytes overflowed u64",
        )?;
        if host_live > input.host_total_bytes {
            return Err(CoreError::ResourceExhausted(
                "stage host_live_bytes exceeded shared host_total_bytes ceiling",
            ));
        }
        if dev_live > usable_device_each_bytes {
            return Err(CoreError::ResourceExhausted(
                "stage per_device_live_bytes exceeded usable device budget (device_each - device_reserve)",
            ));
        }
        let unified_physical_live_bytes = if input.is_unified_memory {
            let all_devices_bytes = checked_mul_u64(
                dev_live,
                world_u64,
                "UMA multi-device physical bytes overflowed u64",
            )?;
            let unified = checked_add_u64(
                host_live,
                all_devices_bytes,
                "UMA unified physical byte sum overflowed u64",
            )?;
            if unified > input.host_total_bytes {
                return Err(CoreError::ResourceExhausted(
                    "UMA unified physical memory budget exceeded (CPU + GPU share single physical pool)",
                ));
            }
            Some(unified)
        } else {
            None
        };
        Ok(StagePeakRecord {
            stage,
            host_live_bytes: host_live,
            pinned_live_bytes: pinned_active,
            per_device_live_bytes: dev_live,
            unified_physical_live_bytes,
        })
    };

    let mut stages = BTreeMap::new();

    // 1. Init: host steady + workspace; device persistent + weight slots
    stages.insert(
        AdmissionStage::Init,
        build_stage(
            AdmissionStage::Init,
            host_workspace_all_ranks,
            total_pinned_live,
            device_stream_steady,
        )?,
    );

    // 2. Forward: device stream steady + saved activation boundaries + 1 active layer scratch
    let dev_forward = checked_add_u64(
        device_stream_steady,
        checked_add_u64(
            input.forward_boundary_activation_bytes,
            input.recompute_scratch_activation_bytes,
            "forward boundary + scratch overflowed u64",
        )?,
        "device forward peak overflowed u64",
    )?;
    stages.insert(
        AdmissionStage::Forward,
        build_stage(
            AdmissionStage::Forward,
            host_workspace_all_ranks,
            total_pinned_live,
            dev_forward,
        )?,
    );

    // 3. Recompute: saved boundaries + recompute segment scratch + grad slabs reserved
    let dev_recompute = checked_add_u64(
        dev_forward,
        device_grad_slabs_bytes,
        "device recompute peak overflowed u64",
    )?;
    stages.insert(
        AdmissionStage::Recompute,
        build_stage(
            AdmissionStage::Recompute,
            host_workspace_all_ranks,
            total_pinned_live,
            dev_recompute,
        )?,
    );

    // 4. Backward: recompute residency + backward VJP workspace
    let dev_backward = checked_add_u64(
        dev_recompute,
        input.backward_grad_workspace_bytes,
        "device backward peak overflowed u64",
    )?;
    stages.insert(
        AdmissionStage::Backward,
        build_stage(
            AdmissionStage::Backward,
            host_workspace_all_ranks,
            total_pinned_live,
            dev_backward,
        )?,
    );

    // 5. Reduce: persistent + grad slabs + comm buckets (activations released after backward)
    let dev_reduce = checked_add_u64(
        checked_add_u64(
            input.persistent_device_bytes,
            device_grad_slabs_bytes,
            "device reduce base overflowed u64",
        )?,
        input.comm_bucket_device_bytes,
        "device reduce comm peak overflowed u64",
    )?;
    let host_reduce_extra = checked_add_u64(
        host_workspace_all_ranks,
        host_comm_all_ranks,
        "host reduce extra overflowed u64",
    )?;
    stages.insert(
        AdmissionStage::Reduce,
        build_stage(
            AdmissionStage::Reduce,
            host_reduce_extra,
            total_pinned_live,
            dev_reduce,
        )?,
    );

    // 6. Candidate: host holds 16*P + 12*U (or SSD chunk staging buffer) + workspace (`§7.4`)
    let host_candidate_extra = checked_add_u64(
        host_workspace_all_ranks,
        host_candidate_delta_all_ranks,
        "host candidate extra overflowed u64",
    )?;
    stages.insert(
        AdmissionStage::Candidate,
        build_stage(
            AdmissionStage::Candidate,
            host_candidate_extra,
            total_pinned_live,
            input.persistent_device_bytes,
        )?,
    );

    // 7. Save: host steady + checkpoint serialization buffer
    stages.insert(
        AdmissionStage::Save,
        build_stage(
            AdmissionStage::Save,
            input.checkpoint_io_buffer_bytes,
            total_pinned_live,
            input.persistent_device_bytes,
        )?,
    );

    // 8. Restore: host steady + checkpoint verification buffer + workspace
    let host_restore_extra = checked_add_u64(
        host_workspace_all_ranks,
        input.checkpoint_io_buffer_bytes,
        "host restore extra overflowed u64",
    )?;
    stages.insert(
        AdmissionStage::Restore,
        build_stage(
            AdmissionStage::Restore,
            host_restore_extra,
            total_pinned_live,
            device_stream_steady,
        )?,
    );

    let mut max_host_live_bytes = 0_u64;
    let mut max_pinned_live_bytes = 0_u64;
    let mut max_per_device_live_bytes = 0_u64;
    let mut max_unified_live_bytes: Option<u64> = if input.is_unified_memory {
        Some(0)
    } else {
        None
    };
    let mut dominant_host_stage = AdmissionStage::Init;
    let mut dominant_device_stage = AdmissionStage::Init;

    for stage in AdmissionStage::ALL {
        if let Some(rec) = stages.get(&stage) {
            if rec.host_live_bytes > max_host_live_bytes {
                max_host_live_bytes = rec.host_live_bytes;
                dominant_host_stage = stage;
            }
            if rec.pinned_live_bytes > max_pinned_live_bytes {
                max_pinned_live_bytes = rec.pinned_live_bytes;
            }
            if rec.per_device_live_bytes > max_per_device_live_bytes {
                max_per_device_live_bytes = rec.per_device_live_bytes;
                dominant_device_stage = stage;
            }
            if let (Some(cur_max), Some(u)) =
                (max_unified_live_bytes, rec.unified_physical_live_bytes)
                && u > cur_max
            {
                max_unified_live_bytes = Some(u);
            }
        }
    }

    Ok(StageMemoryAdmissionReport {
        trainable_breakdown_per_rank: per_rank_trainable,
        usable_device_each_bytes,
        stages,
        max_host_live_bytes,
        max_pinned_live_bytes,
        max_per_device_live_bytes,
        max_unified_live_bytes,
        dominant_host_stage,
        dominant_device_stage,
    })
}

/// Workload footprint descriptor for `V11` capacity growth verification (`§13.2 V11`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScalingWorkloadSpec {
    pub dataset_rows: u64,
    pub window_cap_tokens: u64,
    pub microbatch_size: u64,
    pub hidden_dim: u64,
    pub elem_bytes: u64,
    pub prefix_cache_enabled: bool,
    pub prefix_cache_tokens: u64,
    /// Must be `false` in valid streaming pipelines (`§7.2`: never pre-load whole-dataset hiddens!).
    pub preload_all_dataset_hiddens: bool,
    pub num_layers: u64,
    pub streaming_weight_slots: u64,
    pub weight_slot_bytes: u64,
    pub boundary_bytes_per_layer: u64,
    pub persistent_state_bytes_per_layer: u64,
    pub layer_catalog_entry_bytes: u64,
    pub dataset_row_offset_entry_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScalingFootprintMetrics {
    pub active_hidden_bytes: u64,
    pub weight_slot_bytes_total: u64,
    pub boundary_activation_bytes_total: u64,
    pub persistent_state_bytes_total: u64,
    pub catalog_and_row_index_bytes_total: u64,
    pub layer_catalog_bytes: u64,
    pub dataset_row_index_bytes: u64,
}

pub fn compute_scaling_footprint(
    spec: &ScalingWorkloadSpec,
) -> CoreResult<ScalingFootprintMetrics> {
    if spec.dataset_rows == 0
        || spec.window_cap_tokens == 0
        || spec.microbatch_size == 0
        || spec.hidden_dim == 0
        || spec.elem_bytes == 0
        || spec.num_layers == 0
        || spec.streaming_weight_slots == 0
    {
        return Err(CoreError::Config(
            "ScalingWorkloadSpec dimensions and counts must all be >= 1",
        ));
    }

    let per_token_hidden = checked_mul_u64(
        spec.hidden_dim,
        spec.elem_bytes,
        "hidden_dim * elem_bytes overflowed u64",
    )?;
    let window_tokens = checked_mul_u64(
        spec.microbatch_size,
        spec.window_cap_tokens,
        "microbatch * window_cap_tokens overflowed u64",
    )?;
    let base_window_hidden = checked_mul_u64(
        window_tokens,
        per_token_hidden,
        "window active hidden bytes overflowed u64",
    )?;
    let cache_hidden = if spec.prefix_cache_enabled {
        checked_mul_u64(
            spec.prefix_cache_tokens,
            per_token_hidden,
            "prefix cache hidden bytes overflowed u64",
        )?
    } else {
        0
    };
    let dataset_preloaded_hidden = if spec.preload_all_dataset_hiddens {
        checked_mul_u64(
            spec.dataset_rows,
            per_token_hidden,
            "preloaded dataset hidden bytes overflowed u64",
        )?
    } else {
        0
    };
    let active_hidden_bytes = checked_add_u64(
        checked_add_u64(
            base_window_hidden,
            cache_hidden,
            "window + cache hidden bytes overflowed u64",
        )?,
        dataset_preloaded_hidden,
        "active_hidden_bytes overflowed u64",
    )?;

    let weight_slot_bytes_total = checked_mul_u64(
        spec.streaming_weight_slots,
        spec.weight_slot_bytes,
        "weight_slot_bytes_total overflowed u64",
    )?;
    let boundary_activation_bytes_total = checked_mul_u64(
        spec.num_layers,
        spec.boundary_bytes_per_layer,
        "boundary_activation_bytes_total overflowed u64",
    )?;
    let persistent_state_bytes_total = checked_mul_u64(
        spec.num_layers,
        spec.persistent_state_bytes_per_layer,
        "persistent_state_bytes_total overflowed u64",
    )?;
    let layer_catalog_bytes = checked_mul_u64(
        spec.num_layers,
        spec.layer_catalog_entry_bytes,
        "layer_catalog_bytes overflowed u64",
    )?;
    let dataset_row_index_bytes = checked_mul_u64(
        spec.dataset_rows,
        spec.dataset_row_offset_entry_bytes,
        "dataset_row_index_bytes overflowed u64",
    )?;
    let catalog_and_row_index_bytes_total = checked_add_u64(
        layer_catalog_bytes,
        dataset_row_index_bytes,
        "catalog_and_row_index_bytes_total overflowed u64",
    )?;

    Ok(ScalingFootprintMetrics {
        active_hidden_bytes,
        weight_slot_bytes_total,
        boundary_activation_bytes_total,
        persistent_state_bytes_total,
        catalog_and_row_index_bytes_total,
        layer_catalog_bytes,
        dataset_row_index_bytes,
    })
}

/// Verified `V11` scaling audit comparing baseline against `10x` dataset growth (with prefix cache
/// disabled) and `2x` layer doubling (`§13.2 V11`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct V11ScalingAuditReceipt {
    pub baseline: ScalingFootprintMetrics,
    pub dataset_10x: ScalingFootprintMetrics,
    pub layers_2x: ScalingFootprintMetrics,
}

pub fn verify_v11_scaling_invariants(
    baseline_spec: &ScalingWorkloadSpec,
    dataset_10x_spec: &ScalingWorkloadSpec,
    layers_2x_spec: &ScalingWorkloadSpec,
) -> CoreResult<V11ScalingAuditReceipt> {
    if baseline_spec.prefix_cache_enabled || dataset_10x_spec.prefix_cache_enabled {
        return Err(CoreError::Config(
            "V11 dataset 10x hidden-state invariance audit requires prefix_cache_enabled == false",
        ));
    }
    let expected_10x_rows = checked_mul_u64(
        baseline_spec.dataset_rows,
        10,
        "baseline dataset_rows * 10 overflowed u64",
    )?;
    if dataset_10x_spec.dataset_rows != expected_10x_rows
        || dataset_10x_spec.num_layers != baseline_spec.num_layers
        || dataset_10x_spec.window_cap_tokens != baseline_spec.window_cap_tokens
    {
        return Err(CoreError::Config(
            "dataset_10x_spec must keep layers & window_cap fixed while scaling dataset_rows 10x",
        ));
    }
    let expected_2x_layers = checked_mul_u64(
        baseline_spec.num_layers,
        2,
        "baseline num_layers * 2 overflowed u64",
    )?;
    if layers_2x_spec.num_layers != expected_2x_layers
        || layers_2x_spec.dataset_rows != baseline_spec.dataset_rows
    {
        return Err(CoreError::Config(
            "layers_2x_spec must keep dataset_rows fixed while doubling num_layers",
        ));
    }

    let base = compute_scaling_footprint(baseline_spec)?;
    let d10 = compute_scaling_footprint(dataset_10x_spec)?;
    let l2 = compute_scaling_footprint(layers_2x_spec)?;

    // V11 invariant 1: 10x dataset with prefix cache off -> active hidden bytes depend ONLY on window cap!
    if d10.active_hidden_bytes != base.active_hidden_bytes {
        return Err(CoreError::ResourceExhausted(
            "V11 violation: active hidden-state bytes grew with dataset size instead of window cap",
        ));
    }
    if d10.dataset_row_index_bytes
        != checked_mul_u64(base.dataset_row_index_bytes, 10, "10x row index overflow")?
    {
        return Err(CoreError::InvalidLayout(
            "V11 violation: dataset row-offset index did not scale 10x with dataset_rows",
        ));
    }

    // V11 invariant 2: 2x layers -> streaming weight slots stay constant (for fixed slot count),
    // while saved boundaries, persistent state, and layer catalog index each scale 2x!
    if layers_2x_spec.streaming_weight_slots == baseline_spec.streaming_weight_slots
        && l2.weight_slot_bytes_total != base.weight_slot_bytes_total
    {
        return Err(CoreError::InvalidLayout(
            "V11 violation: streaming weight_slot bytes changed despite fixed slot count",
        ));
    }
    if l2.boundary_activation_bytes_total
        != checked_mul_u64(
            base.boundary_activation_bytes_total,
            2,
            "2x boundary overflow",
        )?
        || l2.persistent_state_bytes_total
            != checked_mul_u64(
                base.persistent_state_bytes_total,
                2,
                "2x persistent overflow",
            )?
        || l2.layer_catalog_bytes
            != checked_mul_u64(base.layer_catalog_bytes, 2, "2x layer catalog overflow")?
    {
        return Err(CoreError::InvalidLayout(
            "V11 violation: boundary, persistent state, or layer catalog failed 2x layer scaling",
        ));
    }

    Ok(V11ScalingAuditReceipt {
        baseline: base,
        dataset_10x: d10,
        layers_2x: l2,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn v04_activation_budget_shard_header_slot_slicing_and_overflow_prechecks() {
        // 1. V04 exact regression: (4, 100, 20, 100) MUST reject, 160 MUST pass!
        assert!(plan_checked_activation_checkpoints(4, 100, 20, 100).is_err());
        let ok_160 = plan_checked_activation_checkpoints(4, 100, 20, 160).unwrap();
        assert_eq!(ok_160.estimated_peak_bytes, 160);
        assert_eq!(ok_160.checkpointed_layer_mask, vec![true; 4]);
        assert!(plan_checked_activation_checkpoints(usize::MAX, 64, 32, usize::MAX).is_err());

        // 2. V04 single tensor > shard AND shard + header > max_shard_bytes rejected!
        assert!(validate_shard_with_header_ceiling(&[2_000], 128, 1_024).is_err());
        // Tensor alone (960) <= 1024, but 8 + 128 + 960 = 1096 > 1024 -> MUST reject!
        assert!(validate_shard_with_header_ceiling(&[960], 128, 1_024).is_err());
        assert_eq!(
            validate_shard_with_header_ceiling(&[400, 488], 128, 1_024).unwrap(),
            1_024
        );

        // 3. V04 oversized shape, u64 product overflow, u64 offset overflow, empty tensor rejected!
        let ovf_shape = TensorStoragePrecheckSpec {
            name: "bad_ovf".into(),
            dtype: DType::FP32,
            shape: vec![1_u64 << 33, 1_u64 << 33],
            allow_empty: false,
            rel_offset: 0,
        };
        assert!(validate_tensor_shape_and_offset(&ovf_shape, u64::MAX, None).is_err());

        let ovf_offset = TensorStoragePrecheckSpec {
            name: "bad_off".into(),
            dtype: DType::FP32,
            shape: vec![16, 16],
            allow_empty: false,
            rel_offset: u64::MAX - 100,
        };
        assert!(validate_tensor_shape_and_offset(&ovf_offset, 1_000_000, None).is_err());

        let empty_tensor = TensorStoragePrecheckSpec {
            name: "empty_w".into(),
            dtype: DType::FP32,
            shape: vec![64, 0],
            allow_empty: false,
            rel_offset: 0,
        };
        assert!(validate_tensor_shape_and_offset(&empty_tensor, 1_000_000, None).is_err());

        // 4. V04 single expert/head > weight_slot capacity: fails if unslicable, slices cleanly along equiv axis!
        assert!(
            plan_weight_slot_slicing("moe.expert0", &[64, 128], DType::FP32, 8_192, None, 1)
                .is_err()
        );
        let sliced =
            plan_weight_slot_slicing("moe.expert0", &[64, 128], DType::FP32, 8_192, Some(0), 16)
                .unwrap();
        assert_eq!(sliced.total_bytes, 32_768);
        assert_eq!(sliced.num_slices, 4);
        assert_eq!(sliced.max_slice_bytes, 8_192);
    }

    #[test]
    fn d10_stage_memory_16p_12u_pinned_subset_shared_multirank_host_and_uma_pool() {
        // 3B trainable params with U=P in RAM = 84 GB (78.23 GiB) > 64 GiB host!
        let breakdown_3b =
            compute_trainable_host_state_bytes(3_000_000_000, 3_000_000_000, true).unwrap();
        assert_eq!(breakdown_3b.base_16p_bytes, 48_000_000_000);
        assert_eq!(breakdown_3b.ram_candidate_12u_bytes, 36_000_000_000);
        assert_eq!(breakdown_3b.total_peak_bytes, 84_000_000_000);

        let base_in = StageMemoryAdmissionInput {
            world_size_on_host: 1,
            is_unified_memory: false,
            host_total_bytes: mib_to_bytes_checked(49_152).unwrap(), // 48 GiB
            pinned_subset_limit_bytes: mib_to_bytes_checked(2_048).unwrap(), // 2 GiB subset
            device_each_bytes: mib_to_bytes_checked(24_576).unwrap(), // 24 GiB
            device_reserve_bytes: mib_to_bytes_checked(1_024).unwrap(), // 1 GiB reserve
            trainable_params_per_rank: 100_000_000, // 100M -> 1.49 GiB base, +1.12 GiB cand
            updated_params_per_rank: 100_000_000,
            candidate_in_ram: true,
            ssd_candidate_chunk_ram_bytes: 0,
            frozen_host_resident_bytes: mib_to_bytes_checked(512).unwrap(),
            pinned_pool_bytes_per_rank: mib_to_bytes_checked(512).unwrap(),
            host_workspace_bytes_per_rank: mib_to_bytes_checked(256).unwrap(),
            weight_slot_count: 2,
            weight_slot_bytes: mib_to_bytes_checked(256).unwrap(),
            grad_slab_count: 4,
            grad_slab_bytes: mib_to_bytes_checked(32).unwrap(),
            persistent_device_bytes: mib_to_bytes_checked(1_024).unwrap(),
            forward_boundary_activation_bytes: mib_to_bytes_checked(2_048).unwrap(),
            recompute_scratch_activation_bytes: mib_to_bytes_checked(512).unwrap(),
            backward_grad_workspace_bytes: mib_to_bytes_checked(512).unwrap(),
            comm_bucket_device_bytes: mib_to_bytes_checked(128).unwrap(),
            comm_bucket_host_bytes: mib_to_bytes_checked(128).unwrap(),
            checkpoint_io_buffer_bytes: mib_to_bytes_checked(256).unwrap(),
        };
        let rep = evaluate_stage_memory_admission(&base_in).unwrap();
        assert_eq!(rep.stages.len(), 8);
        assert_eq!(rep.dominant_host_stage, AdmissionStage::Candidate);
        assert_eq!(rep.dominant_device_stage, AdmissionStage::Backward);

        // Reject pinned_subset > host_total
        let mut bad_pinned = base_in.clone();
        bad_pinned.pinned_subset_limit_bytes = bad_pinned.host_total_bytes + 1;
        assert!(evaluate_stage_memory_admission(&bad_pinned).is_err());

        // Multi-rank single-host shares 48 GiB (4 ranks * 1B trainable = 4 * 26.08 GiB > 48 GiB -> MUST reject!)
        let mut four_rank_oom = base_in.clone();
        four_rank_oom.world_size_on_host = 4;
        four_rank_oom.trainable_params_per_rank = 1_000_000_000;
        four_rank_oom.updated_params_per_rank = 1_000_000_000;
        assert!(evaluate_stage_memory_admission(&four_rank_oom).is_err());

        // UMA unified memory: 20 GiB host + 18 GiB GPU fits discrete (48 GiB host + 24 GiB GPU),
        // but on a 32 GiB M2 Max unified pool (`20 + 18 = 38 GiB > 32 GiB`) MUST reject!
        let mut uma_m2 = base_in;
        uma_m2.is_unified_memory = true;
        uma_m2.host_total_bytes = mib_to_bytes_checked(32_768).unwrap();
        uma_m2.device_each_bytes = mib_to_bytes_checked(32_768).unwrap();
        uma_m2.frozen_host_resident_bytes = mib_to_bytes_checked(18_000).unwrap();
        uma_m2.forward_boundary_activation_bytes = mib_to_bytes_checked(16_000).unwrap();
        assert!(evaluate_stage_memory_admission(&uma_m2).is_err());
    }

    #[test]
    fn v11_dataset_10x_window_invariance_and_2x_layer_scaling_plus_negative_control() {
        let base = ScalingWorkloadSpec {
            dataset_rows: 10_000,
            window_cap_tokens: 1_048_576, // 1M context baseline!
            microbatch_size: 1,
            hidden_dim: 2_304,
            elem_bytes: 2,
            prefix_cache_enabled: false,
            prefix_cache_tokens: 0,
            preload_all_dataset_hiddens: false,
            num_layers: 24,
            streaming_weight_slots: 2,
            weight_slot_bytes: 64 * 1024 * 1024,
            boundary_bytes_per_layer: 4 * 1024 * 1024,
            persistent_state_bytes_per_layer: 512 * 1024,
            layer_catalog_entry_bytes: 256,
            dataset_row_offset_entry_bytes: 16,
        };
        let mut d10 = base;
        d10.dataset_rows = 100_000;
        let mut l2 = base;
        l2.num_layers = 48;

        let audit = verify_v11_scaling_invariants(&base, &d10, &l2).unwrap();
        assert_eq!(
            audit.baseline.active_hidden_bytes,
            audit.dataset_10x.active_hidden_bytes
        );
        assert_eq!(
            audit.layers_2x.weight_slot_bytes_total,
            audit.baseline.weight_slot_bytes_total
        );
        assert_eq!(
            audit.layers_2x.boundary_activation_bytes_total,
            2 * audit.baseline.boundary_activation_bytes_total
        );
        assert_eq!(
            audit.layers_2x.persistent_state_bytes_total,
            2 * audit.baseline.persistent_state_bytes_total
        );

        // Negative control: buggy whole-dataset hidden preload in RAM MUST fail V11!
        let mut buggy_d10 = d10;
        buggy_d10.preload_all_dataset_hiddens = true;
        assert!(verify_v11_scaling_invariants(&base, &buggy_d10, &l2).is_err());
    }
}
