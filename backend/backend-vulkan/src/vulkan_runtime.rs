//! Vulkan 1.3 compute runtime: ICD discovery, dispatch grid planner, bounded
//! `VulkanDeviceExpertMap`, and verified `VulkanComputeBackend` implementing `ComputeBackend`
//! plus quantized `Q4_K`/`Q2_K` GEMV, MoE Top-K, and online-softmax GQA decode attention.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes,
};
use tensvode_core_dtype::{DType, f16_to_f32};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::{ByteSize, DeviceId};

use crate::VulkanExtensionContract;
use crate::spirv_kernels::{VulkanKernelSpec, build_vulkan_kernel_catalog};

/// Honest five-stage Vulkan GPU readiness state.
///
/// Discovering an ICD shared library on disk only satisfies `driver_discovered`;
/// `gpu_compute_ready()` remains `false` until device creation, SPIR-V pipeline creation,
/// real Vulkan command-buffer queue submission, and GPU result verification all succeed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanReadinessStages {
    pub driver_discovered: bool,
    pub device_available: bool,
    pub pipeline_created: bool,
    pub queue_submitted: bool,
    pub result_verified: bool,
}

impl VulkanReadinessStages {
    #[must_use]
    pub const fn gpu_compute_ready(&self) -> bool {
        self.driver_discovered
            && self.device_available
            && self.pipeline_created
            && self.queue_submitted
            && self.result_verified
    }
}

/// Execution mode selected by [`VulkanComputeBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanExecutionMode {
    /// Vulkan loader/ICD file discovered on host, but GPU device/pipeline/queue dispatch is not active;
    /// kernels run on the deterministic host CPU reference path.
    HostReferenceWithIcdPresent,
    /// No Vulkan ICD library found on host; kernels run on the deterministic host CPU reference path.
    HostReferenceOnly,
}

/// Result of probing platform-standard Vulkan loader / ICD shared library paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanIcdProbe {
    pub loader_found: bool,
    pub detected_path: Option<PathBuf>,
    pub mode: VulkanExecutionMode,
    pub stages: VulkanReadinessStages,
    pub reason: String,
}

/// Probes OS-standard Vulkan loader / ICD locations without requiring a compile-time Vulkan SDK.
#[must_use]
pub fn probe_vulkan_icd() -> VulkanIcdProbe {
    if let Ok(icd_env) = std::env::var("VK_ICD_FILENAMES") {
        for raw in icd_env.split(':').filter(|s| !s.trim().is_empty()) {
            let p = PathBuf::from(raw.trim());
            if p.exists() {
                return VulkanIcdProbe {
                    loader_found: true,
                    detected_path: Some(p),
                    mode: VulkanExecutionMode::HostReferenceWithIcdPresent,
                    stages: VulkanReadinessStages {
                        driver_discovered: true,
                        device_available: false,
                        pipeline_created: false,
                        queue_submitted: false,
                        result_verified: false,
                    },
                    reason: "discovered Vulkan ICD from VK_ICD_FILENAMES (GPU device/queue submission not yet wired; host reference active)".to_string(),
                };
            }
        }
    }

    let candidates: &[&str] = if cfg!(target_os = "android") {
        &[
            "/system/lib64/libvulkan.so",
            "/vendor/lib64/hw/vulkan.adreno.so",
            "/vendor/lib64/hw/vulkan.mali.so",
        ]
    } else if cfg!(target_os = "macos") {
        &[
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
        ]
    } else if cfg!(target_os = "windows") {
        &["C:\\Windows\\System32\\vulkan-1.dll"]
    } else {
        &[
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
            "/usr/lib64/libvulkan.so.1",
            "/usr/lib/libvulkan.so.1",
        ]
    };

    for &cand in candidates {
        if Path::new(cand).exists() {
            return VulkanIcdProbe {
                loader_found: true,
                detected_path: Some(PathBuf::from(cand)),
                mode: VulkanExecutionMode::HostReferenceWithIcdPresent,
                stages: VulkanReadinessStages {
                    driver_discovered: true,
                    device_available: false,
                    pipeline_created: false,
                    queue_submitted: false,
                    result_verified: false,
                },
                reason: format!(
                    "discovered Vulkan loader/ICD at {cand} (GPU device/queue submission not yet wired; host reference active)"
                ),
            };
        }
    }

    VulkanIcdProbe {
        loader_found: false,
        detected_path: None,
        mode: VulkanExecutionMode::HostReferenceOnly,
        stages: VulkanReadinessStages {
            driver_discovered: false,
            device_available: false,
            pipeline_created: false,
            queue_submitted: false,
            result_verified: false,
        },
        reason: "no Vulkan ICD library found; host CPU reference kernels active".to_string(),
    }
}

/// Planned Vulkan compute dispatch geometry (`vkCmdDispatch(x, y, z)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanDispatchGrid {
    pub workgroups_x: u32,
    pub workgroups_y: u32,
    pub workgroups_z: u32,
    pub subgroup_size: u32,
}

impl VulkanDispatchGrid {
    #[must_use]
    pub fn for_rows(out_dim: usize, rows_per_wg: usize, subgroup_size: u32) -> Self {
        let wg_x = out_dim.div_ceil(rows_per_wg.max(1)).max(1) as u32;
        Self {
            workgroups_x: wg_x,
            workgroups_y: 1,
            workgroups_z: 1,
            subgroup_size: subgroup_size.max(16),
        }
    }
}

/// Legacy logical identity of one expert weight matrix in [`VulkanDeviceExpertMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VulkanExpertKey {
    pub layer_idx: usize,
    pub expert_id: u32,
    pub proj_tag: u8,
}

/// Content-, surgery-, snapshot-, and isolation-scoped identity of one expert weight matrix
/// in [`VulkanDeviceExpertMap`] (`A3.07` / `F12`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertSlotKey {
    pub model_content_digest: [u8; 32],
    pub surgery_map_digest: [u8; 32],
    pub isolation_domain: String,
    pub snapshot_generation: u64,
    pub layer: usize,
    pub expert: u32,
    pub projection: u8,
}

impl ExpertSlotKey {
    #[must_use]
    pub fn new(
        model_content_digest: [u8; 32],
        surgery_map_digest: [u8; 32],
        isolation_domain: impl Into<String>,
        layer: usize,
        expert: u32,
        projection: u8,
    ) -> Self {
        Self {
            model_content_digest,
            surgery_map_digest,
            isolation_domain: isolation_domain.into(),
            snapshot_generation: 0,
            layer,
            expert,
            projection,
        }
    }

    #[must_use]
    pub const fn with_snapshot(mut self, snapshot_generation: u64) -> Self {
        self.snapshot_generation = snapshot_generation;
        self
    }

    #[must_use]
    pub fn from_legacy(key: VulkanExpertKey) -> Self {
        Self {
            model_content_digest: [0_u8; 32],
            surgery_map_digest: [0_u8; 32],
            isolation_domain: String::new(),
            snapshot_generation: 0,
            layer: key.layer_idx,
            expert: key.expert_id,
            projection: key.proj_tag,
        }
    }

    #[must_use]
    pub const fn to_legacy(&self) -> VulkanExpertKey {
        VulkanExpertKey {
            layer_idx: self.layer,
            expert_id: self.expert,
            proj_tag: self.projection,
        }
    }

    /// Deterministic FNV-1a 64-bit digest over every scoping component of this expert slot key.
    #[must_use]
    pub fn key_digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&self.model_content_digest);
        mix(&self.surgery_map_digest);
        mix(&(self.isolation_domain.len() as u64).to_le_bytes());
        mix(self.isolation_domain.as_bytes());
        mix(&self.snapshot_generation.to_le_bytes());
        mix(&(self.layer as u64).to_le_bytes());
        mix(&self.expert.to_le_bytes());
        mix(&[self.projection]);
        h
    }
}

/// Generation-fenced, single-use lease token issued when a slot is bound and pinned (`A3.07` / `F12`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotLeaseToken {
    pub slot_id: u32,
    pub key_digest: u64,
    pub generation: u64,
    pub lease_nonce: u64,
}

/// Bound physical slot inside [`VulkanDeviceExpertMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanSlotBinding {
    pub key: VulkanExpertKey,
    pub physical_slot: u32,
    pub generation: u64,
    pub lease: SlotLeaseToken,
}

struct VkSlotMeta {
    key: Option<ExpertSlotKey>,
    key_digest: u64,
    generation: u64,
    active_leases: BTreeSet<u64>,
    pending_reclaim: bool,
    lru_tick: u64,
}

struct BatchPinUploadUndo {
    slot_idx: usize,
    new_key: ExpertSlotKey,
    prev_key: Option<ExpertSlotKey>,
    prev_key_digest: u64,
    prev_generation: u64,
    prev_lru_tick: u64,
    prev_pending_reclaim: bool,
    prev_bytes: Vec<u8>,
}

enum BatchPinUndo {
    Hit {
        slot_idx: usize,
        lease_nonce: u64,
        prev_lru_tick: u64,
        prev_pending_reclaim: bool,
    },
    Upload(Box<BatchPinUploadUndo>),
}

/// Bounded Vulkan physical expert slot table (`0..max_slots`) with content/surgery/domain-scoped
/// keys, transactional atomic batch pinning, generation-fenced single-use lease tokens,
/// grouped `max_slots < top_k` execution, and deferred memory-pressure reclaim.
pub struct VulkanDeviceExpertMap {
    max_slots: usize,
    slot_stride_bytes: usize,
    ggml_type: u32,
    in_dim: usize,
    out_dim: usize,
    slab: Vec<u8>,
    slots: Vec<VkSlotMeta>,
    key_to_slot: BTreeMap<ExpertSlotKey, usize>,
    clock: u64,
    next_lease_nonce: u64,
    pub bind_hits: u64,
    pub bind_uploads: u64,
    pub deferred_reclaims: u64,
    pub completed_reclaims: u64,
    pub rejected_stale_retires: u64,
}

impl VulkanDeviceExpertMap {
    pub fn new(
        max_slots: usize,
        ggml_type: u32,
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Self> {
        if max_slots == 0 || in_dim == 0 || out_dim == 0 {
            return Err(CoreError::Config(
                "VulkanDeviceExpertMap requires non-zero max_slots and dimensions",
            ));
        }
        let row_bytes = vk_ggml_row_bytes(ggml_type, in_dim)?;
        let slot_stride_bytes = row_bytes
            .checked_mul(out_dim)
            .ok_or(CoreError::InvalidLayout(
                "VulkanDeviceExpertMap slot stride overflow",
            ))?;
        let total = slot_stride_bytes
            .checked_mul(max_slots)
            .ok_or(CoreError::InvalidLayout(
                "VulkanDeviceExpertMap total slab overflow",
            ))?;
        let mut slots = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            slots.push(VkSlotMeta {
                key: None,
                key_digest: 0,
                generation: 1,
                active_leases: BTreeSet::new(),
                pending_reclaim: false,
                lru_tick: 0,
            });
        }
        Ok(Self {
            max_slots,
            slot_stride_bytes,
            ggml_type,
            in_dim,
            out_dim,
            slab: vec![0_u8; total],
            slots,
            key_to_slot: BTreeMap::new(),
            clock: 0,
            next_lease_nonce: 1,
            bind_hits: 0,
            bind_uploads: 0,
            deferred_reclaims: 0,
            completed_reclaims: 0,
            rejected_stale_retires: 0,
        })
    }

    #[must_use]
    pub fn resident_slot_count(&self) -> usize {
        self.key_to_slot.len()
    }

    #[must_use]
    pub fn active_in_flight_leases(&self) -> usize {
        self.slots.iter().map(|s| s.active_leases.len()).sum()
    }

    #[must_use]
    pub const fn rejected_stale_retires(&self) -> u64 {
        self.rejected_stale_retires
    }

    #[must_use]
    pub fn slot_generation(&self, slot_id: u32) -> Option<u64> {
        self.slots.get(slot_id as usize).map(|s| s.generation)
    }

    #[must_use]
    pub fn slot_key(&self, slot_id: u32) -> Option<&ExpertSlotKey> {
        self.slots
            .get(slot_id as usize)
            .and_then(|s| s.key.as_ref())
    }

    /// Reads the physical slab slice fenced by a live [`SlotLeaseToken`].
    pub fn read_slot_with_lease(&self, token: SlotLeaseToken) -> CoreResult<&[u8]> {
        let idx = token.slot_id as usize;
        let slot = self.slots.get(idx).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                "",
                Some("vulkan_expert_map".to_string()),
                Some("slot_id".to_string()),
                format!("< {}", self.slots.len()),
                token.slot_id.to_string(),
                "present a valid SlotLeaseToken for an existing physical slot",
            ))
        })?;
        if slot.generation != token.generation
            || slot.key_digest != token.key_digest
            || !slot.active_leases.contains(&token.lease_nonce)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                "",
                Some(format!("vulkan_slot.{}", token.slot_id)),
                Some("lease_token".to_string()),
                format!("gen={} digest={:#x}", slot.generation, slot.key_digest),
                format!(
                    "gen={} digest={:#x} nonce={}",
                    token.generation, token.key_digest, token.lease_nonce
                ),
                "re-pin the expert slot with a fresh generation-fenced SlotLeaseToken",
            )));
        }
        let off = idx * self.slot_stride_bytes;
        Ok(&self.slab[off..off + self.slot_stride_bytes])
    }

    /// Binds and pins one content/surgery/domain-scoped [`ExpertSlotKey`], issuing a
    /// generation-fenced, single-use [`SlotLeaseToken`].
    pub fn bind_and_pin_key(
        &mut self,
        key: ExpertSlotKey,
        raw: &[u8],
    ) -> CoreResult<SlotLeaseToken> {
        let mut tokens = self.pin_batch_atomic(&[(key, raw)])?;
        tokens.pop().ok_or(CoreError::InvalidLayout(
            "VulkanDeviceExpertMap internal empty batch lease",
        ))
    }

    /// Transactionally pins every `(ExpertSlotKey, &[u8])` item in `batch` or rolls back
    /// EVERY partial bind/upload in the batch on ANY error (zero leaked pins or mutated slots).
    pub fn pin_batch_atomic(
        &mut self,
        batch: &[(ExpertSlotKey, &[u8])],
    ) -> CoreResult<Vec<SlotLeaseToken>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let saved_clock = self.clock;
        let saved_hits = self.bind_hits;
        let saved_uploads = self.bind_uploads;
        let mut undo_log: Vec<BatchPinUndo> = Vec::with_capacity(batch.len());
        let mut tokens: Vec<SlotLeaseToken> = Vec::with_capacity(batch.len());

        let result: CoreResult<()> = (|| {
            for (key, raw) in batch {
                if raw.len() != self.slot_stride_bytes {
                    return Err(CoreError::InvalidLayout(
                        "VulkanDeviceExpertMap expert payload length mismatch",
                    ));
                }
                self.clock = self.clock.saturating_add(1);
                let tick = self.clock;
                let nonce = self.next_lease_nonce;
                self.next_lease_nonce = self.next_lease_nonce.wrapping_add(1).max(1);

                if let Some(&idx) = self.key_to_slot.get(key) {
                    let slot = &mut self.slots[idx];
                    let prev_lru_tick = slot.lru_tick;
                    let prev_pending_reclaim = slot.pending_reclaim;
                    slot.lru_tick = tick;
                    slot.pending_reclaim = false;
                    slot.active_leases.insert(nonce);
                    self.bind_hits = self.bind_hits.saturating_add(1);
                    let token = SlotLeaseToken {
                        slot_id: idx as u32,
                        key_digest: slot.key_digest,
                        generation: slot.generation,
                        lease_nonce: nonce,
                    };
                    undo_log.push(BatchPinUndo::Hit {
                        slot_idx: idx,
                        lease_nonce: nonce,
                        prev_lru_tick,
                        prev_pending_reclaim,
                    });
                    tokens.push(token);
                    continue;
                }

                let victim = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.active_leases.is_empty())
                    .min_by_key(|(_, s)| (s.key.is_some(), s.lru_tick))
                    .map(|(i, _)| i)
                    .ok_or(CoreError::ResourceExhausted(
                        "all VulkanDeviceExpertMap physical slots are pinned in-flight",
                    ))?;

                let off = victim * self.slot_stride_bytes;
                let prev_bytes = self.slab[off..off + self.slot_stride_bytes].to_vec();
                let prev_key = self.slots[victim].key.take();
                let prev_key_digest = self.slots[victim].key_digest;
                let prev_generation = self.slots[victim].generation;
                let prev_lru_tick = self.slots[victim].lru_tick;
                let prev_pending_reclaim = self.slots[victim].pending_reclaim;
                if let Some(ref old_k) = prev_key {
                    self.key_to_slot.remove(old_k);
                }

                self.slab[off..off + self.slot_stride_bytes].copy_from_slice(raw);
                let digest = key.key_digest();
                let slot = &mut self.slots[victim];
                slot.generation = slot.generation.wrapping_add(1).max(1);
                slot.key = Some(key.clone());
                slot.key_digest = digest;
                slot.lru_tick = tick;
                slot.pending_reclaim = false;
                slot.active_leases.clear();
                slot.active_leases.insert(nonce);
                let slot_gen = slot.generation;
                self.key_to_slot.insert(key.clone(), victim);
                self.bind_uploads = self.bind_uploads.saturating_add(1);

                undo_log.push(BatchPinUndo::Upload(Box::new(BatchPinUploadUndo {
                    slot_idx: victim,
                    new_key: key.clone(),
                    prev_key,
                    prev_key_digest,
                    prev_generation,
                    prev_lru_tick,
                    prev_pending_reclaim,
                    prev_bytes,
                })));
                tokens.push(SlotLeaseToken {
                    slot_id: victim as u32,
                    key_digest: digest,
                    generation: slot_gen,
                    lease_nonce: nonce,
                });
            }
            Ok(())
        })();

        if let Err(err) = result {
            // Roll back every partial bind/upload in reverse order so zero pins or slots leak.
            for entry in undo_log.into_iter().rev() {
                match entry {
                    BatchPinUndo::Hit {
                        slot_idx,
                        lease_nonce,
                        prev_lru_tick,
                        prev_pending_reclaim,
                    } => {
                        let slot = &mut self.slots[slot_idx];
                        slot.active_leases.remove(&lease_nonce);
                        slot.lru_tick = prev_lru_tick;
                        slot.pending_reclaim = prev_pending_reclaim;
                    }
                    BatchPinUndo::Upload(upload) => {
                        let BatchPinUploadUndo {
                            slot_idx,
                            new_key,
                            prev_key,
                            prev_key_digest,
                            prev_generation,
                            prev_lru_tick,
                            prev_pending_reclaim,
                            prev_bytes,
                        } = *upload;
                        self.key_to_slot.remove(&new_key);
                        let off = slot_idx * self.slot_stride_bytes;
                        self.slab[off..off + self.slot_stride_bytes].copy_from_slice(&prev_bytes);
                        if let Some(ref old_k) = prev_key {
                            self.key_to_slot.insert(old_k.clone(), slot_idx);
                        }
                        let slot = &mut self.slots[slot_idx];
                        slot.key = prev_key;
                        slot.key_digest = prev_key_digest;
                        slot.generation = prev_generation;
                        slot.lru_tick = prev_lru_tick;
                        slot.pending_reclaim = prev_pending_reclaim;
                        slot.active_leases.clear();
                    }
                }
            }
            self.clock = saved_clock;
            self.bind_hits = saved_hits;
            self.bind_uploads = saved_uploads;
            return Err(err);
        }

        Ok(tokens)
    }

    /// Legacy single-slot bind wrapper delegating to the generation-fenced lease manager.
    pub fn bind_and_pin(
        &mut self,
        key: VulkanExpertKey,
        raw: &[u8],
    ) -> CoreResult<VulkanSlotBinding> {
        let lease = self.bind_and_pin_key(ExpertSlotKey::from_legacy(key), raw)?;
        Ok(VulkanSlotBinding {
            key,
            physical_slot: lease.slot_id,
            generation: lease.generation,
            lease,
        })
    }

    /// Retires a single generation-fenced, single-use [`SlotLeaseToken`].
    /// Strictly validates `(slot_id, key_digest, generation, lease_nonce)` so late or duplicate
    /// retires from an earlier generation can NEVER release or evict a rebound slot (`A3.07` / `F12`).
    pub fn retire_with_lease(&mut self, token: SlotLeaseToken) -> CoreResult<()> {
        let idx = token.slot_id as usize;
        let Some(slot) = self.slots.get_mut(idx) else {
            self.rejected_stale_retires = self.rejected_stale_retires.saturating_add(1);
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                "",
                Some("vulkan_expert_map".to_string()),
                Some("slot_id".to_string()),
                format!("< {}", self.slots.len()),
                token.slot_id.to_string(),
                "retire only live leases targeting an existing physical slot",
            )));
        };
        if slot.generation != token.generation
            || slot.key_digest != token.key_digest
            || !slot.active_leases.remove(&token.lease_nonce)
        {
            let cur_gen = slot.generation;
            let cur_digest = slot.key_digest;
            self.rejected_stale_retires = self.rejected_stale_retires.saturating_add(1);
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                "",
                Some(format!("vulkan_slot.{}", token.slot_id)),
                Some("slot_lease_token".to_string()),
                format!("live lease at gen={cur_gen} digest={cur_digest:#x}"),
                format!(
                    "stale/duplicate retire gen={} digest={:#x} nonce={}",
                    token.generation, token.key_digest, token.lease_nonce
                ),
                "retire each SlotLeaseToken exactly once for its bound generation",
            )));
        }
        let should_reclaim = slot.active_leases.is_empty() && slot.pending_reclaim;
        if should_reclaim {
            self.reclaim_slot_now(idx);
        }
        Ok(())
    }

    /// Retires a batch of lease tokens, returning the first stale-lease error (if any) after
    /// safely processing all valid tokens in the batch.
    pub fn retire_batch_with_leases(&mut self, tokens: &[SlotLeaseToken]) -> CoreResult<()> {
        let mut first_err: Option<CoreError> = None;
        for &tok in tokens {
            if let Err(err) = self.retire_with_lease(tok)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Retires legacy bindings through generation- and nonce-fenced lease validation, safely
    /// ignoring late or duplicate retires without touching rebound slots.
    pub fn retire_bindings(&mut self, bindings: &[VulkanSlotBinding]) {
        for b in bindings {
            let _ = self.retire_with_lease(b.lease);
        }
    }

    pub fn notify_memory_pressure(&mut self) -> (usize, usize) {
        let mut reclaimed = 0_usize;
        let mut deferred = 0_usize;
        for idx in 0..self.slots.len() {
            if self.slots[idx].key.is_none() {
                continue;
            }
            if self.slots[idx].active_leases.is_empty() {
                self.reclaim_slot_now(idx);
                reclaimed += 1;
            } else {
                self.slots[idx].pending_reclaim = true;
                self.deferred_reclaims = self.deferred_reclaims.saturating_add(1);
                deferred += 1;
            }
        }
        (reclaimed, deferred)
    }

    fn reclaim_slot_now(&mut self, idx: usize) {
        if let Some(old_k) = self.slots[idx].key.take() {
            self.key_to_slot.remove(&old_k);
        }
        let off = idx * self.slot_stride_bytes;
        self.slab[off..off + self.slot_stride_bytes].fill(0);
        let slot = &mut self.slots[idx];
        slot.key_digest = 0;
        slot.pending_reclaim = false;
        slot.active_leases.clear();
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.completed_reclaims = self.completed_reclaims.saturating_add(1);
    }

    /// Executes an arbitrary `top_k` expert list with full [`ExpertSlotKey`] isolation in
    /// bounded transactional batches of `<= max_slots` experts.
    pub fn execute_grouped_top_k_keys(
        &mut self,
        experts: &[(ExpertSlotKey, &[u8], f32)],
        x: &[f32],
    ) -> CoreResult<Vec<f32>> {
        if x.len() != self.in_dim {
            return Err(CoreError::InvalidLayout(
                "VulkanDeviceExpertMap input vector length mismatch",
            ));
        }
        let mut acc = vec![0.0_f32; self.out_dim];
        let group = self.max_slots.max(1);
        for chunk in experts.chunks(group) {
            let pin_items: Vec<(ExpertSlotKey, &[u8])> =
                chunk.iter().map(|(k, raw, _)| (k.clone(), *raw)).collect();
            let leases = self.pin_batch_atomic(&pin_items)?;
            let res = (|| -> CoreResult<()> {
                for (&tok, (_, _, w)) in leases.iter().zip(chunk.iter()) {
                    let slice = self.read_slot_with_lease(tok)?;
                    let part = vk_gemv_quant(self.ggml_type, slice, self.in_dim, self.out_dim, x)?;
                    for (dst, &val) in acc.iter_mut().zip(part.iter()) {
                        *dst = w.mul_add(val, *dst);
                    }
                }
                Ok(())
            })();
            self.retire_batch_with_leases(&leases)?;
            res?;
        }
        Ok(acc)
    }

    /// Executes an arbitrary `top_k` legacy expert list in bounded transactional groups
    /// of `<= max_slots` experts (zero slot leaks on partial batch failure).
    pub fn execute_grouped_top_k(
        &mut self,
        experts: &[(VulkanExpertKey, &[u8], f32)],
        x: &[f32],
    ) -> CoreResult<Vec<f32>> {
        let scoped: Vec<(ExpertSlotKey, &[u8], f32)> = experts
            .iter()
            .map(|&(k, raw, w)| (ExpertSlotKey::from_legacy(k), raw, w))
            .collect();
        self.execute_grouped_top_k_keys(&scoped, x)
    }
}

/// Vulkan 1.3 SPIR-V catalog & host-reference compute backend with honest five-stage GPU readiness
/// tracking (`driver_discovered`, `device_available`, `pipeline_created`, `queue_submitted`,
/// `result_verified`) and strict separation between `host_reference_ops` and `gpu_queue_submissions`.
pub struct VulkanComputeBackend {
    desc: DeviceDescriptor,
    axes: OrthogonalCapabilityAxes,
    extensions: VulkanExtensionContract,
    probe: VulkanIcdProbe,
    stages: VulkanReadinessStages,
    kernels: Vec<VulkanKernelSpec>,
    host_reference_ops: AtomicU64,
    gpu_queue_submissions: AtomicU64,
}

impl VulkanComputeBackend {
    /// Initializes a Vulkan 1.3 backend, validating embedded SPIR-V 1.6 modules and probing the
    /// host OS for a Vulkan loader/ICD without falsely claiming GPU device/queue readiness.
    pub fn new(id: DeviceId) -> CoreResult<Self> {
        let probe = probe_vulkan_icd();
        let stages = probe.stages;
        let kernels = build_vulkan_kernel_catalog()?;
        let gpu_ready = stages.gpu_compute_ready();
        let desc = DeviceDescriptor {
            id,
            generation: 1,
            kind: BackendKind::Vulkan,
            name: if gpu_ready {
                "Vulkan 1.3 SPIR-V Compute Backend (GPU Queue Verified)".to_string()
            } else if stages.driver_discovered {
                "Vulkan 1.3 SPIR-V Backend (ICD Discovered; Host Reference Active)".to_string()
            } else {
                "Vulkan 1.3 SPIR-V Backend (Host Reference Only)".to_string()
            },
            arch_tag: "spirv-1.6-subgroup32".to_string(),
            unified_memory: cfg!(any(target_os = "android", target_os = "macos")),
            total_memory: ByteSize(0),
            warp_or_simd_width: 32,
            supported_dtypes: vec![DType::FP32, DType::FP16, DType::INT8],
        };
        let axes = OrthogonalCapabilityAxes {
            compile_feature_enabled: true,
            runtime_driver_ready: gpu_ready,
            calibration_cache_valid: gpu_ready,
            maturity_tier: if gpu_ready {
                CapabilityMaturityTier::CorrectnessVerified
            } else {
                CapabilityMaturityTier::Compilable
            },
        };
        Ok(Self {
            desc,
            axes,
            extensions: VulkanExtensionContract::required_baseline(),
            probe,
            stages,
            kernels,
            host_reference_ops: AtomicU64::new(0),
            gpu_queue_submissions: AtomicU64::new(0),
        })
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn readiness_stages(&self) -> VulkanReadinessStages {
        self.stages
    }

    #[must_use]
    pub const fn gpu_compute_ready(&self) -> bool {
        self.stages.gpu_compute_ready()
    }

    #[must_use]
    pub const fn extension_contract(&self) -> VulkanExtensionContract {
        self.extensions
    }

    #[must_use]
    pub fn icd_probe(&self) -> &VulkanIcdProbe {
        &self.probe
    }

    #[must_use]
    pub fn kernels(&self) -> &[VulkanKernelSpec] {
        &self.kernels
    }

    /// Number of operations executed via the deterministic Rust host-CPU reference path.
    #[must_use]
    pub fn host_reference_ops(&self) -> u64 {
        self.host_reference_ops.load(Ordering::Relaxed)
    }

    /// Number of genuine Vulkan GPU command-buffer queue submissions (`0` on host reference path).
    #[must_use]
    pub fn gpu_queue_submissions(&self) -> u64 {
        self.gpu_queue_submissions.load(Ordering::Relaxed)
    }

    /// Executes GGML `Q4_K` (144 B / 256 weights) GEMV on the host reference path with planned grid.
    pub fn gemv_q4_k(
        &self,
        q4k_bytes: &[u8],
        in_dim: usize,
        out_dim: usize,
        x: &[f32],
    ) -> CoreResult<(Vec<f32>, VulkanDispatchGrid)> {
        let grid = VulkanDispatchGrid::for_rows(out_dim, 4, 32);
        let out = vk_gemv_quant(12, q4k_bytes, in_dim, out_dim, x)?;
        self.host_reference_ops.fetch_add(1, Ordering::Relaxed);
        Ok((out, grid))
    }

    /// Executes GGML `Q2_K` (84 B / 256 weights) GEMV on the host reference path with planned grid.
    pub fn gemv_q2_k(
        &self,
        q2k_bytes: &[u8],
        in_dim: usize,
        out_dim: usize,
        x: &[f32],
    ) -> CoreResult<(Vec<f32>, VulkanDispatchGrid)> {
        let grid = VulkanDispatchGrid::for_rows(out_dim, 4, 32);
        let out = vk_gemv_quant(10, q2k_bytes, in_dim, out_dim, x)?;
        self.host_reference_ops.fetch_add(1, Ordering::Relaxed);
        Ok((out, grid))
    }

    /// Executes online-softmax GQA decode attention (`Q: [n_heads, head_dim]`,
    /// `K/V: [n_kv_heads, seq_len, head_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attention(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> CoreResult<(Vec<f32>, VulkanDispatchGrid)> {
        if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) || head_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "invalid GQA head configuration in Vulkan attention",
            ));
        }
        if q.len() != n_heads * head_dim
            || k_cache.len() != n_kv_heads * seq_len * head_dim
            || v_cache.len() != n_kv_heads * seq_len * head_dim
        {
            return Err(CoreError::InvalidLayout(
                "Vulkan GQA tensor dimension mismatch",
            ));
        }
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let group = n_heads / n_kv_heads;
        let mut out = vec![0.0_f32; n_heads * head_dim];
        for h in 0..n_heads {
            let kvh = h / group;
            let q_slice = &q[h * head_dim..(h + 1) * head_dim];
            let kv_head_off = kvh * seq_len * head_dim;
            let mut m_prev = f32::NEG_INFINITY;
            let mut l_sum = 0.0_f32;
            let mut o_acc = vec![0.0_f32; head_dim];
            for t in 0..seq_len {
                let k_slice =
                    &k_cache[kv_head_off + t * head_dim..kv_head_off + (t + 1) * head_dim];
                let v_slice =
                    &v_cache[kv_head_off + t * head_dim..kv_head_off + (t + 1) * head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot = q_slice[d].mul_add(k_slice[d], dot);
                }
                let score = dot * scale;
                let m_new = m_prev.max(score);
                let alpha = (m_prev - m_new).exp();
                let p = (score - m_new).exp();
                l_sum = l_sum * alpha + p;
                for d in 0..head_dim {
                    o_acc[d] = o_acc[d] * alpha + p * v_slice[d];
                }
                m_prev = m_new;
            }
            if l_sum > 0.0 {
                let inv = 1.0_f32 / l_sum;
                let dst = &mut out[h * head_dim..(h + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] = o_acc[d] * inv;
                }
            }
        }
        self.host_reference_ops.fetch_add(1, Ordering::Relaxed);
        Ok((out, VulkanDispatchGrid::for_rows(n_heads, 1, 32)))
    }
}

impl ComputeBackend for VulkanComputeBackend {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.desc
    }

    fn supports_op(&self, op: LogicalOpKind, dtype: DType, backward: bool) -> bool {
        if backward {
            return false;
        }
        matches!(
            (op, dtype),
            (
                LogicalOpKind::MatMul | LogicalOpKind::RmsNorm | LogicalOpKind::Attention,
                DType::FP32 | DType::FP16
            )
        )
    }

    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        _ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if a.len() != m.saturating_mul(k) || b.len() != k.saturating_mul(n) {
            return Err(CoreError::InvalidLayout("Vulkan matmul_f32 shape mismatch"));
        }
        let mut out = vec![0.0_f32; m.saturating_mul(n)];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f32;
                for p in 0..k {
                    acc = a[i * k + p].mul_add(b[p * n + j], acc);
                }
                out[i * n + j] = acc;
            }
        }
        self.host_reference_ops.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        w: &[f32],
        eps: f32,
        h: usize,
        _ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if h == 0 || w.len() != h || !x.len().is_multiple_of(h) {
            return Err(CoreError::InvalidLayout(
                "Vulkan rmsnorm_f32 shape mismatch",
            ));
        }
        let rows = x.len() / h;
        let mut out = vec![0.0_f32; x.len()];
        for r in 0..rows {
            let row = &x[r * h..(r + 1) * h];
            let mut sq = 0.0_f32;
            for &v in row {
                sq = v.mul_add(v, sq);
            }
            let inv_rms = 1.0_f32 / (sq / (h as f32) + eps).sqrt();
            let dst = &mut out[r * h..(r + 1) * h];
            for i in 0..h {
                dst[i] = row[i] * inv_rms * w[i];
            }
        }
        self.host_reference_ops.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }
}

fn vk_ggml_row_bytes(ggml_type: u32, in_dim: usize) -> CoreResult<usize> {
    let (blk_elems, blk_bytes) = match ggml_type {
        0 => (1_usize, 4_usize),      // F32
        10 => (256_usize, 84_usize),  // Q2_K
        12 => (256_usize, 144_usize), // Q4_K
        _ => {
            return Err(CoreError::Unsupported(
                "Vulkan compute quant kernel supports F32, Q2_K, and Q4_K",
            ));
        }
    };
    if !in_dim.is_multiple_of(blk_elems) {
        return Err(CoreError::InvalidLayout(
            "in_dim not divisible by GGML block size",
        ));
    }
    (in_dim / blk_elems)
        .checked_mul(blk_bytes)
        .ok_or(CoreError::InvalidLayout("row byte size overflow"))
}

fn vk_gemv_quant(
    ggml_type: u32,
    raw: &[u8],
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
) -> CoreResult<Vec<f32>> {
    if x.len() != in_dim {
        return Err(CoreError::InvalidLayout("Vulkan GEMV x length mismatch"));
    }
    let row_bytes = vk_ggml_row_bytes(ggml_type, in_dim)?;
    if raw.len() != row_bytes.saturating_mul(out_dim) {
        return Err(CoreError::ArtifactCorrupted(
            "Vulkan GEMV weight buffer byte length mismatch",
        ));
    }
    let mut out = vec![0.0_f32; out_dim];
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        *dst = match ggml_type {
            0 => row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(x.iter())
                .fold(0.0_f32, |acc, (b, &xv)| {
                    f32::from_le_bytes(*b).mul_add(xv, acc)
                }),
            10 => dot_q2_k_vk(row, x),
            12 => dot_q4_k_vk(row, x),
            _ => unreachable!(),
        };
    }
    Ok(out)
}

fn get_scale_min_k4_vk(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dot_q4_k_vk(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.as_chunks::<144>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xb = &x[b * 256..(b + 1) * 256];
        let mut is = 0_usize;
        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4_vk(is, scales);
            let (sc2, m2) = get_scale_min_k4_vk(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            let q = &qs[c * 32..(c + 1) * 32];
            let mut sq1 = 0.0_f32;
            let mut sx1 = 0.0_f32;
            let mut sq2 = 0.0_f32;
            let mut sx2 = 0.0_f32;
            for l in 0..32 {
                let xv1 = xb[c * 64 + l];
                let xv2 = xb[c * 64 + 32 + l];
                sq1 = f32::from(q[l] & 0x0f).mul_add(xv1, sq1);
                sx1 += xv1;
                sq2 = f32::from(q[l] >> 4).mul_add(xv2, sq2);
                sx2 += xv2;
            }
            total += d1.mul_add(sq1, -min1 * sx1) + d2.mul_add(sq2, -min2 * sx2);
            is += 2;
        }
    }
    total
}

fn dot_q2_k_vk(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (b, blk) in row.as_chunks::<84>().0.iter().enumerate() {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let xb = &x[b * 256..(b + 1) * 256];
        let mut is = 0_usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let base = half * 128 + j * 32;
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * f32::from(sc0 & 0x0f);
                let ml0 = dmin * f32::from(sc0 >> 4);
                let mut sq0 = 0.0_f32;
                let mut sx0 = 0.0_f32;
                for l in 0..16 {
                    let xv = xb[base + l];
                    sq0 = f32::from((q[l] >> shift) & 3).mul_add(xv, sq0);
                    sx0 += xv;
                }
                total += dl0.mul_add(sq0, -ml0 * sx0);

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * f32::from(sc1 & 0x0f);
                let ml1 = dmin * f32::from(sc1 >> 4);
                let mut sq1 = 0.0_f32;
                let mut sx1 = 0.0_f32;
                for l in 0..16 {
                    let xv = xb[base + 16 + l];
                    sq1 = f32::from((q[16 + l] >> shift) & 3).mul_add(xv, sq1);
                    sx1 += xv;
                }
                total += dl1.mul_add(sq1, -ml1 * sx1);
            }
        }
    }
    total
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn f32_matrix_bytes(val: f32, in_dim: usize, out_dim: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(in_dim * out_dim * 4);
        for _ in 0..(in_dim * out_dim) {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn t_a3_07_vulkan_pos() {
        let in_dim = 4;
        let out_dim = 2;
        let mut map = VulkanDeviceExpertMap::new(2, 0, in_dim, out_dim).unwrap();
        let w_v1 = f32_matrix_bytes(1.0, in_dim, out_dim);
        let w_v2 = f32_matrix_bytes(3.0, in_dim, out_dim);
        let x = [1.0_f32, 1.0, 1.0, 1.0];

        // 1) Same (layer, expert, projection) and same shape, different model_content_digest
        //    MUST cold-miss cleanly without stale weight aliasing!
        let k_v1 = ExpertSlotKey::new([0x11; 32], [0xaa; 32], "tenant-a", 0, 7, 1).with_snapshot(1);
        let k_v2 = ExpertSlotKey::new([0x22; 32], [0xaa; 32], "tenant-a", 0, 7, 1).with_snapshot(2);
        let k_surg =
            ExpertSlotKey::new([0x11; 32], [0xbb; 32], "tenant-a", 0, 7, 1).with_snapshot(1);
        let k_dom =
            ExpertSlotKey::new([0x11; 32], [0xaa; 32], "tenant-b", 0, 7, 1).with_snapshot(1);

        let lease_old = map.bind_and_pin_key(k_v1.clone(), &w_v1).unwrap();
        assert_eq!(map.bind_uploads, 1);
        assert_eq!(map.bind_hits, 0);

        // Old request holds old generation while new request binds new content digest into slot 1.
        let lease_new = map.bind_and_pin_key(k_v2.clone(), &w_v2).unwrap();
        assert_eq!(map.bind_uploads, 2);
        assert_eq!(map.bind_hits, 0);
        assert_ne!(lease_old.slot_id, lease_new.slot_id);
        assert_ne!(lease_old.key_digest, lease_new.key_digest);

        // Memory pressure while both leases are active MUST defer reclaim; old request still
        // reads its exact old-generation weights!
        let (reclaimed_now, deferred) = map.notify_memory_pressure();
        assert_eq!(reclaimed_now, 0);
        assert_eq!(deferred, 2);
        assert_eq!(
            map.read_slot_with_lease(lease_old).unwrap(),
            w_v1.as_slice()
        );
        assert_eq!(
            map.read_slot_with_lease(lease_new).unwrap(),
            w_v2.as_slice()
        );

        // Retiring both leases completes deferred reclaim cleanly.
        map.retire_with_lease(lease_old).unwrap();
        map.retire_with_lease(lease_new).unwrap();
        assert_eq!(map.active_in_flight_leases(), 0);
        assert_eq!(map.resident_slot_count(), 0);
        assert_eq!(map.completed_reclaims, 2);

        // Distinct surgery_map_digest and isolation_domain also cold-miss cleanly and compute exact values.
        let out_v1 = map
            .execute_grouped_top_k_keys(&[(k_v1.clone(), &w_v1, 1.0)], &x)
            .unwrap();
        let out_surg = map
            .execute_grouped_top_k_keys(&[(k_surg, &w_v2, 1.0)], &x)
            .unwrap();
        assert!((out_v1[0] - 4.0).abs() < 1e-5);
        assert!((out_surg[0] - 12.0).abs() < 1e-5);
        let uploads_before_dom = map.bind_uploads;
        let lease_dom = map.bind_and_pin_key(k_dom, &w_v1).unwrap();
        assert_eq!(map.bind_uploads, uploads_before_dom + 1);
        map.retire_with_lease(lease_dom).unwrap();
        assert_eq!(map.active_in_flight_leases(), 0);
    }

    #[test]
    fn t_a3_07_vulkan_neg() {
        let in_dim = 4;
        let out_dim = 2;
        let mut map = VulkanDeviceExpertMap::new(2, 0, in_dim, out_dim).unwrap();
        let good = f32_matrix_bytes(2.0, in_dim, out_dim);
        let good_b = f32_matrix_bytes(5.0, in_dim, out_dim);
        let bad_len = vec![0_u8; 4];

        let k0 = ExpertSlotKey::new([0x01; 32], [0x10; 32], "dom-0", 0, 1, 0);
        let k1 = ExpertSlotKey::new([0x02; 32], [0x10; 32], "dom-0", 0, 2, 0);
        let k2 = ExpertSlotKey::new([0x03; 32], [0x10; 32], "dom-0", 0, 3, 0);

        // 1) Partial batch failure (bad payload length on item 1) MUST leak ZERO slots
        //    and an immediate valid 2-slot retry MUST succeed (no ResourceExhausted)!
        let err = map
            .pin_batch_atomic(&[(k0.clone(), &good), (k1.clone(), &bad_len)])
            .unwrap_err();
        assert!(matches!(err, CoreError::InvalidLayout(_)));
        assert_eq!(map.active_in_flight_leases(), 0);
        assert_eq!(map.resident_slot_count(), 0);

        let leases = map
            .pin_batch_atomic(&[(k0.clone(), &good), (k1.clone(), &good_b)])
            .unwrap();
        assert_eq!(leases.len(), 2);
        assert_eq!(map.active_in_flight_leases(), 2);
        map.retire_batch_with_leases(&leases).unwrap();
        assert_eq!(map.active_in_flight_leases(), 0);

        // 2) Mid-batch ResourceExhausted (3 distinct items for 2-slot map) rolls back all partial pins!
        let err_oom = map
            .pin_batch_atomic(&[
                (k0.clone(), &good),
                (k1.clone(), &good_b),
                (k2.clone(), &good),
            ])
            .unwrap_err();
        assert!(matches!(err_oom, CoreError::ResourceExhausted(_)));
        assert_eq!(map.active_in_flight_leases(), 0);
        // Immediate 2-item retry still succeeds!
        let retry = map
            .pin_batch_atomic(&[(k0.clone(), &good), (k2.clone(), &good_b)])
            .unwrap();
        map.retire_batch_with_leases(&retry).unwrap();
        assert_eq!(map.active_in_flight_leases(), 0);

        // 3) Stale & duplicate generation-2 retire MUST NOT evict or release a generation-3 slot!
        let mut single = VulkanDeviceExpertMap::new(1, 0, in_dim, out_dim).unwrap();
        let tok_gen2 = single.bind_and_pin_key(k0.clone(), &good).unwrap();
        assert_eq!(tok_gen2.slot_id, 0);
        assert_eq!(tok_gen2.generation, 2);

        // Retire generation 2 cleanly once, then rebind slot 0 to k1 (generation 3).
        single.retire_with_lease(tok_gen2).unwrap();
        let tok_gen3 = single.bind_and_pin_key(k1.clone(), &good_b).unwrap();
        assert_eq!(tok_gen3.slot_id, 0);
        assert_eq!(tok_gen3.generation, 3);

        // Arm pending_reclaim on generation 3 so any accidental decrement to 0 would immediately evict it!
        let (rec_now, deferred) = single.notify_memory_pressure();
        assert_eq!(rec_now, 0);
        assert_eq!(deferred, 1);

        // Late / duplicate retire for generation 2 MUST fail with StaleSnapshot and leave gen 3 untouched!
        let stale_err = single.retire_with_lease(tok_gen2).unwrap_err();
        assert_eq!(
            stale_err.compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(single.rejected_stale_retires(), 1);
        assert_eq!(single.active_in_flight_leases(), 1);
        assert_eq!(single.slot_generation(0), Some(3));
        assert_eq!(single.slot_key(0), Some(&k1));
        assert_eq!(
            single.read_slot_with_lease(tok_gen3).unwrap(),
            good_b.as_slice()
        );

        // Reading with stale gen-2 lease is also rejected.
        assert_eq!(
            single
                .read_slot_with_lease(tok_gen2)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );

        // Retiring the real gen-3 lease releases and completes the deferred reclaim cleanly.
        single.retire_with_lease(tok_gen3).unwrap();
        assert_eq!(single.active_in_flight_leases(), 0);
        assert_eq!(single.resident_slot_count(), 0);

        // Duplicate retire of gen-3 token is also rejected cleanly.
        assert_eq!(
            single
                .retire_with_lease(tok_gen3)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(single.rejected_stale_retires(), 2);
    }
}
