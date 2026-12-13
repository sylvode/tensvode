//! Bounded device-side expert address translation and submission-lease manager
//! (`DeviceExpertMap`, Audit Work Package E / T05).
//!
//! Translates logical `(layer_idx, expert_id)` identifiers into physical slots
//! `0..max_slots` inside a bounded device-visible slab buffer, freezes the active
//! slot mapping table before GPU submission, holds per-slot submission leases
//! until device completion, and supports grouped execution when `max_slots < top_k`.

use std::collections::BTreeMap;

use tensvode_core_error::{CoreError, CoreResult};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use crate::metal_iq4_gpu::imp::{
    MoeQuantKind as Iq4MoeKind, SharedMetalSlabBuffer,
    exec_moe_top_k_gemv_on_buffer as exec_iq4_moe_on_buffer,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use crate::metal_kquant_gpu::imp::exec_moe_top_k_gemv_q5_k_on_buffer;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use crate::metal_q3k_gpu::imp::{
    Q23KKind, exec_moe_top_k_gemv_on_buffer as exec_q23k_moe_on_buffer,
};

const GGML_F32: u32 = 0;
const GGML_Q4_0: u32 = 2;
const GGML_Q8_0: u32 = 8;
const GGML_Q2_K: u32 = 10;
const GGML_Q3_K: u32 = 11;
const GGML_Q4_K: u32 = 12;
const GGML_Q5_K: u32 = 13;
const GGML_Q6_K: u32 = 14;
const GGML_IQ4_XS: u32 = 23;

fn ggml_row_bytes(ggml_type: u32, in_dim: usize) -> CoreResult<usize> {
    let (blk_elems, blk_bytes) = match ggml_type {
        GGML_F32 => (1_usize, 4_usize),
        GGML_Q4_0 => (32, 18),
        GGML_Q8_0 => (32, 34),
        GGML_Q2_K => (256, 84),
        GGML_Q3_K => (256, 110),
        GGML_Q4_K => (256, 144),
        GGML_Q5_K => (256, 176),
        GGML_Q6_K => (256, 210),
        GGML_IQ4_XS => (256, 136),
        _ => {
            return Err(CoreError::Unsupported(
                "unsupported GGML quantization type in DeviceExpertMap",
            ));
        }
    };
    if in_dim % blk_elems != 0 {
        return Err(CoreError::InvalidLayout(
            "DeviceExpertMap in_dim not divisible by quantization block size",
        ));
    }
    (in_dim / blk_elems)
        .checked_mul(blk_bytes)
        .ok_or(CoreError::InvalidLayout(
            "DeviceExpertMap row byte length overflow",
        ))
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let v = (mant as f32) * (2.0_f32).powi(-24);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
    }
}

fn dot_q2_k_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(84).enumerate() {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let base_x = blk_idx * 256;
        let mut is = 0_usize;
        for chunk in 0..2 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let mut shift = 0_u8;
            for j in 0..4 {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * f32::from(sc0 & 0x0F);
                let ml0 = dmin * f32::from(sc0 >> 4);
                let x_off0 = base_x + chunk * 128 + j * 32;
                for l in 0..16 {
                    let w = dl0 * f32::from((q[l] >> shift) & 3) - ml0;
                    acc = w.mul_add(x[x_off0 + l], acc);
                }
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * f32::from(sc1 & 0x0F);
                let ml1 = dmin * f32::from(sc1 >> 4);
                for l in 0..16 {
                    let w = dl1 * f32::from((q[16 + l] >> shift) & 3) - ml1;
                    acc = w.mul_add(x[x_off0 + 16 + l], acc);
                }
                shift += 2;
            }
        }
    }
    acc
}

fn dot_f32_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    row_bytes
        .chunks_exact(4)
        .zip(x.iter())
        .fold(0.0_f32, |acc, (b, &xv)| {
            let w = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            w.mul_add(xv, acc)
        })
}

/// Logical identity of one expert matrix (one projection of one expert in one layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceExpertKey {
    pub model_fingerprint: u64,
    pub layer_idx: usize,
    pub expert_id: u32,
    pub proj_tag: u8,
}

/// Frozen translation entry bound for the lifetime of one device command submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrozenSlotBinding {
    pub logical_key: DeviceExpertKey,
    pub physical_slot: u32,
    pub generation: u64,
}

/// Immutable per-submission mapping table pinning physical device slots until completion.
#[derive(Clone, Debug)]
pub struct FrozenDeviceSubmission {
    pub submission_id: u64,
    pub bindings: Vec<FrozenSlotBinding>,
    pub weights: Vec<f32>,
}

/// Counters tracking device slot mapping, grouped execution, and deferred reclaim safety.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceExpertMapStats {
    pub bind_hits: u64,
    pub bind_uploads: u64,
    pub submissions_started: u64,
    pub submissions_retired: u64,
    pub metal_gpu_dispatches: u64,
    pub cpu_fallback_dispatches: u64,
    pub deferred_reclaims: u64,
    pub completed_reclaims: u64,
}

struct DeviceSlotMeta {
    key: Option<DeviceExpertKey>,
    generation: u64,
    in_flight_submissions: usize,
    pending_reclaim: bool,
    lru_tick: u64,
}

impl DeviceSlotMeta {
    const fn empty() -> Self {
        Self {
            key: None,
            generation: 1,
            in_flight_submissions: 0,
            pending_reclaim: false,
            lru_tick: 0,
        }
    }
}

/// Bounded physical device expert slab translating logical expert IDs to compact
/// `0..max_slots` local indices so fused Metal K-quant MoE kernels never index out of bounds.
pub struct DeviceExpertMap {
    max_slots: usize,
    slot_stride_bytes: usize,
    ggml_type: u32,
    in_dim: usize,
    out_dim: usize,
    /// Persistent unified-memory Metal slab (`StorageModeShared`) when running on Apple GPU.
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    metal_slab: Option<SharedMetalSlabBuffer>,
    /// Contiguous bounded host slab buffer (only allocated when `metal_slab` is absent).
    slab_bytes: Vec<u8>,
    slots: Vec<DeviceSlotMeta>,
    key_to_slot: BTreeMap<DeviceExpertKey, usize>,
    next_submission_id: u64,
    clock: u64,
    pressure_active: bool,
    stats: DeviceExpertMapStats,
}

impl DeviceExpertMap {
    /// Allocates a bounded device expert map holding at most `max_slots >= 1` physical experts.
    pub fn new(
        max_slots: usize,
        ggml_type: u32,
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Self> {
        if max_slots == 0 || in_dim == 0 || out_dim == 0 {
            return Err(CoreError::Config(
                "DeviceExpertMap requires max_slots >= 1 and non-zero dimensions",
            ));
        }
        let row_bytes = ggml_row_bytes(ggml_type, in_dim)?;
        let slot_stride_bytes = row_bytes
            .checked_mul(out_dim)
            .ok_or(CoreError::InvalidLayout(
                "DeviceExpertMap slot_stride_bytes overflow",
            ))?;
        let total_bytes =
            slot_stride_bytes
                .checked_mul(max_slots)
                .ok_or(CoreError::InvalidLayout(
                    "DeviceExpertMap total slab size overflow",
                ))?;
        let mut slots = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            slots.push(DeviceSlotMeta::empty());
        }

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        let metal_slab = if matches!(
            ggml_type,
            GGML_Q2_K | GGML_Q3_K | GGML_Q4_K | GGML_Q5_K | GGML_Q6_K | GGML_IQ4_XS
        ) {
            SharedMetalSlabBuffer::alloc(total_bytes).ok()
        } else {
            None
        };

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        let slab_bytes = if metal_slab.is_some() {
            Vec::new()
        } else {
            vec![0_u8; total_bytes]
        };
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        let slab_bytes = vec![0_u8; total_bytes];

        Ok(Self {
            max_slots,
            slot_stride_bytes,
            ggml_type,
            in_dim,
            out_dim,
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            metal_slab,
            slab_bytes,
            slots,
            key_to_slot: BTreeMap::new(),
            next_submission_id: 1,
            clock: 0,
            pressure_active: false,
            stats: DeviceExpertMapStats::default(),
        })
    }

    /// Returns `true` if this map's quantization format and dimensions match `(ggml_type, in_dim, out_dim)`.
    #[must_use]
    pub const fn matches_shape(&self, ggml_type: u32, in_dim: usize, out_dim: usize) -> bool {
        self.ggml_type == ggml_type && self.in_dim == in_dim && self.out_dim == out_dim
    }

    /// Returns `true` when backed by a persistent Apple Silicon `StorageModeShared` `MTLBuffer`.
    #[must_use]
    pub fn has_persistent_metal_slab(&self) -> bool {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            self.metal_slab.is_some()
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        {
            false
        }
    }

    #[must_use]
    pub const fn max_slots(&self) -> usize {
        self.max_slots
    }

    #[must_use]
    pub const fn slot_stride_bytes(&self) -> usize {
        self.slot_stride_bytes
    }

    #[must_use]
    pub fn slab_byte_capacity(&self) -> usize {
        self.slab_bytes.len()
    }

    #[must_use]
    pub const fn stats(&self) -> DeviceExpertMapStats {
        self.stats
    }

    #[must_use]
    pub fn active_in_flight_leases(&self) -> usize {
        self.slots.iter().map(|s| s.in_flight_submissions).sum()
    }

    #[must_use]
    pub fn resident_slot_count(&self) -> usize {
        self.key_to_slot.len()
    }

    /// Binds `key` to a physical slot `0..max_slots`, uploading `raw_expert_bytes` if not yet
    /// present. Refuses to evict any slot with `in_flight_submissions > 0`.
    pub fn bind_expert(
        &mut self,
        key: DeviceExpertKey,
        raw_expert_bytes: &[u8],
    ) -> CoreResult<FrozenSlotBinding> {
        if raw_expert_bytes.len() != self.slot_stride_bytes {
            return Err(CoreError::InvalidLayout(
                "DeviceExpertMap raw_expert_bytes length does not match slot_stride_bytes",
            ));
        }
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;

        if let Some(&slot_idx) = self.key_to_slot.get(&key) {
            let slot = &mut self.slots[slot_idx];
            slot.lru_tick = tick;
            slot.pending_reclaim = false;
            self.stats.bind_hits = self.stats.bind_hits.saturating_add(1);
            return Ok(FrozenSlotBinding {
                logical_key: key,
                physical_slot: slot_idx as u32,
                generation: slot.generation,
            });
        }

        let victim_idx = self.find_free_or_evictable_slot()?;
        if let Some(old_key) = self.slots[victim_idx].key.take() {
            self.key_to_slot.remove(&old_key);
        }
        let dst_start = victim_idx * self.slot_stride_bytes;
        let dst_end = dst_start + self.slot_stride_bytes;
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        if let Some(ref mut metal_slab) = self.metal_slab {
            metal_slab.write_at(dst_start, raw_expert_bytes)?;
        } else {
            self.slab_bytes[dst_start..dst_end].copy_from_slice(raw_expert_bytes);
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        {
            self.slab_bytes[dst_start..dst_end].copy_from_slice(raw_expert_bytes);
        }

        let slot = &mut self.slots[victim_idx];
        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.key = Some(key);
        slot.pending_reclaim = false;
        slot.lru_tick = tick;
        let slot_gen = slot.generation;
        self.key_to_slot.insert(key, victim_idx);
        self.stats.bind_uploads = self.stats.bind_uploads.saturating_add(1);

        Ok(FrozenSlotBinding {
            logical_key: key,
            physical_slot: victim_idx as u32,
            generation: slot_gen,
        })
    }

    /// Freezes a verified mapping table for one submission, pinning every referenced physical
    /// slot until `retire_submission` is called after device completion.
    pub fn freeze_submission(
        &mut self,
        bindings: Vec<FrozenSlotBinding>,
        weights: Vec<f32>,
    ) -> CoreResult<FrozenDeviceSubmission> {
        if bindings.len() != weights.len() {
            return Err(CoreError::InvalidLayout(
                "freeze_submission bindings and weights length mismatch",
            ));
        }
        for b in &bindings {
            let idx = b.physical_slot as usize;
            let slot = self
                .slots
                .get(idx)
                .ok_or(CoreError::InvalidLayout("physical_slot out of range"))?;
            if slot.generation != b.generation || slot.key != Some(b.logical_key) {
                return Err(CoreError::InvalidLayout(
                    "stale binding generation on freeze_submission",
                ));
            }
        }
        for b in &bindings {
            let slot = &mut self.slots[b.physical_slot as usize];
            slot.in_flight_submissions = slot.in_flight_submissions.saturating_add(1);
        }
        let submission_id = self.next_submission_id;
        self.next_submission_id = self.next_submission_id.saturating_add(1);
        self.stats.submissions_started = self.stats.submissions_started.saturating_add(1);
        Ok(FrozenDeviceSubmission {
            submission_id,
            bindings,
            weights,
        })
    }

    /// Executes a frozen submission using compact physical slot IDs `0..max_slots`.
    /// Dispatches real Apple Silicon Metal fused K-quant kernels (`Q2_K`, `Q3_K`, `Q4_K`,
    /// `Q5_K`, `Q6_K`, `IQ4_XS`) when available, falling back to exact CPU dequantization.
    pub fn execute_frozen_submission(
        &mut self,
        submission: &FrozenDeviceSubmission,
        x: &[f32],
    ) -> CoreResult<(Vec<f32>, bool)> {
        if x.len() != self.in_dim {
            return Err(CoreError::InvalidLayout(
                "DeviceExpertMap input vector length mismatch",
            ));
        }
        if submission.bindings.is_empty() {
            return Ok((vec![0.0_f32; self.out_dim], false));
        }
        let local_ids: Vec<u32> = submission
            .bindings
            .iter()
            .map(|b| b.physical_slot)
            .collect();
        for (&local_id, b) in local_ids.iter().zip(submission.bindings.iter()) {
            let slot = self
                .slots
                .get(local_id as usize)
                .ok_or(CoreError::InvalidLayout(
                    "DeviceExpertMap local_id out of bounds",
                ))?;
            if slot.generation != b.generation || slot.in_flight_submissions == 0 {
                return Err(CoreError::InvalidLayout(
                    "DeviceExpertMap submission binding is not pinned",
                ));
            }
        }

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        if let Some(ref metal_slab) = self.metal_slab {
            let gpu_res = match self.ggml_type {
                GGML_Q2_K => Some(exec_q23k_moe_on_buffer(
                    Q23KKind::Q2K,
                    x,
                    metal_slab,
                    self.max_slots,
                    &local_ids,
                    &submission.weights,
                    self.in_dim,
                    self.out_dim,
                )),
                GGML_Q3_K => Some(exec_q23k_moe_on_buffer(
                    Q23KKind::Q3K,
                    x,
                    metal_slab,
                    self.max_slots,
                    &local_ids,
                    &submission.weights,
                    self.in_dim,
                    self.out_dim,
                )),
                GGML_Q4_K => Some(exec_iq4_moe_on_buffer(
                    Iq4MoeKind::Q4K,
                    x,
                    metal_slab,
                    self.max_slots,
                    &local_ids,
                    &submission.weights,
                    self.in_dim,
                    self.out_dim,
                )),
                GGML_Q5_K => Some(exec_moe_top_k_gemv_q5_k_on_buffer(
                    x,
                    metal_slab,
                    self.max_slots,
                    &local_ids,
                    &submission.weights,
                    self.in_dim,
                    self.out_dim,
                )),
                GGML_Q6_K => Some(exec_iq4_moe_on_buffer(
                    Iq4MoeKind::Q6K,
                    x,
                    metal_slab,
                    self.max_slots,
                    &local_ids,
                    &submission.weights,
                    self.in_dim,
                    self.out_dim,
                )),
                GGML_IQ4_XS => Some(exec_iq4_moe_on_buffer(
                    Iq4MoeKind::Iq4Xs,
                    x,
                    metal_slab,
                    self.max_slots,
                    &local_ids,
                    &submission.weights,
                    self.in_dim,
                    self.out_dim,
                )),
                _ => None,
            };
            if let Some(Ok(out)) = gpu_res {
                self.stats.metal_gpu_dispatches = self.stats.metal_gpu_dispatches.saturating_add(1);
                return Ok((out, true));
            }
        }

        // Exact CPU fallback over the bounded physical slot slab (F32 & Q2_K portable path).
        let row_bytes = ggml_row_bytes(self.ggml_type, self.in_dim)?;
        let mut out = vec![0.0_f32; self.out_dim];
        for (&local_id, &w) in local_ids.iter().zip(submission.weights.iter()) {
            if w == 0.0 {
                continue;
            }
            let base = (local_id as usize) * self.slot_stride_bytes;
            let expert_slice = &self.slab_bytes[base..base + self.slot_stride_bytes];
            for (row_idx, dst) in out.iter_mut().enumerate() {
                let row_slice = &expert_slice[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                let dot = match self.ggml_type {
                    GGML_F32 => dot_f32_row(row_slice, x),
                    GGML_Q2_K => dot_q2_k_row(row_slice, x),
                    _ => {
                        return Err(CoreError::Unsupported(
                            "CPU fallback in DeviceExpertMap supports F32/Q2_K; enable metal feature for K-quant GPU dispatch",
                        ));
                    }
                };
                *dst = w.mul_add(dot, *dst);
            }
        }
        self.stats.cpu_fallback_dispatches = self.stats.cpu_fallback_dispatches.saturating_add(1);
        Ok((out, false))
    }

    /// Retires a completed submission, releasing physical slot leases and completing any
    /// memory-pressure reclaims that were safely deferred while GPU work was in flight (`T05`).
    pub fn retire_submission(&mut self, submission: FrozenDeviceSubmission) {
        for b in submission.bindings {
            let idx = b.physical_slot as usize;
            if let Some(slot) = self.slots.get_mut(idx) {
                if slot.generation == b.generation {
                    slot.in_flight_submissions = slot.in_flight_submissions.saturating_sub(1);
                    if slot.in_flight_submissions == 0 && slot.pending_reclaim {
                        self.reclaim_slot_now(idx);
                    }
                }
            }
        }
        self.stats.submissions_retired = self.stats.submissions_retired.saturating_add(1);
    }

    /// Handles OS memory pressure / background / cancel notifications (`T05`):
    /// - Immediately reclaims unpinned slots (`in_flight_submissions == 0`).
    /// - Marks pinned in-flight slots `pending_reclaim = true` without freeing or overwriting
    ///   them until `retire_submission` runs after GPU completion!
    pub fn notify_memory_pressure(&mut self) -> (usize, usize) {
        self.pressure_active = true;
        let mut reclaimed_now = 0_usize;
        let mut deferred = 0_usize;
        for idx in 0..self.slots.len() {
            if self.slots[idx].key.is_none() {
                continue;
            }
            if self.slots[idx].in_flight_submissions == 0 {
                self.reclaim_slot_now(idx);
                reclaimed_now += 1;
            } else {
                self.slots[idx].pending_reclaim = true;
                self.stats.deferred_reclaims = self.stats.deferred_reclaims.saturating_add(1);
                deferred += 1;
            }
        }
        (reclaimed_now, deferred)
    }

    /// Executes an arbitrary `top_k` expert list in bounded groups of `<= max_slots` experts
    /// (including `max_slots == 1`), summing group outputs in deterministic router order.
    pub fn execute_grouped_top_k(
        &mut self,
        experts: &[(DeviceExpertKey, &[u8], f32)],
        x: &[f32],
    ) -> CoreResult<(Vec<f32>, bool)> {
        if experts.is_empty() {
            return Ok((vec![0.0_f32; self.out_dim], false));
        }
        let mut acc = vec![0.0_f32; self.out_dim];
        let mut all_gpu = true;
        let group_size = self.max_slots.max(1);
        for chunk in experts.chunks(group_size) {
            let mut bindings = Vec::with_capacity(chunk.len());
            let mut weights = Vec::with_capacity(chunk.len());
            for &(key, raw, w) in chunk {
                bindings.push(self.bind_expert(key, raw)?);
                weights.push(w);
            }
            let submission = self.freeze_submission(bindings, weights)?;
            let res = self.execute_frozen_submission(&submission, x);
            self.retire_submission(submission);
            let (part, used_gpu) = res?;
            all_gpu &= used_gpu;
            for (dst, &val) in acc.iter_mut().zip(part.iter()) {
                *dst += val;
            }
        }
        Ok((acc, all_gpu))
    }

    /// Executes a single logical expert through the persistent device slab directly into `dst`,
    /// avoiding per-dispatch `MTLBuffer` allocation and full-slab copies.
    pub fn execute_single_expert_into(
        &mut self,
        key: DeviceExpertKey,
        raw: &[u8],
        x: &[f32],
        weight: f32,
        dst: &mut [f32],
    ) -> CoreResult<bool> {
        if dst.len() != self.out_dim {
            return Err(CoreError::InvalidLayout(
                "DeviceExpertMap execute_single_expert_into output length mismatch",
            ));
        }
        let binding = self.bind_expert(key, raw)?;
        let submission = self.freeze_submission(vec![binding], vec![weight])?;
        let res = self.execute_frozen_submission(&submission, x);
        self.retire_submission(submission);
        let (out, used_gpu) = res?;
        dst.copy_from_slice(&out);
        Ok(used_gpu)
    }

    fn reclaim_slot_now(&mut self, idx: usize) {
        if let Some(old_key) = self.slots[idx].key.take() {
            self.key_to_slot.remove(&old_key);
        }
        let start = idx * self.slot_stride_bytes;
        let end = start + self.slot_stride_bytes;
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        if let Some(ref mut metal_slab) = self.metal_slab {
            metal_slab.zero_range(start, self.slot_stride_bytes);
        } else if end <= self.slab_bytes.len() {
            self.slab_bytes[start..end].fill(0);
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        if end <= self.slab_bytes.len() {
            self.slab_bytes[start..end].fill(0);
        }
        let slot = &mut self.slots[idx];
        slot.pending_reclaim = false;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.stats.completed_reclaims = self.stats.completed_reclaims.saturating_add(1);
    }

    fn find_free_or_evictable_slot(&self) -> CoreResult<usize> {
        if let Some((idx, _)) = self
            .slots
            .iter()
            .enumerate()
            .find(|(_, s)| s.key.is_none() && s.in_flight_submissions == 0)
        {
            return Ok(idx);
        }
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.in_flight_submissions == 0)
            .min_by_key(|(_, s)| s.lru_tick)
            .map(|(idx, _)| idx)
            .ok_or(CoreError::ResourceExhausted(
                "DeviceExpertMap has zero evictable slots (all slots pinned by in-flight GPU work)",
            ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t05_device_expert_map_translates_q2k_grouped_and_defers_in_flight_reclaim() {
        // 2 physical slots serving 3 logical Q2_K experts (in_dim=256, out_dim=4 -> 84*4 = 336B/expert).
        let mut map = DeviceExpertMap::new(2, GGML_Q2_K, 256, 4).unwrap();
        let stride = map.slot_stride_bytes();
        assert_eq!(stride, 84 * 4);

        let mut e10 = vec![0_u8; stride];
        let mut e42 = vec![0_u8; stride];
        let mut e99 = vec![0_u8; stride];
        // Set non-zero Q2_K d/dmin f16 bytes & qs so each expert has distinct deterministic weights.
        for row in 0..4 {
            let base = row * 84;
            e10[base..base + 16].fill(0x11);
            e10[base + 16..base + 80].fill(0x55);
            e10[base + 80..base + 82].copy_from_slice(&0x3C00_u16.to_le_bytes()); // d = 1.0
            e42[base..base + 16].fill(0x22);
            e42[base + 16..base + 80].fill(0xAA);
            e42[base + 80..base + 82].copy_from_slice(&0x3800_u16.to_le_bytes()); // d = 0.5
            e99[base..base + 16].fill(0x13);
            e99[base + 16..base + 80].fill(0x33);
            e99[base + 80..base + 82].copy_from_slice(&0x3400_u16.to_le_bytes()); // d = 0.25
        }
        let x: Vec<f32> = (0..256).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();

        let k10 = DeviceExpertKey {
            model_fingerprint: 7,
            layer_idx: 0,
            expert_id: 10,
            proj_tag: 0,
        };
        let k42 = DeviceExpertKey {
            model_fingerprint: 7,
            layer_idx: 0,
            expert_id: 42,
            proj_tag: 0,
        };
        let k99 = DeviceExpertKey {
            model_fingerprint: 7,
            layer_idx: 0,
            expert_id: 99,
            proj_tag: 0,
        };

        // 1) Pin k10 and k42 in flight, trigger memory pressure -> must DEFER reclaim until retire!
        let b10 = map.bind_expert(k10, &e10).unwrap();
        let b42 = map.bind_expert(k42, &e42).unwrap();
        let sub = map
            .freeze_submission(vec![b10, b42], vec![0.6, 0.4])
            .unwrap();
        assert_eq!(map.active_in_flight_leases(), 2);

        let (reclaimed_now, deferred) = map.notify_memory_pressure();
        assert_eq!(reclaimed_now, 0);
        assert_eq!(deferred, 2);
        // Trying to bind k99 while both physical slots are pinned MUST fail safely (no overwrite!).
        assert!(matches!(
            map.bind_expert(k99, &e99),
            Err(CoreError::ResourceExhausted(_))
        ));

        // Execute while pinned (runs real Metal Q2_K GPU kernel on macOS with metal feature!).
        let (out_pinned, used_gpu) = map.execute_frozen_submission(&sub, &x).unwrap();
        assert_eq!(out_pinned.len(), 4);
        assert!(out_pinned.iter().all(|v| v.is_finite()));
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        assert!(used_gpu, "Q2_K DeviceExpertMap should execute on Metal GPU");
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        let _ = used_gpu;

        // Retiring the submission must now execute the deferred reclaims and zero active leases!
        map.retire_submission(sub);
        assert_eq!(map.active_in_flight_leases(), 0);
        assert_eq!(map.resident_slot_count(), 0);
        assert_eq!(map.stats().completed_reclaims, 2);

        // 2) Grouped execution of 3 logical experts through 2-slot map must match CPU reference!
        let (grouped_out, _) = map
            .execute_grouped_top_k(&[(k10, &e10, 0.5), (k42, &e42, 0.3), (k99, &e99, 0.2)], &x)
            .unwrap();
        assert_eq!(map.active_in_flight_leases(), 0);

        let mut cpu_ref = [0.0_f32; 4];
        for (raw, w) in [(&e10, 0.5_f32), (&e42, 0.3_f32), (&e99, 0.2_f32)] {
            for (row, dst) in cpu_ref.iter_mut().enumerate() {
                let dot = dot_q2_k_row(&raw[row * 84..(row + 1) * 84], &x);
                *dst = w.mul_add(dot, *dst);
            }
        }
        for (a, b) in grouped_out.iter().zip(cpu_ref.iter()) {
            assert!(
                (a - b).abs() <= 1e-3,
                "grouped Q2_K DeviceExpertMap mismatch: got={a} ref={b}"
            );
        }
    }
}
