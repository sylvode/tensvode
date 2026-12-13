//! Vulkan 1.3 compute runtime: ICD discovery, dispatch grid planner, bounded
//! `VulkanDeviceExpertMap`, and verified `VulkanComputeBackend` implementing `ComputeBackend`
//! plus quantized `Q4_K`/`Q2_K` GEMV, MoE Top-K, and online-softmax GQA decode attention.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes,
};
use tensvode_core_dtype::{DType, f16_to_f32};
use tensvode_core_error::{CoreError, CoreResult};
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

/// Logical identity of one expert weight matrix in [`VulkanDeviceExpertMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VulkanExpertKey {
    pub layer_idx: usize,
    pub expert_id: u32,
    pub proj_tag: u8,
}

/// Bound physical slot inside [`VulkanDeviceExpertMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanSlotBinding {
    pub key: VulkanExpertKey,
    pub physical_slot: u32,
    pub generation: u64,
}

struct VkSlotMeta {
    key: Option<VulkanExpertKey>,
    generation: u64,
    in_flight: usize,
    pending_reclaim: bool,
    lru_tick: u64,
}

/// Bounded Vulkan physical expert slot table (`0..max_slots`) with frozen submission pinning,
/// grouped `max_slots < top_k` execution, and deferred memory-pressure reclaim.
pub struct VulkanDeviceExpertMap {
    max_slots: usize,
    slot_stride_bytes: usize,
    ggml_type: u32,
    in_dim: usize,
    out_dim: usize,
    slab: Vec<u8>,
    slots: Vec<VkSlotMeta>,
    key_to_slot: BTreeMap<VulkanExpertKey, usize>,
    clock: u64,
    pub bind_hits: u64,
    pub bind_uploads: u64,
    pub deferred_reclaims: u64,
    pub completed_reclaims: u64,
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
                generation: 1,
                in_flight: 0,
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
            bind_hits: 0,
            bind_uploads: 0,
            deferred_reclaims: 0,
            completed_reclaims: 0,
        })
    }

    #[must_use]
    pub fn resident_slot_count(&self) -> usize {
        self.key_to_slot.len()
    }

    pub fn bind_and_pin(
        &mut self,
        key: VulkanExpertKey,
        raw: &[u8],
    ) -> CoreResult<VulkanSlotBinding> {
        if raw.len() != self.slot_stride_bytes {
            return Err(CoreError::InvalidLayout(
                "VulkanDeviceExpertMap expert payload length mismatch",
            ));
        }
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        if let Some(&idx) = self.key_to_slot.get(&key) {
            let slot = &mut self.slots[idx];
            slot.lru_tick = tick;
            slot.pending_reclaim = false;
            slot.in_flight = slot.in_flight.saturating_add(1);
            self.bind_hits = self.bind_hits.saturating_add(1);
            return Ok(VulkanSlotBinding {
                key,
                physical_slot: idx as u32,
                generation: slot.generation,
            });
        }

        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.in_flight == 0)
            .min_by_key(|(_, s)| (s.key.is_some(), s.lru_tick))
            .map(|(i, _)| i)
            .ok_or(CoreError::ResourceExhausted(
                "all VulkanDeviceExpertMap physical slots are pinned in-flight",
            ))?;

        if let Some(old_k) = self.slots[victim].key.take() {
            self.key_to_slot.remove(&old_k);
        }
        let off = victim * self.slot_stride_bytes;
        self.slab[off..off + self.slot_stride_bytes].copy_from_slice(raw);
        let slot = &mut self.slots[victim];
        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.key = Some(key);
        slot.lru_tick = tick;
        slot.pending_reclaim = false;
        slot.in_flight = 1;
        let slot_gen = slot.generation;
        self.key_to_slot.insert(key, victim);
        self.bind_uploads = self.bind_uploads.saturating_add(1);
        Ok(VulkanSlotBinding {
            key,
            physical_slot: victim as u32,
            generation: slot_gen,
        })
    }

    pub fn retire_bindings(&mut self, bindings: &[VulkanSlotBinding]) {
        let mut to_reclaim = Vec::new();
        for b in bindings {
            let idx = b.physical_slot as usize;
            if let Some(slot) = self.slots.get_mut(idx) {
                slot.in_flight = slot.in_flight.saturating_sub(1);
                if slot.in_flight == 0 && slot.pending_reclaim {
                    to_reclaim.push(idx);
                }
            }
        }
        for idx in to_reclaim {
            self.reclaim_slot_now(idx);
        }
    }

    pub fn notify_memory_pressure(&mut self) -> (usize, usize) {
        let mut reclaimed = 0_usize;
        let mut deferred = 0_usize;
        for idx in 0..self.slots.len() {
            if self.slots[idx].key.is_none() {
                continue;
            }
            if self.slots[idx].in_flight == 0 {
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
        slot.pending_reclaim = false;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.completed_reclaims = self.completed_reclaims.saturating_add(1);
    }

    /// Executes an arbitrary `top_k` expert list in bounded groups of `<= max_slots` experts.
    pub fn execute_grouped_top_k(
        &mut self,
        experts: &[(VulkanExpertKey, &[u8], f32)],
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
            let mut pinned = Vec::with_capacity(chunk.len());
            for &(key, raw, _) in chunk {
                pinned.push(self.bind_and_pin(key, raw)?);
            }
            let res = (|| -> CoreResult<()> {
                for (b, &(_, _, w)) in pinned.iter().zip(chunk.iter()) {
                    let off = (b.physical_slot as usize) * self.slot_stride_bytes;
                    let slice = &self.slab[off..off + self.slot_stride_bytes];
                    let part = vk_gemv_quant(self.ggml_type, slice, self.in_dim, self.out_dim, x)?;
                    for (dst, &val) in acc.iter_mut().zip(part.iter()) {
                        *dst = w.mul_add(val, *dst);
                    }
                }
                Ok(())
            })();
            self.retire_bindings(&pinned);
            res?;
        }
        Ok(acc)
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
        if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 || head_dim == 0 {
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
        if h == 0 || w.len() != h || x.len() % h != 0 {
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
    if in_dim % blk_elems != 0 {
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
                .chunks_exact(4)
                .zip(x.iter())
                .fold(0.0_f32, |acc, (b, &xv)| {
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]).mul_add(xv, acc)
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
    for (b, blk) in row.chunks_exact(144).enumerate() {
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
    for (b, blk) in row.chunks_exact(84).enumerate() {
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
