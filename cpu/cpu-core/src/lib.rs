//! `tensvode-cpu-core` — Production CPU `ComputeBackend` with 64-byte/page-aligned managed buffer
//! allocator and monotonic SSA `ValueIdAllocator` for truthful graph capture (`A1.04`).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_backend_buffer::ManagedBuffer;
use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::CoreResult;
use tensvode_core_types::{AllocationId, ByteSize, DeviceId, IsolationDomainId};
use tensvode_cpu_matmul::tiled_matmul_f32;
use tensvode_cpu_simd::{CpuSimdCaps, dispatch_rmsnorm_f32};
use tensvode_cpu_threadpool::CpuWorkerPool;

/// Monotonic SSA value ID allocator tracking live input/output slices so chained ops emit
/// truthful producer-consumer edges without hardcoded or duplicate IDs (`A1.04`).
#[derive(Debug)]
pub struct ValueIdAllocator {
    next_id: AtomicU64,
    slice_to_id: Mutex<BTreeMap<(usize, usize, u64), u64>>,
}

impl Default for ValueIdAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl ValueIdAllocator {
    /// Creates a fresh allocator starting at ValueId `1` (`0` is reserved as invalid).
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            slice_to_id: Mutex::new(BTreeMap::new()),
        }
    }

    /// Allocates the next strictly monotonic non-zero `ValueId`.
    #[must_use]
    pub fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Returns the next `ValueId` that will be handed out without advancing the counter.
    #[must_use]
    pub fn peek_next_id(&self) -> u64 {
        self.next_id.load(Ordering::Relaxed)
    }

    /// Resets the monotonic counter to `1` and clears all tracked slice bindings.
    pub fn reset(&self) {
        if let Ok(mut map) = self.slice_to_id.lock() {
            map.clear();
        }
        self.next_id.store(1, Ordering::Relaxed);
    }

    /// Resolves an existing `ValueId` for `slice` (from a prior producer output or shared root
    /// input) or allocates and records a fresh monotonic `ValueId`.
    #[must_use]
    pub fn resolve_or_alloc_input(&self, slice: &[f32]) -> u64 {
        if slice.is_empty() {
            return self.next_id();
        }
        let key = slice_identity_key(slice);
        if let Ok(mut map) = self.slice_to_id.lock() {
            if let Some(&existing) = map.get(&key) {
                return existing;
            }
            let id = self.next_id();
            map.insert(key, id);
            return id;
        }
        self.next_id()
    }

    /// Allocates a brand-new unique monotonic `ValueId` for an operator output slice and records
    /// its heap identity so downstream consumers automatically link to this producer.
    #[must_use]
    pub fn alloc_output(&self, slice: &[f32]) -> u64 {
        let id = self.next_id();
        if !slice.is_empty() {
            let key = slice_identity_key(slice);
            if let Ok(mut map) = self.slice_to_id.lock() {
                map.insert(key, id);
            }
        }
        id
    }
}

fn slice_identity_key(slice: &[f32]) -> (usize, usize, u64) {
    let ptr = slice.as_ptr() as usize;
    let len = slice.len();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ (len as u64);
    let mix = |h: &mut u64, bits: u32| {
        *h ^= u64::from(bits);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    if len <= 64 {
        for &v in slice {
            mix(&mut hash, v.to_bits());
        }
    } else {
        for &idx in &[0, 1, len / 4, len / 2, (3 * len) / 4, len - 2, len - 1] {
            mix(&mut hash, slice[idx].to_bits());
        }
    }
    (ptr, len, hash)
}

#[derive(Debug)]
pub struct CpuBackend {
    desc: DeviceDescriptor,
    pool: CpuWorkerPool,
    simd: CpuSimdCaps,
    axes: OrthogonalCapabilityAxes,
    value_ids: ValueIdAllocator,
}

impl CpuBackend {
    #[must_use]
    pub fn new(num_threads: usize) -> Self {
        let simd = CpuSimdCaps::probe_host();
        let tier = simd.best_tier();
        Self {
            desc: DeviceDescriptor {
                id: DeviceId(0),
                generation: 1,
                kind: BackendKind::Cpu,
                name: "Tensvode Native CPU Backend".to_string(),
                arch_tag: tier.name().to_string(),
                unified_memory: true,
                total_memory: ByteSize(2 * 1024 * 1024 * 1024),
                warp_or_simd_width: tier.f32_lanes(),
                supported_dtypes: vec![
                    DType::FP32,
                    DType::FP16,
                    DType::BF16,
                    DType::FP8E4M3,
                    DType::FP8E5M2,
                    DType::INT8,
                    DType::INT32,
                ],
            },
            pool: CpuWorkerPool::new(num_threads),
            simd,
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: true,
                maturity_tier: CapabilityMaturityTier::HardwareMeasured,
            },
            value_ids: ValueIdAllocator::new(),
        }
    }

    #[must_use]
    pub const fn simd_caps(&self) -> CpuSimdCaps {
        self.simd
    }

    #[must_use]
    pub const fn worker_pool(&self) -> &CpuWorkerPool {
        &self.pool
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    /// Returns the monotonic SSA value ID allocator backing traced CPU operations.
    #[must_use]
    pub const fn value_id_allocator(&self) -> &ValueIdAllocator {
        &self.value_ids
    }

    /// Registers a root input slice and returns its tracked `ValueId`.
    #[must_use]
    pub fn register_input_value(&self, slice: &[f32]) -> u64 {
        self.value_ids.resolve_or_alloc_input(slice)
    }

    /// Clears tracked slice bindings and resets the monotonic `ValueId` counter to `1`.
    pub fn reset_trace_values(&self) {
        self.value_ids.reset();
    }

    /// Executes FP32 MatMul with explicit caller-supplied input `ValueId`s, returning `(output_id, values)`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_f32_with_ids(
        &self,
        a: &[f32],
        a_id: u64,
        b: &[f32],
        b_id: u64,
        m: usize,
        k: usize,
        n: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<(u64, Vec<f32>)> {
        let out = tiled_matmul_f32(a, b, m, k, n, &self.pool)?;
        let out_id = self.value_ids.alloc_output(&out);
        ctx.notify_op(LogicalOpKind::MatMul, &[a_id, b_id], out_id)?;
        Ok((out_id, out))
    }

    /// Executes FP32 RMSNorm with explicit caller-supplied input `ValueId`s, returning `(output_id, values)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f32_with_ids(
        &self,
        x: &[f32],
        x_id: u64,
        weight: &[f32],
        weight_id: u64,
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<(u64, Vec<f32>)> {
        let out = dispatch_rmsnorm_f32(x, weight, eps, hidden)?;
        let out_id = self.value_ids.alloc_output(&out);
        ctx.notify_op(LogicalOpKind::RmsNorm, &[x_id, weight_id], out_id)?;
        Ok((out_id, out))
    }

    /// Allocates a 64-byte cache-line / 4096-byte page-rounded zeroed managed host buffer bound to `domain`.
    #[must_use]
    pub fn allocate_aligned_buffer(
        &self,
        id: AllocationId,
        domain: IsolationDomainId,
        min_bytes: ByteSize,
        page_round: bool,
    ) -> ManagedBuffer {
        let align = if page_round { 4096_usize } else { 64_usize };
        let rounded = if min_bytes.0 == 0 {
            0
        } else {
            min_bytes.0.div_ceil(align) * align
        };
        ManagedBuffer::allocate_zeroed(
            id,
            self.desc.id,
            self.desc.generation,
            domain,
            ByteSize(rounded),
        )
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new(2)
    }
}

impl ComputeBackend for CpuBackend {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.desc
    }

    fn supports_op(&self, _op: LogicalOpKind, dtype: DType, _backward: bool) -> bool {
        self.desc.supports_dtype(dtype)
    }

    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let out = tiled_matmul_f32(a, b, m, k, n, &self.pool)?;
        let id_a = self.value_ids.resolve_or_alloc_input(a);
        let id_b = self.value_ids.resolve_or_alloc_input(b);
        let id_out = self.value_ids.alloc_output(&out);
        ctx.notify_op(LogicalOpKind::MatMul, &[id_a, id_b], id_out)?;
        Ok(out)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let out = dispatch_rmsnorm_f32(x, weight, eps, hidden)?;
        let id_x = self.value_ids.resolve_or_alloc_input(x);
        let id_w = self.value_ids.resolve_or_alloc_input(weight);
        let id_out = self.value_ids.alloc_output(&out);
        ctx.notify_op(LogicalOpKind::RmsNorm, &[id_x, id_w], id_out)?;
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use tensvode_backend_core::{ExecutionMode, OpRecorder};

    #[derive(Default)]
    struct CaptureLog {
        entries: Vec<(LogicalOpKind, Vec<u64>, u64)>,
    }

    impl OpRecorder for CaptureLog {
        fn record_op(
            &mut self,
            op: LogicalOpKind,
            input_ids: &[u64],
            output_id: u64,
        ) -> CoreResult<()> {
            self.entries.push((op, input_ids.to_vec(), output_id));
            Ok(())
        }
    }

    #[test]
    fn cpu_backend_allocates_aligned_buffers_and_dispatches_simd_ops() {
        let cpu = CpuBackend::new(2);
        assert!(cpu.capability_axes().is_executable());
        let buf = cpu.allocate_aligned_buffer(
            AllocationId(10),
            IsolationDomainId::try_private(1).unwrap(),
            ByteSize(100),
            true,
        );
        assert_eq!(buf.byte_len().0, 4096);

        let mut ctx = ExecutionContext::eager();
        let y = cpu
            .matmul_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[1.0, 0.0, 0.0, 1.0],
                2,
                2,
                2,
                &mut ctx,
            )
            .unwrap();
        assert_eq!(y, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn t_a1_04_pos_cpu_chain_allocates_real_ssa_value_ids_without_hardcoded_duplicates() {
        let cpu = CpuBackend::new(2);
        let x = vec![1.0_f32, 2.0, 3.0, 4.0];
        let w1 = vec![1.0_f32, 0.0, 0.0, 1.0];
        let w2 = vec![0.5_f32, 0.0, 0.0, 0.5];
        let norm_w = vec![1.0_f32, 1.0];

        let mut log = CaptureLog::default();
        let mut ctx = ExecutionContext::with_recorder(ExecutionMode::GraphCapture, &mut log);

        let y1 = cpu.matmul_f32(&x, &w1, 2, 2, 2, &mut ctx).unwrap();
        let z1 = cpu.rmsnorm_f32(&y1, &norm_w, 1e-5, 2, &mut ctx).unwrap();
        let y2 = cpu.matmul_f32(&x, &w2, 2, 2, 2, &mut ctx).unwrap();
        let z2 = cpu.rmsnorm_f32(&y2, &norm_w, 1e-5, 2, &mut ctx).unwrap();
        assert_eq!(z1.len(), 4);
        assert_eq!(z2.len(), 4);

        assert_eq!(log.entries.len(), 4);
        // Unique monotonic output IDs across all 4 ops (no hardcoded `[1, 2] -> 3`).
        let mut outputs = BTreeSet::new();
        let mut prev_out = 0_u64;
        for (_, _, out_id) in &log.entries {
            assert!(*out_id > prev_out, "output IDs must be strictly monotonic");
            assert!(outputs.insert(*out_id), "duplicate output ValueId {out_id}");
            prev_out = *out_id;
        }
        // Chained MatMul -> RmsNorm links producer output directly to consumer input.
        assert_eq!(log.entries[0].0, LogicalOpKind::MatMul);
        assert_eq!(log.entries[1].0, LogicalOpKind::RmsNorm);
        assert_eq!(log.entries[1].1[0], log.entries[0].2);
        assert_eq!(log.entries[3].1[0], log.entries[2].2);
        // Shared input `x` reuses the same root ValueId across both branches.
        assert_eq!(log.entries[0].1[0], log.entries[2].1[0]);
        assert_ne!(log.entries[0].2, log.entries[2].2);
    }
}
