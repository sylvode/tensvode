//! `tensvode-cpu-core` — Production CPU `ComputeBackend` with 64-byte/page-aligned managed buffer allocator.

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

#[derive(Debug)]
pub struct CpuBackend {
    desc: DeviceDescriptor,
    pool: CpuWorkerPool,
    simd: CpuSimdCaps,
    axes: OrthogonalCapabilityAxes,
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
        ctx.notify_op(LogicalOpKind::MatMul, &[1, 2], 3)?;
        tiled_matmul_f32(a, b, m, k, n, &self.pool)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        ctx.notify_op(LogicalOpKind::RmsNorm, &[1, 2], 3)?;
        dispatch_rmsnorm_f32(x, weight, eps, hidden)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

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
}
