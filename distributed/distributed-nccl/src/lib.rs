//! `tensvode-distributed-nccl` — Zero-SDK-default NVIDIA NCCL collective backend isolating GPU
//! communication dependencies while dynamically resolving `libnccl.so.2` (`DynamicNcclLibrary`),
//! validating 256B `CudaBuffer` alignment, and binding dedicated communication `CudaStreamHandle`s.

pub mod nccl_ffi;

pub use nccl_ffi::{DynamicNcclLibrary, NcclCommGroup, NcclRankCommunicator};

use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_buffer::{
    AlignedCudaSliceMeta, CUDA_DEVICE_ALIGNMENT, CudaBuffer, CudaMemorySpace,
};
use tensvode_cuda_stream::CudaStreamHandle;
use tensvode_distributed_core::CollectiveCommunicator;

#[must_use]
pub const fn nccl_sdk_compiled() -> bool {
    cfg!(feature = "nccl-sdk")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NcclRuntimeProbe {
    pub compile_feature_nccl_sdk: bool,
    pub driver_libnccl_present: bool,
    pub probed_soname: &'static str,
}

#[must_use]
pub fn probe_host_nccl_runtime() -> NcclRuntimeProbe {
    let candidates = [
        "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
        "/usr/local/cuda/lib64/libnccl.so.2",
        "/usr/lib64/libnccl.so.2",
    ];
    let present = candidates.iter().any(|p| Path::new(p).exists())
        || DynamicNcclLibrary::open_system_or_env().is_ok();
    NcclRuntimeProbe {
        compile_feature_nccl_sdk: nccl_sdk_compiled(),
        driver_libnccl_present: present,
        probed_soname: "libnccl.so.2",
    }
}

/// Validates that a CUDA buffer slice is resident in `DeviceVram` (never unpinned pageable host RAM!)
/// and aligned to `CUDA_DEVICE_ALIGNMENT` (256B) before issuing an async NCCL ring/tree collective,
/// recording a hardware completion ticket on `comm_stream` for compute-stream synchronization.
pub fn prepare_nccl_device_collective_slice(
    buf: &CudaBuffer,
    byte_offset: usize,
    byte_len: usize,
    comm_stream: &mut CudaStreamHandle,
) -> CoreResult<(AlignedCudaSliceMeta, u64)> {
    if buf.space != CudaMemorySpace::DeviceVram {
        return Err(CoreError::InvalidLayout(
            "NCCL collective buffer must reside in DeviceVram (not HostPinned staging)",
        ));
    }
    let slice = buf.slice_aligned(byte_offset, byte_len, CUDA_DEVICE_ALIGNMENT)?;
    let ticket = comm_stream.record_event_ticket();
    Ok((slice, ticket.epoch()))
}

pub struct NcclCommunicatorStub {
    rank: usize,
    world_size: usize,
}

impl NcclCommunicatorStub {
    #[must_use]
    pub const fn new_uninitialized(rank: usize, world_size: usize) -> Self {
        Self { rank, world_size }
    }
}

impl CollectiveCommunicator for NcclCommunicatorStub {
    fn rank(&self) -> usize {
        self.rank
    }
    fn world_size(&self) -> usize {
        self.world_size.max(1)
    }
    fn all_reduce_sum_f32(&self, _local: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "NCCL GPU collective unavailable without active libnccl.so.2 multi-GPU runtime",
        ))
    }
    fn all_reduce_sum_f64(&self, _local: &[f64]) -> CoreResult<Vec<f64>> {
        Err(CoreError::Unsupported(
            "NCCL GPU collective unavailable without active libnccl.so.2 multi-GPU runtime",
        ))
    }
    fn all_reduce_min_u32(&self, _local: u32) -> CoreResult<u32> {
        Err(CoreError::Unsupported(
            "NCCL GPU collective unavailable without active libnccl.so.2 multi-GPU runtime",
        ))
    }
    fn all_gather_f32(&self, _local: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "NCCL GPU collective unavailable without active libnccl.so.2 multi-GPU runtime",
        ))
    }
    fn reduce_scatter_sum_f32(&self, _full: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "NCCL GPU collective unavailable without active libnccl.so.2 multi-GPU runtime",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use std::path::PathBuf;
    #[cfg(target_os = "linux")]
    use std::process::Command;
    #[cfg(target_os = "linux")]
    use std::sync::Arc;

    #[test]
    fn zero_sdk_nccl_adapter_compiles_without_cuda_headers_and_returns_structured_unsupported() {
        let probe = probe_host_nccl_runtime();
        assert_eq!(probe.compile_feature_nccl_sdk, nccl_sdk_compiled());
        let stub = NcclCommunicatorStub::new_uninitialized(0, 4);
        assert!(matches!(
            stub.all_reduce_sum_f32(&[1.0, 2.0]),
            Err(CoreError::Unsupported(_))
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dynamic_dlopen_c11_nccl_executes_grouped_allreduce_and_catches_post_reduction_fp32_inf() {
        let c_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_nccl_driver.c");
        let so_path = PathBuf::from("/tmp/libtv_mock_nccl_driver.so");
        let status = Command::new("gcc")
            .args([
                "-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            ])
            .arg(&c_src)
            .arg("-o")
            .arg(&so_path)
            .status()
            .unwrap();
        assert!(status.success(), "failed to compile mock_nccl_driver.c");

        let lib = Arc::new(DynamicNcclLibrary::open_from_path(&so_path).unwrap());
        assert_eq!(lib.version().unwrap(), 22803);

        let group = NcclCommGroup::init_all(Arc::clone(&lib), 2).unwrap();
        // Post-reduction overflow check: two finite FP32 gradients `3e38` sum to `Inf` after NCCL AllReduce!
        let reduced = group
            .grouped_all_reduce_sum_f32(&[vec![1.5_f32, 3.0e38], vec![2.5_f32, 3.0e38]], 0)
            .unwrap();
        assert_eq!(reduced[0][0], 4.0);
        assert!(!reduced[0][1].is_finite());
        assert!(!reduced[1][1].is_finite());

        // Single-rank communicator trait verification
        let single_group = NcclCommGroup::init_all(lib, 1).unwrap();
        let rank0 = single_group.rank_handle(0, 0);
        assert_eq!(rank0.all_reduce_min_u32(1).unwrap(), 1);
        assert_eq!(rank0.all_gather_f32(&[9.0, 8.0]).unwrap(), vec![9.0, 8.0]);
        assert_eq!(
            rank0.reduce_scatter_sum_f32(&[5.0, 6.0]).unwrap(),
            vec![5.0, 6.0]
        );
    }
}
