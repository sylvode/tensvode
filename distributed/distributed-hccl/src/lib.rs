//! `tensvode-distributed-hccl` — Zero-SDK-default Huawei Ascend HCCL collective backend isolating
//! NPU communication dependencies while dynamically resolving `libhccl.so` (`DynamicHcclLibrary`),
//! validating 512B `CannBuffer` HBM alignment, and binding dedicated communication `AclStreamHandle`s.

pub mod hccl_ffi;

pub use hccl_ffi::{
    DynamicHcclLibrary, HCCL_DATA_TYPE_FP32, HCCL_DATA_TYPE_FP64, HCCL_DATA_TYPE_UINT32,
    HCCL_REDUCE_MIN, HCCL_REDUCE_SUM, HCCL_ROOT_INFO_BYTES, HCCL_SUCCESS, HcclCommGroup,
    HcclRankCommunicator, HcclRootInfo,
};

use std::path::Path;
use tensvode_cann_core::{
    AclStreamHandle, CANN_HBM_ALIGNMENT, CannBuffer, CannBufferSlice, CannMemorySpace,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

#[must_use]
pub const fn hccl_sdk_compiled() -> bool {
    cfg!(feature = "hccl-sdk")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HcclRuntimeProbe {
    pub compile_feature_hccl_sdk: bool,
    pub driver_libhccl_present: bool,
    pub probed_soname: &'static str,
}

#[must_use]
pub fn probe_host_hccl_runtime() -> HcclRuntimeProbe {
    let candidates = [
        "/usr/local/Ascend/ascend-toolkit/latest/lib64/libhccl.so",
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/libhccl.so",
        "/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/lib64/libhccl.so",
    ];
    let present = candidates.iter().any(|p| Path::new(p).exists())
        || DynamicHcclLibrary::open_system_or_env().is_ok();
    HcclRuntimeProbe {
        compile_feature_hccl_sdk: hccl_sdk_compiled(),
        driver_libhccl_present: present,
        probed_soname: "libhccl.so",
    }
}

/// Validates that a CANN buffer slice is resident in `DeviceHbm` (never `HostPinned` staging)
/// and aligned to `CANN_HBM_ALIGNMENT` (512B) before issuing an async HCCL collective,
/// recording a monotonic synchronization event ticket on `comm_stream`.
pub fn prepare_hccl_device_collective_slice(
    buf: &CannBuffer,
    byte_offset: usize,
    byte_len: usize,
    comm_stream: &mut AclStreamHandle,
) -> CoreResult<(CannBufferSlice, u64)> {
    if buf.space != CannMemorySpace::DeviceHbm {
        return Err(CoreError::InvalidLayout(
            "HCCL collective buffer must reside in DeviceHbm (not HostPinned staging)",
        ));
    }
    let slice = buf.slice_aligned(byte_offset, byte_len, CANN_HBM_ALIGNMENT)?;
    let ticket = comm_stream.record_event_ticket();
    Ok((slice, ticket.event_epoch))
}

pub struct HcclCommunicatorStub {
    rank: usize,
    world_size: usize,
}

impl HcclCommunicatorStub {
    #[must_use]
    pub const fn new_uninitialized(rank: usize, world_size: usize) -> Self {
        Self { rank, world_size }
    }
}

impl CollectiveCommunicator for HcclCommunicatorStub {
    fn rank(&self) -> usize {
        self.rank
    }
    fn world_size(&self) -> usize {
        self.world_size.max(1)
    }
    fn all_reduce_sum_f32(&self, _local: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "HCCL NPU collective unavailable without active libhccl.so multi-NPU runtime",
        ))
    }
    fn all_reduce_sum_f64(&self, _local: &[f64]) -> CoreResult<Vec<f64>> {
        Err(CoreError::Unsupported(
            "HCCL NPU collective unavailable without active libhccl.so multi-NPU runtime",
        ))
    }
    fn all_reduce_min_u32(&self, _local: u32) -> CoreResult<u32> {
        Err(CoreError::Unsupported(
            "HCCL NPU collective unavailable without active libhccl.so multi-NPU runtime",
        ))
    }
    fn all_gather_f32(&self, _local: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "HCCL NPU collective unavailable without active libhccl.so multi-NPU runtime",
        ))
    }
    fn reduce_scatter_sum_f32(&self, _full: &[f32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "HCCL NPU collective unavailable without active libhccl.so multi-NPU runtime",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::path::PathBuf;
    #[cfg(unix)]
    use std::process::Command;
    #[cfg(unix)]
    use std::sync::Arc;

    #[test]
    fn zero_sdk_hccl_adapter_compiles_without_cann_headers_and_returns_structured_unsupported() {
        let probe = probe_host_hccl_runtime();
        assert_eq!(probe.compile_feature_hccl_sdk, hccl_sdk_compiled());
        assert_eq!(probe.probed_soname, "libhccl.so");

        let stub = HcclCommunicatorStub::new_uninitialized(0, 8);
        assert_eq!(stub.rank(), 0);
        assert_eq!(stub.world_size(), 8);
        assert!(matches!(
            stub.all_reduce_sum_f32(&[1.0, 2.0]),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            stub.all_reduce_sum_f64(&[1.0, 2.0]),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            stub.all_reduce_min_u32(1),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            stub.all_gather_f32(&[1.0, 2.0]),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            stub.reduce_scatter_sum_f32(&[1.0, 2.0]),
            Err(CoreError::Unsupported(_))
        ));
    }

    #[test]
    fn prepare_hccl_device_collective_slice_enforces_hbm_512b_alignment_and_stream_tickets() {
        let hbm = CannBuffer::new_device_hbm(0x2000_0000, 4096, 1).unwrap();
        let host = CannBuffer::new_host_pinned(0x3000_0000, 4096, 1).unwrap();
        let mut comm_stream = AclStreamHandle::new(7, 0xCAFE);

        let (slice, epoch1) =
            prepare_hccl_device_collective_slice(&hbm, CANN_HBM_ALIGNMENT, 1024, &mut comm_stream)
                .unwrap();
        assert_eq!(slice.space, CannMemorySpace::DeviceHbm);
        assert_eq!(slice.effective_ptr(), 0x2000_0000 + 512);
        assert_eq!(slice.byte_len, 1024);
        assert_eq!(epoch1, 1);

        let (_, epoch2) =
            prepare_hccl_device_collective_slice(&hbm, 0, 512, &mut comm_stream).unwrap();
        assert_eq!(epoch2, 2);

        // HostPinned staging buffer must be rejected.
        assert!(matches!(
            prepare_hccl_device_collective_slice(&host, 0, 512, &mut comm_stream),
            Err(CoreError::InvalidLayout(_))
        ));
        // Misaligned offset (< 512B boundary) must be rejected.
        assert!(matches!(
            prepare_hccl_device_collective_slice(&hbm, 256, 512, &mut comm_stream),
            Err(CoreError::InvalidLayout(_))
        ));
        // Out-of-bounds slice must be rejected.
        assert!(matches!(
            prepare_hccl_device_collective_slice(&hbm, 3584, 1024, &mut comm_stream),
            Err(CoreError::InvalidLayout(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn dynamic_dlopen_c11_hccl_executes_allreduce_allgather_reducescatter_and_broadcast() {
        let c_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_hccl_driver.c");
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = std::env::temp_dir().join(format!(
            "libtv_mock_hccl_driver_{}.{ext}",
            std::process::id()
        ));

        let status = Command::new("cc")
            .args([
                "-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            ])
            .arg(&c_src)
            .arg("-o")
            .arg(&lib_path)
            .status()
            .unwrap();
        assert!(status.success(), "failed to compile mock_hccl_driver.c");

        let lib = Arc::new(DynamicHcclLibrary::open_from_path(&lib_path).unwrap());
        assert!(!lib.loaded_path().is_empty());

        // 2-rank group verification: AllReduce (including FP32 overflow), AllGather, ReduceScatter, Broadcast.
        let group = HcclCommGroup::init_all(Arc::clone(&lib), 2).unwrap();
        assert_eq!(group.world_size(), 2);

        let reduced = group
            .grouped_all_reduce_sum_f32(&[vec![1.5_f32, 3.0e38], vec![2.5_f32, 3.0e38]], 0)
            .unwrap();
        assert_eq!(reduced[0][0], 4.0);
        assert_eq!(reduced[1][0], 4.0);
        assert!(!reduced[0][1].is_finite());
        assert!(!reduced[1][1].is_finite());

        let gathered = group
            .grouped_all_gather_f32(&[vec![1.0_f32, 2.0], vec![3.0_f32, 4.0]], 0)
            .unwrap();
        assert_eq!(gathered[0], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(gathered[1], vec![1.0, 2.0, 3.0, 4.0]);

        let scattered = group
            .grouped_reduce_scatter_sum_f32(
                &[
                    vec![1.0_f32, 2.0, 3.0, 4.0],
                    vec![10.0_f32, 20.0, 30.0, 40.0],
                ],
                0,
            )
            .unwrap();
        assert_eq!(scattered[0], vec![11.0, 22.0]);
        assert_eq!(scattered[1], vec![33.0, 44.0]);

        let mut bcast_bufs = vec![vec![7.0_f32, 8.0, 9.0], vec![0.0_f32, 0.0, 0.0]];
        group.grouped_broadcast_f32(&mut bcast_bufs, 0, 0).unwrap();
        assert_eq!(bcast_bufs[0], vec![7.0, 8.0, 9.0]);
        assert_eq!(bcast_bufs[1], vec![7.0, 8.0, 9.0]);

        // Single-rank CollectiveCommunicator trait verification.
        let single_group = HcclCommGroup::init_all(lib, 1).unwrap();
        let rank0 = single_group.rank_handle(0, 0);
        assert_eq!(rank0.rank(), 0);
        assert_eq!(rank0.world_size(), 1);
        assert_eq!(
            rank0.all_reduce_sum_f32(&[3.0, 4.0]).unwrap(),
            vec![3.0, 4.0]
        );
        assert_eq!(rank0.all_reduce_sum_f64(&[1.25]).unwrap(), vec![1.25]);
        assert_eq!(rank0.all_reduce_min_u32(1).unwrap(), 1);
        assert_eq!(rank0.all_gather_f32(&[9.0, 8.0]).unwrap(), vec![9.0, 8.0]);
        assert_eq!(
            rank0.reduce_scatter_sum_f32(&[5.0, 6.0]).unwrap(),
            vec![5.0, 6.0]
        );
        let mut single_bcast = vec![42.0_f32, 43.0];
        rank0.broadcast_f32(&mut single_bcast, 0).unwrap();
        assert_eq!(single_bcast, vec![42.0, 43.0]);

        let _ = std::fs::remove_file(&lib_path);
    }
}
