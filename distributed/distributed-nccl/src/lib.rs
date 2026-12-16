//! `tensvode-distributed-nccl` -- Zero-SDK-default NVIDIA NCCL collective backend isolating GPU
//! communication dependencies while dynamically resolving `libnccl.so.2` (`DynamicNcclLibrary`),
//! validating 256B `CudaBuffer` alignment, and binding dedicated communication `CudaStreamHandle`s.

pub mod nccl_ffi;

pub use nccl_ffi::{DynamicNcclLibrary, NcclCommGroup, NcclRankCommunicator, NcclUniqueId};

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
        "/usr/lib/aarch64-linux-gnu/libnccl.so.2",
        "/usr/local/cuda/lib64/libnccl.so.2",
        "/usr/lib64/libnccl.so.2",
        "/opt/conda/lib/libnccl.so.2",
        "/usr/local/lib/libnccl.so.2",
    ];
    let present = candidates.iter().any(|p| Path::new(p).exists())
        || !nccl_ffi::discover_extra_nccl_paths().is_empty()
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

#[derive(Clone, Debug, PartialEq)]
pub struct DistributedStepVote {
    pub commit_approved: bool,
    pub global_tokens: usize,
    pub reduced_grads: Vec<f32>,
    pub reject_reason: Option<&'static str>,
}

/// Two-phase distributed training step vote (`PT-12`, `R19`, `N09`):
/// 1. Pre-reduction vote: every rank (including zero-token ranks) participates and verifies local finiteness.
/// 2. Exact single SUM reduction divided ONCE by `global_tokens` (NEVER divided by `world_size`!).
/// 3. Post-reduction vote: catches finite+finite -> Inf overflow (`3e38 + 3e38`) and forces unanimous rollback.
pub fn two_phase_distributed_step_vote(
    per_rank_tokens: &[usize],
    per_rank_grad_sums: &[&[f32]],
) -> CoreResult<DistributedStepVote> {
    if per_rank_tokens.is_empty() || per_rank_tokens.len() != per_rank_grad_sums.len() {
        return Err(CoreError::InvalidLayout(
            "per_rank_tokens and per_rank_grad_sums must be non-empty and equal length",
        ));
    }
    let dim = per_rank_grad_sums[0].len();
    if per_rank_grad_sums.iter().any(|g| g.len() != dim) {
        return Err(CoreError::InvalidLayout(
            "mismatched gradient lengths across distributed ranks",
        ));
    }
    // Phase 1: pre-reduction finite check across all ranks.
    for g in per_rank_grad_sums {
        if g.iter().any(|v| !v.is_finite()) {
            return Ok(DistributedStepVote {
                commit_approved: false,
                global_tokens: 0,
                reduced_grads: Vec::new(),
                reject_reason: Some("pre_reduction_non_finite_gradient"),
            });
        }
    }
    let global_tokens: usize = per_rank_tokens.iter().sum();
    if global_tokens == 0 {
        return Ok(DistributedStepVote {
            commit_approved: false,
            global_tokens: 0,
            reduced_grads: Vec::new(),
            reject_reason: Some("zero_global_supervised_tokens"),
        });
    }
    // Exact FP32 SUM across ranks (single normalization by global_tokens, never world_size).
    let mut reduced = vec![0.0_f32; dim];
    for g in per_rank_grad_sums {
        for (dst, &v) in reduced.iter_mut().zip(g.iter()) {
            *dst += v;
        }
    }
    // Phase 2: post-reduction finite check (catches 3e38 + 3e38 -> Inf!).
    if reduced.iter().any(|v| !v.is_finite()) {
        return Ok(DistributedStepVote {
            commit_approved: false,
            global_tokens,
            reduced_grads: Vec::new(),
            reject_reason: Some("post_reduction_fp32_overflow"),
        });
    }
    let inv_d = 1.0_f32 / (global_tokens as f32);
    for v in &mut reduced {
        *v *= inv_d;
    }
    Ok(DistributedStepVote {
        commit_approved: true,
        global_tokens,
        reduced_grads: reduced,
        reject_reason: None,
    })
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

    #[test]
    fn nccl_python_dist_and_site_packages_scanner_discovers_container_libnccl() {
        let tmp = std::env::temp_dir().join(format!("tv_nccl_py_scan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let dist_dir = tmp.join("python3.12/dist-packages/nvidia/nccl/lib");
        let site_dir = tmp.join("python3.11/site-packages/nvidia/nccl/lib");
        std::fs::create_dir_all(&dist_dir).unwrap();
        std::fs::create_dir_all(&site_dir).unwrap();
        let dist_so = dist_dir.join("libnccl.so.2");
        let site_so = site_dir.join("libnccl.so.2");
        std::fs::write(&dist_so, b"").unwrap();
        std::fs::write(&site_so, b"").unwrap();

        let mut found = Vec::new();
        nccl_ffi::scan_python_nccl_paths_in_root(&tmp, &mut found);
        assert_eq!(found, vec![dist_so, site_so]);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn r19_n09_two_phase_distributed_step_vote_handles_uneven_zero_rank_and_overflow() {
        // N09: Uneven ranks (1, 3) with local sums (2.0, 3.0) -> exact global 5/4 = 1.25.
        let v_ok = two_phase_distributed_step_vote(&[1, 3], &[&[2.0_f32], &[3.0_f32]]).unwrap();
        assert!(v_ok.commit_approved && v_ok.global_tokens == 4);
        assert!((f64::from(v_ok.reduced_grads[0]) - 1.25).abs() <= 1e-6);

        // Zero-token rank participates in barrier with zero gradient contribution.
        let v_zero = two_phase_distributed_step_vote(&[0, 2], &[&[0.0_f32], &[4.0_f32]]).unwrap();
        assert!(v_zero.commit_approved && v_zero.global_tokens == 2);
        assert!((f64::from(v_zero.reduced_grads[0]) - 2.0).abs() <= 1e-6);

        // Post-reduction FP32 overflow (3e38 + 3e38 -> Inf) triggers unanimous rollback.
        let v_ovf =
            two_phase_distributed_step_vote(&[2, 2], &[&[3.0e38_f32], &[3.0e38_f32]]).unwrap();
        assert!(!v_ovf.commit_approved);
        assert_eq!(v_ovf.reject_reason, Some("post_reduction_fp32_overflow"));

        // Pre-reduction NaN on any rank triggers unanimous rollback.
        let v_nan = two_phase_distributed_step_vote(&[2, 2], &[&[1.0_f32], &[f32::NAN]]).unwrap();
        assert!(!v_nan.commit_approved);
        assert_eq!(
            v_nan.reject_reason,
            Some("pre_reduction_non_finite_gradient")
        );
    }

    #[test]
    fn nccl_unique_id_hex_roundtrip_and_strict_validation() {
        let mut raw = [0_u8; NcclUniqueId::BYTE_LEN];
        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = ((i * 37 + 11) & 0xff) as u8;
        }
        let uid = NcclUniqueId { internal: raw };
        let hex = uid.to_hex();
        assert_eq!(hex.len(), 256);
        let decoded = NcclUniqueId::from_hex(&hex).unwrap();
        assert_eq!(decoded, uid);
        // Uppercase + surrounding whitespace tolerated cleanly.
        let decoded_upper =
            NcclUniqueId::from_hex(&format!("  {} \n", hex.to_uppercase())).unwrap();
        assert_eq!(decoded_upper, uid);
        // Invalid length and non-hex characters rejected fail-closed.
        assert!(matches!(
            NcclUniqueId::from_hex("abcd"),
            Err(CoreError::Config(_))
        ));
        let mut bad_hex = hex.clone();
        bad_hex.replace_range(0..1, "z");
        assert!(matches!(
            NcclUniqueId::from_hex(&bad_hex),
            Err(CoreError::Config(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn dynamic_nccl_optional_bootstrap_and_device_min_u32_f64_collectives_and_null_rejection() {
        use std::process::Command;
        use std::sync::Arc;

        let tmp = std::env::temp_dir().join(format!("tv_nccl_ext_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let shared_ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let shared_flag = if cfg!(target_os = "macos") {
            "-dynamiclib"
        } else {
            "-shared"
        };

        // 1. Minimal mock WITHOUT ncclGetUniqueId / ncclCommInitRank must still open cleanly!
        let min_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_nccl_driver.c");
        let min_lib_path = tmp.join(format!("libtv_mock_nccl_min.{shared_ext}"));
        let st_min = Command::new("cc")
            .args([shared_flag, "-fPIC", "-std=c11", "-O2"])
            .arg(&min_src)
            .arg("-o")
            .arg(&min_lib_path)
            .status()
            .unwrap();
        assert!(st_min.success(), "failed to compile minimal mock NCCL lib");
        let min_lib = Arc::new(DynamicNcclLibrary::open_from_path(&min_lib_path).unwrap());
        assert!(!min_lib.has_unique_id_bootstrap());
        assert!(matches!(
            min_lib.get_unique_id(),
            Err(CoreError::Unsupported(_))
        ));
        let dummy_uid = NcclUniqueId {
            internal: [7_u8; 128],
        };
        assert!(matches!(
            NcclCommGroup::init_rank_with_unique_id(Arc::clone(&min_lib), 2, 0, dummy_uid),
            Err(CoreError::Unsupported(_))
        ));

        // 2. Full mock WITH ncclGetUniqueId, ncclCommInitRank, SUM FP32/FP64, and MIN UINT32!
        let full_c = r#"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct { char internal[128]; } ncclUniqueId;
typedef struct { int rank; int world_size; } MockComm;
typedef struct { const void *s; void *r; size_t cnt; int dt; int op; } Pending;
static int g_in = 0, g_n = 0;
static Pending g_p[16];
int ncclGetVersion(int *v) { *v = 22803; return 0; }
int ncclGetUniqueId(ncclUniqueId *id) {
    for (int i = 0; i < 128; ++i) id->internal[i] = (char)((i * 13 + 5) & 0xff);
    return 0;
}
int ncclCommInitAll(size_t *comms, int ndev, const int *devs) {
    (void)devs;
    for (int i = 0; i < ndev; ++i) {
        MockComm *c = (MockComm *)calloc(1, sizeof(MockComm));
        c->rank = i; c->world_size = ndev;
        comms[i] = (size_t)(uintptr_t)c;
    }
    return 0;
}
int ncclCommInitRank(size_t *comm, int nranks, ncclUniqueId id, int rank) {
    (void)id;
    if (!comm || nranks <= 0 || rank < 0 || rank >= nranks) return 1;
    MockComm *c = (MockComm *)calloc(1, sizeof(MockComm));
    c->rank = rank; c->world_size = nranks;
    *comm = (size_t)(uintptr_t)c;
    return 0;
}
int ncclCommDestroy(size_t comm) { if (comm) free((void *)(uintptr_t)comm); return 0; }
int ncclGroupStart(void) { g_in = 1; g_n = 0; return 0; }
int ncclGroupEnd(void) {
    if (!g_in) return 1;
    g_in = 0;
    if (g_n > 0) {
        size_t cnt = g_p[0].cnt; int dt = g_p[0].dt; int op = g_p[0].op;
        if (dt == 7 && op == 0) {
            for (size_t j = 0; j < cnt; ++j) {
                float acc = 0.0f;
                for (int r = 0; r < g_n; ++r) acc += ((const float *)g_p[r].s)[j];
                for (int r = 0; r < g_n; ++r) ((float *)g_p[r].r)[j] = acc;
            }
        } else if (dt == 8 && op == 0) {
            for (size_t j = 0; j < cnt; ++j) {
                double acc = 0.0;
                for (int r = 0; r < g_n; ++r) acc += ((const double *)g_p[r].s)[j];
                for (int r = 0; r < g_n; ++r) ((double *)g_p[r].r)[j] = acc;
            }
        } else if (dt == 3 && op == 3) {
            for (size_t j = 0; j < cnt; ++j) {
                uint32_t mn = 0xffffffffu;
                for (int r = 0; r < g_n; ++r) {
                    uint32_t v = ((const uint32_t *)g_p[r].s)[j];
                    if (v < mn) mn = v;
                }
                for (int r = 0; r < g_n; ++r) ((uint32_t *)g_p[r].r)[j] = mn;
            }
        }
    }
    g_n = 0;
    return 0;
}
int ncclAllReduce(const void *s, void *r, size_t cnt, int dt, int op, size_t c, size_t st) {
    (void)c; (void)st;
    if (!s || !r) return 1;
    if (g_in) { g_p[g_n++] = (Pending){s, r, cnt, dt, op}; return 0; }
    return 1;
}
int ncclAllGather(const void *s, void *r, size_t cnt, int dt, size_t c, size_t st) {
    (void)s; (void)r; (void)cnt; (void)dt; (void)c; (void)st; return 0;
}
int ncclReduceScatter(const void *s, void *r, size_t cnt, int dt, int op, size_t c, size_t st) {
    (void)s; (void)r; (void)cnt; (void)dt; (void)op; (void)c; (void)st; return 0;
}
"#;
        let full_c_path = tmp.join("mock_nccl_full.c");
        let full_lib_path = tmp.join(format!("libtv_mock_nccl_full.{shared_ext}"));
        std::fs::write(&full_c_path, full_c).unwrap();
        let st_full = Command::new("cc")
            .args([shared_flag, "-fPIC", "-std=c11", "-O2"])
            .arg(&full_c_path)
            .arg("-o")
            .arg(&full_lib_path)
            .status()
            .unwrap();
        assert!(st_full.success(), "failed to compile full mock NCCL lib");

        let full_lib = Arc::new(DynamicNcclLibrary::open_from_path(&full_lib_path).unwrap());
        assert!(full_lib.has_unique_id_bootstrap());
        let uid = full_lib.get_unique_id().unwrap();
        assert_eq!(NcclUniqueId::from_hex(&uid.to_hex()).unwrap(), uid);

        // Multi-node single-rank bootstrap via init_rank_with_unique_id
        let rn = NcclCommGroup::init_rank_with_unique_id(Arc::clone(&full_lib), 4, 2, uid).unwrap();
        assert_eq!(rn.world_size(), 4);
        assert_eq!(rn.local_rank_count(), 1);
        assert_eq!(rn.rank_handle(0, 0).rank(), 2);
        assert!(matches!(
            NcclCommGroup::init_rank_with_unique_id(Arc::clone(&full_lib), 4, 4, uid),
            Err(CoreError::Config(_))
        ));

        // 2-rank grouped device AllReduce tests (SUM FP64 + MIN UINT32 + null/length rejection)
        let grp = NcclCommGroup::init_all(full_lib, 2).unwrap();
        assert_eq!(grp.world_size(), 2);
        assert_eq!(grp.local_rank_count(), 2);

        // Null pointer rejection on MIN u32 and SUM f64
        assert!(matches!(
            grp.grouped_device_all_reduce_min_u32(&[0, 1], &[2, 3], &[0, 0]),
            Err(CoreError::InvalidLayout(_))
        ));
        assert!(matches!(
            grp.grouped_device_all_reduce_min_u32(&[1, 2], &[3, 0], &[0, 0]),
            Err(CoreError::InvalidLayout(_))
        ));
        assert!(matches!(
            grp.grouped_device_all_reduce_sum_f64(&[0, 1], &[2, 3], 2, &[0, 0]),
            Err(CoreError::InvalidLayout(_))
        ));
        assert!(matches!(
            grp.grouped_device_all_reduce_sum_f64(&[1], &[2, 3], 2, &[0, 0]),
            Err(CoreError::InvalidLayout(_))
        ));

        // Live mock pointer execution for FP64 SUM and UINT32 MIN
        let s_f64_0 = [1.5_f64, 3.0_f64];
        let s_f64_1 = [2.25_f64, 5.0_f64];
        let mut r_f64_0 = [0.0_f64; 2];
        let mut r_f64_1 = [0.0_f64; 2];
        grp.grouped_device_all_reduce_sum_f64(
            &[s_f64_0.as_ptr() as u64, s_f64_1.as_ptr() as u64],
            &[r_f64_0.as_mut_ptr() as u64, r_f64_1.as_mut_ptr() as u64],
            2,
            &[0, 0],
        )
        .unwrap();
        assert_eq!(r_f64_0, [3.75_f64, 8.0_f64]);
        assert_eq!(r_f64_1, [3.75_f64, 8.0_f64]);

        let v_u32_0 = 1_u32;
        let v_u32_1 = 0_u32;
        let mut o_u32_0 = 9_u32;
        let mut o_u32_1 = 9_u32;
        grp.grouped_device_all_reduce_min_u32(
            &[(&raw const v_u32_0) as u64, (&raw const v_u32_1) as u64],
            &[(&raw mut o_u32_0) as u64, (&raw mut o_u32_1) as u64],
            &[0, 0],
        )
        .unwrap();
        assert_eq!(o_u32_0, 0);
        assert_eq!(o_u32_1, 0);

        let _ = std::fs::remove_dir_all(&tmp);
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
