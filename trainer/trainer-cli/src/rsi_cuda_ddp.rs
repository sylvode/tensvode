//! Multi-GPU CUDA NCCL Distributed Data Parallel (`DDP`), 3D Parallel Mesh (`ParallelMesh3D`),
//! and Expert Parallel (`ExpertParallelEngine`) training drivers.
//!
//! Strictly fail-closed (`R07`, `R19`, `N09`): never silently downgrades to CPU when
//! `--features cuda`, NVIDIA GPUs (`available_gpus < world_size`), or `libnccl.so.2` are missing.
//! Executes genuine GPU VRAM collectives (`cuMemAlloc_v2` device pointers + per-rank CUDA streams)
//! via `NcclCommGroup::grouped_device_all_reduce_sum_f32`, `grouped_device_all_reduce_sum_f64`
//! (`D_global`), and `grouped_device_all_reduce_min_u32` (two-phase `N09` finiteness voting).

use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::{
    ExpertOwnerMap, ExpertParallelEngine, ParallelMesh3D, RankLocalBatch, TokenRouteAssignment,
};
use tensvode_distributed_nccl::NcclUniqueId;
use tensvode_trainer_loop::modular_loop::{
    ModularStepGradients, ModularSupernetTrainer, ReducedModularStepGradients,
};

use crate::rsi_lora_multi::{MultiLayerLoraConfig, MultiLayerLoraReport, MultiLayerLoraScope};
use crate::rsi_m4_trainers::{DdpTrainConfig, DdpTrainReport};
use crate::shard_schedule::DistributedTopologySpec;
use crate::{extract_opt_str, parse_opt_usize_strict};

/// Mandatory 1M context baseline across distributed training metadata and configuration.
pub const DEFAULT_CONTEXT_BASELINE_TOKENS: usize = 1_048_576;

/// Validated multi-GPU 3D parallel mesh (`DP x CP x TP`) + optional Expert Parallelism (`EP`)
/// configuration parsed from CLI flags and `TV_NCCL_UNIQUE_ID`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDistributedMeshConfig {
    pub world_size: usize,
    pub dp_size: usize,
    pub cp_size: usize,
    pub tp_size: usize,
    pub ep_size: usize,
    pub rank: usize,
    pub nccl_unique_id: Option<String>,
    pub context_baseline_tokens: usize,
}

impl CudaDistributedMeshConfig {
    pub fn from_world_size(world_size: usize) -> CoreResult<Self> {
        let nccl_unique_id = std::env::var("TV_NCCL_UNIQUE_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let cfg = Self {
            world_size,
            dp_size: world_size,
            cp_size: 1,
            tp_size: 1,
            ep_size: 1,
            rank: 0,
            nccl_unique_id,
            context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS,
        };
        let _ = cfg.validate()?;
        Ok(cfg)
    }

    pub fn parse_cli(args: &[String], default_ws: usize, min_ws: usize) -> CoreResult<Self> {
        Self::parse_cli_with_rank_flag(args, default_ws, min_ws, "--rank")
    }

    pub fn parse_cli_with_rank_flag(
        args: &[String],
        default_ws: usize,
        min_ws: usize,
        rank_flag: &str,
    ) -> CoreResult<Self> {
        let (raw_ws, raw_dp) = (
            extract_opt_str(args, "--world-size")?,
            extract_opt_str(args, "--dp-size")?,
        );
        let (raw_cp, raw_tp) = (
            extract_opt_str(args, "--cp-size")?,
            extract_opt_str(args, "--tp-size")?,
        );
        let (cp_size, tp_size, ep_size) = (
            parse_opt_usize_strict(args, "--cp-size", 1, 1)?,
            parse_opt_usize_strict(args, "--tp-size", 1, 1)?,
            parse_opt_usize_strict(args, "--ep-size", 1, 1)?,
        );
        let rank = if extract_opt_str(args, rank_flag)?.is_some() {
            parse_opt_usize_strict(args, rank_flag, 0, 0)?
        } else {
            std::env::var("TV_RANK")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0)
        };
        let cp_tp = cp_size
            .checked_mul(tp_size)
            .ok_or(CoreError::Config("cp_size * tp_size overflow"))?;
        let (world_size, dp_size) = match (raw_ws, raw_dp) {
            (Some(_), Some(_)) => (
                parse_opt_usize_strict(args, "--world-size", default_ws, 1)?,
                parse_opt_usize_strict(args, "--dp-size", 1, 1)?,
            ),
            (Some(_), None) => {
                let ws = parse_opt_usize_strict(args, "--world-size", default_ws, 1)?;
                if ws % cp_tp != 0 || ws / cp_tp == 0 {
                    return Err(CoreError::Config(
                        "--world-size must be divisible by cp_size * tp_size",
                    ));
                }
                (ws, ws / cp_tp)
            }
            (None, Some(_)) => {
                let dp = parse_opt_usize_strict(args, "--dp-size", 1, 1)?;
                (
                    dp.checked_mul(cp_tp)
                        .ok_or(CoreError::Config("3D mesh world_size overflow"))?,
                    dp,
                )
            }
            (None, None) if raw_cp.is_some() || raw_tp.is_some() => (cp_tp, 1),
            (None, None) => (default_ws, default_ws),
        };
        if world_size < min_ws {
            return Err(CoreError::Config(
                "distributed world_size below minimum bound",
            ));
        }
        let nccl_unique_id = match extract_opt_str(args, "--nccl-unique-id")? {
            Some(s) => Some(s.trim().to_string()),
            None => std::env::var("TV_NCCL_UNIQUE_ID")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        };
        let cfg = Self {
            world_size,
            dp_size,
            cp_size,
            tp_size,
            ep_size,
            rank,
            nccl_unique_id,
            context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS,
        };
        let _ = cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> CoreResult<ParallelMesh3D> {
        let mesh = ParallelMesh3D::validate_new(self.dp_size, self.cp_size, self.tp_size)?;
        if mesh.world_size != self.world_size {
            return Err(CoreError::Config(
                "3D mesh mismatch: dp_size * cp_size * tp_size != world_size",
            ));
        }
        if self.rank >= self.world_size {
            return Err(CoreError::Config("--rank must be < --world-size"));
        }
        if self.ep_size == 0
            || self.ep_size > self.world_size
            || self.world_size % self.ep_size != 0
        {
            return Err(CoreError::Config(
                "--ep-size must satisfy 1 <= ep_size <= world_size and divide world_size",
            ));
        }
        if self.context_baseline_tokens == 0 {
            return Err(CoreError::Config("context_baseline_tokens must be >= 1"));
        }
        if let Some(ref hex) = self.nccl_unique_id {
            let _ = NcclUniqueId::from_hex(hex)?;
        }
        Ok(mesh)
    }

    #[must_use]
    pub const fn requested_topology_spec(&self) -> DistributedTopologySpec {
        DistributedTopologySpec::new(
            self.world_size,
            self.dp_size,
            self.cp_size,
            self.tp_size,
            self.ep_size,
        )
    }

    /// TV-28: Enforces pure Data Parallelism ONLY (`tp == 1, cp == 1, ep == 1`) fail-closed for
    /// `ddp`, `lora`, and `sft` (NEVER silently echoes `tp/cp/ep > 1` while running DP replication!).
    pub fn require_dp_only(&self, trainer_name: &str) -> CoreResult<DistributedTopologySpec> {
        let _ = self.validate()?;
        if self.tp_size > 1 || self.cp_size > 1 || self.ep_size > 1 {
            return Err(match trainer_name {
                "ddp" => CoreError::Unsupported(
                    "tv-train ddp implements Data Parallelism only: --tp-size > 1, --cp-size > 1, and --ep-size > 1 are unsupported (fail-closed)",
                ),
                "lora" => CoreError::Unsupported(
                    "tv-train lora implements Data Parallelism only: --tp-size > 1, --cp-size > 1, and --ep-size > 1 are unsupported (fail-closed)",
                ),
                "sft" => CoreError::Unsupported(
                    "tv-train sft implements Data Parallelism only: --tp-size > 1, --cp-size > 1, and --ep-size > 1 are unsupported (fail-closed)",
                ),
                _ => CoreError::Unsupported(
                    "DP-only trainer does not support --tp-size > 1, --cp-size > 1, or --ep-size > 1 (fail-closed)",
                ),
            });
        }
        Ok(self.requested_topology_spec())
    }

    /// TV-28: Enforces DP + EP only for `modular` (strictly rejects `--tp-size > 1` or `--cp-size > 1`).
    pub fn require_modular_dp_ep_only(&self) -> CoreResult<DistributedTopologySpec> {
        let _ = self.validate()?;
        if self.tp_size > 1 || self.cp_size > 1 {
            return Err(CoreError::Unsupported(
                "tv-train modular supports DP + EP only: --tp-size > 1 and --cp-size > 1 are unsupported (fail-closed)",
            ));
        }
        Ok(self.requested_topology_spec())
    }

    pub fn validate_expert_parallel(
        &self,
        num_experts: usize,
        top_k: usize,
    ) -> CoreResult<Option<(ExpertOwnerMap, ExpertParallelEngine)>> {
        if self.ep_size <= 1 {
            return Ok(None);
        }
        let map = ExpertOwnerMap::contiguous(num_experts, self.ep_size)?;
        Ok(Some((
            map.clone(),
            ExpertParallelEngine::new(map, top_k.min(num_experts).max(1))?,
        )))
    }

    /// Routes expert-parallel gradients through `ExpertParallelEngine` (`dispatch -> local_exec ->
    /// inverse_combine`), enforcing global route conservation before owner-partitioned sum reduction.
    pub fn route_expert_parallel_gradients(
        &self,
        num_experts: usize,
        top_k: usize,
        per_rank_grads: &[Vec<Vec<f32>>],
    ) -> CoreResult<Vec<Vec<f32>>> {
        let Some((owner_map, engine)) = self.validate_expert_parallel(num_experts, top_k)? else {
            return Err(CoreError::Config(
                "route_expert_parallel_gradients requires ep_size > 1",
            ));
        };
        if per_rank_grads.len() != self.ep_size {
            return Err(CoreError::InvalidLayout("per_rank_grads length != ep_size"));
        }
        let dim = per_rank_grads
            .first()
            .and_then(|r| r.first())
            .map_or(0, Vec::len);
        if dim == 0 {
            return Err(CoreError::InvalidLayout("empty expert gradient vector"));
        }
        let k = engine.top_k();
        let mut batches = Vec::with_capacity(self.ep_size);
        for (rank, r_grads) in per_rank_grads.iter().enumerate() {
            if r_grads.len() != num_experts || r_grads.iter().any(|g| g.len() != dim) {
                return Err(CoreError::InvalidLayout(
                    "expert gradient shape mismatch across EP ranks",
                ));
            }
            let routes = (0..k)
                .map(|j| (((rank + j) % num_experts) as u32, 1.0_f32 / (k as f32)))
                .collect();
            batches.push(RankLocalBatch {
                rank,
                hidden_dim: dim,
                tokens: vec![r_grads[rank % num_experts].clone()],
                assignments: vec![TokenRouteAssignment {
                    source_rank: rank,
                    local_token_idx: 0,
                    routes,
                    valid: true,
                }],
                control_digest: 0x5456_4550_5359_4E43_u64,
            });
        }
        let plan = engine.dispatch_tokens_variable(&batches)?;
        let local_out =
            engine.execute_local_experts(&plan, |_owner, _eid, _slot, g| Ok(g.to_vec()))?;
        if !engine
            .combine_with_inverse_permutation(&plan, &local_out)?
            .stats
            .route_conservation_ok
        {
            return Err(CoreError::NumericalFault(
                "ExpertParallelEngine route conservation failed",
            ));
        }
        let mut reduced = vec![vec![0.0_f32; dim]; num_experts];
        for (eid, dst) in reduced.iter_mut().enumerate() {
            let _ = owner_map.owner_of(eid as u32)?;
            for r_grads in per_rank_grads {
                for (d, &g) in dst.iter_mut().zip(r_grads[eid].iter()) {
                    *d += g;
                }
            }
        }
        Ok(reduced)
    }
}

/// Report returned by [`run_cuda_multi_gpu_lora_ddp`].
#[derive(Clone, Debug)]
pub struct MultiGpuLoraDdpReport {
    pub inner: MultiLayerLoraReport,
    pub world_size: usize,
    pub mesh: CudaDistributedMeshConfig,
    pub requested_topology: DistributedTopologySpec,
    pub actual_topology: DistributedTopologySpec,
    pub max_rank_adapter_diff: Option<f64>,
    pub nccl_allreduce_calls: u64,
}

/// Probes live CUDA driver availability, visible GPU count, and `libnccl.so.2` availability.
#[must_use]
pub fn probe_live_cuda_nccl_status() -> (bool, usize, bool) {
    #[cfg(feature = "cuda")]
    {
        let (cuda_ok, gpus) = tensvode_cuda_device::DynamicCudaDriver::open_system_or_env()
            .and_then(|drv| drv.enumerate_device_profiles())
            .map_or((false, 0), |p| (true, p.len()));
        (
            cuda_ok,
            gpus,
            tensvode_distributed_nccl::DynamicNcclLibrary::open_system_or_env().is_ok(),
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        (false, 0, false)
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::CudaDistributedMeshConfig;
    use crate::rsi_cuda_train::plan_vocab_chunk_rows;
    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_m4_trainers::{
        DdpFaultInjection, DdpTrainConfig, DdpTrainReport, PARAM_DDP_HEAD, det_init_vec,
        save_m4_ckpt, verify_ddp_single_rank_parity,
    };
    use crate::rsi_sft::{
        CheckpointSemanticBinding, MaskedSftSample, VersionedResumeCheckpoint,
        build_prx_assistant_sft_mask, compute_backbone_hiddens, l2_diff,
    };
    use crate::shard_schedule::{
        GlobalRankParityReport, PublishCoordinatorComm, SHARD_POLICY_VERSION,
        coordinate_rank0_publish_status, nonneg_f32_to_ordered_u32, ordered_u32_to_nonneg_f32,
    };
    use std::{
        collections::{BTreeMap, BTreeSet},
        path::Path,
        sync::Arc,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::ParamId;
    use tensvode_cuda_core::CudaTrainBackwardSession;
    use tensvode_cuda_device::DynamicCudaDriver;
    use tensvode_distributed_nccl::{DynamicNcclLibrary, NcclCommGroup, NcclUniqueId};
    use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
    use tensvode_loader_manifest::sha2::{hex_lower, sha256};
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
    use tensvode_optimizer_state::ParamMomentState;
    use tensvode_trainer_loop::modular_loop::{
        ModularStepGradients, ModularSupernetTrainer, ReducedModularStepGradients,
    };

    /// RAII per-GPU primary context, dedicated NCCL comm stream, and scalar collective buffers.
    pub(super) struct CudaRankCommGuard {
        driver: Arc<DynamicCudaDriver>,
        ordinal: usize,
        primary_ctx: usize,
        comm_stream: usize,
        scalar_ptrs: [u64; 4],
        allocs: Vec<u64>,
    }

    impl CudaRankCommGuard {
        fn new(driver: Arc<DynamicCudaDriver>, ordinal: usize) -> CoreResult<Self> {
            let primary_ctx = driver.retain_and_set_primary_context(ordinal)?;
            let comm_stream = driver
                .create_stream()
                .inspect_err(|_| driver.release_primary_context(ordinal))?;
            let mut g = Self {
                driver,
                ordinal,
                primary_ctx,
                comm_stream,
                scalar_ptrs: [0; 4],
                allocs: Vec::new(),
            };
            for i in 0..4 {
                g.scalar_ptrs[i] = g.alloc_comm_bytes(256)?;
            }
            Ok(g)
        }
        pub(super) fn bind(&self) -> CoreResult<()> {
            self.driver.set_current_context(self.primary_ctx)
        }
        fn alloc_comm_bytes(&mut self, bytes: usize) -> CoreResult<u64> {
            self.bind()?;
            let p = self.driver.alloc_device_bytes(bytes.max(256))?;
            self.allocs.push(p);
            Ok(p)
        }
        fn htod_async(&self, dptr: u64, bytes: &[u8]) -> CoreResult<()> {
            self.bind()?;
            self.driver.memcpy_htod_async(dptr, bytes, self.comm_stream)
        }
        fn dtoh_sync(&self, dptr: u64, out: &mut [u8]) -> CoreResult<()> {
            self.bind()?;
            self.driver.memcpy_dtoh_async(out, dptr, self.comm_stream)?;
            self.driver.synchronize_stream(self.comm_stream)
        }
        fn upload_f32_sync(&self, dptr: u64, vals: &[f32]) -> CoreResult<()> {
            let b: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.htod_async(dptr, &b)?;
            self.driver.synchronize_stream(self.comm_stream)
        }
        fn sync_comm(&self) -> CoreResult<()> {
            self.bind()?;
            self.driver.synchronize_stream(self.comm_stream)
        }
    }

    impl Drop for CudaRankCommGuard {
        fn drop(&mut self) {
            let _ = self.driver.set_current_context(self.primary_ctx);
            let _ = self.driver.synchronize_stream(self.comm_stream);
            for &p in &self.allocs {
                let _ = self.driver.free_device_bytes(p);
            }
            self.driver.destroy_stream(self.comm_stream);
            self.driver.release_primary_context(self.ordinal);
        }
    }

    /// Multi-GPU CUDA + NCCL cluster with strict RAII drop order (`nccl` -> `sessions` -> `guards`).
    pub(super) struct CudaNcclCluster {
        pub(super) nccl: NcclCommGroup,
        pub(super) sessions: Vec<CudaTrainBackwardSession>,
        pub(super) guards: Vec<CudaRankCommGuard>,
        _driver: Arc<DynamicCudaDriver>,
    }

    impl CudaNcclCluster {
        pub(super) fn open(mesh_cfg: &CudaDistributedMeshConfig) -> CoreResult<Self> {
            let _ = mesh_cfg.validate()?;
            let driver = Arc::new(DynamicCudaDriver::open_system_or_env()?);
            let profiles = driver.enumerate_device_profiles()?;
            let ordinals: Vec<usize> = if mesh_cfg.nccl_unique_id.is_some() {
                if profiles.is_empty() {
                    return Err(CoreError::Unsupported(
                        "CUDA multi-GPU NCCL DDP requires >= 1 live NVIDIA GPU",
                    ));
                }
                vec![mesh_cfg.rank % profiles.len()]
            } else if profiles.len() < mesh_cfg.world_size {
                return Err(CoreError::Unsupported(
                    "CUDA multi-GPU NCCL DDP requires >= world_size live NVIDIA GPUs (fail-closed; no CPU downgrade)",
                ));
            } else {
                (0..mesh_cfg.world_size).collect()
            };
            let nccl_lib = Arc::new(DynamicNcclLibrary::open_system_or_env()?);
            let (mut guards, mut sessions) = (
                Vec::with_capacity(ordinals.len()),
                Vec::with_capacity(ordinals.len()),
            );
            for &ord in &ordinals {
                let guard = CudaRankCommGuard::new(Arc::clone(&driver), ord)?;
                sessions.push(CudaTrainBackwardSession::new(
                    Arc::clone(&driver),
                    guard.primary_ctx,
                    profiles[ord].sm,
                )?);
                guards.push(guard);
            }
            let nccl = if let Some(ref hex_uid) = mesh_cfg.nccl_unique_id {
                guards[0].bind()?;
                NcclCommGroup::init_rank_with_unique_id(
                    nccl_lib,
                    mesh_cfg.world_size,
                    mesh_cfg.rank,
                    NcclUniqueId::from_hex(hex_uid)?,
                )?
            } else {
                NcclCommGroup::init_all(nccl_lib, mesh_cfg.world_size)?
            };
            Ok(Self {
                nccl,
                sessions,
                guards,
                _driver: driver,
            })
        }
        pub(super) fn local_ranks(&self) -> usize {
            self.guards.len()
        }
        fn comm_streams(&self) -> Vec<usize> {
            self.guards.iter().map(|g| g.comm_stream).collect()
        }
        pub(super) fn alloc_on_rank(&mut self, r: usize, bytes: usize) -> CoreResult<u64> {
            self.guards[r].bind()?;
            self.sessions[r].alloc_managed(bytes)
        }
        pub(super) fn alloc_arr<const N: usize>(
            &mut self,
            r: usize,
            bytes: [usize; N],
        ) -> CoreResult<[u64; N]> {
            self.guards[r].bind()?;
            let mut out = [0_u64; N];
            for (dst, b) in out.iter_mut().zip(bytes) {
                *dst = self.sessions[r].alloc_managed(b)?;
            }
            Ok(out)
        }
        pub(super) fn sync_all_compute(&self) -> CoreResult<()> {
            for s in &self.sessions {
                s.sync_stream()?;
            }
            Ok(())
        }
        pub(super) fn sync_all_comm(&self) -> CoreResult<()> {
            for g in &self.guards {
                g.sync_comm()?;
            }
            Ok(())
        }
        pub(super) fn all_reduce_stats_f64(&self, local: &[[f64; 2]]) -> CoreResult<Vec<[f64; 2]>> {
            let (n, mut s_ptrs, mut r_ptrs) = (self.local_ranks(), Vec::new(), Vec::new());
            for r in 0..n {
                let mut buf = [0_u8; 16];
                buf[..8].copy_from_slice(&local[r][0].to_le_bytes());
                buf[8..].copy_from_slice(&local[r][1].to_le_bytes());
                self.guards[r].htod_async(self.guards[r].scalar_ptrs[0], &buf)?;
                s_ptrs.push(self.guards[r].scalar_ptrs[0]);
                r_ptrs.push(self.guards[r].scalar_ptrs[1]);
            }
            self.nccl.grouped_device_all_reduce_sum_f64_with_ctx(
                &s_ptrs,
                &r_ptrs,
                2,
                &self.comm_streams(),
                |r| self.guards[r].bind(),
            )?;
            self.sync_all_comm()?;
            (0..n)
                .map(|r| {
                    let mut b = [0_u8; 16];
                    self.guards[r].dtoh_sync(self.guards[r].scalar_ptrs[1], &mut b)?;
                    Ok([
                        f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
                        f64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
                    ])
                })
                .collect()
        }
        pub(super) fn all_reduce_vote_min_u32(&self, local_votes: &[u32]) -> CoreResult<Vec<u32>> {
            let (n, mut s_ptrs, mut r_ptrs) = (self.local_ranks(), Vec::new(), Vec::new());
            for r in 0..n {
                self.guards[r]
                    .htod_async(self.guards[r].scalar_ptrs[2], &local_votes[r].to_le_bytes())?;
                s_ptrs.push(self.guards[r].scalar_ptrs[2]);
                r_ptrs.push(self.guards[r].scalar_ptrs[3]);
            }
            self.nccl.grouped_device_all_reduce_min_u32_with_ctx(
                &s_ptrs,
                &r_ptrs,
                &self.comm_streams(),
                |r| self.guards[r].bind(),
            )?;
            self.sync_all_comm()?;
            (0..n)
                .map(|r| {
                    let mut b = [0_u8; 4];
                    self.guards[r].dtoh_sync(self.guards[r].scalar_ptrs[3], &mut b)?;
                    Ok(u32::from_le_bytes(b))
                })
                .collect()
        }
        pub(super) fn all_reduce_device_f32(
            &self,
            s_ptrs: &[u64],
            r_ptrs: &[u64],
            count: usize,
        ) -> CoreResult<()> {
            self.sync_all_compute()?;
            self.nccl.grouped_device_all_reduce_sum_f32_with_ctx(
                s_ptrs,
                r_ptrs,
                count,
                &self.comm_streams(),
                |r| self.guards[r].bind(),
            )?;
            self.sync_all_comm()
        }
        /// TV-22: Verifies cross-rank weight consistency GLOBALLY across ALL `world_size` ranks via
        /// NCCL collectives (SHA-256 word/complement MIN consensus + global mean/max-dev/RMS) so
        /// external `TV_NCCL_UNIQUE_ID` multi-process mode (`local_ranks == 1`) NEVER fakes `0.0`!
        pub(super) fn verify_global_weights_consistency(
            &mut self,
            world_size: usize,
            per_rank_weights: &[Vec<f32>],
        ) -> CoreResult<GlobalRankParityReport> {
            let n = self.local_ranks();
            if per_rank_weights.len() != n || per_rank_weights.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "verify_global_weights_consistency rank mismatch",
                ));
            }
            let len = per_rank_weights[0].len();
            if per_rank_weights.iter().any(|w| w.len() != len) {
                return Err(CoreError::InvalidLayout(
                    "weight vector length mismatch across ranks",
                ));
            }
            let local_fin_votes: Vec<u32> = per_rank_weights
                .iter()
                .map(|w| u32::from(w.iter().all(|v| v.is_finite())))
                .collect();
            if self.all_reduce_vote_min_u32(&local_fin_votes)?[0] == 0 {
                return Ok(GlobalRankParityReport {
                    world_size,
                    verified_across_all_ranks: true,
                    bit_exact_across_all_ranks: false,
                    max_rank_weight_diff: Some(f64::INFINITY),
                    rms_rank_deviation: Some(f64::INFINITY),
                });
            }
            // 1. Exact SHA-256 consensus across ALL ranks via NCCL MIN u32 on words & complements.
            let digests: Vec<[u8; 32]> = per_rank_weights
                .iter()
                .map(|w| {
                    let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
                    sha256(&bytes)
                })
                .collect();
            let mut bit_exact = true;
            for wi in 0..8 {
                let words: Vec<u32> = digests
                    .iter()
                    .map(|d| {
                        u32::from_le_bytes([d[wi * 4], d[wi * 4 + 1], d[wi * 4 + 2], d[wi * 4 + 3]])
                    })
                    .collect();
                let inv_words: Vec<u32> = words.iter().map(|&w| !w).collect();
                let min_w = self.all_reduce_vote_min_u32(&words)?;
                let min_inv = self.all_reduce_vote_min_u32(&inv_words)?;
                for r in 0..n {
                    if min_w[r] != words[r] || min_inv[r] != inv_words[r] {
                        bit_exact = false;
                    }
                }
            }
            // 2. Global elementwise mean via GPU VRAM NCCL AllReduce SUM -> local max-dev & sum-sq!
            let (mut s_ptrs, mut r_ptrs) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for r in 0..n {
                let (ds, dr) = (
                    self.guards[r].alloc_comm_bytes(len.max(1) * 4)?,
                    self.guards[r].alloc_comm_bytes(len.max(1) * 4)?,
                );
                self.guards[r].upload_f32_sync(ds, &per_rank_weights[r])?;
                s_ptrs.push(ds);
                r_ptrs.push(dr);
            }
            self.all_reduce_device_f32(&s_ptrs, &r_ptrs, len)?;
            let inv_w = 1.0_f64 / (world_size.max(1) as f64);
            let mut local_stats = Vec::with_capacity(n);
            let mut inv_max_votes = Vec::with_capacity(n);
            for r in 0..n {
                let mut bytes = vec![0_u8; len * 4];
                self.guards[r].dtoh_sync(r_ptrs[r], &mut bytes)?;
                let mut lmax = 0.0_f64;
                let mut lsq = 0.0_f64;
                for (c, &lw) in bytes.chunks_exact(4).zip(per_rank_weights[r].iter()) {
                    let mean = f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])) * inv_w;
                    let dev = (f64::from(lw) - mean).abs();
                    if dev > lmax {
                        lmax = dev;
                    }
                    lsq += dev * dev;
                }
                local_stats.push([lsq, 0.0]);
                inv_max_votes.push(!nonneg_f32_to_ordered_u32(lmax as f32));
            }
            let global_sq = self.all_reduce_stats_f64(&local_stats)?[0][0];
            let min_inv_max = self.all_reduce_vote_min_u32(&inv_max_votes)?[0];
            let global_max_dev = f64::from(ordered_u32_to_nonneg_f32(!min_inv_max));
            let rms_dev = (global_sq / ((world_size.max(1) * len.max(1)) as f64)).sqrt();
            let max_diff = if bit_exact {
                0.0_f64
            } else {
                (2.0 * global_max_dev)
                    .max(rms_dev)
                    .max(f64::from(f32::EPSILON))
            };
            Ok(GlobalRankParityReport {
                world_size,
                verified_across_all_ranks: true,
                bit_exact_across_all_ranks: bit_exact,
                max_rank_weight_diff: Some(max_diff),
                rms_rank_deviation: Some(rms_dev),
            })
        }
    }

    impl PublishCoordinatorComm for CudaNcclCluster {
        fn barrier_pre_publish(&self) -> CoreResult<()> {
            let _ = self.all_reduce_vote_min_u32(&vec![1_u32; self.local_ranks()])?;
            Ok(())
        }

        fn all_reduce_commit_vote(&self, local_ok: bool) -> CoreResult<bool> {
            let votes = vec![u32::from(local_ok); self.local_ranks()];
            Ok(self.all_reduce_vote_min_u32(&votes)?[0] == 1)
        }

        fn broadcast_digest_from_writer(
            &self,
            is_writer: bool,
            digest: Option<[u8; 32]>,
        ) -> CoreResult<[u8; 32]> {
            let n = self.local_ranks();
            let src_bytes = if is_writer {
                Some(digest.ok_or(CoreError::ArtifactVerify(
                    "writer rank missing 32-byte digest for NCCL broadcast",
                ))?)
            } else {
                None
            };
            let mut out = [0_u8; 32];
            for wi in 0..8 {
                let word = match src_bytes {
                    Some(ref b) => {
                        u32::from_le_bytes([b[wi * 4], b[wi * 4 + 1], b[wi * 4 + 2], b[wi * 4 + 3]])
                    }
                    None => u32::MAX,
                };
                let recv = self.all_reduce_vote_min_u32(&vec![word; n])?[0];
                out[wi * 4..(wi + 1) * 4].copy_from_slice(&recv.to_le_bytes());
            }
            Ok(out)
        }
    }

    pub(super) fn load_masked_prx_dataset(
        model_dir: &Path,
        ds: &Path,
        manifest: Option<&Path>,
        max_seq: usize,
    ) -> CoreResult<(String, Vec<MaskedSftSample>, usize)> {
        let raw = std::fs::read_to_string(ds)
            .map_err(|e| CoreError::IoError(format!("read dataset {}: {e}", ds.display())))?;
        let ingest = ingest_prx_trajectory_jsonl(&raw, manifest, true)?;
        ingest.require_trainable()?;
        let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
            .map_err(|e| CoreError::IoError(format!("read tokenizer.json: {e}")))?;
        let tok = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
        let enc_fn = |text: &str| -> CoreResult<Vec<u32>> {
            Ok(tok
                .encode_bytes(text.as_bytes(), None)?
                .tokens
                .into_iter()
                .map(|t| t.0)
                .collect())
        };
        let (mut masked, mut sup) = (Vec::new(), 0_usize);
        for s in &ingest.accepted {
            let m = build_prx_assistant_sft_mask(s, &enc_fn, max_seq)?;
            if m.supervised_tokens > 0 {
                sup += m.supervised_tokens;
                masked.push(m);
            }
        }
        if masked.is_empty() {
            return Err(CoreError::Config(
                "CUDA multi-GPU dataset produced zero supervised tokens",
            ));
        }
        Ok((ingest.dataset_sha256, masked, sup))
    }

    /// TV-21: Reduces locally computed `ModularStepGradients` across CUDA GPUs via REAL GPU VRAM
    /// NCCL collectives (`D_global`, hit-mask, flat AMP-scaled gradients, two-phase `N09` finiteness
    /// voting) BEFORE the optimizer step and returns `ReducedModularStepGradients`!
    pub(super) fn run_cuda_nccl_modular_step_reduce_impl(
        mesh_cfg: &CudaDistributedMeshConfig,
        trainers: &[ModularSupernetTrainer],
        step_grads: &[ModularStepGradients],
    ) -> CoreResult<(ReducedModularStepGradients, u64)> {
        let mut cluster = CudaNcclCluster::open(mesh_cfg)?;
        let n = cluster.local_ranks();
        if trainers.len() != n || step_grads.len() != n || n == 0 {
            return Err(CoreError::InvalidLayout(
                "modular step reduce rank count mismatch",
            ));
        }
        let mut nccl_calls = 0_u64;
        // 1. Reduce D_global & weighted full/kd losses via GPU VRAM f64 AllReduce.
        let local_d: Vec<[f64; 2]> = step_grads
            .iter()
            .map(|sg| {
                [
                    sg.local_valid_denom as f64,
                    sg.full_loss * (sg.local_valid_denom as f64),
                ]
            })
            .collect();
        let red_d = cluster.all_reduce_stats_f64(&local_d)?;
        nccl_calls += 1;
        let d_global = red_d[0][0].round() as usize;
        let global_full_loss = if d_global > 0 {
            red_d[0][1] / (d_global as f64)
        } else {
            step_grads[0].full_loss
        };

        let local_kd: Vec<[f64; 2]> = step_grads
            .iter()
            .map(|sg| [sg.joint_subnet_kd_loss * (sg.local_valid_denom as f64), 0.0])
            .collect();
        let red_kd = cluster.all_reduce_stats_f64(&local_kd)?;
        nccl_calls += 1;
        let global_kd_loss = if d_global > 0 {
            red_kd[0][0] / (d_global as f64)
        } else {
            0.0
        };

        if d_global == 0 {
            return Ok((
                ReducedModularStepGradients {
                    stage: step_grads[0].stage,
                    full_loss: global_full_loss,
                    joint_subnet_kd_loss: global_kd_loss,
                    teacher_snapshot_digest: step_grads[0].teacher_snapshot_digest,
                    d_global: 0,
                    global_all_finite: true,
                    frozen_step_scale: step_grads[0].frozen_step_scale,
                    grads_are_amp_scaled: true,
                    active_param_ids: BTreeSet::new(),
                    reduced_grads: BTreeMap::new(),
                    staged_router_hits: step_grads[0].staged_router_hits.clone(),
                    staged_masks: step_grads[0].staged_masks.clone(),
                },
                nccl_calls,
            ));
        }

        // 2. Globally merge active (hit on >= 1 rank) ParamIds via GPU VRAM f32 AllReduce.
        let ordered_ids = trainers[0].ordered_param_ids();
        let mlen = ordered_ids.len();
        let (mut ms_ptrs, mut mr_ptrs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for r in 0..n {
            let bits: Vec<f32> = ordered_ids
                .iter()
                .map(|pid| {
                    if step_grads[r].local_hit_params.contains(pid) {
                        1.0_f32
                    } else {
                        0.0_f32
                    }
                })
                .collect();
            let (ds, dr) = (
                cluster.guards[r].alloc_comm_bytes(mlen * 4)?,
                cluster.guards[r].alloc_comm_bytes(mlen * 4)?,
            );
            cluster.guards[r].upload_f32_sync(ds, &bits)?;
            ms_ptrs.push(ds);
            mr_ptrs.push(dr);
        }
        cluster.all_reduce_device_f32(&ms_ptrs, &mr_ptrs, mlen)?;
        nccl_calls += 1;
        let mut mask_bytes = vec![0_u8; mlen * 4];
        cluster.guards[0].dtoh_sync(mr_ptrs[0], &mut mask_bytes)?;
        let active_param_ids: BTreeSet<ParamId> = ordered_ids
            .iter()
            .zip(mask_bytes.chunks_exact(4))
            .filter_map(|(&pid, c)| {
                let hits = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                (hits > 0.0 && !trainers[0].tracker.is_frozen(pid)).then_some(pid)
            })
            .collect();

        // 3. Flatten AMP-scaled denom-weighted grads, AllReduce on GPU VRAM, & two-phase N09 vote!
        let mut flats = Vec::with_capacity(n);
        let mut pre_votes = Vec::with_capacity(n);
        for r in 0..n {
            let w = (step_grads[r].local_valid_denom as f64) / (d_global as f64);
            let f = trainers[r].flatten_grads_for_allreduce(&step_grads[r], w, true)?;
            pre_votes.push(u32::from(f.iter().all(|v| v.is_finite())));
            flats.push(f);
        }
        let pre_ok = cluster.all_reduce_vote_min_u32(&pre_votes)?;
        nccl_calls += 1;
        let flen = flats[0].len();
        let (mut gs_ptrs, mut gr_ptrs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for r in 0..n {
            let (ds, dr) = (
                cluster.guards[r].alloc_comm_bytes(flen * 4)?,
                cluster.guards[r].alloc_comm_bytes(flen * 4)?,
            );
            cluster.guards[r].upload_f32_sync(ds, &flats[r])?;
            gs_ptrs.push(ds);
            gr_ptrs.push(dr);
        }
        cluster.all_reduce_device_f32(&gs_ptrs, &gr_ptrs, flen)?;
        nccl_calls += 1;
        let mut post_votes = Vec::with_capacity(n);
        let mut rank0_flat = Vec::new();
        for r in 0..n {
            let mut bytes = vec![0_u8; flen * 4];
            cluster.guards[r].dtoh_sync(gr_ptrs[r], &mut bytes)?;
            let vals: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            post_votes.push(u32::from(
                pre_ok[r] == 1 && vals.iter().all(|v| v.is_finite()),
            ));
            if r == 0 {
                rank0_flat = vals;
            }
        }
        let global_all_finite = cluster.all_reduce_vote_min_u32(&post_votes)?[0] == 1;
        nccl_calls += 1;
        let (unflat_map, local_fin) = trainers[0].unflatten_reduced_grads(&rank0_flat, 1.0)?;
        let reduced_grads: BTreeMap<ParamId, Vec<f32>> = unflat_map
            .into_iter()
            .filter(|(pid, _)| active_param_ids.contains(pid))
            .collect();
        Ok((
            ReducedModularStepGradients {
                stage: step_grads[0].stage,
                full_loss: global_full_loss,
                joint_subnet_kd_loss: global_kd_loss,
                teacher_snapshot_digest: step_grads[0].teacher_snapshot_digest,
                d_global,
                global_all_finite: global_all_finite && local_fin,
                frozen_step_scale: step_grads[0].frozen_step_scale,
                grads_are_amp_scaled: true,
                active_param_ids,
                reduced_grads,
                staged_router_hits: step_grads[0].staged_router_hits.clone(),
                staged_masks: step_grads[0].staged_masks.clone(),
            },
            nccl_calls,
        ))
    }

    pub(super) fn run_cuda_nccl_ddp_training_impl(
        model_dir: Option<&Path>,
        dataset_path: Option<&Path>,
        cfg: &DdpTrainConfig,
        mesh_cfg: &CudaDistributedMeshConfig,
        resume_ckpt: Option<&Path>,
        save_ckpt: Option<&Path>,
    ) -> CoreResult<DdpTrainReport> {
        if cfg.world_size < 2 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
            return Err(CoreError::Config(
                "CUDA NCCL DDP requires --world-size >= 2, --steps >= 1, --lr > 0",
            ));
        }
        // TV-28: CUDA NCCL DDP implements Data Parallelism only; fail closed on tp/cp/ep > 1!
        let requested_topology = mesh_cfg.requested_topology_spec();
        let actual_topology = mesh_cfg.require_dp_only("ddp")?;
        if actual_topology.world_size != cfg.world_size {
            return Err(CoreError::Config(
                "CUDA NCCL DDP mesh world_size != cfg.world_size",
            ));
        }
        let mut cluster = CudaNcclCluster::open(mesh_cfg)?;
        let (model_id, base_sha, ds_sha, h_dim, v_size, mut init_w, all_h, all_tgts) =
            match (model_dir, dataset_path) {
                (Some(_), None) => {
                    return Err(CoreError::Config(
                        "DDP with --model requires paired --dataset",
                    ));
                }
                (None, Some(_)) => {
                    return Err(CoreError::Config(
                        "DDP with --dataset requires paired --model",
                    ));
                }
                (Some(mdir), Some(dpath)) => {
                    let (dsha, masked, _) =
                        load_masked_prx_dataset(mdir, dpath, None, cfg.max_seq_len)?;
                    let mid = mdir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("hf-model")
                        .to_string();
                    let rec = compute_model_identity_receipt(
                        Some(mdir),
                        &mid,
                        "hf-cuda-nccl-ddp",
                        None,
                        Some(&cfg.run_id),
                    )?;
                    let engine = load_local_model_engine(mdir)?;
                    let model = engine.model();
                    let hiddens = compute_backbone_hiddens(model, &masked)?;
                    let (hd, vs, mut fh, mut ft) = (
                        model.config.hidden_dim,
                        model.config.vocab_size,
                        Vec::new(),
                        Vec::new(),
                    );
                    for (s, h) in masked.iter().zip(hiddens.iter()) {
                        for (t, opt) in s.target_ids.iter().enumerate() {
                            if let Some(tgt) = *opt {
                                fh.extend_from_slice(&h[t * hd..(t + 1) * hd]);
                                ft.push(tgt);
                            }
                        }
                    }
                    (
                        mid,
                        rec.base_sha256,
                        dsha,
                        hd,
                        vs,
                        model.heads.lm_head.weight.clone(),
                        fh,
                        ft,
                    )
                }
                (None, None) => {
                    let (hd, vs, n_tok) = (16_usize, 32_usize, cfg.world_size * 4);
                    (
                        "ddp-micro-lm".to_string(),
                        hex_lower(&sha256(b"ddp-micro-model-v1")),
                        hex_lower(&sha256(b"ddp-micro-dataset-v1")),
                        hd,
                        vs,
                        det_init_vec(hd * vs, cfg.seed, 0.08),
                        det_init_vec(n_tok * hd, cfg.seed.wrapping_add(17), 0.5),
                        (0..n_tok).map(|i| (i * 5 + 3) % vs).collect(),
                    )
                }
            };

        let ddp_binding = CheckpointSemanticBinding {
            algorithm: format!(
                "ddp-lm-head:shard_v{SHARD_POLICY_VERSION}:ws={}:rem=pad_masked:seed={}",
                cfg.world_size, cfg.seed
            ),
            rank: None,
            alpha_bits: None,
            registry_digest: hex_lower(&sha256(b"ddp.lm_head.weight")),
            params: vec![(
                PARAM_DDP_HEAD,
                "ddp.lm_head.weight".to_string(),
                init_w.len(),
            )],
        };
        let (mut init_step_t, mut init_global_step) = (0_u64, 0_u64);
        let (mut init_m, mut init_v) = (vec![0.0_f32; init_w.len()], vec![0.0_f32; init_w.len()]);
        if let Some(rp) = resume_ckpt {
            let loaded = VersionedResumeCheckpoint::load_verified_with_binding_and_seed(
                rp,
                Some(&base_sha),
                Some(&ds_sha),
                cfg.seed,
                &ddp_binding,
            )?;
            init_w.clone_from(loaded.inner.master_weights.get(&PARAM_DDP_HEAD).ok_or(
                CoreError::ArtifactCorrupted("DDP ckpt missing ParamId(600)"),
            )?);
            (init_global_step, init_step_t) =
                (loaded.inner.global_step, loaded.inner.optimizer.step_count);
            if let Some(mom) = loaded.inner.optimizer.moments.get(&PARAM_DDP_HEAD) {
                if mom.exp_avg.len() == init_m.len() && mom.exp_avg_sq.len() == init_v.len() {
                    init_m.copy_from_slice(&mom.exp_avg);
                    init_v.copy_from_slice(&mom.exp_avg_sq);
                }
            }
        }
        let (w_before, param_len, world) = (init_w.clone(), init_w.len(), cfg.world_size);
        let mut rank_shards: Vec<(Vec<f32>, Vec<i32>)> = vec![(Vec::new(), Vec::new()); world];
        let active_ranks = if cfg.inject_fault == DdpFaultInjection::ZeroTokenRank {
            world - 1
        } else {
            world
        };
        for (idx, &tgt) in all_tgts.iter().enumerate() {
            let r = idx % active_ranks.max(1);
            rank_shards[r]
                .0
                .extend_from_slice(&all_h[idx * h_dim..(idx + 1) * h_dim]);
            rank_shards[r].1.push(tgt as i32);
        }

        let local_n = cluster.local_ranks();
        let rank_ids: Vec<usize> = if mesh_cfg.nccl_unique_id.is_some() {
            vec![mesh_cfg.rank]
        } else {
            (0..world).collect()
        };
        let max_rows = rank_ids
            .iter()
            .map(|&gr| rank_shards[gr].1.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let chunk_rows = plan_vocab_chunk_rows(max_rows, v_size, 2, None)?;
        let (pb, xb, tb, lb) = (
            param_len * 4,
            max_rows * h_dim * 4,
            max_rows * 4,
            chunk_rows * v_size * 4,
        );
        let mut rbufs = Vec::with_capacity(local_n);
        for r in 0..local_n {
            let b = cluster.alloc_arr(r, [pb, pb, pb, pb, pb, xb, tb, lb, lb, chunk_rows * 4])?;
            cluster.sessions[r].upload_f32(b[0], &init_w)?;
            cluster.sessions[r].upload_f32(b[3], &init_m)?;
            cluster.sessions[r].upload_f32(b[4], &init_v)?;
            let gr = rank_ids[r];
            if !rank_shards[gr].1.is_empty() {
                cluster.sessions[r].upload_f32(b[5], &rank_shards[gr].0)?;
                cluster.sessions[r].upload_i32(b[6], &rank_shards[gr].1)?;
            }
            rbufs.push(b);
        }
        let (send_ptrs, recv_ptrs): (Vec<u64>, Vec<u64>) =
            rbufs.iter().map(|b| (b[1], b[2])).unzip();
        let (mut host_losses, mut host_grad) =
            (vec![0.0_f32; chunk_rows], vec![0.0_f32; param_len]);
        let (mut loss_start, mut loss_end, mut steps_applied, mut steps_skipped, mut global_tokens) =
            (0.0_f64, 0.0_f64, 0_usize, 0_usize, 0_usize);
        let (beta1, beta2, eps) = (0.9_f32, 0.999_f32, 1e-8_f32);
        for step_idx in 0..cfg.steps {
            let (mut local_stats, mut pre_votes) =
                (Vec::with_capacity(local_n), Vec::with_capacity(local_n));
            for r in 0..local_n {
                let (gr, b, sess) = (rank_ids[r], rbufs[r], &cluster.sessions[r]);
                let n_rows = rank_shards[gr].1.len();
                sess.zero_device_f32(b[1], param_len)?;
                let (mut local_loss, mut off) = (0.0_f64, 0_usize);
                while off < n_rows {
                    let cur = (n_rows - off).min(chunk_rows);
                    let (x_off, t_off) =
                        (b[5] + ((off * h_dim * 4) as u64), b[6] + ((off * 4) as u64));
                    sess.launch_matmul_f32(
                        x_off,
                        b[0],
                        0,
                        b[7],
                        cur as u32,
                        h_dim as u32,
                        v_size as u32,
                        false,
                    )?;
                    sess.launch_chunked_ce_fwd_bwd(
                        b[7],
                        t_off,
                        b[8],
                        b[9],
                        cur as u32,
                        v_size as u32,
                        1.0_f32,
                    )?;
                    sess.download_f32(b[9], &mut host_losses[..cur])?;
                    local_loss += host_losses[..cur]
                        .iter()
                        .map(|&v| f64::from(v))
                        .sum::<f64>();
                    sess.launch_matmul_tn_f32(
                        x_off,
                        b[8],
                        b[1],
                        cur as u32,
                        h_dim as u32,
                        v_size as u32,
                        off > 0,
                    )?;
                    off += cur;
                }
                sess.sync_stream()?;
                if step_idx == 0 && param_len > 0 {
                    match cfg.inject_fault {
                        DdpFaultInjection::InfRank if gr == world - 1 => {
                            cluster.guards[r].upload_f32_sync(b[1], &[f32::INFINITY])?
                        }
                        DdpFaultInjection::FiniteOverflow => {
                            cluster.guards[r].upload_f32_sync(b[1], &[3.0e38_f32])?
                        }
                        _ => {}
                    }
                }
                sess.download_f32(b[1], &mut host_grad)?;
                local_stats.push([local_loss, n_rows as f64]);
                pre_votes.push(u32::from(
                    local_loss.is_finite() && host_grad.iter().all(|v| v.is_finite()),
                ));
            }
            let (red_stats, pre_ok) = (
                cluster.all_reduce_stats_f64(&local_stats)?,
                cluster.all_reduce_vote_min_u32(&pre_votes)?,
            );
            let (g_loss_sum, g_toks) = (red_stats[0][0], red_stats[0][1]);
            global_tokens = g_toks.round() as usize;
            if g_toks <= 0.0 {
                return Err(CoreError::NumericalFault(
                    "CUDA NCCL DDP global valid token count is zero (N09)",
                ));
            }
            let mean_loss = g_loss_sum / g_toks;
            if step_idx == 0 {
                loss_start = mean_loss;
            }
            loss_end = mean_loss;
            cluster.all_reduce_device_f32(&send_ptrs, &recv_ptrs, param_len)?;
            let mut post_votes = Vec::with_capacity(local_n);
            for r in 0..local_n {
                cluster.sessions[r].download_f32(rbufs[r][2], &mut host_grad)?;
                post_votes.push(u32::from(
                    pre_ok[r] == 1 && host_grad.iter().all(|v| v.is_finite()),
                ));
            }
            if cluster.all_reduce_vote_min_u32(&post_votes)?[0] == 0 {
                steps_skipped += 1;
                continue;
            }
            let (inv_g, t) = (
                (1.0_f64 / g_toks) as f32,
                (init_step_t + steps_applied as u64 + 1) as i32,
            );
            let (ib1, ib2) = (1.0 / (1.0 - beta1.powi(t)), 1.0 / (1.0 - beta2.powi(t)));
            for r in 0..local_n {
                let b = rbufs[r];
                cluster.sessions[r].launch_adamw_step_f32(
                    b[0],
                    b[2],
                    b[3],
                    b[4],
                    param_len as u32,
                    cfg.lr as f32,
                    beta1,
                    beta2,
                    eps,
                    0.0,
                    ib1,
                    ib2,
                    inv_g,
                )?;
            }
            cluster.sync_all_compute()?;
            steps_applied += 1;
        }
        let _ = cluster.all_reduce_vote_min_u32(&vec![1_u32; local_n])?;
        let mut per_rank_w = vec![vec![0.0_f32; param_len]; local_n];
        for r in 0..local_n {
            cluster.sessions[r].download_f32(rbufs[r][0], &mut per_rank_w[r])?;
        }
        // TV-22: Global cross-process weight consistency check via NCCL across ALL world_size ranks!
        let global_parity = cluster.verify_global_weights_consistency(world, &per_rank_w)?;
        let verified_max_diff = global_parity.max_rank_weight_diff;
        let max_rank_diff = verified_max_diff.unwrap_or(f64::NAN);
        let is_global_rank_0 = mesh_cfg.nccl_unique_id.is_none() || mesh_cfg.rank == 0;
        // TV-22: Capture ALL rank-0 checkpoint operations (moment download + save_m4_ckpt) inside
        // the coordinator closure BEFORE the collective vote so NO local error can hang peer ranks!
        let end_step = init_global_step + steps_applied as u64;
        let publish_res =
            coordinate_rank0_publish_status(is_global_rank_0, &cluster, || -> CoreResult<()> {
                if let Some(sp) = save_ckpt {
                    let (mut final_m, mut final_v) =
                        (vec![0.0_f32; param_len], vec![0.0_f32; param_len]);
                    cluster.sessions[0].download_f32(rbufs[0][3], &mut final_m)?;
                    cluster.sessions[0].download_f32(rbufs[0][4], &mut final_v)?;
                    let mut opt = AdamWOptimizer::new(AdamWConfig {
                        weight_decay: 0.0,
                        ..AdamWConfig::default()
                    });
                    opt.step_t = init_step_t + steps_applied as u64;
                    opt.states.insert(
                        PARAM_DDP_HEAD,
                        tensvode_optimizer_adamw::AdamWMoments {
                            m: final_m,
                            v: final_v,
                        },
                    );
                    save_m4_ckpt(
                        sp,
                        &base_sha,
                        &ds_sha,
                        cfg.seed,
                        &cfg.run_id,
                        end_step,
                        BTreeMap::from([(PARAM_DDP_HEAD, per_rank_w[0].clone())]),
                        &opt,
                        &ddp_binding,
                    )?;
                }
                Ok(())
            });
        drop(cluster);
        publish_res?;

        let parity_diff = if cfg.verify_parity && cfg.inject_fault == DdpFaultInjection::None {
            let mom = if init_step_t > 0 {
                Some(ParamMomentState {
                    exp_avg: init_m,
                    exp_avg_sq: init_v,
                })
            } else {
                None
            };
            Some(verify_ddp_single_rank_parity(
                &w_before,
                &per_rank_w[0],
                &all_h,
                &all_tgts,
                h_dim,
                v_size,
                cfg.steps,
                cfg.lr,
                init_step_t,
                mom,
            )?)
        } else {
            None
        };

        Ok(DdpTrainReport {
            model_id,
            base_sha256: base_sha,
            world_size: world,
            requested_topology,
            actual_topology,
            start_step: init_global_step,
            backend: format!(
                "cuda-nccl-ddp(dp={},cp={},tp={},ep={},ctx={})",
                actual_topology.dp_size,
                actual_topology.cp_size,
                actual_topology.tp_size,
                actual_topology.ep_size,
                mesh_cfg.context_baseline_tokens
            ),
            steps_requested: cfg.steps,
            steps_applied,
            end_step,
            steps_skipped_nonfinite: steps_skipped,
            global_tokens_per_step: global_tokens,
            loss_start,
            loss_end,
            max_rank_weight_diff: max_rank_diff,
            max_rank_weight_diff_verified: verified_max_diff,
            parity_vs_single_rank_diff: parity_diff,
            param_l2_delta: l2_diff(&w_before, &per_rank_w[0]),
        })
    }
}

#[cfg(feature = "cuda")]
#[path = "rsi_cuda_ddp_lora.rs"]
mod lora_ddp;

/// Real multi-GPU CUDA NCCL DDP training driver (`LM head` + `N09` two-phase post-reduction vote + `D_global` + `TVCKPT17`).
pub fn run_cuda_nccl_ddp_training(
    model_dir: Option<&Path>,
    dataset_path: Option<&Path>,
    cfg: &DdpTrainConfig,
    mesh_cfg: &CudaDistributedMeshConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<DdpTrainReport> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::run_cuda_nccl_ddp_training_impl(
            model_dir,
            dataset_path,
            cfg,
            mesh_cfg,
            resume_ckpt,
            save_ckpt,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            model_dir,
            dataset_path,
            cfg,
            mesh_cfg,
            resume_ckpt,
            save_ckpt,
        );
        Err(CoreError::Unsupported(
            "CUDA multi-GPU NCCL DDP requires binary built with --features cuda",
        ))
    }
}

/// Real multi-GPU CUDA NCCL 7-projection Multi-Layer LoRA DDP driver (`tv-lora-v2`).
#[allow(clippy::too_many_arguments)]
pub fn run_cuda_multi_gpu_lora_ddp(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    mesh_cfg: &CudaDistributedMeshConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<MultiGpuLoraDdpReport> {
    #[cfg(feature = "cuda")]
    {
        lora_ddp::run_cuda_multi_gpu_lora_ddp_impl(
            model_dir,
            dataset_path,
            manifest_path,
            out_dir,
            cfg,
            scope,
            mesh_cfg,
            resume_ckpt,
            save_ckpt,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            model_dir,
            dataset_path,
            manifest_path,
            out_dir,
            cfg,
            scope,
            mesh_cfg,
            resume_ckpt,
            save_ckpt,
        );
        Err(CoreError::Unsupported(
            "CUDA multi-GPU NCCL DDP requires binary built with --features cuda",
        ))
    }
}

/// Reduces locally computed modular supernet gradients over real CUDA GPU VRAM + NCCL (`TV-21`).
pub fn run_cuda_nccl_modular_step_reduce(
    mesh_cfg: &CudaDistributedMeshConfig,
    trainers: &[ModularSupernetTrainer],
    step_grads: &[ModularStepGradients],
) -> CoreResult<(ReducedModularStepGradients, u64)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::run_cuda_nccl_modular_step_reduce_impl(mesh_cfg, trainers, step_grads)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (mesh_cfg, trainers, step_grads);
        Err(CoreError::Unsupported(
            "CUDA multi-GPU NCCL DDP requires binary built with --features cuda",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::rsi_m4_trainers::DdpFaultInjection;

    #[test]
    fn cuda_distributed_mesh_3d_validation_and_1m_context_baseline() {
        let args: Vec<String> = [
            "tv-train",
            "ddp",
            "--world-size",
            "8",
            "--dp-size",
            "2",
            "--cp-size",
            "2",
            "--tp-size",
            "2",
            "--ep-size",
            "4",
            "--rank",
            "3",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cfg = CudaDistributedMeshConfig::parse_cli(&args, 2, 2).unwrap();
        assert_eq!(
            (
                cfg.world_size,
                cfg.dp_size,
                cfg.cp_size,
                cfg.tp_size,
                cfg.ep_size,
                cfg.rank
            ),
            (8, 2, 2, 2, 4, 3)
        );
        assert_eq!(cfg.context_baseline_tokens, 1_048_576);
        assert_eq!(cfg.validate().unwrap().world_size, 8);

        let bad_mesh: Vec<String> = [
            "tv-train",
            "ddp",
            "--world-size",
            "8",
            "--dp-size",
            "2",
            "--tp-size",
            "2",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(CudaDistributedMeshConfig::parse_cli(&bad_mesh, 2, 2).is_err());

        let bad_uid: Vec<String> = [
            "tv-train",
            "ddp",
            "--world-size",
            "2",
            "--nccl-unique-id",
            "deadbeef",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(CudaDistributedMeshConfig::parse_cli(&bad_uid, 2, 2).is_err());
    }

    #[test]
    fn cuda_distributed_ep_engine_routes_and_reduces_expert_gradients() {
        let cfg = CudaDistributedMeshConfig {
            world_size: 4,
            dp_size: 4,
            cp_size: 1,
            tp_size: 1,
            ep_size: 2,
            rank: 0,
            nccl_unique_id: None,
            context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS,
        };
        let (owner_map, _) = cfg.validate_expert_parallel(4, 2).unwrap().unwrap();
        assert_eq!(
            (
                owner_map.ep_world_size(),
                owner_map.local_expert_count(0),
                owner_map.local_expert_count(1)
            ),
            (2, 2, 2)
        );

        let r0 = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
            vec![7.0, 8.0],
        ];
        let r1 = vec![
            vec![0.5, 0.5],
            vec![1.0, 1.0],
            vec![1.5, 1.5],
            vec![2.0, 2.0],
        ];
        let reduced = cfg
            .route_expert_parallel_gradients(4, 2, &[r0, r1])
            .unwrap();
        assert_eq!(reduced[0], vec![1.5, 2.5]);
        assert_eq!(reduced[3], vec![9.0, 10.0]);
    }

    #[test]
    fn cuda_nccl_ddp_fails_closed_without_cuda_or_live_gpus() {
        let mesh = CudaDistributedMeshConfig::from_world_size(2).unwrap();
        let ddp_cfg = DdpTrainConfig {
            world_size: 2,
            steps: 1,
            lr: 1e-3,
            max_seq_len: 32,
            seed: 42,
            run_id: "nccl-fail-closed".to_string(),
            use_cuda: true,
            verify_parity: false,
            inject_fault: DdpFaultInjection::None,
        };
        let err = run_cuda_nccl_ddp_training(None, None, &ddp_cfg, &mesh, None, None).unwrap_err();
        assert!(
            matches!(err, CoreError::Unsupported(_)),
            "unexpected error: {err:?}"
        );
    }
}
