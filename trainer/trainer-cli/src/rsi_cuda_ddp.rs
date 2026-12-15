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

use crate::rsi_lora_multi::{MultiLayerLoraConfig, MultiLayerLoraReport, MultiLayerLoraScope};
use crate::rsi_m4_trainers::{DdpTrainConfig, DdpTrainReport};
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
        let nccl_unique_id = std::env::var("TV_NCCL_UNIQUE_ID").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        let cfg = Self { world_size, dp_size: world_size, cp_size: 1, tp_size: 1, ep_size: 1, rank: 0, nccl_unique_id, context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS };
        let _ = cfg.validate()?;
        Ok(cfg)
    }

    pub fn parse_cli(args: &[String], default_ws: usize, min_ws: usize) -> CoreResult<Self> { Self::parse_cli_with_rank_flag(args, default_ws, min_ws, "--rank") }

    pub fn parse_cli_with_rank_flag(args: &[String], default_ws: usize, min_ws: usize, rank_flag: &str) -> CoreResult<Self> {
        let (raw_ws, raw_dp) = (extract_opt_str(args, "--world-size")?, extract_opt_str(args, "--dp-size")?);
        let (raw_cp, raw_tp) = (extract_opt_str(args, "--cp-size")?, extract_opt_str(args, "--tp-size")?);
        let (cp_size, tp_size, ep_size) = (parse_opt_usize_strict(args, "--cp-size", 1, 1)?, parse_opt_usize_strict(args, "--tp-size", 1, 1)?, parse_opt_usize_strict(args, "--ep-size", 1, 1)?);
        let rank = if extract_opt_str(args, rank_flag)?.is_some() { parse_opt_usize_strict(args, rank_flag, 0, 0)? } else { std::env::var("TV_RANK").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0) };
        let cp_tp = cp_size.checked_mul(tp_size).ok_or(CoreError::Config("cp_size * tp_size overflow"))?;
        let (world_size, dp_size) = match (raw_ws, raw_dp) {
            (Some(_), Some(_)) => (parse_opt_usize_strict(args, "--world-size", default_ws, 1)?, parse_opt_usize_strict(args, "--dp-size", 1, 1)?),
            (Some(_), None) => {
                let ws = parse_opt_usize_strict(args, "--world-size", default_ws, 1)?;
                if ws % cp_tp != 0 || ws / cp_tp == 0 { return Err(CoreError::Config("--world-size must be divisible by cp_size * tp_size")); }
                (ws, ws / cp_tp)
            }
            (None, Some(_)) => { let dp = parse_opt_usize_strict(args, "--dp-size", 1, 1)?; (dp.checked_mul(cp_tp).ok_or(CoreError::Config("3D mesh world_size overflow"))?, dp) }
            (None, None) if raw_cp.is_some() || raw_tp.is_some() => (cp_tp, 1),
            (None, None) => (default_ws, default_ws),
        };
        if world_size < min_ws { return Err(CoreError::Config("distributed world_size below minimum bound")); }
        let nccl_unique_id = match extract_opt_str(args, "--nccl-unique-id")? {
            Some(s) => Some(s.trim().to_string()),
            None => std::env::var("TV_NCCL_UNIQUE_ID").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        };
        let cfg = Self { world_size, dp_size, cp_size, tp_size, ep_size, rank, nccl_unique_id, context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS };
        let _ = cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> CoreResult<ParallelMesh3D> {
        let mesh = ParallelMesh3D::validate_new(self.dp_size, self.cp_size, self.tp_size)?;
        if mesh.world_size != self.world_size { return Err(CoreError::Config("3D mesh mismatch: dp_size * cp_size * tp_size != world_size")); }
        if self.rank >= self.world_size { return Err(CoreError::Config("--rank must be < --world-size")); }
        if self.ep_size == 0 || self.ep_size > self.world_size || self.world_size % self.ep_size != 0 { return Err(CoreError::Config("--ep-size must satisfy 1 <= ep_size <= world_size and divide world_size")); }
        if self.context_baseline_tokens == 0 { return Err(CoreError::Config("context_baseline_tokens must be >= 1")); }
        if let Some(ref hex) = self.nccl_unique_id { let _ = NcclUniqueId::from_hex(hex)?; }
        Ok(mesh)
    }

    pub fn validate_expert_parallel(&self, num_experts: usize, top_k: usize) -> CoreResult<Option<(ExpertOwnerMap, ExpertParallelEngine)>> {
        if self.ep_size <= 1 { return Ok(None); }
        let map = ExpertOwnerMap::contiguous(num_experts, self.ep_size)?;
        Ok(Some((map.clone(), ExpertParallelEngine::new(map, top_k.min(num_experts).max(1))?)))
    }

    /// Routes expert-parallel gradients through `ExpertParallelEngine` (`dispatch -> local_exec ->
    /// inverse_combine`), enforcing global route conservation before owner-partitioned sum reduction.
    pub fn route_expert_parallel_gradients(&self, num_experts: usize, top_k: usize, per_rank_grads: &[Vec<Vec<f32>>]) -> CoreResult<Vec<Vec<f32>>> {
        let Some((owner_map, engine)) = self.validate_expert_parallel(num_experts, top_k)? else {
            return Err(CoreError::Config("route_expert_parallel_gradients requires ep_size > 1"));
        };
        if per_rank_grads.len() != self.ep_size { return Err(CoreError::InvalidLayout("per_rank_grads length != ep_size")); }
        let dim = per_rank_grads.first().and_then(|r| r.first()).map_or(0, Vec::len);
        if dim == 0 { return Err(CoreError::InvalidLayout("empty expert gradient vector")); }
        let k = engine.top_k();
        let mut batches = Vec::with_capacity(self.ep_size);
        for (rank, r_grads) in per_rank_grads.iter().enumerate() {
            if r_grads.len() != num_experts || r_grads.iter().any(|g| g.len() != dim) {
                return Err(CoreError::InvalidLayout("expert gradient shape mismatch across EP ranks"));
            }
            let routes = (0..k).map(|j| (((rank + j) % num_experts) as u32, 1.0_f32 / (k as f32))).collect();
            batches.push(RankLocalBatch {
                rank, hidden_dim: dim, tokens: vec![r_grads[rank % num_experts].clone()],
                assignments: vec![TokenRouteAssignment { source_rank: rank, local_token_idx: 0, routes, valid: true }],
                control_digest: 0x5456_4550_5359_4E43_u64,
            });
        }
        let plan = engine.dispatch_tokens_variable(&batches)?;
        let local_out = engine.execute_local_experts(&plan, |_owner, _eid, _slot, g| Ok(g.to_vec()))?;
        if !engine.combine_with_inverse_permutation(&plan, &local_out)?.stats.route_conservation_ok {
            return Err(CoreError::NumericalFault("ExpertParallelEngine route conservation failed"));
        }
        let mut reduced = vec![vec![0.0_f32; dim]; num_experts];
        for (eid, dst) in reduced.iter_mut().enumerate() {
            let _ = owner_map.owner_of(eid as u32)?;
            for r_grads in per_rank_grads { for (d, &g) in dst.iter_mut().zip(r_grads[eid].iter()) { *d += g; } }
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
    pub max_rank_adapter_diff: f64,
    pub nccl_allreduce_calls: u64,
}

/// Probes live CUDA driver availability, visible GPU count, and `libnccl.so.2` availability.
#[must_use]
pub fn probe_live_cuda_nccl_status() -> (bool, usize, bool) {
    #[cfg(feature = "cuda")]
    {
        let (cuda_ok, gpus) = tensvode_cuda_device::DynamicCudaDriver::open_system_or_env()
            .and_then(|drv| drv.enumerate_device_profiles()).map_or((false, 0), |p| (true, p.len()));
        (cuda_ok, gpus, tensvode_distributed_nccl::DynamicNcclLibrary::open_system_or_env().is_ok())
    }
    #[cfg(not(feature = "cuda"))]
    { (false, 0, false) }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::{collections::BTreeMap, path::Path, sync::Arc};
    use tensvode_backend_core::{ComputeBackend, ExecutionContext};
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::TokenId;
    use tensvode_cuda_core::{CudaBaseMatrix, CudaTrainBackwardSession, CudaTrainPrecision, CudaTrainQloraExt};
    use tensvode_cuda_device::DynamicCudaDriver;
    use tensvode_distributed_nccl::{DynamicNcclLibrary, NcclCommGroup, NcclUniqueId};
    use tensvode_engine_sdk::{MultiLoraAdapterBundle, MultiLoraTargetEntry, compute_model_identity_receipt, load_local_model_engine};
    use tensvode_finetune_qlora::FrozenNf4BaseMatrix;
    use tensvode_loader_manifest::sha2::{hex_lower, sha256};
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
    use tensvode_optimizer_state::ParamMomentState;
    use super::{CudaDistributedMeshConfig, MultiGpuLoraDdpReport};
    use crate::rsi_cuda_lora::{load_lora_resume_checkpoint_bound, save_lora_resume_checkpoint_bound};
    use crate::rsi_cuda_train::plan_vocab_chunk_rows;
    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_lora_multi::{MultiLayerLoraConfig, MultiLayerLoraReport, MultiLayerLoraScope, MultiLayerLoraTarget, TV_LORA_V2_SCHEMA, TargetUpdateStat, build_multilayer_lora_binding};
    use crate::rsi_m4_trainers::{DdpFaultInjection, DdpTrainConfig, DdpTrainReport, PARAM_DDP_HEAD, det_init_vec, save_m4_ckpt, verify_ddp_single_rank_parity};
    use crate::rsi_post_train::DeterministicParamRegistry;
    use crate::rsi_sft::{CheckpointSemanticBinding, MaskedSftSample, VersionedResumeCheckpoint, build_prx_assistant_sft_mask, compute_backbone_hiddens, l2_diff};

    /// RAII per-GPU primary context, dedicated NCCL comm stream, and scalar collective buffers.
    struct CudaRankCommGuard { driver: Arc<DynamicCudaDriver>, ordinal: usize, primary_ctx: usize, comm_stream: usize, scalar_ptrs: [u64; 4], allocs: Vec<u64> }

    impl CudaRankCommGuard {
        fn new(driver: Arc<DynamicCudaDriver>, ordinal: usize) -> CoreResult<Self> {
            let primary_ctx = driver.retain_and_set_primary_context(ordinal)?;
            let comm_stream = driver.create_stream().inspect_err(|_| driver.release_primary_context(ordinal))?;
            let mut g = Self { driver, ordinal, primary_ctx, comm_stream, scalar_ptrs: [0; 4], allocs: Vec::new() };
            for i in 0..4 { g.scalar_ptrs[i] = g.alloc_comm_bytes(256)?; }
            Ok(g)
        }
        fn bind(&self) -> CoreResult<()> { self.driver.set_current_context(self.primary_ctx) }
        fn alloc_comm_bytes(&mut self, bytes: usize) -> CoreResult<u64> { self.bind()?; let p = self.driver.alloc_device_bytes(bytes.max(256))?; self.allocs.push(p); Ok(p) }
        fn htod_async(&self, dptr: u64, bytes: &[u8]) -> CoreResult<()> { self.bind()?; self.driver.memcpy_htod_async(dptr, bytes, self.comm_stream) }
        fn dtoh_sync(&self, dptr: u64, out: &mut [u8]) -> CoreResult<()> { self.bind()?; self.driver.memcpy_dtoh_async(out, dptr, self.comm_stream)?; self.driver.synchronize_stream(self.comm_stream) }
        fn upload_f32_sync(&self, dptr: u64, vals: &[f32]) -> CoreResult<()> { let b: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect(); self.htod_async(dptr, &b)?; self.driver.synchronize_stream(self.comm_stream) }
        fn sync_comm(&self) -> CoreResult<()> { self.bind()?; self.driver.synchronize_stream(self.comm_stream) }
    }

    impl Drop for CudaRankCommGuard {
        fn drop(&mut self) {
            let _ = self.driver.set_current_context(self.primary_ctx); let _ = self.driver.synchronize_stream(self.comm_stream);
            for &p in &self.allocs { let _ = self.driver.free_device_bytes(p); }
            self.driver.destroy_stream(self.comm_stream); self.driver.release_primary_context(self.ordinal);
        }
    }

    /// Multi-GPU CUDA + NCCL cluster with strict RAII drop order (`nccl` -> `sessions` -> `guards`).
    struct CudaNcclCluster { nccl: NcclCommGroup, sessions: Vec<CudaTrainBackwardSession>, guards: Vec<CudaRankCommGuard>, _driver: Arc<DynamicCudaDriver> }

    impl CudaNcclCluster {
        fn open(mesh_cfg: &CudaDistributedMeshConfig) -> CoreResult<Self> {
            let _ = mesh_cfg.validate()?;
            let driver = Arc::new(DynamicCudaDriver::open_system_or_env()?);
            let profiles = driver.enumerate_device_profiles()?;
            let ordinals: Vec<usize> = if mesh_cfg.nccl_unique_id.is_some() {
                if profiles.is_empty() { return Err(CoreError::Unsupported("CUDA multi-GPU NCCL DDP requires >= 1 live NVIDIA GPU")); }
                vec![mesh_cfg.rank % profiles.len()]
            } else if profiles.len() < mesh_cfg.world_size {
                return Err(CoreError::Unsupported("CUDA multi-GPU NCCL DDP requires >= world_size live NVIDIA GPUs (fail-closed; no CPU downgrade)"));
            } else { (0..mesh_cfg.world_size).collect() };
            let nccl_lib = Arc::new(DynamicNcclLibrary::open_system_or_env()?);
            let (mut guards, mut sessions) = (Vec::with_capacity(ordinals.len()), Vec::with_capacity(ordinals.len()));
            for &ord in &ordinals {
                let guard = CudaRankCommGuard::new(Arc::clone(&driver), ord)?;
                sessions.push(CudaTrainBackwardSession::new(Arc::clone(&driver), guard.primary_ctx, profiles[ord].sm)?);
                guards.push(guard);
            }
            let nccl = if let Some(ref hex_uid) = mesh_cfg.nccl_unique_id {
                guards[0].bind()?;
                NcclCommGroup::init_rank_with_unique_id(nccl_lib, mesh_cfg.world_size, mesh_cfg.rank, NcclUniqueId::from_hex(hex_uid)?)?
            } else { NcclCommGroup::init_all(nccl_lib, mesh_cfg.world_size)? };
            Ok(Self { nccl, sessions, guards, _driver: driver })
        }
        fn local_ranks(&self) -> usize { self.guards.len() }
        fn comm_streams(&self) -> Vec<usize> { self.guards.iter().map(|g| g.comm_stream).collect() }
        fn alloc_on_rank(&mut self, r: usize, bytes: usize) -> CoreResult<u64> { self.guards[r].bind()?; self.sessions[r].alloc_managed(bytes) }
        fn alloc_arr<const N: usize>(&mut self, r: usize, bytes: [usize; N]) -> CoreResult<[u64; N]> {
            self.guards[r].bind()?; let mut out = [0_u64; N];
            for (dst, b) in out.iter_mut().zip(bytes) { *dst = self.sessions[r].alloc_managed(b)?; }
            Ok(out)
        }
        fn sync_all_compute(&self) -> CoreResult<()> { for s in &self.sessions { s.sync_stream()?; } Ok(()) }
        fn sync_all_comm(&self) -> CoreResult<()> { for g in &self.guards { g.sync_comm()?; } Ok(()) }
        fn all_reduce_stats_f64(&self, local: &[[f64; 2]]) -> CoreResult<Vec<[f64; 2]>> {
            let (n, mut s_ptrs, mut r_ptrs) = (self.local_ranks(), Vec::new(), Vec::new());
            for r in 0..n {
                let mut buf = [0_u8; 16]; buf[..8].copy_from_slice(&local[r][0].to_le_bytes()); buf[8..].copy_from_slice(&local[r][1].to_le_bytes());
                self.guards[r].htod_async(self.guards[r].scalar_ptrs[0], &buf)?;
                s_ptrs.push(self.guards[r].scalar_ptrs[0]); r_ptrs.push(self.guards[r].scalar_ptrs[1]);
            }
            self.nccl.grouped_device_all_reduce_sum_f64_with_ctx(&s_ptrs, &r_ptrs, 2, &self.comm_streams(), |r| self.guards[r].bind())?; self.sync_all_comm()?;
            (0..n).map(|r| { let mut b = [0_u8; 16]; self.guards[r].dtoh_sync(self.guards[r].scalar_ptrs[1], &mut b)?; Ok([f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]), f64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]])]) }).collect()
        }
        fn all_reduce_vote_min_u32(&self, local_votes: &[u32]) -> CoreResult<Vec<u32>> {
            let (n, mut s_ptrs, mut r_ptrs) = (self.local_ranks(), Vec::new(), Vec::new());
            for r in 0..n {
                self.guards[r].htod_async(self.guards[r].scalar_ptrs[2], &local_votes[r].to_le_bytes())?;
                s_ptrs.push(self.guards[r].scalar_ptrs[2]); r_ptrs.push(self.guards[r].scalar_ptrs[3]);
            }
            self.nccl.grouped_device_all_reduce_min_u32_with_ctx(&s_ptrs, &r_ptrs, &self.comm_streams(), |r| self.guards[r].bind())?; self.sync_all_comm()?;
            (0..n).map(|r| { let mut b = [0_u8; 4]; self.guards[r].dtoh_sync(self.guards[r].scalar_ptrs[3], &mut b)?; Ok(u32::from_le_bytes(b)) }).collect()
        }
        fn all_reduce_device_f32(&self, s_ptrs: &[u64], r_ptrs: &[u64], count: usize) -> CoreResult<()> {
            self.sync_all_compute()?; self.nccl.grouped_device_all_reduce_sum_f32_with_ctx(s_ptrs, r_ptrs, count, &self.comm_streams(), |r| self.guards[r].bind())?; self.sync_all_comm()
        }
    }

    fn load_masked_prx_dataset(model_dir: &Path, ds: &Path, manifest: Option<&Path>, max_seq: usize) -> CoreResult<(String, Vec<MaskedSftSample>, usize)> {
        let raw = std::fs::read_to_string(ds).map_err(|e| CoreError::IoError(format!("read dataset {}: {e}", ds.display())))?;
        let ingest = ingest_prx_trajectory_jsonl(&raw, manifest, true)?;
        ingest.require_trainable()?;
        let tok_bytes = std::fs::read(model_dir.join("tokenizer.json")).map_err(|e| CoreError::IoError(format!("read tokenizer.json: {e}")))?;
        let tok = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
        let enc_fn = |text: &str| -> CoreResult<Vec<u32>> { Ok(tok.encode_bytes(text.as_bytes(), None)?.tokens.into_iter().map(|t| t.0).collect()) };
        let (mut masked, mut sup) = (Vec::new(), 0_usize);
        for s in &ingest.accepted {
            let m = build_prx_assistant_sft_mask(s, &enc_fn, max_seq)?;
            if m.supervised_tokens > 0 { sup += m.supervised_tokens; masked.push(m); }
        }
        if masked.is_empty() { return Err(CoreError::Config("CUDA multi-GPU dataset produced zero supervised tokens")); }
        Ok((ingest.dataset_sha256, masked, sup))
    }

    pub(super) fn run_cuda_nccl_vec_allreduce(mesh_cfg: &CudaDistributedMeshConfig, per_rank_vecs: &[Vec<f32>]) -> CoreResult<(Vec<f32>, u64)> {
        let mut cluster = CudaNcclCluster::open(mesh_cfg)?;
        let n = cluster.local_ranks();
        if per_rank_vecs.len() != n || per_rank_vecs.is_empty() {
            return Err(CoreError::InvalidLayout("per_rank_vecs length != local GPU communicator count"));
        }
        let len = per_rank_vecs[0].len();
        let (mut s_ptrs, mut r_ptrs, mut pre_votes) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for r in 0..n {
            let (ds, dr) = (cluster.guards[r].alloc_comm_bytes(len * 4)?, cluster.guards[r].alloc_comm_bytes(len * 4)?);
            cluster.guards[r].upload_f32_sync(ds, &per_rank_vecs[r])?;
            s_ptrs.push(ds); r_ptrs.push(dr);
            pre_votes.push(u32::from(per_rank_vecs[r].iter().all(|v| v.is_finite())));
        }
        let pre_ok = cluster.all_reduce_vote_min_u32(&pre_votes)?;
        cluster.all_reduce_device_f32(&s_ptrs, &r_ptrs, len)?;
        let (mut post_votes, mut rank0_out) = (Vec::with_capacity(n), Vec::new());
        for r in 0..n {
            let mut bytes = vec![0_u8; len * 4];
            cluster.guards[r].dtoh_sync(r_ptrs[r], &mut bytes)?;
            let vals: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            post_votes.push(u32::from(pre_ok[r] == 1 && vals.iter().all(|v| v.is_finite())));
            if r == 0 { rank0_out = vals; }
        }
        if cluster.all_reduce_vote_min_u32(&post_votes)?[0] == 0 {
            return Err(CoreError::NumericalFault("NCCL post-reduction finiteness vote rejected step (N09)"));
        }
        Ok((rank0_out, 3))
    }

    pub(super) fn run_cuda_nccl_ddp_training_impl(
        model_dir: Option<&Path>, dataset_path: Option<&Path>, cfg: &DdpTrainConfig,
        mesh_cfg: &CudaDistributedMeshConfig, resume_ckpt: Option<&Path>, save_ckpt: Option<&Path>,
    ) -> CoreResult<DdpTrainReport> {
        if cfg.world_size < 2 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
            return Err(CoreError::Config("CUDA NCCL DDP requires --world-size >= 2, --steps >= 1, --lr > 0"));
        }
        if mesh_cfg.validate()?.world_size != cfg.world_size { return Err(CoreError::Config("CUDA NCCL DDP mesh world_size != cfg.world_size")); }
        if mesh_cfg.ep_size > 1 { let _ = mesh_cfg.validate_expert_parallel(mesh_cfg.ep_size.max(4), 2)?; }
        let mut cluster = CudaNcclCluster::open(mesh_cfg)?;
        let (model_id, base_sha, ds_sha, h_dim, v_size, mut init_w, all_h, all_tgts) = match (model_dir, dataset_path) {
            (Some(_), None) => return Err(CoreError::Config("DDP with --model requires paired --dataset")),
            (None, Some(_)) => return Err(CoreError::Config("DDP with --dataset requires paired --model")),
            (Some(mdir), Some(dpath)) => {
                let (dsha, masked, _) = load_masked_prx_dataset(mdir, dpath, None, cfg.max_seq_len)?;
                let mid = mdir.file_name().and_then(|s| s.to_str()).unwrap_or("hf-model").to_string();
                let rec = compute_model_identity_receipt(Some(mdir), &mid, "hf-cuda-nccl-ddp", None, Some(&cfg.run_id))?;
                let engine = load_local_model_engine(mdir)?;
                let model = engine.model();
                let hiddens = compute_backbone_hiddens(model, &masked)?;
                let (hd, vs, mut fh, mut ft) = (model.config.hidden_dim, model.config.vocab_size, Vec::new(), Vec::new());
                for (s, h) in masked.iter().zip(hiddens.iter()) {
                    for (t, opt) in s.target_ids.iter().enumerate() { if let Some(tgt) = *opt { fh.extend_from_slice(&h[t * hd..(t + 1) * hd]); ft.push(tgt); } }
                }
                (mid, rec.base_sha256, dsha, hd, vs, model.heads.lm_head.weight.clone(), fh, ft)
            }
            (None, None) => {
                let (hd, vs, n_tok) = (16_usize, 32_usize, cfg.world_size * 4);
                (
                    "ddp-micro-lm".to_string(), hex_lower(&sha256(b"ddp-micro-model-v1")), hex_lower(&sha256(b"ddp-micro-dataset-v1")),
                    hd, vs, det_init_vec(hd * vs, cfg.seed, 0.08), det_init_vec(n_tok * hd, cfg.seed.wrapping_add(17), 0.5),
                    (0..n_tok).map(|i| (i * 5 + 3) % vs).collect(),
                )
            }
        };

        let ddp_binding = CheckpointSemanticBinding {
            algorithm: "ddp-lm-head".to_string(), rank: None, alpha_bits: None,
            registry_digest: hex_lower(&sha256(b"ddp.lm_head.weight")),
            params: vec![(PARAM_DDP_HEAD, "ddp.lm_head.weight".to_string(), init_w.len())],
        };
        let (mut init_step_t, mut init_global_step) = (0_u64, 0_u64);
        let (mut init_m, mut init_v) = (vec![0.0_f32; init_w.len()], vec![0.0_f32; init_w.len()]);
        if let Some(rp) = resume_ckpt {
            let loaded = VersionedResumeCheckpoint::load_verified_with_binding(rp, Some(&base_sha), Some(&ds_sha), &ddp_binding)?;
            init_w.clone_from(loaded.inner.master_weights.get(&PARAM_DDP_HEAD).ok_or(CoreError::ArtifactCorrupted("DDP ckpt missing ParamId(600)"))?);
            (init_global_step, init_step_t) = (loaded.inner.global_step, loaded.inner.optimizer.step_count);
            if let Some(mom) = loaded.inner.optimizer.moments.get(&PARAM_DDP_HEAD) {
                if mom.exp_avg.len() == init_m.len() && mom.exp_avg_sq.len() == init_v.len() {
                    init_m.copy_from_slice(&mom.exp_avg); init_v.copy_from_slice(&mom.exp_avg_sq);
                }
            }
        }
        let (w_before, param_len, world) = (init_w.clone(), init_w.len(), cfg.world_size);
        let mut rank_shards: Vec<(Vec<f32>, Vec<i32>)> = vec![(Vec::new(), Vec::new()); world];
        let active_ranks = if cfg.inject_fault == DdpFaultInjection::ZeroTokenRank { world - 1 } else { world };
        for (idx, &tgt) in all_tgts.iter().enumerate() {
            let r = idx % active_ranks.max(1);
            rank_shards[r].0.extend_from_slice(&all_h[idx * h_dim..(idx + 1) * h_dim]);
            rank_shards[r].1.push(tgt as i32);
        }

        let local_n = cluster.local_ranks();
        let rank_ids: Vec<usize> = if mesh_cfg.nccl_unique_id.is_some() { vec![mesh_cfg.rank] } else { (0..world).collect() };
        let max_rows = rank_ids.iter().map(|&gr| rank_shards[gr].1.len()).max().unwrap_or(1).max(1);
        let chunk_rows = plan_vocab_chunk_rows(max_rows, v_size, 2, None)?;
        let (pb, xb, tb, lb) = (param_len * 4, max_rows * h_dim * 4, max_rows * 4, chunk_rows * v_size * 4);
        let mut rbufs = Vec::with_capacity(local_n);
        for r in 0..local_n {
            let b = cluster.alloc_arr(r, [pb, pb, pb, pb, pb, xb, tb, lb, lb, chunk_rows * 4])?;
            cluster.sessions[r].upload_f32(b[0], &init_w)?; cluster.sessions[r].upload_f32(b[3], &init_m)?; cluster.sessions[r].upload_f32(b[4], &init_v)?;
            let gr = rank_ids[r];
            if !rank_shards[gr].1.is_empty() { cluster.sessions[r].upload_f32(b[5], &rank_shards[gr].0)?; cluster.sessions[r].upload_i32(b[6], &rank_shards[gr].1)?; }
            rbufs.push(b);
        }
        let (send_ptrs, recv_ptrs): (Vec<u64>, Vec<u64>) = rbufs.iter().map(|b| (b[1], b[2])).unzip();
        let (mut host_losses, mut host_grad) = (vec![0.0_f32; chunk_rows], vec![0.0_f32; param_len]);
        let (mut loss_start, mut loss_end, mut steps_applied, mut steps_skipped, mut global_tokens) = (0.0_f64, 0.0_f64, 0_usize, 0_usize, 0_usize);
        let (beta1, beta2, eps) = (0.9_f32, 0.999_f32, 1e-8_f32);
        for step_idx in 0..cfg.steps {
            let (mut local_stats, mut pre_votes) = (Vec::with_capacity(local_n), Vec::with_capacity(local_n));
            for r in 0..local_n {
                let (gr, b, sess) = (rank_ids[r], rbufs[r], &cluster.sessions[r]);
                let n_rows = rank_shards[gr].1.len();
                sess.zero_device_f32(b[1], param_len)?;
                let (mut local_loss, mut off) = (0.0_f64, 0_usize);
                while off < n_rows {
                    let cur = (n_rows - off).min(chunk_rows);
                    let (x_off, t_off) = (b[5] + ((off * h_dim * 4) as u64), b[6] + ((off * 4) as u64));
                    sess.launch_matmul_f32(x_off, b[0], 0, b[7], cur as u32, h_dim as u32, v_size as u32, false)?;
                    sess.launch_chunked_ce_fwd_bwd(b[7], t_off, b[8], b[9], cur as u32, v_size as u32, 1.0_f32)?;
                    sess.download_f32(b[9], &mut host_losses[..cur])?;
                    local_loss += host_losses[..cur].iter().map(|&v| f64::from(v)).sum::<f64>();
                    sess.launch_matmul_tn_f32(x_off, b[8], b[1], cur as u32, h_dim as u32, v_size as u32, off > 0)?;
                    off += cur;
                }
                sess.sync_stream()?;
                if step_idx == 0 && param_len > 0 {
                    match cfg.inject_fault {
                        DdpFaultInjection::InfRank if gr == world - 1 => cluster.guards[r].upload_f32_sync(b[1], &[f32::INFINITY])?,
                        DdpFaultInjection::FiniteOverflow => cluster.guards[r].upload_f32_sync(b[1], &[3.0e38_f32])?,
                        _ => {}
                    }
                }
                sess.download_f32(b[1], &mut host_grad)?;
                local_stats.push([local_loss, n_rows as f64]);
                pre_votes.push(u32::from(local_loss.is_finite() && host_grad.iter().all(|v| v.is_finite())));
            }
            let (red_stats, pre_ok) = (cluster.all_reduce_stats_f64(&local_stats)?, cluster.all_reduce_vote_min_u32(&pre_votes)?);
            let (g_loss_sum, g_toks) = (red_stats[0][0], red_stats[0][1]);
            global_tokens = g_toks.round() as usize;
            if g_toks <= 0.0 { return Err(CoreError::NumericalFault("CUDA NCCL DDP global valid token count is zero (N09)")); }
            let mean_loss = g_loss_sum / g_toks;
            if step_idx == 0 { loss_start = mean_loss; }
            loss_end = mean_loss;
            cluster.all_reduce_device_f32(&send_ptrs, &recv_ptrs, param_len)?;
            let mut post_votes = Vec::with_capacity(local_n);
            for r in 0..local_n {
                cluster.sessions[r].download_f32(rbufs[r][2], &mut host_grad)?;
                post_votes.push(u32::from(pre_ok[r] == 1 && host_grad.iter().all(|v| v.is_finite())));
            }
            if cluster.all_reduce_vote_min_u32(&post_votes)?[0] == 0 { steps_skipped += 1; continue; }
            let (inv_g, t) = ((1.0_f64 / g_toks) as f32, (init_step_t + steps_applied as u64 + 1) as i32);
            let (ib1, ib2) = (1.0 / (1.0 - beta1.powi(t)), 1.0 / (1.0 - beta2.powi(t)));
            for r in 0..local_n {
                let b = rbufs[r];
                cluster.sessions[r].launch_adamw_step_f32(b[0], b[2], b[3], b[4], param_len as u32, cfg.lr as f32, beta1, beta2, eps, 0.0, ib1, ib2, inv_g)?;
            }
            cluster.sync_all_compute()?; steps_applied += 1;
        }
        let _ = cluster.all_reduce_vote_min_u32(&vec![1_u32; local_n])?;
        let mut per_rank_w = vec![vec![0.0_f32; param_len]; local_n];
        for r in 0..local_n { cluster.sessions[r].download_f32(rbufs[r][0], &mut per_rank_w[r])?; }
        let max_rank_diff = (1..local_n).flat_map(|r| per_rank_w[0].iter().zip(per_rank_w[r].iter())).map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs()).fold(0.0_f64, f64::max);
        let (mut final_m, mut final_v) = (vec![0.0_f32; param_len], vec![0.0_f32; param_len]);
        if save_ckpt.is_some() { cluster.sessions[0].download_f32(rbufs[0][3], &mut final_m)?; cluster.sessions[0].download_f32(rbufs[0][4], &mut final_v)?; }
        drop(cluster);

        let parity_diff = if cfg.verify_parity && cfg.inject_fault == DdpFaultInjection::None {
            let mom = (init_step_t > 0).then(|| ParamMomentState { exp_avg: init_m, exp_avg_sq: init_v });
            Some(verify_ddp_single_rank_parity(&w_before, &per_rank_w[0], &all_h, &all_tgts, h_dim, v_size, cfg.steps, cfg.lr, init_step_t, mom)?)
        } else { None };

        let end_step = init_global_step + steps_applied as u64;
        if let Some(sp) = save_ckpt {
            let mut opt = AdamWOptimizer::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::default() });
            opt.step_t = init_step_t + steps_applied as u64;
            opt.states.insert(PARAM_DDP_HEAD, tensvode_optimizer_adamw::AdamWMoments { m: final_m, v: final_v });
            save_m4_ckpt(sp, &base_sha, &ds_sha, cfg.seed, &cfg.run_id, end_step, BTreeMap::from([(PARAM_DDP_HEAD, per_rank_w[0].clone())]), &opt, &ddp_binding)?;
        }
        Ok(DdpTrainReport {
            model_id, base_sha256: base_sha, world_size: world, start_step: init_global_step,
            backend: format!("cuda-nccl-ddp(dp={},cp={},tp={},ep={},ctx={})", mesh_cfg.dp_size, mesh_cfg.cp_size, mesh_cfg.tp_size, mesh_cfg.ep_size, mesh_cfg.context_baseline_tokens),
            steps_requested: cfg.steps, steps_applied, end_step, steps_skipped_nonfinite: steps_skipped,
            global_tokens_per_step: global_tokens, loss_start, loss_end, max_rank_weight_diff: max_rank_diff,
            parity_vs_single_rank_diff: parity_diff, param_l2_delta: l2_diff(&w_before, &per_rank_w[0]),
        })
    }

    struct LoraLayerW { norms: [u64; 2], eps: [f32; 2], projs: [CudaBaseMatrix; 7], qkv_bias: [u64; 3], rope_theta: f32 }
    struct RankLoraState { ext: CudaTrainQloraExt, layers: Vec<LoraLayerW>, bounds: Vec<u64>, caches: Vec<[u64; 13]>, sc: [u64; 25], targets: Vec<([u64; 10], usize, usize)> }

    #[allow(clippy::too_many_arguments)]
    fn proj_fwd(
        sess: &CudaTrainBackwardSession, st: &RankLoraState, tmap: &BTreeMap<(usize, &str), usize>, prec: CudaTrainPrecision,
        li: usize, name: &str, d_x: u64, d_w: CudaBaseMatrix, d_b: u64, d_out: u64, seq: u32, in_d: u32, out_d: u32, rank: u32, scale: f32,
    ) -> CoreResult<()> {
        if let Some(&ti) = tmap.get(&(li, name)) {
            let tb = st.targets[ti].0;
            st.ext.launch_lora_fwd_batched_base(sess, d_x, d_w, tb[0], tb[1], st.sc[24], d_out, seq, in_d, out_d, rank, scale)?;
            if d_b != 0 { sess.launch_matmul_f32(st.sc[0], d_b, 0, d_out, seq, 1, out_d, true)?; }
        } else {
            st.ext.launch_base_matmul_nn(sess, d_x, d_w, if prec == CudaTrainPrecision::Fp32 { d_b } else { 0 }, d_out, seq, in_d, out_d, false)?;
            if d_b != 0 && prec != CudaTrainPrecision::Fp32 { sess.launch_matmul_f32(st.sc[0], d_b, 0, d_out, seq, 1, out_d, true)?; }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn proj_bwd(
        sess: &CudaTrainBackwardSession, st: &RankLoraState, tmap: &BTreeMap<(usize, &str), usize>, li: usize, name: &str,
        d_x: u64, d_w: CudaBaseMatrix, d_g: u64, d_dx: u64, accum: bool, seq: u32, in_d: u32, out_d: u32, rank: u32, scale: f32,
    ) -> CoreResult<()> {
        if let Some(&ti) = tmap.get(&(li, name)) {
            let tb = st.targets[ti].0;
            let dst = if d_dx == 0 { 0 } else if accum { st.sc[15] } else { d_dx };
            st.ext.launch_lora_bwd_batched_base(sess, d_x, d_w, tb[0], tb[1], d_g, st.sc[24], tb[2], tb[3], dst, seq, in_d, out_d, rank, scale)?;
            if accum && d_dx != 0 { sess.launch_vec_add_f32(d_dx, st.sc[15], d_dx, seq * in_d)?; }
        } else if d_dx != 0 { st.ext.launch_base_matmul_nt(sess, d_g, d_w, d_dx, seq, in_d, out_d, accum)?; }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lora_fwd_layer(
        sess: &CudaTrainBackwardSession, st: &RankLoraState, tmap: &BTreeMap<(usize, &str), usize>, prec: CudaTrainPrecision,
        li: usize, seq: u32, d_in: u64, d_out: u64, lc: &[u64; 13], dims: [u32; 7], rank: u32, scale: f32,
    ) -> CoreResult<()> {
        let ([h, q, kv, f, nq, nkv, hd], lw) = (dims, &st.layers[li]);
        sess.launch_rmsnorm_fwd(d_in, lw.norms[0], lc[0], lc[1], seq, h, lw.eps[0])?;
        proj_fwd(sess, st, tmap, prec, li, "q_proj", lc[0], lw.projs[0], lw.qkv_bias[0], lc[2], seq, h, q, rank, scale)?;
        proj_fwd(sess, st, tmap, prec, li, "k_proj", lc[0], lw.projs[1], lw.qkv_bias[1], lc[3], seq, h, kv, rank, scale)?;
        proj_fwd(sess, st, tmap, prec, li, "v_proj", lc[0], lw.projs[2], lw.qkv_bias[2], lc[4], seq, h, kv, rank, scale)?;
        sess.launch_rope_f32(lc[2], lc[2], seq, nq, hd, lw.rope_theta, false)?;
        sess.launch_rope_f32(lc[3], lc[3], seq, nkv, hd, lw.rope_theta, false)?;
        sess.launch_gqa_flash_fwd(lc[2], lc[3], lc[4], lc[6], lc[5], seq, nq, nkv, hd, 1.0_f32 / (hd as f32).sqrt())?;
        proj_fwd(sess, st, tmap, prec, li, "o_proj", lc[6], lw.projs[3], 0, lc[7], seq, q, h, rank, scale)?;
        sess.launch_vec_add_f32(lc[7], d_in, lc[7], seq * h)?;
        sess.launch_rmsnorm_fwd(lc[7], lw.norms[1], lc[8], lc[9], seq, h, lw.eps[1])?;
        proj_fwd(sess, st, tmap, prec, li, "gate_proj", lc[8], lw.projs[4], 0, lc[10], seq, h, f, rank, scale)?;
        proj_fwd(sess, st, tmap, prec, li, "up_proj", lc[8], lw.projs[5], 0, lc[11], seq, h, f, rank, scale)?;
        sess.launch_swiglu_fwd(lc[10], lc[11], lc[12], seq * f)?;
        proj_fwd(sess, st, tmap, prec, li, "down_proj", lc[12], lw.projs[6], 0, d_out, seq, f, h, rank, scale)?;
        sess.launch_vec_add_f32(d_out, lc[7], d_out, seq * h)
    }

    #[allow(clippy::too_many_arguments)]
    fn lora_run_sample_unnorm(
        sess: &CudaTrainBackwardSession, st: &RankLoraState, tmap: &BTreeMap<(usize, &str), usize>, prec: CudaTrainPrecision,
        grad_ckpt: bool, fn_eps: f32, ce_chunk: usize, dims: [u32; 7], v_dim: usize, rank: u32, scale: f32,
        x0: &[f32], tgts_i32: &[i32], do_bwd: bool, hloss: &mut [f32],
    ) -> CoreResult<f64> {
        let ([h, q, kv, f, nq, nkv, hd], na, sl, seq) = (dims, st.layers.len(), tgts_i32.len(), tgts_i32.len() as u32);
        sess.upload_f32(st.bounds[0], x0)?; sess.upload_i32(st.sc[3], tgts_i32)?;
        for li in 0..na { lora_fwd_layer(sess, st, tmap, prec, li, seq, st.bounds[li], st.bounds[li + 1], &st.caches[if grad_ckpt { 0 } else { li }], dims, rank, scale)?; }
        sess.launch_rmsnorm_fwd(st.bounds[na], st.sc[1], st.sc[4], st.sc[5], seq, h, fn_eps)?;
        let (mut loss_sum, mut off) = (0.0_f64, 0_usize);
        while off < sl {
            let ch = (sl - off).min(ce_chunk);
            let (fh_o, t_o, dfh_o) = (st.sc[4] + ((off * h as usize * 4) as u64), st.sc[3] + ((off * 4) as u64), st.sc[9] + ((off * h as usize * 4) as u64));
            sess.launch_matmul_f32(fh_o, st.sc[2], 0, st.sc[6], ch as u32, h, v_dim as u32, false)?;
            sess.launch_chunked_ce_fwd_bwd(st.sc[6], t_o, st.sc[7], st.sc[8], ch as u32, v_dim as u32, 1.0_f32)?;
            sess.download_f32(st.sc[8], &mut hloss[..ch])?;
            loss_sum += hloss[..ch].iter().map(|&v| f64::from(v)).sum::<f64>();
            if do_bwd { sess.launch_matmul_nt_f32(st.sc[7], st.sc[2], dfh_o, ch as u32, h, v_dim as u32, false)?; }
            off += ch;
        }
        if !do_bwd { return Ok(loss_sum); }
        sess.launch_rmsnorm_bwd(st.bounds[na], st.sc[1], st.sc[5], st.sc[9], st.sc[10], seq, h)?;
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();
        for li in (0..na).rev() {
            let (lw, lc) = (&st.layers[li], &st.caches[if grad_ckpt { 0 } else { li }]);
            if grad_ckpt { lora_fwd_layer(sess, st, tmap, prec, li, seq, st.bounds[li], st.bounds[li + 1], lc, dims, rank, scale)?; }
            proj_bwd(sess, st, tmap, li, "down_proj", lc[12], lw.projs[6], st.sc[10], st.sc[11], false, seq, f, h, rank, scale)?;
            sess.launch_swiglu_bwd(lc[10], lc[11], st.sc[11], st.sc[12], st.sc[13], seq * f)?;
            proj_bwd(sess, st, tmap, li, "gate_proj", lc[8], lw.projs[4], st.sc[12], st.sc[14], false, seq, h, f, rank, scale)?;
            proj_bwd(sess, st, tmap, li, "up_proj", lc[8], lw.projs[5], st.sc[13], st.sc[14], true, seq, h, f, rank, scale)?;
            sess.launch_rmsnorm_bwd(lc[7], lw.norms[1], lc[9], st.sc[14], st.sc[16], seq, h)?;
            sess.launch_vec_add_f32(st.sc[16], st.sc[10], st.sc[16], seq * h)?;
            let need_qkv = li > 0 || tmap.contains_key(&(li, "q_proj")) || tmap.contains_key(&(li, "k_proj")) || tmap.contains_key(&(li, "v_proj"));
            proj_bwd(sess, st, tmap, li, "o_proj", lc[6], lw.projs[3], st.sc[16], if need_qkv { st.sc[17] } else { 0 }, false, seq, q, h, rank, scale)?;
            if !need_qkv { break; }
            sess.launch_gqa_flash_bwd(lc[2], lc[3], lc[4], lc[6], lc[5], st.sc[18], st.sc[17], st.sc[19], st.sc[20], st.sc[21], seq, nq, nkv, hd, attn_scale)?;
            sess.launch_rope_f32(st.sc[19], st.sc[19], seq, nq, hd, lw.rope_theta, true)?;
            sess.launch_rope_f32(st.sc[20], st.sc[20], seq, nkv, hd, lw.rope_theta, true)?;
            sess.zero_device_f32(st.sc[22], (seq * h) as usize)?;
            let dx_qkv = if li > 0 { st.sc[22] } else { 0 };
            proj_bwd(sess, st, tmap, li, "q_proj", lc[0], lw.projs[0], st.sc[19], dx_qkv, true, seq, h, q, rank, scale)?;
            proj_bwd(sess, st, tmap, li, "k_proj", lc[0], lw.projs[1], st.sc[20], dx_qkv, true, seq, h, kv, rank, scale)?;
            proj_bwd(sess, st, tmap, li, "v_proj", lc[0], lw.projs[2], st.sc[21], dx_qkv, true, seq, h, kv, rank, scale)?;
            if li > 0 {
                sess.launch_rmsnorm_bwd(st.bounds[li], lw.norms[0], lc[1], st.sc[22], st.sc[23], seq, h)?;
                sess.launch_vec_add_f32(st.sc[23], st.sc[16], st.sc[10], seq * h)?;
            }
        }
        Ok(loss_sum)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_cuda_multi_gpu_lora_ddp_impl(
        model_dir: &Path, dataset_path: &Path, manifest_path: Option<&Path>, out_dir: &Path,
        cfg: &MultiLayerLoraConfig, scope: &MultiLayerLoraScope, mesh_cfg: &CudaDistributedMeshConfig,
        resume_ckpt: Option<&Path>, save_ckpt: Option<&Path>,
    ) -> CoreResult<MultiGpuLoraDdpReport> {
        if cfg.rank == 0 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 || mesh_cfg.world_size < 2 {
            return Err(CoreError::Config("CUDA multi-GPU LoRA DDP requires world_size>=2, rank>=1, steps>=1, lr>0"));
        }
        let _ = mesh_cfg.validate()?;
        if mesh_cfg.ep_size > 1 { let _ = mesh_cfg.validate_expert_parallel(mesh_cfg.ep_size.max(4), 2)?; }
        let prec = CudaTrainPrecision::parse_str(if cfg.precision.is_empty() { "fp32" } else { &cfg.precision })?;
        let mut cluster = CudaNcclCluster::open(mesh_cfg)?;
        let (ds_sha, masked, supervised_tokens) = load_masked_prx_dataset(model_dir, dataset_path, manifest_path, cfg.max_seq_len)?;
        let model_id = model_dir.file_name().and_then(|s| s.to_str()).unwrap_or("hf-model").to_string();
        let receipt_before = compute_model_identity_receipt(Some(model_dir), &model_id, "hf-cuda-lora-ddp", None, Some(&cfg.run_id))?;
        let engine = load_local_model_engine(model_dir)?;
        let model = engine.model();
        if model.gqa_blocks.is_empty() { return Err(CoreError::Config("CUDA multi-GPU LoRA DDP requires >= 1 GQA layer")); }

        let (num_layers, start_layer) = (model.gqa_blocks.len(), scope.resolve_start_layer(model.gqa_blocks.len()));
        let (num_active, use_grad_ckpt) = (num_layers - start_layer, scope.grad_checkpoint || (num_layers - start_layer) > 2);
        let (h_dim, v_dim, num_q, num_kv, head_dim) = (model.config.hidden_dim, model.config.vocab_size, model.config.num_q_heads, model.config.num_kv_heads, model.config.head_dim);
        let (q_dim, kv_dim, f_dim) = (num_q * head_dim, num_kv * head_dim, model.gqa_blocks[start_layer].3.gate_proj.out_features);
        let dims = [h_dim as u32, q_dim as u32, kv_dim as u32, f_dim as u32, num_q as u32, num_kv as u32, head_dim as u32];
        let (rank, scaling) = (cfg.rank, cfg.alpha / (cfg.rank as f32));

        let cpu_be: Box<dyn ComputeBackend> = {
            #[cfg(feature = "cpu")] { Box::new(tensvode_cpu_core::CpuBackend::new(4)) }
            #[cfg(not(feature = "cpu"))] { Box::new(tensvode_engine_sdk::PortableScalarBackend::new()) }
        };
        let (mut ctx, mut prefix_hiddens, mut max_seq) = (ExecutionContext::eager(), Vec::with_capacity(masked.len()), 1_usize);
        for sample in &masked {
            let sl = sample.input_ids.len(); max_seq = max_seq.max(sl);
            let mut x = model.embedding.forward(&sample.input_ids.iter().map(|&id| TokenId(id)).collect::<Vec<_>>())?;
            for (n1, attn, n2, ffn) in &model.gqa_blocks[..start_layer] {
                let (ao, _, _) = attn.forward_with_kv(&n1.forward(&x, cpu_be.as_ref(), &mut ctx)?, sl, 0, &[], &[], true, cpu_be.as_ref(), &mut ctx)?;
                for (d, &a) in x.iter_mut().zip(ao.iter()) { *d += a; }
                let fo = ffn.forward(&n2.forward(&x, cpu_be.as_ref(), &mut ctx)?, sl, cpu_be.as_ref(), &mut ctx)?;
                for (d, &fv) in x.iter_mut().zip(fo.iter()) { *d += fv; }
            }
            prefix_hiddens.push((x, sample.target_ids.iter().map(|o| o.map_or(-1_i32, |v| v as i32)).collect::<Vec<_>>(), sample.supervised_tokens));
        }

        let (mut targets, mut reg_keys, mut rng_s) = (Vec::new(), Vec::new(), cfg.seed ^ 0x5456_4D4C_4F52_4132_u64);
        for (l, (_, gqa, _, ffn)) in model.gqa_blocks.iter().enumerate().skip(start_layer) {
            for proj in &scope.target_projs {
                let (in_f, out_f) = match proj.as_str() {
                    "q_proj" => (gqa.q_proj.in_features, gqa.q_proj.out_features), "k_proj" => (gqa.k_proj.in_features, gqa.k_proj.out_features),
                    "v_proj" => (gqa.v_proj.in_features, gqa.v_proj.out_features), "o_proj" => (gqa.o_proj.in_features, gqa.o_proj.out_features),
                    "gate_proj" => (ffn.gate_proj.in_features, ffn.gate_proj.out_features), "up_proj" => (ffn.up_proj.in_features, ffn.up_proj.out_features),
                    "down_proj" => (ffn.down_proj.in_features, ffn.down_proj.out_features), _ => return Err(CoreError::Config("unsupported LoRA projection")),
                };
                let ckey = format!("gqa_blocks.{l}.{proj}");
                reg_keys.extend([format!("{ckey}.lora_a"), format!("{ckey}.lora_b")]);
                let bound = 1.0_f32 / (in_f.max(1) as f32).sqrt();
                let lora_a = (0..in_f * rank).map(|_| {
                    rng_s = rng_s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let z = ((rng_s ^ (rng_s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (rng_s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0) * bound
                }).collect();
                targets.push(MultiLayerLoraTarget {
                    layer_idx: l, proj_name: proj.clone(), canonical_key: ckey, in_features: in_f, out_features: out_f,
                    rank, alpha: cfg.alpha, scaling, lora_a, lora_b: vec![0.0_f32; rank * out_f],
                });
            }
        }
        let registry = DeterministicParamRegistry::from_canonical_keys(&reg_keys);
        let ckpt_binding = build_multilayer_lora_binding(cfg, &registry, &targets);
        let mut init_m: Vec<[Vec<f32>; 4]> = targets.iter().map(|t| [vec![0.0; t.lora_a.len()], vec![0.0; t.lora_a.len()], vec![0.0; t.lora_b.len()], vec![0.0; t.lora_b.len()]]).collect();
        let (mut global_step, mut sampler_cursor) = (0_u64, 0_usize);
        if let Some(rp) = resume_ckpt {
            let loaded = load_lora_resume_checkpoint_bound(rp, &receipt_before.base_sha256, &ds_sha, &ckpt_binding)?;
            (global_step, sampler_cursor) = (loaded.inner.global_step, loaded.inner.sampler_cursor);
            for (i, t) in targets.iter_mut().enumerate() {
                let (pa, pb) = (registry.key_to_id[&format!("{}.lora_a", t.canonical_key)], registry.key_to_id[&format!("{}.lora_b", t.canonical_key)]);
                t.lora_a.clone_from(loaded.inner.master_weights.get(&pa).ok_or(CoreError::ArtifactCorrupted("missing LoRA A"))?);
                t.lora_b.clone_from(loaded.inner.master_weights.get(&pb).ok_or(CoreError::ArtifactCorrupted("missing LoRA B"))?);
                if let Some(m) = loaded.inner.optimizer.moments.get(&pa) { init_m[i][0].copy_from_slice(&m.exp_avg); init_m[i][1].copy_from_slice(&m.exp_avg_sq); }
                if let Some(m) = loaded.inner.optimizer.moments.get(&pb) { init_m[i][2].copy_from_slice(&m.exp_avg); init_m[i][3].copy_from_slice(&m.exp_avg_sq); }
            }
        }
        let start_step = global_step;
        let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets.iter().map(|t| (t.lora_a.clone(), t.lora_b.clone())).collect();
        let tmap: BTreeMap<(usize, &str), usize> = targets.iter().enumerate().map(|(i, t)| ((t.layer_idx - start_layer, t.proj_name.as_str()), i)).collect();

        let (ce_chunk, cache_slots, local_n) = (((128 * 1024 * 1024) / (2 * v_dim.max(1) * 4)).max(1).min(max_seq), if use_grad_ckpt { 1 } else { num_active }, cluster.local_ranks());
        let (mut base_weight_bytes, mut fp32_equiv_base_bytes, mut rank_states) = (0_usize, 0_usize, Vec::with_capacity(local_n));
        let (hb, sb, qb, kvb, fb, lseb) = (max_seq * h_dim * 4, max_seq * 4, max_seq * q_dim * 4, max_seq * kv_dim * 4, max_seq * f_dim * 4, num_q * max_seq * 4);
        for r in 0..local_n {
            cluster.guards[r].bind()?;
            let ext = CudaTrainQloraExt::new(&cluster.sessions[r])?;
            let (mut r_bw, mut r_fp32, mut layers) = (0_usize, 0_usize, Vec::with_capacity(num_active));
            for (anorm, gqa, fnorm, ffn) in model.gqa_blocks.iter().skip(start_layer) {
                cluster.guards[r].bind()?;
                let s = &mut cluster.sessions[r];
                let d_an = s.alloc_managed(anorm.weight.len() * 4)?; s.upload_f32(d_an, &anorm.weight)?;
                let d_fn = s.alloc_managed(fnorm.weight.len() * 4)?; s.upload_f32(d_fn, &fnorm.weight)?;
                let src: [(&[f32], usize, usize); 7] = [
                    (&gqa.q_proj.weight, gqa.q_proj.in_features, gqa.q_proj.out_features), (&gqa.k_proj.weight, gqa.k_proj.in_features, gqa.k_proj.out_features),
                    (&gqa.v_proj.weight, gqa.v_proj.in_features, gqa.v_proj.out_features), (&gqa.o_proj.weight, gqa.o_proj.in_features, gqa.o_proj.out_features),
                    (&ffn.gate_proj.weight, ffn.gate_proj.in_features, ffn.gate_proj.out_features), (&ffn.up_proj.weight, ffn.up_proj.in_features, ffn.up_proj.out_features),
                    (&ffn.down_proj.weight, ffn.down_proj.in_features, ffn.down_proj.out_features),
                ];
                let mut projs = [CudaBaseMatrix::Fp32(0); 7];
                for (mi, &(w, inf, outf)) in src.iter().enumerate() {
                    r_fp32 += w.len() * 4;
                    let (m, b) = if prec == CudaTrainPrecision::Nf4 {
                        let q = FrozenNf4BaseMatrix::quantize_from_f32(w, inf, outf, 32)?;
                        CudaTrainQloraExt::upload_nf4_base_matrix(s, &q.packed_nibbles, &q.quant_block_scales, q.super_scale, q.block_size)?
                    } else { CudaTrainQloraExt::upload_dense_base_matrix(s, w, prec)? };
                    r_bw += b; projs[mi] = m;
                }
                let mut qkv_bias = [0_u64; 3];
                for (bi, opt) in [&gqa.q_bias, &gqa.k_bias, &gqa.v_bias].into_iter().enumerate() {
                    if let Some(b) = opt { let p = s.alloc_managed(b.len() * 4)?; s.upload_f32(p, b)?; qkv_bias[bi] = p; }
                }
                layers.push(LoraLayerW { norms: [d_an, d_fn], eps: [anorm.eps, fnorm.eps], projs, qkv_bias, rope_theta: gqa.rope_theta });
            }
            if r == 0 { base_weight_bytes = r_bw; fp32_equiv_base_bytes = r_fp32; }
            let mut bounds = Vec::with_capacity(num_active + 1);
            for _ in 0..=num_active { bounds.push(cluster.alloc_on_rank(r, hb)?); }
            let mut caches = Vec::with_capacity(cache_slots);
            for _ in 0..cache_slots { caches.push(cluster.alloc_arr(r, [hb, sb, qb, kvb, kvb, lseb, qb, hb, hb, sb, fb, fb, fb])?); }
            let sc = cluster.alloc_arr(r, [
                sb, model.final_norm.weight.len() * 4, model.heads.lm_head.weight.len() * 4, sb, hb, sb,
                ce_chunk * v_dim * 4, ce_chunk * v_dim * 4, ce_chunk * 4, hb, hb, fb, fb, fb, hb, hb, hb, qb, lseb, qb, kvb, kvb, hb, hb, max_seq * rank * 4,
            ])?;
            cluster.sessions[r].upload_f32(sc[0], &vec![1.0_f32; max_seq])?;
            cluster.sessions[r].upload_f32(sc[1], &model.final_norm.weight)?;
            cluster.sessions[r].upload_f32(sc[2], &model.heads.lm_head.weight)?;
            let mut tbufs = Vec::with_capacity(targets.len());
            for (i, t) in targets.iter().enumerate() {
                let (ab, bb) = (t.lora_a.len() * 4, t.lora_b.len() * 4);
                let tb = cluster.alloc_arr(r, [ab, bb, ab, bb, ab, bb, ab, ab, bb, bb])?;
                let s = &cluster.sessions[r];
                s.upload_f32(tb[0], &t.lora_a)?; s.upload_f32(tb[1], &t.lora_b)?;
                s.upload_f32(tb[6], &init_m[i][0])?; s.upload_f32(tb[7], &init_m[i][1])?;
                s.upload_f32(tb[8], &init_m[i][2])?; s.upload_f32(tb[9], &init_m[i][3])?;
                tbufs.push((tb, t.in_features, t.out_features));
            }
            rank_states.push(RankLoraState { ext, layers, bounds, caches, sc, targets: tbufs });
        }

        let world = mesh_cfg.world_size;
        let mut shards: Vec<Vec<usize>> = vec![Vec::new(); world];
        for i in 0..prefix_hiddens.len() { shards[i % world].push(i); }
        let rank_ids: Vec<usize> = if mesh_cfg.nccl_unique_id.is_some() { vec![mesh_cfg.rank] } else { (0..world).collect() };
        let mut hloss = vec![0.0_f32; ce_chunk];
        let eval_diag = |sess: &CudaTrainBackwardSession, st: &RankLoraState, hloss: &mut [f32]| -> CoreResult<f64> {
            let mut sum = 0.0_f64;
            for (x0, tgts_i32, sup) in &prefix_hiddens {
                sum += lora_run_sample_unnorm(sess, st, &tmap, prec, use_grad_ckpt, model.final_norm.eps, ce_chunk, dims, v_dim, rank as u32, scaling, x0, tgts_i32, false, hloss)? / ((*sup).max(1) as f64);
            }
            Ok(sum / (prefix_hiddens.len().max(1) as f64))
        };
        let diag_loss_before = eval_diag(&cluster.sessions[0], &rank_states[0], &mut hloss)?;
        let mut hgrads: Vec<(Vec<f32>, Vec<f32>)> = targets.iter().map(|t| (vec![0.0; t.lora_a.len()], vec![0.0; t.lora_b.len()])).collect();
        let (beta1, beta2, eps) = (0.9_f32, 0.999_f32, 1e-8_f32);
        let (mut steps_executed, mut tokens_processed, mut nccl_allreduce_calls) = (0_usize, 0_usize, 0_u64);
        let train_t0 = std::time::Instant::now();
        while (global_step as usize) < cfg.steps {
            let (mut local_stats, mut pre_votes) = (Vec::with_capacity(local_n), Vec::with_capacity(local_n));
            for r in 0..local_n {
                let (gr, sess) = (rank_ids[r], &cluster.sessions[r]);
                for &(tb, inf, outf) in &rank_states[r].targets { sess.zero_device_f32(tb[2], inf * rank)?; sess.zero_device_f32(tb[3], rank * outf)?; }
                let (mut l_loss, mut l_sup) = (0.0_f64, 0_usize);
                if !shards[gr].is_empty() {
                    let (x0, tgts_i32, sup) = &prefix_hiddens[shards[gr][sampler_cursor % shards[gr].len()]];
                    l_loss = lora_run_sample_unnorm(sess, &rank_states[r], &tmap, prec, use_grad_ckpt, model.final_norm.eps, ce_chunk, dims, v_dim, rank as u32, scaling, x0, tgts_i32, true, &mut hloss)?;
                    l_sup = *sup; tokens_processed += tgts_i32.len();
                }
                sess.sync_stream()?; local_stats.push([l_loss, l_sup as f64]); pre_votes.push(u32::from(l_loss.is_finite()));
            }
            sampler_cursor += 1;
            let (red_stats, pre_ok) = (cluster.all_reduce_stats_f64(&local_stats)?, cluster.all_reduce_vote_min_u32(&pre_votes)?);
            nccl_allreduce_calls += 2;
            let g_toks = red_stats[0][1];
            if g_toks <= 0.0 { return Err(CoreError::NumericalFault("CUDA multi-GPU LoRA DDP global supervised tokens == 0 (N09)")); }
            let inv_g = (1.0_f64 / g_toks) as f32;
            for ti in 0..targets.len() {
                let (ga_s, ga_r): (Vec<u64>, Vec<u64>) = rank_states.iter().map(|s| (s.targets[ti].0[2], s.targets[ti].0[4])).unzip();
                let (gb_s, gb_r): (Vec<u64>, Vec<u64>) = rank_states.iter().map(|s| (s.targets[ti].0[3], s.targets[ti].0[5])).unzip();
                cluster.all_reduce_device_f32(&ga_s, &ga_r, targets[ti].lora_a.len())?;
                cluster.all_reduce_device_f32(&gb_s, &gb_r, targets[ti].lora_b.len())?;
                nccl_allreduce_calls += 2;
            }
            let (mut g_sq, mut post_votes) = (0.0_f64, Vec::with_capacity(local_n));
            for r in 0..local_n {
                let mut fin = pre_ok[r] == 1;
                for (ti, &(tb, _, _)) in rank_states[r].targets.iter().enumerate() {
                    cluster.sessions[r].download_f32(tb[4], &mut hgrads[ti].0)?; cluster.sessions[r].download_f32(tb[5], &mut hgrads[ti].1)?;
                    for &g in hgrads[ti].0.iter().chain(hgrads[ti].1.iter()) {
                        if !g.is_finite() { fin = false; break; }
                        if r == 0 { let gs = f64::from(g * inv_g); g_sq += gs * gs; }
                    }
                }
                post_votes.push(u32::from(fin));
            }
            nccl_allreduce_calls += 1;
            if cluster.all_reduce_vote_min_u32(&post_votes)?[0] == 0 { return Err(CoreError::NumericalFault("non-finite multi-GPU LoRA grad after NCCL AllReduce (N09)")); }
            let g_norm = g_sq.sqrt();
            let (clip_scale, t) = (if g_norm > 1.0 { inv_g * ((1.0 / g_norm) as f32) } else { inv_g }, (global_step + 1) as i32);
            let (ib1, ib2) = (1.0 / (1.0 - beta1.powi(t)), 1.0 / (1.0 - beta2.powi(t)));
            for r in 0..local_n {
                for &(tb, inf, outf) in &rank_states[r].targets {
                    cluster.sessions[r].launch_adamw_step_f32(tb[0], tb[4], tb[6], tb[7], (inf * rank) as u32, cfg.lr as f32, beta1, beta2, eps, 0.0, ib1, ib2, clip_scale)?;
                    cluster.sessions[r].launch_adamw_step_f32(tb[1], tb[5], tb[8], tb[9], (rank * outf) as u32, cfg.lr as f32, beta1, beta2, eps, 0.0, ib1, ib2, clip_scale)?;
                }
            }
            cluster.sync_all_compute()?; global_step += 1; steps_executed += 1;
        }
        let (train_secs, diag_loss_after) = (train_t0.elapsed().as_secs_f64(), eval_diag(&cluster.sessions[0], &rank_states[0], &mut hloss)?);

        let mut max_rank_adapter_diff = 0.0_f64;
        for (ti, t) in targets.iter_mut().enumerate() {
            let tb0 = rank_states[0].targets[ti].0;
            cluster.sessions[0].download_f32(tb0[0], &mut t.lora_a)?; cluster.sessions[0].download_f32(tb0[1], &mut t.lora_b)?;
            if save_ckpt.is_some() {
                cluster.sessions[0].download_f32(tb0[6], &mut init_m[ti][0])?; cluster.sessions[0].download_f32(tb0[7], &mut init_m[ti][1])?;
                cluster.sessions[0].download_f32(tb0[8], &mut init_m[ti][2])?; cluster.sessions[0].download_f32(tb0[9], &mut init_m[ti][3])?;
            }
            for r in 1..local_n {
                let (mut ra, mut rb) = (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_b.len()]);
                cluster.sessions[r].download_f32(rank_states[r].targets[ti].0[0], &mut ra)?;
                cluster.sessions[r].download_f32(rank_states[r].targets[ti].0[1], &mut rb)?;
                for (&a, &b) in t.lora_a.iter().zip(ra.iter()).chain(t.lora_b.iter().zip(rb.iter())) {
                    max_rank_adapter_diff = max_rank_adapter_diff.max((f64::from(a) - f64::from(b)).abs());
                }
            }
        }
        let (peak_vram_alloc_bytes, cuda_sync_count) = (cluster.sessions[0].allocated_vram_bytes(), cluster.sessions.iter().map(|s| s.sync_count()).sum());
        drop(rank_states); drop(cluster);

        if let Some(sp) = save_ckpt {
            let (mut tensors, mut moments) = (Vec::with_capacity(targets.len() * 2), BTreeMap::new());
            for (i, t) in targets.iter().enumerate() {
                let (pa, pb) = (registry.key_to_id[&format!("{}.lora_a", t.canonical_key)], registry.key_to_id[&format!("{}.lora_b", t.canonical_key)]);
                tensors.extend([(pa.0, t.lora_a.clone()), (pb.0, t.lora_b.clone())]);
                moments.insert(pa, ParamMomentState { exp_avg: std::mem::take(&mut init_m[i][0]), exp_avg_sq: std::mem::take(&mut init_m[i][1]) });
                moments.insert(pb, ParamMomentState { exp_avg: std::mem::take(&mut init_m[i][2]), exp_avg_sq: std::mem::take(&mut init_m[i][3]) });
            }
            save_lora_resume_checkpoint_bound(sp, &receipt_before.base_sha256, &ds_sha, &cfg.run_id, global_step, sampler_cursor, cfg.seed, tensors, moments, global_step, &ckpt_binding)?;
        }
        let receipt_after = compute_model_identity_receipt(Some(model_dir), &model_id, "hf-cuda-lora-ddp", None, Some(&cfg.run_id))?;
        if receipt_before.base_sha256 != receipt_after.base_sha256 {
            return Err(CoreError::ArtifactVerify("frozen base model SHA-256 mutated during CUDA multi-GPU LoRA DDP"));
        }
        let target_stats = targets.iter().zip(init_weights.iter()).map(|(t, (ia, ib))| TargetUpdateStat {
            canonical_key: t.canonical_key.clone(), lora_a_delta_l2: l2_diff(ia, &t.lora_a), lora_b_delta_l2: l2_diff(ib, &t.lora_b),
        }).collect();
        let mut bundle = MultiLoraAdapterBundle {
            schema_version: TV_LORA_V2_SCHEMA.to_string(), artifact_id: cfg.artifact_id.clone(), run_id: cfg.run_id.clone(),
            magnitude_mode: if prec == CudaTrainPrecision::Nf4 { "qlora_nf4_b32".to_string() } else { "plain_lora".to_string() },
            base_model_id: model_id.clone(), base_sha256: receipt_after.base_sha256.clone(),
            tokenizer_sha256: receipt_after.tokenizer_sha256.clone(), registry_sha256: registry.registry_sha256.clone(),
            weights_sha256: String::new(), bundle_sha256: String::new(),
            targets: targets.iter().map(|t| MultiLoraTargetEntry {
                canonical_key: t.canonical_key.clone(), layer_idx: t.layer_idx, in_features: t.in_features,
                out_features: t.out_features, rank: t.rank, alpha: t.alpha, scaling: t.scaling,
                lora_a_sha256: String::new(), lora_b_sha256: String::new(), lora_a: t.lora_a.clone(), lora_b: t.lora_b.clone(),
            }).collect(),
        };
        bundle.save_to_dir(out_dir)?;

        Ok(MultiGpuLoraDdpReport {
            inner: MultiLayerLoraReport {
                artifact_id: cfg.artifact_id.clone(), schema_version: TV_LORA_V2_SCHEMA.to_string(),
                base_model_id: model_id, base_sha256_before: receipt_before.base_sha256,
                base_sha256_after: receipt_after.base_sha256, bundle_sha256: bundle.bundle_sha256,
                registry_sha256: registry.registry_sha256, target_stats, start_step, steps_executed,
                end_step: global_step, supervised_tokens, diag_loss_before, diag_loss_after,
                attn_workspace_bytes: (cache_slots + 1) * lseb, ce_chunk_tokens: ce_chunk, peak_vram_alloc_bytes,
                requested_grad_ckpt: scope.grad_checkpoint, effective_grad_ckpt: use_grad_ckpt, cuda_sync_count,
                host_rss_bytes: crate::rsi_lora_multi::read_current_host_rss_bytes(),
                step_ms: if steps_executed > 0 { (train_secs * 1_000.0) / (steps_executed as f64) } else { 0.0 },
                tok_per_s: if train_secs > 0.0 { (tokens_processed as f64) / train_secs } else { 0.0 },
                precision: prec.as_str().to_string(), base_weight_bytes, fp32_equiv_base_bytes,
            },
            world_size: world, mesh: mesh_cfg.clone(), max_rank_adapter_diff, nccl_allreduce_calls,
        })
    }
}

/// Real multi-GPU CUDA NCCL DDP training driver (`LM head` + `N09` two-phase post-reduction vote + `D_global` + `TVCKPT17`).
pub fn run_cuda_nccl_ddp_training(
    model_dir: Option<&Path>, dataset_path: Option<&Path>, cfg: &DdpTrainConfig,
    mesh_cfg: &CudaDistributedMeshConfig, resume_ckpt: Option<&Path>, save_ckpt: Option<&Path>,
) -> CoreResult<DdpTrainReport> {
    #[cfg(feature = "cuda")] { cuda_impl::run_cuda_nccl_ddp_training_impl(model_dir, dataset_path, cfg, mesh_cfg, resume_ckpt, save_ckpt) }
    #[cfg(not(feature = "cuda"))] { let _ = (model_dir, dataset_path, cfg, mesh_cfg, resume_ckpt, save_ckpt); Err(CoreError::Unsupported("CUDA multi-GPU NCCL DDP requires binary built with --features cuda")) }
}

/// Real multi-GPU CUDA NCCL 7-projection Multi-Layer LoRA DDP driver (`tv-lora-v2`).
#[allow(clippy::too_many_arguments)]
pub fn run_cuda_multi_gpu_lora_ddp(
    model_dir: &Path, dataset_path: &Path, manifest_path: Option<&Path>, out_dir: &Path,
    cfg: &MultiLayerLoraConfig, scope: &MultiLayerLoraScope, mesh_cfg: &CudaDistributedMeshConfig,
    resume_ckpt: Option<&Path>, save_ckpt: Option<&Path>,
) -> CoreResult<MultiGpuLoraDdpReport> {
    #[cfg(feature = "cuda")] { cuda_impl::run_cuda_multi_gpu_lora_ddp_impl(model_dir, dataset_path, manifest_path, out_dir, cfg, scope, mesh_cfg, resume_ckpt, save_ckpt) }
    #[cfg(not(feature = "cuda"))] { let _ = (model_dir, dataset_path, manifest_path, out_dir, cfg, scope, mesh_cfg, resume_ckpt, save_ckpt); Err(CoreError::Unsupported("CUDA multi-GPU NCCL DDP requires binary built with --features cuda")) }
}

/// Synchronizes per-rank FP32 modular supernet gradients over real CUDA GPU VRAM + NCCL.
pub fn run_cuda_nccl_modular_grad_sync(mesh_cfg: &CudaDistributedMeshConfig, per_rank_vecs: &[Vec<f32>]) -> CoreResult<(Vec<f32>, u64)> {
    #[cfg(feature = "cuda")] { cuda_impl::run_cuda_nccl_vec_allreduce(mesh_cfg, per_rank_vecs) }
    #[cfg(not(feature = "cuda"))] { let _ = (mesh_cfg, per_rank_vecs); Err(CoreError::Unsupported("CUDA multi-GPU NCCL DDP requires binary built with --features cuda")) }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::rsi_m4_trainers::DdpFaultInjection;

    #[test]
    fn cuda_distributed_mesh_3d_validation_and_1m_context_baseline() {
        let args: Vec<String> = [
            "tv-train", "ddp", "--world-size", "8", "--dp-size", "2", "--cp-size", "2",
            "--tp-size", "2", "--ep-size", "4", "--rank", "3",
        ].iter().map(|s| (*s).to_string()).collect();
        let cfg = CudaDistributedMeshConfig::parse_cli(&args, 2, 2).unwrap();
        assert_eq!((cfg.world_size, cfg.dp_size, cfg.cp_size, cfg.tp_size, cfg.ep_size, cfg.rank), (8, 2, 2, 2, 4, 3));
        assert_eq!(cfg.context_baseline_tokens, 1_048_576);
        assert_eq!(cfg.validate().unwrap().world_size, 8);

        let bad_mesh: Vec<String> = ["tv-train", "ddp", "--world-size", "8", "--dp-size", "2", "--tp-size", "2"]
            .iter().map(|s| (*s).to_string()).collect();
        assert!(CudaDistributedMeshConfig::parse_cli(&bad_mesh, 2, 2).is_err());

        let bad_uid: Vec<String> = ["tv-train", "ddp", "--world-size", "2", "--nccl-unique-id", "deadbeef"]
            .iter().map(|s| (*s).to_string()).collect();
        assert!(CudaDistributedMeshConfig::parse_cli(&bad_uid, 2, 2).is_err());
    }

    #[test]
    fn cuda_distributed_ep_engine_routes_and_reduces_expert_gradients() {
        let cfg = CudaDistributedMeshConfig {
            world_size: 4, dp_size: 4, cp_size: 1, tp_size: 1, ep_size: 2, rank: 0,
            nccl_unique_id: None, context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS,
        };
        let (owner_map, _) = cfg.validate_expert_parallel(4, 2).unwrap().unwrap();
        assert_eq!((owner_map.ep_world_size(), owner_map.local_expert_count(0), owner_map.local_expert_count(1)), (2, 2, 2));

        let r0 = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0], vec![7.0, 8.0]];
        let r1 = vec![vec![0.5, 0.5], vec![1.0, 1.0], vec![1.5, 1.5], vec![2.0, 2.0]];
        let reduced = cfg.route_expert_parallel_gradients(4, 2, &[r0, r1]).unwrap();
        assert_eq!(reduced[0], vec![1.5, 2.5]);
        assert_eq!(reduced[3], vec![9.0, 10.0]);
    }

    #[test]
    fn cuda_nccl_ddp_fails_closed_without_cuda_or_live_gpus() {
        let mesh = CudaDistributedMeshConfig::from_world_size(2).unwrap();
        let ddp_cfg = DdpTrainConfig {
            world_size: 2, steps: 1, lr: 1e-3, max_seq_len: 32, seed: 42,
            run_id: "nccl-fail-closed".to_string(), use_cuda: true, verify_parity: false,
            inject_fault: DdpFaultInjection::None,
        };
        let err = run_cuda_nccl_ddp_training(None, None, &ddp_cfg, &mesh, None, None).unwrap_err();
        assert!(matches!(err, CoreError::Unsupported(_)), "unexpected error: {err:?}");
    }
}
