//! Memory residency policy, on-demand streaming MoE expert slab helpers, and footprint
//! accounting for `Qwen4ExpGgufEngine` on 32 GB Apple Silicon unified-memory systems.

use tensvode_core_error::{CoreError, CoreResult};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_loader_gguf::{
    GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
};
use tensvode_loader_gguf::{ShardedGgufReader, ggml_tensor_byte_len};

use crate::qwen4_expert_les::{
    ExpertScheduler, LookaheadMode, NextLayerLookahead, StreamingLayerSlabs,
};
use crate::qwen4_expert_pool::StreamingScratchBuffers;

use super::{
    QuantizedGgmlMatrix, QuantizedGgmlMoeSlab, Qwen4LayerWeights, Qwen4MixerWeights,
    Qwen4MoeWeights, StreamingEmbeddingSpec, dot_f32, matvec_quantized, moe_top_k_matvec,
    sigmoid_f32, silu_f32,
};
use crate::qwen4_math::select_top_k_softmax_first;

/// Memory residency policy for `Qwen4ExpGgufEngine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4MemoryMode {
    /// Keeps all 2D/3D decoder weights (including 3D MoE expert slabs) resident in unified RAM.
    FullResident,
    /// Keeps dense attention, Gated DeltaNet, shared-expert, and router weights resident while
    /// streaming only the `top_k` active MoE experts from disk on demand.
    StreamingExperts32Gb,
}

impl Qwen4MemoryMode {
    /// Selects `StreamingExperts32Gb` when `TV_LOW_MEM_32G=1` is set in the environment,
    /// otherwise defaults to `FullResident`.
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var("TV_LOW_MEM_32G") {
            Ok(v) if matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES") => {
                Self::StreamingExperts32Gb
            }
            _ => Self::FullResident,
        }
    }
}

/// Metadata-only reference to a 3D MoE expert slab kept on disk for on-demand Top-K streaming.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingMoeSlabRef {
    pub tensor_name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_experts: usize,
    pub ggml_type: u32,
    pub expert_stride_bytes: u64,
}

impl StreamingMoeSlabRef {
    /// Indexes an optional 3D MoE expert slab from GGUF headers without reading its payload bytes.
    pub fn try_from_reader(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Self>> {
        let Some(loc) = reader.tensor_info(name) else {
            return Ok(None);
        };
        if loc.dims.len() != 3 {
            return Err(CoreError::InvalidLayout(
                "expected 3D tensor for StreamingMoeSlabRef",
            ));
        }
        let (in_dim, out_dim, num_experts) = (loc.dims[0], loc.dims[1], loc.dims[2]);
        if in_dim == 0 || out_dim == 0 || num_experts == 0 {
            return Err(CoreError::InvalidLayout(
                "StreamingMoeSlabRef dimensions must be > 0",
            ));
        }
        let row_bytes = ggml_tensor_byte_len(loc.ggml_type, in_dim)?;
        let expert_stride = row_bytes
            .checked_mul(out_dim)
            .ok_or(CoreError::InvalidLayout(
                "StreamingMoeSlabRef expert stride overflow",
            ))?;
        let _total = expert_stride
            .checked_mul(num_experts)
            .ok_or(CoreError::InvalidLayout(
                "StreamingMoeSlabRef total byte length overflow",
            ))?;
        Ok(Some(Self {
            tensor_name: name.to_string(),
            in_dim,
            out_dim,
            num_experts,
            ggml_type: loc.ggml_type,
            expert_stride_bytes: expert_stride as u64,
        }))
    }

    /// Returns the total on-disk byte size of all experts in this 3D MoE slab.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        usize::try_from(self.expert_stride_bytes)
            .unwrap_or(usize::MAX)
            .saturating_mul(self.num_experts)
    }
}

/// Storage backing for a 3D MoE expert slab (resident in RAM or streamed on demand from disk).
#[derive(Clone, Debug)]
pub(super) enum Qwen4MoeSlabStorage {
    Resident(QuantizedGgmlMoeSlab),
    Streaming(StreamingMoeSlabRef),
}

impl Qwen4MoeSlabStorage {
    pub(super) fn out_dim(&self) -> usize {
        match self {
            Self::Resident(slab) => slab.out_dim,
            Self::Streaming(slab_ref) => slab_ref.out_dim,
        }
    }

    pub(super) fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident(slab) => slab.raw_bytes.len(),
            Self::Streaming(_) => 0,
        }
    }

    pub(super) fn streamed_bytes(&self) -> usize {
        match self {
            Self::Resident(_) => 0,
            Self::Streaming(slab_ref) => slab_ref.total_bytes(),
        }
    }
}

pub(super) fn load_moe_slab(
    reader: &ShardedGgufReader,
    name: &str,
    memory_mode: Qwen4MemoryMode,
    missing_msg: &'static str,
) -> CoreResult<Qwen4MoeSlabStorage> {
    match memory_mode {
        Qwen4MemoryMode::FullResident => Ok(Qwen4MoeSlabStorage::Resident(
            QuantizedGgmlMoeSlab::try_from_reader(reader, name)?
                .ok_or(CoreError::ArtifactCorrupted(missing_msg))?,
        )),
        Qwen4MemoryMode::StreamingExperts32Gb => Ok(Qwen4MoeSlabStorage::Streaming(
            StreamingMoeSlabRef::try_from_reader(reader, name)?
                .ok_or(CoreError::ArtifactCorrupted(missing_msg))?,
        )),
    }
}

pub(super) fn dispatch_moe_slab_matvec(
    reader: &ShardedGgufReader,
    storage: &Qwen4MoeSlabStorage,
    x: &[f32],
    expert_ids: &[u32],
    expert_weights: &[f32],
) -> CoreResult<Vec<f32>> {
    match storage {
        Qwen4MoeSlabStorage::Resident(slab) => {
            moe_top_k_matvec(slab, x, expert_ids, expert_weights)
        }
        Qwen4MoeSlabStorage::Streaming(slab_ref) => {
            moe_top_k_matvec_streaming(reader, slab_ref, x, expert_ids, expert_weights)
        }
    }
}

/// Executes one single expert matrix-vector multiply from a borrowed `&[u8]` weight slice
/// directly into caller-owned `out` (zero temporary `Vec<u8>` copy).
///
/// Returns `Ok(true)` when executed via a fused Metal GPU kernel (`Q2_K`, `Q3_K`, `Q4_K`,
/// `Q5_K`, `Q6_K`, `IQ4_XS`), or `Ok(false)` when executed on CPU.
pub(crate) fn moe_single_expert_matvec_into(
    ggml_type: u32,
    in_dim: usize,
    out_dim: usize,
    expert_raw: &[u8],
    x: &[f32],
    weight: f32,
    out: &mut [f32],
) -> CoreResult<bool> {
    if x.len() != in_dim || out.len() != out_dim {
        return Err(CoreError::InvalidLayout(
            "moe_single_expert_matvec_into dimension mismatch",
        ));
    }
    let row_bytes = ggml_tensor_byte_len(ggml_type, in_dim)?;
    let expected_bytes = row_bytes
        .checked_mul(out_dim)
        .ok_or(CoreError::InvalidLayout(
            "moe_single_expert_matvec_into byte length overflow",
        ))?;
    if expert_raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "moe_single_expert_matvec_into payload length mismatch",
        ));
    }
    if weight == 0.0 {
        out.fill(0.0);
        return Ok(false);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        let ids = [0_u32];
        let ws = [weight];
        let gpu_res = match ggml_type {
            GGML_TYPE_Q2_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q2_k(
                x, expert_raw, 1, &ids, &ws, in_dim, out_dim,
            )),
            GGML_TYPE_Q3_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q3_k(
                x, expert_raw, 1, &ids, &ws, in_dim, out_dim,
            )),
            GGML_TYPE_Q4_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q4_k(
                x, expert_raw, 1, &ids, &ws, in_dim, out_dim,
            )),
            GGML_TYPE_Q5_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q5_k(
                x, expert_raw, 1, &ids, &ws, in_dim, out_dim,
            )),
            GGML_TYPE_Q6_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q6_k(
                x, expert_raw, 1, &ids, &ws, in_dim, out_dim,
            )),
            GGML_TYPE_IQ4_XS => Some(tensvode_metal_core::gpu_moe_top_k_gemv_iq4_xs(
                x, expert_raw, 1, &ids, &ws, in_dim, out_dim,
            )),
            _ => None,
        };
        if let Some(Ok(gpu_out)) = gpu_res {
            out.copy_from_slice(&gpu_out);
            return Ok(true);
        }
    }

    #[cfg(feature = "cuda")]
    {
        if tensvode_cuda_core::ggml_cuda_block_layout(ggml_type).is_some() {
            if let Ok(exec) = tensvode_cuda_core::CudaGgufSlabExecutor::global() {
                let ids = [0_u32];
                let ws = [weight];
                if let Ok(gpu_out) =
                    exec.moe_topk_weighted(ggml_type, x, expert_raw, 1, &ids, &ws, in_dim, out_dim)
                {
                    out.copy_from_slice(&gpu_out);
                    return Ok(true);
                }
            }
        }
    }

    tensvode_loader_gguf::gemv_ggml_parallel_into(
        ggml_type, expert_raw, in_dim, out_dim, x, weight, out,
    )?;
    Ok(false)
}

/// Computes a deterministic 64-bit model fingerprint from GGUF header metadata (no payload reads).
pub(super) fn compute_model_fingerprint(
    reader: &ShardedGgufReader,
    arch: &str,
    main_layers: usize,
    vocab_size: usize,
) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mix = |acc: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *acc ^= u64::from(b);
            *acc = acc.wrapping_mul(0x0000_0100_0000_01B3);
        }
    };
    mix(&mut h, arch.as_bytes());
    mix(&mut h, &(main_layers as u64).to_le_bytes());
    mix(&mut h, &(vocab_size as u64).to_le_bytes());
    mix(&mut h, &(reader.shard_count() as u64).to_le_bytes());
    mix(&mut h, &(reader.tensor_count() as u64).to_le_bytes());
    h.max(1)
}

/// Pre-allocates reusable streaming scratch buffers sized to the largest expert across `layers`.
pub(super) fn build_streaming_scratch(layers: &[Qwen4LayerWeights]) -> StreamingScratchBuffers {
    let mut max_gate = 0_usize;
    let mut max_up = 0_usize;
    let mut max_down = 0_usize;
    let mut max_ffn = 0_usize;
    let mut max_hidden = 0_usize;
    for layer in layers {
        if let Qwen4MoeSlabStorage::Streaming(g) = &layer.moe.gate_exps {
            max_gate = max_gate.max(usize::try_from(g.expert_stride_bytes).unwrap_or(0));
            max_ffn = max_ffn.max(g.out_dim);
        }
        if let Qwen4MoeSlabStorage::Streaming(u) = &layer.moe.up_exps {
            max_up = max_up.max(usize::try_from(u.expert_stride_bytes).unwrap_or(0));
            max_ffn = max_ffn.max(u.out_dim);
        }
        if let Qwen4MoeSlabStorage::Streaming(d) = &layer.moe.down_exps {
            max_down = max_down.max(usize::try_from(d.expert_stride_bytes).unwrap_or(0));
            max_hidden = max_hidden.max(d.out_dim);
        }
    }
    StreamingScratchBuffers::preallocate(max_gate, max_up, max_down, max_ffn, max_hidden)
}

/// Initializes the default streaming scheduler for `memory_mode` (`None` in `FullResident` so
/// full-resident execution incurs zero pool or scheduler overhead).
pub(super) fn build_default_streaming_scheduler(
    memory_mode: Qwen4MemoryMode,
    model_fingerprint: u64,
    layers: &[Qwen4LayerWeights],
) -> CoreResult<Option<ExpertScheduler>> {
    if memory_mode != Qwen4MemoryMode::StreamingExperts32Gb {
        return Ok(None);
    }
    let scratch = build_streaming_scratch(layers);
    let les = LookaheadMode::from_env();
    let env_slots = std::env::var("TV_EXPERT_POOL_SLOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    if let Some(slots) = env_slots {
        let single_bytes = scratch
            .gate_raw
            .len()
            .saturating_add(scratch.up_raw.len())
            .saturating_add(scratch.down_raw.len())
            .max(1);
        let max_bytes = std::env::var("TV_EXPERT_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or_else(|| single_bytes.saturating_mul(slots));
        let sched = ExpertScheduler::new_pooled(
            model_fingerprint,
            slots,
            max_bytes.max(single_bytes),
            les,
            scratch,
        )?;
        Ok(Some(sched))
    } else {
        let mut sched = ExpertScheduler::new_reuse_only(model_fingerprint, scratch);
        sched.set_lookahead_mode(les);
        Ok(Some(sched))
    }
}

/// Executes a streaming MoE layer via `ExpertScheduler` (or falls back to direct resident path),
/// preserving exact per-expert SwiGLU + shared-expert math order.
pub(super) fn run_moe_layer_streaming_aware(
    reader: &ShardedGgufReader,
    layer_idx: usize,
    moe: &Qwen4MoeWeights,
    next_moe: Option<&Qwen4MoeWeights>,
    x: &[f32],
    top_k: usize,
    scheduler: Option<&mut ExpertScheduler>,
) -> CoreResult<Vec<f32>> {
    let router_logits = matvec_quantized(&moe.router, x)?;
    let (expert_ids, expert_weights) = select_top_k_softmax_first(&router_logits, top_k);

    let mut out = match (&moe.gate_exps, &moe.up_exps, &moe.down_exps, scheduler) {
        (
            Qwen4MoeSlabStorage::Streaming(g),
            Qwen4MoeSlabStorage::Streaming(u),
            Qwen4MoeSlabStorage::Streaming(d),
            Some(sched),
        ) => {
            let slabs = StreamingLayerSlabs {
                layer_idx,
                gate: g,
                up: u,
                down: d,
            };
            let next_target =
                next_moe.and_then(|nm| match (&nm.gate_exps, &nm.up_exps, &nm.down_exps) {
                    (
                        Qwen4MoeSlabStorage::Streaming(ng),
                        Qwen4MoeSlabStorage::Streaming(nu),
                        Qwen4MoeSlabStorage::Streaming(nd),
                    ) => Some(NextLayerLookahead {
                        router: &nm.router,
                        slabs: StreamingLayerSlabs {
                            layer_idx: layer_idx + 1,
                            gate: ng,
                            up: nu,
                            down: nd,
                        },
                        top_k,
                    }),
                    _ => None,
                });
            sched.execute_moe_layer(
                reader,
                &slabs,
                x,
                &expert_ids,
                &expert_weights,
                next_target.as_ref(),
            )?
        }
        _ => {
            let mut acc = vec![0.0_f32; moe.down_exps.out_dim()];
            for (&eid, &weight) in expert_ids.iter().zip(expert_weights.iter()) {
                let gate = dispatch_moe_slab_matvec(reader, &moe.gate_exps, x, &[eid], &[1.0])?;
                let up = dispatch_moe_slab_matvec(reader, &moe.up_exps, x, &[eid], &[1.0])?;
                let act: Vec<f32> = gate
                    .iter()
                    .zip(up.iter())
                    .map(|(&gv, &uv)| silu_f32(gv) * uv)
                    .collect();
                let down =
                    dispatch_moe_slab_matvec(reader, &moe.down_exps, &act, &[eid], &[weight])?;
                for (o, &dv) in acc.iter_mut().zip(down.iter()) {
                    *o += dv;
                }
            }
            acc
        }
    };

    if let (Some(sg), Some(su), Some(sd)) = (&moe.shared_gate, &moe.shared_up, &moe.shared_down) {
        let g = matvec_quantized(sg, x)?;
        let u = matvec_quantized(su, x)?;
        let act: Vec<f32> = g
            .iter()
            .zip(u.iter())
            .map(|(&gv, &uv)| silu_f32(gv) * uv)
            .collect();
        let shared_out = matvec_quantized(sd, &act)?;
        let shared_scale = match &moe.shared_gate_inp {
            Some(w) if w.len() == x.len() => sigmoid_f32(dot_f32(w, x)),
            _ => 1.0_f32,
        };
        for (o, &s) in out.iter_mut().zip(shared_out.iter()) {
            *o = shared_scale.mul_add(s, *o);
        }
    }

    Ok(out)
}

/// Executes sparse Top-K MoE weighted GEMV by streaming only the active `expert_ids`
/// directly into a reusable buffer via `ShardedGgufReader::read_tensor_subrange_into`
/// (zero temporary per-expert `Vec` allocation or secondary copy).
pub fn moe_top_k_matvec_streaming_into(
    reader: &ShardedGgufReader,
    slab: &StreamingMoeSlabRef,
    x: &[f32],
    expert_ids: &[u32],
    expert_weights: &[f32],
    raw_scratch: &mut Vec<u8>,
    out: &mut [f32],
) -> CoreResult<()> {
    if x.len() != slab.in_dim || out.len() != slab.out_dim {
        return Err(CoreError::InvalidLayout(
            "moe_top_k_matvec_streaming_into dimension mismatch",
        ));
    }
    if expert_ids.len() != expert_weights.len() {
        return Err(CoreError::InvalidLayout(
            "moe_top_k_matvec_streaming_into expert_ids and expert_weights length mismatch",
        ));
    }
    out.fill(0.0);
    if expert_ids.is_empty() {
        return Ok(());
    }
    let expert_bytes_len = usize::try_from(slab.expert_stride_bytes)
        .map_err(|_| CoreError::InvalidLayout("streaming MoE expert stride exceeds usize"))?;
    if raw_scratch.len() < expert_bytes_len {
        raw_scratch.resize(expert_bytes_len, 0);
    }
    let mut partial = vec![0.0_f32; slab.out_dim];
    for (&eid, &weight) in expert_ids.iter().zip(expert_weights.iter()) {
        if (eid as usize) >= slab.num_experts {
            return Err(CoreError::InvalidLayout(
                "moe_top_k_matvec_streaming_into expert ID out of bounds",
            ));
        }
        let byte_offset =
            (eid as u64)
                .checked_mul(slab.expert_stride_bytes)
                .ok_or(CoreError::InvalidLayout(
                    "streaming MoE expert byte offset overflow",
                ))?;
        reader.read_tensor_subrange_into(
            &slab.tensor_name,
            byte_offset,
            &mut raw_scratch[..expert_bytes_len],
        )?;
        let _ = moe_single_expert_matvec_into(
            slab.ggml_type,
            slab.in_dim,
            slab.out_dim,
            &raw_scratch[..expert_bytes_len],
            x,
            weight,
            &mut partial,
        )?;
        for (dst, &v) in out.iter_mut().zip(partial.iter()) {
            *dst += v;
        }
    }
    Ok(())
}

/// Executes sparse Top-K MoE weighted GEMV by streaming only the active `expert_ids`
/// directly from disk via `ShardedGgufReader::read_tensor_subrange_into`.
pub fn moe_top_k_matvec_streaming(
    reader: &ShardedGgufReader,
    slab: &StreamingMoeSlabRef,
    x: &[f32],
    expert_ids: &[u32],
    expert_weights: &[f32],
) -> CoreResult<Vec<f32>> {
    let mut scratch = Vec::new();
    let mut out = vec![0.0_f32; slab.out_dim];
    moe_top_k_matvec_streaming_into(
        reader,
        slab,
        x,
        expert_ids,
        expert_weights,
        &mut scratch,
        &mut out,
    )?;
    Ok(out)
}

/// Computes `(resident_bytes, streamed_on_demand_bytes)` for all decoder weights and streamed tables.
pub(super) fn compute_engine_memory_footprint(
    token_embd: &StreamingEmbeddingSpec,
    ple_embd: Option<&StreamingEmbeddingSpec>,
    layers: &[Qwen4LayerWeights],
    output_hc: Option<&[f32]>,
    output_norm: &[f32],
    output_head: Option<&QuantizedGgmlMatrix>,
) -> (usize, usize) {
    let f32_opt = |v: Option<&[f32]>| v.map_or(0, |w| w.len().saturating_mul(4));
    let mat_opt = |m: Option<&QuantizedGgmlMatrix>| m.map_or(0, |w| w.raw_bytes.len());

    let mut resident = f32_opt(output_hc)
        .saturating_add(output_norm.len().saturating_mul(4))
        .saturating_add(mat_opt(output_head));
    let mut streamed = token_embd.vocab_size.saturating_mul(token_embd.row_bytes);
    if let Some(ple) = ple_embd {
        streamed = streamed.saturating_add(ple.vocab_size.saturating_mul(ple.row_bytes));
    }

    for layer in layers {
        resident = resident
            .saturating_add(layer.attn_norm.len().saturating_mul(4))
            .saturating_add(layer.ffn_norm.len().saturating_mul(4))
            .saturating_add(f32_opt(layer.attn_hc_in.as_deref()))
            .saturating_add(f32_opt(layer.attn_hc_out.as_deref()))
            .saturating_add(f32_opt(layer.ffn_hc_in.as_deref()))
            .saturating_add(f32_opt(layer.ffn_hc_out.as_deref()));

        match &layer.mixer {
            Qwen4MixerWeights::GatedDeltaNet(dn) => {
                resident = resident
                    .saturating_add(dn.qkv_proj.raw_bytes.len())
                    .saturating_add(mat_opt(dn.gate_proj.as_ref()))
                    .saturating_add(mat_opt(dn.alpha_proj.as_ref()))
                    .saturating_add(mat_opt(dn.beta_proj.as_ref()))
                    .saturating_add(f32_opt(dn.ssm_norm.as_deref()))
                    .saturating_add(dn.ssm_out.raw_bytes.len());
            }
            Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                resident = resident
                    .saturating_add(gqa.q_proj.raw_bytes.len())
                    .saturating_add(gqa.k_proj.raw_bytes.len())
                    .saturating_add(gqa.v_proj.raw_bytes.len())
                    .saturating_add(gqa.o_proj.raw_bytes.len())
                    .saturating_add(mat_opt(gqa.gate_proj.as_ref()))
                    .saturating_add(f32_opt(gqa.q_norm.as_deref()))
                    .saturating_add(f32_opt(gqa.k_norm.as_deref()));
            }
        }

        let moe = &layer.moe;
        resident = resident
            .saturating_add(moe.router.raw_bytes.len())
            .saturating_add(moe.gate_exps.resident_bytes())
            .saturating_add(moe.up_exps.resident_bytes())
            .saturating_add(moe.down_exps.resident_bytes())
            .saturating_add(mat_opt(moe.shared_gate.as_ref()))
            .saturating_add(mat_opt(moe.shared_up.as_ref()))
            .saturating_add(mat_opt(moe.shared_down.as_ref()))
            .saturating_add(f32_opt(moe.shared_gate_inp.as_deref()));
        streamed = streamed
            .saturating_add(moe.gate_exps.streamed_bytes())
            .saturating_add(moe.up_exps.streamed_bytes())
            .saturating_add(moe.down_exps.streamed_bytes());
    }

    (resident, streamed)
}

impl super::Qwen4ExpGgufEngine {
    /// Returns the deterministic header-derived 64-bit model fingerprint.
    #[must_use]
    pub fn model_fingerprint(&self) -> u64 {
        self.model_fingerprint
    }

    /// Returns the actual resident GPU backend kind when GPU-resident execution is active (`F25`).
    #[must_use]
    pub fn resident_backend_kind(&self) -> Option<tensvode_model_ir::ResidentGpuBackend> {
        self.resident_gpu
            .as_ref()
            .map(|drv| drv.resident_backend_kind())
    }

    /// Returns the actual active compute backend (`FullResidentMetal`, `FullResidentCuda`,
    /// `HybridMetalStreaming`, `CpuQuantStreaming`, or `CpuFullResident`).
    #[must_use]
    pub fn effective_backend(&self) -> crate::qwen4_expert_pool::ExecutionBackendKind {
        match self.resident_backend_kind() {
            Some(tensvode_model_ir::ResidentGpuBackend::Metal) => {
                return crate::qwen4_expert_pool::ExecutionBackendKind::FullResidentMetal;
            }
            Some(tensvode_model_ir::ResidentGpuBackend::Cuda { .. }) => {
                return crate::qwen4_expert_pool::ExecutionBackendKind::FullResidentCuda;
            }
            None => {}
        }
        if let Ok(guard) = self.expert_scheduler.lock() {
            if let Some(sched) = guard.as_ref() {
                if let Some(b) = sched.metrics().active_backend {
                    return b;
                }
                return crate::qwen4_expert_pool::ExecutionBackendKind::CpuQuantStreaming;
            }
        }
        match self.memory_mode {
            Qwen4MemoryMode::FullResident => {
                crate::qwen4_expert_pool::ExecutionBackendKind::CpuFullResident
            }
            Qwen4MemoryMode::StreamingExperts32Gb => {
                crate::qwen4_expert_pool::ExecutionBackendKind::CpuQuantStreaming
            }
        }
    }

    /// Returns a snapshot of streaming expert telemetry counters (`logical_reads`, `physical_reads`,
    /// cache hits/misses, prefetch hits/waste, temp allocs, and reclaim stats).
    #[must_use]
    pub fn streaming_metrics(&self) -> crate::qwen4_expert_pool::ExpertStreamingMetrics {
        self.expert_scheduler
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|s| s.metrics().clone()))
            .unwrap_or_default()
    }

    /// Reconfigures the streaming `ExpertPool` capacity and Lookahead Expert Scheduling mode.
    pub fn configure_expert_pool(
        &self,
        max_slots: usize,
        max_bytes: usize,
        lookahead_mode: LookaheadMode,
    ) -> CoreResult<()> {
        if self.memory_mode != Qwen4MemoryMode::StreamingExperts32Gb {
            return Ok(());
        }
        let scratch = build_streaming_scratch(&self.layers);
        let sched = ExpertScheduler::new_pooled(
            self.model_fingerprint,
            max_slots,
            max_bytes,
            lookahead_mode,
            scratch,
        )?;
        let mut guard = self
            .expert_scheduler
            .lock()
            .map_err(|_| CoreError::IoError("expert_scheduler mutex poisoned".to_string()))?;
        *guard = Some(sched);
        Ok(())
    }

    /// Updates the Lookahead Expert Scheduling mode (`Off` | `ShadowObserve` | `ActiveOneLayer`).
    pub fn set_lookahead_mode(&self, mode: LookaheadMode) {
        if let Ok(mut guard) = self.expert_scheduler.lock() {
            if let Some(sched) = guard.as_mut() {
                sched.set_lookahead_mode(mode);
            }
        }
    }

    /// Applies OS memory pressure (`onTrimMemory` / iOS warning) directly to the streaming pool.
    #[must_use]
    pub fn notify_memory_pressure(
        &self,
        target_free_bytes: usize,
    ) -> crate::qwen4_expert_pool::ReclaimOutcome {
        if let Ok(mut guard) = self.expert_scheduler.lock() {
            if let Some(sched) = guard.as_mut() {
                return sched.notify_memory_pressure(target_free_bytes);
            }
        }
        crate::qwen4_expert_pool::ReclaimOutcome::FailedInsufficientFreeable
    }

    /// Returns whether the internal streaming scheduler is attached (`false` for `FullResident`).
    #[must_use]
    pub fn has_streaming_scheduler(&self) -> bool {
        self.expert_scheduler
            .lock()
            .ok()
            .is_some_and(|g| g.is_some())
    }

    /// Returns `true` when the resident Metal GPU driver is active and ready for multi-slot
    /// shared-weight concurrent decode (`generate_concurrent_batch_greedy`).
    #[must_use]
    pub fn is_metal_multislot_ready(&self) -> bool {
        self.is_resident_gpu_active()
    }

    /// Computes a deterministic L2-normalized mean-pooled token embedding vector directly from
    /// `token_embd.weight` (zero weight expansion, works in both Resident and Streaming modes).
    pub fn embed_text(&self, text: &str) -> CoreResult<(Vec<f32>, usize)> {
        let encoded = self.tokenizer.encode_bytes(text.as_bytes(), Some(text))?;
        let token_ids = encoded.tokens;
        let dim = self.token_embd.row_elems;
        if dim == 0 {
            return Err(CoreError::InvalidLayout(
                "token_embd row_elems must be non-zero for embeddings",
            ));
        }
        if token_ids.is_empty() {
            return Ok((vec![0.0_f32; dim], 0));
        }
        let mut pooled = vec![0.0_f32; dim];
        for &tok in &token_ids {
            let row = self.token_embd.lookup_row(&self.reader, tok.0)?;
            for (dst, &val) in pooled.iter_mut().zip(row.iter()) {
                *dst += val;
            }
        }
        let inv_n = 1.0_f32 / (token_ids.len() as f32);
        let mut norm_sq = 0.0_f64;
        for v in &mut pooled {
            *v *= inv_n;
            norm_sq += f64::from(*v) * f64::from(*v);
        }
        if norm_sq > 1e-12 {
            let inv_norm = (1.0_f64 / norm_sq.sqrt()) as f32;
            for v in &mut pooled {
                *v *= inv_norm;
            }
        }
        Ok((pooled, token_ids.len()))
    }
}
