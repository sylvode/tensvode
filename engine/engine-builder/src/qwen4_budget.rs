//! Memory residency policy, on-demand streaming MoE expert slab helpers, and footprint
//! accounting for `Qwen4ExpGgufEngine` on 32 GB Apple Silicon unified-memory systems.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{ShardedGgufReader, ggml_tensor_byte_len};

use super::{
    QuantizedGgmlMatrix, QuantizedGgmlMoeSlab, Qwen4LayerWeights, Qwen4MixerWeights,
    StreamingEmbeddingSpec, moe_top_k_matvec,
};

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

/// Executes sparse Top-K MoE weighted GEMV by streaming only the active `expert_ids`
/// directly from disk via `ShardedGgufReader::read_tensor_subrange`.
pub fn moe_top_k_matvec_streaming(
    reader: &ShardedGgufReader,
    slab: &StreamingMoeSlabRef,
    x: &[f32],
    expert_ids: &[u32],
    expert_weights: &[f32],
) -> CoreResult<Vec<f32>> {
    if x.len() != slab.in_dim {
        return Err(CoreError::InvalidLayout(
            "moe_top_k_matvec_streaming input vector length mismatch",
        ));
    }
    if expert_ids.len() != expert_weights.len() {
        return Err(CoreError::InvalidLayout(
            "moe_top_k_matvec_streaming expert_ids and expert_weights length mismatch",
        ));
    }
    if expert_ids.is_empty() {
        return Ok(vec![0.0_f32; slab.out_dim]);
    }
    for &eid in expert_ids {
        if (eid as usize) >= slab.num_experts {
            return Err(CoreError::InvalidLayout(
                "moe_top_k_matvec_streaming expert ID out of bounds",
            ));
        }
    }

    let expert_bytes_len = usize::try_from(slab.expert_stride_bytes)
        .map_err(|_| CoreError::InvalidLayout("streaming MoE expert stride exceeds usize"))?;
    let packed_cap =
        expert_bytes_len
            .checked_mul(expert_ids.len())
            .ok_or(CoreError::InvalidLayout(
                "streaming MoE active expert buffer overflow",
            ))?;
    let mut packed_raw = Vec::with_capacity(packed_cap);
    for &eid in expert_ids {
        let byte_offset =
            (eid as u64)
                .checked_mul(slab.expert_stride_bytes)
                .ok_or(CoreError::InvalidLayout(
                    "streaming MoE expert byte offset overflow",
                ))?;
        let slice =
            reader.read_tensor_subrange(&slab.tensor_name, byte_offset, expert_bytes_len)?;
        packed_raw.extend_from_slice(&slice);
    }

    let local_ids: Vec<u32> = (0..expert_ids.len() as u32).collect();
    let active_slab = QuantizedGgmlMoeSlab {
        in_dim: slab.in_dim,
        out_dim: slab.out_dim,
        num_experts: expert_ids.len(),
        ggml_type: slab.ggml_type,
        raw_bytes: packed_raw,
    };
    moe_top_k_matvec(&active_slab, x, &local_ids, expert_weights)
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
