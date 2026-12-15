//! Qwen4 real-backbone strict preflight (`A1.10`), pre-selection logical expert masking,
//! physical rewrite vs logical mask parity verification, and strict MTP execution receipts (`A2.08`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_loader_gguf::moe_rewrite::MoeRewritePlan;
use tensvode_loader_gguf::{GgufValue, ShardedGgufReader};
use tensvode_model_ir::DEFAULT_CONTEXT_BASELINE_1M;

use crate::qwen4_gguf::{
    Qwen4ExpGgufEngine, Qwen4MemoryMode, argmax_logits, derive_hc_stream_count,
};
use crate::qwen4_mtp::{MtpExecutionReceipt, Qwen4MtpKind, Qwen4NativeMtpPredictor};

/// Pre-selection logical expert mask (`A1.10`) applied BEFORE softmax/top-k/renorm
/// so logical masked execution matches physically rewritten GGUFs bit-for-bit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertLayerMask {
    pub per_layer_allowed_source_ids: BTreeMap<usize, Vec<usize>>,
    pub tie_break_source_id_asc: bool,
}

impl ExpertLayerMask {
    /// Builds a validated logical mask from per-layer surviving original source expert IDs.
    pub fn new(per_layer_allowed_source_ids: BTreeMap<usize, Vec<usize>>) -> CoreResult<Self> {
        for ids in per_layer_allowed_source_ids.values() {
            if ids.is_empty() {
                return Err(CoreError::Config(
                    "ExpertLayerMask layer retain list must be non-empty",
                ));
            }
            let uniq: BTreeSet<usize> = ids.iter().copied().collect();
            if uniq.len() != ids.len() {
                return Err(CoreError::Config(
                    "ExpertLayerMask layer retain list contains duplicate source expert IDs",
                ));
            }
        }
        Ok(Self {
            per_layer_allowed_source_ids,
            tie_break_source_id_asc: true,
        })
    }

    /// Derives an [`ExpertLayerMask`] directly from a physical [`MoeRewritePlan`].
    pub fn from_rewrite_plan(plan: &MoeRewritePlan) -> CoreResult<Self> {
        let mut map = BTreeMap::new();
        for (&layer, spec) in &plan.layer_specs {
            if spec.new_to_old.len() != plan.target_expert_count {
                return Err(CoreError::Config(
                    "MoeRewritePlan layer_spec length mismatch with target_expert_count",
                ));
            }
            map.insert(layer, spec.new_to_old.clone());
        }
        Self::new(map)
    }

    /// Returns the allowed original source expert IDs for `layer`, if masked.
    #[must_use]
    pub fn allowed_for_layer(&self, layer: usize) -> Option<&[usize]> {
        self.per_layer_allowed_source_ids
            .get(&layer)
            .map(Vec::as_slice)
    }

    /// Maps a dense child expert index (`0..target_expert_count`) back to its original
    /// parent source expert ID for `layer`.
    #[must_use]
    pub fn map_child_id_to_source(&self, layer: usize, child_id: usize) -> Option<usize> {
        self.per_layer_allowed_source_ids
            .get(&layer)
            .and_then(|ids| ids.get(child_id).copied())
    }
}

/// Structural component breakdown separating trunk, shared, HC, PLE, GDN, GQA, and MTP (`A1.10`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4ComponentBreakdown {
    pub trunk_layers: usize,
    pub shared_expert_layers: usize,
    pub hc_streams: usize,
    pub hc_present: bool,
    pub ple_layers: usize,
    pub gdn_layers: usize,
    pub gqa_layers: usize,
    pub moe_only_layers: usize,
    pub mtp_kind: Qwen4MtpKind,
    pub mtp_layer_idx: Option<usize>,
}

/// Authoritative fail-closed preflight report for a Qwen4 GGUF backbone (`A1.10`, `A2.08`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4StrictPreflightReport {
    pub architecture: String,
    pub block_count: usize,
    pub nextn_predict_layers: usize,
    pub main_layers: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub declared_context_len: Option<usize>,
    pub runtime_context_budget: usize,
    pub ggml_expert_types: BTreeMap<usize, u32>,
    pub components: Qwen4ComponentBreakdown,
}

/// Parity verification summary comparing a logically masked parent against a physically
/// rewritten child GGUF across all layers, tokens, and optional MTP layer (`A1.10`, `A2.08`).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ParityReport {
    pub checked_tokens: usize,
    pub checked_layers: usize,
    pub max_router_weight_abs_diff: f32,
    pub max_layer_output_abs_diff: f32,
    pub max_logits_abs_diff: f32,
    pub mtp_verified: bool,
    pub max_mtp_logits_abs_diff: f32,
    pub mtp_draft_expert_source_ids: Vec<u32>,
}

fn read_meta_usize_strict(metadata: &BTreeMap<String, GgufValue>, key: &str) -> Option<usize> {
    match metadata.get(key)? {
        GgufValue::U8(v) => Some(usize::from(*v)),
        GgufValue::U16(v) => Some(usize::from(*v)),
        GgufValue::U32(v) => Some(*v as usize),
        GgufValue::I32(v) if *v >= 0 => Some(*v as usize),
        GgufValue::U64(v) => usize::try_from(*v).ok(),
        GgufValue::I64(v) if *v >= 0 => usize::try_from(*v).ok(),
        _ => None,
    }
}

/// Resolves a GGUF artifact path for multi-shard opening: if `path` is an individual shard
/// file following the `*-NNNNN-of-MMMMM.gguf` split naming convention, returns its parent
/// directory so [`ShardedGgufReader::open`] loads every shard in the split set.
#[must_use]
pub(crate) fn resolve_sharded_gguf_path(path: &Path) -> std::path::PathBuf {
    if path.is_file() {
        let is_split_file = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("-of-") && n.to_ascii_lowercase().ends_with(".gguf"));
        if is_split_file {
            if let Some(parent) = path.parent() {
                if parent.is_dir() {
                    return parent.to_path_buf();
                }
            }
        }
    }
    path.to_path_buf()
}

/// Fail-closed preflight inspection for real and synthetic `qwen4exp` GGUF artifacts (`A1.10`, `A2.08`).
///
/// Enforces:
/// - Explicit `general.architecture == "qwen4exp"`, `block_count`, `nextn` in `{0, 1}`, `M = block_count - nextn > 0`.
/// - Explicit positive `expert_count` and `expert_used_count` (`1 <= k <= E`, never silently defaulting).
/// - Explicit `embedding_length`, real embedded tokenizer matching `token_embd.weight` vocab (no byte fallback),
///   and `output_norm.weight`.
/// - Per-layer complete 4-piece routed MoE (`ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`)
///   and complete 4-piece shared expert (`ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`,
///   `ffn_gate_inp_shexp` with length == `hidden_dim`).
/// - Real derived `hc_streams` from metadata/tensors (never hardcoded `4`).
/// - Strict MTP verification via [`Qwen4NativeMtpPredictor::try_from_reader_strict`] whenever `nextn > 0`.
/// - Strict PLE audit across metadata and tensors (`TV-13`).
pub fn preflight_qwen4_gguf_strict(path: &Path) -> CoreResult<Qwen4StrictPreflightReport> {
    let open_path = resolve_sharded_gguf_path(path);
    let reader = ShardedGgufReader::open(&open_path)?;
    let meta = reader.metadata();
    if let Some(expected_splits) = read_meta_usize_strict(meta, "split.count") {
        if expected_splits > 1 && reader.shard_count() != expected_splits {
            return Err(CoreError::ArtifactCorrupted(
                "strict Qwen4 GGUF shard count mismatch with split.count metadata",
            ));
        }
    }

    let architecture = match meta.get("general.architecture") {
        Some(GgufValue::Str(s)) if s == "qwen4exp" => s.clone(),
        _ => {
            return Err(CoreError::Unsupported(
                "strict Qwen4 preflight requires general.architecture == qwen4exp",
            ));
        }
    };

    let block_count = read_meta_usize_strict(meta, "qwen4exp.block_count").ok_or(
        CoreError::ArtifactCorrupted("strict Qwen4 GGUF missing qwen4exp.block_count"),
    )?;
    if block_count == 0 {
        return Err(CoreError::ArtifactCorrupted(
            "strict Qwen4 GGUF qwen4exp.block_count must be > 0",
        ));
    }

    let nextn_predict_layers =
        read_meta_usize_strict(meta, "qwen4exp.nextn_predict_layers").unwrap_or(0);
    if nextn_predict_layers > 1 {
        return Err(CoreError::Unsupported(
            "strict Qwen4 preflight supports nextn_predict_layers in {0, 1}",
        ));
    }
    let main_layers = block_count
        .checked_sub(nextn_predict_layers)
        .filter(|&m| m > 0)
        .ok_or(CoreError::ArtifactCorrupted(
            "strict Qwen4 GGUF main layer count M = block_count - nextn must be > 0",
        ))?;

    let expert_count = read_meta_usize_strict(meta, "qwen4exp.expert_count").ok_or(
        CoreError::ArtifactCorrupted("strict Qwen4 GGUF missing qwen4exp.expert_count"),
    )?;
    let expert_used_count = read_meta_usize_strict(meta, "qwen4exp.expert_used_count").ok_or(
        CoreError::ArtifactCorrupted("strict Qwen4 GGUF missing qwen4exp.expert_used_count"),
    )?;
    if expert_count == 0 || expert_used_count == 0 || expert_used_count > expert_count {
        return Err(CoreError::InvalidLayout(
            "strict Qwen4 GGUF requires 1 <= expert_used_count <= expert_count",
        ));
    }

    let hidden_dim = read_meta_usize_strict(meta, "qwen4exp.embedding_length").ok_or(
        CoreError::ArtifactCorrupted("strict Qwen4 GGUF missing qwen4exp.embedding_length"),
    )?;
    if hidden_dim == 0 {
        return Err(CoreError::InvalidLayout(
            "strict Qwen4 GGUF embedding_length must be > 0",
        ));
    }

    let declared_context_len = read_meta_usize_strict(meta, "qwen4exp.context_length");

    // Require real embedded tokenizer (never silently falling back to byte-level tokenizer).
    let embedded_tok = reader.extract_embedded_tokenizer().map_err(|_| {
        CoreError::ArtifactCorrupted(
            "strict Qwen4 GGUF missing valid embedded tokenizer.ggml.tokens",
        )
    })?;
    let tok_vocab = embedded_tok.vocab_size();
    if tok_vocab == 0 {
        return Err(CoreError::ArtifactCorrupted(
            "strict Qwen4 GGUF embedded tokenizer has zero vocabulary",
        ));
    }

    let emb_loc = reader
        .tensor_info("token_embd.weight")
        .ok_or(CoreError::ArtifactCorrupted(
            "strict Qwen4 GGUF missing token_embd.weight",
        ))?;
    if emb_loc.dims.len() != 2 || emb_loc.dims[0] != hidden_dim {
        return Err(CoreError::InvalidLayout(
            "strict Qwen4 token_embd.weight shape mismatch with hidden_dim",
        ));
    }
    let vocab_size = emb_loc.dims[1];
    if vocab_size != tok_vocab {
        return Err(CoreError::InvalidLayout(
            "strict Qwen4 token_embd.weight vocab mismatch with embedded tokenizer",
        ));
    }

    let hc_streams = derive_hc_stream_count(&reader, hidden_dim);
    if let Some(out_norm_loc) = reader.tensor_info("output_norm.weight") {
        if out_norm_loc.dims != [hidden_dim] {
            return Err(CoreError::InvalidLayout(
                "strict Qwen4 output_norm.weight length mismatch with hidden_dim",
            ));
        }
    } else if let Some(out_hc_norm_loc) = reader.tensor_info("output_hc_norm.weight") {
        let expected_hc_dim = hidden_dim.saturating_mul(hc_streams.max(1));
        if out_hc_norm_loc.dims.len() != 1
            || out_hc_norm_loc.dims[0] == 0
            || out_hc_norm_loc.dims[0] % hidden_dim != 0
            || out_hc_norm_loc.dims[0] != expected_hc_dim
        {
            return Err(CoreError::InvalidLayout(
                "strict Qwen4 output_hc_norm.weight length mismatch with hidden_dim * hc_streams",
            ));
        }
    } else {
        return Err(CoreError::ArtifactCorrupted(
            "strict Qwen4 GGUF missing output_norm.weight or output_hc_norm.weight",
        ));
    }

    let mut hc_present = reader.tensor_info("output_hc.weight").is_some()
        || reader.tensor_info("output_hc_norm.weight").is_some();
    // Joint metadata + tensor-name strict PLE audit (`TV-13`).
    let ple_audit = crate::qwen4_math::audit_qwen4_ple(
        &reader,
        main_layers,
        hidden_dim,
        hc_streams,
        vocab_size,
    );
    if let Some(first_issue) = ple_audit.issues.first() {
        return Err(first_issue.to_core_error());
    }
    let ple_layers = ple_audit.ple_layers.len();
    let mut gdn_layers = 0_usize;
    let mut gqa_layers = 0_usize;
    let mut moe_only_layers = 0_usize;
    let mut shared_expert_layers = 0_usize;
    let mut ggml_expert_types = BTreeMap::new();

    for l in 0..main_layers {
        let p = format!("blk.{l}");
        if reader
            .tensor_info(&format!("{p}.hc_attn_norm.weight"))
            .is_some()
            || reader
                .tensor_info(&format!("{p}.attn_hc_in.weight"))
                .is_some()
        {
            hc_present = true;
        }

        // Mixer classification & partial-tensor rejection.
        let has_ssm_out = reader.tensor_info(&format!("{p}.ssm_out.weight")).is_some();
        let has_qkv = reader
            .tensor_info(&format!("{p}.attn_qkv.weight"))
            .is_some()
            || reader
                .tensor_info(&format!("{p}.attn_qkv_gate.weight"))
                .is_some();
        let has_q = reader.tensor_info(&format!("{p}.attn_q.weight")).is_some();
        let has_k = reader.tensor_info(&format!("{p}.attn_k.weight")).is_some();
        let has_v = reader.tensor_info(&format!("{p}.attn_v.weight")).is_some();
        let has_o = reader
            .tensor_info(&format!("{p}.attn_output.weight"))
            .is_some();
        if has_ssm_out || has_qkv {
            if !(has_ssm_out && has_qkv) {
                return Err(CoreError::ArtifactCorrupted(
                    "strict Qwen4 GatedDeltaNet layer missing ssm_out or attn_qkv",
                ));
            }
            gdn_layers += 1;
        } else if has_q || has_k || has_v || has_o {
            if !(has_q && has_k && has_v && has_o) {
                return Err(CoreError::ArtifactCorrupted(
                    "strict Qwen4 PartialRopeGqa layer has incomplete Q/K/V/O attention tensors",
                ));
            }
            gqa_layers += 1;
        } else {
            moe_only_layers += 1;
        }

        // Routed MoE 4-piece validation.
        let router = reader
            .tensor_info(&format!("{p}.ffn_gate_inp.weight"))
            .ok_or(CoreError::ArtifactCorrupted(
                "strict Qwen4 layer missing ffn_gate_inp.weight",
            ))?;
        if router.dims != [hidden_dim, expert_count] {
            return Err(CoreError::InvalidLayout(
                "strict Qwen4 ffn_gate_inp.weight shape mismatch with [H, E]",
            ));
        }

        let gate_exps = reader
            .tensor_info(&format!("{p}.ffn_gate_exps.weight"))
            .ok_or(CoreError::ArtifactCorrupted(
                "strict Qwen4 layer missing ffn_gate_exps.weight",
            ))?;
        let up_exps = reader
            .tensor_info(&format!("{p}.ffn_up_exps.weight"))
            .ok_or(CoreError::ArtifactCorrupted(
                "strict Qwen4 layer missing ffn_up_exps.weight",
            ))?;
        let down_exps = reader
            .tensor_info(&format!("{p}.ffn_down_exps.weight"))
            .ok_or(CoreError::ArtifactCorrupted(
                "strict Qwen4 layer missing ffn_down_exps.weight",
            ))?;
        if gate_exps.dims.len() != 3
            || up_exps.dims.len() != 3
            || down_exps.dims.len() != 3
            || gate_exps.dims[0] != hidden_dim
            || up_exps.dims[0] != hidden_dim
            || gate_exps.dims[1] != up_exps.dims[1]
            || down_exps.dims[0] != gate_exps.dims[1]
            || down_exps.dims[1] != hidden_dim
            || gate_exps.dims[2] != expert_count
            || up_exps.dims[2] != expert_count
            || down_exps.dims[2] != expert_count
        {
            return Err(CoreError::InvalidLayout(
                "strict Qwen4 3D routed expert slab dimensions mismatch",
            ));
        }
        ggml_expert_types.insert(l, gate_exps.ggml_type);

        // Shared expert 4-piece strict validation (NEVER silently skip or degrade to gate=1!).
        let sh_gate = reader
            .tensor_info(&format!("{p}.ffn_gate_shexp.weight"))
            .ok_or(CoreError::ArtifactCorrupted(
                "strict Qwen4 layer missing ffn_gate_shexp.weight",
            ))?;
        let sh_up = reader
            .tensor_info(&format!("{p}.ffn_up_shexp.weight"))
            .ok_or(CoreError::ArtifactCorrupted(
                "strict Qwen4 layer missing ffn_up_shexp.weight",
            ))?;
        let sh_down = reader
            .tensor_info(&format!("{p}.ffn_down_shexp.weight"))
            .ok_or(CoreError::ArtifactCorrupted(
                "strict Qwen4 layer missing ffn_down_shexp.weight",
            ))?;
        let sh_inp = reader
            .tensor_info(&format!("{p}.ffn_gate_inp_shexp.weight"))
            .ok_or(CoreError::ArtifactCorrupted(
                "strict Qwen4 layer missing ffn_gate_inp_shexp.weight",
            ))?;
        if sh_gate.dims.len() != 2
            || sh_up.dims.len() != 2
            || sh_down.dims.len() != 2
            || sh_gate.dims[0] != hidden_dim
            || sh_up.dims[0] != hidden_dim
            || sh_gate.dims[1] != sh_up.dims[1]
            || sh_down.dims[0] != sh_gate.dims[1]
            || sh_down.dims[1] != hidden_dim
            || sh_inp.dims != [hidden_dim]
        {
            return Err(CoreError::InvalidLayout(
                "strict Qwen4 shared expert tensor dimensions mismatch",
            ));
        }
        shared_expert_layers += 1;
    }

    let (mtp_kind, mtp_layer_idx) = if nextn_predict_layers > 0 {
        let mtp = Qwen4NativeMtpPredictor::try_from_reader_strict(
            &reader,
            main_layers,
            hidden_dim,
            expert_count,
            expert_used_count,
        )?;
        (mtp.mtp_kind(), Some(main_layers))
    } else {
        (Qwen4MtpKind::Absent, None)
    };

    Ok(Qwen4StrictPreflightReport {
        architecture,
        block_count,
        nextn_predict_layers,
        main_layers,
        expert_count,
        expert_used_count,
        hidden_dim,
        vocab_size,
        declared_context_len,
        runtime_context_budget: DEFAULT_CONTEXT_BASELINE_1M,
        ggml_expert_types,
        components: Qwen4ComponentBreakdown {
            trunk_layers: main_layers,
            shared_expert_layers,
            hc_streams,
            hc_present,
            ple_layers,
            gdn_layers,
            gqa_layers,
            moe_only_layers,
            mtp_kind,
            mtp_layer_idx,
        },
    })
}

/// Runs strict MTP speculative decoding with real sparse expert hit accounting and exact
/// snapshot/rollback replay verification on rejection (`A2.08`).
///
/// Fails closed if `engine.mtp_predictor()` is absent (never silently falls back to target-only!).
pub fn run_qwen4_mtp_verified_generation(
    engine: &Qwen4ExpGgufEngine,
    prompt_tokens: &[TokenId],
    max_new_tokens: usize,
    mtp_source_map: Option<&[usize]>,
) -> CoreResult<(Vec<TokenId>, MtpExecutionReceipt)> {
    let mtp = engine.mtp_predictor().ok_or(CoreError::Unsupported(
        "run_qwen4_mtp_verified_generation requires an active loaded MTP predictor",
    ))?;
    if prompt_tokens.is_empty() {
        return Err(CoreError::Config("prompt_tokens must be non-empty"));
    }
    let max_tokens = max_new_tokens.max(1);
    let mtp_allowed_ids = engine
        .expert_mask()
        .and_then(|m| m.allowed_for_layer(mtp.mtp_layer_idx()));

    let mut receipt = MtpExecutionReceipt {
        mtp_loaded: true,
        mtp_kind: mtp.mtp_kind(),
        drafted_tokens: 0,
        expert_hits_by_source_id: BTreeMap::new(),
        accepted_tokens: 0,
        rejected_tokens: 0,
        rollback_replays: 0,
    };

    let mut layer_states = engine.init_layer_states_pub();
    let mut pos = 0_usize;
    let mut last_logits = Vec::new();
    let mut last_hidden = Vec::new();
    for &tok in prompt_tokens {
        let (logits, hidden) = engine.forward_token_with_hidden(tok, pos, &mut layer_states)?;
        pos += 1;
        last_logits = logits;
        last_hidden = hidden;
    }

    let mut generated = Vec::with_capacity(max_tokens);
    let first_tok = argmax_logits(&last_logits);
    generated.push(first_tok);
    let mut cur_tok = first_tok;
    let mut cur_hidden = last_hidden;

    while generated.len() < max_tokens {
        let tok_emb = engine.lookup_token_embedding(cur_tok)?;
        let (head_in, _h_nextn, expert_hits) = mtp.forward_hidden_with_expert_trace(
            &tok_emb,
            &cur_hidden,
            engine.rms_eps(),
            mtp_allowed_ids,
        )?;
        for (eid, _w) in expert_hits {
            let source_id = mtp_source_map
                .and_then(|m| m.get(eid as usize).copied())
                .map_or(eid, |s| s as u32);
            *receipt
                .expert_hits_by_source_id
                .entry(source_id)
                .or_insert(0) += 1;
        }
        let draft_logits = engine.compute_logits_pub(&head_in)?;
        let draft_tok = argmax_logits(&draft_logits);
        receipt.drafted_tokens += 1;

        // Snapshot target state before speculative verify so rejected drafts trigger an
        // explicit rollback & clean replay.
        let pre_verify_states = layer_states.clone();
        let pre_verify_pos = pos;

        let (logits_1, hidden_1) =
            engine.forward_token_with_hidden(cur_tok, pos, &mut layer_states)?;
        pos += 1;
        let target_1 = argmax_logits(&logits_1);

        if target_1 == draft_tok {
            receipt.accepted_tokens += 1;
            generated.push(draft_tok);
            if generated.len() >= max_tokens {
                break;
            }
            let _ = hidden_1;
            // Run bonus step from accepted draft token.
            let (logits_bonus, hidden_bonus) =
                engine.forward_token_with_hidden(draft_tok, pos, &mut layer_states)?;
            pos += 1;
            let bonus_tok = argmax_logits(&logits_bonus);
            generated.push(bonus_tok);
            cur_tok = bonus_tok;
            cur_hidden = hidden_bonus;
        } else {
            // Rejected: roll back speculative state and replay target token cleanly.
            receipt.rejected_tokens += 1;
            layer_states = pre_verify_states;
            pos = pre_verify_pos;
            let (replay_logits, replay_hidden) =
                engine.forward_token_with_hidden(cur_tok, pos, &mut layer_states)?;
            pos += 1;
            receipt.rollback_replays += 1;
            let replay_tok = argmax_logits(&replay_logits);
            if replay_tok != target_1 {
                return Err(CoreError::ArtifactCorrupted(
                    "MTP rollback replay diverged from pre-rollback target token",
                ));
            }
            generated.push(replay_tok);
            cur_tok = replay_tok;
            cur_hidden = replay_hidden;
        }
    }

    Ok((generated, receipt))
}

/// Validates that both logical and physical layer traces are non-empty and match
/// `expected_layer_count > 0` (`TV-18`: prevents 0-layer empty traces on non-empty models
/// from silently passing parity comparison).
pub fn validate_qwen4_trace_counts(
    expected_layer_count: usize,
    logical_trace_len: usize,
    physical_trace_len: usize,
) -> CoreResult<()> {
    if expected_layer_count == 0 {
        return Err(CoreError::InvalidLayout(
            "Qwen4 trace comparison requires expected_layer_count > 0",
        ));
    }
    if logical_trace_len != expected_layer_count || physical_trace_len != expected_layer_count {
        return Err(CoreError::InvalidLayout(
            "Qwen4 logical vs physical layer trace count mismatch or empty 0-layer trace on non-empty model",
        ));
    }
    Ok(())
}

/// Verifies exact layer-by-layer routing ID (mapped back to parent source IDs), routing weights,
/// layer outputs, final logits, and optional MTP draft parity between a logically masked parent
/// GGUF and a physically rewritten child GGUF (`A1.10`, `A2.08`, `TV-18`).
pub fn verify_logical_vs_physical_qwen4_parity(
    parent_path: &Path,
    child_path: &Path,
    plan: &MoeRewritePlan,
    probe_tokens: &[TokenId],
) -> CoreResult<Qwen4ParityReport> {
    if probe_tokens.is_empty() {
        return Err(CoreError::Config("probe_tokens must be non-empty"));
    }
    let mask = ExpertLayerMask::from_rewrite_plan(plan)?;
    // Open with strict CPU layer retention so layer-by-layer traces are ALWAYS executed across
    // all main layers even on Metal/CUDA hosts (`TV-18`).
    let mut parent =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(parent_path, Qwen4MemoryMode::FullResident)?;
    parent.set_expert_mask(Some(mask.clone()));
    let child =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(child_path, Qwen4MemoryMode::FullResident)?;

    let expected_layer_count = parent.main_layer_count();
    if expected_layer_count == 0 || child.main_layer_count() != expected_layer_count {
        return Err(CoreError::InvalidLayout(
            "parent vs child expected main_layer_count mismatch or zero layers",
        ));
    }

    let mut parent_states = parent.init_layer_states_pub();
    let mut child_states = child.init_layer_states_pub();

    let mut max_w_diff = 0.0_f32;
    let mut max_layer_diff = 0.0_f32;
    let mut max_logits_diff = 0.0_f32;
    let mut checked_layers = 0_usize;
    let mut last_parent_hidden = Vec::new();
    let mut last_child_hidden = Vec::new();

    for (pos, &tok) in probe_tokens.iter().enumerate() {
        let (p_logits, p_hidden, p_traces) =
            parent.forward_token_with_layer_traces(tok, pos, &mut parent_states)?;
        let (c_logits, c_hidden, c_traces) =
            child.forward_token_with_layer_traces(tok, pos, &mut child_states)?;
        validate_qwen4_trace_counts(expected_layer_count, p_traces.len(), c_traces.len())?;
        if p_logits.len() != c_logits.len() {
            return Err(CoreError::InvalidLayout(
                "parent vs child logit count mismatch",
            ));
        }
        checked_layers = p_traces.len();

        for (pt, ct) in p_traces.iter().zip(c_traces.iter()) {
            let mapped_child_ids: Vec<u32> = ct
                .selected_expert_ids
                .iter()
                .map(|&cid| {
                    mask.map_child_id_to_source(pt.layer_idx, cid as usize)
                        .map(|s| s as u32)
                        .ok_or(CoreError::InvalidLayout(
                            "child expert ID out of rewrite plan bounds",
                        ))
                })
                .collect::<CoreResult<Vec<_>>>()?;
            if pt.selected_expert_ids != mapped_child_ids {
                return Err(CoreError::ArtifactCorrupted(
                    "logical masked parent routing IDs diverged from physically rewritten child",
                ));
            }
            for (&pw, &cw) in pt
                .selected_expert_weights
                .iter()
                .zip(ct.selected_expert_weights.iter())
            {
                max_w_diff = max_w_diff.max((pw - cw).abs());
            }
            for (&po, &co) in pt.layer_output.iter().zip(ct.layer_output.iter()) {
                max_layer_diff = max_layer_diff.max((po - co).abs());
            }
        }
        for (&pl, &cl) in p_logits.iter().zip(c_logits.iter()) {
            max_logits_diff = max_logits_diff.max((pl - cl).abs());
        }
        last_parent_hidden = p_hidden;
        last_child_hidden = c_hidden;
    }

    if max_w_diff > 1e-4 || max_layer_diff > 1e-3 || max_logits_diff > 1e-3 {
        return Err(CoreError::ArtifactCorrupted(
            "logical masked parent vs physical child numerical parity exceeded tolerance",
        ));
    }

    let mut mtp_verified = false;
    let mut max_mtp_logits_diff = 0.0_f32;
    let mut mtp_draft_expert_source_ids = Vec::new();
    if let (Some(p_mtp), Some(c_mtp)) = (parent.mtp_predictor(), child.mtp_predictor()) {
        let probe_tok = *probe_tokens
            .last()
            .ok_or(CoreError::Config("empty probe_tokens"))?;
        let p_emb = parent.lookup_token_embedding(probe_tok)?;
        let c_emb = child.lookup_token_embedding(probe_tok)?;
        let mtp_idx = p_mtp.mtp_layer_idx();
        let mtp_mask = mask.allowed_for_layer(mtp_idx);
        let (p_head, _, p_hits) = p_mtp.forward_hidden_with_expert_trace(
            &p_emb,
            &last_parent_hidden,
            parent.rms_eps(),
            mtp_mask,
        )?;
        let (c_head, _, c_hits) = c_mtp.forward_hidden_with_expert_trace(
            &c_emb,
            &last_child_hidden,
            child.rms_eps(),
            None,
        )?;
        let p_ids: Vec<u32> = p_hits.iter().map(|&(id, _)| id).collect();
        let c_ids_mapped: Vec<u32> = c_hits
            .iter()
            .map(|&(cid, _)| {
                mask.map_child_id_to_source(mtp_idx, cid as usize)
                    .map_or(cid, |s| s as u32)
            })
            .collect();
        if p_ids != c_ids_mapped {
            return Err(CoreError::ArtifactCorrupted(
                "logical masked parent MTP routing IDs diverged from physically rewritten child MTP",
            ));
        }
        let p_ml = parent.compute_logits_pub(&p_head)?;
        let c_ml = child.compute_logits_pub(&c_head)?;
        for (&a, &b) in p_ml.iter().zip(c_ml.iter()) {
            max_mtp_logits_diff = max_mtp_logits_diff.max((a - b).abs());
        }
        if max_mtp_logits_diff > 1e-3 {
            return Err(CoreError::ArtifactCorrupted(
                "logical masked parent MTP logits diverged from physically rewritten child MTP",
            ));
        }
        mtp_verified = true;
        mtp_draft_expert_source_ids = p_ids;
    }

    Ok(Qwen4ParityReport {
        checked_tokens: probe_tokens.len(),
        checked_layers,
        max_router_weight_abs_diff: max_w_diff,
        max_layer_output_abs_diff: max_layer_diff,
        max_logits_abs_diff: max_logits_diff,
        mtp_verified,
        max_mtp_logits_abs_diff: max_mtp_logits_diff,
        mtp_draft_expert_source_ids,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
#[path = "qwen4_surgery_tests.rs"]
mod tests;
