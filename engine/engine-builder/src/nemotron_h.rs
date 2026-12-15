//! Nemotron-H / Comet Latent MoE adapter (`A2.09`):
//! - Faithful nested `llm_config` parser keeping MoE `n_group` strictly distinct from Mamba2 `n_groups`.
//! - Exact Latent MoE forward pass: FP32 router on full hidden `H` -> `sigmoid` -> biased top-k
//!   (with group scoring when `n_group > 1`) -> unbiased normalized `× routed_scaling_factor` weights ->
//!   `fc1_latent_proj (H->L)` -> ungated `up -> ReLU^2 -> down` in latent space -> `fc2_latent_proj (L->H)` ->
//!   independent shared branch (`H -> shared_I -> H`).
//! - Pre-selection masking + physical subset extraction with exact source-ID parity.
//! - Fail-closed rejection of generic SwiGLU substitution and metadata-only execution.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::DEFAULT_CONTEXT_BASELINE_1M;

use crate::artifact_binder::{ArtifactReadiness, inspect_artifact_strict};

/// Permitted vs forbidden FFN/MoE kernel kinds for Nemotron-H latent MoE layers (`A2.09`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemotronHLayerOpKind {
    LatentMoeRelu2,
    GenericSwiGlu,
    GenericMoeSwiGlu,
}

/// Strictly rejects executing generic SwiGLU kernels on Nemotron-H latent MoE layers.
pub fn validate_nemotron_h_layer_op(op: NemotronHLayerOpKind) -> CoreResult<()> {
    match op {
        NemotronHLayerOpKind::LatentMoeRelu2 => Ok(()),
        NemotronHLayerOpKind::GenericSwiGlu | NemotronHLayerOpKind::GenericMoeSwiGlu => {
            Err(CoreError::Unsupported(
                "generic SwiGLU execution is strictly forbidden on Nemotron-H ReLU^2 latent MoE layers",
            ))
        }
    }
}

/// Faithfully parsed Nemotron-H / Comet configuration (supporting nested `llm_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct NemotronHConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub moe_latent_size: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    /// MoE router group count (`n_group`), strictly distinct from Mamba2 `n_groups`!
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub hybrid_override_pattern: String,
    /// Mamba2 SSM head group count (`n_groups` / `mamba_n_groups`), kept separate from MoE `n_group`.
    pub mamba_n_groups: Option<usize>,
    pub mtp_layers: usize,
    pub declared_context_len: Option<usize>,
    pub runtime_context_budget: usize,
    pub has_vision_config: bool,
    pub has_mamba_layers: bool,
}

impl NemotronHConfig {
    /// Parses a Nemotron-H / Comet `config.json` string, resolving nested `llm_config`
    /// (or `text_config`) accurately without colliding `n_group` with Mamba2 `n_groups`.
    pub fn from_json_str(raw: &str) -> CoreResult<Self> {
        let root = parse_json(raw)?;
        let root_obj = root.as_object().ok_or(CoreError::Config(
            "Nemotron-H config root must be a JSON object",
        ))?;
        let has_vision_config = root_obj.contains_key("vision_config");
        let llm = root_obj
            .get("llm_config")
            .and_then(JsonValue::as_object)
            .or_else(|| root_obj.get("text_config").and_then(JsonValue::as_object))
            .unwrap_or(root_obj);

        let model_type = llm
            .get("model_type")
            .and_then(JsonValue::as_str)
            .or_else(|| root_obj.get("model_type").and_then(JsonValue::as_str))
            .unwrap_or("nemotron_h")
            .to_string();

        let req_usize = |obj: &BTreeMap<String, JsonValue>, key: &str| -> CoreResult<usize> {
            obj.get(key)
                .and_then(JsonValue::as_usize)
                .filter(|&v| v > 0)
                .ok_or(CoreError::Config(
                    "missing or invalid required positive integer in Nemotron-H llm_config",
                ))
        };

        let hidden_size = req_usize(llm, "hidden_size")?;
        let vocab_size = req_usize(llm, "vocab_size")?;
        let num_hidden_layers = req_usize(llm, "num_hidden_layers")?;
        let moe_latent_size = llm
            .get("moe_latent_size")
            .and_then(JsonValue::as_usize)
            .filter(|&v| v > 0)
            .ok_or(CoreError::Config(
                "missing or zero moe_latent_size in Nemotron-H llm_config",
            ))?;
        let moe_intermediate_size = req_usize(llm, "moe_intermediate_size")?;
        let moe_shared_expert_intermediate_size =
            req_usize(llm, "moe_shared_expert_intermediate_size")?;
        let n_routed_experts = req_usize(llm, "n_routed_experts")?;
        let num_experts_per_tok = req_usize(llm, "num_experts_per_tok")?;
        if num_experts_per_tok > n_routed_experts {
            return Err(CoreError::Config(
                "num_experts_per_tok exceeds n_routed_experts in Nemotron-H llm_config",
            ));
        }

        // MoE routing group count (`n_group`) is STRICTLY distinct from Mamba2 `n_groups`!
        let n_group = match llm.get("n_group").and_then(JsonValue::as_usize) {
            Some(0) => {
                return Err(CoreError::Config("invalid Nemotron-H MoE n_group == 0"));
            }
            Some(v) => v,
            None => 1,
        };
        let topk_group = match llm.get("topk_group").and_then(JsonValue::as_usize) {
            Some(0) => {
                return Err(CoreError::Config("invalid Nemotron-H MoE topk_group == 0"));
            }
            Some(v) => v,
            None => 1,
        };
        #[allow(clippy::manual_is_multiple_of)]
        if n_group == 0 || topk_group > n_group || n_routed_experts % n_group != 0 {
            return Err(CoreError::Config(
                "invalid Nemotron-H MoE n_group / topk_group configuration",
            ));
        }

        let mamba_n_groups = llm
            .get("n_groups")
            .or_else(|| llm.get("mamba_n_groups"))
            .and_then(JsonValue::as_usize);

        let routed_scaling_factor = llm
            .get("routed_scaling_factor")
            .and_then(JsonValue::as_f64)
            .map_or(5.0_f32, |v| v as f32);
        if !routed_scaling_factor.is_finite() || routed_scaling_factor <= 0.0 {
            return Err(CoreError::Config(
                "routed_scaling_factor must be finite and positive",
            ));
        }

        let hybrid_override_pattern = llm
            .get("hybrid_override_pattern")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();

        let mtp_layers = llm
            .get("mtp_num_hidden_layers")
            .or_else(|| llm.get("num_nextn_predict_layers"))
            .or_else(|| llm.get("mtp_layers"))
            .or_else(|| llm.get("nextn_predict_layers"))
            .and_then(|v| {
                v.as_usize()
                    .or_else(|| v.as_array().map(<[JsonValue]>::len))
            })
            .unwrap_or(0);

        let declared_context_len = llm
            .get("max_position_embeddings")
            .and_then(JsonValue::as_usize)
            .or_else(|| {
                root_obj
                    .get("max_position_embeddings")
                    .and_then(JsonValue::as_usize)
            });

        let has_mamba_layers = hybrid_override_pattern.contains('M') || mamba_n_groups.is_some();

        Ok(Self {
            model_type,
            hidden_size,
            vocab_size,
            num_hidden_layers,
            moe_latent_size,
            moe_intermediate_size,
            moe_shared_expert_intermediate_size,
            n_routed_experts,
            num_experts_per_tok,
            n_group,
            topk_group,
            routed_scaling_factor,
            hybrid_override_pattern,
            mamba_n_groups,
            mtp_layers,
            declared_context_len,
            runtime_context_budget: DEFAULT_CONTEXT_BASELINE_1M,
            has_vision_config,
            has_mamba_layers,
        })
    }

    /// Loads `config.json` from a Nemotron-H / Comet model directory.
    pub fn from_dir(dir: &Path) -> CoreResult<Self> {
        let cfg_path = dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            CoreError::IoError(format!(
                "failed reading Nemotron-H config {}: {e}",
                cfg_path.display()
            ))
        })?;
        Self::from_json_str(&raw)
    }
}

/// Truthful readiness & component degradation report for a Nemotron-H / Comet artifact (`A2.09`).
#[derive(Clone, Debug, PartialEq)]
pub struct NemotronHReadinessReport {
    pub config: NemotronHConfig,
    pub readiness: ArtifactReadiness,
    pub degraded_components: Vec<String>,
    pub unsupported_components: Vec<String>,
}

impl NemotronHReadinessReport {
    /// Fails closed unless tensors are bound and no required execution component is missing/unsupported.
    pub fn require_executable(&self) -> CoreResult<()> {
        match self.readiness {
            ArtifactReadiness::MetadataOnly => Err(CoreError::Unsupported(
                "Nemotron-H / Comet config-only artifact is MetadataOnly and cannot be marked Executable",
            )),
            ArtifactReadiness::TensorsBound => Err(CoreError::Unsupported(
                "Nemotron-H / Comet artifact has unbound or degraded components and is not Executable",
            )),
            ArtifactReadiness::Executable | ArtifactReadiness::Validated => {
                if !self.unsupported_components.is_empty() || !self.degraded_components.is_empty() {
                    return Err(CoreError::Unsupported(
                        "Nemotron-H / Comet artifact has degraded or unsupported components",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Inspects a Nemotron-H / Comet artifact directory strictly:
/// - Config-only directory returns `ArtifactReadiness::MetadataOnly` (NEVER `Executable`!).
/// - When tensor shards exist, audits Mamba2, Vision, and MTP weight presence and records any
///   missing component explicitly in `degraded_components` / `unsupported_components`.
pub fn inspect_nemotron_h_artifact(dir: &Path) -> CoreResult<NemotronHReadinessReport> {
    let config = NemotronHConfig::from_dir(dir)?;
    let inspect = inspect_artifact_strict(dir)?;

    let mut degraded = Vec::new();
    let mut unsupported = Vec::new();

    if inspect.readiness == ArtifactReadiness::MetadataOnly {
        degraded.push("weights:metadata_only_no_shards".to_string());
        if config.has_mamba_layers {
            unsupported.push("mamba2:weights_absent".to_string());
        }
        if config.has_vision_config {
            unsupported.push("vision:weights_absent".to_string());
        }
        if config.mtp_layers > 0 {
            unsupported.push("mtp:weights_absent".to_string());
        }
        return Ok(NemotronHReadinessReport {
            config,
            readiness: ArtifactReadiness::MetadataOnly,
            degraded_components: degraded,
            unsupported_components: unsupported,
        });
    }

    let names: BTreeSet<&str> = inspect.tensors.iter().map(|t| t.name.as_str()).collect();
    if config.has_mamba_layers
        && !names
            .iter()
            .any(|n| n.contains("A_log") || n.contains("mamba") || n.contains("ssm"))
    {
        degraded.push("mamba2:missing_weights".to_string());
    }
    if config.has_vision_config
        && !names
            .iter()
            .any(|n| n.contains("vision") || n.contains("visual"))
    {
        degraded.push("vision:missing_weights".to_string());
    }
    if config.mtp_layers > 0
        && !names
            .iter()
            .any(|n| n.contains("mtp") || n.contains("nextn"))
    {
        degraded.push("mtp:missing_weights".to_string());
    }

    let readiness = if degraded.is_empty() && unsupported.is_empty() {
        inspect.readiness
    } else {
        ArtifactReadiness::TensorsBound
    };

    Ok(NemotronHReadinessReport {
        config,
        readiness,
        degraded_components: degraded,
        unsupported_components: unsupported,
    })
}

/// Output of a single token step through [`NemotronHLatentMoeLayer`].
#[derive(Clone, Debug, PartialEq)]
pub struct NemotronHLayerOutput {
    /// Selected expert original source IDs (ordered by selection rank, ascending source ID tie-break).
    pub selected_source_ids: Vec<usize>,
    /// Unbiased normalized `× routed_scaling_factor` weights corresponding to `selected_source_ids`.
    pub selected_weights: Vec<f32>,
    /// Full `[hidden_size]` routed + shared output.
    pub output: Vec<f32>,
    /// Full `[hidden_size]` routed-only component.
    pub routed_output: Vec<f32>,
    /// Full `[hidden_size]` shared-only component.
    pub shared_output: Vec<f32>,
}

/// Ungated ReLU^2 expert weights operating in latent space (`L -> I -> L`).
#[derive(Clone, Debug, PartialEq)]
pub struct NemotronHLatentExpert {
    /// Row-major `[I, L]` up projection.
    pub up_proj: Vec<f32>,
    /// Row-major `[L, I]` down projection.
    pub down_proj: Vec<f32>,
}

/// Real Nemotron-H / Comet Latent MoE layer (`A2.09`).
#[derive(Clone, Debug, PartialEq)]
pub struct NemotronHLatentMoeLayer {
    pub hidden_size: usize,
    pub latent_size: usize,
    pub expert_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub top_k: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    /// Original parent source expert ID for each local expert slot `0..experts.len()`.
    pub source_expert_ids: Vec<usize>,
    /// Original router group ID (`0..n_group`) for each local expert slot so subset extraction
    /// preserves exact group-routing semantics.
    pub expert_group_ids: Vec<usize>,
    /// FP32 router weight matrix `[E, H]` (row-major).
    pub router_weight: Vec<f32>,
    /// FP32 no-aux-loss routing bias `[E]` used ONLY for top-k selection, NEVER for output weighting!
    pub e_score_correction_bias: Vec<f32>,
    /// Latent down-projection `[L, H]` (row-major).
    pub fc1_latent_proj: Vec<f32>,
    /// Latent up-projection `[H, L]` (row-major).
    pub fc2_latent_proj: Vec<f32>,
    /// Routed ungated ReLU^2 experts in latent space (`len == E`).
    pub experts: Vec<NemotronHLatentExpert>,
    /// Shared expert up projection `[shared_I, H]` (row-major) operating on full hidden `H`.
    pub shared_up_proj: Vec<f32>,
    /// Shared expert down projection `[H, shared_I]` (row-major).
    pub shared_down_proj: Vec<f32>,
}

impl NemotronHLatentMoeLayer {
    /// Validates all tensor shapes and routing hyperparameters fail-closed.
    pub fn validate(&self) -> CoreResult<()> {
        let e = self.experts.len();
        if self.hidden_size == 0
            || self.latent_size == 0
            || self.expert_intermediate_size == 0
            || self.shared_intermediate_size == 0
            || e == 0
            || self.top_k == 0
            || self.top_k > e
            || self.n_group == 0
            || self.topk_group == 0
            || self.topk_group > self.n_group
            || !self.routed_scaling_factor.is_finite()
            || self.routed_scaling_factor <= 0.0
        {
            return Err(CoreError::InvalidLayout(
                "invalid NemotronHLatentMoeLayer hyperparameters",
            ));
        }
        if self.source_expert_ids.len() != e || self.expert_group_ids.len() != e {
            return Err(CoreError::InvalidLayout(
                "source_expert_ids / expert_group_ids length mismatch with experts",
            ));
        }
        let uniq_ids: BTreeSet<usize> = self.source_expert_ids.iter().copied().collect();
        if uniq_ids.len() != e {
            return Err(CoreError::InvalidLayout(
                "duplicate source_expert_ids in NemotronHLatentMoeLayer",
            ));
        }
        if self.router_weight.len() != e * self.hidden_size
            || self.e_score_correction_bias.len() != e
            || self.fc1_latent_proj.len() != self.latent_size * self.hidden_size
            || self.fc2_latent_proj.len() != self.hidden_size * self.latent_size
            || self.shared_up_proj.len() != self.shared_intermediate_size * self.hidden_size
            || self.shared_down_proj.len() != self.hidden_size * self.shared_intermediate_size
        {
            return Err(CoreError::InvalidLayout(
                "NemotronHLatentMoeLayer projection tensor shape mismatch",
            ));
        }
        for exp in &self.experts {
            if exp.up_proj.len() != self.expert_intermediate_size * self.latent_size
                || exp.down_proj.len() != self.latent_size * self.expert_intermediate_size
            {
                return Err(CoreError::InvalidLayout(
                    "NemotronHLatentExpert latent projection shape mismatch",
                ));
            }
        }
        Ok(())
    }

    /// Executes the exact Nemotron-H Latent MoE forward pass with optional pre-selection
    /// logical masking over original `source_expert_ids`.
    pub fn forward_with_mask(
        &self,
        x: &[f32],
        op: NemotronHLayerOpKind,
        allowed_source_ids: Option<&[usize]>,
    ) -> CoreResult<NemotronHLayerOutput> {
        validate_nemotron_h_layer_op(op)?;
        self.validate()?;
        if x.len() != self.hidden_size {
            return Err(CoreError::InvalidLayout(
                "Nemotron-H input hidden vector length mismatch",
            ));
        }

        let allowed_set: Option<BTreeSet<usize>> =
            allowed_source_ids.map(|ids| ids.iter().copied().collect());

        // 1) FP32 router gate on full hidden H -> sigmoid(gate_logits), masking eliminated experts BEFORE selection.
        let mut eligible: Vec<(usize, usize, usize, f32, f32)> = Vec::new();
        for local_idx in 0..self.experts.len() {
            let source_id = self.source_expert_ids[local_idx];
            if let Some(ref set) = allowed_set {
                if !set.contains(&source_id) {
                    continue;
                }
            }
            let row = &self.router_weight
                [local_idx * self.hidden_size..(local_idx + 1) * self.hidden_size];
            let logit = dot_f32(row, x);
            let raw_prob = sigmoid_f32(logit);
            // 2) Add e_score_correction_bias ONLY for top-k selection!
            let sel_score = raw_prob + self.e_score_correction_bias[local_idx];
            let group_id = self.expert_group_ids[local_idx];
            eligible.push((local_idx, source_id, group_id, raw_prob, sel_score));
        }
        if eligible.len() < self.top_k {
            return Err(CoreError::InvalidLayout(
                "fewer eligible Nemotron-H experts than top_k after masking",
            ));
        }

        // Group scoring when n_group > 1: score each group by top-2 sum of biased selection scores.
        let candidates: Vec<(usize, usize, f32, f32)> = if self.n_group > 1 {
            let mut by_group: BTreeMap<usize, Vec<(usize, usize, f32, f32)>> = BTreeMap::new();
            for (local_idx, source_id, group_id, raw_prob, sel_score) in eligible {
                by_group
                    .entry(group_id)
                    .or_default()
                    .push((local_idx, source_id, raw_prob, sel_score));
            }
            let mut group_scores: Vec<(usize, f32)> = Vec::with_capacity(by_group.len());
            for (&g, members) in &by_group {
                let mut scores: Vec<f32> = members.iter().map(|m| m.3).collect();
                scores.sort_by(|a, b| b.total_cmp(a));
                let g_score = scores.iter().take(2).copied().sum::<f32>();
                group_scores.push((g, g_score));
            }
            group_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let chosen_groups: BTreeSet<usize> = group_scores
                .into_iter()
                .take(self.topk_group)
                .map(|(g, _)| g)
                .collect();
            let mut pool = Vec::new();
            for g in chosen_groups {
                if let Some(members) = by_group.remove(&g) {
                    pool.extend(members);
                }
            }
            if pool.len() < self.top_k {
                return Err(CoreError::InvalidLayout(
                    "fewer eligible Nemotron-H experts in selected topk_group than top_k",
                ));
            }
            pool
        } else {
            eligible
                .into_iter()
                .map(|(local_idx, source_id, _, raw_prob, sel_score)| {
                    (local_idx, source_id, raw_prob, sel_score)
                })
                .collect()
        };

        // Pick top-k by biased selection score, breaking ties by ascending original source ID!
        let mut ranked = candidates;
        ranked.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(self.top_k);

        // 3) Gather UNBIASED sigmoid weights, normalize by their sum, multiply by routed_scaling_factor.
        let sum_unbiased: f32 = ranked.iter().map(|r| r.2).sum();
        let mut selected_source_ids = Vec::with_capacity(self.top_k);
        let mut selected_weights = Vec::with_capacity(self.top_k);
        for &(_, source_id, raw_prob, _) in &ranked {
            let w = if sum_unbiased > 0.0 {
                (raw_prob / sum_unbiased) * self.routed_scaling_factor
            } else {
                0.0
            };
            selected_source_ids.push(source_id);
            selected_weights.push(w);
        }

        // 4) Down-project full hidden H -> L (fc1_latent_proj), run ungated up -> ReLU^2 -> down
        //    in latent space L -> I -> L, accumulate weighted sum, up-project L -> H (fc2_latent_proj).
        let z_latent = matvec_f32(&self.fc1_latent_proj, self.latent_size, self.hidden_size, x);
        let mut latent_acc = vec![0.0_f32; self.latent_size];
        for (&(local_idx, _, _, _), &w) in ranked.iter().zip(selected_weights.iter()) {
            let exp = &self.experts[local_idx];
            let mut up = matvec_f32(
                &exp.up_proj,
                self.expert_intermediate_size,
                self.latent_size,
                &z_latent,
            );
            for v in &mut up {
                *v = relu_sq_f32(*v);
            }
            let down = matvec_f32(
                &exp.down_proj,
                self.latent_size,
                self.expert_intermediate_size,
                &up,
            );
            for (dst, &val) in latent_acc.iter_mut().zip(down.iter()) {
                *dst = w.mul_add(val, *dst);
            }
        }
        let routed_output = matvec_f32(
            &self.fc2_latent_proj,
            self.hidden_size,
            self.latent_size,
            &latent_acc,
        );

        // 5) Independent shared expert branch on full hidden H -> shared_I -> H (ungated ReLU^2).
        let mut sh_up = matvec_f32(
            &self.shared_up_proj,
            self.shared_intermediate_size,
            self.hidden_size,
            x,
        );
        for v in &mut sh_up {
            *v = relu_sq_f32(*v);
        }
        let shared_output = matvec_f32(
            &self.shared_down_proj,
            self.hidden_size,
            self.shared_intermediate_size,
            &sh_up,
        );

        let output: Vec<f32> = routed_output
            .iter()
            .zip(shared_output.iter())
            .map(|(&r, &s)| r + s)
            .collect();

        Ok(NemotronHLayerOutput {
            selected_source_ids,
            selected_weights,
            output,
            routed_output,
            shared_output,
        })
    }

    /// Physically extracts a child [`NemotronHLatentMoeLayer`] keeping only `retain_source_ids`
    /// while preserving original `source_expert_ids` and `expert_group_ids` for bit-exact parity.
    pub fn extract_physical_subset(&self, retain_source_ids: &[usize]) -> CoreResult<Self> {
        self.validate()?;
        if retain_source_ids.len() < self.top_k {
            return Err(CoreError::Config(
                "retain_source_ids must contain at least top_k experts",
            ));
        }
        let uniq: BTreeSet<usize> = retain_source_ids.iter().copied().collect();
        if uniq.len() != retain_source_ids.len() {
            return Err(CoreError::Config(
                "retain_source_ids contains duplicate source IDs",
            ));
        }
        let mut source_to_local = BTreeMap::new();
        for (local_idx, &sid) in self.source_expert_ids.iter().enumerate() {
            source_to_local.insert(sid, local_idx);
        }

        let new_e = retain_source_ids.len();
        let mut router_weight = Vec::with_capacity(new_e * self.hidden_size);
        let mut e_score_correction_bias = Vec::with_capacity(new_e);
        let mut experts = Vec::with_capacity(new_e);
        let mut source_expert_ids = Vec::with_capacity(new_e);
        let mut expert_group_ids = Vec::with_capacity(new_e);

        for &sid in retain_source_ids {
            let &local_idx = source_to_local.get(&sid).ok_or(CoreError::Config(
                "retain_source_ids references unknown source expert ID",
            ))?;
            let row = &self.router_weight
                [local_idx * self.hidden_size..(local_idx + 1) * self.hidden_size];
            router_weight.extend_from_slice(row);
            e_score_correction_bias.push(self.e_score_correction_bias[local_idx]);
            experts.push(self.experts[local_idx].clone());
            source_expert_ids.push(sid);
            expert_group_ids.push(self.expert_group_ids[local_idx]);
        }

        let child = Self {
            hidden_size: self.hidden_size,
            latent_size: self.latent_size,
            expert_intermediate_size: self.expert_intermediate_size,
            shared_intermediate_size: self.shared_intermediate_size,
            top_k: self.top_k,
            n_group: self.n_group,
            topk_group: self.topk_group,
            routed_scaling_factor: self.routed_scaling_factor,
            source_expert_ids,
            expert_group_ids,
            router_weight,
            e_score_correction_bias,
            fc1_latent_proj: self.fc1_latent_proj.clone(),
            fc2_latent_proj: self.fc2_latent_proj.clone(),
            experts,
            shared_up_proj: self.shared_up_proj.clone(),
            shared_down_proj: self.shared_down_proj.clone(),
        };
        child.validate()?;
        Ok(child)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn relu_sq_f32(x: f32) -> f32 {
    let r = x.max(0.0_f32);
    r * r
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = x.mul_add(y, acc);
    }
    acc
}

fn matvec_f32(mat: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &mat[r * cols..(r + 1) * cols];
        *dst = dot_f32(row, x);
    }
    out
}

// ---------------------------------------------------------------------------
// Minimal strict recursive-descent JSON parser for exact nested llm_config parsing
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum JsonValue {
    Null,
    Bool,
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => Some(*n as usize),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> CoreResult<JsonValue> {
        if depth > 64 {
            return Err(CoreError::Config("JSON nesting depth exceeded"));
        }
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(CoreError::Config("invalid JSON token in Nemotron-H config")),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], val: JsonValue) -> CoreResult<JsonValue> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(CoreError::Config("invalid JSON literal"))
        }
    }

    fn parse_string(&mut self) -> CoreResult<String> {
        if self.peek() != Some(b'"') {
            return Err(CoreError::Config("expected JSON string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(CoreError::Config("unterminated JSON escape"));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(CoreError::Config("truncated unicode escape"));
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| CoreError::Config("invalid unicode escape"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| CoreError::Config("invalid hex unicode escape"))?;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                            self.pos += 4;
                        }
                        _ => out.push(esc as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err(CoreError::Config("unterminated JSON string"))
    }

    fn parse_number(&mut self) -> CoreResult<JsonValue> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| CoreError::Config("invalid utf8 JSON number"))?;
        let n = s
            .parse::<f64>()
            .map_err(|_| CoreError::Config("invalid JSON number"))?;
        Ok(JsonValue::Number(n))
    }

    fn parse_array(&mut self, depth: usize) -> CoreResult<JsonValue> {
        self.pos += 1; // '['
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(out));
        }
        loop {
            out.push(self.parse_value(depth)?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(out));
                }
                _ => return Err(CoreError::Config("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> CoreResult<JsonValue> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(CoreError::Config("expected ':' in JSON object"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(CoreError::Config("expected ',' or '}' in JSON object")),
            }
        }
    }
}

fn parse_json(src: &str) -> CoreResult<JsonValue> {
    let mut p = JsonParser::new(src);
    let val = p.parse_value(0)?;
    if p.peek().is_some() {
        return Err(CoreError::Config("trailing bytes after JSON object"));
    }
    Ok(val)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
#[path = "nemotron_h_tests.rs"]
mod tests;
