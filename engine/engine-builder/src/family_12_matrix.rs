//! 12-family model adapter matrix (`F01..F12`, `Q44`, `Q65`) and canonical tensor pattern
//! specifications for [`crate::family_auto_adapter`].
//!
//! Strictly separates `DeepSeekV41Flash` (`F12`) from `DeepSeekV3` (`F11`) and guarantees
//! unknown `deepseek_v4*` variants classify as `SupportedModelFamily::Unknown` (`MetadataOnly`)
//! rather than silently falling back to `DeepSeekV3`.

use crate::artifact_binder::ArtifactReadiness;
use crate::family_auto_adapter::{
    AttentionMechanism, ExpertLayoutKind, FAMILY_ADAPTER_BASELINE_CONTEXT_1M, FamilyTensorSpec,
    SupportedModelFamily,
};

/// Canonical 12-group model family classification matrix (`Q44`, `Q65`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FamilyGroup12 {
    /// `F01`: Inkling2 (Looped SWA + ShortConv MoE).
    F01Inkling2,
    /// `F02`: Qwen4Exp (4-stream HC + DeltaNet/GQA + PLE + Shared/Routed MoE).
    F02Qwen4Exp,
    /// `F03`: Gemma4 (Interleaved SWA/FullAttn + PLE Dense).
    F03Gemma4,
    /// `F04`: Qwen3.5 (DeltaNet + FullAttn Hybrid Dense / MoE).
    F04Qwen35,
    /// `F05`: Gemma3 / TranslateGemma (Interleaved Local/Global GQA).
    F05Gemma3TranslateGemma,
    /// `F06`: HunYuanDense / HY-MT1.5 (Dense GQA).
    F06HunYuanDense,
    /// `F07`: Qwen2 / Qwen3 / Qwen3-MoE / Qwen3.8-27B.
    F07Qwen23Moe,
    /// `F08`: Nemotron-H (Mamba2 + GQA + Latent ReLU^2 MoE).
    F08NemotronH,
    /// `F09`: Llama3 / Llama4 / Mistral / Mixtral.
    F09LlamaMistralMixtral,
    /// `F10`: SenseNovaLoop (Looped Transformer Hybrid).
    F10SenseNovaLoop,
    /// `F11`: DeepSeek-V2 / V3 / R1 (MLA + Sparse/Shared MoE).
    F11DeepSeekV3,
    /// `F12`: DeepSeek-V4.1-Flash-1214 (4-stream HC + Sparse Indexer + Engram + 384-exp MoE + DSpark MTP).
    F12DeepSeekV41Flash,
}

impl FamilyGroup12 {
    /// All 12 canonical model family groups in deterministic `F01..=F12` order.
    pub const ALL: [Self; 12] = [
        Self::F01Inkling2,
        Self::F02Qwen4Exp,
        Self::F03Gemma4,
        Self::F04Qwen35,
        Self::F05Gemma3TranslateGemma,
        Self::F06HunYuanDense,
        Self::F07Qwen23Moe,
        Self::F08NemotronH,
        Self::F09LlamaMistralMixtral,
        Self::F10SenseNovaLoop,
        Self::F11DeepSeekV3,
        Self::F12DeepSeekV41Flash,
    ];

    /// Stable `F01..F12` group code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::F01Inkling2 => "F01",
            Self::F02Qwen4Exp => "F02",
            Self::F03Gemma4 => "F03",
            Self::F04Qwen35 => "F04",
            Self::F05Gemma3TranslateGemma => "F05",
            Self::F06HunYuanDense => "F06",
            Self::F07Qwen23Moe => "F07",
            Self::F08NemotronH => "F08",
            Self::F09LlamaMistralMixtral => "F09",
            Self::F10SenseNovaLoop => "F10",
            Self::F11DeepSeekV3 => "F11",
            Self::F12DeepSeekV41Flash => "F12",
        }
    }

    /// Human-readable group title.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F01Inkling2 => "Inkling2",
            Self::F02Qwen4Exp => "Qwen4Exp",
            Self::F03Gemma4 => "Gemma4",
            Self::F04Qwen35 => "Qwen3.5",
            Self::F05Gemma3TranslateGemma => "Gemma3/TranslateGemma",
            Self::F06HunYuanDense => "HunYuanDense",
            Self::F07Qwen23Moe => "Qwen2/3/MoE/3.8-27B",
            Self::F08NemotronH => "NemotronH",
            Self::F09LlamaMistralMixtral => "Llama3/4/Mistral/Mixtral",
            Self::F10SenseNovaLoop => "SenseNovaLoop",
            Self::F11DeepSeekV3 => "DeepSeekV3",
            Self::F12DeepSeekV41Flash => "DeepSeekV41Flash",
        }
    }

    /// Maps a [`SupportedModelFamily`] to its canonical 12-family group (`None` for `Unknown`).
    #[must_use]
    pub const fn from_supported(family: SupportedModelFamily) -> Option<Self> {
        match family {
            SupportedModelFamily::Inkling2 => Some(Self::F01Inkling2),
            SupportedModelFamily::Qwen4Exp => Some(Self::F02Qwen4Exp),
            SupportedModelFamily::Gemma4 => Some(Self::F03Gemma4),
            SupportedModelFamily::Qwen35 => Some(Self::F04Qwen35),
            SupportedModelFamily::Gemma3 => Some(Self::F05Gemma3TranslateGemma),
            SupportedModelFamily::HunYuanDense => Some(Self::F06HunYuanDense),
            SupportedModelFamily::Qwen2 | SupportedModelFamily::Qwen3MoE => {
                Some(Self::F07Qwen23Moe)
            }
            SupportedModelFamily::NemotronH => Some(Self::F08NemotronH),
            SupportedModelFamily::Llama3
            | SupportedModelFamily::Mistral
            | SupportedModelFamily::Mixtral => Some(Self::F09LlamaMistralMixtral),
            SupportedModelFamily::SenseNovaLoop => Some(Self::F10SenseNovaLoop),
            SupportedModelFamily::DeepSeekV3 => Some(Self::F11DeepSeekV3),
            SupportedModelFamily::DeepSeekV41Flash => Some(Self::F12DeepSeekV41Flash),
            SupportedModelFamily::Unknown => None,
        }
    }
}

/// Structured descriptor for one entry in the 12-family adapter matrix (`Q44`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family12MatrixRow {
    pub group: FamilyGroup12,
    pub primary_family: SupportedModelFamily,
    pub max_honest_readiness_without_validation: ArtifactReadiness,
    pub baseline_context_tokens: usize,
}

/// Returns the authoritative 12-group (`F01..=F12`) capability matrix with 1M context baseline.
#[must_use]
pub const fn family_12_matrix() -> [Family12MatrixRow; 12] {
    [
        Family12MatrixRow {
            group: FamilyGroup12::F01Inkling2,
            primary_family: SupportedModelFamily::Inkling2,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F02Qwen4Exp,
            primary_family: SupportedModelFamily::Qwen4Exp,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F03Gemma4,
            primary_family: SupportedModelFamily::Gemma4,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F04Qwen35,
            primary_family: SupportedModelFamily::Qwen35,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F05Gemma3TranslateGemma,
            primary_family: SupportedModelFamily::Gemma3,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F06HunYuanDense,
            primary_family: SupportedModelFamily::HunYuanDense,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F07Qwen23Moe,
            primary_family: SupportedModelFamily::Qwen2,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F08NemotronH,
            primary_family: SupportedModelFamily::NemotronH,
            max_honest_readiness_without_validation: ArtifactReadiness::TensorsBound,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F09LlamaMistralMixtral,
            primary_family: SupportedModelFamily::Llama3,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F10SenseNovaLoop,
            primary_family: SupportedModelFamily::SenseNovaLoop,
            max_honest_readiness_without_validation: ArtifactReadiness::TensorsBound,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F11DeepSeekV3,
            primary_family: SupportedModelFamily::DeepSeekV3,
            max_honest_readiness_without_validation: ArtifactReadiness::TensorsBound,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
        Family12MatrixRow {
            group: FamilyGroup12::F12DeepSeekV41Flash,
            primary_family: SupportedModelFamily::DeepSeekV41Flash,
            max_honest_readiness_without_validation: ArtifactReadiness::Executable,
            baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        },
    ]
}

/// Evaluates honest 4-tier [`ArtifactReadiness`] (`MetadataOnly -> TensorsBound -> Executable -> Validated`)
/// given family classification, tensor-binding completeness, executable family support, and
/// numerical verification proof.
#[must_use]
pub const fn evaluate_honest_readiness(
    family: SupportedModelFamily,
    all_tensors_bound: bool,
    runtime_executable: bool,
    numerically_validated: bool,
) -> ArtifactReadiness {
    if matches!(family, SupportedModelFamily::Unknown) || !all_tensors_bound {
        return ArtifactReadiness::MetadataOnly;
    }
    if !runtime_executable {
        return ArtifactReadiness::TensorsBound;
    }
    if numerically_validated {
        ArtifactReadiness::Validated
    } else {
        ArtifactReadiness::Executable
    }
}

/// Exact DeepSeek-V4.1 tensor signatures distinguishing V4.1-Flash-1214 from V3/R1 and other families.
pub const DS41_TENSOR_SIGNATURES: &[&str] = &[
    "engram.embed.weight",
    "engram.wkv.weight",
    "hc_attn_fn",
    "hc_ffn_fn",
    "mtp.2.markov_head.embed.weight",
    "mtp.2.confidence_head.proj.weight",
];

/// Classifies [`SupportedModelFamily`] across all 12 groups (`F01..=F12`) with strict
/// DeepSeek-V4.1 isolation (`Q44`, `Q65`).
#[must_use]
pub fn detect_family_12(
    arch_hint: &str,
    model_type_hint: &str,
    tensor_names: &[&str],
    expert_count: usize,
) -> SupportedModelFamily {
    let a = arch_hint.trim().to_ascii_lowercase();
    let mt = model_type_hint.trim().to_ascii_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|n| a.contains(n) || mt.contains(n));
    let any_t = |needles: &[&str]| {
        tensor_names
            .iter()
            .any(|t| needles.iter().any(|n| t.contains(n)))
    };

    // F02: Qwen4Exp
    if has(&["qwen4exp", "qwen4_moe", "qwen4_hybrid", "qwen4"]) {
        return SupportedModelFamily::Qwen4Exp;
    }
    // F01: Inkling2
    if has(&["inkling2"]) {
        return SupportedModelFamily::Inkling2;
    }
    // F08: Nemotron-H
    if has(&["nemotron", "comet"]) {
        return SupportedModelFamily::NemotronH;
    }
    // F10: SenseNovaLoop
    if has(&["sensenova", "sense_nova"]) {
        return SupportedModelFamily::SenseNovaLoop;
    }
    // F06: HunYuanDense / HY-MT1.5
    if has(&["hunyuan", "hy_mt", "hy-mt"]) {
        return SupportedModelFamily::HunYuanDense;
    }

    // F12: DeepSeek-V4.1-Flash-1214 MUST be matched BEFORE any broad `deepseek` check,
    // and any unknown `deepseek_v4*` (including "deepseek v4", "deepseek_v42", "deepseek_v410")
    // MUST classify as `Unknown` (NEVER fall back to DeepSeekV3!).
    let norm = |s: &str| -> String {
        s.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    ' '
                }
            })
            .collect::<String>()
    };
    let a_norm = norm(&a);
    let mt_norm = norm(&mt);
    let is_ds41_hint = |s: &str| -> bool {
        let compact: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        if !compact.contains("deepseek") {
            return false;
        }
        // Match exact v41 / v4_1 / v4.1 token NOT followed by another digit (blocks v410, v411, v42!).
        let bytes = compact.as_bytes();
        let needle = b"deepseekv41";
        for i in 0..bytes.len().saturating_sub(needle.len() - 1) {
            if &bytes[i..i + needle.len()] == needle {
                let next_is_digit = bytes.get(i + needle.len()).is_some_and(u8::is_ascii_digit);
                if !next_is_digit {
                    return true;
                }
            }
        }
        false
    };
    let is_any_ds_v4_hint = |s: &str| -> bool {
        let compact: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        compact.contains("deepseekv4")
    };
    if is_ds41_hint(&a_norm) || is_ds41_hint(&mt_norm) || any_t(DS41_TENSOR_SIGNATURES) {
        return SupportedModelFamily::DeepSeekV41Flash;
    }
    if is_any_ds_v4_hint(&a_norm) || is_any_ds_v4_hint(&mt_norm) {
        return SupportedModelFamily::Unknown;
    }
    // F11: DeepSeek-V2 / V3 / R1 (strictly excludes all deepseek v4*)
    if has(&["deepseek"]) {
        return SupportedModelFamily::DeepSeekV3;
    }

    // F09: Mixtral
    if has(&["mixtral"]) {
        return SupportedModelFamily::Mixtral;
    }
    // F04: Qwen3.5 (hybrid DeltaNet + FullAttn, dense or MoE)
    if has(&["qwen3_5", "qwen3.5", "qwen35"]) {
        return SupportedModelFamily::Qwen35;
    }
    // F07: Qwen2/3 MoE
    if has(&[
        "qwen3moe",
        "qwen3_moe",
        "qwen3-moe",
        "qwen2_moe",
        "qwen2moe",
    ]) {
        return SupportedModelFamily::Qwen3MoE;
    }
    // F03: Gemma4 MUST precede broad `gemma`
    if has(&["gemma4"]) {
        return SupportedModelFamily::Gemma4;
    }
    // F05: Gemma3 / Gemma2 / TranslateGemma
    if has(&["translategemma", "gemma3", "gemma2", "gemma"]) {
        return SupportedModelFamily::Gemma3;
    }
    // F09: Mistral / Ministral
    if has(&["mistral", "ministral"]) {
        return SupportedModelFamily::Mistral;
    }
    // F07: Qwen3 / Qwen3.8-27B / Qwen2
    if has(&["qwen3"]) && (expert_count > 0 || any_t(&["experts", "_exps"])) {
        return SupportedModelFamily::Qwen3MoE;
    }
    if has(&["qwen2", "qwen3", "qwen3_8", "qwen3.8"]) {
        return SupportedModelFamily::Qwen2;
    }
    // F09: Llama 3 / Llama 4
    if has(&["llama"]) {
        return if any_t(&["block_sparse_moe"]) {
            SupportedModelFamily::Mixtral
        } else {
            SupportedModelFamily::Llama3
        };
    }

    // Tensor-signature fallback detection when metadata hints are absent.
    if any_t(&["output_hc_norm", "hc_attn_norm"]) {
        return SupportedModelFamily::Qwen4Exp;
    }
    if any_t(&["fc1_latent_proj", "mixer.A_log"]) {
        return SupportedModelFamily::NemotronH;
    }
    if any_t(&["kv_a_proj_with_mqa", "attn_kv_a_mqa"]) {
        return SupportedModelFamily::DeepSeekV3;
    }
    if any_t(&["shortconv_q", "loop_gate"]) {
        return SupportedModelFamily::Inkling2;
    }
    if any_t(&["block_sparse_moe"]) {
        return SupportedModelFamily::Mixtral;
    }
    SupportedModelFamily::Unknown
}

const GGUF_STD_ATTN: &[&str] = &[
    "blk.{l}.attn_q.weight",
    "blk.{l}.attn_k.weight",
    "blk.{l}.attn_v.weight",
    "blk.{l}.attn_output.weight",
];
const GGUF_QKNORM_ATTN: &[&str] = &[
    "blk.{l}.attn_q.weight",
    "blk.{l}.attn_k.weight",
    "blk.{l}.attn_v.weight",
    "blk.{l}.attn_output.weight",
    "blk.{l}.attn_q_norm.weight",
    "blk.{l}.attn_k_norm.weight",
];
const ST_STD_ATTN: &[&str] = &[
    "model.layers.{l}.self_attn.q_proj.weight",
    "model.layers.{l}.self_attn.k_proj.weight",
    "model.layers.{l}.self_attn.v_proj.weight",
    "model.layers.{l}.self_attn.o_proj.weight",
];
const ST_QKNORM_ATTN: &[&str] = &[
    "model.layers.{l}.self_attn.q_proj.weight",
    "model.layers.{l}.self_attn.k_proj.weight",
    "model.layers.{l}.self_attn.v_proj.weight",
    "model.layers.{l}.self_attn.o_proj.weight",
    "model.layers.{l}.self_attn.q_norm.weight",
    "model.layers.{l}.self_attn.k_norm.weight",
];
const GGUF_EXPS: &[&str] = &[
    "blk.{l}.ffn_gate_exps.weight",
    "blk.{l}.ffn_up_exps.weight",
    "blk.{l}.ffn_down_exps.weight",
];
const ST_EXPS: &[&str] = &[
    "model.layers.{l}.mlp.experts.{e}.gate_proj.weight",
    "model.layers.{l}.mlp.experts.{e}.up_proj.weight",
    "model.layers.{l}.mlp.experts.{e}.down_proj.weight",
];

const fn dense_spec(
    family: SupportedModelFamily,
    attention_kind: AttentionMechanism,
    ga: &'static [&'static str],
    sa: &'static [&'static str],
    ctx: usize,
) -> FamilyTensorSpec {
    FamilyTensorSpec {
        family,
        attention_kind,
        expert_layout: ExpertLayoutKind::Dense,
        gguf_embedding: "token_embd.weight",
        safetensors_embedding: "model.embed_tokens.weight",
        gguf_final_norm: "output_norm.weight",
        safetensors_final_norm: "model.norm.weight",
        gguf_attention_patterns: ga,
        safetensors_attention_patterns: sa,
        gguf_router_pattern: None,
        safetensors_router_pattern: None,
        gguf_routed_expert_patterns: &[],
        safetensors_routed_expert_patterns: &[],
        gguf_shared_expert_patterns: &[],
        safetensors_shared_expert_patterns: &[],
        gguf_lm_head: "output.weight",
        safetensors_lm_head: "lm_head.weight",
        supports_expert_surgery: false,
        supports_width_surgery: true,
        supports_1m_rope_yarn: true,
        default_native_context: ctx,
    }
}

#[allow(clippy::too_many_arguments)]
const fn moe_spec(
    family: SupportedModelFamily,
    attn: AttentionMechanism,
    layout: ExpertLayoutKind,
    ga: &'static [&'static str],
    sa: &'static [&'static str],
    st_router: &'static str,
    ge: &'static [&'static str],
    se: &'static [&'static str],
    gsh: &'static [&'static str],
    ssh: &'static [&'static str],
    ctx: usize,
) -> FamilyTensorSpec {
    let mut s = dense_spec(family, attn, ga, sa, ctx);
    s.expert_layout = layout;
    s.gguf_router_pattern = Some("blk.{l}.ffn_gate_inp.weight");
    s.safetensors_router_pattern = Some(st_router);
    s.gguf_routed_expert_patterns = ge;
    s.safetensors_routed_expert_patterns = se;
    s.gguf_shared_expert_patterns = gsh;
    s.safetensors_shared_expert_patterns = ssh;
    s.supports_expert_surgery = true;
    s
}

/// Authoritative canonical tensor pattern specification for every [`SupportedModelFamily`].
#[must_use]
pub const fn spec_for_family(family: SupportedModelFamily) -> FamilyTensorSpec {
    match family {
        SupportedModelFamily::Qwen4Exp => moe_spec(
            family,
            AttentionMechanism::DeltaNetGqaHybrid,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            &[
                "blk.{l}.attn_qkv.weight",
                "blk.{l}.ssm_out.weight",
                "blk.{l}.attn_q.weight",
                "blk.{l}.attn_k.weight",
                "blk.{l}.attn_v.weight",
                "blk.{l}.attn_output.weight",
            ],
            &[
                "model.layers.{l}.linear_attn.in_proj_qkvz.weight",
                "model.layers.{l}.linear_attn.out_proj.weight",
                "model.layers.{l}.self_attn.q_proj.weight",
                "model.layers.{l}.self_attn.k_proj.weight",
                "model.layers.{l}.self_attn.v_proj.weight",
                "model.layers.{l}.self_attn.o_proj.weight",
            ],
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[
                "blk.{l}.ffn_gate_shexp.weight",
                "blk.{l}.ffn_up_shexp.weight",
                "blk.{l}.ffn_down_shexp.weight",
                "blk.{l}.ffn_gate_inp_shexp.weight",
            ],
            &[
                "model.layers.{l}.mlp.shared_expert.gate_proj.weight",
                "model.layers.{l}.mlp.shared_expert.up_proj.weight",
                "model.layers.{l}.mlp.shared_expert.down_proj.weight",
                "model.layers.{l}.mlp.shared_expert_gate.weight",
            ],
            262_144,
        ),
        SupportedModelFamily::Qwen35 => dense_spec(
            family,
            AttentionMechanism::DeltaNetGqaHybrid,
            &[
                "blk.{l}.attn_qkv.weight",
                "blk.{l}.ssm_out.weight",
                "blk.{l}.attn_q.weight",
                "blk.{l}.attn_k.weight",
                "blk.{l}.attn_v.weight",
                "blk.{l}.attn_output.weight",
            ],
            &[
                "model.layers.{l}.linear_attn.in_proj_qkv.weight",
                "model.layers.{l}.linear_attn.out_proj.weight",
                "model.layers.{l}.self_attn.q_proj.weight",
                "model.layers.{l}.self_attn.k_proj.weight",
                "model.layers.{l}.self_attn.v_proj.weight",
                "model.layers.{l}.self_attn.o_proj.weight",
            ],
            262_144,
        ),
        SupportedModelFamily::Qwen3MoE => moe_spec(
            family,
            AttentionMechanism::Gqa,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            GGUF_QKNORM_ATTN,
            ST_QKNORM_ATTN,
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[],
            &[],
            40_960,
        ),
        SupportedModelFamily::Qwen2 => dense_spec(
            family,
            AttentionMechanism::Gqa,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            131_072,
        ),
        SupportedModelFamily::Llama3 => dense_spec(
            family,
            AttentionMechanism::Gqa,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            131_072,
        ),
        SupportedModelFamily::HunYuanDense => dense_spec(
            family,
            AttentionMechanism::Gqa,
            GGUF_QKNORM_ATTN,
            ST_QKNORM_ATTN,
            131_072,
        ),
        SupportedModelFamily::DeepSeekV3 => moe_spec(
            family,
            AttentionMechanism::Mla,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            &[
                "blk.{l}.attn_q_a.weight",
                "blk.{l}.attn_q_b.weight",
                "blk.{l}.attn_kv_a_mqa.weight",
                "blk.{l}.attn_kv_b.weight",
                "blk.{l}.attn_output.weight",
            ],
            &[
                "model.layers.{l}.self_attn.q_a_proj.weight",
                "model.layers.{l}.self_attn.q_b_proj.weight",
                "model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight",
                "model.layers.{l}.self_attn.kv_b_proj.weight",
                "model.layers.{l}.self_attn.o_proj.weight",
            ],
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[
                "blk.{l}.ffn_gate_shexp.weight",
                "blk.{l}.ffn_up_shexp.weight",
                "blk.{l}.ffn_down_shexp.weight",
            ],
            &[
                "model.layers.{l}.mlp.shared_experts.gate_proj.weight",
                "model.layers.{l}.mlp.shared_experts.up_proj.weight",
                "model.layers.{l}.mlp.shared_experts.down_proj.weight",
            ],
            163_840,
        ),
        SupportedModelFamily::DeepSeekV41Flash => moe_spec(
            family,
            AttentionMechanism::Ds41SparseIndexHybrid,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            &[
                "blk.{l}.attn_wq.weight",
                "blk.{l}.attn_wo_a.weight",
                "blk.{l}.attn_wo_b.weight",
            ],
            &[
                "model.layers.{l}.self_attn.wq.weight",
                "model.layers.{l}.self_attn.wo_a.weight",
                "model.layers.{l}.self_attn.wo_b.weight",
                "model.layers.{l}.hc_attn_fn",
                "model.layers.{l}.hc_ffn_fn",
            ],
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[
                "blk.{l}.ffn_gate_shexp.weight",
                "blk.{l}.ffn_up_shexp.weight",
                "blk.{l}.ffn_down_shexp.weight",
            ],
            &[
                "model.layers.{l}.mlp.shared_experts.gate_proj.weight",
                "model.layers.{l}.mlp.shared_experts.up_proj.weight",
                "model.layers.{l}.mlp.shared_experts.down_proj.weight",
            ],
            1_048_576,
        ),
        SupportedModelFamily::Mixtral => moe_spec(
            family,
            AttentionMechanism::SlidingWindowGqa,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            "model.layers.{l}.block_sparse_moe.gate.weight",
            GGUF_EXPS,
            &[
                "model.layers.{l}.block_sparse_moe.experts.{e}.w1.weight",
                "model.layers.{l}.block_sparse_moe.experts.{e}.w3.weight",
                "model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight",
            ],
            &[],
            &[],
            32_768,
        ),
        SupportedModelFamily::Gemma4 => dense_spec(
            family,
            AttentionMechanism::InterleavedLocalGlobalGqa,
            GGUF_QKNORM_ATTN,
            ST_QKNORM_ATTN,
            262_144,
        ),
        SupportedModelFamily::Gemma3 => dense_spec(
            family,
            AttentionMechanism::InterleavedLocalGlobalGqa,
            GGUF_QKNORM_ATTN,
            ST_QKNORM_ATTN,
            131_072,
        ),
        SupportedModelFamily::Mistral => dense_spec(
            family,
            AttentionMechanism::SlidingWindowGqa,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            32_768,
        ),
        SupportedModelFamily::Inkling2 => moe_spec(
            family,
            AttentionMechanism::SwaShortConvLoop,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            &[
                "blk.{l}.attn_q.weight",
                "blk.{l}.attn_k.weight",
                "blk.{l}.attn_v.weight",
                "blk.{l}.attn_output.weight",
                "blk.{l}.shortconv_q.weight",
            ],
            ST_STD_ATTN,
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[
                "blk.{l}.ffn_gate_shexp.weight",
                "blk.{l}.ffn_up_shexp.weight",
                "blk.{l}.ffn_down_shexp.weight",
            ],
            &[],
            131_072,
        ),
        SupportedModelFamily::SenseNovaLoop => dense_spec(
            family,
            AttentionMechanism::LoopedHybrid,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            131_072,
        ),
        SupportedModelFamily::NemotronH => {
            let mut s = moe_spec(
                family,
                AttentionMechanism::Mamba2GqaHybrid,
                ExpertLayoutKind::LatentRelu2PerExpert,
                &[
                    "blk.{l}.ssm_in.weight",
                    "blk.{l}.ssm_out.weight",
                    "blk.{l}.attn_q.weight",
                    "blk.{l}.attn_k.weight",
                    "blk.{l}.attn_v.weight",
                    "blk.{l}.attn_output.weight",
                ],
                &[
                    "backbone.layers.{l}.mixer.in_proj.weight",
                    "backbone.layers.{l}.mixer.A_log",
                    "backbone.layers.{l}.mixer.q_proj.weight",
                    "backbone.layers.{l}.mixer.k_proj.weight",
                    "backbone.layers.{l}.mixer.v_proj.weight",
                    "backbone.layers.{l}.mixer.o_proj.weight",
                ],
                "backbone.layers.{l}.mixer.gate.weight",
                &["blk.{l}.ffn_up_exps.weight", "blk.{l}.ffn_down_exps.weight"],
                &[
                    "backbone.layers.{l}.mixer.fc1_latent_proj.weight",
                    "backbone.layers.{l}.mixer.experts.{e}.up_proj.weight",
                    "backbone.layers.{l}.mixer.experts.{e}.down_proj.weight",
                    "backbone.layers.{l}.mixer.fc2_latent_proj.weight",
                ],
                &[
                    "blk.{l}.ffn_up_shexp.weight",
                    "blk.{l}.ffn_down_shexp.weight",
                ],
                &[
                    "backbone.layers.{l}.mixer.shared_experts.up_proj.weight",
                    "backbone.layers.{l}.mixer.shared_experts.down_proj.weight",
                ],
                1_048_576,
            );
            s.safetensors_embedding = "backbone.embeddings.weight";
            s.safetensors_final_norm = "backbone.norm_f.weight";
            s
        }
        SupportedModelFamily::Unknown => {
            let mut s = dense_spec(family, AttentionMechanism::Unknown, &[], &[], 4096);
            s.expert_layout = ExpertLayoutKind::Unknown;
            s.supports_width_surgery = false;
            s.supports_1m_rope_yarn = false;
            s
        }
    }
}
