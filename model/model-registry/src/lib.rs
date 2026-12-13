//! `tensvode-model-registry` — Deterministic architecture constructor registry covering Tensvode
//! native hybrid models and open-source security/MoE models (`Qwen2.5`, `Qwen4-35B-A3B`,
//! `Llama-3.2`, `ModernBERT`).

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_config::ModelConfig;
use tensvode_model_core::HybridSecurityModel;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredArchCapabilities {
    pub arch_id: &'static str,
    pub supports_causal_generation: bool,
    pub supports_bidirectional_encoder: bool,
    pub has_recurrent_state: bool,
    pub requires_exact_radix_snapshot_boundary: bool,
}

static ARCH_CAPABILITY_TABLE: [RegisteredArchCapabilities; 8] = [
    RegisteredArchCapabilities {
        arch_id: "tv-micro-sec-hybrid",
        supports_causal_generation: true,
        supports_bidirectional_encoder: true,
        has_recurrent_state: true,
        requires_exact_radix_snapshot_boundary: true,
    },
    RegisteredArchCapabilities {
        arch_id: "tv-sec-transformer-pure",
        supports_causal_generation: true,
        supports_bidirectional_encoder: true,
        has_recurrent_state: false,
        requires_exact_radix_snapshot_boundary: false,
    },
    RegisteredArchCapabilities {
        arch_id: "tv-sec-encoder-bi",
        supports_causal_generation: false,
        supports_bidirectional_encoder: true,
        has_recurrent_state: false,
        requires_exact_radix_snapshot_boundary: false,
    },
    RegisteredArchCapabilities {
        arch_id: "qwen2.5-sec-0.5b",
        supports_causal_generation: true,
        supports_bidirectional_encoder: true,
        has_recurrent_state: false,
        requires_exact_radix_snapshot_boundary: false,
    },
    RegisteredArchCapabilities {
        arch_id: "qwen2.5-sec-1.5b",
        supports_causal_generation: true,
        supports_bidirectional_encoder: true,
        has_recurrent_state: false,
        requires_exact_radix_snapshot_boundary: false,
    },
    RegisteredArchCapabilities {
        arch_id: "llama3.2-sec-1b",
        supports_causal_generation: true,
        supports_bidirectional_encoder: true,
        has_recurrent_state: false,
        requires_exact_radix_snapshot_boundary: false,
    },
    RegisteredArchCapabilities {
        arch_id: "modernbert-sec-base",
        supports_causal_generation: false,
        supports_bidirectional_encoder: true,
        has_recurrent_state: false,
        requires_exact_radix_snapshot_boundary: false,
    },
    RegisteredArchCapabilities {
        arch_id: "qwen4-35b-a3b",
        supports_causal_generation: true,
        supports_bidirectional_encoder: false,
        has_recurrent_state: true,
        requires_exact_radix_snapshot_boundary: true,
    },
];

#[must_use]
pub const fn list_registered_architectures() -> &'static [RegisteredArchCapabilities] {
    &ARCH_CAPABILITY_TABLE
}

#[must_use]
pub fn query_architecture_capabilities(
    arch_id: &str,
) -> Option<&'static RegisteredArchCapabilities> {
    ARCH_CAPABILITY_TABLE.iter().find(|c| c.arch_id == arch_id)
}

/// Returns the canonical `ModelConfig` preset for any registered Tensvode or open-source security model ID.
pub fn preset_config_for_architecture(arch_id: &str) -> CoreResult<ModelConfig> {
    match arch_id {
        "tv-micro-sec-hybrid" => Ok(ModelConfig::tier0_micro_sec_hybrid()),
        "tv-sec-transformer-pure" | "tv-sec-encoder-bi" => {
            let mut c = ModelConfig::tier0_micro_sec_hybrid();
            c.arch_id = arch_id.to_string();
            c.num_recurrent_layers = 0;
            Ok(c)
        }
        "qwen2.5-sec-0.5b" => Ok(ModelConfig::qwen2_5_sec_0_5b()),
        "qwen2.5-sec-1.5b" => Ok(ModelConfig::qwen2_5_sec_1_5b()),
        "qwen4-35b-a3b" => Ok(ModelConfig::qwen4_35b_a3b()),
        "llama3.2-sec-1b" => Ok(ModelConfig::llama3_2_sec_1b()),
        "modernbert-sec-base" => Ok(ModelConfig::modernbert_sec_base()),
        _ => Err(CoreError::Unsupported("unregistered model architecture ID")),
    }
}

/// Returns a compact, fast-to-instantiate `ModelConfig` preserving the architectural ratios and
/// layer layout (`num_recurrent_layers == 0` for pure Transformer / encoder families) for unit tests.
pub fn small_test_config_for_family(family: &str) -> CoreResult<ModelConfig> {
    match family {
        "tv-micro-sec-hybrid" | "hybrid" => Ok(ModelConfig::tier0_micro_sec_hybrid()),
        "tv-sec-transformer-pure" | "transformer" => {
            let mut c = ModelConfig::tier0_micro_sec_hybrid();
            c.arch_id = "tv-sec-transformer-pure".to_string();
            c.vocab_size = 256;
            c.hidden_dim = 64;
            c.num_q_heads = 4;
            c.num_kv_heads = 2;
            c.head_dim = 16;
            c.ffn_dim = 128;
            c.num_gqa_layers = 2;
            c.num_recurrent_layers = 0;
            Ok(c)
        }
        "tv-sec-encoder-bi" | "encoder" => {
            let mut c = ModelConfig::tier0_micro_sec_hybrid();
            c.arch_id = "tv-sec-encoder-bi".to_string();
            c.vocab_size = 256;
            c.hidden_dim = 64;
            c.num_q_heads = 4;
            c.num_kv_heads = 4;
            c.head_dim = 16;
            c.ffn_dim = 128;
            c.num_gqa_layers = 2;
            c.num_recurrent_layers = 0;
            Ok(c)
        }
        "qwen2.5" | "qwen2.5-sec-0.5b" | "qwen2.5-sec-1.5b" => {
            let mut c = ModelConfig::qwen2_5_sec_0_5b();
            if family == "qwen2.5-sec-1.5b" {
                c.arch_id = "qwen2.5-sec-1.5b".to_string();
            }
            c.vocab_size = 256;
            c.hidden_dim = 112;
            c.num_q_heads = 14;
            c.num_kv_heads = 2;
            c.head_dim = 8;
            c.ffn_dim = 224;
            c.num_gqa_layers = 2;
            c.num_recurrent_layers = 0;
            c.max_context_window = 512;
            Ok(c)
        }
        "qwen4" | "qwen4-35b-a3b" => {
            let mut c = ModelConfig::qwen4_35b_a3b();
            c.vocab_size = 256;
            c.hidden_dim = 128;
            c.num_q_heads = 16;
            c.num_kv_heads = 2;
            c.head_dim = 8;
            c.ffn_dim = 128;
            c.num_gqa_layers = 1;
            c.num_recurrent_layers = 3;
            c.max_context_window = 512;
            Ok(c)
        }
        "llama3.2" | "llama3.2-sec-1b" => {
            let mut c = ModelConfig::llama3_2_sec_1b();
            c.vocab_size = 256;
            c.hidden_dim = 64;
            c.num_q_heads = 8;
            c.num_kv_heads = 2;
            c.head_dim = 8;
            c.ffn_dim = 192;
            c.num_gqa_layers = 2;
            c.num_recurrent_layers = 0;
            c.max_context_window = 512;
            Ok(c)
        }
        "modernbert" | "modernbert-sec-base" => {
            let mut c = ModelConfig::modernbert_sec_base();
            c.vocab_size = 256;
            c.hidden_dim = 64;
            c.num_q_heads = 4;
            c.num_kv_heads = 4;
            c.head_dim = 16;
            c.ffn_dim = 128;
            c.num_gqa_layers = 2;
            c.num_recurrent_layers = 0;
            c.max_context_window = 512;
            Ok(c)
        }
        _ => Err(CoreError::Unsupported("unregistered model family")),
    }
}

pub fn build_registered_model(arch_id: &str) -> CoreResult<HybridSecurityModel> {
    match arch_id {
        "tv-micro-sec-hybrid" => Ok(HybridSecurityModel::deterministic_tier0_fixture()),
        "tv-sec-transformer-pure"
        | "tv-sec-encoder-bi"
        | "qwen2.5-sec-0.5b"
        | "qwen2.5-sec-1.5b"
        | "qwen4-35b-a3b"
        | "llama3.2-sec-1b"
        | "modernbert-sec-base" => {
            let cfg = small_test_config_for_family(arch_id)?;
            HybridSecurityModel::from_config_deterministic(cfg, 0x5456_2026_0016)
        }
        _ => Err(CoreError::Unsupported("unregistered model architecture ID")),
    }
}

#[must_use]
pub fn default_tier0_config() -> ModelConfig {
    ModelConfig::tier0_micro_sec_hybrid()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn registry_covers_hybrid_and_open_source_qwen_llama_modernbert_families() {
        assert_eq!(list_registered_architectures().len(), 8);
        let hyb = query_architecture_capabilities("tv-micro-sec-hybrid").unwrap();
        assert!(hyb.requires_exact_radix_snapshot_boundary);

        let qwen_cfg = preset_config_for_architecture("qwen2.5-sec-0.5b").unwrap();
        assert_eq!(qwen_cfg.num_q_heads, 14);
        assert_eq!(qwen_cfg.num_kv_heads, 2);

        let qwen4_caps = query_architecture_capabilities("qwen4-35b-a3b").unwrap();
        assert!(qwen4_caps.supports_causal_generation);
        assert!(qwen4_caps.has_recurrent_state);
        assert!(qwen4_caps.requires_exact_radix_snapshot_boundary);
        let qwen4_cfg = preset_config_for_architecture("qwen4-35b-a3b").unwrap();
        assert_eq!(qwen4_cfg.num_gqa_layers, 10);
        assert_eq!(qwen4_cfg.num_recurrent_layers, 30);
        assert_eq!(qwen4_cfg.head_dim, 256);
        assert_eq!(qwen4_cfg.vocab_size, 248_320);

        let mb = query_architecture_capabilities("modernbert-sec-base").unwrap();
        assert!(mb.supports_bidirectional_encoder);
        assert!(!mb.supports_causal_generation);
        assert!(build_registered_model("unknown-arch").is_err());
    }

    #[test]
    fn small_test_configs_instantiate_pure_transformer_encoder_and_hybrid_models() {
        for family in [
            "tv-micro-sec-hybrid",
            "tv-sec-transformer-pure",
            "tv-sec-encoder-bi",
            "qwen2.5",
            "qwen2.5-sec-0.5b",
            "qwen2.5-sec-1.5b",
            "qwen4",
            "qwen4-35b-a3b",
            "llama3.2",
            "llama3.2-sec-1b",
            "modernbert",
            "modernbert-sec-base",
        ] {
            let cfg = small_test_config_for_family(family).unwrap();
            let model = HybridSecurityModel::from_config_deterministic(cfg.clone(), 7).unwrap();
            assert_eq!(model.gqa_blocks.len(), cfg.num_gqa_layers);
            assert_eq!(model.recurrent_blocks.len(), cfg.num_recurrent_layers);
            match family {
                "tv-micro-sec-hybrid" => assert_eq!(model.config.num_recurrent_layers, 1),
                "qwen4" | "qwen4-35b-a3b" => assert_eq!(model.config.num_recurrent_layers, 3),
                _ => assert_eq!(model.config.num_recurrent_layers, 0),
            }
        }
        assert!(small_test_config_for_family("unknown-family").is_err());

        for arch in list_registered_architectures() {
            let model = build_registered_model(arch.arch_id).unwrap();
            assert_eq!(model.config.arch_id, arch.arch_id);
            assert_eq!(
                model.config.has_recurrent_layers(),
                arch.has_recurrent_state
            );
        }
    }
}
