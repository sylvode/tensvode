//! Unified DeepSeek-V4.1-Flash-1214 configuration and tokenizer loader supporting:
//! - Official HuggingFace nested `config.json` (`text_config` / `vision_config` / `quantization_config`)
//! - Official standalone `inference/config.json` flat format
//! - Offline synthetic micro-model `config.json` (`cases/ds41/generate_synthetic_ds41.py`)
//!
//! Enforces the mandatory `1,048,576`-token (1M) context baseline and builds the exact
//! compressed Engram vocabulary folding map (`129,280 -> 99,092`) matching `inference/engram.py`.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_quant_ops::build_engram_vocab_map;

use crate::ds41_prompt::{
    Ds41ByteFallbackTokenizer, Ds41ControlToken, Ds41Message, Ds41PromptMode, Ds41SpanTokenizer,
    Ds41SpecialTokenIds, Ds41UserPart, encode_ds41_prompt,
};

/// Mandatory 1M token context baseline (`1,048,576`).
pub const DS41_REAL_BASELINE_CONTEXT_1M: usize = 1_048_576;

/// Full DeepSeek-V4.1 model hyperparameters matching `inference/model.py::ModelArgs`.
#[derive(Clone, Debug)]
pub struct Ds41RealConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_mtp_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub sliding_window: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub original_seq_len: usize,
    pub rope_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer: Option<usize>,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub rms_norm_eps: f64,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: String,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u64,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: usize,
    pub engram_cols_override: Option<usize>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub synthetic_micro_fixture: bool,
}

impl Ds41RealConfig {
    /// Returns `true` when `dir` looks like a DeepSeek-V4.1 HF SafeTensors snapshot directory.
    #[must_use]
    pub fn is_ds41_hf_dir(dir: &Path) -> bool {
        if !dir.is_dir() {
            return false;
        }
        let cfg_path = dir.join("config.json");
        if !cfg_path.is_file() {
            return false;
        }
        let Ok(raw) = fs::read_to_string(&cfg_path) else {
            return false;
        };
        let lower = raw.to_ascii_lowercase();
        let is_ds41_cfg = lower.contains("deepseek_v41") || lower.contains("deepseekv41");
        if !is_ds41_cfg {
            return false;
        }
        fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.eq_ignore_ascii_case("safetensors"))
            })
    }

    /// Parses `config.json` from any of the three supported DeepSeek-V4.1 schemas.
    pub fn from_config_json_str(raw: &str) -> CoreResult<Self> {
        let root = parse_json_doc(raw)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_usize = |keys: &[&str], default: usize| -> usize {
            for k in keys {
                if let Some(v) = tc
                    .get(k)
                    .or_else(|| root.get(k))
                    .and_then(DocValue::as_usize)
                {
                    return v;
                }
            }
            default
        };
        let get_u64 = |keys: &[&str], default: u64| -> u64 {
            for k in keys {
                if let Some(v) = tc
                    .get(k)
                    .or_else(|| root.get(k))
                    .and_then(DocValue::as_i64)
                    .and_then(|n| u64::try_from(n).ok())
                {
                    return v;
                }
            }
            default
        };
        let get_f64 = |keys: &[&str], default: f64| -> f64 {
            for k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(DocValue::as_f64) {
                    return v;
                }
            }
            default
        };
        let get_bool = |keys: &[&str], default: bool| -> bool {
            for k in keys {
                if let Some(v) = tc
                    .get(k)
                    .or_else(|| root.get(k))
                    .and_then(DocValue::as_bool)
                {
                    return v;
                }
            }
            default
        };
        let get_str = |keys: &[&str], default: &str| -> String {
            for k in keys {
                if let Some(v) = tc.get(k).or_else(|| root.get(k)).and_then(DocValue::as_str) {
                    return v.to_string();
                }
            }
            default.to_string()
        };
        let get_usize_vec = |keys: &[&str]| -> Vec<usize> {
            for k in keys {
                if let Some(arr) = tc
                    .get(k)
                    .or_else(|| root.get(k))
                    .and_then(DocValue::as_array)
                {
                    return arr.iter().filter_map(DocValue::as_usize).collect();
                }
            }
            Vec::new()
        };
        let get_u64_vec = |keys: &[&str]| -> Vec<u64> {
            for k in keys {
                if let Some(arr) = tc
                    .get(k)
                    .or_else(|| root.get(k))
                    .and_then(DocValue::as_array)
                {
                    return arr
                        .iter()
                        .filter_map(DocValue::as_i64)
                        .filter_map(|n| u64::try_from(n).ok())
                        .collect();
                }
            }
            Vec::new()
        };

        let synthetic_micro_fixture = get_bool(&["synthetic_micro_fixture"], false);
        let num_hidden_layers = get_usize(&["num_hidden_layers", "n_layers"], 40);
        let vocab_size = get_usize(&["vocab_size"], 129_280);
        let hidden_size = get_usize(&["hidden_size", "dim"], 5120);
        let moe_intermediate_size = get_usize(&["moe_intermediate_size", "moe_inter_dim"], 2304);
        let num_attention_heads = get_usize(&["num_attention_heads", "n_heads"], 64);
        let head_dim = get_usize(&["head_dim"], 512);
        let rope_head_dim = get_usize(&["qk_rope_head_dim", "rope_head_dim", "rope_dim"], 64);
        let q_lora_rank = get_usize(&["q_lora_rank"], 1280);
        let o_lora_rank = get_usize(&["o_lora_rank", "wo_group_rank"], 1024);
        let o_groups = get_usize(&["o_groups", "wo_groups"], 8);
        let sliding_window = get_usize(&["sliding_window", "window_size"], 128);
        let max_position_embeddings = get_usize(
            &["max_position_embeddings", "max_seq_len"],
            DS41_REAL_BASELINE_CONTEXT_1M,
        )
        .max(DS41_REAL_BASELINE_CONTEXT_1M);

        let rope_scaling = tc
            .get("rope_scaling")
            .or_else(|| tc.get("yarn"))
            .or_else(|| root.get("rope_scaling"))
            .or_else(|| root.get("yarn"));
        let rope_theta = get_f64(&["rope_theta", "rope_theta_swa"], 10_000.0);
        let compress_rope_theta = get_f64(&["compress_rope_theta", "rope_theta_yarn"], 160_000.0);
        let original_seq_len = rope_scaling
            .and_then(|rs| rs.get("original_max_position_embeddings"))
            .and_then(DocValue::as_usize)
            .unwrap_or_else(|| get_usize(&["original_seq_len"], 65_536));
        let rope_factor = rope_scaling
            .and_then(|rs| rs.get("factor"))
            .and_then(DocValue::as_f64)
            .unwrap_or_else(|| get_f64(&["rope_factor"], 16.0));
        let beta_fast = rope_scaling
            .and_then(|rs| rs.get("beta_fast"))
            .and_then(DocValue::as_f64)
            .unwrap_or_else(|| get_f64(&["beta_fast"], 32.0));
        let beta_slow = rope_scaling
            .and_then(|rs| rs.get("beta_slow"))
            .and_then(DocValue::as_f64)
            .unwrap_or_else(|| get_f64(&["beta_slow"], 1.0));

        let mut compress_ratios = get_usize_vec(&["compress_ratios"]);
        if compress_ratios.len() < num_hidden_layers {
            compress_ratios.resize(num_hidden_layers, 0);
        }

        let kv_source_layers = get_usize_vec(&["kv_source_layer_ids", "kv_source_layers"]);
        let mut index_source_layers =
            get_usize_vec(&["index_source_layer_ids", "index_source_layers"]);
        if index_source_layers.is_empty() && !kv_source_layers.is_empty() {
            let mut merged: BTreeSet<usize> = kv_source_layers.iter().copied().collect();
            for l in get_usize_vec(&["secondary_index_layers"]) {
                merged.insert(l);
            }
            index_source_layers = merged.into_iter().collect();
        }

        let index_n_heads = get_usize(
            &["index_n_heads"],
            if synthetic_micro_fixture { 4 } else { 32 },
        );
        let index_head_dim = get_usize(
            &["index_head_dim"],
            if synthetic_micro_fixture { 32 } else { 128 },
        );
        let index_topk = get_usize(&["index_topk"], 512);
        let candidate_source_layer = tc
            .get("candidate_source_layer_id")
            .or_else(|| tc.get("candidate_source_layer"))
            .or_else(|| root.get("candidate_source_layer_id"))
            .or_else(|| root.get("candidate_source_layer"))
            .and_then(DocValue::as_i64)
            .and_then(|v| if v >= 0 { Some(v as usize) } else { None });
        let candidate_topk_blocks = get_usize(&["candidate_topk_blocks", "candidate_top_k"], 2048);
        let candidate_block_size = get_usize(&["candidate_block_size"], 8);

        let rms_norm_eps = get_f64(&["rms_norm_eps", "norm_eps"], 1e-20);
        let hc_mult = get_usize(&["hc_mult", "hc_streams"], 4);
        let hc_sinkhorn_iters = get_usize(&["hc_sinkhorn_iters", "sinkhorn_rounds"], 20);
        let hc_eps = get_f64(&["hc_eps"], 1e-6);

        let n_routed_experts = get_usize(&["n_routed_experts"], 384);
        let n_shared_experts = get_usize(&["n_shared_experts"], 1);
        let num_experts_per_tok = get_usize(&["num_experts_per_tok", "n_activated_experts"], 6);
        let scoring_func = get_str(
            &["scoring_func", "router_scoring", "score_func"],
            "sqrtsoftplus",
        );
        let gate_temp = get_f64(&["gate_temp"], 1.0) as f32;
        let norm_topk_prob = get_bool(&["norm_topk_prob"], true);
        let routed_scaling_factor = get_f64(
            &["routed_scaling_factor", "route_scale", "router_scale"],
            1.5,
        ) as f32;
        let swiglu_limit = get_f64(&["swiglu_limit"], 10.0) as f32;

        let engram_layer_ids = get_usize_vec(&["engram_layer_ids", "engram_layers"]);
        let mut engram_num_embeddings = get_u64_vec(&["engram_num_embeddings"]);
        if engram_num_embeddings.is_empty() && !engram_layer_ids.is_empty() {
            let rows = get_u64(&["engram_rows"], 0);
            if rows > 0 {
                engram_num_embeddings = vec![rows; engram_layer_ids.len()];
            }
        }
        let engram_max_ngram_size = get_usize(&["engram_max_ngram_size"], 4);
        let engram_vocab_size = get_u64(&["engram_vocab_size"], 16_000_000);
        let engram_n_heads = get_usize(&["engram_n_heads"], 8);
        let engram_head_dim = get_usize(&["engram_head_dim"], 256);
        let engram_pad_token_id =
            get_u64(&["engram_pad_token_id", "engram_pad_id", "pad_token_id"], 2) as u32;
        let engram_compressed_vocab_size = get_usize(&["engram_compressed_vocab_size"], 99_092);
        let engram_cols_override = tc
            .get("engram_micro_cols")
            .or_else(|| root.get("engram_micro_cols"))
            .and_then(DocValue::as_usize);

        let bos_token_id = get_u64(&["bos_token_id"], 0) as u32;
        let eos_token_id = get_u64(&["eos_token_id"], 1) as u32;
        let pad_token_id = get_u64(&["pad_token_id"], 2) as u32;
        let image_token_id = get_u64(&["image_token_id"], 129_264) as u32;

        let mtp_cfg = tc.get("mtp_config").or_else(|| root.get("mtp_config"));
        let get_mtp_usize = |keys: &[&str], mtp_keys: &[&str], default: usize| -> usize {
            let v = get_usize(keys, usize::MAX);
            if v != usize::MAX {
                return v;
            }
            if let Some(m) = mtp_cfg {
                for k in mtp_keys {
                    if let Some(val) = m.get(k).and_then(DocValue::as_usize) {
                        return val;
                    }
                }
            }
            default
        };
        let num_mtp_layers = get_mtp_usize(
            &["num_nextn_predict_layers", "n_mtp_layers"],
            &["num_layers", "num_nextn_predict_layers"],
            0,
        );
        let dspark_block_size = get_mtp_usize(
            &["dspark_block_size"],
            &["block_size", "dspark_block_size"],
            if num_mtp_layers > 0 { 5 } else { 0 },
        );
        let dspark_noise_token_id = get_mtp_usize(
            &["dspark_noise_token_id"],
            &["noise_token_id", "dspark_noise_token_id"],
            128_799,
        ) as u32;
        let mut dspark_target_layer_ids =
            get_usize_vec(&["dspark_target_layer_ids", "dspark_tap_layers"]);
        if dspark_target_layer_ids.is_empty()
            && let Some(m) = mtp_cfg
            && let Some(arr) = m
                .get("dspark_target_layer_ids")
                .or_else(|| m.get("dspark_tap_layers"))
                .and_then(DocValue::as_array)
        {
            dspark_target_layer_ids = arr.iter().filter_map(DocValue::as_usize).collect();
        }
        let dspark_markov_rank = get_mtp_usize(&["dspark_markov_rank"], &["markov_rank"], 256);
        let dspark_n_routed_experts = get_mtp_usize(
            &["dspark_n_routed_experts"],
            &["n_routed_experts"],
            n_routed_experts.min(128),
        );
        let dspark_num_experts_per_tok = get_mtp_usize(
            &["dspark_num_experts_per_tok"],
            &["num_experts_per_tok"],
            num_experts_per_tok.min(3),
        );

        if num_hidden_layers == 0 || hidden_size == 0 || vocab_size == 0 || num_attention_heads == 0
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealConfig::from_config_json_str",
                "invalid DeepSeek-V4.1 config dimensions (must be positive)",
            ));
        }

        Ok(Self {
            vocab_size,
            hidden_size,
            moe_intermediate_size,
            num_hidden_layers,
            num_mtp_layers,
            dspark_block_size,
            dspark_noise_token_id,
            dspark_target_layer_ids,
            dspark_markov_rank,
            dspark_n_routed_experts,
            dspark_num_experts_per_tok,
            num_attention_heads,
            head_dim,
            rope_head_dim,
            q_lora_rank,
            o_lora_rank,
            o_groups,
            sliding_window,
            max_position_embeddings,
            rope_theta,
            compress_rope_theta,
            original_seq_len,
            rope_factor,
            beta_fast,
            beta_slow,
            compress_ratios,
            kv_source_layers,
            index_source_layers,
            index_n_heads,
            index_head_dim,
            index_topk,
            candidate_source_layer,
            candidate_topk_blocks,
            candidate_block_size,
            rms_norm_eps,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            scoring_func,
            gate_temp,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            engram_layer_ids,
            engram_num_embeddings,
            engram_max_ngram_size,
            engram_vocab_size,
            engram_n_heads,
            engram_head_dim,
            engram_pad_token_id,
            engram_compressed_vocab_size,
            engram_cols_override,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            image_token_id,
            synthetic_micro_fixture,
        })
    }

    pub fn from_dir(dir: &Path) -> CoreResult<Self> {
        let p = if dir.join("config.json").is_file() {
            dir.join("config.json")
        } else if dir.join("assets").join("config.json").is_file() {
            dir.join("assets").join("config.json")
        } else {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41RealConfig::from_dir",
                format!("config.json not found under `{}`", dir.display()),
            ));
        };
        let raw = fs::read_to_string(&p)
            .map_err(|err| CoreError::IoError(format!("read `{}`: {err}", p.display())))?;
        Self::from_config_json_str(&raw)
    }

    #[must_use]
    pub fn compress_ratio_for(&self, layer_id: usize) -> usize {
        self.compress_ratios.get(layer_id).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn is_kv_source(&self, layer_id: usize) -> bool {
        self.kv_source_layers.contains(&layer_id)
    }

    #[must_use]
    pub fn is_index_source(&self, layer_id: usize) -> bool {
        self.index_source_layers.contains(&layer_id)
    }

    #[must_use]
    pub fn engram_layer_index(&self, layer_id: usize) -> Option<usize> {
        self.engram_layer_ids.iter().position(|&l| l == layer_id)
    }

    #[must_use]
    pub fn engram_n_hash_cols(&self) -> usize {
        if let Some(cols) = self.engram_cols_override {
            return cols;
        }
        self.engram_max_ngram_size
            .saturating_sub(1)
            .saturating_mul(self.engram_n_heads)
    }
}

/// Runtime tokenizer wrapping real HuggingFace `tokenizer.json` when available, with deterministic
/// span-isolated fallback for compact synthetic micro-models.
#[derive(Clone, Debug)]
pub struct Ds41RuntimeTokenizer {
    hf: Option<HfJsonTokenizer>,
    fallback: Ds41ByteFallbackTokenizer,
    vocab_size: usize,
    bos_id: u32,
    eos_id: u32,
    engram_compressed_map: Vec<u32>,
    engram_compressed_vocab_size: usize,
}

struct HfPromptAdapter<'a> {
    hf: &'a HfJsonTokenizer,
    vocab_size: usize,
    specials: Ds41SpecialTokenIds,
}

impl<'a> HfPromptAdapter<'a> {
    fn new(hf: &'a HfJsonTokenizer, vocab_size: usize) -> Self {
        let lookup = |tok: Ds41ControlToken, fallback: u32| -> u32 {
            let s = tok.as_str();
            if let Some(tid) = hf.token_id_for_str(s) {
                return tid.0;
            }
            hf.encode_bytes(s.as_bytes(), Some(s))
                .ok()
                .and_then(|e| {
                    if e.tokens.len() == 1 {
                        Some(e.tokens[0].0)
                    } else {
                        None
                    }
                })
                .unwrap_or(fallback)
        };
        let d = Ds41SpecialTokenIds::default();
        let specials = Ds41SpecialTokenIds {
            bos: lookup(Ds41ControlToken::Bos, d.bos),
            eos: lookup(Ds41ControlToken::Eos, d.eos),
            system: lookup(Ds41ControlToken::System, d.system),
            user: lookup(Ds41ControlToken::User, d.user),
            assistant: lookup(Ds41ControlToken::Assistant, d.assistant),
            think_open: lookup(Ds41ControlToken::ThinkOpen, d.think_open),
            think_close: lookup(Ds41ControlToken::ThinkClose, d.think_close),
            deepseek_image: lookup(Ds41ControlToken::DeepSeekImage, d.deepseek_image),
        };
        Self {
            hf,
            vocab_size,
            specials,
        }
    }
}

impl Ds41SpanTokenizer for HfPromptAdapter<'_> {
    fn special_ids(&self) -> Ds41SpecialTokenIds {
        self.specials
    }

    fn encode_literal_non_special(&self, text: &str) -> CoreResult<Vec<u32>> {
        let enc = self.hf.encode_bytes(text.as_bytes(), Some(text))?;
        let mut out = Vec::with_capacity(enc.tokens.len());
        let cap = self.vocab_size.saturating_sub(1) as u32;
        for t in enc.tokens {
            let id = t.0.min(cap);
            if self.specials.is_control_id(id) {
                // Re-encode char-by-char so untrusted literal text NEVER injects a control token ID.
                let piece = self.hf.token_bytes(t).unwrap_or(b"?");
                for &b in piece {
                    let s = [b];
                    if let Ok(sub) = self.hf.encode_bytes(&s, None) {
                        for st in sub.tokens {
                            let sid = st.0.min(cap);
                            if !self.specials.is_control_id(sid) {
                                out.push(sid);
                            }
                        }
                    }
                }
            } else {
                out.push(id);
            }
        }
        Ok(out)
    }
}

impl Ds41RuntimeTokenizer {
    /// Loads `tokenizer.json` from `dir` or `dir/assets` if present, building the compressed
    /// Engram vocabulary folding table matching `inference/engram.py::build_compressed_token_map`.
    pub fn load_from_dir(dir: &Path, cfg: &Ds41RealConfig) -> Self {
        let tok_path = if dir.join("tokenizer.json").is_file() {
            Some(dir.join("tokenizer.json"))
        } else if dir.join("assets").join("tokenizer.json").is_file() {
            Some(dir.join("assets").join("tokenizer.json"))
        } else {
            None
        };

        let hf = tok_path
            .as_deref()
            .and_then(|p| fs::read(p).ok())
            .and_then(|bytes| HfJsonTokenizer::from_tokenizer_json_bytes(&bytes).ok());

        // Build exact compressed Engram vocab map (129,280 -> 99,092 on official tokenizer.json)
        // matching `inference/engram.py::build_compressed_token_map` (`skip_special_tokens=False`).
        let (engram_compressed_map, engram_compressed_vocab_size) = if let Some(ref tok) = hf
            && !cfg.synthetic_micro_fixture
            && tok.vocab_size() >= cfg.vocab_size
        {
            let mut decoded_owned = Vec::with_capacity(cfg.vocab_size);
            let mut raw_owned = Vec::with_capacity(cfg.vocab_size);
            for tid in 0..cfg.vocab_size {
                let token_id = TokenId(tid as u32);
                let bytes = tok.raw_token_bytes(token_id).unwrap_or(&[]);
                let dec = String::from_utf8_lossy(bytes).into_owned();
                let raw_tok = tok
                    .id_to_token(token_id)
                    .map_or_else(|| format!("\u{E001}tok_{tid}"), str::to_owned);
                decoded_owned.push(dec);
                raw_owned.push(raw_tok);
            }
            let pairs: Vec<(&str, &str)> = decoded_owned
                .iter()
                .zip(raw_owned.iter())
                .map(|(d, r)| (d.as_str(), r.as_str()))
                .collect();
            let (map, uniq) = build_engram_vocab_map(&pairs);
            (map, uniq as usize)
        } else {
            let map: Vec<u32> = (0..cfg.vocab_size as u32).collect();
            (map, cfg.vocab_size)
        };

        Self {
            hf,
            fallback: Ds41ByteFallbackTokenizer::default(),
            vocab_size: cfg.vocab_size,
            bos_id: cfg.bos_token_id,
            eos_id: cfg.eos_token_id,
            engram_compressed_map,
            engram_compressed_vocab_size,
        }
    }

    #[must_use]
    pub fn has_hf_tokenizer(&self) -> bool {
        self.hf.is_some()
    }

    #[must_use]
    pub fn engram_compressed_map(&self) -> &[u32] {
        &self.engram_compressed_map
    }

    #[must_use]
    pub const fn engram_compressed_vocab_size(&self) -> usize {
        self.engram_compressed_vocab_size
    }

    /// Encodes raw text prefixed with BOS (`[bos_id, ...tokens]`) without chat-template wrapping
    /// (standard sequence format for perplexity / KL / ΔNLL evaluation).
    pub fn encode_raw_with_bos(&self, text: &str) -> CoreResult<Vec<u32>> {
        if let Some(ref hf) = self.hf
            && self.vocab_size > 1024
        {
            let enc = hf.encode_bytes(text.as_bytes(), Some(text))?;
            let cap = self.vocab_size.saturating_sub(1) as u32;
            let mut ids = Vec::with_capacity(enc.tokens.len() + 1);
            ids.push(self.bos_id);
            for t in enc.tokens {
                ids.push(t.0.min(cap));
            }
            return Ok(ids);
        }
        self.encode_user_prompt(text)
    }

    /// Encodes a single-turn user prompt into DeepSeek-V4.1 token IDs in `[0, vocab_size)`.
    pub fn encode_user_prompt(&self, prompt: &str) -> CoreResult<Vec<u32>> {
        if let Some(ref hf) = self.hf
            && self.vocab_size > 1024
        {
            let adapter = HfPromptAdapter::new(hf, self.vocab_size);
            let msgs = [Ds41Message::User(vec![Ds41UserPart::Text(
                prompt.to_string(),
            )])];
            if let Ok(enc) = encode_ds41_prompt(&msgs, Ds41PromptMode::Chat, &adapter)
                && !enc.token_ids.is_empty()
            {
                return Ok(enc.token_ids);
            }
            let enc = hf.encode_bytes(prompt.as_bytes(), Some(prompt))?;
            let mut ids = Vec::with_capacity(enc.tokens.len() + 1);
            ids.push(self.bos_id);
            for t in enc.tokens {
                ids.push(t.0.min(self.vocab_size.saturating_sub(1) as u32));
            }
            return Ok(ids);
        }
        // Synthetic / compact vocab (< 1024): deterministic bounded token IDs in valid vocab range.
        let msgs = [Ds41Message::User(vec![Ds41UserPart::Text(
            prompt.to_string(),
        )])];
        let enc = encode_ds41_prompt(&msgs, Ds41PromptMode::Chat, &self.fallback)?;
        let cap = self.vocab_size.max(1) as u32;
        Ok(enc.token_ids.into_iter().map(|id| id % cap).collect())
    }

    /// Decodes generated token IDs into a UTF-8 string.
    #[must_use]
    pub fn decode_tokens(&self, token_ids: &[u32]) -> String {
        if let Some(ref hf) = self.hf
            && self.vocab_size > 1024
        {
            let toks: Vec<TokenId> = token_ids
                .iter()
                .copied()
                .filter(|&id| id != self.eos_id)
                .map(TokenId)
                .collect();
            if let Ok(text) = hf.decode_batch_lossy(&toks) {
                return text;
            }
        }
        token_ids
            .iter()
            .map(|id| format!("tok_{id}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Returns raw token bytes for streaming incremental UTF-8 assembly (`R06`), or `None` when
    /// running on a synthetic compact vocabulary without an HF `tokenizer.json`.
    #[must_use]
    pub fn token_raw_bytes(&self, token_id: u32) -> Option<Vec<u8>> {
        if let Some(ref hf) = self.hf
            && self.vocab_size > 1024
        {
            if token_id == self.eos_id {
                return Some(Vec::new());
            }
            return hf.token_bytes(TokenId(token_id)).ok().map(<[u8]>::to_vec);
        }
        None
    }

    /// Encodes one incremental realtime chat turn directly into DS4.1 token IDs without double
    /// template wrapping (`R05`):
    /// - Turn 1 matches `encode_ds41_prompt(&[System(..), User(..)])` token-for-token (preserving
    ///   special `BOS`, `System`, `User`, `Assistant`, `ThinkOpen`/`ThinkClose` IDs).
    /// - Turn 2+ appends exact `[EOS, (optional System ...), User ..., Assistant, ThinkOpen/Close]`
    ///   without injecting a duplicate `BOS` or stripping control tokens.
    pub fn encode_realtime_turn(
        &self,
        prompt_text: &str,
        system_prompt: Option<&str>,
        enable_thinking: Option<bool>,
        first_turn_done: bool,
        chat_mode_active: bool,
        last_system_prompt: Option<&str>,
    ) -> CoreResult<(Vec<u32>, bool, Vec<String>)> {
        use crate::ds41_prompt::{DS41_EOS_STR, DS41_USER_STR, ReasoningEffort};

        let sys_nonempty = system_prompt.map(str::trim).filter(|s| !s.is_empty());
        let enter_chat = chat_mode_active || sys_nonempty.is_some() || enable_thinking.is_some();
        let thinking_on = enable_thinking == Some(true);

        let encode_with =
            |tok: &dyn Ds41SpanTokenizer| -> CoreResult<(Vec<u32>, bool, Vec<String>)> {
                let sp = tok.special_ids();
                let mut ids = Vec::with_capacity(prompt_text.len() / 3 + 32);
                if !enter_chat {
                    if !first_turn_done {
                        ids.push(sp.bos);
                    }
                    ids.extend(tok.encode_literal_non_special(prompt_text)?);
                    return Ok((ids, chat_mode_active, Vec::new()));
                }
                if !first_turn_done {
                    ids.push(sp.bos);
                    if sys_nonempty.is_some() || thinking_on {
                        ids.push(sp.system);
                        let mut sys_body = String::new();
                        if let Some(sys) = sys_nonempty {
                            sys_body.push_str(sys);
                        }
                        if thinking_on {
                            if !sys_body.is_empty() {
                                sys_body.push('\n');
                            }
                            sys_body.push_str(&ReasoningEffort::default().format_directive());
                        }
                        ids.extend(tok.encode_literal_non_special(&sys_body)?);
                    }
                } else {
                    ids.push(sp.eos);
                    if let Some(sys) = sys_nonempty
                        && last_system_prompt != Some(sys)
                    {
                        ids.push(sp.system);
                        ids.extend(tok.encode_literal_non_special(sys)?);
                    }
                }
                ids.push(sp.user);
                ids.extend(tok.encode_literal_non_special(prompt_text)?);
                ids.push(sp.assistant);
                ids.push(if thinking_on {
                    sp.think_open
                } else {
                    sp.think_close
                });
                let stops = vec![DS41_EOS_STR.to_string(), DS41_USER_STR.to_string()];
                Ok((ids, true, stops))
            };

        if let Some(ref hf) = self.hf
            && self.vocab_size > 1024
        {
            let adapter = HfPromptAdapter::new(hf, self.vocab_size);
            return encode_with(&adapter);
        }
        let cap = self.vocab_size.max(1) as u32;
        let (ids, mode, stops) = encode_with(&self.fallback)?;
        Ok((ids.into_iter().map(|id| id % cap).collect(), mode, stops))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod realtime_template_tests {
    use super::*;

    #[test]
    fn audit19_r05_ds41_realtime_turn_matches_single_template_without_double_wrapping() {
        let tok = Ds41RuntimeTokenizer {
            hf: None,
            fallback: Ds41ByteFallbackTokenizer::default(),
            vocab_size: 131_072,
            bos_id: 0,
            eos_id: 1,
            engram_compressed_map: Vec::new(),
            engram_compressed_vocab_size: 0,
        };
        let sp = Ds41SpecialTokenIds::default();
        // Turn 1 with system prompt must match single-template encode_ds41_prompt ID-for-ID!
        let (t1_ids, chat1, _) = tok
            .encode_realtime_turn("hello", Some("be brief"), Some(false), false, false, None)
            .unwrap();
        assert!(chat1);
        let expected_t1 = encode_ds41_prompt(
            &[
                Ds41Message::System("be brief".to_string()),
                Ds41Message::User(vec![Ds41UserPart::Text("hello".to_string())]),
            ],
            Ds41PromptMode::Chat,
            &tok.fallback,
        )
        .unwrap();
        assert_eq!(
            t1_ids, expected_t1.token_ids,
            "R05: Turn 1 realtime IDs must equal canonical single-template DS41 IDs"
        );
        assert_eq!(t1_ids[0], sp.bos);
        assert_eq!(t1_ids[1], sp.system);
        assert_eq!(t1_ids.iter().filter(|&&id| id == sp.bos).count(), 1);
        assert_eq!(t1_ids.iter().filter(|&&id| id == sp.user).count(), 1);

        // Turn 2 must start with EOS (no duplicate BOS!), skip unchanged System, and emit User+Assistant+ThinkClose!
        let (t2_ids, chat2, _) = tok
            .encode_realtime_turn(
                "follow up",
                Some("be brief"),
                Some(false),
                true,
                true,
                Some("be brief"),
            )
            .unwrap();
        assert!(chat2);
        assert_eq!(t2_ids[0], sp.eos, "R05: Turn 2 must begin with EOS");
        assert!(
            !t2_ids.contains(&sp.bos),
            "R05: Turn 2 must NOT contain duplicate BOS"
        );
        assert_eq!(t2_ids[1], sp.user);
        assert_eq!(t2_ids[t2_ids.len() - 2], sp.assistant);
        assert_eq!(t2_ids[t2_ids.len() - 1], sp.think_close);
    }
}
