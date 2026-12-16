//! Post-Training v2.1 PT-04: True Multi-Layer LoRA Trainer across `>= 2` physical GQA layers
//! (covering BOTH attention `o_proj` AND FFN `down_proj` projections simultaneously), with
//! deterministic lexicographic `ParamId` registry, exact chain-rule backward propagating `dX`
//! through every intervening layer, immutable frozen base SHA-256 verification, and `tv-lora-v2`
//! multi-layer deployable bundle serialization & reload verification.

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_engine_sdk::{
    MultiLoraAdapterBundle, MultiLoraTargetEntry, compute_model_identity_receipt,
    load_local_model_engine,
};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_core::HybridSecurityModel;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;
use tensvode_optimizer_state::ParamMomentState;

use crate::rsi_data::ingest_prx_trajectory_jsonl;
use crate::rsi_post_train::DeterministicParamRegistry;
use crate::rsi_sft::{MaskedSftSample, build_prx_assistant_sft_mask, l2_diff};

pub const TV_LORA_V2_SCHEMA: &str = "tv-lora-v2";

/// Supported GQA/FFN linear projections for multi-layer LoRA (`PT-04`).
pub const ALL_LORA_PROJECTIONS: [&str; 7] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MultiLayerSelection {
    LastN(usize),
    All,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiLayerLoraScope {
    pub layers: MultiLayerSelection,
    pub target_projs: Vec<String>,
    pub grad_checkpoint: bool,
}

impl Default for MultiLayerLoraScope {
    fn default() -> Self {
        Self {
            layers: MultiLayerSelection::LastN(2),
            target_projs: vec!["o_proj".to_string(), "down_proj".to_string()],
            grad_checkpoint: false,
        }
    }
}

impl MultiLayerLoraScope {
    pub fn parse_cli(
        layers_opt: Option<&str>,
        targets_opt: Option<&str>,
        grad_checkpoint: bool,
    ) -> CoreResult<Self> {
        let layers = match layers_opt.map(str::trim) {
            None | Some("") => MultiLayerSelection::LastN(2),
            Some("all") | Some("ALL") => MultiLayerSelection::All,
            Some(s) => {
                let raw_n = s.strip_prefix("last-").unwrap_or(s);
                let n = raw_n.parse::<usize>().map_err(|_| {
                    CoreError::Config("invalid --layers value (expected `all`, `last-N`, or `N`)")
                })?;
                if n == 0 {
                    return Err(CoreError::Config("--layers count must be >= 1"));
                }
                MultiLayerSelection::LastN(n)
            }
        };
        let target_projs = match targets_opt.map(str::trim) {
            None | Some("") => vec!["o_proj".to_string(), "down_proj".to_string()],
            Some("all") | Some("ALL") => ALL_LORA_PROJECTIONS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            Some(csv) => {
                let mut out = Vec::new();
                for part in csv.split(',') {
                    let p = part.trim();
                    if p.is_empty() {
                        continue;
                    }
                    let canon = match p {
                        "q" | "q_proj" => "q_proj",
                        "k" | "k_proj" => "k_proj",
                        "v" | "v_proj" => "v_proj",
                        "o" | "o_proj" => "o_proj",
                        "gate" | "gate_proj" => "gate_proj",
                        "up" | "up_proj" => "up_proj",
                        "down" | "down_proj" => "down_proj",
                        _ => {
                            return Err(CoreError::Config(
                                "unknown projection in --targets (expected q,k,v,o,gate,up,down or all)",
                            ));
                        }
                    };
                    if !out.iter().any(|x| x == canon) {
                        out.push(canon.to_string());
                    }
                }
                if out.is_empty() {
                    return Err(CoreError::Config(
                        "--targets must select at least 1 projection",
                    ));
                }
                out
            }
        };
        Ok(Self {
            layers,
            target_projs,
            grad_checkpoint,
        })
    }

    #[must_use]
    pub fn resolve_start_layer(&self, num_layers: usize) -> usize {
        match self.layers {
            MultiLayerSelection::All => 0,
            MultiLayerSelection::LastN(n) => num_layers.saturating_sub(n.max(1)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MultiLayerLoraTarget {
    pub layer_idx: usize,
    pub proj_name: String, // "o_proj" or "down_proj"
    pub canonical_key: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
    pub scaling: f32,
    pub lora_a: Vec<f32>, // [in_features, rank]
    pub lora_b: Vec<f32>, // [rank, out_features]
}

#[derive(Clone, Debug)]
pub struct MultiLayerLoraConfig {
    pub rank: usize,
    pub alpha: f32,
    pub steps: usize,
    pub max_seq_len: usize,
    pub lr: f64,
    pub seed: u64,
    pub run_id: String,
    pub artifact_id: String,
    pub precision: String,
}

#[derive(Clone, Debug)]
pub struct TargetUpdateStat {
    pub canonical_key: String,
    pub lora_a_delta_l2: f64,
    pub lora_b_delta_l2: f64,
}

#[derive(Clone, Debug)]
pub struct MultiLayerLoraReport {
    pub artifact_id: String,
    pub schema_version: String,
    pub base_model_id: String,
    pub base_sha256_before: String,
    pub base_sha256_after: String,
    pub bundle_sha256: String,
    pub registry_sha256: String,
    pub target_stats: Vec<TargetUpdateStat>,
    pub start_step: u64,
    pub steps_executed: usize,
    pub end_step: u64,
    pub supervised_tokens: usize,
    pub diag_loss_before: f64,
    pub diag_loss_after: f64,
    pub attn_workspace_bytes: usize,
    pub ce_chunk_tokens: usize,
    pub peak_vram_alloc_bytes: usize,
    pub requested_grad_ckpt: bool,
    pub effective_grad_ckpt: bool,
    pub cuda_sync_count: u64,
    pub host_rss_bytes: Option<usize>,
    pub step_ms: f64,
    pub tok_per_s: f64,
    pub precision: String,
    pub base_weight_bytes: usize,
    pub fp32_equiv_base_bytes: usize,
}

/// TV-13: Reads current process resident set size (RSS) on Linux (`/proc/self/statm`) and macOS
/// (`ps -o rss= -p <pid>`, safe zero-`unsafe` KiB probe), or returns `None` (`unknown`) on
/// platforms where zero-dep RSS probing is unavailable.
#[must_use]
pub fn read_current_host_rss_bytes() -> Option<usize> {
    if let Ok(raw) = std::fs::read_to_string("/proc/self/statm") {
        let pages: usize = raw.split_whitespace().nth(1)?.parse().ok()?;
        return Some(pages.saturating_mul(4096));
    }
    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()?;
        if out.status.success() {
            let kib: usize = std::str::from_utf8(&out.stdout).ok()?.trim().parse().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

/// Builds the canonical `P0-2` semantic checkpoint binding for multi-layer LoRA (`tv-lora-v2`),
/// binding algorithm, rank, alpha bit-pattern, registry SHA-256, and ordered
/// `(ParamId, canonical_name, shape)` for every target tensor.
#[must_use]
pub fn build_multilayer_lora_binding(
    cfg: &MultiLayerLoraConfig,
    registry: &DeterministicParamRegistry,
    targets: &[MultiLayerLoraTarget],
) -> crate::rsi_sft::CheckpointSemanticBinding {
    build_multilayer_lora_binding_with_shard(cfg, registry, targets, None)
}

/// Builds the canonical `P0-2` + `TV-23` semantic checkpoint binding for multi-layer LoRA,
/// binding `seed` and optionally `(world_size, shard_policy_version, remainder_policy)` into the
/// checkpoint descriptor so cross-seed / cross-topology resume fails closed.
#[must_use]
pub fn build_multilayer_lora_binding_with_shard(
    cfg: &MultiLayerLoraConfig,
    registry: &DeterministicParamRegistry,
    targets: &[MultiLayerLoraTarget],
    shard: Option<(usize, u32, crate::shard_schedule::RemainderPolicy)>,
) -> crate::rsi_sft::CheckpointSemanticBinding {
    let mut params = Vec::with_capacity(targets.len() * 2);
    for t in targets {
        let ka = format!("{}.lora_a", t.canonical_key);
        let kb = format!("{}.lora_b", t.canonical_key);
        params.push((registry.key_to_id[&ka], ka, t.lora_a.len()));
        params.push((registry.key_to_id[&kb], kb, t.lora_b.len()));
    }
    let algorithm = match shard {
        Some((ws, ver, rem)) => format!(
            "lora-multi-v2:shard_v{ver}:ws={ws}:rem={}:seed={}",
            rem.as_str(),
            cfg.seed
        ),
        None => format!("lora-multi-v2:seed={}", cfg.seed),
    };
    crate::rsi_sft::CheckpointSemanticBinding {
        algorithm,
        rank: Some(cfg.rank),
        alpha_bits: Some(cfg.alpha.to_bits()),
        registry_digest: registry.registry_sha256.clone(),
        params,
    }
}

/// Trains multi-layer LoRA across the last 2 physical GQA layers (both attention `o_proj` AND
/// FFN `down_proj`, 4 adapter targets across 2 physical layers!) using exact chain-rule backward
/// through RMSNorm, SwiGLU, residual connections, causal GQA, and LM head.
pub fn run_multilayer_lora_training(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
) -> CoreResult<MultiLayerLoraReport> {
    run_multilayer_lora_training_with_ckpt(
        model_dir,
        dataset_path,
        manifest_path,
        out_dir,
        cfg,
        None,
        None,
    )
}

/// Same as [`run_multilayer_lora_training`] with optional `TVCKPT17` deterministic checkpoint
/// save/resume (`--resume-ckpt` / `--save-ckpt`).
pub fn run_multilayer_lora_training_with_ckpt(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<MultiLayerLoraReport> {
    run_multilayer_lora_training_with_scope(
        model_dir,
        dataset_path,
        manifest_path,
        out_dir,
        cfg,
        &MultiLayerLoraScope::default(),
        resume_ckpt,
        save_ckpt,
    )
}

/// Configurable multi-layer LoRA trainer supporting arbitrary `--layers last-N|all`,
/// any subset of all 7 GQA/FFN projections (`q/k/v/o/gate/up/down`), optional activation
/// checkpointing (`--grad-checkpoint`), and deterministic `TVCKPT17` save/resume.
#[allow(clippy::too_many_arguments)]
pub fn run_multilayer_lora_training_with_scope(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<MultiLayerLoraReport> {
    if cfg.rank == 0 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "multi-layer LoRA requires rank >= 1, steps >= 1, finite lr > 0",
        ));
    }
    let raw_jsonl = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read dataset {}: {e}",
            dataset_path.display()
        ))
    })?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_jsonl, manifest_path, true)?;
    ingest.require_trainable()?;

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt_before = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-lora-multi-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    if model.gqa_blocks.len() < 2 {
        return Err(CoreError::Config(
            "PT-04 multi-layer LoRA requires >= 2 physical GQA layers",
        ));
    }

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
        let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
        Ok(enc.tokens.into_iter().map(|t| t.0).collect())
    };

    let mut masked = Vec::new();
    let mut supervised_tokens = 0_usize;
    for s in &ingest.accepted {
        let m = build_prx_assistant_sft_mask(s, &encode_fn, cfg.max_seq_len)?;
        if m.supervised_tokens > 0 {
            supervised_tokens += m.supervised_tokens;
            masked.push(m);
        }
    }
    if masked.is_empty() {
        return Err(CoreError::Config(
            "multi-layer LoRA dataset produced zero supervised tokens",
        ));
    }

    // Build LoRA targets across `start_layer..num_layers` for all requested projections (`q/k/v/o/gate/up/down`).
    let num_layers = model.gqa_blocks.len();
    let start_layer = scope.resolve_start_layer(num_layers);
    let scaling = cfg.alpha / (cfg.rank as f32);
    let mut targets: Vec<MultiLayerLoraTarget> = Vec::new();
    let mut reg_keys: Vec<String> = Vec::new();

    let mut rng_state = cfg.seed ^ 0x5456_4D4C_4F52_4132_u64;
    let mut next_a = |in_f: usize, r: usize| -> Vec<f32> {
        let bound = 1.0_f32 / (in_f.max(1) as f32).sqrt();
        let mut v = vec![0.0_f32; in_f * r];
        for slot in &mut v {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
            *slot = (u * 2.0 - 1.0) * bound;
        }
        v
    };

    for (l, (_, gqa, _, ffn)) in model
        .gqa_blocks
        .iter()
        .enumerate()
        .take(num_layers)
        .skip(start_layer)
    {
        for proj in &scope.target_projs {
            let (in_f, out_f) = match proj.as_str() {
                "q_proj" => (gqa.q_proj.in_features, gqa.q_proj.out_features),
                "k_proj" => (gqa.k_proj.in_features, gqa.k_proj.out_features),
                "v_proj" => (gqa.v_proj.in_features, gqa.v_proj.out_features),
                "o_proj" => (gqa.o_proj.in_features, gqa.o_proj.out_features),
                "gate_proj" => (ffn.gate_proj.in_features, ffn.gate_proj.out_features),
                "up_proj" => (ffn.up_proj.in_features, ffn.up_proj.out_features),
                "down_proj" => (ffn.down_proj.in_features, ffn.down_proj.out_features),
                _ => {
                    return Err(CoreError::Config(
                        "unsupported projection in MultiLayerLoraScope",
                    ));
                }
            };
            let ckey = format!("gqa_blocks.{l}.{proj}");
            reg_keys.push(format!("{ckey}.lora_a"));
            reg_keys.push(format!("{ckey}.lora_b"));
            targets.push(MultiLayerLoraTarget {
                layer_idx: l,
                proj_name: proj.clone(),
                canonical_key: ckey,
                in_features: in_f,
                out_features: out_f,
                rank: cfg.rank,
                alpha: cfg.alpha,
                scaling,
                lora_a: next_a(in_f, cfg.rank),
                lora_b: vec![0.0_f32; cfg.rank * out_f],
            });
        }
    }

    let registry = DeterministicParamRegistry::from_canonical_keys(&reg_keys);
    let ckpt_binding = build_multilayer_lora_binding(cfg, &registry, &targets);
    let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (t.lora_a.clone(), t.lora_b.clone()))
        .collect();

    // Fixed diagnostic batch pre-update loss (R15!).
    let diag_loss_before = eval_multilayer_diag_loss(model, &masked, start_layer, &targets)?;

    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut global_step = 0_u64;
    let mut sampler_cursor = 0_usize;

    if let Some(rp) = resume_ckpt {
        let loaded = crate::rsi_cuda_lora::load_lora_resume_checkpoint_bound_with_seed(
            rp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            cfg.seed,
            &ckpt_binding,
        )?;
        global_step = loaded.inner.global_step;
        sampler_cursor = loaded.inner.sampler_cursor;
        opt.step_t = loaded.inner.optimizer.step_count;
        for t in &mut targets {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            let aw = loaded
                .inner
                .master_weights
                .get(&pid_a)
                .ok_or(CoreError::ArtifactCorrupted("missing multi-LoRA A in ckpt"))?;
            let bw = loaded
                .inner
                .master_weights
                .get(&pid_b)
                .ok_or(CoreError::ArtifactCorrupted("missing multi-LoRA B in ckpt"))?;
            t.lora_a.clone_from(aw);
            t.lora_b.clone_from(bw);
            for pid in [pid_a, pid_b] {
                if let Some(mom) = loaded.inner.optimizer.moments.get(&pid) {
                    opt.states.insert(
                        pid,
                        tensvode_optimizer_adamw::AdamWMoments {
                            m: mom.exp_avg.clone(),
                            v: mom.exp_avg_sq.clone(),
                        },
                    );
                }
            }
        }
    }
    let start_step = global_step;

    let mut steps_executed = 0_usize;
    while (global_step as usize) < cfg.steps {
        let sample = &masked[sampler_cursor % masked.len()];
        sampler_cursor += 1;
        let (_step_loss, grads) = multilayer_forward_and_backward_ex(
            model,
            sample,
            start_layer,
            &targets,
            scope.grad_checkpoint,
        )?;
        let mut pgs = Vec::with_capacity(targets.len() * 2);
        for (idx, t) in targets.iter_mut().enumerate() {
            let (ga, gb) = &grads[idx];
            if ga.iter().any(|v| !v.is_finite()) || gb.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite multi-layer LoRA gradient detected",
                ));
            }
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            pgs.push(ShardedParamGrad {
                param_id: pid_a,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut t.lora_a),
                grads: ga.clone(),
            });
            pgs.push(ShardedParamGrad {
                param_id: pid_b,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut t.lora_b),
                grads: gb.clone(),
            });
        }
        opt.step(&mut pgs, cfg.lr)?;
        for (idx, t) in targets.iter_mut().enumerate() {
            t.lora_a = std::mem::take(&mut pgs[idx * 2].master_weights);
            t.lora_b = std::mem::take(&mut pgs[idx * 2 + 1].master_weights);
        }
        global_step += 1;
        steps_executed += 1;
    }

    if let Some(sp) = save_ckpt {
        let mut tensors = Vec::with_capacity(targets.len() * 2);
        let mut moments = std::collections::BTreeMap::new();
        for t in &targets {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            tensors.push((pid_a.0, t.lora_a.clone()));
            tensors.push((pid_b.0, t.lora_b.clone()));
            for pid in [pid_a, pid_b] {
                if let Some(m) = opt.states.get(&pid) {
                    moments.insert(
                        pid,
                        ParamMomentState {
                            exp_avg: m.m.clone(),
                            exp_avg_sq: m.v.clone(),
                        },
                    );
                }
            }
        }
        crate::rsi_cuda_lora::save_lora_resume_checkpoint_bound(
            sp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            &cfg.run_id,
            global_step,
            sampler_cursor,
            cfg.seed,
            tensors,
            moments,
            opt.step_t,
            &ckpt_binding,
        )?;
    }

    // Fixed diagnostic batch post-update loss (R15!).
    let diag_loss_after = eval_multilayer_diag_loss(model, &masked, start_layer, &targets)?;

    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-lora-multi-train",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_before.base_sha256 != receipt_after.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "frozen base model SHA-256 mutated during multi-layer LoRA training",
        ));
    }

    let mut target_stats = Vec::with_capacity(targets.len());
    for (t, (ia, ib)) in targets.iter().zip(init_weights.iter()) {
        target_stats.push(TargetUpdateStat {
            canonical_key: t.canonical_key.clone(),
            lora_a_delta_l2: l2_diff(ia, &t.lora_a),
            lora_b_delta_l2: l2_diff(ib, &t.lora_b),
        });
    }

    let mut bundle = MultiLoraAdapterBundle {
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        artifact_id: cfg.artifact_id.clone(),
        run_id: cfg.run_id.clone(),
        magnitude_mode: "plain_lora".to_string(),
        base_model_id: model_id.clone(),
        base_sha256: receipt_after.base_sha256.clone(),
        tokenizer_sha256: receipt_after.tokenizer_sha256.clone(),
        registry_sha256: registry.registry_sha256.clone(),
        weights_sha256: String::new(),
        bundle_sha256: String::new(),
        targets: targets
            .iter()
            .map(|t| MultiLoraTargetEntry {
                canonical_key: t.canonical_key.clone(),
                layer_idx: t.layer_idx,
                in_features: t.in_features,
                out_features: t.out_features,
                rank: t.rank,
                alpha: t.alpha,
                scaling: t.scaling,
                lora_a_sha256: String::new(),
                lora_b_sha256: String::new(),
                lora_a: t.lora_a.clone(),
                lora_b: t.lora_b.clone(),
            })
            .collect(),
    };
    bundle.save_to_dir(out_dir)?;
    let bundle_sha256 = bundle.bundle_sha256;

    Ok(MultiLayerLoraReport {
        artifact_id: cfg.artifact_id.clone(),
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        base_model_id: model_id,
        base_sha256_before: receipt_before.base_sha256,
        base_sha256_after: receipt_after.base_sha256,
        bundle_sha256,
        registry_sha256: registry.registry_sha256,
        target_stats,
        start_step,
        steps_executed,
        end_step: global_step,
        supervised_tokens,
        diag_loss_before,
        diag_loss_after,
        attn_workspace_bytes: 0,
        ce_chunk_tokens: 0,
        peak_vram_alloc_bytes: 0,
        requested_grad_ckpt: scope.grad_checkpoint,
        effective_grad_ckpt: scope.grad_checkpoint,
        cuda_sync_count: 0,
        host_rss_bytes: read_current_host_rss_bytes(),
        step_ms: 0.0,
        tok_per_s: 0.0,
        precision: if cfg.precision.is_empty() {
            "fp32".to_string()
        } else {
            cfg.precision.clone()
        },
        base_weight_bytes: 0,
        fp32_equiv_base_bytes: 0,
    })
}

fn eval_multilayer_diag_loss(
    model: &HybridSecurityModel,
    samples: &[MaskedSftSample],
    start_layer: usize,
    targets: &[MultiLayerLoraTarget],
) -> CoreResult<f64> {
    let mut sum = 0.0_f64;
    for s in samples {
        let (loss, _) = multilayer_forward_and_backward(model, s, start_layer, targets)?;
        sum += loss;
    }
    Ok(sum / (samples.len().max(1) as f64))
}

struct LayerForwardCache {
    x_in: Vec<Vec<f64>>,
    n1: Vec<Vec<f64>>,
    r1: Vec<f64>,
    q: Vec<Vec<f64>>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    attn_probs: Vec<Vec<Vec<f64>>>, // [head][t][0..=t]
    attn_ctx: Vec<Vec<f64>>,
    x_mid: Vec<Vec<f64>>,
    n2: Vec<Vec<f64>>,
    r2: Vec<f64>,
    gate: Vec<Vec<f64>>,
    up: Vec<Vec<f64>>,
    sg: Vec<Vec<f64>>,
    act: Vec<Vec<f64>>,
}

pub type LoraGradPair = (Vec<f32>, Vec<f32>);

fn forward_one_gqa_layer_f64(
    model: &HybridSecurityModel,
    l: usize,
    x_in: &[Vec<f64>],
    target_map: &BTreeMap<(usize, &str), usize>,
    targets: &[MultiLayerLoraTarget],
) -> (Vec<Vec<f64>>, LayerForwardCache) {
    let seq_len = x_in.len();
    let h_dim = model.config.hidden_dim;
    let num_q = model.config.num_q_heads;
    let num_kv = model.config.num_kv_heads;
    let head_dim = model.config.head_dim;
    let gqa_ratio = (num_q / num_kv.max(1)).max(1);
    let q_dim = num_q * head_dim;
    let kv_dim = num_kv * head_dim;
    let (anorm, gqa, fnorm, ffn) = &model.gqa_blocks[l];

    let q_lora = target_map.get(&(l, "q_proj")).map(|&idx| &targets[idx]);
    let k_lora = target_map.get(&(l, "k_proj")).map(|&idx| &targets[idx]);
    let v_lora = target_map.get(&(l, "v_proj")).map(|&idx| &targets[idx]);
    let o_lora = target_map.get(&(l, "o_proj")).map(|&idx| &targets[idx]);
    let gate_lora = target_map.get(&(l, "gate_proj")).map(|&idx| &targets[idx]);
    let up_lora = target_map.get(&(l, "up_proj")).map(|&idx| &targets[idx]);
    let d_lora = target_map.get(&(l, "down_proj")).map(|&idx| &targets[idx]);

    let mut n1 = vec![vec![0.0_f64; h_dim]; seq_len];
    let mut r1 = vec![0.0_f64; seq_len];
    let mut q = vec![vec![0.0_f64; q_dim]; seq_len];
    let mut k = vec![vec![0.0_f64; kv_dim]; seq_len];
    let mut v = vec![vec![0.0_f64; kv_dim]; seq_len];

    for t in 0..seq_len {
        r1[t] = rmsnorm_fwd_f64(&x_in[t], &anorm.weight, anorm.eps, &mut n1[t]);
        matvec_f64(&n1[t], &gqa.q_proj.weight, h_dim, q_dim, &mut q[t]);
        if let Some(lora) = q_lora {
            add_lora_fwd(&n1[t], lora, &mut q[t]);
        }
        matvec_f64(&n1[t], &gqa.k_proj.weight, h_dim, kv_dim, &mut k[t]);
        if let Some(lora) = k_lora {
            add_lora_fwd(&n1[t], lora, &mut k[t]);
        }
        matvec_f64(&n1[t], &gqa.v_proj.weight, h_dim, kv_dim, &mut v[t]);
        if let Some(lora) = v_lora {
            add_lora_fwd(&n1[t], lora, &mut v[t]);
        }
        if let Some(ref b) = gqa.q_bias {
            for (dst, &bv) in q[t].iter_mut().zip(b.iter()) {
                *dst += f64::from(bv);
            }
        }
        if let Some(ref b) = gqa.k_bias {
            for (dst, &bv) in k[t].iter_mut().zip(b.iter()) {
                *dst += f64::from(bv);
            }
        }
        if let Some(ref b) = gqa.v_bias {
            for (dst, &bv) in v[t].iter_mut().zip(b.iter()) {
                *dst += f64::from(bv);
            }
        }
        if head_dim >= 2 && head_dim % 2 == 0 {
            apply_rope_token_f64(&mut q[t], t, num_q, head_dim, gqa.rope_theta, false);
            apply_rope_token_f64(&mut k[t], t, num_kv, head_dim, gqa.rope_theta, false);
        }
    }

    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut attn_probs = vec![vec![Vec::new(); seq_len]; num_q];
    let mut attn_ctx = vec![vec![0.0_f64; q_dim]; seq_len];
    for h in 0..num_q {
        let kvh = h / gqa_ratio;
        for t in 0..seq_len {
            let mut scores = vec![0.0_f64; t + 1];
            let mut max_s = f64::NEG_INFINITY;
            for s in 0..=t {
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q[t][h * head_dim + d] * k[s][kvh * head_dim + d];
                }
                let sc = dot * scale;
                scores[s] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_e = 0.0_f64;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                sum_e += *sc;
            }
            for sc in &mut scores {
                *sc /= sum_e;
            }
            for d in 0..head_dim {
                let mut acc = 0.0_f64;
                for (s, &p) in scores.iter().enumerate() {
                    acc += p * v[s][kvh * head_dim + d];
                }
                attn_ctx[t][h * head_dim + d] = acc;
            }
            attn_probs[h][t] = scores;
        }
    }

    let mut x_mid = vec![vec![0.0_f64; h_dim]; seq_len];
    for t in 0..seq_len {
        matvec_f64(
            &attn_ctx[t],
            &gqa.o_proj.weight,
            q_dim,
            h_dim,
            &mut x_mid[t],
        );
        if let Some(lora) = o_lora {
            add_lora_fwd(&attn_ctx[t], lora, &mut x_mid[t]);
        }
        for j in 0..h_dim {
            x_mid[t][j] += x_in[t][j];
        }
    }

    let f_dim = ffn.gate_proj.out_features;
    let mut n2 = vec![vec![0.0_f64; h_dim]; seq_len];
    let mut r2 = vec![0.0_f64; seq_len];
    let mut gate = vec![vec![0.0_f64; f_dim]; seq_len];
    let mut up = vec![vec![0.0_f64; f_dim]; seq_len];
    let mut sg = vec![vec![0.0_f64; f_dim]; seq_len];
    let mut act = vec![vec![0.0_f64; f_dim]; seq_len];
    let mut x_out = vec![vec![0.0_f64; h_dim]; seq_len];

    for t in 0..seq_len {
        r2[t] = rmsnorm_fwd_f64(&x_mid[t], &fnorm.weight, fnorm.eps, &mut n2[t]);
        matvec_f64(&n2[t], &ffn.gate_proj.weight, h_dim, f_dim, &mut gate[t]);
        if let Some(lora) = gate_lora {
            add_lora_fwd(&n2[t], lora, &mut gate[t]);
        }
        matvec_f64(&n2[t], &ffn.up_proj.weight, h_dim, f_dim, &mut up[t]);
        if let Some(lora) = up_lora {
            add_lora_fwd(&n2[t], lora, &mut up[t]);
        }
        for f in 0..f_dim {
            let sig = 1.0 / (1.0 + (-gate[t][f]).exp());
            sg[t][f] = gate[t][f] * sig;
            act[t][f] = sg[t][f] * up[t][f];
        }
        matvec_f64(&act[t], &ffn.down_proj.weight, f_dim, h_dim, &mut x_out[t]);
        if let Some(lora) = d_lora {
            add_lora_fwd(&act[t], lora, &mut x_out[t]);
        }
        for j in 0..h_dim {
            x_out[t][j] += x_mid[t][j];
        }
    }

    (
        x_out,
        LayerForwardCache {
            x_in: x_in.to_vec(),
            n1,
            r1,
            q,
            k,
            v,
            attn_probs,
            attn_ctx,
            x_mid,
            n2,
            r2,
            gate,
            up,
            sg,
            act,
        },
    )
}

/// Exact multi-layer forward + reverse-mode backward across `start_layer..num_layers`,
/// supporting all 7 GQA/FFN projections (`q/k/v/o/gate/up/down`) with optional activation checkpointing.
pub fn multilayer_forward_and_backward(
    model: &HybridSecurityModel,
    sample: &MaskedSftSample,
    start_layer: usize,
    targets: &[MultiLayerLoraTarget],
) -> CoreResult<(f64, Vec<LoraGradPair>)> {
    multilayer_forward_and_backward_ex(model, sample, start_layer, targets, false)
}

pub fn multilayer_forward_and_backward_ex(
    model: &HybridSecurityModel,
    sample: &MaskedSftSample,
    start_layer: usize,
    targets: &[MultiLayerLoraTarget],
    grad_checkpoint: bool,
) -> CoreResult<(f64, Vec<LoraGradPair>)> {
    let (mean_nll, grads) = multilayer_forward_and_backward_weighted(
        model,
        sample,
        start_layer,
        targets,
        grad_checkpoint,
        None,
        true,
    )?;
    Ok((mean_nll, grads))
}

/// Evaluates sequence sum-of-log-probs (`sum_t log P(y_t | x_{<=t})`) and optionally
/// backpropagates `d(loss)/d(sum_logp) = d_logp_scale` through all active multi-layer LoRA
/// targets (`TV-23` DPO-LoRA). When `grad_scale_override` is `None`, computes mean NLL & SFT grad.
pub(crate) fn multilayer_forward_and_backward_weighted(
    model: &HybridSecurityModel,
    sample: &MaskedSftSample,
    start_layer: usize,
    targets: &[MultiLayerLoraTarget],
    grad_checkpoint: bool,
    d_logp_scale: Option<f64>,
    need_backward: bool,
) -> CoreResult<(f64, Vec<LoraGradPair>)> {
    let seq_len = sample.input_ids.len();
    let h_dim = model.config.hidden_dim;
    let v_dim = model.config.vocab_size;
    let num_q = model.config.num_q_heads;
    let num_kv = model.config.num_kv_heads;
    let head_dim = model.config.head_dim;
    let gqa_ratio = (num_q / num_kv.max(1)).max(1);
    let q_dim = num_q * head_dim;
    let kv_dim = num_kv * head_dim;

    let sup_count = sample.target_ids.iter().filter(|t| t.is_some()).count();
    if sup_count == 0 {
        return Err(CoreError::Config("zero supervised positions in sample"));
    }
    let logit_grad_scale = match d_logp_scale {
        Some(g_logp) => -g_logp,
        None => 1.0_f64 / (sup_count as f64),
    };

    let mut target_map: BTreeMap<(usize, &str), usize> = BTreeMap::new();
    for (idx, t) in targets.iter().enumerate() {
        target_map.insert((t.layer_idx, t.proj_name.as_str()), idx);
    }

    // 1. Embedding lookup + forward through all layers.
    //    When `grad_checkpoint == true`, only boundary `x_in[l]` is retained during forward,
    //    and each layer's local activations are recomputed during reverse-mode backward!
    let mut x: Vec<Vec<f64>> = Vec::with_capacity(seq_len);
    for &tok_id in &sample.input_ids {
        let tid = (tok_id as usize).min(v_dim - 1);
        let row = &model.embedding.table[tid * h_dim..(tid + 1) * h_dim];
        x.push(row.iter().map(|&v| f64::from(v)).collect());
    }

    let mut full_caches: Vec<Option<LayerForwardCache>> =
        Vec::with_capacity(model.gqa_blocks.len());
    let mut ckpt_boundaries: Vec<Option<Vec<Vec<f64>>>> =
        Vec::with_capacity(model.gqa_blocks.len());
    for l in 0..model.gqa_blocks.len() {
        let (x_out, cache) = forward_one_gqa_layer_f64(model, l, &x, &target_map, targets);
        if l >= start_layer {
            if grad_checkpoint {
                ckpt_boundaries.push(Some(x));
                full_caches.push(None);
            } else {
                ckpt_boundaries.push(None);
                full_caches.push(Some(cache));
            }
        } else {
            ckpt_boundaries.push(None);
            full_caches.push(None);
        }
        x = x_out;
    }

    // 2. Final RMSNorm -> LM Head -> exact logsumexp CE loss & d_x.
    let mut total_loss = 0.0_f64;
    let mut d_x = vec![vec![0.0_f64; h_dim]; seq_len];
    let mut fh = vec![0.0_f64; h_dim];
    let mut logits = vec![0.0_f64; v_dim];
    let mut d_fh = vec![0.0_f64; h_dim];

    for (t, tgt_opt) in sample.target_ids.iter().enumerate() {
        let Some(tgt) = *tgt_opt else {
            continue;
        };
        let rf = rmsnorm_fwd_f64(
            &x[t],
            &model.final_norm.weight,
            model.final_norm.eps,
            &mut fh,
        );
        matvec_f64(&fh, &model.heads.lm_head.weight, h_dim, v_dim, &mut logits);
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z_tgt = logits[tgt];
        let mut sum_exp = 0.0_f64;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_exp += *l;
        }
        total_loss += (max_l + sum_exp.ln()) - z_tgt;
        let inv_sum = 1.0 / sum_exp;
        if need_backward {
            for (v_idx, l) in logits.iter_mut().enumerate() {
                let mut d = *l * inv_sum;
                if v_idx == tgt {
                    d -= 1.0;
                }
                *l = d * logit_grad_scale;
            }
            matvec_t_f64(
                &logits,
                &model.heads.lm_head.weight,
                h_dim,
                v_dim,
                &mut d_fh,
            );
            rmsnorm_bwd_f64(&x[t], &model.final_norm.weight, rf, &d_fh, &mut d_x[t]);
        }
    }

    let scalar_out = if d_logp_scale.is_some() {
        -total_loss
    } else {
        total_loss / (sup_count as f64)
    };
    if !need_backward {
        return Ok((scalar_out, Vec::new()));
    }

    // 3. Exact reverse-mode backward from `num_layers - 1` down to `start_layer`.
    let mut grads: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_b.len()]))
        .collect();

    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    for l in (start_layer..model.gqa_blocks.len()).rev() {
        let (ref anorm, ref gqa, ref fnorm, ref ffn) = model.gqa_blocks[l];
        let recomputed;
        let c = if let Some(ref cached) = full_caches[l] {
            cached
        } else {
            let boundary = ckpt_boundaries[l]
                .as_deref()
                .ok_or(CoreError::InvalidLayout(
                    "missing activation checkpoint boundary",
                ))?;
            recomputed = forward_one_gqa_layer_f64(model, l, boundary, &target_map, targets).1;
            &recomputed
        };
        let f_dim = ffn.gate_proj.out_features;

        // 3a. Backward through FFN (+ down_proj / gate_proj / up_proj LoRA) + residual -> d_x_mid.
        let mut d_x_mid = vec![vec![0.0_f64; h_dim]; seq_len];
        let mut d_act = vec![0.0_f64; f_dim];
        let mut d_g = vec![0.0_f64; f_dim];
        let mut d_u = vec![0.0_f64; f_dim];
        let mut d_n2 = vec![0.0_f64; h_dim];

        for t in 0..seq_len {
            matvec_t_f64(&d_x[t], &ffn.down_proj.weight, f_dim, h_dim, &mut d_act);
            if let Some(&tidx) = target_map.get(&(l, "down_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.act[t], &d_x[t], &targets[tidx], ga, gb, &mut d_act);
            }
            for f in 0..f_dim {
                let sig = 1.0 / (1.0 + (-c.gate[t][f]).exp());
                let d_silu = sig * (1.0 + c.gate[t][f] * (1.0 - sig));
                d_u[f] = d_act[f] * c.sg[t][f];
                d_g[f] = d_act[f] * c.up[t][f] * d_silu;
            }
            matvec_t_f64(&d_g, &ffn.gate_proj.weight, h_dim, f_dim, &mut d_n2);
            if let Some(&tidx) = target_map.get(&(l, "gate_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n2[t], &d_g, &targets[tidx], ga, gb, &mut d_n2);
            }
            matvec_t_add_f64(&d_u, &ffn.up_proj.weight, h_dim, f_dim, &mut d_n2);
            if let Some(&tidx) = target_map.get(&(l, "up_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n2[t], &d_u, &targets[tidx], ga, gb, &mut d_n2);
            }
            rmsnorm_bwd_f64(&c.x_mid[t], &fnorm.weight, c.r2[t], &d_n2, &mut d_x_mid[t]);
            for j in 0..h_dim {
                d_x_mid[t][j] += d_x[t][j];
            }
        }

        // 3b. Backward through o_proj (+ o_proj LoRA).
        let mut d_attn_ctx = vec![vec![0.0_f64; q_dim]; seq_len];
        for t in 0..seq_len {
            matvec_t_f64(
                &d_x_mid[t],
                &gqa.o_proj.weight,
                q_dim,
                h_dim,
                &mut d_attn_ctx[t],
            );
            if let Some(&tidx) = target_map.get(&(l, "o_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(
                    &c.attn_ctx[t],
                    &d_x_mid[t],
                    &targets[tidx],
                    ga,
                    gb,
                    &mut d_attn_ctx[t],
                );
            }
        }

        let need_qkv_here = l > start_layer
            || target_map.contains_key(&(l, "q_proj"))
            || target_map.contains_key(&(l, "k_proj"))
            || target_map.contains_key(&(l, "v_proj"));
        if !need_qkv_here {
            break;
        }

        // 3c. Propagate exact `dX` through causal GQA attention + RoPE^-1 + Q/K/V (+ LoRA) + RMSNorm1 + residual!
        let mut d_q = vec![vec![0.0_f64; q_dim]; seq_len];
        let mut d_k = vec![vec![0.0_f64; kv_dim]; seq_len];
        let mut d_v = vec![vec![0.0_f64; kv_dim]; seq_len];

        for h in 0..num_q {
            let kvh = h / gqa_ratio;
            for t in 0..seq_len {
                let probs = &c.attn_probs[h][t];
                let mut d_p = vec![0.0_f64; t + 1];
                let mut dot_p_dp = 0.0_f64;
                for s in 0..=t {
                    let mut dp_s = 0.0_f64;
                    for d in 0..head_dim {
                        let go = d_attn_ctx[t][h * head_dim + d];
                        d_v[s][kvh * head_dim + d] += probs[s] * go;
                        dp_s += go * c.v[s][kvh * head_dim + d];
                    }
                    d_p[s] = dp_s;
                    dot_p_dp += probs[s] * dp_s;
                }
                for s in 0..=t {
                    let d_score = probs[s] * (d_p[s] - dot_p_dp) * scale;
                    for d in 0..head_dim {
                        d_q[t][h * head_dim + d] += d_score * c.k[s][kvh * head_dim + d];
                        d_k[s][kvh * head_dim + d] += d_score * c.q[t][h * head_dim + d];
                    }
                }
            }
        }

        let mut d_x_prev = vec![vec![0.0_f64; h_dim]; seq_len];
        let mut d_n1 = vec![0.0_f64; h_dim];
        for t in 0..seq_len {
            if head_dim >= 2 && head_dim % 2 == 0 {
                apply_rope_token_f64(&mut d_q[t], t, num_q, head_dim, gqa.rope_theta, true);
                apply_rope_token_f64(&mut d_k[t], t, num_kv, head_dim, gqa.rope_theta, true);
            }
            matvec_t_f64(&d_q[t], &gqa.q_proj.weight, h_dim, q_dim, &mut d_n1);
            if let Some(&tidx) = target_map.get(&(l, "q_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n1[t], &d_q[t], &targets[tidx], ga, gb, &mut d_n1);
            }
            matvec_t_add_f64(&d_k[t], &gqa.k_proj.weight, h_dim, kv_dim, &mut d_n1);
            if let Some(&tidx) = target_map.get(&(l, "k_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n1[t], &d_k[t], &targets[tidx], ga, gb, &mut d_n1);
            }
            matvec_t_add_f64(&d_v[t], &gqa.v_proj.weight, h_dim, kv_dim, &mut d_n1);
            if let Some(&tidx) = target_map.get(&(l, "v_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n1[t], &d_v[t], &targets[tidx], ga, gb, &mut d_n1);
            }
            if l > start_layer {
                rmsnorm_bwd_f64(&c.x_in[t], &anorm.weight, c.r1[t], &d_n1, &mut d_x_prev[t]);
                for j in 0..h_dim {
                    d_x_prev[t][j] += d_x_mid[t][j];
                }
            }
        }
        if l > start_layer {
            d_x = d_x_prev;
        }
    }

    Ok((scalar_out, grads))
}

/// Independently reloads and verifies a `tv-lora-v2` multi-layer adapter bundle from disk
/// via the canonical `MultiLoraAdapterBundle::load_from_dir` cryptographic verifier.
pub fn verify_tv_lora_v2_bundle(bundle_dir: &Path, expected_base_sha: &str) -> CoreResult<usize> {
    let loaded = MultiLoraAdapterBundle::load_from_dir(bundle_dir)?;
    if loaded.base_sha256 != expected_base_sha {
        return Err(CoreError::ArtifactVerify("tv-lora-v2 base_sha256 mismatch"));
    }
    if loaded.targets.len() < 2 {
        return Err(CoreError::ArtifactVerify(
            "tv-lora-v2 manifest must contain >= 2 adapter targets",
        ));
    }
    Ok(loaded.targets.len())
}

fn add_lora_fwd(x: &[f64], lora: &MultiLayerLoraTarget, y: &mut [f64]) {
    let r = lora.rank;
    let s = f64::from(lora.scaling);
    let mut low = vec![0.0_f64; r];
    for (i, &xi) in x.iter().enumerate() {
        let a_row = &lora.lora_a[i * r..(i + 1) * r];
        for k in 0..r {
            low[k] += xi * f64::from(a_row[k]);
        }
    }
    for k in 0..r {
        let sl = s * low[k];
        let b_row = &lora.lora_b[k * lora.out_features..(k + 1) * lora.out_features];
        for (dst, &bv) in y.iter_mut().zip(b_row.iter()) {
            *dst += sl * f64::from(bv);
        }
    }
}

fn add_lora_bwd(
    x: &[f64],
    dy: &[f64],
    lora: &MultiLayerLoraTarget,
    grad_a: &mut [f32],
    grad_b: &mut [f32],
    dx: &mut [f64],
) {
    let r = lora.rank;
    let s = f64::from(lora.scaling);
    let mut low = vec![0.0_f64; r];
    for (i, &xi) in x.iter().enumerate() {
        let a_row = &lora.lora_a[i * r..(i + 1) * r];
        for k in 0..r {
            low[k] += xi * f64::from(a_row[k]);
        }
    }
    let mut d_low = vec![0.0_f64; r];
    for k in 0..r {
        let sl = s * low[k];
        let gb_row = &mut grad_b[k * lora.out_features..(k + 1) * lora.out_features];
        let b_row = &lora.lora_b[k * lora.out_features..(k + 1) * lora.out_features];
        let mut acc = 0.0_f64;
        for ((gb, &bv), &g) in gb_row.iter_mut().zip(b_row.iter()).zip(dy.iter()) {
            *gb += (sl * g) as f32;
            acc += g * f64::from(bv);
        }
        d_low[k] = s * acc;
    }
    for (i, &xi) in x.iter().enumerate() {
        let ga_row = &mut grad_a[i * r..(i + 1) * r];
        let a_row = &lora.lora_a[i * r..(i + 1) * r];
        let mut dxi = 0.0_f64;
        for k in 0..r {
            ga_row[k] += (xi * d_low[k]) as f32;
            dxi += d_low[k] * f64::from(a_row[k]);
        }
        dx[i] += dxi;
    }
}

fn rmsnorm_fwd_f64(x: &[f64], gamma: &[f32], eps: f32, out: &mut [f64]) -> f64 {
    let ss: f64 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0_f64 / (ss / (x.len() as f64) + f64::from(eps)).sqrt();
    for ((dst, &xi), &g) in out.iter_mut().zip(x.iter()).zip(gamma.iter()) {
        *dst = xi * inv_rms * f64::from(g);
    }
    inv_rms
}

fn rmsnorm_bwd_f64(x: &[f64], gamma: &[f32], inv_rms: f64, dy: &[f64], dx: &mut [f64]) {
    let n = x.len() as f64;
    let dot: f64 = dy
        .iter()
        .zip(gamma.iter())
        .zip(x.iter())
        .map(|((&g_y, &gm), &xi)| g_y * f64::from(gm) * xi)
        .sum();
    let coeff = (inv_rms * inv_rms * inv_rms) * dot / n;
    for (((dst, &xi), &gm), &g_y) in dx.iter_mut().zip(x.iter()).zip(gamma.iter()).zip(dy.iter()) {
        *dst = g_y * f64::from(gm) * inv_rms - xi * coeff;
    }
}

fn matvec_f64(x: &[f64], w: &[f32], in_d: usize, out_d: usize, out: &mut [f64]) {
    out.fill(0.0);
    for (i, &xi) in x.iter().take(in_d).enumerate() {
        let row = &w[i * out_d..(i + 1) * out_d];
        for (dst, &wv) in out.iter_mut().zip(row.iter()) {
            *dst += xi * f64::from(wv);
        }
    }
}

fn matvec_t_f64(y: &[f64], w: &[f32], in_d: usize, out_d: usize, out: &mut [f64]) {
    for (i, dst) in out.iter_mut().take(in_d).enumerate() {
        let row = &w[i * out_d..(i + 1) * out_d];
        let mut acc = 0.0_f64;
        for (&yi, &wv) in y.iter().zip(row.iter()) {
            acc += yi * f64::from(wv);
        }
        *dst = acc;
    }
}

fn apply_rope_token_f64(
    vec: &mut [f64],
    pos: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    is_backward: bool,
) {
    let half = head_dim / 2;
    let theta = f64::from(rope_theta);
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0_f64 / theta.powf((2 * i) as f64 / (head_dim as f64));
            let (s, c) = ((pos as f64) * freq).sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + half + i];
            if is_backward {
                vec[base + i] = x0 * c + x1 * s;
                vec[base + half + i] = x1 * c - x0 * s;
            } else {
                vec[base + i] = x0 * c - x1 * s;
                vec[base + half + i] = x1 * c + x0 * s;
            }
        }
    }
}

fn matvec_t_add_f64(y: &[f64], w: &[f32], in_d: usize, out_d: usize, out: &mut [f64]) {
    for (i, dst) in out.iter_mut().take(in_d).enumerate() {
        let row = &w[i * out_d..(i + 1) * out_d];
        let mut acc = 0.0_f64;
        for (&yi, &wv) in y.iter().zip(row.iter()) {
            acc += yi * f64::from(wv);
        }
        *dst += acc;
    }
}
