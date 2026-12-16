//! `tv-train recover` (`A4.07`, `TV-07`) and `tv-train handoff` (`A4.10`, `TV-08`).
//!
//! Production `tv-train recover` validates and loads REAL model weights from GGUF or HuggingFace
//! SafeTensors artifacts, trains strictly on `train_split` with real softmax-KL divergence
//! (`RecoveryTrainer::run_real_recovery_and_reload`), evaluates and selects strictly on disjoint
//! `dev_split` in reloaded delivery format via deterministic `(dev_kl_bits, scheme, seed)` order,
//! persists reloadable `selected_weights.tvrec` + `selected_weights.json`, and verifies fresh-reload
//! KL recomputation. Explicit `--demo` runs the synthetic linear-MSE path tagged
//! `provenance: "synthetic_demo"` (`is_synthetic: true`), which is strictly forbidden from promotion
//! to `real_measured` or `research_ready` handoffs.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_model_ir::sha256_hex;
use tensvode_trainer_loop::recovery_loop::{
    DeliveryQuantFormat, RecoveryCandidateRecord, RecoveryMeasurementProvenance, RecoveryStage,
    RecoveryTensorRole, RecoveryTrainer, RecoveryWhitelist, eval_logit_projection,
    eval_real_recovery_kl, select_best_recovery_candidate_deterministic,
    select_real_recovery_candidate_on_delivery, select_recovery_candidate_on_delivery,
    weights_sha256_hex,
};

#[cfg(test)]
pub(crate) use crate::handoff_cli::test_support;
pub use crate::handoff_cli::{
    HandoffBundleReport, build_and_write_handoff_bundle, run_handoff_cli,
};
use crate::recover_model_io::{
    SelectedRecoveryWeightsSnapshot, build_real_recovery_dataset, load_recovery_model_pair,
    write_bytes_atomic,
};
use crate::rsi_json::write_escaped_str;
use crate::{has_flag, validate_known_flags};

/// Supported recovery experiment schemes under fixed token budget (`A4.07`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RecoveryScheme {
    R0Unrecovered,
    PruneOnly,
    ShrinkOnly,
    DualAxis,
    RandomControl,
    EmptyScheme,
    FailingScheme,
}

impl RecoveryScheme {
    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "r0" | "r0_unrecovered" => Ok(Self::R0Unrecovered),
            "prune_only" | "single_axis_prune" => Ok(Self::PruneOnly),
            "shrink_only" | "single_axis_shrink" => Ok(Self::ShrinkOnly),
            "dual_axis" => Ok(Self::DualAxis),
            "random_control" => Ok(Self::RandomControl),
            "empty_scheme" => Ok(Self::EmptyScheme),
            "failing_scheme" => Ok(Self::FailingScheme),
            _ => Err(CoreError::Config("unknown recovery scheme in recipe")),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R0Unrecovered => "r0_unrecovered",
            Self::PruneOnly => "prune_only",
            Self::ShrinkOnly => "shrink_only",
            Self::DualAxis => "dual_axis",
            Self::RandomControl => "random_control",
            Self::EmptyScheme => "empty_scheme",
            Self::FailingScheme => "failing_scheme",
        }
    }
}

/// Parsed and validated recovery recipe (`A4.07`, `TV-07`).
#[derive(Clone, Debug)]
pub struct RecoveryRecipe {
    pub token_budget: u64,
    pub seeds: Vec<u64>,
    pub schemes: Vec<RecoveryScheme>,
    pub train_split: String,
    pub dev_split: String,
    pub selection_split: String,
    pub max_protected_loss: f64,
    pub delivery_format: DeliveryQuantFormat,
    pub lr: f32,
    pub temperature: f32,
    pub max_steps: usize,
    pub student_dim: Option<usize>,
    pub proj_vocab: Option<usize>,
    pub projection_experiment: bool,
    pub tokens_per_example: u64,
    pub require_controls: bool,
}

/// Archived per-seed per-scheme recovery measurement (`A4.07`, `TV-07`).
#[derive(Clone, Debug)]
pub struct SeedSchemeArchive {
    pub seed: u64,
    pub scheme: RecoveryScheme,
    pub token_budget: u64,
    pub tokens_processed: u64,
    pub steps_executed: usize,
    pub status: String,
    pub provenance: RecoveryMeasurementProvenance,
    pub is_synthetic: bool,
    pub fell_back_to_r0: bool,
    pub is_reloaded_delivery_eval: bool,
    pub r0_delivery_dev_kl: f64,
    pub candidate_float_dev_kl: f64,
    pub candidate_delivery_dev_kl: f64,
    pub candidate_delivery_protected_loss: f64,
    pub selected_delivery_dev_kl: f64,
    pub delivery_content_tag: u64,
    pub selected_weights_sha256: String,
    pub archive_path: String,
}

/// Aggregated cross-seed summary for one recovery scheme.
#[derive(Clone, Debug)]
pub struct SchemeAggregate {
    pub scheme: RecoveryScheme,
    pub seed_count: usize,
    pub failed_or_fallback_seeds: usize,
    pub mean_delivery_dev_kl: f64,
    pub worst_delivery_dev_kl: f64,
    pub mean_protected_loss: f64,
    pub worst_protected_loss: f64,
    pub eligible_winner: bool,
}

/// Complete report returned by [`run_recovery_experiment`] and [`run_recovery_experiment_demo`].
#[derive(Clone, Debug)]
pub struct RecoveryExperimentReport {
    pub unrecovered_digest: String,
    pub teacher_digest: String,
    pub student_tokenizer_sha256: String,
    pub teacher_tokenizer_sha256: String,
    pub teacher_dev_logits_sha256: String,
    pub recipe_digest: String,
    pub provenance: RecoveryMeasurementProvenance,
    pub is_synthetic: bool,
    pub recovery_scope: String,
    pub eval_vocab_size: usize,
    pub eval_hidden_dim: usize,
    pub model_vocab_size: usize,
    pub model_hidden_dim: usize,
    pub total_weight_elements: u64,
    pub unsampled_weight_elements: u64,
    pub token_budget: u64,
    pub tokens_processed_total: u64,
    pub seeds: Vec<u64>,
    pub train_split: String,
    pub dev_split: String,
    pub selection_split: String,
    pub selected_scheme: RecoveryScheme,
    pub selected_seed: u64,
    pub selected_delivery_dev_kl: f64,
    pub reloaded_delivery_dev_kl: f64,
    pub fell_back_to_r0: bool,
    pub archives: Vec<SeedSchemeArchive>,
    pub scheme_aggregates: Vec<SchemeAggregate>,
    pub selected_weights_path: PathBuf,
    pub selected_weights_sha256: String,
    pub selected_weights_json_path: PathBuf,
    pub selected_weights_json_sha256: String,
    pub summary_path: PathBuf,
    pub summary_sha256: String,
}

struct SyntheticDemoProblem {
    r0: BTreeMap<ParamId, Vec<f32>>,
    roles: BTreeMap<ParamId, RecoveryTensorRole>,
    teacher: BTreeMap<ParamId, Vec<f32>>,
    dev_inputs: Vec<Vec<f32>>,
    protected_inputs: Vec<Vec<f32>>,
}

fn is_forbidden_selection_split(split: &str) -> bool {
    matches!(
        split.trim().to_ascii_lowercase().as_str(),
        "sealed" | "sealed_test" | "blind" | "blind_test" | "test" | "holdout"
    )
}

fn parse_delivery_format(raw: &str) -> CoreResult<DeliveryQuantFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "int8" | "int8_symmetric" | "q8_0" => Ok(DeliveryQuantFormat::Int8Symmetric),
        "int4" | "int4_block4" | "q4_0" => Ok(DeliveryQuantFormat::Int4Block4),
        "fp32" | "fp32_reference" => Ok(DeliveryQuantFormat::Fp32Reference),
        _ => Err(CoreError::Config("unknown delivery_format in recipe")),
    }
}

fn delivery_format_str(fmt: DeliveryQuantFormat) -> &'static str {
    match fmt {
        DeliveryQuantFormat::Int8Symmetric => "int8_symmetric",
        DeliveryQuantFormat::Int4Block4 => "int4_block4",
        DeliveryQuantFormat::Fp32Reference => "fp32_reference",
    }
}

fn provenance_str(p: RecoveryMeasurementProvenance) -> &'static str {
    match p {
        RecoveryMeasurementProvenance::RealTeacherStudentKl => "real_teacher_student_kl",
        RecoveryMeasurementProvenance::SyntheticDemo => "synthetic_demo",
    }
}

pub(crate) fn doc_as_u64(v: &DocValue) -> Option<u64> {
    v.as_i64().and_then(|n| u64::try_from(n).ok())
}

/// Parses and validates a recovery recipe JSON document, rejecting train-as-val and sealed splits!
pub fn parse_recovery_recipe(raw: &str) -> CoreResult<RecoveryRecipe> {
    let doc =
        parse_json_doc(raw).map_err(|_| CoreError::Config("invalid JSON in recovery recipe"))?;
    let token_budget = doc.get("token_budget").and_then(doc_as_u64).unwrap_or(0);
    if token_budget == 0 {
        return Err(CoreError::Config(
            "recovery recipe requires positive fixed token_budget",
        ));
    }

    let train_split = doc
        .get("train_split")
        .and_then(DocValue::as_str)
        .unwrap_or("train")
        .trim()
        .to_string();
    let dev_split = doc
        .get("dev_split")
        .and_then(DocValue::as_str)
        .unwrap_or("dev")
        .trim()
        .to_string();
    let selection_split = doc
        .get("selection_split")
        .and_then(DocValue::as_str)
        .unwrap_or(dev_split.as_str())
        .trim()
        .to_string();

    if train_split.is_empty() || dev_split.is_empty() || selection_split.is_empty() {
        return Err(CoreError::Config(
            "recovery recipe split names cannot be empty",
        ));
    }
    if train_split.eq_ignore_ascii_case(&dev_split)
        || train_split.eq_ignore_ascii_case(&selection_split)
    {
        return Err(CoreError::Config(
            "train-as-val rejected: selection_split and dev_split must be distinct from train_split",
        ));
    }
    if is_forbidden_selection_split(&train_split)
        || is_forbidden_selection_split(&dev_split)
        || is_forbidden_selection_split(&selection_split)
    {
        return Err(CoreError::Config(
            "sealed/blind/test split rejected in recovery recipe (dev-only selection required)",
        ));
    }
    if !selection_split.eq_ignore_ascii_case(&dev_split) {
        return Err(CoreError::Config(
            "recovery candidate selection MUST use dev_split exclusively",
        ));
    }

    let mut seeds = Vec::new();
    let mut seen_seeds = BTreeSet::new();
    if let Some(arr) = doc.get("seeds").and_then(DocValue::as_array) {
        for v in arr {
            let s =
                doc_as_u64(v).ok_or(CoreError::Config("recovery recipe seeds must be integers"))?;
            if !seen_seeds.insert(s) {
                return Err(CoreError::Config("duplicate seed in recovery recipe"));
            }
            seeds.push(s);
        }
    } else {
        seeds = vec![11, 23, 37];
    }
    if seeds.is_empty() {
        return Err(CoreError::Config("recovery recipe requires >= 1 seed"));
    }

    let mut schemes = Vec::new();
    let mut seen_schemes = BTreeSet::new();
    if let Some(arr) = doc.get("schemes").and_then(DocValue::as_array) {
        for v in arr {
            let s = v
                .as_str()
                .ok_or(CoreError::Config("recovery recipe schemes must be strings"))?;
            let parsed = RecoveryScheme::parse(s)?;
            if seen_schemes.insert(parsed) {
                schemes.push(parsed);
            }
        }
    } else {
        schemes = vec![
            RecoveryScheme::R0Unrecovered,
            RecoveryScheme::PruneOnly,
            RecoveryScheme::ShrinkOnly,
            RecoveryScheme::DualAxis,
            RecoveryScheme::RandomControl,
        ];
    }
    if schemes.is_empty() {
        return Err(CoreError::Config("recovery recipe requires >= 1 scheme"));
    }

    let require_controls = doc
        .get("require_controls")
        .and_then(DocValue::as_bool)
        .unwrap_or(true);
    if require_controls
        && (!schemes.contains(&RecoveryScheme::R0Unrecovered)
            || !schemes.contains(&RecoveryScheme::RandomControl))
    {
        return Err(CoreError::Config(
            "recovery recipe requires both r0_unrecovered and random_control baselines",
        ));
    }

    let max_protected_loss = doc
        .get("max_protected_loss")
        .and_then(DocValue::as_f64)
        .unwrap_or(1.50);
    if !max_protected_loss.is_finite() || max_protected_loss <= 0.0 {
        return Err(CoreError::Config(
            "max_protected_loss must be finite and positive",
        ));
    }
    let delivery_format = doc
        .get("delivery_format")
        .and_then(DocValue::as_str)
        .map(parse_delivery_format)
        .transpose()?
        .unwrap_or(DeliveryQuantFormat::Int8Symmetric);
    let lr = doc.get("lr").and_then(DocValue::as_f64).unwrap_or(0.35) as f32;
    if !lr.is_finite() || lr <= 0.0 {
        return Err(CoreError::Config("lr must be finite and positive"));
    }
    let temperature = doc
        .get("temperature")
        .and_then(DocValue::as_f64)
        .unwrap_or(1.0) as f32;
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(CoreError::Config("temperature must be finite and positive"));
    }
    let max_steps = doc
        .get("max_steps")
        .and_then(DocValue::as_usize)
        .unwrap_or_else(|| ((token_budget / 64).clamp(4, 32)) as usize);
    let projection_experiment = doc
        .get("projection_experiment")
        .and_then(DocValue::as_bool)
        .unwrap_or(false);
    let student_dim = doc
        .get("student_dim")
        .and_then(DocValue::as_usize)
        .map(|v| v.clamp(1, 256));
    let proj_vocab = doc
        .get("proj_vocab")
        .and_then(DocValue::as_usize)
        .map(|v| v.clamp(2, 512));
    let tokens_per_example = doc
        .get("tokens_per_example")
        .and_then(doc_as_u64)
        .unwrap_or(16)
        .clamp(1, 256);

    Ok(RecoveryRecipe {
        token_budget,
        seeds,
        schemes,
        train_split,
        dev_split,
        selection_split,
        max_protected_loss,
        delivery_format,
        lr,
        temperature,
        max_steps,
        student_dim,
        proj_vocab,
        projection_experiment,
        tokens_per_example,
        require_controls,
    })
}

fn digest_path_content_demo_only(path: &Path) -> CoreResult<String> {
    if !path.exists() {
        return Err(CoreError::IoError(format!(
            "missing input path: {}",
            path.display()
        )));
    }
    if path.is_file() {
        let bytes = fs::read(path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
        return Ok(sha256_hex(&bytes));
    }
    let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
    for entry in fs::read_dir(path)
        .map_err(|e| CoreError::IoError(format!("read_dir {}: {e}", path.display())))?
    {
        let entry = entry.map_err(|e| CoreError::IoError(format!("dir entry: {e}")))?;
        let p = entry.path();
        if p.is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            let data = fs::read(&p)
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", p.display())))?;
            entries.push((name, data));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut buf = Vec::new();
    for (name, data) in entries {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&data);
        buf.push(0);
    }
    if buf.is_empty() {
        buf.extend_from_slice(b"empty-dir-marker");
    }
    Ok(sha256_hex(&buf))
}

fn next_unit_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    bits * 2.0 - 1.0
}

fn build_synthetic_demo_problem(
    seed: u64,
    dim: usize,
    scheme: RecoveryScheme,
) -> SyntheticDemoProblem {
    let mut st = seed ^ 0xA407_5245_434F_5645_u64;
    let mut rand_vec =
        |scale: f32| -> Vec<f32> { (0..dim).map(|_| next_unit_f32(&mut st) * scale).collect() };

    let teacher_base = rand_vec(0.45);
    let teacher_down = rand_vec(0.60);
    let teacher_router = rand_vec(0.55);
    let teacher_lora = rand_vec(0.40);

    let mut roles = BTreeMap::new();
    roles.insert(ParamId(0), RecoveryTensorRole::QuantizedBaseWeight);
    roles.insert(ParamId(1), RecoveryTensorRole::DownProj);
    roles.insert(ParamId(2), RecoveryTensorRole::RouterCorrection);
    roles.insert(ParamId(3), RecoveryTensorRole::LoraAdapter);

    let mut teacher = BTreeMap::new();
    teacher.insert(ParamId(0), teacher_base.clone());
    teacher.insert(ParamId(1), teacher_down.clone());
    teacher.insert(ParamId(2), teacher_router.clone());
    teacher.insert(ParamId(3), teacher_lora.clone());

    let mut r0 = BTreeMap::new();
    r0.insert(ParamId(0), teacher_base);
    let perturb_scale = if scheme == RecoveryScheme::RandomControl {
        0.55_f32
    } else {
        0.35_f32
    };
    let mut pert_st = seed ^ 0x5052_554E_455F_3031_u64;
    let mut perturb = |src: &[f32], factor: f32| -> Vec<f32> {
        src.iter()
            .map(|&v| v + next_unit_f32(&mut pert_st) * factor)
            .collect()
    };
    r0.insert(ParamId(1), perturb(&teacher_down, perturb_scale));
    r0.insert(ParamId(2), perturb(&teacher_router, perturb_scale));
    r0.insert(ParamId(3), perturb(&teacher_lora, perturb_scale * 0.8));

    let mut dev_inputs = Vec::with_capacity(8);
    let mut protected_inputs = Vec::with_capacity(6);
    let mut data_st = seed ^ 0x4445_565F_4441_5441_u64;
    for _ in 0..8 {
        dev_inputs.push(
            (0..dim)
                .map(|_| next_unit_f32(&mut data_st) * 0.5)
                .collect(),
        );
    }
    for _ in 0..6 {
        protected_inputs.push(
            (0..dim)
                .map(|_| next_unit_f32(&mut data_st) * 0.35)
                .collect(),
        );
    }

    SyntheticDemoProblem {
        r0,
        roles,
        teacher,
        dev_inputs,
        protected_inputs,
    }
}

fn trainer_for_scheme(recipe: &RecoveryRecipe, scheme: RecoveryScheme) -> (RecoveryTrainer, f32) {
    let (stage, whitelist, grad_sign) = match scheme {
        RecoveryScheme::R0Unrecovered => (
            RecoveryStage::R0Unrecovered,
            RecoveryWhitelist::r0_empty(),
            1.0_f32,
        ),
        RecoveryScheme::PruneOnly => (
            RecoveryStage::R1ShortScreening,
            RecoveryWhitelist::r1_screening(true, false),
            1.0_f32,
        ),
        RecoveryScheme::ShrinkOnly => (
            RecoveryStage::R1ShortScreening,
            RecoveryWhitelist::r1_screening(false, true),
            1.0_f32,
        ),
        RecoveryScheme::DualAxis => (
            RecoveryStage::R2ExtendedRecovery,
            RecoveryWhitelist::r2_extended(true, false, false),
            1.0_f32,
        ),
        RecoveryScheme::RandomControl => (
            RecoveryStage::R1ShortScreening,
            RecoveryWhitelist::r1_screening(true, false),
            1.0_f32,
        ),
        RecoveryScheme::EmptyScheme => (
            RecoveryStage::R1ShortScreening,
            RecoveryWhitelist::r0_empty(),
            1.0_f32,
        ),
        RecoveryScheme::FailingScheme => (
            RecoveryStage::R1ShortScreening,
            RecoveryWhitelist::r1_screening(true, true),
            -1.0_f32,
        ),
    };
    let steps = if scheme == RecoveryScheme::RandomControl {
        (recipe.max_steps / 2).max(1)
    } else {
        recipe.max_steps
    };
    (
        RecoveryTrainer {
            stage,
            whitelist,
            delivery_format: recipe.delivery_format,
            max_protected_loss: recipe.max_protected_loss,
            early_stop_patience: 4,
            lr: recipe.lr,
            max_steps: steps,
        },
        grad_sign,
    )
}

fn prepare_real_scheme_student_weights(
    base_student: &BTreeMap<ParamId, Vec<f32>>,
    scheme: RecoveryScheme,
    seed: u64,
) -> BTreeMap<ParamId, Vec<f32>> {
    let mut w = base_student.clone();
    // Apply a tiny seed-specific perturbation ONLY on trainable parameters for RandomControl
    // (random baseline) or DualAxis adapter init; NEVER mutate ParamId(0) (QuantizedBaseWeight)
    // and NEVER touch R0Unrecovered!
    match scheme {
        RecoveryScheme::RandomControl => {
            let mut st = seed ^ 0x5241_4E44_4354_524C_u64;
            if let Some(down) = w.get_mut(&ParamId(1)) {
                for v in down.iter_mut() {
                    *v += next_unit_f32(&mut st) * 0.25;
                }
            }
        }
        RecoveryScheme::DualAxis => {
            let mut st = seed ^ 0x4455_414C_4158_4953_u64;
            if let Some(adapter) = w.get_mut(&ParamId(3)) {
                for v in adapter.iter_mut() {
                    *v += next_unit_f32(&mut st) * 1e-3;
                }
            }
        }
        _ => {}
    }
    w
}

fn render_seed_archive_json(rec: &SeedSchemeArchive) -> String {
    let mut s = String::from("{\n");
    s.push_str(&format!("  \"seed\": {},\n", rec.seed));
    s.push_str("  \"scheme\": ");
    write_escaped_str(&mut s, rec.scheme.as_str());
    s.push_str(",\n  \"provenance\": ");
    write_escaped_str(&mut s, provenance_str(rec.provenance));
    s.push_str(&format!(",\n  \"is_synthetic\": {},\n", rec.is_synthetic));
    s.push_str(&format!("  \"token_budget\": {},\n", rec.token_budget));
    s.push_str(&format!(
        "  \"tokens_processed\": {},\n",
        rec.tokens_processed
    ));
    s.push_str(&format!("  \"steps_executed\": {},\n", rec.steps_executed));
    s.push_str("  \"status\": ");
    write_escaped_str(&mut s, &rec.status);
    s.push_str(&format!(
        ",\n  \"fell_back_to_r0\": {},\n",
        rec.fell_back_to_r0
    ));
    s.push_str(&format!(
        "  \"is_reloaded_delivery_eval\": {},\n",
        rec.is_reloaded_delivery_eval
    ));
    s.push_str(&format!(
        "  \"r0_delivery_dev_kl\": {:.10},\n",
        rec.r0_delivery_dev_kl
    ));
    s.push_str(&format!(
        "  \"candidate_float_dev_kl\": {:.10},\n",
        rec.candidate_float_dev_kl
    ));
    s.push_str(&format!(
        "  \"candidate_delivery_dev_kl\": {:.10},\n",
        rec.candidate_delivery_dev_kl
    ));
    s.push_str(&format!(
        "  \"candidate_delivery_protected_loss\": {:.10},\n",
        rec.candidate_delivery_protected_loss
    ));
    s.push_str(&format!(
        "  \"selected_delivery_dev_kl\": {:.10},\n",
        rec.selected_delivery_dev_kl
    ));
    s.push_str(&format!(
        "  \"delivery_content_tag\": {},\n",
        rec.delivery_content_tag
    ));
    s.push_str("  \"selected_weights_sha256\": ");
    write_escaped_str(&mut s, &rec.selected_weights_sha256);
    s.push_str("\n}\n");
    s
}

/// Runs production real teacher-student KL recovery (`TV-07`):
/// - Strictly loads and validates REAL GGUF or HF SafeTensors models for `--student` and `--teacher`.
/// - Trains ONLY on `train_split` under fixed `token_budget` with exact softmax KL gradients.
/// - Evaluates and selects strictly on disjoint `dev_split` in reloaded delivery format via
///   deterministic `(dev_kl_bits, scheme, seed)` ordering (seed-order invariant!).
/// - Persists reloadable `selected_weights.tvrec` + `selected_weights.json` and verifies fresh-reload
///   KL recomputation against the teacher.
pub fn run_recovery_experiment(
    student_path: &Path,
    teacher_path: &Path,
    recipe_path: &Path,
    out_dir: &Path,
) -> CoreResult<RecoveryExperimentReport> {
    let recipe_raw = fs::read_to_string(recipe_path)
        .map_err(|e| CoreError::IoError(format!("read recipe {}: {e}", recipe_path.display())))?;
    let recipe_digest = sha256_hex(recipe_raw.as_bytes());
    let recipe = parse_recovery_recipe(&recipe_raw)?;

    // 1. Validate & load REAL model weights from student & teacher (rejects fake/text/corrupt!).
    //    Default mode (`projection_experiment == false`) performs full-tensor sequence recovery
    //    consuming 100% of every weight element (`unsampled_weight_elements == 0`).
    let (student, teacher) = load_recovery_model_pair(
        student_path,
        teacher_path,
        recipe.proj_vocab,
        recipe.student_dim,
        recipe.projection_experiment,
    )?;
    if student.content_sha256 == teacher.content_sha256 {
        return Err(CoreError::Config(
            "student unrecovered baseline cannot alias teacher artifact digest",
        ));
    }
    let recovery_scope = student.recovery_scope.clone();
    let total_weight_elements = student
        .total_weight_elements
        .saturating_add(teacher.total_weight_elements);
    let unsampled_weight_elements = student
        .unsampled_weight_elements
        .saturating_add(teacher.unsampled_weight_elements);

    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;

    // Canonical sorted seeds & schemes so reversing input order produces bit-identical results!
    let mut sorted_seeds = recipe.seeds.clone();
    sorted_seeds.sort_unstable();
    let mut sorted_schemes = recipe.schemes.clone();
    sorted_schemes.sort_unstable();

    // Compute canonical teacher dev logits digest directly from loaded teacher weights.
    let ref_dataset = build_real_recovery_dataset(
        &student,
        &recipe.train_split,
        &recipe.dev_split,
        sorted_seeds[0],
        recipe.tokens_per_example,
    )?;
    let mut teacher_logits_buf = Vec::new();
    for ex in &ref_dataset.dev_examples {
        let t_logits = eval_logit_projection(
            &teacher.extracted_params,
            &ex.input,
            ref_dataset.vocab_size,
            ref_dataset.input_dim,
        )?;
        for &v in &t_logits {
            teacher_logits_buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    let teacher_dev_logits_sha256 = sha256_hex(&teacher_logits_buf);

    let mut archives: Vec<SeedSchemeArchive> = Vec::new();
    let mut candidates: Vec<RecoveryCandidateRecord> = Vec::new();
    let mut tokens_processed_total = 0_u64;

    for &seed in &sorted_seeds {
        let seed_dir = out_dir.join("seeds").join(format!("seed_{seed}"));
        fs::create_dir_all(&seed_dir)
            .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", seed_dir.display())))?;

        let dataset = build_real_recovery_dataset(
            &student,
            &recipe.train_split,
            &recipe.dev_split,
            seed,
            recipe.tokens_per_example,
        )?;

        for &scheme in &sorted_schemes {
            let r0 = prepare_real_scheme_student_weights(&student.extracted_params, scheme, seed);
            let (trainer, grad_sign) = trainer_for_scheme(&recipe, scheme);
            let outcome = trainer.run_real_recovery_and_reload(
                &r0,
                &student.roles,
                Some(&teacher.extracted_params),
                &dataset,
                recipe.temperature,
                recipe.token_budget,
                grad_sign,
            )?;
            tokens_processed_total =
                tokens_processed_total.saturating_add(outcome.tokens_processed);

            let (_stage, fell_back) = select_real_recovery_candidate_on_delivery(
                &outcome.r0_delivery_eval,
                &outcome.candidate_delivery_eval,
                recipe.max_protected_loss,
                1e-9,
            )?;
            let is_fallback = fell_back || outcome.fell_back_to_r0;
            let status = if scheme == RecoveryScheme::R0Unrecovered {
                "baseline_r0".to_string()
            } else if scheme == RecoveryScheme::EmptyScheme {
                "empty_scheme_fallback_r0".to_string()
            } else if is_fallback {
                "failed_or_fallback_r0".to_string()
            } else {
                "improved_on_delivery_dev".to_string()
            };
            let selected_eval = if is_fallback {
                outcome.r0_delivery_eval.clone()
            } else {
                outcome.candidate_delivery_eval.clone()
            };
            let w_sha = weights_sha256_hex(&outcome.selected_weights);
            let rel_path = format!("seeds/seed_{seed}/{}.json", scheme.as_str());
            let rec = SeedSchemeArchive {
                seed,
                scheme,
                token_budget: recipe.token_budget,
                tokens_processed: outcome.tokens_processed,
                steps_executed: outcome.steps_executed,
                status,
                provenance: RecoveryMeasurementProvenance::RealTeacherStudentKl,
                is_synthetic: false,
                fell_back_to_r0: is_fallback,
                is_reloaded_delivery_eval: outcome
                    .candidate_delivery_eval
                    .is_reloaded_delivery_eval,
                r0_delivery_dev_kl: outcome.r0_delivery_eval.dev_kl_to_teacher,
                candidate_float_dev_kl: outcome.candidate_float_eval.dev_kl_to_teacher,
                candidate_delivery_dev_kl: outcome.candidate_delivery_eval.dev_kl_to_teacher,
                candidate_delivery_protected_loss: outcome
                    .candidate_delivery_eval
                    .protected_domain_loss,
                selected_delivery_dev_kl: selected_eval.dev_kl_to_teacher,
                delivery_content_tag: selected_eval.delivery_content_tag,
                selected_weights_sha256: w_sha,
                archive_path: rel_path.clone(),
            };
            fs::write(out_dir.join(&rel_path), render_seed_archive_json(&rec))
                .map_err(|e| CoreError::IoError(format!("write {rel_path}: {e}")))?;

            let eligible = scheme != RecoveryScheme::FailingScheme
                && scheme != RecoveryScheme::EmptyScheme
                && selected_eval.protected_domain_loss <= recipe.max_protected_loss;
            candidates.push(RecoveryCandidateRecord {
                scheme_name: scheme.as_str().to_string(),
                seed,
                is_r0_baseline: scheme == RecoveryScheme::R0Unrecovered,
                eligible,
                fell_back_to_r0: is_fallback,
                delivery_eval: selected_eval,
                selected_weights: outcome.selected_weights,
            });
            archives.push(rec);
        }
    }

    let scheme_aggregates = aggregate_schemes(&archives, recipe.max_protected_loss);
    let winner = select_best_recovery_candidate_deterministic(&candidates, true)?;
    let selected_scheme = RecoveryScheme::parse(&winner.scheme_name)?;
    let selected_seed = winner.seed;
    let fell_back_to_r0 =
        selected_scheme == RecoveryScheme::R0Unrecovered || winner.fell_back_to_r0;
    let selected_delivery_dev_kl = winner.delivery_eval.dev_kl_to_teacher;

    // Persist reloadable selected weights (.tvrec + .json) and verify fresh reload KL recomputation!
    let snapshot = SelectedRecoveryWeightsSnapshot {
        vocab_size: student.proj_vocab,
        input_dim: student.proj_dim,
        temperature: recipe.temperature,
        delivery_format: recipe.delivery_format,
        provenance: RecoveryMeasurementProvenance::RealTeacherStudentKl,
        is_synthetic: false,
        selected_scheme: selected_scheme.as_str().to_string(),
        selected_seed,
        student_sha256: student.content_sha256.clone(),
        teacher_sha256: teacher.content_sha256.clone(),
        dev_kl_to_teacher: selected_delivery_dev_kl,
        params: winner.selected_weights.clone(),
    };
    let selected_weights_path = out_dir.join("selected_weights.tvrec");
    let selected_weights_sha256 = snapshot.save_atomic(&selected_weights_path)?;
    let selected_weights_json_path = out_dir.join("selected_weights.json");
    let selected_weights_json = snapshot.to_json_string();
    let selected_weights_json_sha256 = write_bytes_atomic(
        &selected_weights_json_path,
        selected_weights_json.as_bytes(),
    )?;

    // Fresh reload from disk & recompute exact dev KL against real teacher weights!
    let reloaded_snap = SelectedRecoveryWeightsSnapshot::load_from_path(&selected_weights_path)?;
    let (reloaded_delivery_dev_kl, _) = eval_real_recovery_kl(
        &reloaded_snap.params,
        Some(&teacher.extracted_params),
        &ref_dataset.dev_examples,
        ref_dataset.vocab_size,
        ref_dataset.input_dim,
        recipe.temperature,
    )?;
    if (reloaded_delivery_dev_kl - selected_delivery_dev_kl).abs() > 1e-8 {
        return Err(CoreError::ArtifactVerify(
            "fresh reload of selected_weights.tvrec disagreed with selected dev KL",
        ));
    }

    let summary = render_recovery_summary_json(&SummaryRenderArgs {
        unrecovered_digest: &student.content_sha256,
        teacher_digest: &teacher.content_sha256,
        student_tokenizer_sha256: &student.tokenizer_sha256,
        teacher_tokenizer_sha256: &teacher.tokenizer_sha256,
        teacher_dev_logits_sha256: &teacher_dev_logits_sha256,
        recipe_digest: &recipe_digest,
        provenance: RecoveryMeasurementProvenance::RealTeacherStudentKl,
        is_synthetic: false,
        recovery_scope: &recovery_scope,
        eval_vocab_size: student.proj_vocab,
        eval_hidden_dim: student.proj_dim,
        model_vocab_size: student.vocab_size,
        model_hidden_dim: student.hidden_dim,
        total_weight_elements,
        unsampled_weight_elements,
        recipe: &recipe,
        sorted_seeds: &sorted_seeds,
        tokens_processed_total,
        selected_scheme,
        selected_seed,
        selected_delivery_dev_kl,
        reloaded_delivery_dev_kl,
        fell_back_to_r0,
        selected_weights_sha256: &selected_weights_sha256,
        selected_weights_json_sha256: &selected_weights_json_sha256,
        scheme_aggregates: &scheme_aggregates,
        archives: &archives,
    });
    let summary_path = out_dir.join("recovery_summary.json");
    let summary_sha256 = write_bytes_atomic(&summary_path, summary.as_bytes())?;
    let digest_manifest = format!(
        "{summary_sha256}  recovery_summary.json\n{selected_weights_sha256}  selected_weights.tvrec\n{selected_weights_json_sha256}  selected_weights.json\n"
    );
    write_bytes_atomic(
        &out_dir.join("recovery_digest.sha256"),
        digest_manifest.as_bytes(),
    )?;

    Ok(RecoveryExperimentReport {
        unrecovered_digest: student.content_sha256,
        teacher_digest: teacher.content_sha256,
        student_tokenizer_sha256: student.tokenizer_sha256,
        teacher_tokenizer_sha256: teacher.tokenizer_sha256,
        teacher_dev_logits_sha256,
        recipe_digest,
        provenance: RecoveryMeasurementProvenance::RealTeacherStudentKl,
        is_synthetic: false,
        recovery_scope,
        eval_vocab_size: student.proj_vocab,
        eval_hidden_dim: student.proj_dim,
        model_vocab_size: student.vocab_size,
        model_hidden_dim: student.hidden_dim,
        total_weight_elements,
        unsampled_weight_elements,
        token_budget: recipe.token_budget,
        tokens_processed_total,
        seeds: sorted_seeds,
        train_split: recipe.train_split,
        dev_split: recipe.dev_split,
        selection_split: recipe.selection_split,
        selected_scheme,
        selected_seed,
        selected_delivery_dev_kl,
        reloaded_delivery_dev_kl,
        fell_back_to_r0,
        archives,
        scheme_aggregates,
        selected_weights_path,
        selected_weights_sha256,
        selected_weights_json_path,
        selected_weights_json_sha256,
        summary_path,
        summary_sha256,
    })
}

/// Explicit `--demo` synthetic linear-MSE recovery path (`TV-07`).
/// Always tagged `provenance: "synthetic_demo"` and `is_synthetic: true`; NEVER eligible for
/// `real_measured` or `research_ready` A->B handoff!
pub fn run_recovery_experiment_demo(
    student_path: &Path,
    teacher_path: &Path,
    recipe_path: &Path,
    out_dir: &Path,
) -> CoreResult<RecoveryExperimentReport> {
    let unrecovered_digest = digest_path_content_demo_only(student_path)?;
    let teacher_digest = digest_path_content_demo_only(teacher_path)?;
    if unrecovered_digest == teacher_digest {
        return Err(CoreError::Config(
            "student unrecovered baseline cannot alias teacher artifact digest",
        ));
    }
    let recipe_raw = fs::read_to_string(recipe_path)
        .map_err(|e| CoreError::IoError(format!("read recipe {}: {e}", recipe_path.display())))?;
    let recipe_digest = sha256_hex(recipe_raw.as_bytes());
    let recipe = parse_recovery_recipe(&recipe_raw)?;

    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;

    let mut sorted_seeds = recipe.seeds.clone();
    sorted_seeds.sort_unstable();
    let mut sorted_schemes = recipe.schemes.clone();
    sorted_schemes.sort_unstable();

    let mut archives = Vec::new();
    let mut candidates = Vec::new();

    for &seed in &sorted_seeds {
        let seed_dir = out_dir.join("seeds").join(format!("seed_{seed}"));
        fs::create_dir_all(&seed_dir)
            .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", seed_dir.display())))?;

        let demo_dim = recipe.student_dim.unwrap_or(8).clamp(4, 32);
        for &scheme in &sorted_schemes {
            let prob = build_synthetic_demo_problem(seed, demo_dim, scheme);
            let (trainer, grad_sign) = trainer_for_scheme(&recipe, scheme);
            let outcome = trainer.run_synthetic_demo_and_reload(
                &prob.r0,
                &prob.roles,
                &prob.teacher,
                &prob.dev_inputs,
                &prob.protected_inputs,
                grad_sign,
            )?;
            let (_stage, fell_back) = select_recovery_candidate_on_delivery(
                &outcome.r0_delivery_eval,
                &outcome.candidate_delivery_eval,
                recipe.max_protected_loss,
                1e-9,
            )?;
            let is_fallback = fell_back || outcome.fell_back_to_r0;
            let status = if scheme == RecoveryScheme::R0Unrecovered {
                "baseline_r0".to_string()
            } else if scheme == RecoveryScheme::EmptyScheme {
                "empty_scheme_fallback_r0".to_string()
            } else if is_fallback {
                "failed_or_fallback_r0".to_string()
            } else {
                "synthetic_demo_improved".to_string()
            };
            let selected_eval = if is_fallback {
                outcome.r0_delivery_eval.clone()
            } else {
                outcome.candidate_delivery_eval.clone()
            };
            let w_sha = weights_sha256_hex(&outcome.selected_weights);
            let rel_path = format!("seeds/seed_{seed}/{}.json", scheme.as_str());
            let rec = SeedSchemeArchive {
                seed,
                scheme,
                token_budget: recipe.token_budget,
                tokens_processed: 0,
                steps_executed: outcome.steps_executed,
                status,
                provenance: RecoveryMeasurementProvenance::SyntheticDemo,
                is_synthetic: true,
                fell_back_to_r0: is_fallback,
                is_reloaded_delivery_eval: outcome
                    .candidate_delivery_eval
                    .is_reloaded_delivery_eval,
                r0_delivery_dev_kl: outcome.r0_delivery_eval.dev_kl_to_teacher,
                candidate_float_dev_kl: outcome.candidate_float_eval.dev_kl_to_teacher,
                candidate_delivery_dev_kl: outcome.candidate_delivery_eval.dev_kl_to_teacher,
                candidate_delivery_protected_loss: outcome
                    .candidate_delivery_eval
                    .protected_domain_loss,
                selected_delivery_dev_kl: selected_eval.dev_kl_to_teacher,
                delivery_content_tag: selected_eval.delivery_content_tag,
                selected_weights_sha256: w_sha,
                archive_path: rel_path.clone(),
            };
            fs::write(out_dir.join(&rel_path), render_seed_archive_json(&rec))
                .map_err(|e| CoreError::IoError(format!("write {rel_path}: {e}")))?;
            let eligible = scheme != RecoveryScheme::FailingScheme
                && scheme != RecoveryScheme::EmptyScheme
                && selected_eval.protected_domain_loss <= recipe.max_protected_loss;
            candidates.push(RecoveryCandidateRecord {
                scheme_name: scheme.as_str().to_string(),
                seed,
                is_r0_baseline: scheme == RecoveryScheme::R0Unrecovered,
                eligible,
                fell_back_to_r0: is_fallback,
                delivery_eval: selected_eval,
                selected_weights: outcome.selected_weights,
            });
            archives.push(rec);
        }
    }

    let scheme_aggregates = aggregate_schemes(&archives, recipe.max_protected_loss);
    let winner = select_best_recovery_candidate_deterministic(&candidates, false)?;
    let selected_scheme = RecoveryScheme::parse(&winner.scheme_name)?;
    let selected_seed = winner.seed;
    let fell_back_to_r0 =
        selected_scheme == RecoveryScheme::R0Unrecovered || winner.fell_back_to_r0;
    let selected_delivery_dev_kl = winner.delivery_eval.dev_kl_to_teacher;

    let demo_dim = recipe.student_dim.unwrap_or(8).clamp(4, 32);
    let snapshot = SelectedRecoveryWeightsSnapshot {
        vocab_size: 2,
        input_dim: demo_dim,
        temperature: recipe.temperature,
        delivery_format: recipe.delivery_format,
        provenance: RecoveryMeasurementProvenance::SyntheticDemo,
        is_synthetic: true,
        selected_scheme: selected_scheme.as_str().to_string(),
        selected_seed,
        student_sha256: unrecovered_digest.clone(),
        teacher_sha256: teacher_digest.clone(),
        dev_kl_to_teacher: selected_delivery_dev_kl,
        params: winner.selected_weights.clone(),
    };
    let selected_weights_path = out_dir.join("selected_weights.tvrec");
    let selected_weights_sha256 = snapshot.save_atomic(&selected_weights_path)?;
    let selected_weights_json_path = out_dir.join("selected_weights.json");
    let selected_weights_json_sha256 = write_bytes_atomic(
        &selected_weights_json_path,
        snapshot.to_json_string().as_bytes(),
    )?;

    let demo_tok = sha256_hex(b"synthetic-demo-tokenizer-unverified");
    let demo_logits = sha256_hex(b"synthetic-demo-no-real-teacher-logits");
    let summary = render_recovery_summary_json(&SummaryRenderArgs {
        unrecovered_digest: &unrecovered_digest,
        teacher_digest: &teacher_digest,
        student_tokenizer_sha256: &demo_tok,
        teacher_tokenizer_sha256: &demo_tok,
        teacher_dev_logits_sha256: &demo_logits,
        recipe_digest: &recipe_digest,
        provenance: RecoveryMeasurementProvenance::SyntheticDemo,
        is_synthetic: true,
        recovery_scope: "synthetic_demo",
        eval_vocab_size: 2,
        eval_hidden_dim: demo_dim,
        model_vocab_size: 2,
        model_hidden_dim: demo_dim,
        total_weight_elements: 0,
        unsampled_weight_elements: 0,
        recipe: &recipe,
        sorted_seeds: &sorted_seeds,
        tokens_processed_total: 0,
        selected_scheme,
        selected_seed,
        selected_delivery_dev_kl,
        reloaded_delivery_dev_kl: selected_delivery_dev_kl,
        fell_back_to_r0,
        selected_weights_sha256: &selected_weights_sha256,
        selected_weights_json_sha256: &selected_weights_json_sha256,
        scheme_aggregates: &scheme_aggregates,
        archives: &archives,
    });
    let summary_path = out_dir.join("recovery_summary.json");
    let summary_sha256 = write_bytes_atomic(&summary_path, summary.as_bytes())?;
    let digest_manifest = format!(
        "{summary_sha256}  recovery_summary.json\n{selected_weights_sha256}  selected_weights.tvrec\n{selected_weights_json_sha256}  selected_weights.json\n"
    );
    write_bytes_atomic(
        &out_dir.join("recovery_digest.sha256"),
        digest_manifest.as_bytes(),
    )?;

    Ok(RecoveryExperimentReport {
        unrecovered_digest,
        teacher_digest,
        student_tokenizer_sha256: demo_tok.clone(),
        teacher_tokenizer_sha256: demo_tok,
        teacher_dev_logits_sha256: demo_logits,
        recipe_digest,
        provenance: RecoveryMeasurementProvenance::SyntheticDemo,
        is_synthetic: true,
        recovery_scope: "synthetic_demo".to_string(),
        eval_vocab_size: 2,
        eval_hidden_dim: demo_dim,
        model_vocab_size: 2,
        model_hidden_dim: demo_dim,
        total_weight_elements: 0,
        unsampled_weight_elements: 0,
        token_budget: recipe.token_budget,
        tokens_processed_total: 0,
        seeds: sorted_seeds,
        train_split: recipe.train_split,
        dev_split: recipe.dev_split,
        selection_split: recipe.selection_split,
        selected_scheme,
        selected_seed,
        selected_delivery_dev_kl,
        reloaded_delivery_dev_kl: selected_delivery_dev_kl,
        fell_back_to_r0,
        archives,
        scheme_aggregates,
        selected_weights_path,
        selected_weights_sha256,
        selected_weights_json_path,
        selected_weights_json_sha256,
        summary_path,
        summary_sha256,
    })
}

/// Reloads `selected_weights.tvrec` from a recovery output directory in a fresh context and
/// recomputes the exact real teacher-student KL on the canonical dev split (`TV-07`).
pub fn reload_and_recompute_recovery_dev_kl(
    run_dir: &Path,
    student_path: &Path,
    teacher_path: &Path,
    recipe_path: &Path,
) -> CoreResult<(f64, SelectedRecoveryWeightsSnapshot)> {
    let recipe_raw = fs::read_to_string(recipe_path)
        .map_err(|e| CoreError::IoError(format!("read recipe {}: {e}", recipe_path.display())))?;
    let recipe = parse_recovery_recipe(&recipe_raw)?;
    let (student, teacher) = load_recovery_model_pair(
        student_path,
        teacher_path,
        recipe.proj_vocab,
        recipe.student_dim,
        recipe.projection_experiment,
    )?;
    let snap =
        SelectedRecoveryWeightsSnapshot::load_from_path(&run_dir.join("selected_weights.tvrec"))?;
    if snap.is_synthetic || snap.provenance != RecoveryMeasurementProvenance::RealTeacherStudentKl {
        return Err(CoreError::Config(
            "cannot verify real teacher-student KL on a synthetic_demo recovery snapshot",
        ));
    }
    let ds = build_real_recovery_dataset(
        &student,
        &recipe.train_split,
        &recipe.dev_split,
        snap.selected_seed,
        recipe.tokens_per_example,
    )?;
    let (kl, _) = eval_real_recovery_kl(
        &snap.params,
        Some(&teacher.extracted_params),
        &ds.dev_examples,
        ds.vocab_size,
        ds.input_dim,
        snap.temperature,
    )?;
    Ok((kl, snap))
}

fn aggregate_schemes(
    archives: &[SeedSchemeArchive],
    max_protected_loss: f64,
) -> Vec<SchemeAggregate> {
    let mut by_scheme: BTreeMap<RecoveryScheme, Vec<&SeedSchemeArchive>> = BTreeMap::new();
    for rec in archives {
        by_scheme.entry(rec.scheme).or_default().push(rec);
    }
    let mut out = Vec::new();
    for (&scheme, list) in &by_scheme {
        let n = list.len().max(1) as f64;
        let mean_kl = list.iter().map(|r| r.selected_delivery_dev_kl).sum::<f64>() / n;
        let worst_kl = list
            .iter()
            .map(|r| r.selected_delivery_dev_kl)
            .fold(0.0_f64, f64::max);
        let mean_prot = list
            .iter()
            .map(|r| r.candidate_delivery_protected_loss)
            .sum::<f64>()
            / n;
        let worst_prot = list
            .iter()
            .map(|r| r.candidate_delivery_protected_loss)
            .fold(0.0_f64, f64::max);
        let failed = list.iter().filter(|r| r.fell_back_to_r0).count();
        let eligible = scheme != RecoveryScheme::FailingScheme
            && scheme != RecoveryScheme::EmptyScheme
            && worst_prot <= max_protected_loss;
        out.push(SchemeAggregate {
            scheme,
            seed_count: list.len(),
            failed_or_fallback_seeds: failed,
            mean_delivery_dev_kl: mean_kl,
            worst_delivery_dev_kl: worst_kl,
            mean_protected_loss: mean_prot,
            worst_protected_loss: worst_prot,
            eligible_winner: eligible,
        });
    }
    out
}

struct SummaryRenderArgs<'a> {
    unrecovered_digest: &'a str,
    teacher_digest: &'a str,
    student_tokenizer_sha256: &'a str,
    teacher_tokenizer_sha256: &'a str,
    teacher_dev_logits_sha256: &'a str,
    recipe_digest: &'a str,
    provenance: RecoveryMeasurementProvenance,
    is_synthetic: bool,
    recovery_scope: &'a str,
    eval_vocab_size: usize,
    eval_hidden_dim: usize,
    model_vocab_size: usize,
    model_hidden_dim: usize,
    total_weight_elements: u64,
    unsampled_weight_elements: u64,
    recipe: &'a RecoveryRecipe,
    sorted_seeds: &'a [u64],
    tokens_processed_total: u64,
    selected_scheme: RecoveryScheme,
    selected_seed: u64,
    selected_delivery_dev_kl: f64,
    reloaded_delivery_dev_kl: f64,
    fell_back_to_r0: bool,
    selected_weights_sha256: &'a str,
    selected_weights_json_sha256: &'a str,
    scheme_aggregates: &'a [SchemeAggregate],
    archives: &'a [SeedSchemeArchive],
}

fn render_recovery_summary_json(a: &SummaryRenderArgs<'_>) -> String {
    let mut s = String::from("{\n");
    s.push_str("  \"schema\": \"tv-recovery-summary/v1\",\n");
    s.push_str("  \"provenance\": ");
    write_escaped_str(&mut s, provenance_str(a.provenance));
    s.push_str(&format!(",\n  \"is_synthetic\": {},\n", a.is_synthetic));
    s.push_str("  \"recovery_scope\": ");
    write_escaped_str(&mut s, a.recovery_scope);
    s.push_str(&format!(
        ",\n  \"eval_vocab_size\": {},\n  \"eval_hidden_dim\": {},\n  \"model_vocab_size\": {},\n  \"model_hidden_dim\": {},\n  \"total_weight_elements\": {},\n  \"unsampled_weight_elements\": {},\n",
        a.eval_vocab_size,
        a.eval_hidden_dim,
        a.model_vocab_size,
        a.model_hidden_dim,
        a.total_weight_elements,
        a.unsampled_weight_elements
    ));
    s.push_str("  \"unrecovered_digest\": ");
    write_escaped_str(&mut s, a.unrecovered_digest);
    s.push_str(",\n  \"teacher_digest\": ");
    write_escaped_str(&mut s, a.teacher_digest);
    s.push_str(",\n  \"student_tokenizer_sha256\": ");
    write_escaped_str(&mut s, a.student_tokenizer_sha256);
    s.push_str(",\n  \"teacher_tokenizer_sha256\": ");
    write_escaped_str(&mut s, a.teacher_tokenizer_sha256);
    s.push_str(",\n  \"teacher_dev_logits_sha256\": ");
    write_escaped_str(&mut s, a.teacher_dev_logits_sha256);
    s.push_str(",\n  \"recipe_digest\": ");
    write_escaped_str(&mut s, a.recipe_digest);
    s.push_str(&format!(
        ",\n  \"token_budget\": {},\n",
        a.recipe.token_budget
    ));
    s.push_str(&format!(
        "  \"tokens_processed_total\": {},\n",
        a.tokens_processed_total
    ));
    s.push_str("  \"delivery_format\": ");
    write_escaped_str(&mut s, delivery_format_str(a.recipe.delivery_format));
    s.push_str(",\n  \"train_split\": ");
    write_escaped_str(&mut s, &a.recipe.train_split);
    s.push_str(",\n  \"dev_split\": ");
    write_escaped_str(&mut s, &a.recipe.dev_split);
    s.push_str(",\n  \"selection_split\": ");
    write_escaped_str(&mut s, &a.recipe.selection_split);
    s.push_str(",\n  \"selection_eval_kind\": \"reloaded_delivery_dev\",\n");
    s.push_str("  \"selected_scheme\": ");
    write_escaped_str(&mut s, a.selected_scheme.as_str());
    s.push_str(&format!(",\n  \"selected_seed\": {},\n", a.selected_seed));
    s.push_str(&format!(
        "  \"selected_delivery_dev_kl\": {:.10},\n",
        a.selected_delivery_dev_kl
    ));
    s.push_str(&format!(
        "  \"reloaded_delivery_dev_kl\": {:.10},\n",
        a.reloaded_delivery_dev_kl
    ));
    s.push_str(&format!("  \"fell_back_to_r0\": {},\n", a.fell_back_to_r0));
    s.push_str("  \"selected_weights_file\": \"selected_weights.tvrec\",\n");
    s.push_str("  \"selected_weights_sha256\": ");
    write_escaped_str(&mut s, a.selected_weights_sha256);
    s.push_str(",\n  \"selected_weights_json_file\": \"selected_weights.json\",\n");
    s.push_str("  \"selected_weights_json_sha256\": ");
    write_escaped_str(&mut s, a.selected_weights_json_sha256);
    s.push_str(&format!(",\n  \"archived_runs\": {},\n", a.archives.len()));
    s.push_str("  \"seeds\": [");
    for (i, sd) in a.sorted_seeds.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&sd.to_string());
    }
    s.push_str("],\n  \"scheme_aggregates\": [\n");
    for (i, agg) in a.scheme_aggregates.iter().enumerate() {
        if i > 0 {
            s.push_str(",\n");
        }
        s.push_str(&format!(
            "    {{\"scheme\": \"{}\", \"seed_count\": {}, \"failed_or_fallback_seeds\": {}, \"mean_delivery_dev_kl\": {:.10}, \"worst_delivery_dev_kl\": {:.10}, \"mean_protected_loss\": {:.10}, \"worst_protected_loss\": {:.10}, \"eligible_winner\": {}}}",
            agg.scheme.as_str(),
            agg.seed_count,
            agg.failed_or_fallback_seeds,
            agg.mean_delivery_dev_kl,
            agg.worst_delivery_dev_kl,
            agg.mean_protected_loss,
            agg.worst_protected_loss,
            agg.eligible_winner,
        ));
    }
    s.push_str("\n  ],\n  \"archived_files\": [");
    for (i, rec) in a.archives.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        write_escaped_str(&mut s, &rec.archive_path);
    }
    s.push_str("]\n}\n");
    s
}

/// CLI entrypoint for `tv-train recover --student <path> --teacher <path> --recipe <path> --out <dir> [--demo]`.
pub fn run_recover_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &["--student", "--teacher", "--recipe", "--out"],
        &["--demo"],
    )?;
    let student = extract_flag(args, "--student")?.ok_or(CoreError::Config(
        "tv-train recover requires --student <path>",
    ))?;
    let teacher = extract_flag(args, "--teacher")?.ok_or(CoreError::Config(
        "tv-train recover requires --teacher <path>",
    ))?;
    let recipe = extract_flag(args, "--recipe")?.ok_or(CoreError::Config(
        "tv-train recover requires --recipe <path>",
    ))?;
    let out = extract_flag(args, "--out")?
        .ok_or(CoreError::Config("tv-train recover requires --out <dir>"))?;
    let rep = if has_flag(args, "--demo") {
        run_recovery_experiment_demo(
            Path::new(student),
            Path::new(teacher),
            Path::new(recipe),
            Path::new(out),
        )?
    } else {
        run_recovery_experiment(
            Path::new(student),
            Path::new(teacher),
            Path::new(recipe),
            Path::new(out),
        )?
    };
    Ok(format!(
        "tv-train recover: provenance={} scope={} unsampled={} is_synthetic={} selected={} seed={} dev_kl={:.6} fell_back_to_r0={} seeds={} archived={} token_budget={} tokens_processed={} weights_sha256={} summary_sha256={} out={}",
        provenance_str(rep.provenance),
        rep.recovery_scope,
        rep.unsampled_weight_elements,
        rep.is_synthetic,
        rep.selected_scheme.as_str(),
        rep.selected_seed,
        rep.selected_delivery_dev_kl,
        rep.fell_back_to_r0,
        rep.seeds.len(),
        rep.archives.len(),
        rep.token_budget,
        rep.tokens_processed_total,
        &rep.selected_weights_sha256[..12],
        &rep.summary_sha256[..12],
        rep.summary_path.display()
    ))
}

pub(crate) fn extract_flag<'a>(args: &'a [String], flag: &str) -> CoreResult<Option<&'a str>> {
    for i in 0..args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or(CoreError::Config("missing flag value"))?;
            return Ok(Some(val.as_str()));
        }
    }
    Ok(None)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
#[path = "recover_cli_tests.rs"]
mod tests;
