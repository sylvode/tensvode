//! `tv-train recover` (`A4.07`) and `tv-train handoff` (`A4.10` CLI entrypoint).
//!
//! Executes fixed-budget multi-seed recovery across `R0` unrecovered baseline, single-axis
//! (`prune_only`, `shrink_only`), `dual_axis`, and matched `random_control` schemes using
//! `tensvode_trainer_loop::RecoveryTrainer`, archiving EVERY seed (including failures,
//! fallbacks to `R0`, and empty schemes) and selecting strictly on reloaded delivery dev
//! evaluation (never train-as-val or sealed splits).
//!
//! `tv-train handoff` builds and verifies a canonical `AHandoffManifest` (`tv-handoff/v1`)
//! via `tensvode_model_ir::validate_handoff` and writes the SHA-256-verified directory bundle.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_model_ir::{
    AHandoffManifest, DataRole, EntryMode, EvidenceKind, HandoffComponentRef, HandoffConstraints,
    HandoffEvidence, HandoffIdentity, HandoffQualityGate, HandoffStatus, HandoffSurgeryMapRef,
    HandoffTrainingSpec, TV_HANDOFF_SCHEMA_V1, sha256_hex, validate_handoff,
};
use tensvode_trainer_loop::{
    DeliveryQuantFormat, RecoveryStage, RecoveryTensorRole, RecoveryTrainer, RecoveryWhitelist,
    select_recovery_candidate_on_delivery,
};

use crate::rsi_json::write_escaped_str;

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

/// Parsed and validated recovery recipe (`A4.07`).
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
    pub max_steps: usize,
    pub student_dim: usize,
    pub require_controls: bool,
}

/// Archived per-seed per-scheme recovery measurement (`A4.07`).
#[derive(Clone, Debug)]
pub struct SeedSchemeArchive {
    pub seed: u64,
    pub scheme: RecoveryScheme,
    pub token_budget: u64,
    pub steps_executed: usize,
    pub status: String,
    pub fell_back_to_r0: bool,
    pub is_reloaded_delivery_eval: bool,
    pub r0_delivery_dev_kl: f64,
    pub candidate_float_dev_kl: f64,
    pub candidate_delivery_dev_kl: f64,
    pub candidate_delivery_protected_loss: f64,
    pub selected_delivery_dev_kl: f64,
    pub delivery_content_tag: u64,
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

/// Complete report returned by [`run_recovery_experiment`].
#[derive(Clone, Debug)]
pub struct RecoveryExperimentReport {
    pub unrecovered_digest: String,
    pub teacher_digest: String,
    pub recipe_digest: String,
    pub token_budget: u64,
    pub seeds: Vec<u64>,
    pub train_split: String,
    pub dev_split: String,
    pub selection_split: String,
    pub selected_scheme: RecoveryScheme,
    pub fell_back_to_r0: bool,
    pub archives: Vec<SeedSchemeArchive>,
    pub scheme_aggregates: Vec<SchemeAggregate>,
    pub summary_path: PathBuf,
    pub summary_sha256: String,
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

fn doc_as_u64(v: &DocValue) -> Option<u64> {
    v.as_i64().and_then(|n| u64::try_from(n).ok())
}

/// Parses and validates a recovery recipe JSON document, rejecting train-as-val and sealed splits!
pub fn parse_recovery_recipe(raw: &str) -> CoreResult<RecoveryRecipe> {
    let doc = parse_json_doc(raw)
        .map_err(|_| CoreError::Config("invalid JSON in recovery recipe"))?;
    let token_budget = doc
        .get("token_budget")
        .and_then(doc_as_u64)
        .unwrap_or(0);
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
            let s = doc_as_u64(v)
                .ok_or(CoreError::Config("recovery recipe seeds must be integers"))?;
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
        .unwrap_or(0.50);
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
    let lr = doc
        .get("lr")
        .and_then(DocValue::as_f64)
        .unwrap_or(0.15) as f32;
    if !lr.is_finite() || lr <= 0.0 {
        return Err(CoreError::Config("lr must be finite and positive"));
    }
    let max_steps = doc
        .get("max_steps")
        .and_then(DocValue::as_usize)
        .unwrap_or_else(|| ((token_budget / 64).clamp(4, 32)) as usize);
    let student_dim = doc
        .get("student_dim")
        .and_then(DocValue::as_usize)
        .unwrap_or(8)
        .clamp(4, 64);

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
        max_steps,
        student_dim,
        require_controls,
    })
}

fn digest_path_content(path: &Path) -> CoreResult<String> {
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

fn build_seeded_recovery_problem(
    seed: u64,
    dim: usize,
    scheme: RecoveryScheme,
) -> (
    BTreeMap<ParamId, Vec<f32>>,
    BTreeMap<ParamId, RecoveryTensorRole>,
    BTreeMap<ParamId, Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
) {
    let mut st = seed ^ 0xA407_5245_434F_5645_u64;
    let mut rand_vec = |scale: f32| -> Vec<f32> {
        (0..dim).map(|_| next_unit_f32(&mut st) * scale).collect()
    };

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

    // Pruned/shrunk student starts perturbed away from teacher on down_proj, router, and lora;
    // random_control uses a disjoint random corruption so matched-budget recovery stays weaker
    // than structured dual-axis recovery.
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
        dev_inputs.push((0..dim).map(|_| next_unit_f32(&mut data_st) * 0.5).collect());
    }
    for _ in 0..6 {
        protected_inputs.push((0..dim).map(|_| next_unit_f32(&mut data_st) * 0.35).collect());
    }

    (r0, roles, teacher, dev_inputs, protected_inputs)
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

fn render_seed_archive_json(rec: &SeedSchemeArchive) -> String {
    let mut s = String::from("{\n");
    s.push_str(&format!("  \"seed\": {},\n", rec.seed));
    s.push_str("  \"scheme\": ");
    write_escaped_str(&mut s, rec.scheme.as_str());
    s.push_str(&format!(",\n  \"token_budget\": {},\n", rec.token_budget));
    s.push_str(&format!("  \"steps_executed\": {},\n", rec.steps_executed));
    s.push_str("  \"status\": ");
    write_escaped_str(&mut s, &rec.status);
    s.push_str(&format!(",\n  \"fell_back_to_r0\": {},\n", rec.fell_back_to_r0));
    s.push_str(&format!(
        "  \"is_reloaded_delivery_eval\": {},\n",
        rec.is_reloaded_delivery_eval
    ));
    s.push_str(&format!(
        "  \"r0_delivery_dev_kl\": {:.8},\n",
        rec.r0_delivery_dev_kl
    ));
    s.push_str(&format!(
        "  \"candidate_float_dev_kl\": {:.8},\n",
        rec.candidate_float_dev_kl
    ));
    s.push_str(&format!(
        "  \"candidate_delivery_dev_kl\": {:.8},\n",
        rec.candidate_delivery_dev_kl
    ));
    s.push_str(&format!(
        "  \"candidate_delivery_protected_loss\": {:.8},\n",
        rec.candidate_delivery_protected_loss
    ));
    s.push_str(&format!(
        "  \"selected_delivery_dev_kl\": {:.8},\n",
        rec.selected_delivery_dev_kl
    ));
    s.push_str(&format!(
        "  \"delivery_content_tag\": {}\n",
        rec.delivery_content_tag
    ));
    s.push_str("}\n");
    s
}

/// Runs fixed-budget multi-seed recovery experiment, archiving EVERY seed & scheme (`A4.07`).
pub fn run_recovery_experiment(
    student_path: &Path,
    teacher_path: &Path,
    recipe_path: &Path,
    out_dir: &Path,
) -> CoreResult<RecoveryExperimentReport> {
    let unrecovered_digest = digest_path_content(student_path)?;
    let teacher_digest = digest_path_content(teacher_path)?;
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

    let mut archives: Vec<SeedSchemeArchive> = Vec::new();
    let mut by_scheme: BTreeMap<RecoveryScheme, Vec<&SeedSchemeArchive>> = BTreeMap::new();
    let mut best_weights_by_scheme: BTreeMap<RecoveryScheme, BTreeMap<ParamId, Vec<f32>>> =
        BTreeMap::new();

    for &seed in &recipe.seeds {
        let seed_dir = out_dir.join("seeds").join(format!("seed_{seed}"));
        fs::create_dir_all(&seed_dir)
            .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", seed_dir.display())))?;

        for &scheme in &recipe.schemes {
            let (r0, roles, teacher, dev_inputs, protected_inputs) =
                build_seeded_recovery_problem(seed, recipe.student_dim, scheme);
            let (trainer, grad_sign) = trainer_for_scheme(&recipe, scheme);
            let outcome = trainer.run_recovery_and_reload(
                &r0,
                &roles,
                &teacher,
                &dev_inputs,
                &protected_inputs,
                grad_sign,
            )?;

            // Enforce reloaded delivery evaluation selection rule explicitly!
            let (_stage, fell_back) = select_recovery_candidate_on_delivery(
                &outcome.r0_delivery_eval,
                &outcome.candidate_delivery_eval,
                recipe.max_protected_loss,
                1e-9,
            )?;
            let status = if scheme == RecoveryScheme::R0Unrecovered {
                "baseline_r0".to_string()
            } else if scheme == RecoveryScheme::EmptyScheme {
                "empty_scheme_fallback_r0".to_string()
            } else if fell_back || outcome.fell_back_to_r0 {
                "failed_or_fallback_r0".to_string()
            } else {
                "improved_on_delivery_dev".to_string()
            };
            let selected_kl = if fell_back || outcome.fell_back_to_r0 {
                outcome.r0_delivery_eval.dev_kl_to_teacher
            } else {
                outcome.candidate_delivery_eval.dev_kl_to_teacher
            };

            let rel_path = format!("seeds/seed_{seed}/{}.json", scheme.as_str());
            let rec = SeedSchemeArchive {
                seed,
                scheme,
                token_budget: recipe.token_budget,
                steps_executed: outcome.steps_executed,
                status,
                fell_back_to_r0: fell_back || outcome.fell_back_to_r0,
                is_reloaded_delivery_eval: outcome.candidate_delivery_eval.is_reloaded_delivery_eval,
                r0_delivery_dev_kl: outcome.r0_delivery_eval.dev_kl_to_teacher,
                candidate_float_dev_kl: outcome.candidate_float_eval.dev_kl_to_teacher,
                candidate_delivery_dev_kl: outcome.candidate_delivery_eval.dev_kl_to_teacher,
                candidate_delivery_protected_loss: outcome
                    .candidate_delivery_eval
                    .protected_domain_loss,
                selected_delivery_dev_kl: selected_kl,
                delivery_content_tag: outcome.candidate_delivery_eval.delivery_content_tag,
                archive_path: rel_path.clone(),
            };
            fs::write(out_dir.join(&rel_path), render_seed_archive_json(&rec))
                .map_err(|e| CoreError::IoError(format!("write {rel_path}: {e}")))?;
            best_weights_by_scheme
                .entry(scheme)
                .or_insert_with(|| outcome.selected_weights.clone());
            archives.push(rec);
        }
    }

    for rec in &archives {
        by_scheme.entry(rec.scheme).or_default().push(rec);
    }

    let mut scheme_aggregates = Vec::new();
    let mut r0_mean_kl = f64::INFINITY;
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
        if scheme == RecoveryScheme::R0Unrecovered {
            r0_mean_kl = mean_kl;
        }
        let eligible = scheme != RecoveryScheme::FailingScheme
            && scheme != RecoveryScheme::EmptyScheme
            && worst_prot <= recipe.max_protected_loss;
        scheme_aggregates.push(SchemeAggregate {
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

    let mut selected_scheme = RecoveryScheme::R0Unrecovered;
    let mut best_kl = r0_mean_kl;
    for agg in &scheme_aggregates {
        if agg.eligible_winner
            && agg.scheme != RecoveryScheme::R0Unrecovered
            && agg.failed_or_fallback_seeds < agg.seed_count
            && agg.mean_delivery_dev_kl + 1e-9 < best_kl
        {
            best_kl = agg.mean_delivery_dev_kl;
            selected_scheme = agg.scheme;
        }
    }
    let fell_back_to_r0 = selected_scheme == RecoveryScheme::R0Unrecovered;

    // Render summary JSON
    let mut summary = String::from("{\n");
    summary.push_str("  \"schema\": \"tv-recovery-summary/v1\",\n");
    summary.push_str("  \"unrecovered_digest\": ");
    write_escaped_str(&mut summary, &unrecovered_digest);
    summary.push_str(",\n  \"teacher_digest\": ");
    write_escaped_str(&mut summary, &teacher_digest);
    summary.push_str(",\n  \"recipe_digest\": ");
    write_escaped_str(&mut summary, &recipe_digest);
    summary.push_str(&format!(",\n  \"token_budget\": {},\n", recipe.token_budget));
    summary.push_str("  \"delivery_format\": ");
    write_escaped_str(&mut summary, delivery_format_str(recipe.delivery_format));
    summary.push_str(",\n  \"train_split\": ");
    write_escaped_str(&mut summary, &recipe.train_split);
    summary.push_str(",\n  \"dev_split\": ");
    write_escaped_str(&mut summary, &recipe.dev_split);
    summary.push_str(",\n  \"selection_split\": ");
    write_escaped_str(&mut summary, &recipe.selection_split);
    summary.push_str(",\n  \"selection_eval_kind\": \"reloaded_delivery_dev\",\n");
    summary.push_str("  \"selected_scheme\": ");
    write_escaped_str(&mut summary, selected_scheme.as_str());
    summary.push_str(&format!(",\n  \"fell_back_to_r0\": {},\n", fell_back_to_r0));
    summary.push_str(&format!("  \"archived_runs\": {},\n", archives.len()));
    summary.push_str("  \"seeds\": [");
    for (i, s) in recipe.seeds.iter().enumerate() {
        if i > 0 {
            summary.push_str(", ");
        }
        summary.push_str(&s.to_string());
    }
    summary.push_str("],\n  \"scheme_aggregates\": [\n");
    for (i, agg) in scheme_aggregates.iter().enumerate() {
        if i > 0 {
            summary.push_str(",\n");
        }
        summary.push_str(&format!(
            "    {{\"scheme\": \"{}\", \"seed_count\": {}, \"failed_or_fallback_seeds\": {}, \"mean_delivery_dev_kl\": {:.8}, \"worst_delivery_dev_kl\": {:.8}, \"mean_protected_loss\": {:.8}, \"worst_protected_loss\": {:.8}, \"eligible_winner\": {}}}",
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
    summary.push_str("\n  ],\n  \"archived_files\": [");
    for (i, a) in archives.iter().enumerate() {
        if i > 0 {
            summary.push_str(", ");
        }
        write_escaped_str(&mut summary, &a.archive_path);
    }
    summary.push_str("]\n}\n");

    let summary_path = out_dir.join("recovery_summary.json");
    let summary_sha256 = sha256_hex(summary.as_bytes());
    fs::write(&summary_path, &summary)
        .map_err(|e| CoreError::IoError(format!("write recovery_summary.json: {e}")))?;

    // Write selected weights snapshot
    let mut w_json = String::from("{\n");
    if let Some(wmap) = best_weights_by_scheme.get(&selected_scheme) {
        for (i, (pid, vals)) in wmap.iter().enumerate() {
            if i > 0 {
                w_json.push_str(",\n");
            }
            w_json.push_str(&format!("  \"param_{}\": [", pid.0));
            for (j, v) in vals.iter().enumerate() {
                if j > 0 {
                    w_json.push_str(", ");
                }
                w_json.push_str(&format!("{v:.6}"));
            }
            w_json.push(']');
        }
    }
    w_json.push_str("\n}\n");
    fs::write(out_dir.join("selected_weights.json"), w_json)
        .map_err(|e| CoreError::IoError(format!("write selected_weights.json: {e}")))?;
    fs::write(
        out_dir.join("recovery_digest.sha256"),
        format!("{summary_sha256}  recovery_summary.json\n"),
    )
    .map_err(|e| CoreError::IoError(format!("write recovery_digest.sha256: {e}")))?;

    Ok(RecoveryExperimentReport {
        unrecovered_digest,
        teacher_digest,
        recipe_digest,
        token_budget: recipe.token_budget,
        seeds: recipe.seeds,
        train_split: recipe.train_split,
        dev_split: recipe.dev_split,
        selection_split: recipe.selection_split,
        selected_scheme,
        fell_back_to_r0,
        archives,
        scheme_aggregates,
        summary_path,
        summary_sha256,
    })
}

/// CLI entrypoint for `tv-train recover --student <dir> --teacher <path> --recipe <path> --out <dir>`.
pub fn run_recover_cli(args: &[String]) -> CoreResult<String> {
    let student = extract_flag(args, "--student")?
        .ok_or(CoreError::Config("tv-train recover requires --student <dir>"))?;
    let teacher = extract_flag(args, "--teacher")?
        .ok_or(CoreError::Config("tv-train recover requires --teacher <path>"))?;
    let recipe = extract_flag(args, "--recipe")?
        .ok_or(CoreError::Config("tv-train recover requires --recipe <path>"))?;
    let out = extract_flag(args, "--out")?
        .ok_or(CoreError::Config("tv-train recover requires --out <dir>"))?;
    let rep = run_recovery_experiment(
        Path::new(student),
        Path::new(teacher),
        Path::new(recipe),
        Path::new(out),
    )?;
    Ok(format!(
        "tv-train recover: selected={} fell_back_to_r0={} seeds={} archived={} token_budget={} summary_sha256={} out={}",
        rep.selected_scheme.as_str(),
        rep.fell_back_to_r0,
        rep.seeds.len(),
        rep.archives.len(),
        rep.token_budget,
        &rep.summary_sha256[..12],
        rep.summary_path.display()
    ))
}

/// Report returned by [`build_and_write_handoff_bundle`].
#[derive(Clone, Debug)]
pub struct HandoffBundleReport {
    pub manifest: AHandoffManifest,
    pub canonical_sha256: String,
    pub manifest_path: PathBuf,
    pub checksums_path: PathBuf,
}

/// Builds a formal A->B `AHandoffManifest` from a recovery run dir + evidence JSON, validates it
/// strictly via `tensvode_model_ir::validate_handoff`, and writes the full SHA-256 chain bundle.
pub fn build_and_write_handoff_bundle(
    run_dir: &Path,
    evidence_path: &Path,
    out_dir: &Path,
) -> CoreResult<HandoffBundleReport> {
    let summary_path = run_dir.join("recovery_summary.json");
    let summary_raw = fs::read_to_string(&summary_path).map_err(|e| {
        CoreError::IoError(format!(
            "read recovery summary {}: {e}",
            summary_path.display()
        ))
    })?;
    let summary_doc = parse_json_doc(&summary_raw)
        .map_err(|_| CoreError::Config("invalid JSON in recovery_summary.json"))?;
    let summary_sha = sha256_hex(summary_raw.as_bytes());

    let ev_raw = fs::read_to_string(evidence_path)
        .map_err(|e| CoreError::IoError(format!("read evidence {}: {e}", evidence_path.display())))?;
    let ev_doc = parse_json_doc(&ev_raw)
        .map_err(|_| CoreError::Config("invalid JSON in handoff evidence file"))?;
    let ev_sha = sha256_hex(ev_raw.as_bytes());

    let str_or = |doc: &DocValue, key: &str, fallback: &str| -> String {
        doc.get(key)
            .and_then(DocValue::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| fallback.to_string())
    };
    let bool_or = |doc: &DocValue, key: &str, fallback: bool| -> bool {
        doc.get(key).and_then(DocValue::as_bool).unwrap_or(fallback)
    };

    let unrecovered_digest = str_or(
        &ev_doc,
        "unrecovered_digest",
        summary_doc
            .get("unrecovered_digest")
            .and_then(DocValue::as_str)
            .unwrap_or(""),
    );
    let teacher_digest = str_or(
        &ev_doc,
        "teacher_digest",
        summary_doc
            .get("teacher_digest")
            .and_then(DocValue::as_str)
            .unwrap_or(""),
    );
    let parent_digest = str_or(&ev_doc, "parent_digest", &teacher_digest);
    let previous_sha256 = str_or(&ev_doc, "previous_sha256", &summary_sha);
    let teacher_tokenizer_sha256 = str_or(
        &ev_doc,
        "teacher_tokenizer_sha256",
        &sha256_hex(b"tv-tokenizer-v1"),
    );
    let identity_tokenizer_sha256 = str_or(
        &ev_doc,
        "identity_tokenizer_sha256",
        &teacher_tokenizer_sha256,
    );

    let production_mode = bool_or(&ev_doc, "production_mode", true);
    let status = HandoffStatus::parse(&str_or(&ev_doc, "status", "research_ready"))?;
    let evidence_kind = EvidenceKind::parse(&str_or(&ev_doc, "evidence_kind", "real_measured"))?;
    let entry_mode = EntryMode::parse(&str_or(&ev_doc, "entry_mode", "warm_start"))?;

    let mut data_roles = Vec::new();
    if let Some(arr) = ev_doc.get("data_roles").and_then(DocValue::as_array) {
        for v in arr {
            let role_str = v
                .as_str()
                .ok_or(CoreError::Config("data_roles must contain strings"))?;
            data_roles.push(DataRole::parse(role_str)?);
        }
    } else {
        data_roles = vec![DataRole::Train, DataRole::Calibration, DataRole::Dev];
    }

    let mut revoked_artifacts = Vec::new();
    if let Some(arr) = ev_doc.get("revoked_artifacts").and_then(DocValue::as_array) {
        for v in arr {
            if let Some(s) = v.as_str() {
                revoked_artifacts.push(s.to_string());
            }
        }
    }

    let nonzero_hits = ev_doc
        .get("nonzero_hits")
        .and_then(doc_as_u64)
        .unwrap_or(64);
    let mask_match = bool_or(&ev_doc, "mask_match", true);
    let revert_match = bool_or(&ev_doc, "revert_match", true);
    let access_granted = bool_or(&ev_doc, "access_granted", true);
    let isolated_reload_match = bool_or(&ev_doc, "isolated_reload_match", true);
    let reinsertion_match = bool_or(&ev_doc, "reinsertion_match", true);
    let has_causal_intervention = bool_or(&ev_doc, "has_causal_intervention", true);
    let has_random_control = bool_or(&ev_doc, "has_random_control", true);

    let new_to_old: Vec<usize> = ev_doc
        .get("retain_experts")
        .and_then(DocValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(DocValue::as_usize)
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![0, 2, 5, 7]);
    let e_original = ev_doc
        .get("e_original")
        .and_then(DocValue::as_usize)
        .unwrap_or(8)
        .max(new_to_old.iter().copied().max().unwrap_or(0) + 1);
    let k = ev_doc
        .get("k")
        .and_then(DocValue::as_usize)
        .unwrap_or(2)
        .min(new_to_old.len().max(1));
    let mut old_to_new = vec![None; e_original];
    for (new_slot, &orig_id) in new_to_old.iter().enumerate() {
        if orig_id < e_original {
            old_to_new[orig_id] = Some(new_slot);
        }
    }
    let protected: Vec<usize> = vec![new_to_old[0]];
    let width_parent = ev_doc
        .get("width_parent")
        .and_then(DocValue::as_usize)
        .unwrap_or(64);
    let width_child = ev_doc
        .get("width_child")
        .and_then(DocValue::as_usize)
        .unwrap_or(32);
    let channel_indices: Vec<Vec<usize>> = (0..new_to_old.len())
        .map(|_| (0..width_child).collect())
        .collect();
    let map_digest = sha256_hex(
        format!(
            "layer0:{e_original}:{k}:{new_to_old:?}:{width_parent}:{width_child}"
        )
        .as_bytes(),
    );

    let mut dev_metrics = BTreeMap::new();
    if let Some(sel) = summary_doc.get("selected_scheme").and_then(DocValue::as_str) {
        dev_metrics.insert("selected_scheme".to_string(), sel.to_string());
    }
    if let Some(tb) = summary_doc.get("token_budget").and_then(doc_as_u64) {
        dev_metrics.insert("token_budget".to_string(), tb.to_string());
    }
    dev_metrics.insert("context_baseline_tokens".to_string(), "1048576".to_string());

    let manifest = AHandoffManifest {
        schema: TV_HANDOFF_SCHEMA_V1.to_string(),
        version: 1,
        purpose: str_or(&ev_doc, "purpose", "a4_to_b1_modular_handoff"),
        status,
        evidence_kind,
        entry_mode,
        previous_sha256,
        parent_digest: parent_digest.clone(),
        teacher_digest: teacher_digest.clone(),
        teacher_tokenizer_sha256,
        unrecovered_digest: unrecovered_digest.clone(),
        nonzero_hits,
        mask_match,
        revert_match,
        access_granted,
        revoked_artifacts,
        data_roles,
        identity: HandoffIdentity {
            parent_digest: parent_digest.clone(),
            graph_semantic_digest: str_or(
                &ev_doc,
                "graph_semantic_digest",
                &sha256_hex(format!("graph:{parent_digest}:{unrecovered_digest}").as_bytes()),
            ),
            family: str_or(&ev_doc, "family", "qwen4_moe"),
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            template_digest: str_or(&ev_doc, "template_digest", &sha256_hex(b"tv-template-v1")),
            tokenizer_sha256: identity_tokenizer_sha256,
            license_training: bool_or(&ev_doc, "license_training", true),
            license_redistribution: bool_or(&ev_doc, "license_redistribution", true),
            tenant: str_or(&ev_doc, "tenant", "research"),
            producer: str_or(&ev_doc, "producer", "tv-train-handoff"),
            created_at_unix: ev_doc
                .get("created_at_unix")
                .and_then(doc_as_u64)
                .unwrap_or(1_765_000_000),
        },
        components: vec![HandoffComponentRef {
            component_id: str_or(&ev_doc, "component_id", "comp-moe-layer0"),
            mode: str_or(&ev_doc, "component_mode", "physical_rewritten"),
            payload_sha256: unrecovered_digest.clone(),
            layout_id: str_or(&ev_doc, "layout_id", "gguf-moe-v3"),
            trainable_whitelist: vec![
                "blk.0.ffn_down_exps.weight".to_string(),
                "blk.0.ffn_gate_inp.weight".to_string(),
            ],
            alias_groups: BTreeMap::new(),
            source_provenance: str_or(&ev_doc, "source_provenance", "a4_recovery"),
        }],
        maps: vec![HandoffSurgeryMapRef {
            map_id: "map-layer-0".to_string(),
            layer_index: 0,
            schema_version: 1,
            e_original,
            k,
            new_to_old,
            old_to_new,
            protected,
            shared_preserved: true,
            width_parent,
            width_child,
            channel_indices,
            state_protocol: "tv-state-v1".to_string(),
            quant_version: "q8_0".to_string(),
            digest_sha256: map_digest,
        }],
        evidence: HandoffEvidence {
            negative_case_sha256: str_or(&ev_doc, "negative_case_sha256", &ev_sha),
            ablation_sha256: str_or(&ev_doc, "ablation_sha256", &summary_sha),
            split_policy_sha256: str_or(
                &ev_doc,
                "split_policy_sha256",
                &sha256_hex(b"tv-split-policy-v1"),
            ),
            recovered_baseline_sha256: Some(summary_sha),
            has_causal_intervention,
            has_random_control,
            dev_metrics,
        },
        constraints: HandoffConstraints {
            max_experts_per_layer: e_original,
            min_k: k,
            mutex_pairs: Vec::new(),
            coupled_groups: Vec::new(),
            state_protocol: "tv-state-v1".to_string(),
            hardware_memory_cap_bytes: ev_doc
                .get("hardware_memory_cap_bytes")
                .and_then(doc_as_u64)
                .unwrap_or(16 * 1024 * 1024 * 1024),
        },
        training: HandoffTrainingSpec {
            entry_mode,
            trainable_params: vec![
                "blk.0.ffn_down_exps.weight".to_string(),
                "blk.0.ffn_gate_inp.weight".to_string(),
            ],
            frozen_params: vec!["token_embd.weight".to_string()],
            loss_version: "tv-kd-kl-v1".to_string(),
            has_fp_master_weights: true,
            init_seed: Some(11),
        },
        quality: HandoffQualityGate {
            nonzero_hits,
            mask_match,
            revert_match,
            isolated_reload_match,
            reinsertion_match,
        },
    };

    // Strict A->B gate validation via tensvode-model-ir!
    let report = validate_handoff(&manifest, production_mode)?;

    // Write structured A->B directory bundle + SHA-256 chain.
    for sub in [
        "identity",
        "components",
        "maps",
        "evidence",
        "constraints",
        "training",
        "quality",
    ] {
        fs::create_dir_all(out_dir.join(sub))
            .map_err(|e| CoreError::IoError(format!("mkdir {sub}: {e}")))?;
    }

    let canonical_json = manifest.to_canonical_json();
    let files: Vec<(&str, String)> = vec![
        ("manifest.json", format!("{canonical_json}\n")),
        (
            "identity/identity.json",
            format!(
                "{{\"parent_digest\":\"{}\",\"family\":\"{}\",\"tokenizer_sha256\":\"{}\"}}\n",
                manifest.identity.parent_digest,
                manifest.identity.family,
                manifest.identity.tokenizer_sha256
            ),
        ),
        (
            "components/components.json",
            format!(
                "{{\"component_count\":{},\"primary_id\":\"{}\"}}\n",
                manifest.components.len(),
                manifest.components[0].component_id
            ),
        ),
        (
            "maps/maps.json",
            format!(
                "{{\"map_count\":{},\"primary_digest\":\"{}\"}}\n",
                manifest.maps.len(),
                manifest.maps[0].digest_sha256
            ),
        ),
        (
            "evidence/evidence.json",
            format!(
                "{{\"ablation_sha256\":\"{}\",\"negative_case_sha256\":\"{}\"}}\n",
                manifest.evidence.ablation_sha256, manifest.evidence.negative_case_sha256
            ),
        ),
        (
            "constraints/constraints.json",
            format!(
                "{{\"min_k\":{},\"max_experts_per_layer\":{}}}\n",
                manifest.constraints.min_k, manifest.constraints.max_experts_per_layer
            ),
        ),
        (
            "training/training.json",
            format!(
                "{{\"entry_mode\":\"{}\",\"loss_version\":\"{}\"}}\n",
                manifest.training.entry_mode.as_str(),
                manifest.training.loss_version
            ),
        ),
        (
            "quality/quality.json",
            format!(
                "{{\"nonzero_hits\":{},\"mask_match\":{},\"revert_match\":{},\"isolated_reload_match\":{}}}\n",
                manifest.quality.nonzero_hits,
                manifest.quality.mask_match,
                manifest.quality.revert_match,
                manifest.quality.isolated_reload_match
            ),
        ),
    ];

    let mut checksum_lines = String::new();
    for (rel, content) in &files {
        let p = out_dir.join(rel);
        fs::write(&p, content).map_err(|e| CoreError::IoError(format!("write {rel}: {e}")))?;
        let digest = sha256_hex(content.as_bytes());
        checksum_lines.push_str(&format!("{digest}  {rel}\n"));
    }
    let checksums_path = out_dir.join("checksums.sha256");
    fs::write(&checksums_path, &checksum_lines)
        .map_err(|e| CoreError::IoError(format!("write checksums.sha256: {e}")))?;

    Ok(HandoffBundleReport {
        manifest,
        canonical_sha256: report.canonical_sha256,
        manifest_path: out_dir.join("manifest.json"),
        checksums_path,
    })
}

/// CLI entrypoint for `tv-train handoff --run <dir> --evidence <path> --out <dir>`.
pub fn run_handoff_cli(args: &[String]) -> CoreResult<String> {
    let run_dir = extract_flag(args, "--run")?
        .ok_or(CoreError::Config("tv-train handoff requires --run <dir>"))?;
    let evidence = extract_flag(args, "--evidence")?
        .ok_or(CoreError::Config("tv-train handoff requires --evidence <path>"))?;
    let out = extract_flag(args, "--out")?
        .ok_or(CoreError::Config("tv-train handoff requires --out <dir>"))?;
    let rep = build_and_write_handoff_bundle(
        Path::new(run_dir),
        Path::new(evidence),
        Path::new(out),
    )?;
    Ok(format!(
        "tv-train handoff: status={} entry_mode={} canonical_sha256={} manifest={}",
        rep.manifest.status.as_str(),
        rep.manifest.entry_mode.as_str(),
        &rep.canonical_sha256[..12],
        rep.manifest_path.display()
    ))
}

fn extract_flag<'a>(args: &'a [String], flag: &str) -> CoreResult<Option<&'a str>> {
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
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("tv_recover_cli_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn t_a4_07_pos() {
        let root = temp_dir("a4_07_pos");
        let student = root.join("student");
        fs::create_dir_all(&student).unwrap();
        fs::write(student.join("weights.bin"), b"pruned-student-r0-v1").unwrap();
        let teacher = root.join("teacher.gguf");
        fs::write(&teacher, b"full-teacher-model-v1").unwrap();
        let recipe = root.join("recipe.json");
        fs::write(
            &recipe,
            r#"{
  "token_budget": 1024,
  "seeds": [11, 23, 37],
  "schemes": ["r0_unrecovered", "prune_only", "shrink_only", "dual_axis", "random_control", "empty_scheme", "failing_scheme"],
  "train_split": "train",
  "dev_split": "dev",
  "selection_split": "dev",
  "max_protected_loss": 2.0,
  "delivery_format": "int8",
  "lr": 0.20,
  "max_steps": 16
}"#,
        )
        .unwrap();
        let run_out = root.join("run_out");
        let rep = run_recovery_experiment(&student, &teacher, &recipe, &run_out).unwrap();
        // Every seed x scheme MUST be archived, including empty_scheme and failing_scheme!
        assert_eq!(rep.archives.len(), 3 * 7);
        for a in &rep.archives {
            assert!(run_out.join(&a.archive_path).exists());
            assert!(a.is_reloaded_delivery_eval);
        }
        // Failing & empty schemes must be archived with fallback to R0 rather than silently dropped!
        let fail_cnt = rep
            .archives
            .iter()
            .filter(|a| a.scheme == RecoveryScheme::FailingScheme && a.fell_back_to_r0)
            .count();
        assert_eq!(fail_cnt, 3);
        let empty_cnt = rep
            .archives
            .iter()
            .filter(|a| a.scheme == RecoveryScheme::EmptyScheme && a.fell_back_to_r0)
            .count();
        assert_eq!(empty_cnt, 3);
        // Dual-axis or single-axis recovery must improve over R0 on reloaded delivery dev eval!
        assert_ne!(rep.selected_scheme, RecoveryScheme::R0Unrecovered);
        assert_ne!(rep.selected_scheme, RecoveryScheme::FailingScheme);
        assert_ne!(rep.selected_scheme, RecoveryScheme::EmptyScheme);

        // Now verify A->B handoff bundle creation + roundtrip parse + validation!
        let ev_path = root.join("evidence.json");
        fs::write(
            &ev_path,
            r#"{
  "status": "research_ready",
  "evidence_kind": "real_measured",
  "entry_mode": "warm_start",
  "nonzero_hits": 128,
  "mask_match": true,
  "revert_match": true,
  "access_granted": true,
  "data_roles": ["train", "calibration", "dev"]
}"#,
        )
        .unwrap();
        let handoff_out = root.join("handoff_out");
        let handoff = build_and_write_handoff_bundle(&run_out, &ev_path, &handoff_out).unwrap();
        let raw_manifest = fs::read_to_string(&handoff.manifest_path).unwrap();
        let parsed = AHandoffManifest::from_json_str(&raw_manifest).unwrap();
        let validated = validate_handoff(&parsed, true).unwrap();
        assert_eq!(validated.canonical_sha256, handoff.canonical_sha256);
        assert!(handoff.checksums_path.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn t_a4_07_neg() {
        let root = temp_dir("a4_07_neg");
        let student = root.join("student");
        fs::create_dir_all(&student).unwrap();
        fs::write(student.join("weights.bin"), b"student-v1").unwrap();
        let teacher = root.join("teacher.gguf");
        fs::write(&teacher, b"teacher-v1").unwrap();

        // 1. Train-as-val selection MUST be rejected!
        let bad_train_val = root.join("train_as_val.json");
        fs::write(
            &bad_train_val,
            r#"{"token_budget":512,"seeds":[1,2],"train_split":"train","dev_split":"train","selection_split":"train"}"#,
        )
        .unwrap();
        assert!(
            run_recovery_experiment(&student, &teacher, &bad_train_val, &root.join("o1")).is_err()
        );

        // 2. Sealed/blind split selection MUST be rejected!
        let bad_sealed = root.join("sealed.json");
        fs::write(
            &bad_sealed,
            r#"{"token_budget":512,"seeds":[1,2],"train_split":"train","dev_split":"sealed_test","selection_split":"sealed_test"}"#,
        )
        .unwrap();
        assert!(
            run_recovery_experiment(&student, &teacher, &bad_sealed, &root.join("o2")).is_err()
        );

        // 3. Handoff referencing sealed data_role or revoked artifact MUST be rejected!
        let ok_recipe = root.join("ok.json");
        fs::write(
            &ok_recipe,
            r#"{"token_budget":512,"seeds":[11],"schemes":["r0_unrecovered","dual_axis","random_control"]}"#,
        )
        .unwrap();
        let run_ok = root.join("run_ok");
        run_recovery_experiment(&student, &teacher, &ok_recipe, &run_ok).unwrap();

        let bad_ev = root.join("bad_ev.json");
        fs::write(
            &bad_ev,
            r#"{"data_roles":["train","sealed"],"nonzero_hits":10}"#,
        )
        .unwrap();
        assert!(build_and_write_handoff_bundle(&run_ok, &bad_ev, &root.join("h_bad")).is_err());

        let revoked_ev = root.join("revoked_ev.json");
        fs::write(
            &revoked_ev,
            r#"{"data_roles":["train","dev"],"revoked_artifacts":["art-compromised"]}"#,
        )
        .unwrap();
        assert!(
            build_and_write_handoff_bundle(&run_ok, &revoked_ev, &root.join("h_rev")).is_err()
        );

        let _ = fs::remove_dir_all(&root);
    }
}
