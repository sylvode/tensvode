//! `D08` Composite `JEV v3 × JAM-Small` CLI trainer (`S0`, `S1`, `S2`), strict parameter freeze
//! whitelists, separated `tv-jev-jam-train-ckpt/v1` optimizer/RNG/cursor checkpoint save & resume,
//! and transactional `tv-jev-jam-composite/v1` serving bundle publication.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use tensvode_core_config::DocValue;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::inspect_model_path;
use tensvode_engine_plan::verify_graph;
use tensvode_model_head::{
    export_head_bundle_to_readout_dir, import_readout_dir_to_head_bundle, load_head_bundle_dir,
    save_head_bundle_dir,
};
use tensvode_model_ir::{
    ClockProfileSpec, EnvSnapshot, ObservationSiteContract, TV_JEV_FORECAST_SCHEMA_V3,
    TV_JEV_JAM_COMPOSITE_SCHEMA_V1, sha256_hex,
};
use tensvode_model_jam::{
    CompositeCalibrationDoc, CompositeProvenanceDoc, JamAttentionLora, JamCompositeAdapterWeights,
    JamResidualPredictor, JamSharedCausalPredictor, JamStandaloneBundle, JamWorldCondition,
    load_composite_release_strict, publish_composite_release_atomic, resolve_composite_release_dir,
};

use crate::compose_train::{
    ExtractedFeatureRow, FIXTURE_PROVENANCE, FeatureSource, OBSERVER, find_flag_val,
};
use crate::compose_train_real::{
    REAL_MODEL_PROVENANCE, REAL_OBSERVER_SPEC, compute_adapter_dir_sha256,
    observer_spec_digest_with_adapter, resolve_compose_model_arg,
};
use crate::forecast_data::{
    calibrate_forecast_v3, check_repr_collapse_d16, evaluate_forecast_v3, fit_forecast_v3,
};
use crate::jam_composite_grad::{add_inplace, clip_grad_norm, merge_lora_grads};

pub use crate::jam_composite_grad::{
    AdamWSlotState, CausalCompositeWindow, CompositeGradCheckReceipt, CompositeLossWeights,
    CompositeTrainingStage, JamCompositeRecipe, JamCompositeTrainCheckpoint,
    TV_JEV_JAM_TRAIN_CKPT_SCHEMA_V1, build_episode_windows_from_rows,
    build_episode_windows_from_rows_with_supervision, calibrate_composite_predictor_replay,
    composite_window_loss_and_grads, compute_f32_slices_sha256, compute_jam_frozen_digest,
    default_cost_lambda, make_causal_history_for_window, verify_composite_gradients_two_stage,
};

/// Dispatches `tv-train compose train --head-schema v3 ...` (`S0` linear or `S1`/`S2` `jam-residual`).
pub fn run_compose_train_v3_cli(args: &[String]) -> CoreResult<String> {
    let features_dir = find_flag_val(args, "--features").ok_or(CoreError::Config(
        "tv-train compose train --head-schema v3 requires --features <dir>",
    ))?;
    let out_dir = find_flag_val(args, "--out").ok_or(CoreError::Config(
        "tv-train compose train --head-schema v3 requires --out <dir>",
    ))?;
    let predictor_kind = find_flag_val(args, "--predictor")
        .unwrap_or("linear")
        .trim()
        .to_ascii_lowercase();
    if predictor_kind != "linear" && predictor_kind != "jam-residual" {
        return Err(CoreError::Config(
            "unsupported --predictor for `--head-schema v3`; expected `linear` or `jam-residual`",
        ));
    }
    let predictor_dir = find_flag_val(args, "--predictor-dir");
    let recipe_path = find_flag_val(args, "--recipe");
    let save_ckpt = find_flag_val(args, "--save-ckpt");
    let resume_ckpt = find_flag_val(args, "--resume-ckpt");
    let export_readout = find_flag_val(args, "--export-readout");
    let adapter_arg = find_flag_val(args, "--adapter");
    let stage_override = find_flag_val(args, "--stage");

    if let Some(sk) = save_ckpt
        && Path::new(sk).starts_with(Path::new(out_dir))
    {
        return Err(CoreError::Config(
            "training checkpoint (--save-ckpt) must not be written inside serving output directory (--out)",
        ));
    }

    let mut recipe = if let Some(rp) = recipe_path {
        let raw = fs::read_to_string(rp)
            .map_err(|e| CoreError::IoError(format!("read recipe {rp}: {e}")))?;
        serde_json::from_str::<JamCompositeRecipe>(&raw)
            .map_err(|_| CoreError::Config("malformed JSON in --recipe"))?
    } else {
        JamCompositeRecipe::default()
    };
    if predictor_kind == "linear" && stage_override.is_none() && recipe_path.is_none() {
        recipe.stage = "S0".to_string();
    }
    if let Some(so) = stage_override {
        recipe.stage = so.to_string();
    }
    let stage = recipe.validate()?;
    if predictor_kind == "jam-residual" && stage == CompositeTrainingStage::S0 {
        return Err(CoreError::Config(
            "`--predictor jam-residual` requires recipe stage `S1` or `S2`",
        ));
    }
    if predictor_kind == "linear" && stage != CompositeTrainingStage::S0 {
        return Err(CoreError::Config(
            "`--predictor linear` supports stage `S0` only; pass `--predictor jam-residual` for `S1`/`S2`",
        ));
    }

    // Validate model & features BEFORE touching `out_dir` (`D01` fail-closed pre-output rule!).
    let (model_arg, is_fixture) = resolve_compose_model_arg(args)?;
    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model_arg, &env)?;
    let verified = verify_graph(&graph)?;
    let expected_adapter_sha = adapter_arg
        .map(|p| compute_adapter_dir_sha256(Path::new(p)))
        .transpose()?;
    let expected_observer = if is_fixture {
        sha256_hex(OBSERVER)
    } else {
        observer_spec_digest_with_adapter(REAL_OBSERVER_SPEC, expected_adapter_sha.as_deref())
    };
    let feats = FeatureSource::load_dir(Path::new(features_dir))?;
    if feats.fixture_only != is_fixture
        || feats.base_content_sha256 != idx.content_sha256
        || feats.graph_semantic_digest != verified.semantic_digest()
        || feats.observer_spec_digest != expected_observer
        || feats.adapter_content_sha256 != expected_adapter_sha
        || feats.hidden_dim != idx.hidden_dim
    {
        return Err(CoreError::ArtifactVerify(
            "v3 features do not match expected model, adapter, graph, observer, or dimensions",
        ));
    }

    let raw_train: Vec<&ExtractedFeatureRow> =
        feats.rows.iter().filter(|r| r.split == "train").collect();
    let raw_val: Vec<&ExtractedFeatureRow> =
        feats.rows.iter().filter(|r| r.split == "val").collect();
    let raw_test: Vec<&ExtractedFeatureRow> =
        feats.rows.iter().filter(|r| r.split == "test").collect();

    if raw_train.is_empty() || raw_val.is_empty() {
        return Err(CoreError::Config(
            "v3/JAM composite training requires both non-empty `train` and disjoint `val` splits; `test` split is never borrowed as `val`",
        ));
    }
    if !raw_train.iter().any(|r| r.next_hidden.is_some()) {
        return Err(CoreError::Config(
            "v3 training requires >= 1 real `next_state_id` / `next_hidden` transition edge in `train` split before writing output",
        ));
    }

    // Group-separate `train` episodes into disjoint `fit_rows` and `cal_rows` when >= 3 train episodes exist,
    // so calibration temperature is NEVER fitted on `fit` or `val` episodes (`D01`, `D07`).
    let mut train_eps: Vec<&str> = raw_train
        .iter()
        .map(|r| r.episode_id.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    train_eps.sort_unstable();
    let (fit_rows, cal_rows): (Vec<&ExtractedFeatureRow>, Vec<&ExtractedFeatureRow>) =
        if train_eps.len() >= 3 {
            let cal_ep = train_eps[train_eps.len() - 1];
            let fit_r: Vec<&ExtractedFeatureRow> = raw_train
                .iter()
                .copied()
                .filter(|r| r.episode_id != cal_ep)
                .collect();
            if fit_r.iter().any(|r| r.next_hidden.is_some()) {
                let cal_r = raw_train
                    .iter()
                    .copied()
                    .filter(|r| r.episode_id == cal_ep)
                    .collect();
                (fit_r, cal_r)
            } else {
                (raw_train.clone(), Vec::new())
            }
        } else {
            (raw_train.clone(), Vec::new())
        };

    let max_cand = feats
        .rows
        .iter()
        .map(|r| r.candidate_count)
        .max()
        .unwrap_or(2)
        .max(2);
    let action_dim = recipe.action_dim.max(max_cand);
    let latent_dim = recipe.jev_latent_dim.min(feats.hidden_dim.max(4)).max(4);
    let clock = ClockProfileSpec::default();

    let action_costs_opt =
        (!recipe.action_cost_estimates_ms.is_empty()).then_some(&recipe.action_cost_estimates_ms);
    let paired_gains_opt =
        (!recipe.paired_step_compute_gains.is_empty()).then_some(&recipe.paired_step_compute_gains);
    let (fit_v3, fit_windows) = build_episode_windows_from_rows_with_supervision(
        &fit_rows,
        action_dim,
        clock.step_seconds,
        action_costs_opt,
        &recipe.cost_spec,
        paired_gains_opt,
    )?;
    let (cal_v3, cal_windows) = build_episode_windows_from_rows_with_supervision(
        &cal_rows,
        action_dim,
        clock.step_seconds,
        action_costs_opt,
        &recipe.cost_spec,
        paired_gains_opt,
    )?;
    let (val_v3, val_windows) = build_episode_windows_from_rows_with_supervision(
        &raw_val,
        action_dim,
        clock.step_seconds,
        action_costs_opt,
        &recipe.cost_spec,
        paired_gains_opt,
    )?;

    let provenance_tag = if is_fixture {
        FIXTURE_PROVENANCE
    } else {
        REAL_MODEL_PROVENANCE
    };

    let group_digest = |rs: &[&ExtractedFeatureRow]| -> String {
        let eps: Vec<&str> = rs
            .iter()
            .map(|r| r.episode_id.as_str())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        sha256_hex(eps.join(",").as_bytes())
    };
    let train_group_digest = group_digest(&fit_rows);
    let val_group_digest = group_digest(&raw_val);
    let blind_group_digest = if !raw_test.is_empty() {
        Some(group_digest(&raw_test))
    } else {
        None
    };

    // Branch A: `S0` Linear `tv-jev-forecast/v3`
    if predictor_kind == "linear" {
        let (s0_head, loss_start, loss_end, valid_edges) = fit_forecast_v3(
            feats.hidden_dim,
            latent_dim,
            action_dim,
            &fit_v3,
            recipe.steps,
            recipe.lr.max(0.02),
            recipe.seed,
        )?;
        let (cal_temp, cal_ece) = if !cal_v3.is_empty() {
            let (t, e) = calibrate_forecast_v3(&s0_head, &cal_v3, recipe.cost_lambda)?;
            (Some(t), Some(e))
        } else {
            (None, None)
        };
        let eval_rep = evaluate_forecast_v3(
            &s0_head,
            &val_v3,
            cal_temp.unwrap_or(1.0),
            recipe.cost_lambda,
        )?;

        let out_p = Path::new(out_dir);
        let bundle = s0_head.to_head_bundle(
            "jev_forecast_v3_s0",
            &feats.base_content_sha256,
            &feats.graph_semantic_digest,
            &feats.observer_spec_digest,
            provenance_tag,
        )?;
        bundle.validate_strict(&feats.base_content_sha256)?;
        let bundle_sha = save_head_bundle_dir(&bundle, out_p)?;
        let ro_receipt = export_head_bundle_to_readout_dir(&bundle, out_p)?;
        if let Some(ro_extra) = export_readout {
            let _ = export_head_bundle_to_readout_dir(&bundle, Path::new(ro_extra))?;
        }

        let reloaded_bundle = load_head_bundle_dir(out_p)?;
        let (reloaded_ro, _) = import_readout_dir_to_head_bundle(out_p)?;
        if reloaded_bundle.schema != TV_JEV_FORECAST_SCHEMA_V3
            || reloaded_ro.schema != TV_JEV_FORECAST_SCHEMA_V3
        {
            return Err(CoreError::ArtifactVerify(
                "reloaded S0 v3 artifact schema mismatch against requested tv-jev-forecast/v3",
            ));
        }

        let mut summary = BTreeMap::new();
        summary.insert("bundle_sha256".into(), DocValue::Str(bundle_sha));
        summary.insert(
            "calibration_ece".into(),
            cal_ece.map_or(DocValue::Null, DocValue::Float),
        );
        summary.insert(
            "calibration_temp".into(),
            cal_temp.map_or(DocValue::Null, |t| DocValue::Float(f64::from(t))),
        );
        summary.insert(
            "eval_rows".into(),
            DocValue::Int(eval_rep.eval_samples as i64),
        );
        summary.insert("eval_split".into(), DocValue::Str("val".into()));
        summary.insert(
            "eval_successor_mse".into(),
            DocValue::Float(eval_rep.successor_mse),
        );
        summary.insert(
            "eval_top1_accuracy".into(),
            DocValue::Float(eval_rep.top1_accuracy),
        );
        summary.insert("fixture_only".into(), DocValue::Bool(is_fixture));
        summary.insert("forecast_capable".into(), DocValue::Bool(true));
        summary.insert(
            "head_schema".into(),
            DocValue::Str(TV_JEV_FORECAST_SCHEMA_V3.into()),
        );
        summary.insert(
            "head_schema_resolution".into(),
            DocValue::Str("explicit_v3".into()),
        );
        summary.insert("loss_end".into(), DocValue::Float(f64::from(loss_end)));
        summary.insert("loss_start".into(), DocValue::Float(f64::from(loss_start)));
        summary.insert("predictor".into(), DocValue::Str("linear".into()));
        summary.insert("provenance".into(), DocValue::Str(provenance_tag.into()));
        summary.insert(
            "readout_sha256".into(),
            DocValue::Str(ro_receipt.readout_sha256),
        );
        summary.insert("stage".into(), DocValue::Str("S0".into()));
        summary.insert("status".into(), DocValue::Str("ok".into()));
        summary.insert("total_steps".into(), DocValue::Int(recipe.steps as i64));
        summary.insert(
            "train_group_digest".into(),
            DocValue::Str(train_group_digest),
        );
        summary.insert(
            "valid_train_edges".into(),
            DocValue::Int(valid_edges as i64),
        );
        summary.insert("val_group_digest".into(), DocValue::Str(val_group_digest));
        return Ok(DocValue::Table(summary).to_canonical_json());
    }

    // Branch B: `S1` / `S2` `jam-residual` (`tv-jev-jam-composite/v1`)
    let pred_dir_str = predictor_dir.ok_or(CoreError::Config(
        "`--predictor jam-residual` requires `--predictor-dir <jam_predictor_bundle>` before writing output",
    ))?;
    let pred_dir_path = Path::new(pred_dir_str);
    let jam_bundle = JamStandaloneBundle::load_verified(pred_dir_path)?;
    if jam_bundle.parent_reads() != 0 {
        return Err(CoreError::ArtifactVerify(
            "standalone JAM predictor bundle observed non-zero parent_reads",
        ));
    }
    let jam_arc = Arc::new(JamSharedCausalPredictor::from_bundle(&jam_bundle)?);
    let jam_frozen_digest_before = compute_jam_frozen_digest(&jam_arc);

    // Warm-start `S0` linear JEV head on `fit_v3` (then freeze `S0` linear predictor & target encoder!).
    let (s0_head, _, _, _) = fit_forecast_v3(
        feats.hidden_dim,
        latent_dim,
        action_dim,
        &fit_v3,
        recipe.s0_warmup_steps.max(1),
        0.04,
        recipe.seed,
    )?;
    let jev_target_enc_digest_before =
        compute_f32_slices_sha256(&[&s0_head.target_encoder.proj, &s0_head.target_encoder.bias]);
    let jev_s0_linear_digest_before = compute_f32_slices_sha256(&[
        &s0_head.state_proj,
        &s0_head.predictor.w_z,
        &s0_head.predictor.w_a,
        &s0_head.predictor.bias,
    ]);

    let serve_backend_lbl = match idx.family_hint {
        tensvode_model_ir::ComposeFamilyId::Inkling2Fixed
        | tensvode_model_ir::ComposeFamilyId::Inkling2VarLoop => "inkling2-gguf",
        tensvode_model_ir::ComposeFamilyId::Qwen4Production => "qwen4-gguf",
        _ => "compose",
    };
    let serve_receipt = tensvode_engine_sdk::compute_model_identity_receipt(
        if is_fixture {
            None
        } else {
            Some(Path::new(model_arg))
        },
        "compose",
        serve_backend_lbl,
        None,
        None,
    )?;
    let (obs_feature_mode, obs_layers, obs_passes) = if let (Some(fm), Some(le), Some(lp)) = (
        feats.obs_feature_mode.as_deref(),
        feats.obs_layers_executed,
        feats.obs_loop_passes_executed,
    ) {
        (fm, le, lp)
    } else if is_fixture {
        ("tier0_final_norm", 1_usize, 1_usize)
    } else {
        match idx.family_hint {
            tensvode_model_ir::ComposeFamilyId::Inkling2Fixed
            | tensvode_model_ir::ComposeFamilyId::Inkling2VarLoop => {
                let mut loop_passes = 1_usize;
                let mut loop_nodes = 0_usize;
                for reg in &graph.regions {
                    if let tensvode_model_ir::RegionKind::Repeat { default_passes, .. } = reg.kind {
                        loop_passes = default_passes.max(1);
                        loop_nodes = reg.node_ids.len();
                    }
                }
                let eff_layers = idx
                    .num_layers
                    .max(1)
                    .saturating_add(loop_nodes.saturating_mul(loop_passes.saturating_sub(1)));
                ("epilogue.post_mix_norm", eff_layers, loop_passes)
            }
            tensvode_model_ir::ComposeFamilyId::Qwen4Production => {
                ("qwen4_post_mix_norm", idx.num_layers.max(1), 1_usize)
            }
            _ => ("tier0_final_norm", 1_usize, 1_usize),
        }
    };
    let obs_contract = ObservationSiteContract::from_runtime_feature_mode(
        &serve_receipt.base_sha256,
        obs_feature_mode,
        feats.hidden_dim,
        obs_layers,
        obs_passes,
        "cpu",
    )?;
    let feat_contract_digest = obs_contract.feature_contract_digest();
    let feat_contract_json = obs_contract.to_json_string();

    let adapters_init = JamCompositeAdapterWeights::try_new_seeded_with_jam_dim(
        latent_dim,
        action_dim,
        jam_arc.config.dim,
        recipe.bridge_rank,
        recipe.seed,
    )?;
    let lora_init = if stage == CompositeTrainingStage::S2 {
        let target_layers: Vec<usize> = if jam_arc.config.depth >= 2 {
            vec![jam_arc.config.depth - 2, jam_arc.config.depth - 1]
        } else {
            vec![0]
        };
        Some(JamAttentionLora::try_new_for_predictor(
            &jam_arc,
            recipe.lora_rank,
            recipe.lora_alpha,
            &target_layers,
            recipe.seed,
        )?)
    } else {
        None
    };

    let mut composite = JamResidualPredictor::try_new(
        s0_head,
        Arc::clone(&jam_arc),
        adapters_init,
        lora_init,
        "staging",
        obs_contract,
    )?;

    let mut opt_slots: BTreeMap<String, AdamWSlotState> = BTreeMap::new();
    opt_slots.insert(
        "p_in_w".into(),
        AdamWSlotState::zeros(composite.adapters.p_in_weight.len()),
    );
    opt_slots.insert(
        "p_in_b".into(),
        AdamWSlotState::zeros(composite.adapters.p_in_bias.len()),
    );
    opt_slots.insert(
        "p_cond_w".into(),
        AdamWSlotState::zeros(composite.adapters.p_cond_weight.len()),
    );
    opt_slots.insert(
        "p_cond_b".into(),
        AdamWSlotState::zeros(composite.adapters.p_cond_bias.len()),
    );
    opt_slots.insert(
        "bridge_u".into(),
        AdamWSlotState::zeros(composite.adapters.bridge.u_mat.len()),
    );
    opt_slots.insert(
        "bridge_v".into(),
        AdamWSlotState::zeros(composite.adapters.bridge.v_mat.len()),
    );
    opt_slots.insert(
        "bridge_c".into(),
        AdamWSlotState::zeros(composite.adapters.bridge.bias.len()),
    );
    opt_slots.insert("bridge_g".into(), AdamWSlotState::zeros(1));
    if stage == CompositeTrainingStage::S2 {
        opt_slots.insert("jev_w_val".into(), AdamWSlotState::zeros(latent_dim));
        opt_slots.insert("jev_b_val".into(), AdamWSlotState::zeros(1));
        opt_slots.insert("jev_w_gain".into(), AdamWSlotState::zeros(latent_dim));
        opt_slots.insert("jev_b_gain".into(), AdamWSlotState::zeros(1));
        if let Some(ref lora) = composite.lora {
            for ((li, sname), site) in &lora.sites {
                opt_slots.insert(
                    format!("lora.{li}.{sname}.a"),
                    AdamWSlotState::zeros(site.a_weight.len()),
                );
                opt_slots.insert(
                    format!("lora.{li}.{sname}.b"),
                    AdamWSlotState::zeros(site.b_weight.len()),
                );
            }
        }
    }

    let mut global_step = 0_usize;
    let mut data_cursor = 0_usize;
    let mut rng_state = recipe.seed ^ 0xD08C_0FFE_EE12_3456;

    if let Some(rk) = resume_ckpt {
        let raw_ck = fs::read_to_string(rk)
            .map_err(|e| CoreError::IoError(format!("read resume ckpt {rk}: {e}")))?;
        let ck: JamCompositeTrainCheckpoint = serde_json::from_str(&raw_ck)
            .map_err(|_| CoreError::ArtifactCorrupted("malformed tv-jev-jam-train-ckpt/v1"))?;
        if ck.schema != TV_JEV_JAM_TRAIN_CKPT_SCHEMA_V1
            || ck.stage != stage.as_str()
            || ck.base_model_sha256 != feats.base_content_sha256
            || ck.jam_predictor_sha256 != jam_arc.container_sha256
        {
            return Err(CoreError::ArtifactVerify(
                "resume checkpoint lineage/stage mismatch against model or JAM predictor",
            ));
        }
        composite.adapters.p_in_weight = ck.p_in_weight;
        composite.adapters.p_in_bias = ck.p_in_bias;
        composite.adapters.p_cond_weight = ck.p_cond_weight;
        composite.adapters.p_cond_bias = ck.p_cond_bias;
        composite.adapters.bridge.u_mat = ck.bridge_u;
        composite.adapters.bridge.v_mat = ck.bridge_v;
        composite.adapters.bridge.bias = ck.bridge_bias;
        composite.adapters.bridge.gate = ck.bridge_gate;
        composite.jev_head.compute_value.w_value = ck.jev_w_value;
        composite.jev_head.compute_value.b_value = ck.jev_b_value;
        composite.jev_head.compute_value.w_gain = ck.jev_w_gain;
        composite.jev_head.compute_value.b_gain = ck.jev_b_gain;
        composite.lora = ck.lora;
        opt_slots = ck.opt_slots;
        global_step = ck.global_step;
        data_cursor = ck.data_cursor;
        rng_state = ck.rng_state;
    }

    let supervised_windows: Vec<&CausalCompositeWindow> = fit_windows
        .iter()
        .filter(|w| w.raw_observed_next.is_some())
        .collect();
    if supervised_windows.is_empty() {
        return Err(CoreError::Config(
            "zero supervised transition windows available for composite training",
        ));
    }

    let grad_receipt = if recipe.run_grad_check {
        Some(verify_composite_gradients_two_stage(
            &composite,
            supervised_windows[0],
            stage,
            &recipe.loss_weights,
            recipe.cost_lambda,
            &clock,
        )?)
    } else {
        None
    };

    let adapters_before = composite.adapters.clone();
    let mut loss_start = 0.0_f64;
    let mut loss_end = 0.0_f64;

    for local_step in 0..recipe.steps {
        let bsz = recipe.batch_size.min(supervised_windows.len()).max(1);
        let d = composite.jev_head.latent_dim;
        let a = composite.jev_head.action_dim;
        let jam_d = composite.adapters.jam_dim;
        let rank = composite.adapters.bridge.rank;

        let mut g_pin_w = vec![0.0_f32; jam_d * d];
        let mut g_pin_b = vec![0.0_f32; jam_d];
        let mut g_pcond_w = vec![0.0_f32; jam_d * a];
        let mut g_pcond_b = vec![0.0_f32; jam_d];
        let mut g_u = vec![0.0_f32; d * rank];
        let mut g_v = vec![0.0_f32; rank * jam_d];
        let mut g_c = vec![0.0_f32; d];
        let mut g_gate = [0.0_f32; 1];
        let mut g_wv = vec![0.0_f32; d];
        let mut g_bv = [0.0_f32; 1];
        let mut g_wg = vec![0.0_f32; d];
        let mut g_bg = [0.0_f32; 1];
        let mut g_lora = tensvode_model_jam::JamLoraGradients::default();
        let mut active_totals = [0_usize; 4];
        let mut batch_loss = 0.0_f64;

        for _ in 0..bsz {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let win = supervised_windows[data_cursor % supervised_windows.len()];
            data_cursor = (data_cursor + 1) % supervised_windows.len();

            let (l, grads, dwv, dbv, dwg, dbg, act) = composite_window_loss_and_grads(
                &composite,
                win,
                stage,
                &recipe.loss_weights,
                recipe.cost_lambda,
                &clock,
            )?;
            batch_loss += l;
            for k in 0..4 {
                active_totals[k] += act[k];
            }
            add_inplace(&mut g_pin_w, &grads.d_p_in_weight);
            add_inplace(&mut g_pin_b, &grads.d_p_in_bias);
            add_inplace(&mut g_pcond_w, &grads.d_p_cond_weight);
            add_inplace(&mut g_pcond_b, &grads.d_p_cond_bias);
            add_inplace(&mut g_u, &grads.bridge_bwd.d_u_mat);
            add_inplace(&mut g_v, &grads.bridge_bwd.d_v_mat);
            add_inplace(&mut g_c, &grads.bridge_bwd.d_bias);
            g_gate[0] += grads.bridge_bwd.d_gate;
            add_inplace(&mut g_wv, &dwv);
            g_bv[0] += dbv;
            add_inplace(&mut g_wg, &dwg);
            g_bg[0] += dbg;
            if stage == CompositeTrainingStage::S2 {
                merge_lora_grads(&mut g_lora, &grads.lora_grads);
            }
        }

        let inv_b = 1.0_f32 / (bsz as f32);
        for s in [
            g_pin_w.as_mut_slice(),
            g_pin_b.as_mut_slice(),
            g_pcond_w.as_mut_slice(),
            g_pcond_b.as_mut_slice(),
            g_u.as_mut_slice(),
            g_v.as_mut_slice(),
            g_c.as_mut_slice(),
            g_gate.as_mut_slice(),
            g_wv.as_mut_slice(),
            g_bv.as_mut_slice(),
            g_wg.as_mut_slice(),
            g_bg.as_mut_slice(),
        ] {
            for v in s.iter_mut() {
                *v *= inv_b;
            }
        }
        for (da, db) in g_lora.sites.values_mut() {
            for v in da.iter_mut() {
                *v *= inv_b;
            }
            for v in db.iter_mut() {
                *v *= inv_b;
            }
        }

        clip_grad_norm(
            &mut [
                g_pin_w.as_mut_slice(),
                g_pin_b.as_mut_slice(),
                g_pcond_w.as_mut_slice(),
                g_pcond_b.as_mut_slice(),
                g_u.as_mut_slice(),
                g_v.as_mut_slice(),
                g_c.as_mut_slice(),
                g_gate.as_mut_slice(),
                g_wv.as_mut_slice(),
                g_bv.as_mut_slice(),
                g_wg.as_mut_slice(),
                g_bg.as_mut_slice(),
            ],
            recipe.grad_clip_norm,
        );

        let bridge_sup = active_totals[0] + active_totals[1] + active_totals[3];
        opt_slots
            .get_mut("p_in_w")
            .ok_or(CoreError::Config("missing opt slot"))?
            .step_if_supervised(
                &mut composite.adapters.p_in_weight,
                &g_pin_w,
                bridge_sup,
                recipe.lr,
                recipe.weight_decay,
            )?;
        opt_slots
            .get_mut("p_in_b")
            .ok_or(CoreError::Config("missing opt slot"))?
            .step_if_supervised(
                &mut composite.adapters.p_in_bias,
                &g_pin_b,
                bridge_sup,
                recipe.lr,
                0.0,
            )?;
        opt_slots
            .get_mut("p_cond_w")
            .ok_or(CoreError::Config("missing opt slot"))?
            .step_if_supervised(
                &mut composite.adapters.p_cond_weight,
                &g_pcond_w,
                bridge_sup,
                recipe.lr,
                recipe.weight_decay,
            )?;
        opt_slots
            .get_mut("p_cond_b")
            .ok_or(CoreError::Config("missing opt slot"))?
            .step_if_supervised(
                &mut composite.adapters.p_cond_bias,
                &g_pcond_b,
                bridge_sup,
                recipe.lr,
                0.0,
            )?;
        opt_slots
            .get_mut("bridge_u")
            .ok_or(CoreError::Config("missing opt slot"))?
            .step_if_supervised(
                &mut composite.adapters.bridge.u_mat,
                &g_u,
                bridge_sup,
                recipe.lr,
                recipe.weight_decay,
            )?;
        opt_slots
            .get_mut("bridge_v")
            .ok_or(CoreError::Config("missing opt slot"))?
            .step_if_supervised(
                &mut composite.adapters.bridge.v_mat,
                &g_v,
                bridge_sup,
                recipe.lr,
                recipe.weight_decay,
            )?;
        opt_slots
            .get_mut("bridge_c")
            .ok_or(CoreError::Config("missing opt slot"))?
            .step_if_supervised(
                &mut composite.adapters.bridge.bias,
                &g_c,
                bridge_sup,
                recipe.lr,
                0.0,
            )?;
        let mut gate_arr = [composite.adapters.bridge.gate];
        opt_slots
            .get_mut("bridge_g")
            .ok_or(CoreError::Config("missing opt slot"))?
            .step_if_supervised(&mut gate_arr, &g_gate, bridge_sup, recipe.lr, 0.0)?;
        composite.adapters.bridge.gate = gate_arr[0];

        if stage == CompositeTrainingStage::S2 {
            let val_sup = active_totals[1] + active_totals[3];
            opt_slots
                .get_mut("jev_w_val")
                .ok_or(CoreError::Config("missing opt slot"))?
                .step_if_supervised(
                    &mut composite.jev_head.compute_value.w_value,
                    &g_wv,
                    val_sup,
                    recipe.lr,
                    recipe.weight_decay,
                )?;
            let mut bv_arr = [composite.jev_head.compute_value.b_value];
            opt_slots
                .get_mut("jev_b_val")
                .ok_or(CoreError::Config("missing opt slot"))?
                .step_if_supervised(&mut bv_arr, &g_bv, val_sup, recipe.lr, 0.0)?;
            composite.jev_head.compute_value.b_value = bv_arr[0];

            opt_slots
                .get_mut("jev_w_gain")
                .ok_or(CoreError::Config("missing opt slot"))?
                .step_if_supervised(
                    &mut composite.jev_head.compute_value.w_gain,
                    &g_wg,
                    active_totals[2],
                    recipe.lr,
                    recipe.weight_decay,
                )?;
            let mut bg_arr = [composite.jev_head.compute_value.b_gain];
            opt_slots
                .get_mut("jev_b_gain")
                .ok_or(CoreError::Config("missing opt slot"))?
                .step_if_supervised(&mut bg_arr, &g_bg, active_totals[2], recipe.lr, 0.0)?;
            composite.jev_head.compute_value.b_gain = bg_arr[0];

            if let Some(ref mut lora) = composite.lora {
                for ((li, sname), site) in &mut lora.sites {
                    if let Some((da, db)) = g_lora.sites.get(&(*li, sname.clone())) {
                        opt_slots
                            .get_mut(&format!("lora.{li}.{sname}.a"))
                            .ok_or(CoreError::Config("missing lora opt slot a"))?
                            .step_if_supervised(
                                &mut site.a_weight,
                                da,
                                bridge_sup,
                                recipe.lr,
                                recipe.weight_decay,
                            )?;
                        opt_slots
                            .get_mut(&format!("lora.{li}.{sname}.b"))
                            .ok_or(CoreError::Config("missing lora opt slot b"))?
                            .step_if_supervised(
                                &mut site.b_weight,
                                db,
                                bridge_sup,
                                recipe.lr,
                                recipe.weight_decay,
                            )?;
                    }
                }
            }
        }

        let mean_b_loss = batch_loss / (bsz as f64);
        if local_step == 0 {
            loss_start = mean_b_loss;
        }
        loss_end = mean_b_loss;
        global_step += 1;
    }

    // Verify frozen weights remained 100% bit-for-bit untouched (`D08` §7.2)!
    let jam_frozen_digest_after = compute_jam_frozen_digest(&composite.jam);
    let jev_target_enc_digest_after = compute_f32_slices_sha256(&[
        &composite.jev_head.target_encoder.proj,
        &composite.jev_head.target_encoder.bias,
    ]);
    let jev_s0_linear_digest_after = compute_f32_slices_sha256(&[
        &composite.jev_head.state_proj,
        &composite.jev_head.predictor.w_z,
        &composite.jev_head.predictor.w_a,
        &composite.jev_head.predictor.bias,
    ]);
    if jam_frozen_digest_after != jam_frozen_digest_before
        || jev_target_enc_digest_after != jev_target_enc_digest_before
        || jev_s0_linear_digest_after != jev_s0_linear_digest_before
    {
        return Err(CoreError::ArtifactVerify(
            "frozen JAM or JEV target/linear weights mutated during composite training",
        ));
    }

    let adapter_delta_l2: f64 = composite
        .adapters
        .p_in_weight
        .iter()
        .zip(adapters_before.p_in_weight.iter())
        .chain(
            composite
                .adapters
                .p_cond_weight
                .iter()
                .zip(adapters_before.p_cond_weight.iter()),
        )
        .chain(
            composite
                .adapters
                .bridge
                .u_mat
                .iter()
                .zip(adapters_before.bridge.u_mat.iter()),
        )
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        .sqrt()
        + f64::from((composite.adapters.bridge.gate - adapters_before.bridge.gate).abs());
    if adapter_delta_l2 == 0.0 {
        return Err(CoreError::NumericalFault(
            "composite trainable bridge parameters did not update",
        ));
    }

    // In `S2`, prove that disabling LoRA (`enabled = false`) restores exact frozen-JAM forward!
    let mut lora_disable_restores_parent = true;
    if stage == CompositeTrainingStage::S2
        && let Some(ref lora) = composite.lora
    {
        let mut disabled_lora = lora.clone();
        disabled_lora.enabled = false;
        let z_probe = vec![0.02_f32; composite.jam.config.dim];
        let act_probe = vec![0.05_f32; composite.jam.config.action_dim];
        let mask_probe = [true];
        let time_probe = [0.05_f32];
        let cond = JamWorldCondition::NormalizedRobotActions {
            actions: &act_probe,
            mask: &mask_probe,
            action_time: &time_probe,
            horizon: 1,
        };
        let base_out =
            composite
                .jam
                .forward_world(&z_probe, 1, 1, &[0.0], &[true], &[0], &cond, None)?;
        let dis_out = composite.jam.forward_world(
            &z_probe,
            1,
            1,
            &[0.0],
            &[true],
            &[0],
            &cond,
            Some(&disabled_lora),
        )?;
        lora_disable_restores_parent = base_out.delta == dis_out.delta;
        if !lora_disable_restores_parent {
            return Err(CoreError::ArtifactVerify(
                "disabling S2 LoRA failed to restore exact frozen JAM parent output",
            ));
        }
    }

    if let Some(sk) = save_ckpt {
        let mut whitelist = vec![
            "adapters.p_in".to_string(),
            "adapters.p_cond".to_string(),
            "adapters.bridge.{u,v,bias,gate}".to_string(),
        ];
        let base_tensor_cnt = composite.jam.layers.len() * 19
            + 15
            + usize::from(composite.jam.action_entity_pos.is_some());
        let mut frozen = vec![
            format!("jam.{base_tensor_cnt}_base_tensors"),
            "jev.state_proj".to_string(),
            "jev.target_encoder".to_string(),
            "jev.linear_predictor".to_string(),
        ];
        if stage == CompositeTrainingStage::S2 {
            whitelist.push("jev.compute_value.{w_value,b_value,w_gain,b_gain}".to_string());
            let layers_tag = composite
                .lora
                .as_ref()
                .map_or_else(|| "last2".to_string(), |l| format!("{:?}", l.target_layers));
            whitelist.push(format!("jam.lora.layers_{layers_tag}"));
        } else {
            frozen.push("jev.compute_value".to_string());
        }
        let ckpt = JamCompositeTrainCheckpoint {
            schema: TV_JEV_JAM_TRAIN_CKPT_SCHEMA_V1.to_string(),
            stage: stage.as_str().to_string(),
            base_model_sha256: feats.base_content_sha256.clone(),
            jam_predictor_sha256: composite.jam.container_sha256.clone(),
            global_step,
            data_cursor,
            rng_state,
            trainable_whitelist: whitelist,
            frozen_mask: frozen,
            p_in_weight: composite.adapters.p_in_weight.clone(),
            p_in_bias: composite.adapters.p_in_bias.clone(),
            p_cond_weight: composite.adapters.p_cond_weight.clone(),
            p_cond_bias: composite.adapters.p_cond_bias.clone(),
            bridge_u: composite.adapters.bridge.u_mat.clone(),
            bridge_v: composite.adapters.bridge.v_mat.clone(),
            bridge_bias: composite.adapters.bridge.bias.clone(),
            bridge_gate: composite.adapters.bridge.gate,
            jev_w_value: composite.jev_head.compute_value.w_value.clone(),
            jev_b_value: composite.jev_head.compute_value.b_value,
            jev_w_gain: composite.jev_head.compute_value.w_gain.clone(),
            jev_b_gain: composite.jev_head.compute_value.b_gain,
            lora: composite.lora.clone(),
            opt_slots,
        };
        let ck_json = serde_json::to_string_pretty(&ckpt)
            .map_err(|e| CoreError::IoError(format!("serialize train ckpt: {e}")))?;
        if let Some(parent) = Path::new(sk).parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
        }
        fs::write(sk, ck_json).map_err(|e| CoreError::IoError(format!("write {sk}: {e}")))?;
    }

    // Disjoint held-out evaluation on `val_windows` + 384-D JAM state effective rank check (`D07`, `D08`).
    let mut eval_top1 = 0_usize;
    let mut eval_mse_sum = 0.0_f64;
    let mut eval_edges = 0_usize;
    let mut jam_384_states = Vec::new();
    for vw in &val_windows {
        let hist = make_causal_history_for_window(&composite.jev_head, vw, &clock)?;
        jam_384_states.push(composite.adapters.project_state(&hist.current_z_t));
        let open = composite.jev_head.forecast_open_with_predictor(
            &vw.raw_state_t,
            Some(&hist),
            None,
            &vw.candidates,
            recipe.cost_lambda,
            None,
            &composite,
        )?;
        let chosen_id = &vw.candidates[vw.chosen_idx].action_id;
        if open.candidates[0].action_id == *chosen_id {
            eval_top1 += 1;
        }
        if let Some(ref raw_next) = vw.raw_observed_next {
            let z_next = composite
                .jev_head
                .target_encoder
                .encode_stop_grad(raw_next)?;
            let pred_cand = open
                .candidates
                .iter()
                .find(|c| c.action_id == *chosen_id)
                .ok_or(CoreError::InvalidLayout("missing chosen candidate in open"))?;
            let mse = pred_cand
                .predicted_successor
                .iter()
                .zip(z_next.iter())
                .map(|(&a, &b)| {
                    let df = f64::from(a) - f64::from(b);
                    df * df
                })
                .sum::<f64>()
                / (composite.jev_head.latent_dim as f64);
            eval_mse_sum += mse;
            eval_edges += 1;
        }
    }
    let eval_acc = (eval_top1 as f64) / (val_windows.len().max(1) as f64);
    let eval_succ_mse = if eval_edges > 0 {
        eval_mse_sum / (eval_edges as f64)
    } else {
        0.0
    };
    let jam_repr_384 = if jam_384_states.len() >= 2 {
        Some(check_repr_collapse_d16(&jam_384_states)?)
    } else {
        None
    };

    let (cal_temp, cal_ece) = if !cal_windows.is_empty() {
        let (t, e) = calibrate_composite_predictor_replay(
            &composite,
            &cal_windows,
            recipe.cost_lambda,
            &clock,
        )?;
        (Some(t), Some(e))
    } else {
        (None, None)
    };
    let cal_doc = CompositeCalibrationDoc {
        schema: "tv-jev-jam-calibration/v1".to_string(),
        calibration_temp: cal_temp,
        calibration_split: if cal_windows.is_empty() {
            "uncalibrated".to_string()
        } else {
            "calibrate_episode_holdout".to_string()
        },
        sample_count: cal_windows.len(),
        ece: cal_ece,
    };
    let prov_doc = CompositeProvenanceDoc {
        schema: "tv-jev-jam-provenance/v1".to_string(),
        base_model_sha256: feats.base_content_sha256.clone(),
        jam_source_ckpt_sha256: jam_bundle.manifest.source_ckpt_sha256.clone(),
        jam_predictor_container_sha256: composite.jam.container_sha256.clone(),
        feature_contract_json: feat_contract_json,
        feature_contract_digest: feat_contract_digest,
        clock_profile: clock.profile_id.clone(),
        normalization_version: clock.normalization_version.clone(),
        train_group_digest: train_group_digest.clone(),
        val_group_digest: val_group_digest.clone(),
        blind_test_group_digest: blind_group_digest,
    };

    let rel_id = format!(
        "{}-step{}-{}",
        stage.as_str().to_ascii_lowercase(),
        global_step,
        &sha256_hex(
            format!(
                "{}|{}|{}|{:.8}",
                feats.base_content_sha256,
                composite.jam.container_sha256,
                global_step,
                composite.adapters.bridge.gate
            )
            .as_bytes()
        )[..12]
    );
    let out_root = Path::new(out_dir);
    let (_rel_path, release_digest) = publish_composite_release_atomic(
        out_root,
        &rel_id,
        stage.as_str(),
        &composite,
        pred_dir_path,
        &cal_doc,
        &prov_doc,
        recipe.allow_degrade_to_linear,
    )?;

    let resolved_rel = resolve_composite_release_dir(out_root)?;
    let (_reloaded_pred, reloaded_manifest, reloaded_digest) =
        load_composite_release_strict(&resolved_rel)?;
    if reloaded_manifest.schema != TV_JEV_JAM_COMPOSITE_SCHEMA_V1
        || reloaded_digest != release_digest
    {
        return Err(CoreError::ArtifactVerify(
            "reloaded composite release schema/digest mismatch after publish",
        ));
    }

    let mut summary = BTreeMap::new();
    summary.insert(
        "adapter_param_l2_delta".into(),
        DocValue::Float(adapter_delta_l2),
    );
    summary.insert(
        "bridge_gate_final".into(),
        DocValue::Float(f64::from(composite.adapters.bridge.gate)),
    );
    summary.insert("bundle_sha256".into(), DocValue::Str(release_digest));
    summary.insert(
        "composite_schema".into(),
        DocValue::Str(TV_JEV_JAM_COMPOSITE_SCHEMA_V1.into()),
    );
    summary.insert("eval_rows".into(), DocValue::Int(val_windows.len() as i64));
    summary.insert("eval_successor_mse".into(), DocValue::Float(eval_succ_mse));
    summary.insert("eval_top1_accuracy".into(), DocValue::Float(eval_acc));
    summary.insert("fixture_only".into(), DocValue::Bool(is_fixture));
    summary.insert("forecast_capable".into(), DocValue::Bool(true));
    summary.insert("frozen_jam_verified".into(), DocValue::Bool(true));
    summary.insert("frozen_jev_target_verified".into(), DocValue::Bool(true));
    if let Some(ref gr) = grad_receipt {
        summary.insert(
            "grad_check_open_max_rel_err".into(),
            DocValue::Float(gr.open_gate_max_rel_err),
        );
        summary.insert(
            "grad_check_zero_gate_rel_err".into(),
            DocValue::Float(gr.zero_gate_rel_err),
        );
    }
    summary.insert(
        "head_schema".into(),
        DocValue::Str(TV_JEV_FORECAST_SCHEMA_V3.into()),
    );
    summary.insert(
        "head_schema_resolution".into(),
        DocValue::Str("explicit_v3".into()),
    );
    if let Some(ref r_jam) = jam_repr_384 {
        summary.insert(
            "jam_384_effective_rank".into(),
            DocValue::Float(r_jam.effective_rank),
        );
        summary.insert(
            "jam_effective_rank".into(),
            DocValue::Float(r_jam.effective_rank),
        );
        summary.insert(
            "jam_dim".into(),
            DocValue::Int(composite.jam.config.dim as i64),
        );
    }
    summary.insert(
        "lora_disable_restores_parent".into(),
        DocValue::Bool(lora_disable_restores_parent),
    );
    summary.insert("loss_end".into(), DocValue::Float(loss_end));
    summary.insert("loss_start".into(), DocValue::Float(loss_start));
    summary.insert("predictor".into(), DocValue::Str("jam-residual".into()));
    summary.insert("release_id".into(), DocValue::Str(rel_id));
    summary.insert("stage".into(), DocValue::Str(stage.as_str().into()));
    summary.insert("status".into(), DocValue::Str("ok".into()));
    summary.insert("total_steps".into(), DocValue::Int(global_step as i64));
    summary.insert(
        "train_group_digest".into(),
        DocValue::Str(train_group_digest),
    );
    summary.insert("val_group_digest".into(), DocValue::Str(val_group_digest));
    Ok(DocValue::Table(summary).to_canonical_json())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::compose_train::execute_tv_train_compose;
    use crate::jam_ablation_suite::build_random_jam_predictor;
    use std::path::PathBuf;
    use tensvode_model_head::{ForecastHeadV3, TargetEncoderMode};
    use tensvode_model_jam::JamPredictorConfig;

    #[test]
    fn a_n3_02_refuses_borrowing_test_split_when_val_is_missing_and_a_n4_03_matches_predictor_cal()
    {
        let root: PathBuf =
            std::env::temp_dir().join(format!("tv_p0_8_val_cal_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // 1. A-N3-02: Dataset with `train` and `test` ONLY (`val` missing) MUST fail closed before creating out_dir!
        let steps_no_val = concat!(
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s1\",\"episode_id\":\"e1\",\"split\":\"train\",\"prompt_text\":\"inspect CI failure\",\"candidate_actions\":[\"read_logs\",\"run_tests\"],\"chosen_index\":0,\"outcome_reward\":0.9,\"next_state_id\":\"s2\"}\n",
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s2\",\"episode_id\":\"e1\",\"split\":\"train\",\"prompt_text\":\"apply patch\",\"candidate_actions\":[\"read_logs\",\"run_tests\"],\"chosen_index\":1,\"outcome_reward\":1.0}\n",
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s3\",\"episode_id\":\"e_test\",\"split\":\"test\",\"prompt_text\":\"blind test step\",\"candidate_actions\":[\"read_logs\",\"run_tests\"],\"chosen_index\":0,\"outcome_reward\":0.8}\n"
        );
        let steps_path = root.join("steps_no_val.jsonl");
        fs::write(&steps_path, steps_no_val).unwrap();
        let feat_dir = root.join("features_no_val");
        let s_args = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<String>>();
        let (sp_s, fd_s) = (steps_path.to_string_lossy(), feat_dir.to_string_lossy());
        execute_tv_train_compose(&s_args(&[
            "tv-train", "compose", "extract", "--model", "tier0", "--steps", &sp_s, "--out", &fd_s,
        ]))
        .unwrap();

        let bad_out = root.join("must_not_exist");
        let bo_s = bad_out.to_string_lossy();
        let err = execute_tv_train_compose(&s_args(&[
            "tv-train",
            "compose",
            "train",
            "--model",
            "tier0",
            "--features",
            &fd_s,
            "--head-schema",
            "v3",
            "--predictor",
            "linear",
            "--out",
            &bo_s,
        ]))
        .unwrap_err();
        assert!(err.to_string().contains("never borrowed as `val`"), "{err}");
        assert!(!bad_out.exists());

        // 2. A-N4-03: Predictor-matched replay calibration agrees with linear at gate == 0.0
        //    and diverges when open JAM residual alters candidate scores!
        let mk_row = |id: &str, ep: &str, ci: usize, rw: f32, h: Vec<f32>| ExtractedFeatureRow {
            step_id: id.into(),
            episode_id: ep.into(),
            split: "train".into(),
            chosen_index: ci,
            candidate_count: 2,
            candidate_actions: vec!["opt_a".into(), "opt_b".into()],
            outcome_reward: rw,
            hidden: h,
            next_state_id: None,
            next_hidden: None,
        };
        let r1 = mk_row(
            "c1",
            "cal_ep",
            1,
            1.0,
            vec![0.4, -0.3, 0.7, 0.2, -0.5, 0.6, 0.1, -0.4],
        );
        let r2 = mk_row(
            "c2",
            "cal_ep2",
            0,
            0.2,
            vec![-0.6, 0.5, -0.2, 0.8, 0.3, -0.7, 0.4, 0.1],
        );
        let clock = ClockProfileSpec::default();
        let (cal_v3, cal_wins) =
            build_episode_windows_from_rows(&[&r1, &r2], 6, clock.step_seconds).unwrap();
        let mut s0 = ForecastHeadV3::try_new(8, 6, 6, TargetEncoderMode::Frozen, 77).unwrap();
        s0.compute_value.w_value = vec![1.2, -0.9, 0.8, -1.1, 0.7, -0.6];
        let mut jam_cfg = JamPredictorConfig::jam_libero_small();
        (
            jam_cfg.dim,
            jam_cfg.depth,
            jam_cfg.heads,
            jam_cfg.dim_head,
            jam_cfg.mlp_dim,
        ) = (32, 2, 2, 16, 64);
        jam_cfg.delta_hidden_dim = 64;
        let jam = Arc::new(build_random_jam_predictor(&jam_cfg, 123));
        let obs = ObservationSiteContract::from_runtime_feature_mode(
            "a".repeat(64),
            "tier0_final_norm",
            8,
            1,
            1,
            "cpu",
        )
        .unwrap();
        let mut adapters =
            JamCompositeAdapterWeights::try_new_seeded_with_jam_dim(6, 6, 32, 4, 99).unwrap();
        adapters.bridge.gate = 0.0;
        let mut comp =
            JamResidualPredictor::try_new(s0, jam, adapters, None, "cal-test", obs).unwrap();

        let (t_lin, e_lin) = calibrate_forecast_v3(&comp.jev_head, &cal_v3, 0.05).unwrap();
        let (t_g0, e_g0) =
            calibrate_composite_predictor_replay(&comp, &cal_wins, 0.05, &clock).unwrap();
        assert_eq!(t_lin.to_bits(), t_g0.to_bits());
        assert!((e_lin - e_g0).abs() < 1e-12);

        comp.adapters.bridge.gate = 4.5;
        for v in &mut comp.adapters.bridge.u_mat {
            *v *= 6.0;
        }
        for v in &mut comp.adapters.bridge.v_mat {
            *v *= 6.0;
        }
        let (t_jam, e_jam) =
            calibrate_composite_predictor_replay(&comp, &cal_wins, 0.05, &clock).unwrap();
        assert!(
            t_jam.to_bits() != t_lin.to_bits() || (e_jam - e_lin).abs() > 1e-9,
            "open JAM bridge residual must alter predictor-matched replay calibration"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
