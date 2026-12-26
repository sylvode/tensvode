//! Verified native differentiable training compiler (`D03`, R2 `§2.2` row 5, `§6.2–§6.4`, `§7.2`,
//! `§8.1`, `V03`, `V04`, `V12`).
//!
//! Produces an execution-mode-invariant [`NativeTrainPlan`] (`Resident`, `StreamSync`, and
//! `StreamAsync` share an identical `math_plan_digest`) and a derived physical [`StreamPlan`],
//! enforcing:
//! - Legacy `T2Rejected` on `ComposeFamilyId::DenseGgufDirect` / bare GGUF and non-frozen quantized
//!   trunks (`V12` — dequantized approximations NEVER masquerade as full-precision masters).
//! - Strict positive 8-tuple [`CapabilityKey`] matching (`family × source_layout × dtype × backend ×
//!   scope × op × direction × mode`) BEFORE large memory allocations (`V12`).
//! - Canonical alias group resolution before bucketing (`V03`), checked memory admission (`V04`),
//!   and stage-honest trainable parameter validation (forbidding zero-param no-ops or head-only
//!   runs claiming `S3` joint or `FullParam` status, `V12`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_ir::{
    CapabilityKey, ComposeFamilyId, NativeTrainPlan, RegionKind, StreamExecutionMode, StreamPlan,
    StreamRunConfigV1, TV_NATIVE_TRAIN_PLAN_SCHEMA_V1, TV_STREAM_PLAN_SCHEMA_V1, TaskObjectiveKind,
    TrainableScopeKind, TrainingStageId, VerifiedGraph, VisitPhase, VisitPlanSpec, WeightRef,
    sha256_hex,
};

/// Resolves the canonical 8-tuple [`CapabilityKey`] list required to execute `run_cfg` on
/// `verified` with `trainable_param_ids` (`§8.1`, `V12`).
pub fn required_capabilities_for_training(
    verified: &VerifiedGraph,
    run_cfg: &StreamRunConfigV1,
    trainable_param_ids: &[String],
) -> CoreResult<Vec<CapabilityKey>> {
    let spec = verified.spec();
    let sem_digest = verified.semantic_digest();
    if run_cfg.execution.devices.is_empty() {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("execution.devices".to_string()),
            "at least 1 target device index",
            "[]",
            "specify non-empty execution.devices in tv-stream-run/v1",
        )));
    }
    let mut unique_devs = BTreeSet::new();
    for &d in &run_cfg.execution.devices {
        if !unique_devs.insert(d) {
            return Err(CoreError::Config(
                "duplicate device ID in StreamRunConfigV1 execution.devices",
            ));
        }
    }

    let family = spec.family.as_str();
    let source_layout = infer_source_layout(spec);
    let dtype = run_cfg.execution.compute.trim().to_ascii_lowercase();
    let backend = normalize_backend_family(&run_cfg.execution.backend);
    let scope = scope_label(run_cfg.scope.kind).to_string();
    let mode = mode_label(run_cfg.execution.mode).to_string();

    let mk = |op: &str, direction: &str| CapabilityKey {
        family: family.clone(),
        source_layout: source_layout.clone(),
        dtype: dtype.clone(),
        backend: backend.clone(),
        scope: scope.clone(),
        op: op.to_string(),
        direction: direction.to_string(),
        mode: mode.clone(),
    };

    let mut req = BTreeSet::new();

    // Base head / projection VJP requirement.
    match run_cfg.scope.kind {
        TrainableScopeKind::JointLora => {
            req.insert(mk("lora_vjp", "backward"));
        }
        TrainableScopeKind::HeadsOnly
        | TrainableScopeKind::SelectedParams
        | TrainableScopeKind::FullParam => {
            req.insert(mk("linear_vjp", "backward"));
        }
    }

    // Active task loss VJPs.
    let w = &run_cfg.objective.weights;
    if w.weight_for(TaskObjectiveKind::Lm) > 0.0 || w.weight_for(TaskObjectiveKind::Choice) > 0.0 {
        req.insert(mk("cross_entropy_vjp", "backward"));
    }
    if w.weight_for(TaskObjectiveKind::Successor) > 0.0 {
        req.insert(mk("latent_successor_vjp", "backward"));
    }

    // Trunk backward VJPs whenever any trunk weight or shared trunk adapter is trainable.
    let trains_trunk = run_cfg.scope.kind != TrainableScopeKind::HeadsOnly
        || trainable_param_ids.iter().any(|p| is_trunk_param_id(p));
    if trains_trunk {
        req.insert(mk("rmsnorm_dx", "backward"));
        match spec.family {
            ComposeFamilyId::DenseHf | ComposeFamilyId::MicroSecHybrid => {
                req.insert(mk("gqa_attention_vjp", "backward"));
                req.insert(mk("rope_vjp", "backward"));
                req.insert(mk("swiglu_vjp", "backward"));
            }
            ComposeFamilyId::Inkling2Fixed | ComposeFamilyId::Inkling2VarLoop => {
                req.insert(mk("gqa_attention_vjp", "backward"));
                req.insert(mk("short_conv_vjp", "backward"));
                req.insert(mk("loop_controller_vjp", "backward"));
                req.insert(mk("moe_topk_vjp", "backward"));
            }
            ComposeFamilyId::Qwen4Production | ComposeFamilyId::Qwen4Reference => {
                req.insert(mk("gqa_attention_vjp", "backward"));
                req.insert(mk("deltanet_vjp", "backward"));
                req.insert(mk("short_conv_vjp", "backward"));
                req.insert(mk("hc_stream_vjp", "backward"));
                req.insert(mk("ple_vjp", "backward"));
                req.insert(mk("moe_topk_vjp", "backward"));
            }
            _ => {}
        }
    }

    // Full-parameter or trainable norm/embedding requires `rmsnorm_dgamma` & `embedding_scatter_add` (`V12`).
    let has_trainable_norm = trainable_param_ids
        .iter()
        .any(|p| p.contains("norm") || p.contains("gamma"));
    let has_trainable_embed = trainable_param_ids
        .iter()
        .any(|p| p.contains("embed") || p.contains("token_embd"));
    if run_cfg.scope.kind == TrainableScopeKind::FullParam || has_trainable_norm {
        req.insert(mk("rmsnorm_dgamma", "backward"));
    }
    if run_cfg.scope.kind == TrainableScopeKind::FullParam || has_trainable_embed {
        req.insert(mk("embedding_scatter_add", "backward"));
    }

    // Custom composite graph nodes.
    if spec.nodes.iter().any(|n| {
        matches!(n.op.as_str(), "CrossModelBridge" | "LowRankBridge")
            || n.attrs
                .get("native_role")
                .is_some_and(|r| r == "NativeForecastHead")
    }) && (w.weight_for(TaskObjectiveKind::Successor) > 0.0
        || trainable_param_ids
            .iter()
            .any(|p| p.contains("jam") || p.contains("bridge") || p.contains("forecast")))
    {
        req.insert(mk("jam_bridge_vjp", "backward"));
    }
    if spec.nodes.iter().any(|n| n.op == "ZeroInitGatedWriteback")
        && trainable_param_ids.iter().any(|p| p.contains("writeback"))
    {
        req.insert(mk("gated_writeback_vjp", "backward"));
    }

    // Asynchronous multi-slot streaming requires real async DMA + event timeline capability (`V12`).
    if run_cfg.execution.mode == StreamExecutionMode::StreamAsync {
        req.insert(mk("async_dma_event", "system"));
    }

    // Homogeneous multi-device training requires verified collective SUM backend (`NCCL` / `RCCL`, `V12`).
    if run_cfg.execution.devices.len() > 1 {
        let collective_op = match backend.as_str() {
            "cuda" => "nccl_allreduce_sum",
            "rocm" => "rccl_allreduce_sum",
            _ => "host_or_unsupported_multi_device_allreduce_sum",
        };
        req.insert(mk(collective_op, "collective"));
    }

    Ok(req.into_iter().collect())
}

/// Compiles a verified [`NativeTrainPlan`] and physical [`StreamPlan`] fail-closed (`D03`).
///
/// Guarantees `NativeTrainPlan.math_plan_digest` is bit-identical across `Resident`, `StreamSync`,
/// and `StreamAsync` for the same mathematical problem!
pub fn compile_native_training(
    verified: &VerifiedGraph,
    run_cfg: &StreamRunConfigV1,
    available_vjps: &BTreeSet<CapabilityKey>,
    param_lengths: &BTreeMap<String, usize>,
    alias_groups: &BTreeMap<String, Vec<String>>,
) -> CoreResult<(NativeTrainPlan, StreamPlan)> {
    run_cfg.validate_strict(false)?;
    let spec = verified.spec();
    let sem_digest = verified.semantic_digest();

    // 1. Legacy T2Rejected enforcement on bare GGUF / dequantized working approximations (`V12`).
    let source_layout = infer_source_layout(spec);
    if spec.family == ComposeFamilyId::DenseGgufDirect || is_bare_gguf_layout(&source_layout) {
        if run_cfg.scope.kind == TrainableScopeKind::FullParam
            || !run_cfg.scope.frozen_trunk_weights
            || spec.family == ComposeFamilyId::DenseGgufDirect
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BackendCap,
                sem_digest,
                None,
                Some("source_layout".to_string()),
                "full-precision SafeTensors master or frozen verified quantized base + trainable LoRA/heads",
                format!(
                    "family={} layout={} scope={:?}",
                    spec.family.as_str(),
                    source_layout,
                    run_cfg.scope.kind
                ),
                "direct GGUF backprop (T2Rejected) is forbidden; dequantized approximations cannot masquerade as full-precision masters",
            )));
        }
    }

    // Quantized trunk weights (TVQPACK / NF4 / GGML) MUST remain frozen; only verified adapters/heads can train (`§6.3`, `V12`).
    let has_quantized_trunk = matches!(
        spec.family,
        ComposeFamilyId::Inkling2Fixed
            | ComposeFamilyId::Inkling2VarLoop
            | ComposeFamilyId::Qwen4Production
    ) && spec.weights.iter().any(is_quantized_weight_ref);
    if has_quantized_trunk
        && (!run_cfg.scope.frozen_trunk_weights
            || run_cfg.scope.kind == TrainableScopeKind::FullParam)
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("scope".to_string()),
            "frozen_trunk_weights=true with HeadsOnly or JointLora on quantized trunk",
            format!(
                "kind={:?} frozen_trunk_weights={}",
                run_cfg.scope.kind, run_cfg.scope.frozen_trunk_weights
            ),
            "quantized base weights support frozen verified views + trainable LoRA/head deltas only",
        )));
    }

    // 2. Stage vs Scope honesty checks (`§6.4`, `V12`).
    enforce_stage_scope_honesty(run_cfg, sem_digest)?;

    // 3. Parameter length validation, alias canonicalization (`V03`), and trainable/frozen partition.
    if param_lengths.is_empty() {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            sem_digest,
            None,
            Some("param_lengths".to_string()),
            "non-empty physical parameter catalog",
            "0 parameters",
            "populate param_lengths from verified artifact catalog before compiling training",
        )));
    }
    for (pid, &len) in param_lengths {
        if len == 0 {
            return Err(CoreError::InvalidLayout(
                "zero-length parameter tensor rejected in compile_native_training",
            ));
        }
        if pid.trim().is_empty() {
            return Err(CoreError::Config(
                "empty parameter identifier in param_lengths",
            ));
        }
    }

    let weight_by_id: BTreeMap<&str, &WeightRef> = spec
        .weights
        .iter()
        .map(|w| (w.param_id.as_str(), w))
        .collect();

    let canonical_alias_groups =
        canonicalize_and_validate_aliases(spec, param_lengths, alias_groups, sem_digest)?;
    let mut member_to_canonical: BTreeMap<String, String> = BTreeMap::new();
    for (canon, members) in &canonical_alias_groups {
        for m in members {
            member_to_canonical.insert(m.clone(), canon.clone());
        }
    }

    let mut trainable_set = BTreeSet::new();
    let mut frozen_set = BTreeSet::new();
    for pid in param_lengths.keys() {
        let canon = member_to_canonical
            .get(pid)
            .cloned()
            .unwrap_or_else(|| pid.clone());
        let is_trainable = classify_param_trainable(
            pid,
            weight_by_id.get(pid.as_str()).copied(),
            run_cfg,
            sem_digest,
        )?;
        if is_trainable {
            trainable_set.insert(canon);
        } else {
            frozen_set.insert(canon);
        }
    }

    // Conflict check: an alias group cannot be simultaneously placed in trainable and frozen sets (`V03`).
    if let Some(conflict) = trainable_set.intersection(&frozen_set).next() {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::WeightAlias,
            sem_digest,
            Some(conflict.clone()),
            Some("trainable".to_string()),
            "uniform trainability across aliased parameters",
            format!("conflicting trainable/frozen state on alias canonical `{conflict}`"),
            "mark all aliases of the same physical parameter uniformly trainable or frozen",
        )));
    }

    let trainable_param_ids: Vec<String> = trainable_set.into_iter().collect();
    let frozen_param_ids: Vec<String> = frozen_set.into_iter().collect();

    // Reject zero-trainable-parameter no-op plans and fake full-param / fake S3 head-only plans (`V12`).
    if trainable_param_ids.is_empty() {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("trainable_param_ids".to_string()),
            ">= 1 trainable physical parameter",
            "0 trainable parameters (no-op training rejected)",
            "configure trainable parameters matching the selected stage and scope",
        )));
    }
    let any_trunk_trainable = trainable_param_ids.iter().any(|p| is_trunk_param_id(p));
    if run_cfg.stage == TrainingStageId::S3 && !any_trunk_trainable {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("stage.S3".to_string()),
            "at least one shared trunk or trunk-LoRA parameter trainable in S3 joint stage",
            format!("head-only trainable set: {trainable_param_ids:?}"),
            "S3 joint stage forbids head-only training; include shared trunk LoRA or trunk parameters",
        )));
    }
    if run_cfg.scope.kind == TrainableScopeKind::FullParam
        && (!any_trunk_trainable
            || !frozen_param_ids
                .iter()
                .all(|p| is_stop_grad_target_param(p)))
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("scope.full_param".to_string()),
            "all trunk and head parameters trainable (except stop-grad target encoder)",
            format!("trainable_trunk={any_trunk_trainable}, frozen={frozen_param_ids:?}"),
            "head-only or partially frozen trunk runs cannot claim FullParam status (V12)",
        )));
    }

    // 4. Positive 8-tuple `CapabilityKey` check BEFORE large allocations (`V12`).
    let required_caps =
        required_capabilities_for_training(verified, run_cfg, &trainable_param_ids)?;
    for cap in &required_caps {
        if !available_vjps.contains(cap) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BackendCap,
                sem_digest,
                Some(cap.op.clone()),
                Some(cap.canonical_id()),
                "registered Verified/Implemented CapabilityKey in available_vjps",
                format!("missing capability {}", cap.canonical_id()),
                "register verified VJP/DMA/collective capability for this family×backend×scope×mode or choose a supported configuration",
            )));
        }
    }

    // Reject zero-weight objective no-op (`V12`).
    let any_positive_objective = TaskObjectiveKind::ALL
        .iter()
        .any(|&k| run_cfg.objective.weights.weight_for(k) > 0.0);
    if !any_positive_objective {
        return Err(CoreError::Config(
            "all TaskObjectiveWeights are zero; no-op training run rejected",
        ));
    }

    // 5. Checked memory admission for host master/moments/candidate & device slots (`§7.3–§7.4`, `V04`).
    let (est_host_bytes, est_device_bytes, max_single_visit_bytes) = estimate_checked_memory_peaks(
        spec,
        run_cfg,
        param_lengths,
        &trainable_param_ids,
        &frozen_param_ids,
    )?;
    let host_limit_bytes = run_cfg
        .limits_mib
        .host_total
        .checked_mul(1024 * 1024)
        .ok_or(CoreError::ResourceExhausted("host_total MiB byte overflow"))?;
    if est_host_bytes > host_limit_bytes {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BudgetExceeded,
            sem_digest,
            None,
            Some("limits_mib.host_total".to_string()),
            format!("<= {host_limit_bytes} bytes"),
            format!("{est_host_bytes} bytes"),
            "reduce trainable parameter scope, disable RAM candidate staging, or raise host memory budget",
        )));
    }
    let usable_device_bytes = run_cfg
        .limits_mib
        .device_each
        .saturating_sub(run_cfg.limits_mib.device_reserve)
        .checked_mul(1024 * 1024)
        .ok_or(CoreError::ResourceExhausted(
            "device_each MiB byte overflow",
        ))?;
    let bucket_limit_bytes = (run_cfg.stream.bucket_mib as u64)
        .checked_mul(1024 * 1024)
        .ok_or(CoreError::ResourceExhausted("bucket_mib byte overflow"))?;
    if est_device_bytes > usable_device_bytes || max_single_visit_bytes > usable_device_bytes {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BudgetExceeded,
            sem_digest,
            None,
            Some("limits_mib.device_each".to_string()),
            format!("<= {usable_device_bytes} usable device bytes"),
            format!("peak={est_device_bytes} single_visit={max_single_visit_bytes}"),
            "increase device_each budget or shard oversized visit tensors along a verified axis",
        )));
    }
    let max_trainable_single_bytes = trainable_param_ids
        .iter()
        .filter_map(|p| param_lengths.get(p))
        .copied()
        .max()
        .unwrap_or(0) as u64
        * 4;
    if run_cfg.execution.mode != StreamExecutionMode::Resident
        && max_trainable_single_bytes > bucket_limit_bytes
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BudgetExceeded,
            sem_digest,
            None,
            Some("stream.bucket_mib".to_string()),
            format!("single trainable tensor <= {bucket_limit_bytes} bytes"),
            format!("{max_trainable_single_bytes} bytes"),
            "raise stream.bucket_mib or split parameter along a verified shard axis (V04)",
        )));
    }

    // 6. Build mode-invariant `NativeTrainPlan` (`Resident` == `StreamSync` == `StreamAsync`).
    let base_weights_sha256 = spec
        .source_digests
        .get("base_content_sha256")
        .cloned()
        .unwrap_or_else(|| sha256_hex(sem_digest.as_bytes()));
    let template_sha256 = spec
        .source_digests
        .get("template_sha256")
        .cloned()
        .unwrap_or_else(|| sha256_hex(format!("native-template-v1:{sem_digest}").as_bytes()));
    let observation_contracts = derive_mode_invariant_observation_contracts(spec, sem_digest);

    let mut math_plan = NativeTrainPlan {
        schema: TV_NATIVE_TRAIN_PLAN_SCHEMA_V1.to_string(),
        graph_semantic_digest: sem_digest.to_string(),
        base_weights_sha256,
        template_sha256,
        observation_contracts,
        stage: run_cfg.stage,
        scope_kind: run_cfg.scope.kind,
        trainable_param_ids: trainable_param_ids.clone(),
        frozen_param_ids,
        canonical_alias_groups,
        objective_weights: run_cfg.objective.weights,
        reduction_rule: run_cfg.objective.reduction.clone(),
        cost_spec: run_cfg.cost,
        optimizer: run_cfg.optimizer.clone(),
        compute_dtype: run_cfg.execution.compute.clone(),
        seed: run_cfg.seed,
        math_plan_digest: String::new(),
    };
    let math_digest = math_plan.seal_math_digest()?;

    // 7. Build physical `StreamPlan` derived from `math_plan`.
    let (visits, checkpointed_layers) = build_stream_visit_schedule(
        verified,
        run_cfg,
        &trainable_param_ids,
        &member_to_canonical,
    );
    let mut stream_plan = StreamPlan {
        schema: TV_STREAM_PLAN_SCHEMA_V1.to_string(),
        math_plan_digest: math_digest,
        stream_plan_digest: String::new(),
        mode: run_cfg.execution.mode,
        backend: run_cfg.execution.backend.clone(),
        devices: run_cfg.execution.devices.clone(),
        limits_mib: run_cfg.limits_mib,
        queue_spec: run_cfg.stream.clone(),
        visits,
        checkpointed_layers,
        estimated_peak_host_bytes: est_host_bytes,
        estimated_peak_device_bytes: est_device_bytes,
    };
    let _ = stream_plan.seal_stream_digest()?;

    Ok((math_plan, stream_plan))
}

fn enforce_stage_scope_honesty(run_cfg: &StreamRunConfigV1, sem_digest: &str) -> CoreResult<()> {
    match run_cfg.stage {
        TrainingStageId::S0
            if run_cfg.scope.kind != TrainableScopeKind::HeadsOnly
                || !run_cfg.scope.frozen_trunk_weights
                || run_cfg.scope.train_shared_adapters =>
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BackendCap,
                sem_digest,
                None,
                Some("stage.S0".to_string()),
                "HeadsOnly with frozen_trunk_weights=true and train_shared_adapters=false",
                format!("{:?}", run_cfg.scope),
                "S0 trains direct/value/linear-successor heads atop a strictly frozen trunk",
            )));
        }
        TrainingStageId::S3 if run_cfg.scope.kind == TrainableScopeKind::HeadsOnly => {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BackendCap,
                sem_digest,
                None,
                Some("stage.S3".to_string()),
                "JointLora, SelectedParams, or FullParam",
                "HeadsOnly",
                "S3 joint stage forbids HeadsOnly scope (§6.4, V12)",
            )));
        }
        _ => {}
    }
    if run_cfg.scope.kind == TrainableScopeKind::JointLora {
        let rank_ok = run_cfg.scope.rank.is_some_and(|r| r > 0);
        let alpha_ok = run_cfg
            .scope
            .alpha
            .is_some_and(|a| a.is_finite() && a > 0.0);
        if !rank_ok || !alpha_ok {
            return Err(CoreError::Config(
                "JointLora scope requires positive finite rank and alpha",
            ));
        }
    }
    if run_cfg.scope.kind == TrainableScopeKind::FullParam && run_cfg.scope.frozen_trunk_weights {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("scope.full_param".to_string()),
            "frozen_trunk_weights == false",
            "frozen_trunk_weights == true",
            "FullParam cannot freeze trunk weights (V12)",
        )));
    }
    Ok(())
}

fn canonicalize_and_validate_aliases(
    spec: &tensvode_model_ir::GraphSpec,
    param_lengths: &BTreeMap<String, usize>,
    alias_groups: &BTreeMap<String, Vec<String>>,
    sem_digest: &str,
) -> CoreResult<BTreeMap<String, Vec<String>>> {
    let mut merged: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for w in &spec.weights {
        if let Some(ref ag) = w.alias_group
            && param_lengths.contains_key(&w.param_id)
        {
            merged
                .entry(ag.clone())
                .or_default()
                .insert(w.param_id.clone());
        }
    }
    for (group_name, members) in alias_groups {
        if members.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightAlias,
                sem_digest,
                Some(group_name.clone()),
                None,
                "non-empty alias member list",
                "[]",
                "remove empty alias groups",
            )));
        }
        let entry = merged.entry(group_name.clone()).or_default();
        for m in members {
            if !param_lengths.contains_key(m) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightAlias,
                    sem_digest,
                    Some(group_name.clone()),
                    Some(m.clone()),
                    "existing parameter in param_lengths",
                    format!("orphan alias target `{m}`"),
                    "bind all alias group members to declared physical parameters (V03)",
                )));
            }
            entry.insert(m.clone());
        }
    }

    let mut canonical_map = BTreeMap::new();
    let mut seen_member_owner: BTreeMap<String, String> = BTreeMap::new();
    for (group_name, set) in merged {
        let members: Vec<String> = set.into_iter().collect();
        let Some(first) = members.first() else {
            continue;
        };
        let expected_len = param_lengths[first];
        for m in &members {
            if param_lengths[m] != expected_len {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightAlias,
                    sem_digest,
                    Some(group_name.clone()),
                    Some(m.clone()),
                    format!("{expected_len} elements matching `{first}`"),
                    format!("{} elements", param_lengths[m]),
                    "aliased parameters must have identical element counts",
                )));
            }
            if let Some(prev_canon) = seen_member_owner.insert(m.clone(), first.clone())
                && prev_canon != *first
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightAlias,
                    sem_digest,
                    Some(group_name.clone()),
                    Some(m.clone()),
                    format!("single canonical alias owner `{prev_canon}`"),
                    format!("second alias owner `{first}`"),
                    "each parameter may belong to at most one canonical alias group",
                )));
            }
        }
        canonical_map.insert(first.clone(), members);
    }
    Ok(canonical_map)
}

fn classify_param_trainable(
    pid: &str,
    wref: Option<&WeightRef>,
    run_cfg: &StreamRunConfigV1,
    sem_digest: &str,
) -> CoreResult<bool> {
    if is_stop_grad_target_param(pid) {
        if wref.is_some_and(|w| w.trainable) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                sem_digest,
                Some(pid.to_string()),
                Some("target_encoder".to_string()),
                "stop-gradient frozen target encoder",
                "trainable=true",
                "target encoder parameters must remain stop-grad frozen (§6.1)",
            )));
        }
        return Ok(false);
    }
    let is_adapter = pid.contains("lora") || pid.contains("adapter");
    let is_trunk = is_trunk_param_id(pid);
    match run_cfg.scope.kind {
        TrainableScopeKind::HeadsOnly => {
            if is_trunk {
                if wref.is_some_and(|w| w.trainable) {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::BackendCap,
                        sem_digest,
                        Some(pid.to_string()),
                        Some("scope.heads_only".to_string()),
                        "frozen trunk parameter",
                        "trainable trunk parameter under HeadsOnly",
                        "switch scope to JointLora, SelectedParams, or FullParam to train trunk parameters",
                    )));
                }
                Ok(false)
            } else {
                Ok(wref.is_none_or(|w| w.trainable))
            }
        }
        TrainableScopeKind::JointLora => {
            if is_adapter {
                Ok(run_cfg.scope.train_shared_adapters && wref.is_none_or(|w| w.trainable))
            } else if is_trunk {
                if !run_cfg.scope.frozen_trunk_weights && wref.is_some_and(|w| w.trainable) {
                    Ok(true)
                } else {
                    Ok(false)
                }
            } else {
                Ok(wref.is_none_or(|w| w.trainable))
            }
        }
        TrainableScopeKind::SelectedParams => Ok(wref.is_some_and(|w| w.trainable)),
        TrainableScopeKind::FullParam => Ok(true),
    }
}

fn estimate_checked_memory_peaks(
    spec: &tensvode_model_ir::GraphSpec,
    run_cfg: &StreamRunConfigV1,
    param_lengths: &BTreeMap<String, usize>,
    trainable_ids: &[String],
    frozen_ids: &[String],
) -> CoreResult<(u64, u64, u64)> {
    let mut p_elems = 0_u64;
    for pid in trainable_ids {
        let len = *param_lengths.get(pid).unwrap_or(&0) as u64;
        p_elems = p_elems
            .checked_add(len)
            .ok_or(CoreError::ResourceExhausted(
                "trainable element count overflow",
            ))?;
    }
    let mut frozen_elems = 0_u64;
    for pid in frozen_ids {
        let len = *param_lengths.get(pid).unwrap_or(&0) as u64;
        frozen_elems = frozen_elems
            .checked_add(len)
            .ok_or(CoreError::ResourceExhausted(
                "frozen element count overflow",
            ))?;
    }

    // §7.4: FP32 master + m + v + grad = 16P bytes, plus 12P RAM candidate staging when candidate == "ram".
    let per_trainable_host: u64 = if run_cfg.stream.candidate == "ram" {
        28
    } else {
        16
    };
    let master_and_opt_bytes = p_elems
        .checked_mul(per_trainable_host)
        .ok_or(CoreError::ResourceExhausted("host optimizer byte overflow"))?;
    let pinned_bytes = run_cfg
        .limits_mib
        .pinned_subset
        .checked_mul(1024 * 1024)
        .ok_or(CoreError::ResourceExhausted("pinned_subset byte overflow"))?;
    let est_host_bytes = master_and_opt_bytes
        .checked_add(pinned_bytes)
        .ok_or(CoreError::ResourceExhausted("total host memory overflow"))?;

    let compute_elem_bytes: u64 = match run_cfg.execution.compute.as_str() {
        "fp16" | "bf16" => 2,
        _ => 4,
    };
    let max_param_elems = param_lengths.values().copied().max().unwrap_or(0) as u64;
    let single_visit_bytes = max_param_elems
        .checked_mul(compute_elem_bytes)
        .ok_or(CoreError::ResourceExhausted("single visit byte overflow"))?;
    let seq_act_bytes = (run_cfg.data.max_seq_len.max(1) as u64)
        .checked_mul(spec.hidden_dim.max(1) as u64)
        .and_then(|v| v.checked_mul(4))
        .ok_or(CoreError::ResourceExhausted(
            "activation boundary byte overflow",
        ))?;

    let grad_pool_bytes = (run_cfg.stream.grad_slabs as u64)
        .checked_mul(run_cfg.stream.bucket_mib as u64)
        .and_then(|v| v.checked_mul(1024 * 1024))
        .ok_or(CoreError::ResourceExhausted("grad slab pool byte overflow"))?;

    let est_device_bytes = match run_cfg.execution.mode {
        StreamExecutionMode::Resident => p_elems
            .checked_add(frozen_elems)
            .and_then(|tot| tot.checked_mul(compute_elem_bytes))
            .and_then(|w| w.checked_add(p_elems.saturating_mul(12)))
            .and_then(|w| w.checked_add(seq_act_bytes))
            .ok_or(CoreError::ResourceExhausted(
                "resident device memory overflow",
            ))?,
        StreamExecutionMode::StreamSync | StreamExecutionMode::StreamAsync => {
            (run_cfg.stream.weight_slots as u64)
                .checked_mul(single_visit_bytes)
                .and_then(|w| w.checked_add(grad_pool_bytes))
                .and_then(|w| w.checked_add(seq_act_bytes))
                .ok_or(CoreError::ResourceExhausted(
                    "streaming device memory overflow",
                ))?
        }
    };

    Ok((est_host_bytes, est_device_bytes, single_visit_bytes))
}

fn derive_mode_invariant_observation_contracts(
    spec: &tensvode_model_ir::GraphSpec,
    sem_digest: &str,
) -> BTreeMap<String, String> {
    let mut contracts = BTreeMap::new();
    for node in &spec.nodes {
        if node.op == "TapObserver"
            && node
                .attrs
                .get("native_role")
                .is_some_and(|r| r == "CausalBoundaryReadout")
        {
            let site = node
                .attrs
                .get("tap_site")
                .cloned()
                .unwrap_or_else(|| node.stable_id.clone());
            let sel = node
                .attrs
                .get("token_selector")
                .cloned()
                .unwrap_or_else(|| "causal".to_string());
            let pass = node
                .attrs
                .get("pass_index")
                .cloned()
                .unwrap_or_else(|| "1".to_string());
            let digest = sha256_hex(
                format!(
                    "obs-v1|{}|{}|{}|{}|{}",
                    sem_digest, site, sel, pass, spec.hidden_dim
                )
                .as_bytes(),
            );
            contracts.insert(node.stable_id.clone(), digest);
        }
    }
    if contracts.is_empty() {
        contracts.insert(
            "epilogue".to_string(),
            sha256_hex(format!("obs-v1|{sem_digest}|epilogue|{}", spec.hidden_dim).as_bytes()),
        );
    }
    contracts
}

fn build_stream_visit_schedule(
    verified: &VerifiedGraph,
    run_cfg: &StreamRunConfigV1,
    trainable_ids: &[String],
    member_to_canonical: &BTreeMap<String, String>,
) -> (Vec<VisitPlanSpec>, Vec<bool>) {
    let spec = verified.spec();
    let slots = run_cfg.stream.weight_slots.max(1);
    let trainable_set: BTreeSet<&str> = trainable_ids.iter().map(String::as_str).collect();
    let repeat_passes = spec
        .regions
        .iter()
        .find_map(|r| match &r.kind {
            RegionKind::Repeat { default_passes, .. } => Some(*default_passes),
            _ => None,
        })
        .unwrap_or(1);
    let repeat_region_ids: BTreeSet<&str> = spec
        .regions
        .iter()
        .filter(|r| matches!(r.kind, RegionKind::Repeat { .. }))
        .map(|r| r.region_id.as_str())
        .collect();

    let mut forward_visits = Vec::new();
    let mut max_layer = 0_usize;
    for nid in verified.topological_order() {
        let Some(node) = spec.nodes.iter().find(|n| n.stable_id == *nid) else {
            continue;
        };
        if let Some(l) = node.physical_layer {
            max_layer = max_layer.max(l + 1);
        }
        let passes = if repeat_region_ids.contains(node.region_id.as_str()) {
            repeat_passes
        } else {
            1
        };
        let bwd_params: Vec<String> = node
            .params
            .iter()
            .map(|p| {
                member_to_canonical
                    .get(p)
                    .cloned()
                    .unwrap_or_else(|| p.clone())
            })
            .filter(|canon| trainable_set.contains(canon.as_str()))
            .collect();
        for p in 0..passes {
            let ord = forward_visits.len();
            forward_visits.push(VisitPlanSpec {
                visit_ordinal: ord,
                graph_node: node.stable_id.clone(),
                physical_layer: node.physical_layer,
                pass: p + 1,
                visit: ord,
                phase: VisitPhase::Forward,
                slot_index: ord % slots,
                input_deps: node.inputs.clone(),
                state_reads: Vec::new(),
                state_writes: Vec::new(),
                save_boundary: run_cfg.stream.replay != "none" || p > 0,
                recompute_segment_id: ord as u32,
                backward_param_ids: bwd_params.clone(),
            });
        }
    }

    let mut all_visits = forward_visits.clone();
    for fv in forward_visits.iter().rev() {
        let ord = all_visits.len();
        all_visits.push(VisitPlanSpec {
            visit_ordinal: ord,
            graph_node: fv.graph_node.clone(),
            physical_layer: fv.physical_layer,
            pass: fv.pass,
            visit: fv.visit,
            phase: VisitPhase::RecomputeAndBackward,
            slot_index: ord % slots,
            input_deps: fv.input_deps.clone(),
            state_reads: fv.state_reads.clone(),
            state_writes: Vec::new(),
            save_boundary: false,
            recompute_segment_id: fv.recompute_segment_id,
            backward_param_ids: fv.backward_param_ids.clone(),
        });
    }

    let checkpointed_layers =
        vec![run_cfg.execution.mode != StreamExecutionMode::Resident; max_layer.max(1)];
    (all_visits, checkpointed_layers)
}

fn infer_source_layout(spec: &tensvode_model_ir::GraphSpec) -> String {
    if let Some(layout) = spec.source_digests.get("source_layout") {
        return layout.to_ascii_lowercase();
    }
    if spec.family == ComposeFamilyId::DenseGgufDirect {
        return "gguf".to_string();
    }
    for w in &spec.weights {
        let l = w.ggml_or_nf4_layout.to_ascii_lowercase();
        if l.contains("tvqpack") {
            return "tvqpack_v5".to_string();
        }
        if l.contains("gguf")
            || l.starts_with("q4_")
            || l.starts_with("q6_")
            || l.starts_with("q8_")
        {
            return "gguf".to_string();
        }
        if l.contains("nvfp4") {
            return "safetensors_nvfp4".to_string();
        }
    }
    "safetensors".to_string()
}

fn is_bare_gguf_layout(layout: &str) -> bool {
    layout == "gguf" || layout == "gguf_direct" || layout == "gguf_dequant_working_copy"
}

fn is_quantized_weight_ref(w: &WeightRef) -> bool {
    let l = w.ggml_or_nf4_layout.to_ascii_lowercase();
    let pid = w.param_id.to_ascii_lowercase();
    if pid.contains("lora") || pid.contains("adapter") || !is_trunk_param_id(&pid) {
        return false;
    }
    w.block_elems > 1
        || l.contains("tvqpack")
        || l.contains("nvfp4")
        || l.contains("nf4")
        || l.contains("gguf")
        || l.starts_with("q2_")
        || l.starts_with("q4_")
        || l.starts_with("q6_")
        || l.starts_with("q8_")
}

fn is_trunk_param_id(pid: &str) -> bool {
    let p = pid.to_ascii_lowercase();
    p.starts_with("core")
        || p.starts_with("trunk")
        || p.starts_with("backbone")
        || p.starts_with("blk.")
        || p.starts_with("layers.")
        || p.starts_with("model.layers.")
        || p.contains("embed_tokens")
        || p.contains("token_embd")
        || p.contains("final_norm")
        || p.contains("lm_head")
}

fn is_stop_grad_target_param(pid: &str) -> bool {
    pid.to_ascii_lowercase().contains("target_encoder")
}

fn normalize_backend_family(raw: &str) -> String {
    let low = raw.trim().to_ascii_lowercase();
    if low.starts_with("cuda") {
        "cuda".to_string()
    } else if low.starts_with("rocm") || low.starts_with("hip") {
        "rocm".to_string()
    } else if low.starts_with("metal") {
        "metal".to_string()
    } else if low.starts_with("cpu") {
        "cpu".to_string()
    } else {
        low
    }
}

const fn scope_label(kind: TrainableScopeKind) -> &'static str {
    match kind {
        TrainableScopeKind::HeadsOnly => "heads_only",
        TrainableScopeKind::JointLora => "joint_lora",
        TrainableScopeKind::SelectedParams => "selected_params",
        TrainableScopeKind::FullParam => "full_param",
    }
}

const fn mode_label(mode: StreamExecutionMode) -> &'static str {
    match mode {
        StreamExecutionMode::Resident => "resident",
        StreamExecutionMode::StreamSync => "stream_sync",
        StreamExecutionMode::StreamAsync => "stream_async",
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::native::compile_native_composite_graph;
    use tensvode_core_dtype::DType;
    use tensvode_model_ir::{
        DEFAULT_CONTEXT_BASELINE_1M, DimExpr, GraphSpec, NativeRecipeV1, NodeSpec, NormStage,
        OBS_SITE_EPILOGUE_POST_MIX_NORM, PortSpec, PosEncodingSpec, RegionSpec, SemanticTag,
        TV_COMPOSE_SCHEMA_V1, WeightProvenance,
    };

    fn build_verified_composite(family: ComposeFamilyId, layout: &str) -> VerifiedGraph {
        let raw_recipe =
            include_str!("../../../../../handoff/tv26/kit/native_examples/recipe.json");
        let mut recipe: NativeRecipeV1 = serde_json::from_str(raw_recipe).unwrap();
        recipe.example_only = false;
        recipe.family = family.as_str();
        if family == ComposeFamilyId::DenseHf {
            recipe.trunk.generation_passes = vec![1];
            recipe.taps.state = OBS_SITE_EPILOGUE_POST_MIX_NORM.to_string();
            recipe.taps.choice = OBS_SITE_EPILOGUE_POST_MIX_NORM.to_string();
        }
        let base = GraphSpec {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            opset: 1,
            family,
            model_name: "test-native".to_string(),
            hidden_dim: 64,
            vocab_size: 256,
            max_context_len: DEFAULT_CONTEXT_BASELINE_1M,
            inputs: BTreeMap::from([(
                "token_ids".to_string(),
                PortSpec {
                    dtype: DType::INT32,
                    shape: vec![DimExpr::Symbolic {
                        symbol: "T".to_string(),
                        min: 1,
                        max: Some(DEFAULT_CONTEXT_BASELINE_1M),
                    }],
                    layout: "row_major".to_string(),
                    device: "cpu".to_string(),
                    semantic_tag: SemanticTag::TokenIds,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::Unnormalized,
                    quant_scale: None,
                },
            )]),
            outputs: BTreeMap::from([(
                OBS_SITE_EPILOGUE_POST_MIX_NORM.to_string(),
                PortSpec {
                    dtype: DType::FP32,
                    shape: vec![DimExpr::Static(64)],
                    layout: "row_major".to_string(),
                    device: "cpu".to_string(),
                    semantic_tag: SemanticTag::Hidden,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::PostMixNorm,
                    quant_scale: None,
                },
            )]),
            nodes: vec![NodeSpec {
                stable_id: "core0.trunk".to_string(),
                op: "HybridBackbone".to_string(),
                op_version: 1,
                region_id: "trunk".to_string(),
                physical_layer: Some(0),
                attrs: BTreeMap::new(),
                inputs: vec!["token_ids".to_string()],
                outputs: vec![OBS_SITE_EPILOGUE_POST_MIX_NORM.to_string()],
                output_ports: BTreeMap::new(),
                input_ports: BTreeMap::new(),
                params: vec![
                    "core0.wq.base".to_string(),
                    "core0.wq.lora_a".to_string(),
                    "core0.rms_norm.gamma".to_string(),
                ],
                effects: Vec::new(),
            }],
            regions: vec![RegionSpec {
                region_id: "trunk".to_string(),
                kind: RegionKind::Sequence,
                node_ids: vec!["core0.trunk".to_string()],
                state_ids: Vec::new(),
            }],
            states: Vec::new(),
            weights: vec![
                WeightRef {
                    param_id: "core0.wq.base".to_string(),
                    artifact_sha256: "a".repeat(64),
                    tensor_key: "wq".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: layout.to_string(),
                    block_elems: if layout == "safetensors" { 1 } else { 32 },
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: layout == "safetensors",
                },
                WeightRef {
                    param_id: "core0.wq.lora_a".to_string(),
                    artifact_sha256: "a".repeat(64),
                    tensor_key: "wq.lora_a".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "row_major".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::ExplicitInit { seed: 42 },
                    trainable: true,
                },
                WeightRef {
                    param_id: "core0.rms_norm.gamma".to_string(),
                    artifact_sha256: "a".repeat(64),
                    tensor_key: "norm".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "row_major".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: layout == "safetensors",
                },
            ],
            observers: Vec::new(),
            source_digests: BTreeMap::from([
                ("base_content_sha256".to_string(), "a".repeat(64)),
                ("source_layout".to_string(), layout.to_string()),
            ]),
        };
        let digests = BTreeMap::from([
            ("direct".to_string(), "1".repeat(64)),
            ("forecast".to_string(), "2".repeat(64)),
            ("router".to_string(), "3".repeat(64)),
        ]);
        compile_native_composite_graph(&base, &recipe, &digests)
            .unwrap()
            .0
    }

    fn base_param_lengths(verified: &VerifiedGraph) -> BTreeMap<String, usize> {
        verified
            .spec()
            .weights
            .iter()
            .map(|w| (w.param_id.clone(), 512))
            .collect()
    }

    fn base_run_cfg() -> StreamRunConfigV1 {
        let raw = include_str!("../../../../../handoff/tv26/kit/native_examples/run.json");
        let mut cfg = StreamRunConfigV1::parse_json_strict(raw, true).unwrap();
        cfg.example_only = false;
        cfg
    }

    #[test]
    fn math_plan_digest_is_bit_identical_across_resident_stream_sync_and_stream_async() {
        let verified = build_verified_composite(ComposeFamilyId::Inkling2Fixed, "tvqpack_v5");
        let params = base_param_lengths(&verified);
        let mut digests = Vec::new();
        let mut stream_digests = BTreeSet::new();

        for (mode, slots) in [
            (StreamExecutionMode::Resident, 1),
            (StreamExecutionMode::StreamSync, 1),
            (StreamExecutionMode::StreamAsync, 2),
        ] {
            let mut cfg = base_run_cfg();
            cfg.execution.mode = mode;
            cfg.stream.weight_slots = slots;
            let trainable: Vec<String> = params.keys().cloned().collect();
            let caps: BTreeSet<CapabilityKey> =
                required_capabilities_for_training(&verified, &cfg, &trainable)
                    .unwrap()
                    .into_iter()
                    .collect();
            let (math, stream) =
                compile_native_training(&verified, &cfg, &caps, &params, &BTreeMap::new()).unwrap();
            assert_eq!(math.math_plan_digest, stream.math_plan_digest);
            digests.push(math.math_plan_digest);
            stream_digests.insert(stream.stream_plan_digest);
        }
        assert_eq!(digests[0], digests[1]);
        assert_eq!(digests[1], digests[2]);
        assert_eq!(stream_digests.len(), 3);
    }

    #[test]
    fn v12_negative_controls_reject_gguf_direct_missing_dgamma_rocm_nccl_async_and_fake_s3() {
        // 1. Bare GGUF source layout attempting non-frozen / full-param training -> rejected (T2Rejected)!
        let gguf_verified = build_verified_composite(ComposeFamilyId::DenseHf, "gguf");
        let gguf_params = base_param_lengths(&gguf_verified);
        let mut full_cfg = base_run_cfg();
        full_cfg.scope.kind = TrainableScopeKind::FullParam;
        full_cfg.scope.frozen_trunk_weights = false;
        let all_ids: Vec<String> = gguf_params.keys().cloned().collect();
        let gguf_caps: BTreeSet<CapabilityKey> =
            required_capabilities_for_training(&gguf_verified, &full_cfg, &all_ids)
                .unwrap()
                .into_iter()
                .collect();
        assert_eq!(
            compile_native_training(
                &gguf_verified,
                &full_cfg,
                &gguf_caps,
                &gguf_params,
                &BTreeMap::new()
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 2. DenseHf FullParam missing `rmsnorm_dgamma` -> rejected!
        let dense_verified = build_verified_composite(ComposeFamilyId::DenseHf, "safetensors");
        let dense_params = base_param_lengths(&dense_verified);
        let dense_ids: Vec<String> = dense_params.keys().cloned().collect();
        let full_caps: BTreeSet<CapabilityKey> =
            required_capabilities_for_training(&dense_verified, &full_cfg, &dense_ids)
                .unwrap()
                .into_iter()
                .collect();
        assert!(
            compile_native_training(
                &dense_verified,
                &full_cfg,
                &full_caps,
                &dense_params,
                &BTreeMap::new()
            )
            .is_ok()
        );
        let mut missing_dgamma = full_caps.clone();
        missing_dgamma.retain(|k| k.op != "rmsnorm_dgamma");
        assert_eq!(
            compile_native_training(
                &dense_verified,
                &full_cfg,
                &missing_dgamma,
                &dense_params,
                &BTreeMap::new()
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 3. Unregistered ROCm backward -> rejected!
        let mut rocm_cfg = full_cfg.clone();
        rocm_cfg.execution.backend = "rocm".to_string();
        assert_eq!(
            compile_native_training(
                &dense_verified,
                &rocm_cfg,
                &full_caps,
                &dense_params,
                &BTreeMap::new()
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 4. Multi-GPU without NCCL / RCCL capability -> rejected!
        let mut multi_gpu_cfg = full_cfg.clone();
        multi_gpu_cfg.execution.devices = vec![0, 1];
        let mut multi_caps: BTreeSet<CapabilityKey> =
            required_capabilities_for_training(&dense_verified, &multi_gpu_cfg, &dense_ids)
                .unwrap()
                .into_iter()
                .collect();
        multi_caps.retain(|k| k.op != "nccl_allreduce_sum");
        assert_eq!(
            compile_native_training(
                &dense_verified,
                &multi_gpu_cfg,
                &multi_caps,
                &dense_params,
                &BTreeMap::new()
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 5. StreamAsync without `async_dma_event` -> rejected!
        let mut no_async_caps = full_caps.clone();
        no_async_caps.retain(|k| k.op != "async_dma_event");
        assert_eq!(
            compile_native_training(
                &dense_verified,
                &full_cfg,
                &no_async_caps,
                &dense_params,
                &BTreeMap::new()
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 6. Head-only scope claiming S3 joint training -> rejected!
        let mut fake_s3 = base_run_cfg();
        fake_s3.stage = TrainingStageId::S3;
        fake_s3.scope.kind = TrainableScopeKind::HeadsOnly;
        assert_eq!(
            compile_native_training(
                &dense_verified,
                &fake_s3,
                &full_caps,
                &dense_params,
                &BTreeMap::new()
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 7. Zero trainable params (SelectedParams when only head params unselected) -> rejected!
        let mut zero_cfg = base_run_cfg();
        zero_cfg.stage = TrainingStageId::S1;
        zero_cfg.scope.kind = TrainableScopeKind::SelectedParams;
        let head_only_frozen = BTreeMap::from([("core0.wq.base".to_string(), 512)]);
        let ink_verified = build_verified_composite(ComposeFamilyId::Inkling2Fixed, "tvqpack_v5");
        assert_eq!(
            compile_native_training(
                &ink_verified,
                &zero_cfg,
                &BTreeSet::new(),
                &head_only_frozen,
                &BTreeMap::new()
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 8. Orphan alias target (`V03`) -> rejected!
        let bad_aliases = BTreeMap::from([(
            "tied_emb".to_string(),
            vec!["core0.wq.base".to_string(), "nonexistent.param".to_string()],
        )]);
        assert_eq!(
            compile_native_training(
                &dense_verified,
                &full_cfg,
                &full_caps,
                &dense_params,
                &bad_aliases
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::WeightAlias)
        );
    }
}
