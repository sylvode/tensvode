use super::*;

/// Real per-node and per-region CPU hybrid executor backed by [`HybridSecurityModel`].
///
/// Dispatches each live node in [`HybridExecutionPlan::coverage`] in topological order,
/// verifies all runtime operator bindings against the compiled plan digest before running,
/// applies real [`NodeOperatorOverride`] perturbations on targeted layers/nodes, skips LM-head
/// projections with `0` invocations when `lm_logits` is pruned, and emits complete
/// [`NodeExecutionReceipt`] records for causal attribution and first-divergence analysis.
pub struct HybridCpuExecutor {
    verified: VerifiedGraph,
    plan: HybridExecutionPlan,
    model: Arc<HybridSecurityModel>,
    backend: Arc<dyn ComputeBackend>,
    overrides: BTreeMap<String, NodeOperatorOverride>,
    committed_state: MaterializedModelState,
}

impl HybridCpuExecutor {
    /// Creates a new [`HybridCpuExecutor`] from a verified graph, compiled hybrid plan,
    /// runtime operator overrides, concrete model, and compute backend.
    #[must_use]
    pub fn new(
        verified: VerifiedGraph,
        plan: HybridExecutionPlan,
        overrides: BTreeMap<String, NodeOperatorOverride>,
        model: Arc<HybridSecurityModel>,
        backend: Arc<dyn ComputeBackend>,
    ) -> Self {
        let committed_state = MaterializedModelState::empty(
            model.gqa_blocks.len(),
            model.recurrent_blocks.len(),
            model.config.hidden_dim,
        );
        Self {
            verified,
            plan,
            model,
            backend,
            overrides,
            committed_state,
        }
    }

    #[must_use]
    pub fn plan(&self) -> &HybridExecutionPlan {
        &self.plan
    }

    #[must_use]
    pub fn committed_state(&self) -> &MaterializedModelState {
        &self.committed_state
    }

    /// Resets session KV and recurrent state to position `0`.
    pub fn reset(&mut self) {
        self.committed_state = MaterializedModelState::empty(
            self.model.gqa_blocks.len(),
            self.model.recurrent_blocks.len(),
            self.model.config.hidden_dim,
        );
    }

    /// Re-verifies that the verified graph, compiled plan digests, and every runtime operator
    /// binding/perturbation match bit-for-bit before any node executes (fail closed).
    pub fn verify_runtime_bindings(&self) -> CoreResult<()> {
        let d = &self.plan.semantic_digest;
        if self.verified.semantic_digest() != d {
            return Err(compose_err(
                ComposeErrorCode::StaleSnapshot,
                self.verified.semantic_digest(),
                None,
                Some("semantic_digest"),
                d,
                self.verified.semantic_digest(),
                "recompile HybridExecutionPlan for the current VerifiedGraph",
            ));
        }
        self.plan.verify_integrity()?;

        let mut runtime_compiled = BTreeMap::new();
        for (node_id, expected) in &self.plan.compiled_operator_bindings {
            let Some(actual) = self.overrides.get(node_id) else {
                return Err(compose_err(
                    ComposeErrorCode::WeightDigest,
                    d,
                    Some(node_id),
                    Some("runtime_operator_binding"),
                    &expected.payload_digest,
                    "missing runtime operator binding/perturbation",
                    "supply every operator override compiled into HybridExecutionPlan",
                ));
            };
            actual.validate()?;
            let actual_compiled = actual.to_compiled_binding(node_id);
            if actual_compiled != *expected {
                return Err(compose_err(
                    ComposeErrorCode::WeightDigest,
                    d,
                    Some(node_id),
                    Some("runtime_operator_binding"),
                    &expected.payload_digest,
                    &actual_compiled.payload_digest,
                    "runtime operator override differs from compiled HybridExecutionPlan binding",
                ));
            }
            runtime_compiled.insert(node_id.clone(), actual_compiled);
        }
        for node_id in self.overrides.keys() {
            if !self.plan.compiled_operator_bindings.contains_key(node_id) {
                return Err(compose_err(
                    ComposeErrorCode::WeightDigest,
                    d,
                    Some(node_id),
                    Some("runtime_operator_binding"),
                    "no runtime override for native-bound node",
                    format!("uncompiled runtime override on `{node_id}`"),
                    "compile runtime operator overrides into HybridExecutionPlan before execution",
                ));
            }
        }
        let runtime_digest = compute_binding_digest(&self.plan.coverage, &runtime_compiled);
        if runtime_digest != self.plan.binding_digest {
            return Err(compose_err(
                ComposeErrorCode::WeightDigest,
                d,
                None,
                Some("binding_digest"),
                &self.plan.binding_digest,
                runtime_digest,
                "runtime binding digest mismatch against compiled HybridExecutionPlan",
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_gqa_attn(
        &self,
        layer_idx: usize,
        x: &mut [f32],
        seq_len: usize,
        start_pos: usize,
        next_gqa_k: &mut [Vec<f32>],
        next_gqa_v: &mut [Vec<f32>],
        ctx: &mut ExecutionContext,
    ) -> CoreResult<u64> {
        let (n1, attn, _, _) = &self.model.gqa_blocks[layer_idx];
        let normed = n1.forward(x, self.backend.as_ref(), ctx)?;
        let (attn_out, fk, fv) = attn.forward_with_kv(
            &normed,
            seq_len,
            start_pos,
            &self.committed_state.gqa_k[layer_idx],
            &self.committed_state.gqa_v[layer_idx],
            true,
            self.backend.as_ref(),
            ctx,
        )?;
        for (dst, &a) in x.iter_mut().zip(attn_out.iter()) {
            *dst += a;
        }
        next_gqa_k[layer_idx] = fk;
        next_gqa_v[layer_idx] = fv;
        Ok(gqa_attn_param_bytes(&self.model, layer_idx))
    }

    fn exec_layer_ffn(
        &self,
        layer_idx: usize,
        node_id: &str,
        x: &mut [f32],
        seq_len: usize,
        ctx: &mut ExecutionContext,
    ) -> CoreResult<u64> {
        let num_gqa = self.model.gqa_blocks.len();
        let num_rec = self.model.recurrent_blocks.len();
        let (n2, ffn, p_bytes) = if layer_idx < num_gqa {
            let (_, _, n2, ffn) = &self.model.gqa_blocks[layer_idx];
            (n2, ffn, gqa_ffn_param_bytes(&self.model, layer_idx))
        } else if layer_idx < num_gqa + num_rec {
            let r_idx = layer_idx - num_gqa;
            let (_, _, n2, ffn) = &self.model.recurrent_blocks[r_idx];
            (n2, ffn, rec_ffn_param_bytes(&self.model, r_idx))
        } else {
            return Err(compose_err(
                ComposeErrorCode::BackendCap,
                &self.plan.semantic_digest,
                Some(node_id),
                Some("physical_layer"),
                format!("< {}", num_gqa + num_rec),
                layer_idx.to_string(),
                "bind layer FFN to a valid physical_layer present in model",
            ));
        };
        let normed2 = n2.forward(x, self.backend.as_ref(), ctx)?;
        let ffn_out = ffn.forward(&normed2, seq_len, self.backend.as_ref(), ctx)?;
        for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
            *dst += f;
        }
        Ok(p_bytes)
    }

    fn exec_rec_mixer(
        &self,
        r_idx: usize,
        x: &mut [f32],
        seq_len: usize,
        next_rec_h: &mut [Vec<f32>],
        ctx: &mut ExecutionContext,
    ) -> CoreResult<u64> {
        let (n1, rec, _, _) = &self.model.recurrent_blocks[r_idx];
        let normed = n1.forward(x, self.backend.as_ref(), ctx)?;
        let (rec_out, traj) = rec.forward_staged(
            &normed,
            seq_len,
            &self.committed_state.recurrent_h[r_idx],
            self.backend.as_ref(),
            ctx,
        )?;
        for (dst, &r) in x.iter_mut().zip(rec_out.iter()) {
            *dst += r;
        }
        if let Some(last_h) = traj.last() {
            next_rec_h[r_idx] = last_h.clone();
        }
        Ok(rec_mixer_param_bytes(&self.model, r_idx))
    }

    /// Executes one forward step node-by-node across the compiled [`LiveNodeCoverageTable`],
    /// returning per-node receipts, intermediate tensors, and exact LM-head invocation count.
    pub fn execute_step(&mut self, token_ids: &[u32]) -> CoreResult<HybridStepResult> {
        if token_ids.is_empty() {
            return Err(CoreError::InvalidLayout(
                "HybridCpuExecutor::execute_step requires >= 1 token",
            ));
        }
        // Fail closed before touching any operator or KV/recurrent state!
        self.verify_runtime_bindings()?;

        let tokens: Vec<TokenId> = token_ids.iter().copied().map(TokenId).collect();
        let seq_len = tokens.len();
        let start_pos = self.committed_state.materialized_len;
        let h_dim = self.model.config.hidden_dim;
        let num_gqa = self.model.gqa_blocks.len();
        let num_rec = self.model.recurrent_blocks.len();
        let d = &self.plan.semantic_digest;

        let node_by_id: BTreeMap<&str, &NodeSpec> = self
            .verified
            .spec()
            .nodes
            .iter()
            .map(|n| (n.stable_id.as_str(), n))
            .collect();

        let mut value_tensors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut node_outputs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut receipts: Vec<NodeExecutionReceipt> =
            Vec::with_capacity(self.plan.coverage.live_entries.len());

        let mut next_gqa_k = self.committed_state.gqa_k.clone();
        let mut next_gqa_v = self.committed_state.gqa_v.clone();
        let mut next_rec_h = self.committed_state.recurrent_h.clone();

        let mut lm_head_invocations = 0_u64;
        let mut total_param_bytes_read = 0_u64;
        let mut computed_logits: Option<Vec<f32>> = None;
        let mut computed_final_hidden: Option<Vec<f32>> = None;
        let mut named_outputs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        // Per-token writeback trackers are instantiated inside the loop below (J20).
        let mut ctx = ExecutionContext::eager();

        // Precompute token embedding once if any node reads directly from `token_ids`.
        let embedded_tokens = self.model.embedding.forward(&tokens)?;
        let embed_row_bytes = (seq_len * h_dim * std::mem::size_of::<f32>()) as u64;

        for entry in &self.plan.coverage.live_entries {
            let node = node_by_id
                .get(entry.node_id.as_str())
                .ok_or(CoreError::InvalidLayout(
                    "coverage table node missing from VerifiedGraph",
                ))?;

            let node_override = self.overrides.get(&entry.node_id);
            let mut override_applied = false;

            let (mut out_tensor, secondary_logits, mut param_bytes_read) = match node.op.as_str() {
                "Embedding" | "Embed" => (embedded_tokens.clone(), None, embed_row_bytes),
                "TransformerLayer" => {
                    let mut x = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?
                    .to_vec();
                    let layer_idx = entry.physical_layer.unwrap_or(0);
                    let mixer_bytes = if layer_idx < num_gqa {
                        self.exec_gqa_attn(
                            layer_idx,
                            &mut x,
                            seq_len,
                            start_pos,
                            &mut next_gqa_k,
                            &mut next_gqa_v,
                            &mut ctx,
                        )?
                    } else if layer_idx < num_gqa + num_rec {
                        self.exec_rec_mixer(
                            layer_idx - num_gqa,
                            &mut x,
                            seq_len,
                            &mut next_rec_h,
                            &mut ctx,
                        )?
                    } else {
                        return Err(compose_err(
                            ComposeErrorCode::BackendCap,
                            d,
                            Some(&entry.node_id),
                            Some("physical_layer"),
                            format!("< {}", num_gqa + num_rec),
                            layer_idx.to_string(),
                            "bind TransformerLayer to a valid physical_layer present in model",
                        ));
                    };
                    let ffn_bytes =
                        self.exec_layer_ffn(layer_idx, &entry.node_id, &mut x, seq_len, &mut ctx)?;
                    (x, None, mixer_bytes.saturating_add(ffn_bytes))
                }
                "Attention" => {
                    let mut x = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?
                    .to_vec();
                    let layer_idx = entry.physical_layer.unwrap_or(0);
                    if layer_idx >= num_gqa {
                        return Err(compose_err(
                            ComposeErrorCode::BackendCap,
                            d,
                            Some(&entry.node_id),
                            Some("physical_layer"),
                            format!("GQA layer index < {num_gqa}"),
                            layer_idx.to_string(),
                            "bind Attention node to a valid GQA layer in HybridSecurityModel",
                        ));
                    }
                    let p_bytes = self.exec_gqa_attn(
                        layer_idx,
                        &mut x,
                        seq_len,
                        start_pos,
                        &mut next_gqa_k,
                        &mut next_gqa_v,
                        &mut ctx,
                    )?;
                    (x, None, p_bytes)
                }
                "SwiGluFfn" => {
                    let mut x = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?
                    .to_vec();
                    let layer_idx = entry.physical_layer.unwrap_or(0);
                    let p_bytes =
                        self.exec_layer_ffn(layer_idx, &entry.node_id, &mut x, seq_len, &mut ctx)?;
                    (x, None, p_bytes)
                }
                "GdnRecurrent" | "Mamba2" => {
                    let mut x = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?
                    .to_vec();
                    let layer_idx = entry.physical_layer.unwrap_or(num_gqa);
                    let r_idx = if layer_idx >= num_gqa && layer_idx < num_gqa + num_rec {
                        layer_idx - num_gqa
                    } else if layer_idx < num_rec {
                        layer_idx
                    } else {
                        return Err(compose_err(
                            ComposeErrorCode::BackendCap,
                            d,
                            Some(&entry.node_id),
                            Some("physical_layer"),
                            format!("recurrent block index within model ({num_rec} block(s))"),
                            layer_idx.to_string(),
                            "bind GdnRecurrent/Mamba2 to a valid recurrent layer in model",
                        ));
                    };
                    let p_bytes =
                        self.exec_rec_mixer(r_idx, &mut x, seq_len, &mut next_rec_h, &mut ctx)?;
                    (x, None, p_bytes)
                }
                "RmsNorm" => {
                    let x = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?;
                    let normed =
                        self.model
                            .final_norm
                            .forward(x, self.backend.as_ref(), &mut ctx)?;
                    (normed, None, f32_slice_bytes(&self.model.final_norm.weight))
                }
                "ResidualAdd" => {
                    if node.inputs.len() < 2 {
                        return Err(compose_err(
                            ComposeErrorCode::PortSemantics,
                            d,
                            Some(&entry.node_id),
                            Some("inputs"),
                            ">= 2 inputs for ResidualAdd",
                            format!("{} input(s)", node.inputs.len()),
                            "provide at least two input tensors for ResidualAdd",
                        ));
                    }
                    let mut acc = resolve_activation_input(
                        &node.inputs[0],
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?
                    .to_vec();
                    for rhs_name in &node.inputs[1..] {
                        let rhs = resolve_activation_input(
                            rhs_name,
                            &embedded_tokens,
                            &value_tensors,
                            d,
                            &entry.node_id,
                        )?;
                        if rhs.len() != acc.len() {
                            return Err(CoreError::InvalidLayout(
                                "ResidualAdd input tensor length mismatch",
                            ));
                        }
                        for (dst, &r) in acc.iter_mut().zip(rhs.iter()) {
                            *dst += r;
                        }
                    }
                    (acc, None, 0)
                }
                "LmHead" | "Head" => {
                    if self.plan.skipped_lm_head {
                        return Err(compose_err(
                            ComposeErrorCode::PortSemantics,
                            d,
                            Some(&entry.node_id),
                            Some("lm_logits"),
                            "pruned LmHead when skipped_lm_head=true",
                            "live LmHead reached execution",
                            "prune LmHead from live coverage table when logits are disabled",
                        ));
                    }
                    let x = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?;
                    let logits =
                        self.model
                            .heads
                            .lm_logits(x, seq_len, self.backend.as_ref(), &mut ctx)?;
                    lm_head_invocations = lm_head_invocations.saturating_add(seq_len as u64);
                    computed_logits = Some(logits.clone());
                    (
                        logits,
                        None,
                        f32_slice_bytes(&self.model.heads.lm_head.weight),
                    )
                }
                "FinalNormLmHead" => {
                    let x = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?;
                    let mut final_h =
                        self.model
                            .final_norm
                            .forward(x, self.backend.as_ref(), &mut ctx)?;
                    let mut p_bytes = f32_slice_bytes(&self.model.final_norm.weight);
                    if let Some(ov) = node_override {
                        ov.apply_in_place(&mut final_h, h_dim)?;
                        p_bytes = p_bytes.saturating_add(ov.param_bytes());
                        override_applied = true;
                    }
                    computed_final_hidden = Some(final_h.clone());
                    let logits_opt = if self.plan.need_logits && !entry.lm_projection_pruned {
                        let l = self.model.heads.lm_logits(
                            &final_h,
                            seq_len,
                            self.backend.as_ref(),
                            &mut ctx,
                        )?;
                        lm_head_invocations = lm_head_invocations.saturating_add(seq_len as u64);
                        p_bytes = p_bytes
                            .saturating_add(f32_slice_bytes(&self.model.heads.lm_head.weight));
                        computed_logits = Some(l.clone());
                        Some(l)
                    } else {
                        None
                    };
                    (final_h, logits_opt, p_bytes)
                }
                "HybridBackbone" | "OpaqueNativeRegion" => {
                    let compute_logits = self.plan.need_logits && !entry.lm_projection_pruned;
                    let defer_lm = compute_logits && node_override.is_some();
                    let staged = self.model.forward_causal_staged_with_lm_option(
                        &tokens,
                        &self.committed_state,
                        None,
                        compute_logits && !defer_lm,
                        self.backend.as_ref(),
                        &mut ctx,
                    )?;
                    let committed = staged.commit_at_slot(
                        &self.committed_state,
                        seq_len - 1,
                        self.model.config.num_kv_heads,
                        self.model.config.head_dim,
                    )?;
                    next_gqa_k = committed.gqa_k;
                    next_gqa_v = committed.gqa_v;
                    next_rec_h = committed.recurrent_h;

                    let mut p_bytes = embed_row_bytes
                        .saturating_add(f32_slice_bytes(&self.model.final_norm.weight));
                    for l_idx in 0..num_gqa {
                        p_bytes = p_bytes
                            .saturating_add(gqa_attn_param_bytes(&self.model, l_idx))
                            .saturating_add(gqa_ffn_param_bytes(&self.model, l_idx));
                    }
                    for r_idx in 0..num_rec {
                        p_bytes = p_bytes
                            .saturating_add(rec_mixer_param_bytes(&self.model, r_idx))
                            .saturating_add(rec_ffn_param_bytes(&self.model, r_idx));
                    }

                    let mut final_h = staged.final_hidden;
                    if let Some(ov) = node_override {
                        ov.apply_in_place(&mut final_h, h_dim)?;
                        p_bytes = p_bytes.saturating_add(ov.param_bytes());
                        override_applied = true;
                    }
                    computed_final_hidden = Some(final_h.clone());
                    let logits_opt = if compute_logits {
                        let l = if defer_lm {
                            self.model.heads.lm_logits(
                                &final_h,
                                seq_len,
                                self.backend.as_ref(),
                                &mut ctx,
                            )?
                        } else {
                            staged.lm_logits
                        };
                        lm_head_invocations = lm_head_invocations.saturating_add(seq_len as u64);
                        p_bytes = p_bytes
                            .saturating_add(f32_slice_bytes(&self.model.heads.lm_head.weight));
                        computed_logits = Some(l.clone());
                        Some(l)
                    } else {
                        None
                    };
                    (final_h, logits_opt, p_bytes)
                }
                "TapObserver" => {
                    // Pure observer node: passes observed tensor through unchanged with 0 param reads.
                    let observed = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?
                    .to_vec();
                    (observed, None, 0)
                }
                "ReadOnlyHead" | "ActionHead" => {
                    let Some(NodeOperatorOverride::BoundReadOnlyHead {
                        head,
                        candidate_embeddings,
                        ..
                    }) = node_override
                    else {
                        return Err(compose_err(
                            ComposeErrorCode::BackendCap,
                            d,
                            Some(&entry.node_id),
                            Some(&node.op),
                            "BoundReadOnlyHead runtime binding",
                            "missing BoundReadOnlyHead runtime binding",
                            "bind a validated HeadBundle for ReadOnlyHead / ActionHead nodes",
                        ));
                    };
                    let inp = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?;
                    let last_tok = if inp.len() >= h_dim {
                        &inp[inp.len() - h_dim..]
                    } else {
                        inp
                    };
                    let scores = if head.schema == TV_COMPOSE_JEV_SCHEMA_V2 {
                        let mor = JevMoRDecisionHead::from_head_bundle(head)?;
                        let dec = mor.prejudge_bounded(
                            last_tok,
                            &BoundedDecisionRequest {
                                candidate_embeddings: candidate_embeddings.clone(),
                                ..BoundedDecisionRequest::default()
                            },
                        )?;
                        dec.probs
                    } else if head.schema == TV_JEV_FORECAST_SCHEMA_V3 {
                        let v3 = ForecastHeadV3::from_head_bundle(head)?;
                        let opts: Vec<CandidateBinding> = candidate_embeddings
                            .iter()
                            .enumerate()
                            .map(|(idx, emb)| CandidateBinding {
                                action_id: format!("cand_{idx}"),
                                semantic_vector: emb.clone(),
                                expected_cost: 0.0,
                                description: Some(format!("cand_{idx}")),
                            })
                            .collect();
                        let open = v3.forecast_open(last_tok, None, &opts, 0.05, None)?;
                        open.candidates
                            .into_iter()
                            .map(|c| c.rank_score as f32)
                            .collect::<Vec<f32>>()
                    } else {
                        crate::executor::eval_linear_head_bundle(head, last_tok)?
                    };
                    override_applied = true;
                    let p_bytes = node_override.map_or(0, NodeOperatorOverride::param_bytes);
                    (scores, None, p_bytes)
                }
                "ZeroInitGatedWriteback" | "WritebackGate" => {
                    let Some(NodeOperatorOverride::BoundGatedWriteback { writeback, .. }) =
                        node_override
                    else {
                        return Err(compose_err(
                            ComposeErrorCode::BackendCap,
                            d,
                            Some(&entry.node_id),
                            Some(&node.op),
                            "BoundGatedWriteback runtime binding",
                            "missing BoundGatedWriteback runtime binding",
                            "bind a LoopPassAwareWriteback for ZeroInitGatedWriteback nodes",
                        ));
                    };
                    let mut h = resolve_first_input(
                        node,
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?
                    .to_vec();
                    let actual_site = WritebackSiteId {
                        layer: node.physical_layer.unwrap_or(writeback.site_id.layer),
                        pass: node
                            .attrs
                            .get("pass")
                            .and_then(|s| s.parse::<usize>().ok())
                            .unwrap_or(writeback.site_id.pass),
                        site_name: node
                            .attrs
                            .get("target_site")
                            .cloned()
                            .unwrap_or_else(|| writeback.site_id.site_name.clone()),
                    };
                    let stride = writeback.delta.len();
                    if stride == 0 || !h.len().is_multiple_of(stride) {
                        return Err(CoreError::InvalidLayout(
                            "writeback delta dimension does not divide hidden tensor length",
                        ));
                    }
                    let mut applied_tokens = 0_usize;
                    for tok_slice in h.chunks_exact_mut(stride) {
                        // Reset per token so each token gets exact once-per-site application.
                        let mut tok_tracker = WritebackPassTracker::new();
                        if tok_tracker.try_apply(writeback, tok_slice, &actual_site, 1.0)? {
                            applied_tokens += 1;
                        }
                    }
                    override_applied = applied_tokens > 0;
                    let p_bytes = node_override.map_or(0, NodeOperatorOverride::param_bytes);
                    (h, None, p_bytes)
                }
                "CrossModelBridge" | "LowRankBridge" => {
                    let Some(NodeOperatorOverride::BoundCrossBridge {
                        bridge,
                        alignment,
                        source_contract,
                        target_contract,
                        external_source_activation,
                        ..
                    }) = node_override
                    else {
                        return Err(compose_err(
                            ComposeErrorCode::BackendCap,
                            d,
                            Some(&entry.node_id),
                            Some(&node.op),
                            "BoundCrossBridge runtime binding",
                            "missing BoundCrossBridge runtime binding",
                            "bind a verified two-input BoundCrossBridge on CPU",
                        ));
                    };
                    if node.inputs.len() != 2 {
                        return Err(compose_err(
                            ComposeErrorCode::PortSemantics,
                            d,
                            Some(&entry.node_id),
                            Some("inputs"),
                            "2 real SSA inputs [target_site, source_site]",
                            format!("{} input(s)", node.inputs.len()),
                            "wire both target_site and source_site into CrossModelBridge",
                        ));
                    }
                    if let Some(attr_tgt) = node.attrs.get("target_site")
                        && attr_tgt != &node.inputs[0]
                    {
                        return Err(compose_err(
                            ComposeErrorCode::PortSemantics,
                            d,
                            Some(&entry.node_id),
                            Some("target_site"),
                            attr_tgt,
                            &node.inputs[0],
                            "CrossModelBridge inputs[0] must match declared target_site",
                        ));
                    }
                    if let Some(attr_src) = node.attrs.get("source_site")
                        && attr_src != &node.inputs[1]
                    {
                        return Err(compose_err(
                            ComposeErrorCode::PortSemantics,
                            d,
                            Some(&entry.node_id),
                            Some("source_site"),
                            attr_src,
                            &node.inputs[1],
                            "CrossModelBridge inputs[1] must match declared source_site",
                        ));
                    }
                    source_contract.validate()?;
                    target_contract.validate()?;
                    alignment.validate_causal()?;

                    let h_target = resolve_activation_input(
                        &node.inputs[0],
                        &embedded_tokens,
                        &value_tensors,
                        d,
                        &entry.node_id,
                    )?;
                    let h_source_slice: &[f32] = if let Some(t) = value_tensors.get(&node.inputs[1])
                    {
                        t.as_slice()
                    } else if node.inputs[1] == "token_ids" {
                        &embedded_tokens
                    } else if let Some(ext) = external_source_activation.as_deref() {
                        ext
                    } else {
                        return Err(compose_err(
                            ComposeErrorCode::ValueUnknown,
                            d,
                            Some(&entry.node_id),
                            Some(&node.inputs[1]),
                            "materialized source_site tensor or external_source_activation",
                            format!("missing source_site activation `{}`", node.inputs[1]),
                            "provide source_site SSA producer or BoundCrossBridge.external_source_activation",
                        ));
                    };

                    if h_target.len() != seq_len * bridge.dst_dim {
                        return Err(CoreError::InvalidLayout(
                            "CrossModelBridge target_site activation dimension mismatch",
                        ));
                    }
                    if h_source_slice.len() != seq_len * bridge.src_dim {
                        return Err(CoreError::InvalidLayout(
                            "CrossModelBridge source_site activation dimension mismatch",
                        ));
                    }

                    let mut bridged = Vec::with_capacity(h_target.len());
                    for step_idx in 0..seq_len {
                        let t_row =
                            &h_target[step_idx * bridge.dst_dim..(step_idx + 1) * bridge.dst_dim];
                        let s_row = &h_source_slice
                            [step_idx * bridge.src_dim..(step_idx + 1) * bridge.src_dim];
                        let y = bridge.forward_aligned_infer(t_row, s_row, alignment)?;
                        bridged.extend_from_slice(&y);
                    }
                    override_applied = true;
                    let p_bytes = node_override.map_or(0, NodeOperatorOverride::param_bytes);
                    (bridged, None, p_bytes)
                }
                other => {
                    return Err(compose_err(
                        ComposeErrorCode::BackendCap,
                        d,
                        Some(&entry.node_id),
                        Some(other),
                        "executable CPU hybrid operator",
                        format!("unimplemented compute op `{other}`"),
                        "bind a real executable compute implementation for this operator",
                    ));
                }
            };

            // Apply registered edited operator override on this exact node if not already applied.
            if let Some(ov) = node_override {
                if !override_applied {
                    if is_pure_observer_op(&node.op) && ov.is_mutating() {
                        return Err(compose_err(
                            ComposeErrorCode::PortSemantics,
                            d,
                            Some(&entry.node_id),
                            Some("TapObserver"),
                            "read-only observer without mutating override",
                            format!("mutating override `{}` on TapObserver", ov.operator_id()),
                            "pure observer nodes must not mutate the main stream",
                        ));
                    }
                    ov.apply_in_place(&mut out_tensor, h_dim)?;
                    param_bytes_read = param_bytes_read.saturating_add(ov.param_bytes());
                    if node.outputs.iter().any(|o| o == "epilogue.post_mix_norm") {
                        computed_final_hidden = Some(out_tensor.clone());
                    }
                    if node.outputs.iter().any(|o| o == "lm_logits") && secondary_logits.is_none() {
                        computed_logits = Some(out_tensor.clone());
                    }
                }
            }

            // Publish produced SSA values.
            for out_name in &node.outputs {
                if out_name == "lm_logits" {
                    if let Some(ref l) = secondary_logits {
                        value_tensors.insert(out_name.clone(), l.clone());
                    } else if !self.plan.skipped_lm_head {
                        value_tensors.insert(out_name.clone(), out_tensor.clone());
                    }
                } else {
                    value_tensors.insert(out_name.clone(), out_tensor.clone());
                    if out_name == "epilogue.post_mix_norm" {
                        computed_final_hidden = Some(out_tensor.clone());
                    } else if self.plan.active_outputs.contains(out_name) {
                        named_outputs.insert(out_name.clone(), out_tensor.clone());
                    }
                }
            }

            let output_digest = if let Some(ref sec_l) = secondary_logits {
                sha256_hex(
                    format!(
                        "{}|{}",
                        tensor_f32_sha256(&out_tensor),
                        tensor_f32_sha256(sec_l)
                    )
                    .as_bytes(),
                )
            } else {
                tensor_f32_sha256(&out_tensor)
            };
            node_outputs.insert(entry.node_id.clone(), out_tensor);

            let (param_digests_read, kernel_kind) = if is_pure_observer_op(&node.op) {
                (Vec::new(), ExecutionKernelKind::CpuTapObserver)
            } else {
                match &entry.binding {
                    NodeExecutionBinding::EditedOperator {
                        kernel_kind,
                        param_digests,
                        ..
                    }
                    | NodeExecutionBinding::NativeRegion {
                        kernel_kind,
                        param_digests,
                        ..
                    } => (param_digests.clone(), *kernel_kind),
                }
            };

            total_param_bytes_read = total_param_bytes_read.saturating_add(param_bytes_read);
            receipts.push(NodeExecutionReceipt {
                node_id: entry.node_id.clone(),
                op: entry.op.clone(),
                param_digests_read,
                kernel_kind,
                hit_count: 1,
                param_bytes_read,
                output_digest,
            });
        }

        // Verify all requested active outputs were produced (never silently skipped!).
        for req_out in &self.plan.active_outputs {
            let present = match req_out.as_str() {
                "lm_logits" => computed_logits.is_some(),
                "epilogue.post_mix_norm" => computed_final_hidden.is_some(),
                other => value_tensors.contains_key(other),
            };
            if !present {
                return Err(compose_err(
                    ComposeErrorCode::PortSemantics,
                    d,
                    None,
                    Some(req_out),
                    "produced tensor for requested active output",
                    format!("requested output `{req_out}` missing at runtime"),
                    "ensure requested outputs are never skipped during hybrid execution",
                ));
            }
        }
        if self.plan.need_logits && computed_logits.is_none() {
            return Err(compose_err(
                ComposeErrorCode::PortSemantics,
                d,
                None,
                Some("lm_logits"),
                "produced lm_logits tensor when need_logits=true",
                "lm_logits missing at runtime",
                "ensure lm_logits producer executes when logits are required",
            ));
        }
        if self.plan.need_final_hidden && computed_final_hidden.is_none() {
            return Err(compose_err(
                ComposeErrorCode::PortSemantics,
                d,
                None,
                Some("epilogue.post_mix_norm"),
                "produced epilogue.post_mix_norm tensor when need_final_hidden=true",
                "epilogue.post_mix_norm missing at runtime",
                "ensure final_hidden producer executes when final_hidden is required",
            ));
        }

        // Verify edit execution validity (`F04`: no hit or unexecuted binding -> INVALID!).
        let (mut experiment_valid, mut invalid_reason) = (true, None);
        let required_edited: BTreeSet<&String> = self
            .plan
            .edited_node_ids
            .iter()
            .chain(self.plan.compiled_operator_bindings.keys())
            .collect();
        for edited_id in required_edited {
            match receipts.iter().find(|r| r.node_id == *edited_id) {
                None => {
                    experiment_valid = false;
                    invalid_reason = Some(format!(
                        "INVALID: edited node `{edited_id}` had hit_count == 0"
                    ));
                    break;
                }
                Some(rec) if rec.hit_count == 0 => {
                    experiment_valid = false;
                    invalid_reason = Some(format!(
                        "INVALID: edited node `{edited_id}` had hit_count == 0"
                    ));
                    break;
                }
                Some(rec) => {
                    if let Some(compiled) = self.plan.compiled_operator_bindings.get(edited_id) {
                        if rec.kernel_kind != compiled.kernel_kind
                            || !rec.param_digests_read.contains(&compiled.param_digest)
                            || rec.param_bytes_read < compiled.param_bytes
                        {
                            experiment_valid = false;
                            invalid_reason = Some(format!(
                                "INVALID: edited node `{edited_id}` receipt did not match compiled binding"
                            ));
                            break;
                        }
                    }
                }
            }
        }

        self.committed_state = MaterializedModelState {
            materialized_len: start_pos + seq_len,
            gqa_k: next_gqa_k,
            gqa_v: next_gqa_v,
            recurrent_h: next_rec_h,
        };

        Ok(HybridStepResult {
            logits: if self.plan.need_logits {
                computed_logits
            } else {
                None
            },
            final_hidden: if self.plan.need_final_hidden {
                computed_final_hidden
            } else {
                None
            },
            named_outputs,
            lm_head_invocations,
            total_param_bytes_read,
            receipts,
            node_outputs,
            committed_position: self.committed_state.materialized_len,
            experiment_valid,
            invalid_reason,
        })
    }
}

/// Identifies the exact first diverging node in topological execution order between a baseline
/// execution and a candidate execution (`A1.05` positive control verification).
#[must_use]
pub fn find_first_divergence(
    baseline: &HybridStepResult,
    candidate: &HybridStepResult,
) -> Option<FirstDivergenceReport> {
    let mut upstream_identical = Vec::new();
    for (idx, (b_rec, c_rec)) in baseline
        .receipts
        .iter()
        .zip(candidate.receipts.iter())
        .enumerate()
    {
        if b_rec.node_id != c_rec.node_id || b_rec.output_digest != c_rec.output_digest {
            let mut max_abs_diff = match (
                baseline.node_outputs.get(&b_rec.node_id),
                candidate.node_outputs.get(&c_rec.node_id),
            ) {
                (Some(bv), Some(cv)) if bv.len() == cv.len() => bv
                    .iter()
                    .zip(cv.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max),
                _ => f32::INFINITY,
            };
            if max_abs_diff == 0.0 {
                if let (Some(bl), Some(cl)) = (&baseline.logits, &candidate.logits) {
                    max_abs_diff = bl
                        .iter()
                        .zip(cl.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                }
            }
            return Some(FirstDivergenceReport {
                first_diff_node_id: c_rec.node_id.clone(),
                first_diff_index: idx,
                upstream_identical_nodes: upstream_identical,
                baseline_output_digest: b_rec.output_digest.clone(),
                candidate_output_digest: c_rec.output_digest.clone(),
                max_abs_diff,
            });
        }
        upstream_identical.push(b_rec.node_id.clone());
    }
    if baseline.receipts.len() != candidate.receipts.len() {
        let idx = baseline.receipts.len().min(candidate.receipts.len());
        let b_digest = baseline
            .receipts
            .get(idx)
            .map_or_else(|| "<missing>".to_string(), |r| r.output_digest.clone());
        let (c_id, c_digest) = candidate.receipts.get(idx).map_or_else(
            || ("<missing>".to_string(), "<missing>".to_string()),
            |r| (r.node_id.clone(), r.output_digest.clone()),
        );
        return Some(FirstDivergenceReport {
            first_diff_node_id: c_id,
            first_diff_index: idx,
            upstream_identical_nodes: upstream_identical,
            baseline_output_digest: b_digest,
            candidate_output_digest: c_digest,
            max_abs_diff: f32::INFINITY,
        });
    }
    None
}
