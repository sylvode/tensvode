use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_types::TokenId;
use tensvode_loader_gguf::moe_rewrite::{
    LayerExpertRetainSpec, MoeRewritePlan, SyntheticQwen4Config,
    build_synthetic_sharded_qwen4_gguf, rewrite_gguf_moe_sharded,
};
use tensvode_loader_gguf::{GGML_TYPE_F32, GGML_TYPE_Q4_0, GgufV3Writer, ShardedGgufReader};

use super::*;
use crate::qwen4_gguf::{Qwen4ExpGgufEngine, Qwen4MemoryMode, argmax_logits};
use crate::qwen4_mtp::Qwen4MtpKind;

static TEST_NONCE: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(tag: &str) -> PathBuf {
    let n = TEST_NONCE.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("tv_qwen4_surgery_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Copies a valid single-shard GGUF from a sharded source while optionally dropping a tensor,
/// removing a metadata key, or corrupting a tensor's shape.
fn clone_single_shard_with_mutation(
    src_shard0: &Path,
    out_file: &Path,
    drop_tensor: Option<&str>,
    drop_meta_key: Option<&str>,
    corrupt_sgi_len: Option<(&str, usize)>,
) {
    let reader = ShardedGgufReader::open(src_shard0).expect("open source gguf");
    let mut writer = GgufV3Writer::new();
    for (k, v) in reader.metadata() {
        if k.starts_with("split.") || drop_meta_key == Some(k.as_str()) {
            continue;
        }
        writer.add_metadata(k.clone(), v.clone());
    }
    let names: Vec<String> = reader.tensor_names().map(ToOwned::to_owned).collect();
    for name in names {
        if drop_tensor == Some(name.as_str()) {
            continue;
        }
        let loc = reader.tensor_info(&name).expect("tensor info");
        if let Some((target_name, bad_len)) = corrupt_sgi_len {
            if name == target_name {
                let bad_vec = vec![0.1_f32; bad_len];
                writer
                    .add_f32_tensor(name, vec![bad_len], &bad_vec)
                    .expect("add bad sgi tensor");
                continue;
            }
        }
        let raw = reader
            .read_tensor_subrange(&name, 0, loc.byte_len)
            .expect("read raw bytes");
        writer
            .add_raw_tensor(name, loc.dims.clone(), loc.ggml_type, raw)
            .expect("add raw tensor");
    }
    let bytes = writer.serialize().expect("serialize mutated gguf");
    fs::write(out_file, bytes).expect("write mutated gguf");
}

#[test]
fn t_a1_10_pos() {
    let base_dir = temp_test_dir("a1_10_pos");
    let src_dir = base_dir.join("parent");
    let out_dir = base_dir.join("child");

    let cfg = SyntheticQwen4Config {
        main_layers: 2,
        nextn_predict_layers: 1,
        hidden_dim: 64,
        expert_ffn_dim: 32,
        shared_ffn_dim: 32,
        expert_count: 8,
        expert_used_count: 2,
        vocab_size: 16,
        shard_count: 2,
        expert_ggml_type: GGML_TYPE_Q4_0,
    };
    let shards = build_synthetic_sharded_qwen4_gguf(&src_dir, &cfg).expect("build synthetic qwen4");
    assert_eq!(shards.len(), 2);

    // 1. Strict preflight checks real metadata, M = block_count - nextn, hc_streams != hardcoded 4,
    //    real shared expert layers, and 1M runtime baseline.
    let preflight = preflight_qwen4_gguf_strict(&shards[0]).expect("strict preflight");
    assert_eq!(preflight.architecture, "qwen4exp");
    assert_eq!(preflight.block_count, 3);
    assert_eq!(preflight.nextn_predict_layers, 1);
    assert_eq!(preflight.main_layers, 2);
    assert_eq!(preflight.expert_count, 8);
    assert_eq!(preflight.expert_used_count, 2);
    assert_eq!(preflight.hidden_dim, 64);
    assert_eq!(preflight.vocab_size, 16);
    assert_eq!(preflight.declared_context_len, Some(1_048_576));
    assert_eq!(preflight.runtime_context_budget, 1_048_576);
    assert_eq!(preflight.components.hc_streams, 1);
    assert!(!preflight.components.hc_present);
    assert_eq!(preflight.components.shared_expert_layers, 2);
    assert_eq!(preflight.components.mtp_kind, Qwen4MtpKind::SparseAndShared);
    assert_eq!(preflight.components.mtp_layer_idx, Some(2));

    // 2. Physical rewrite E=8 -> E=4 retaining [0, 2, 4, 7] across main layers + MTP layer 2.
    let mut layer_specs = BTreeMap::new();
    for l in 0..3 {
        layer_specs.insert(
            l,
            LayerExpertRetainSpec {
                layer: l,
                new_to_old: vec![0, 2, 4, 7],
                protected: vec![0, 7],
            },
        );
    }
    let mut plan = MoeRewritePlan::new(4, layer_specs);
    plan.mtp_layer = Some(2);
    let manifest = rewrite_gguf_moe_sharded(&shards, &out_dir, &plan).expect("physical rewrite");
    assert_eq!(manifest.orig_expert_count, 8);
    assert_eq!(manifest.new_expert_count, 4);
    let child_shard0 = out_dir.join(&manifest.shards[0].filename);

    // 3. Exact parity between logically masked parent and physically rewritten child.
    let probe_tokens = [TokenId(1), TokenId(5), TokenId(9)];
    let parity =
        verify_logical_vs_physical_qwen4_parity(&shards[0], &child_shard0, &plan, &probe_tokens)
            .expect("logical mask vs physical rewrite exact parity");
    assert_eq!(parity.checked_tokens, 3);
    assert_eq!(parity.checked_layers, 2);
    assert!(parity.max_router_weight_abs_diff < 1e-6);
    assert!(parity.max_layer_output_abs_diff < 1e-5);
    assert!(parity.max_logits_abs_diff < 1e-5);
    assert!(parity.mtp_verified);
    assert!(parity.max_mtp_logits_abs_diff < 1e-5);
    assert_eq!(parity.mtp_draft_expert_source_ids.len(), 2);

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn t_a1_10_neg() {
    let base_dir = temp_test_dir("a1_10_neg");
    let src_dir = base_dir.join("parent");
    let cfg = SyntheticQwen4Config {
        main_layers: 2,
        nextn_predict_layers: 1,
        hidden_dim: 64,
        expert_ffn_dim: 32,
        shared_ffn_dim: 32,
        expert_count: 8,
        expert_used_count: 2,
        vocab_size: 16,
        shard_count: 1,
        expert_ggml_type: GGML_TYPE_F32,
    };
    let shards = build_synthetic_sharded_qwen4_gguf(&src_dir, &cfg).expect("build src");

    // 1. Missing blk.M.nextn.eh_proj.weight when nextn=1 MUST fail closed.
    let missing_eh = base_dir.join("missing_eh.gguf");
    clone_single_shard_with_mutation(
        &shards[0],
        &missing_eh,
        Some("blk.2.nextn.eh_proj.weight"),
        None,
        None,
    );
    assert!(preflight_qwen4_gguf_strict(&missing_eh).is_err());
    assert!(
        Qwen4ExpGgufEngine::open_with_mode_strict(&missing_eh, Qwen4MemoryMode::FullResident)
            .is_err()
    );

    // 2. Missing shared expert component MUST fail closed (never silently skip shared branch).
    let missing_shared = base_dir.join("missing_shared.gguf");
    clone_single_shard_with_mutation(
        &shards[0],
        &missing_shared,
        Some("blk.0.ffn_gate_shexp.weight"),
        None,
        None,
    );
    assert!(preflight_qwen4_gguf_strict(&missing_shared).is_err());

    // 3. Wrong ffn_gate_inp_shexp dimension MUST fail closed (never silently degrade gate to 1).
    let bad_sgi = base_dir.join("bad_sgi.gguf");
    clone_single_shard_with_mutation(
        &shards[0],
        &bad_sgi,
        None,
        None,
        Some(("blk.1.ffn_gate_inp_shexp.weight", 17)),
    );
    assert!(preflight_qwen4_gguf_strict(&bad_sgi).is_err());

    // 4. Missing critical metadata (expert_used_count / expert_count) MUST fail closed.
    let missing_k = base_dir.join("missing_k.gguf");
    clone_single_shard_with_mutation(
        &shards[0],
        &missing_k,
        None,
        Some("qwen4exp.expert_used_count"),
        None,
    );
    assert!(preflight_qwen4_gguf_strict(&missing_k).is_err());

    let missing_e = base_dir.join("missing_e.gguf");
    clone_single_shard_with_mutation(
        &shards[0],
        &missing_e,
        None,
        Some("qwen4exp.expert_count"),
        None,
    );
    assert!(preflight_qwen4_gguf_strict(&missing_e).is_err());

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn t_a2_08_pos() {
    let base_dir = temp_test_dir("a2_08_pos");
    let src_dir = base_dir.join("parent");
    let child_dir = base_dir.join("child");

    let cfg = SyntheticQwen4Config {
        main_layers: 2,
        nextn_predict_layers: 1,
        hidden_dim: 64,
        expert_ffn_dim: 32,
        shared_ffn_dim: 32,
        expert_count: 8,
        expert_used_count: 2,
        vocab_size: 16,
        shard_count: 2,
        expert_ggml_type: GGML_TYPE_Q4_0,
    };
    let shards = build_synthetic_sharded_qwen4_gguf(&src_dir, &cfg).expect("build src");

    let mut parent =
        Qwen4ExpGgufEngine::open_with_mode_strict(&shards[0], Qwen4MemoryMode::FullResident)
            .expect("open strict parent");

    // 1. Verify sparse MTP execution receipt on parent and exact greedy parity with target-only decode.
    let prompt = [TokenId(2), TokenId(7)];
    let max_new = 5;
    let (mtp_tokens, receipt) = run_qwen4_mtp_verified_generation(&parent, &prompt, max_new, None)
        .expect("verified MTP generation");
    assert!(receipt.mtp_loaded);
    assert_eq!(receipt.mtp_kind, Qwen4MtpKind::SparseAndShared);
    assert!(receipt.drafted_tokens > 0);
    assert!(!receipt.expert_hits_by_source_id.is_empty());
    let total_hits: u64 = receipt.expert_hits_by_source_id.values().sum();
    assert_eq!(
        total_hits,
        (receipt.drafted_tokens * parent.top_k()) as u64,
        "every drafted MTP token must record exactly top_k real sparse expert hits"
    );
    assert_eq!(
        receipt.rejected_tokens, receipt.rollback_replays,
        "every rejected draft must execute an explicit rollback replay"
    );

    // Baseline target-only greedy tokens must match 100% identically.
    let mut target_states = parent.init_layer_states_pub();
    let mut pos = 0;
    let mut last_logits = Vec::new();
    for &t in &prompt {
        let (l, _) = parent
            .forward_token_with_hidden(t, pos, &mut target_states)
            .expect("prefill");
        pos += 1;
        last_logits = l;
    }
    let mut expected_tokens = vec![argmax_logits(&last_logits)];
    let mut cur = expected_tokens[0];
    while expected_tokens.len() < max_new {
        let (l, _) = parent
            .forward_token_with_hidden(cur, pos, &mut target_states)
            .expect("decode");
        pos += 1;
        cur = argmax_logits(&l);
        expected_tokens.push(cur);
    }
    assert_eq!(
        mtp_tokens, expected_tokens,
        "MTP speculative decode with accept/reject rollback must match target-only greedy bit-for-bit"
    );

    // 2. Rewrite MTP independently (retaining [1, 3, 5, 6] on blk.2) and verify masked parent vs child receipt parity.
    let mut specs = BTreeMap::new();
    specs.insert(
        0,
        LayerExpertRetainSpec {
            layer: 0,
            new_to_old: vec![0, 2, 4, 6],
            protected: vec![0],
        },
    );
    specs.insert(
        1,
        LayerExpertRetainSpec {
            layer: 1,
            new_to_old: vec![1, 3, 5, 7],
            protected: vec![1],
        },
    );
    let mtp_retain = vec![1, 3, 5, 6];
    specs.insert(
        2,
        LayerExpertRetainSpec {
            layer: 2,
            new_to_old: mtp_retain.clone(),
            protected: vec![1, 6],
        },
    );
    let mut plan = MoeRewritePlan::new(4, specs);
    plan.mtp_layer = Some(2);
    let manifest = rewrite_gguf_moe_sharded(&shards, &child_dir, &plan).expect("rewrite mtp");
    let child_shard0 = child_dir.join(&manifest.shards[0].filename);

    let mask = ExpertLayerMask::from_rewrite_plan(&plan).expect("mask");
    parent.set_expert_mask(Some(mask));
    let child =
        Qwen4ExpGgufEngine::open_with_mode_strict(&child_shard0, Qwen4MemoryMode::FullResident)
            .expect("open strict child");

    let (p_gen, p_rcpt) =
        run_qwen4_mtp_verified_generation(&parent, &prompt, max_new, None).expect("masked parent");
    let (c_gen, c_rcpt) =
        run_qwen4_mtp_verified_generation(&child, &prompt, max_new, Some(&mtp_retain))
            .expect("rewritten child");
    assert_eq!(p_gen, c_gen);
    assert_eq!(p_rcpt, c_rcpt);

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn t_a2_08_neg() {
    let base_dir = temp_test_dir("a2_08_neg");
    let src_dir = base_dir.join("parent");
    let cfg = SyntheticQwen4Config {
        main_layers: 2,
        nextn_predict_layers: 1,
        hidden_dim: 64,
        expert_ffn_dim: 32,
        shared_ffn_dim: 32,
        expert_count: 8,
        expert_used_count: 2,
        vocab_size: 16,
        shard_count: 1,
        expert_ggml_type: GGML_TYPE_F32,
    };
    let shards = build_synthetic_sharded_qwen4_gguf(&src_dir, &cfg).expect("build src");

    // 1. Declared nextn=1 with missing eh_proj MUST be rejected (never silently disabled!).
    let no_eh = base_dir.join("no_eh.gguf");
    clone_single_shard_with_mutation(
        &shards[0],
        &no_eh,
        Some("blk.2.nextn.eh_proj.weight"),
        None,
        None,
    );
    assert!(preflight_qwen4_gguf_strict(&no_eh).is_err());

    // 2. Incomplete 4-piece sparse MTP (missing ffn_down_exps.weight) MUST be rejected.
    let partial_sparse = base_dir.join("partial_sparse_mtp.gguf");
    clone_single_shard_with_mutation(
        &shards[0],
        &partial_sparse,
        Some("blk.2.ffn_down_exps.weight"),
        None,
        None,
    );
    assert!(preflight_qwen4_gguf_strict(&partial_sparse).is_err());

    // 3. Incomplete shared MTP branch (missing ffn_gate_inp_shexp.weight) MUST be rejected.
    let partial_shared_mtp = base_dir.join("partial_shared_mtp.gguf");
    clone_single_shard_with_mutation(
        &shards[0],
        &partial_shared_mtp,
        Some("blk.2.ffn_gate_inp_shexp.weight"),
        None,
        None,
    );
    assert!(preflight_qwen4_gguf_strict(&partial_shared_mtp).is_err());

    // 4. Verified MTP generation on a nextn=0 engine MUST fail closed (never silently skip MTP).
    let no_mtp_dir = base_dir.join("no_mtp");
    let no_mtp_cfg = SyntheticQwen4Config {
        nextn_predict_layers: 0,
        ..cfg
    };
    let no_mtp_shards =
        build_synthetic_sharded_qwen4_gguf(&no_mtp_dir, &no_mtp_cfg).expect("build nextn=0");
    let engine_no_mtp =
        Qwen4ExpGgufEngine::open_with_mode_strict(&no_mtp_shards[0], Qwen4MemoryMode::FullResident)
            .expect("open nextn=0 strict");
    assert!(
        run_qwen4_mtp_verified_generation(&engine_no_mtp, &[TokenId(1)], 3, None).is_err(),
        "requesting verified MTP generation without a loaded MTP predictor must fail closed"
    );

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn tv13_qwen4_strict_ple_detects_missing_ple_tensors_and_reports_exact_ple_layer_count() {
    use crate::artifact_binder::ArtifactReadiness;
    use crate::family_auto_adapter::auto_adapt_model_path;

    let base_dir = temp_test_dir("tv13_ple_strict");
    let full_dir = crate::qwen4_resident_wire::tests::write_full_hc_ple_qwen4exp("tv13_full");
    let full_gguf = full_dir.join("qwen4-full-hc-ple.gguf");

    // 1. Valid full HC + PLE + fused QKV fixture reports exact 1 PLE layer across strict preflight
    //    and family_auto_adapter, and CPU resident vs streaming max diff == 0.
    let pre = preflight_qwen4_gguf_strict(&full_gguf).expect("valid full HC+PLE preflight");
    assert_eq!(pre.main_layers, 2);
    assert_eq!(
        pre.components.ple_layers, 1,
        "full HC + PLE fixture must report exactly 1 PLE layer"
    );
    assert_eq!(pre.components.hc_streams, 4);
    assert!(pre.components.hc_present);

    let adapt_ok = auto_adapt_model_path(&full_gguf).expect("family_auto_adapter valid full PLE");
    assert!(
        adapt_ok.preflight_ok,
        "valid full HC+PLE fixture must pass family_auto_adapter: {:?}",
        adapt_ok.missing_tensors
    );

    let cpu_res =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(&full_gguf, Qwen4MemoryMode::FullResident)
            .expect("strict CPU full resident");
    let cpu_stream = Qwen4ExpGgufEngine::open_with_mode_strict_cpu(
        &full_gguf,
        Qwen4MemoryMode::StreamingExperts32Gb,
    )
    .expect("strict CPU streaming");
    let mut s_res = cpu_res.new_stateful_cpu_session().unwrap();
    let mut s_str = cpu_stream.new_stateful_cpu_session().unwrap();
    let mut max_diff = 0.0_f32;
    for (pos, &tok) in [TokenId(1), TokenId(2), TokenId(3)].iter().enumerate() {
        let a = s_res.step_token_observed(tok, pos, true).unwrap();
        let b = s_str.step_token_observed(tok, pos, true).unwrap();
        for (&la, &lb) in a
            .lm_logits
            .as_ref()
            .unwrap()
            .iter()
            .zip(b.lm_logits.as_ref().unwrap().iter())
        {
            max_diff = max_diff.max((la - lb).abs());
        }
    }
    assert_eq!(
        max_diff, 0.0,
        "CPU resident vs streaming logits max diff must be 0"
    );

    // 2. Deleting blk.1.ple_key.weight (or ANY required PLE tensor) MUST fail strict preflight,
    //    open_with_mode_strict, and family_auto_adapter with exact tensor localization!
    for required_ple_tensor in [
        "blk.1.ple_key.weight",
        "blk.1.ple_value.weight",
        "blk.1.ple_norm_key.weight",
        "blk.1.ple_norm_query.weight",
        "blk.1.ple_norm_conv.weight",
        "blk.1.ple_conv1d.weight",
        "per_layer_token_embd.weight",
    ] {
        let mut_path = base_dir.join(format!(
            "missing_{}.gguf",
            required_ple_tensor.replace('.', "_")
        ));
        clone_single_shard_with_mutation(
            &full_gguf,
            &mut_path,
            Some(required_ple_tensor),
            None,
            None,
        );

        let pre_err = preflight_qwen4_gguf_strict(&mut_path)
            .expect_err("strict preflight must reject missing PLE tensor");
        let pre_msg = pre_err.to_string();
        assert!(
            pre_msg.contains(required_ple_tensor),
            "strict preflight error must name exact missing tensor `{required_ple_tensor}`, got: {pre_msg}"
        );

        let open_err =
            Qwen4ExpGgufEngine::open_with_mode_strict(&mut_path, Qwen4MemoryMode::FullResident)
                .expect_err("open_with_mode_strict must reject missing PLE tensor");
        assert!(
            open_err.to_string().contains(required_ple_tensor),
            "open_with_mode_strict error must name `{required_ple_tensor}`, got: {open_err}"
        );

        let adapt_rep = auto_adapt_model_path(&mut_path).expect("auto_adapt_model_path");
        assert!(
            !adapt_rep.preflight_ok,
            "family_auto_adapter must fail preflight when `{required_ple_tensor}` is missing"
        );
        assert_eq!(
            adapt_rep.readiness,
            ArtifactReadiness::MetadataOnly,
            "incomplete PLE model must not be Executable or TensorsBound"
        );
        assert!(
            adapt_rep
                .missing_tensors
                .iter()
                .any(|m| m.contains(required_ple_tensor)),
            "family_auto_adapter missing_tensors must name `{required_ple_tensor}`, got: {:?}",
            adapt_rep.missing_tensors
        );
    }

    // 3. Non-strict open_with_mode records explicit degradation when blk.1.ple_key.weight is missing.
    let degraded_path = base_dir.join("missing_blk_1_ple_key_weight.gguf");
    let non_strict =
        Qwen4ExpGgufEngine::open_with_mode(&degraded_path, Qwen4MemoryMode::StreamingExperts32Gb)
            .expect("non-strict open succeeds with explicit degradation record");
    assert!(
        non_strict
            .degraded_warnings()
            .iter()
            .any(|w| w.contains("blk.1") && w.contains("ple_key.weight")),
        "non-strict open must record explicit PLE degradation warning, got: {:?}",
        non_strict.degraded_warnings()
    );

    let _ = fs::remove_dir_all(&full_dir);
    let _ = fs::remove_dir_all(&base_dir);
}

fn encode_f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 1 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn pack_matrix_bytes(vals: &[f32], ggml_type: u32) -> Vec<u8> {
    if ggml_type == tensvode_loader_gguf::GGML_TYPE_F16 {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&encode_f32_to_f16_bits(v).to_le_bytes());
        }
        out
    } else {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Writes a 2-layer F32 or F16 `qwen4exp` GGUF fixture with FullAttn GQA + 8-expert MoE
/// designed to test stateful multi-token attention (`I -> -I`), `final_hidden` sensitivity to
/// `output_norm` (`1 -> 2`) without logits, and exact layer-2 routing (`[6,7]`, `[0,1]`, `[2,3]`).
fn write_stateful_qwen4_fixture(
    path: &Path,
    ggml_type: u32,
    q_proj_sign: f32,
    output_norm_scale: f32,
) {
    let h = 8_usize;
    let qh = 2_usize;
    let kvh = 2_usize;
    let hd = 4_usize;
    let vocab = 8_usize;
    let exps = 8_usize;
    let top_k = 2_usize;
    let ffn_d = 4_usize;

    let mut w = GgufV3Writer::new();
    w.add_metadata(
        "general.architecture",
        tensvode_loader_gguf::GgufValue::Str("qwen4exp".into()),
    );
    w.add_metadata(
        "qwen4exp.block_count",
        tensvode_loader_gguf::GgufValue::U32(2),
    );
    w.add_metadata(
        "qwen4exp.embedding_length",
        tensvode_loader_gguf::GgufValue::U32(h as u32),
    );
    w.add_metadata(
        "qwen4exp.attention.head_count",
        tensvode_loader_gguf::GgufValue::U32(qh as u32),
    );
    w.add_metadata(
        "qwen4exp.attention.head_count_kv",
        tensvode_loader_gguf::GgufValue::U32(kvh as u32),
    );
    w.add_metadata(
        "qwen4exp.attention.key_length",
        tensvode_loader_gguf::GgufValue::U32(hd as u32),
    );
    w.add_metadata(
        "qwen4exp.rope.dimension_count",
        tensvode_loader_gguf::GgufValue::U32(2),
    );
    w.add_metadata(
        "qwen4exp.rope.freq_base",
        tensvode_loader_gguf::GgufValue::F32(1_000_000.0),
    );
    w.add_metadata(
        "qwen4exp.attention.layer_norm_rms_epsilon",
        tensvode_loader_gguf::GgufValue::F32(1e-6),
    );
    w.add_metadata(
        "qwen4exp.expert_feed_forward_length",
        tensvode_loader_gguf::GgufValue::U32(ffn_d as u32),
    );
    w.add_metadata(
        "qwen4exp.expert_count",
        tensvode_loader_gguf::GgufValue::U32(exps as u32),
    );
    w.add_metadata(
        "qwen4exp.expert_used_count",
        tensvode_loader_gguf::GgufValue::U32(top_k as u32),
    );
    w.add_metadata(
        "qwen4exp.context_length",
        tensvode_loader_gguf::GgufValue::U32(128),
    );
    let toks: Vec<_> = (0..vocab)
        .map(|i| tensvode_loader_gguf::GgufValue::Str(format!("t{i}")))
        .collect();
    w.add_metadata(
        "tokenizer.ggml.tokens",
        tensvode_loader_gguf::GgufValue::Array(toks),
    );

    // Token embeddings: strongly separated non-orthogonal/distinct patterns so:
    // tok 1 peaks strongly on dims (6, 7); tok 2 on dims (0, 1); tok 3 on dims (2, 3).
    // Include strong amplitude (6.0) on non-rotary dims (2, 3, 6, 7) and rotary dims (0, 1, 4, 5)
    // so Q*K inner product flips sign cleanly when Q is negated!
    let mut emb = vec![0.0_f32; vocab * h];
    // tok 1 -> strong positive on (6, 7)
    emb[h + 6] = 6.0;
    emb[h + 7] = 5.5;
    emb[h + 2] = 0.5;
    // tok 2 -> strong positive on (0, 1)
    emb[2 * h] = 6.0;
    emb[2 * h + 1] = 5.5;
    emb[2 * h + 4] = 0.5;
    // tok 3 -> strong positive on (2, 3)
    emb[3 * h + 2] = 6.0;
    emb[3 * h + 3] = 5.5;
    emb[3 * h + 6] = 0.5;
    for t in [0, 4, 5, 6, 7] {
        emb[t * h + (t % h)] = 2.0;
    }
    w.add_raw_tensor(
        "token_embd.weight",
        vec![h, vocab],
        ggml_type,
        pack_matrix_bytes(&emb, ggml_type),
    )
    .unwrap();
    w.add_f32_tensor("output_norm.weight", vec![h], &vec![output_norm_scale; h])
        .unwrap();

    // Identity-like output LM head [H, V]
    let mut lm_head = vec![0.0_f32; vocab * h];
    for r in 0..vocab {
        lm_head[r * h + r] = 1.0;
    }
    w.add_raw_tensor(
        "output.weight",
        vec![h, vocab],
        ggml_type,
        pack_matrix_bytes(&lm_head, ggml_type),
    )
    .unwrap();

    let mut eye_h = vec![0.0_f32; h * h];
    let mut scaled_q = vec![0.0_f32; h * h];
    let mut zero_h = vec![0.0_f32; h * h];
    let mut scaled_o = vec![0.0_f32; h * h];
    for i in 0..h {
        eye_h[i * h + i] = 1.0;
        scaled_q[i * h + i] = q_proj_sign * 4.0;
        scaled_o[i * h + i] = 4.0;
    }
    let _ = &mut zero_h;

    for l in 0..2_usize {
        let p = format!("blk.{l}");
        w.add_f32_tensor(format!("{p}.attn_norm.weight"), vec![h], &vec![1.0; h])
            .unwrap();
        w.add_f32_tensor(format!("{p}.ffn_norm.weight"), vec![h], &vec![1.0; h])
            .unwrap();

        let (wq, wo) = if l == 0 {
            (&scaled_q, &scaled_o)
        } else {
            (&zero_h, &zero_h)
        };
        w.add_raw_tensor(
            format!("{p}.attn_q.weight"),
            vec![h, h],
            ggml_type,
            pack_matrix_bytes(wq, ggml_type),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.attn_k.weight"),
            vec![h, h],
            ggml_type,
            pack_matrix_bytes(&eye_h, ggml_type),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.attn_v.weight"),
            vec![h, h],
            ggml_type,
            pack_matrix_bytes(&eye_h, ggml_type),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.attn_output.weight"),
            vec![h, h],
            ggml_type,
            pack_matrix_bytes(wo, ggml_type),
        )
        .unwrap();

        // Identity router [H, E=8]: expert e gets score x_ffn[e].
        w.add_raw_tensor(
            format!("{p}.ffn_gate_inp.weight"),
            vec![h, exps],
            ggml_type,
            pack_matrix_bytes(&eye_h, ggml_type),
        )
        .unwrap();

        // Small deterministic expert & shared weights so attention residual controls layer-1 routing cleanly.
        let exp_gu = vec![0.01_f32; exps * ffn_d * h];
        let exp_dn = vec![0.01_f32; exps * h * ffn_d];
        w.add_raw_tensor(
            format!("{p}.ffn_gate_exps.weight"),
            vec![h, ffn_d, exps],
            ggml_type,
            pack_matrix_bytes(&exp_gu, ggml_type),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_up_exps.weight"),
            vec![h, ffn_d, exps],
            ggml_type,
            pack_matrix_bytes(&exp_gu, ggml_type),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_down_exps.weight"),
            vec![ffn_d, h, exps],
            ggml_type,
            pack_matrix_bytes(&exp_dn, ggml_type),
        )
        .unwrap();

        let sh_gu = vec![0.01_f32; ffn_d * h];
        let sh_dn = vec![0.01_f32; h * ffn_d];
        w.add_raw_tensor(
            format!("{p}.ffn_gate_shexp.weight"),
            vec![h, ffn_d],
            ggml_type,
            pack_matrix_bytes(&sh_gu, ggml_type),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_up_shexp.weight"),
            vec![h, ffn_d],
            ggml_type,
            pack_matrix_bytes(&sh_gu, ggml_type),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_down_shexp.weight"),
            vec![ffn_d, h],
            ggml_type,
            pack_matrix_bytes(&sh_dn, ggml_type),
        )
        .unwrap();
        w.add_f32_tensor(
            format!("{p}.ffn_gate_inp_shexp.weight"),
            vec![h],
            &vec![0.0; h],
        )
        .unwrap();
    }

    fs::write(path, w.serialize().unwrap()).unwrap();
}

#[test]
fn tv03_tv04_stateful_cpu_session_detects_negated_q_output_norm_and_exact_f32_f16_routing() {
    use crate::qwen4_domain_profile::StreamingDomainProfiler;

    let base_dir = temp_test_dir("tv03_tv04_stateful");
    for (label, ggml_type) in [
        ("f32", GGML_TYPE_F32),
        ("f16", tensvode_loader_gguf::GGML_TYPE_F16),
    ] {
        let pos_q_path = base_dir.join(format!("pos_q_{label}.gguf"));
        let neg_q_path = base_dir.join(format!("neg_q_{label}.gguf"));
        let norm2_path = base_dir.join(format!("norm2_{label}.gguf"));
        write_stateful_qwen4_fixture(&pos_q_path, ggml_type, 1.0, 1.0);
        write_stateful_qwen4_fixture(&neg_q_path, ggml_type, -1.0, 1.0);
        write_stateful_qwen4_fixture(&norm2_path, ggml_type, 1.0, 2.0);

        let eng_pos = Qwen4ExpGgufEngine::open_with_mode_strict_cpu(
            &pos_q_path,
            Qwen4MemoryMode::FullResident,
        )
        .unwrap();
        let eng_neg = Qwen4ExpGgufEngine::open_with_mode_strict_cpu(
            &neg_q_path,
            Qwen4MemoryMode::FullResident,
        )
        .unwrap();
        let eng_norm2 = Qwen4ExpGgufEngine::open_with_mode_strict_cpu(
            &norm2_path,
            Qwen4MemoryMode::FullResident,
        )
        .unwrap();

        let seq = [TokenId(1), TokenId(2), TokenId(3)];
        let mut s_pos = eng_pos.new_stateful_cpu_session().unwrap();
        let mut s_neg = eng_neg.new_stateful_cpu_session().unwrap();

        let mut pos_steps = Vec::new();
        let mut neg_steps = Vec::new();
        for (pos, &tok) in seq.iter().enumerate() {
            pos_steps.push(s_pos.step_token_observed(tok, pos, true).unwrap());
            neg_steps.push(s_neg.step_token_observed(tok, pos, true).unwrap());
        }

        // (a1) Token 0 (`pos = 0`): 1-key softmax weight == 1.0 regardless of Q -> matches!
        let t0_diff = pos_steps[0]
            .final_hidden
            .iter()
            .zip(neg_steps[0].final_hidden.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            t0_diff < 1e-6,
            "{label}: token 0 should match under Q -> -Q, got diff={t0_diff}"
        );

        // (a2) Token 1 (`[1, 2]`): stateful KV cache makes Q -> -Q diverge cleanly!
        let t1_hidden_diff = pos_steps[1]
            .final_hidden
            .iter()
            .zip(neg_steps[1].final_hidden.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let t1_logit_diff = pos_steps[1]
            .lm_logits
            .as_ref()
            .unwrap()
            .iter()
            .zip(neg_steps[1].lm_logits.as_ref().unwrap().iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            t1_hidden_diff > 0.1 && t1_logit_diff > 0.1,
            "{label}: stateful [1, 2] MUST diverge under Q -> -Q (hidden_diff={t1_hidden_diff}, logit_diff={t1_logit_diff})"
        );

        // (a3) Sequence `[1, 2, 3]`: layer-1 routing matches `[6, 7]`, `[0, 1]`, `[2, 3]` on +I
        //      and diverges on -I!
        assert_eq!(pos_steps[0].layer_routes[1].expert_ids, vec![6, 7]);
        assert_eq!(pos_steps[1].layer_routes[1].expert_ids, vec![0, 1]);
        assert_eq!(pos_steps[2].layer_routes[1].expert_ids, vec![2, 3]);
        assert_ne!(
            pos_steps[2].layer_routes[1].expert_ids, neg_steps[2].layer_routes[1].expert_ids,
            "{label}: Q -> -Q MUST diverge in layer-1 routing on [1, 2, 3]"
        );

        // (b) Changing final norm `1 -> 2` diverges in `final_hidden` even when `need_logits == false`!
        let mut s_n1 = eng_pos.new_stateful_cpu_session().unwrap();
        let mut s_n2 = eng_norm2.new_stateful_cpu_session().unwrap();
        let step_n1 = s_n1.step_token_observed(TokenId(1), 0, false).unwrap();
        let step_n2 = s_n2.step_token_observed(TokenId(1), 0, false).unwrap();
        assert!(step_n1.lm_logits.is_none());
        assert!(step_n2.lm_logits.is_none());
        let norm_diff = step_n1
            .final_hidden
            .iter()
            .zip(step_n2.final_hidden.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            norm_diff > 0.5,
            "{label}: output_norm 1->2 MUST diverge in final_hidden even with need_logits=false (diff={norm_diff})"
        );

        // (c) `profile_domain_tokens` shares the exact same stateful trajectory as `Qwen4CpuEvalSession`.
        let mut profiler = StreamingDomainProfiler::new(["eval".to_string()]);
        let count = eng_pos
            .profile_domain_tokens("eval", &seq, &mut profiler)
            .unwrap();
        assert_eq!(count, 3);
        let l1_prof = profiler.profile(1, "eval").unwrap();
        assert_eq!(l1_prof.valid_tokens, 3);
        for eid in [6_usize, 7, 0, 1, 2, 3] {
            assert_eq!(
                l1_prof.experts.get(&eid).map(|s| s.hit_count),
                Some(1),
                "{label}: profile_domain_tokens must match stateful layer-1 route hits for expert {eid}"
            );
        }
    }

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn tv18_zero_layer_trace_rejected_and_resident_gpu_engine_blocks_empty_host_session() {
    // 1. 0-layer trace on a non-empty model MUST NEVER pass equality!
    assert!(validate_qwen4_trace_counts(2, 0, 0).is_err());
    assert!(validate_qwen4_trace_counts(2, 2, 0).is_err());
    assert!(validate_qwen4_trace_counts(2, 0, 2).is_err());
    assert!(validate_qwen4_trace_counts(0, 0, 0).is_err());
    assert!(validate_qwen4_trace_counts(2, 2, 2).is_ok());

    // 2. When host layers are moved into a GPU-resident session, CPU stateful session &
    //    profile_domain_tokens MUST return explicit `CoreError::Unsupported` (never 0 layers!).
    let full_dir = crate::qwen4_resident_wire::tests::write_full_hc_ple_qwen4exp("tv18_resident");
    let full_gguf = full_dir.join("qwen4-full-hc-ple.gguf");
    let eng = Qwen4ExpGgufEngine::open_with_mode_strict(&full_gguf, Qwen4MemoryMode::FullResident)
        .unwrap();
    if eng.is_resident_gpu_active() {
        let sess_err = eng.new_stateful_cpu_session().err().unwrap();
        assert!(
            matches!(sess_err, CoreError::Unsupported(_)),
            "GPU-resident engine must fail new_stateful_cpu_session with Unsupported, got {sess_err:?}"
        );
        let mut profiler = crate::qwen4_domain_profile::StreamingDomainProfiler::new(["d"]);
        let prof_err = eng
            .profile_domain_tokens("d", &[TokenId(1)], &mut profiler)
            .unwrap_err();
        assert!(
            matches!(prof_err, CoreError::Unsupported(_)),
            "GPU-resident engine must fail profile_domain_tokens with Unsupported, got {prof_err:?}"
        );
    } else {
        // On CPU-only build, host layers are retained and stateful session returns all 2 layers.
        let mut sess = eng.new_stateful_cpu_session().unwrap();
        let step = sess.step_token_observed(TokenId(1), 0, false).unwrap();
        assert_eq!(step.layer_routes.len(), 2);
    }

    let _ = fs::remove_dir_all(&full_dir);
}

#[test]
fn tv13_qwen4_hc_and_gdn_unified_contract_rejects_every_missing_tensor_across_all_three_entrypoints()
 {
    use crate::artifact_binder::ArtifactReadiness;
    use crate::family_auto_adapter::auto_adapt_model_path;

    let base_dir = temp_test_dir("tv13_hc_gdn_unified");
    let full_dir = crate::qwen4_resident_wire::tests::write_full_hc_ple_qwen4exp("tv13_hc_gdn");
    let full_gguf = full_dir.join("qwen4-full-hc-ple.gguf");

    // Baseline valid full HC + GDN + PLE model passes ALL THREE entrypoints identically.
    let pre_ok = preflight_qwen4_gguf_strict(&full_gguf).expect("valid strict preflight");
    assert_eq!(pre_ok.components.hc_streams, 4);
    assert!(pre_ok.components.hc_present);
    assert_eq!(pre_ok.components.gdn_layers, 1);
    assert_eq!(pre_ok.components.gqa_layers, 1);
    assert_eq!(pre_ok.components.ple_layers, 1);
    let adapt_ok = auto_adapt_model_path(&full_gguf).expect("valid family_auto_adapter");
    assert!(adapt_ok.preflight_ok, "{:?}", adapt_ok.missing_tensors);
    assert_eq!(adapt_ok.readiness, ArtifactReadiness::Executable);
    let _open_ok =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(&full_gguf, Qwen4MemoryMode::FullResident)
            .expect("valid strict CPU open");

    let required_hc_and_gdn_tensors = [
        // Output HC head
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        // Layer 0 HC modules
        "blk.0.hc_attn_norm.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.hc_ffn_norm.weight",
        "blk.0.hc_ffn_down_inject.weight",
        "blk.0.hc_ffn_up.weight",
        // Layer 1 HC modules
        "blk.1.hc_attn_norm.weight",
        "blk.1.hc_attn_down_inject.weight",
        "blk.1.hc_attn_up.weight",
        "blk.1.hc_ffn_norm.weight",
        "blk.1.hc_ffn_down_inject.weight",
        "blk.1.hc_ffn_up.weight",
        // Layer 0 Gated DeltaNet
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_ba.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
        "blk.0.ssm_norm.weight",
        "blk.0.ssm_out.weight",
    ];

    for missing_tensor in required_hc_and_gdn_tensors {
        let mut_path = base_dir.join(format!("drop_{}.gguf", missing_tensor.replace('.', "_")));
        clone_single_shard_with_mutation(&full_gguf, &mut_path, Some(missing_tensor), None, None);

        // 1. preflight_qwen4_gguf_strict MUST reject and name exact missing tensor.
        let pre_err = preflight_qwen4_gguf_strict(&mut_path)
            .expect_err(&format!("preflight must reject missing `{missing_tensor}`"));
        assert!(
            pre_err.to_string().contains(missing_tensor),
            "preflight error must name `{missing_tensor}`, got: {pre_err}"
        );

        // 2. open_with_mode_strict & open_with_mode_strict_cpu MUST reject identically.
        let open_err =
            Qwen4ExpGgufEngine::open_with_mode_strict(&mut_path, Qwen4MemoryMode::FullResident)
                .expect_err(&format!(
                    "open_with_mode_strict must reject missing `{missing_tensor}`"
                ));
        assert!(
            open_err.to_string().contains(missing_tensor),
            "open_with_mode_strict error must name `{missing_tensor}`, got: {open_err}"
        );
        let open_cpu_err =
            Qwen4ExpGgufEngine::open_with_mode_strict_cpu(&mut_path, Qwen4MemoryMode::FullResident)
                .expect_err(&format!(
                    "open_with_mode_strict_cpu must reject missing `{missing_tensor}`"
                ));
        assert!(
            open_cpu_err.to_string().contains(missing_tensor),
            "open_with_mode_strict_cpu error must name `{missing_tensor}`, got: {open_cpu_err}"
        );

        // 3. family_auto_adapter MUST reject consistently (`MetadataOnly`, exact missing tensor).
        let adapt_rep = auto_adapt_model_path(&mut_path).expect("auto_adapt_model_path");
        assert!(
            !adapt_rep.preflight_ok,
            "family_auto_adapter must fail preflight when `{missing_tensor}` is missing"
        );
        assert_eq!(
            adapt_rep.readiness,
            ArtifactReadiness::MetadataOnly,
            "incomplete HC/GDN fixture (`{missing_tensor}`) must be MetadataOnly, got {:?}",
            adapt_rep.readiness
        );
        assert!(
            adapt_rep
                .missing_tensors
                .iter()
                .any(|m| m.contains(missing_tensor)),
            "family_auto_adapter missing_tensors must name `{missing_tensor}`, got: {:?}",
            adapt_rep.missing_tensors
        );
    }

    // 4. Non-strict open_with_mode records explicit degradation notices for missing HC/GDN parts.
    for (tensor_name, expected_tag) in [
        ("blk.0.hc_attn_norm.weight", "degraded_hc_layer"),
        ("blk.0.ssm_ba.weight", "degraded_gdn_layer"),
        ("blk.0.ssm_norm.weight", "degraded_gdn_layer"),
    ] {
        let mut_path = base_dir.join(format!("drop_{}.gguf", tensor_name.replace('.', "_")));
        let eng =
            Qwen4ExpGgufEngine::open_with_mode(&mut_path, Qwen4MemoryMode::StreamingExperts32Gb)
                .expect("non-strict open should record degradation");
        assert!(
            eng.degraded_warnings()
                .iter()
                .any(|w| w.contains(expected_tag) && w.contains(tensor_name)),
            "expected degradation warning `{expected_tag}` naming `{tensor_name}`, got: {:?}",
            eng.degraded_warnings()
        );
    }

    let _ = fs::remove_dir_all(&full_dir);
    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn tv13_qwen4_split_hc_and_unfused_gdn_variants_consistent_across_all_three_entrypoints() {
    use crate::artifact_binder::ArtifactReadiness;
    use crate::family_auto_adapter::auto_adapt_model_path;
    use tensvode_loader_gguf::GgufValue;

    let base_dir = temp_test_dir("tv13_split_hc_unfused_gdn");
    let valid_path = base_dir.join("split_hc_unfused_gdn.gguf");

    let h = 16_usize;
    let hc = 2_usize;
    let hc_dim = h * hc;
    let hc_lo = 8_usize;
    let q_heads = 2_usize;
    let kv_heads = 2_usize;
    let hd = 8_usize;
    let k_total = kv_heads * hd;
    let v_total = q_heads * hd;
    let conv_ch = 2 * k_total + v_total;
    let conv_k = 4_usize;
    let ffn_d = 8_usize;
    let exps = 4_usize;
    let vocab = 8_usize;

    let mut w = GgufV3Writer::new();
    w.add_metadata("general.architecture", GgufValue::Str("qwen4exp".into()));
    w.add_metadata("qwen4exp.block_count", GgufValue::U32(1));
    w.add_metadata("qwen4exp.embedding_length", GgufValue::U32(h as u32));
    w.add_metadata("qwen4exp.hyper_connection.count", GgufValue::U32(hc as u32));
    w.add_metadata(
        "qwen4exp.attention.head_count",
        GgufValue::U32(q_heads as u32),
    );
    w.add_metadata(
        "qwen4exp.attention.head_count_kv",
        GgufValue::U32(kv_heads as u32),
    );
    w.add_metadata("qwen4exp.attention.key_length", GgufValue::U32(hd as u32));
    w.add_metadata(
        "qwen4exp.expert_feed_forward_length",
        GgufValue::U32(ffn_d as u32),
    );
    w.add_metadata("qwen4exp.expert_count", GgufValue::U32(exps as u32));
    w.add_metadata("qwen4exp.expert_used_count", GgufValue::U32(2));
    w.add_metadata("qwen4exp.context_length", GgufValue::U32(128));
    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| GgufValue::Str(format!("t{i}")))
        .collect();
    w.add_metadata("tokenizer.ggml.tokens", GgufValue::Array(toks));

    w.add_f32_tensor("token_embd.weight", vec![h, vocab], &vec![0.1; h * vocab])
        .unwrap();
    w.add_f32_tensor("output_hc_norm.weight", vec![hc_dim], &vec![1.0; hc_dim])
        .unwrap();
    w.add_f32_tensor(
        "output_hc_down.weight",
        vec![hc_dim, hc_lo],
        &vec![0.05; hc_dim * hc_lo],
    )
    .unwrap();
    w.add_f32_tensor(
        "output_hc_up.weight",
        vec![hc_lo, hc_dim],
        &vec![0.05; hc_lo * hc_dim],
    )
    .unwrap();
    w.add_f32_tensor("output.weight", vec![h, vocab], &vec![0.1; h * vocab])
        .unwrap();

    // Split HC (down + inject) for BOTH hc_attn and hc_ffn on blk.0
    for kind in ["hc_attn", "hc_ffn"] {
        w.add_f32_tensor(
            format!("blk.0.{kind}_norm.weight"),
            vec![hc_dim],
            &vec![1.0; hc_dim],
        )
        .unwrap();
        w.add_f32_tensor(
            format!("blk.0.{kind}_down.weight"),
            vec![hc_dim, hc_lo],
            &vec![0.05; hc_dim * hc_lo],
        )
        .unwrap();
        w.add_f32_tensor(
            format!("blk.0.{kind}_inject.weight"),
            vec![hc_dim, hc],
            &vec![0.05; hc_dim * hc],
        )
        .unwrap();
        w.add_f32_tensor(
            format!("blk.0.{kind}_up.weight"),
            vec![hc_lo, hc_dim],
            &vec![0.05; hc_lo * hc_dim],
        )
        .unwrap();
    }
    // Unfused GDN (`attn_qkv` + `attn_gate` + `ssm_alpha` + `ssm_beta` + conv1d + decay + norm + out)
    w.add_f32_tensor(
        "blk.0.attn_qkv.weight",
        vec![h, conv_ch],
        &vec![0.02; h * conv_ch],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.attn_gate.weight",
        vec![h, v_total],
        &vec![0.02; h * v_total],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ssm_alpha.weight",
        vec![h, q_heads],
        &vec![0.02; h * q_heads],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ssm_beta.weight",
        vec![h, q_heads],
        &vec![0.02; h * q_heads],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ssm_conv1d.weight",
        vec![conv_k, conv_ch],
        &vec![0.02; conv_k * conv_ch],
    )
    .unwrap();
    w.add_f32_tensor("blk.0.ssm_a", vec![q_heads], &vec![-0.5; q_heads])
        .unwrap();
    w.add_f32_tensor("blk.0.ssm_dt.bias", vec![q_heads], &vec![0.1; q_heads])
        .unwrap();
    w.add_f32_tensor("blk.0.ssm_norm.weight", vec![hd], &vec![1.0; hd])
        .unwrap();
    w.add_f32_tensor(
        "blk.0.ssm_out.weight",
        vec![v_total, h],
        &vec![0.02; v_total * h],
    )
    .unwrap();

    // MoE + shared expert
    w.add_f32_tensor(
        "blk.0.ffn_gate_inp.weight",
        vec![h, exps],
        &vec![0.05; h * exps],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ffn_gate_exps.weight",
        vec![h, ffn_d, exps],
        &vec![0.02; h * ffn_d * exps],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ffn_up_exps.weight",
        vec![h, ffn_d, exps],
        &vec![0.02; h * ffn_d * exps],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ffn_down_exps.weight",
        vec![ffn_d, h, exps],
        &vec![0.02; ffn_d * h * exps],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ffn_gate_shexp.weight",
        vec![h, ffn_d],
        &vec![0.02; h * ffn_d],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ffn_up_shexp.weight",
        vec![h, ffn_d],
        &vec![0.02; h * ffn_d],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ffn_down_shexp.weight",
        vec![ffn_d, h],
        &vec![0.02; ffn_d * h],
    )
    .unwrap();
    w.add_f32_tensor("blk.0.ffn_gate_inp_shexp.weight", vec![h], &vec![0.02; h])
        .unwrap();
    fs::write(&valid_path, w.serialize().unwrap()).unwrap();

    // Valid split-HC + unfused-GDN passes ALL THREE entrypoints!
    assert!(preflight_qwen4_gguf_strict(&valid_path).is_ok());
    assert!(
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(&valid_path, Qwen4MemoryMode::FullResident)
            .is_ok()
    );
    let rep = auto_adapt_model_path(&valid_path).unwrap();
    assert!(rep.preflight_ok, "{:?}", rep.missing_tensors);
    assert_eq!(rep.readiness, ArtifactReadiness::Executable);

    // Dropping ANY split HC or unfused GDN companion tensor rejects consistently across ALL THREE!
    for drop_name in [
        "blk.0.hc_attn_down.weight",
        "blk.0.hc_attn_inject.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_beta.weight",
    ] {
        let mut_path = base_dir.join(format!("drop_{}.gguf", drop_name.replace('.', "_")));
        clone_single_shard_with_mutation(&valid_path, &mut_path, Some(drop_name), None, None);

        let pe = preflight_qwen4_gguf_strict(&mut_path).unwrap_err();
        assert!(pe.to_string().contains(drop_name), "got: {pe}");
        let oe =
            Qwen4ExpGgufEngine::open_with_mode_strict_cpu(&mut_path, Qwen4MemoryMode::FullResident)
                .unwrap_err();
        assert!(oe.to_string().contains(drop_name), "got: {oe}");
        let ar = auto_adapt_model_path(&mut_path).unwrap();
        assert!(!ar.preflight_ok);
        assert_eq!(ar.readiness, ArtifactReadiness::MetadataOnly);
        assert!(
            ar.missing_tensors.iter().any(|m| m.contains(drop_name)),
            "expected `{drop_name}` in {:?}",
            ar.missing_tensors
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}
