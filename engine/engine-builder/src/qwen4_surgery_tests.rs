use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_types::TokenId;
use tensvode_loader_gguf::moe_rewrite::{
    LayerExpertRetainSpec, MoeRewritePlan, SyntheticQwen4Config, build_synthetic_sharded_qwen4_gguf,
    rewrite_gguf_moe_sharded,
};
use tensvode_loader_gguf::{GGML_TYPE_F32, GGML_TYPE_Q4_0, GgufV3Writer, ShardedGgufReader};

use super::*;
use crate::qwen4_gguf::{Qwen4ExpGgufEngine, Qwen4MemoryMode, argmax_logits};
use crate::qwen4_mtp::Qwen4MtpKind;

static TEST_NONCE: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(tag: &str) -> PathBuf {
    let n = TEST_NONCE.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tv_qwen4_surgery_{tag}_{}_{n}",
        std::process::id()
    ));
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
    let manifest =
        rewrite_gguf_moe_sharded(&shards, &out_dir, &plan).expect("physical rewrite");
    assert_eq!(manifest.orig_expert_count, 8);
    assert_eq!(manifest.new_expert_count, 4);
    let child_shard0 = out_dir.join(&manifest.shards[0].filename);

    // 3. Exact parity between logically masked parent and physically rewritten child.
    let probe_tokens = [TokenId(1), TokenId(5), TokenId(9)];
    let parity = verify_logical_vs_physical_qwen4_parity(&shards[0], &child_shard0, &plan, &probe_tokens)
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
    let (mtp_tokens, receipt) =
        run_qwen4_mtp_verified_generation(&parent, &prompt, max_new, None)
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
