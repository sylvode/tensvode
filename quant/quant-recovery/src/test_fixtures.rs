#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::{
    AHandoffManifest, ApprovedVariantEntry, ArmEvalReceipt, Digest, HANDOFF_SCHEMA_V1,
    QatForwardSaved, QatSteGrads, RecoveryArmKind, ReloadSourceKind, compute_mean_nll_f64,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_quant_codec::{SymIntBlockTensor, dequantize_sym_int};
use tensvode_quant_pack::{
    AlignmentTier, PackageBuilder, SegmentKey, SegmentRole, VerifiedPackageHandle,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    pub(crate) fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tv-quant-recovery-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(crate) fn matmul_x_wt(x: &[f32], m: usize, k: usize, w: &[f32], n: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; m * n];
    for tok in 0..m {
        for out_n in 0..n {
            let mut acc = 0.0_f64;
            for col in 0..k {
                acc += f64::from(x[tok * k + col]) * f64::from(w[out_n * k + col]);
            }
            y[tok * n + out_n] = acc as f32;
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn lsq_surrogate_loss_f64(
    w: &[f64],
    s_groups: &[f64],
    grad_y: &[f64],
    q_frozen: &[i8],
    s0_groups: &[f64],
    w0: &[f64],
    group_size: usize,
    m: f64,
) -> f64 {
    let mut loss = 0.0_f64;
    for (idx, &wi) in w.iter().enumerate() {
        let g = idx / group_size;
        let s = s_groups[g];
        let s0 = s0_groups[g];
        let c0 = (w0[idx] / s0).clamp(-m, m);
        let const_offset = f64::from(q_frozen[idx]) - c0;
        let c = (wi / s).clamp(-m, m);
        loss += grad_y[idx] * s * (c + const_offset);
    }
    loss
}

/// Verifies analytical STE `grad_weights`, unscaled `grad_scales_raw`, and LSQ-scaled `grad_scales`
/// against central finite differences of the differentiable LSQ straight-through surrogate.
pub(crate) fn assert_lsq_finite_diff_parity(
    w_lsq: &[f32],
    grad_y: &[f32],
    saved: &QatForwardSaved,
    grads: &QatSteGrads,
    m_f64: f64,
) {
    let w0: Vec<f64> = w_lsq.iter().map(|&v| f64::from(v)).collect();
    let s0: Vec<f64> = saved
        .saved_f16_scales
        .iter()
        .map(|&b| f64::from(f16_to_f32(b)))
        .collect();
    let gy: Vec<f64> = grad_y.iter().map(|&v| f64::from(v)).collect();
    let eps = 1e-6_f64;
    let gs = saved.group_size;

    for i in 0..w0.len() {
        let (mut wp, mut wm) = (w0.clone(), w0.clone());
        wp[i] += eps;
        wm[i] -= eps;
        let lp = lsq_surrogate_loss_f64(&wp, &s0, &gy, &saved.quantized_codes, &s0, &w0, gs, m_f64);
        let lm = lsq_surrogate_loss_f64(&wm, &s0, &gy, &saved.quantized_codes, &s0, &w0, gs, m_f64);
        assert!(((lp - lm) / (2.0 * eps) - f64::from(grads.grad_weights[i])).abs() < 1e-5);
    }
    let lsq_factor = 1.0_f64 / ((gs as f64) * m_f64).sqrt();
    for g in 0..s0.len() {
        let (mut sp, mut sm) = (s0.clone(), s0.clone());
        sp[g] += eps;
        sm[g] -= eps;
        let lp = lsq_surrogate_loss_f64(&w0, &sp, &gy, &saved.quantized_codes, &s0, &w0, gs, m_f64);
        let lm = lsq_surrogate_loss_f64(&w0, &sm, &gy, &saved.quantized_codes, &s0, &w0, gs, m_f64);
        let fd_ds = (lp - lm) / (2.0 * eps);
        assert!((fd_ds - f64::from(grads.grad_scales_raw[g])).abs() < 1e-5);
        assert!((fd_ds * lsq_factor - f64::from(grads.grad_scales[g])).abs() < 1e-5);
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct SubprocEvalOutput {
    pub(crate) pid: u32,
    pub(crate) root_digest: Digest,
    pub(crate) logits: Vec<f32>,
    pub(crate) nll: f64,
}

pub(crate) fn pack_sym_int_tvqpack(
    out_dir: &Path,
    param_key: &str,
    variant_id: Digest,
    tensor: &SymIntBlockTensor,
) -> Digest {
    let graph_ref = Digest::hash_domain("graph", b"q39_linear_head");
    let binding_id = Digest::hash_domain("binding", variant_id.as_bytes());
    let mut meta = Vec::with_capacity(9);
    meta.push(tensor.bits);
    meta.extend_from_slice(&(tensor.group_size as u32).to_le_bytes());
    meta.extend_from_slice(&(tensor.num_elements as u32).to_le_bytes());

    let mut builder = PackageBuilder::new("qwen3_test", "rev_q39", graph_ref, binding_id);
    builder.add_segment(
        SegmentKey::new(param_key, variant_id, SegmentRole::Codes, 0, 0),
        AlignmentTier::Regular64,
        tensor.packed_codes.clone(),
    );
    builder.add_segment(
        SegmentKey::new(param_key, variant_id, SegmentRole::Scales, 0, 0),
        AlignmentTier::Regular64,
        tensor.scales_f16_le.clone(),
    );
    builder.add_segment(
        SegmentKey::new(param_key, variant_id, SegmentRole::SlotLayout, 0, 0),
        AlignmentTier::Regular64,
        meta,
    );
    builder.seal(out_dir, None).unwrap().root_digest
}

pub(crate) fn eval_tvqpack_from_disk(
    pkg_dir: &Path,
    x_eval: &[f32],
    targets: &[usize],
) -> SubprocEvalOutput {
    let caps = BTreeSet::new();
    let pubkeys = BTreeMap::new();
    let mut handle =
        VerifiedPackageHandle::open_and_verify(pkg_dir, &caps, &pubkeys, false).unwrap();
    handle.verify_all_shards_full(None).unwrap();

    let records = handle.qidx().records().to_vec();
    let (mut codes, mut scales, mut meta) = (Vec::new(), Vec::new(), Vec::new());
    for rec in &records {
        let payload = handle.read_verified_record(rec, None).unwrap();
        match rec.role {
            SegmentRole::Codes => codes = payload,
            SegmentRole::Scales => scales = payload,
            SegmentRole::SlotLayout => meta = payload,
            _ => {}
        }
    }
    let tensor = SymIntBlockTensor {
        bits: meta[0],
        group_size: u32::from_le_bytes([meta[1], meta[2], meta[3], meta[4]]) as usize,
        num_elements: u32::from_le_bytes([meta[5], meta[6], meta[7], meta[8]]) as usize,
        scales_f16_le: scales,
        packed_codes: codes,
    };
    let weights = dequantize_sym_int(&tensor).unwrap();
    let vocab_size = 4_usize;
    let k = tensor.num_elements / vocab_size;
    let logits = matmul_x_wt(x_eval, targets.len(), k, &weights, vocab_size);
    let nll = compute_mean_nll_f64(&logits, vocab_size, targets).unwrap();
    SubprocEvalOutput {
        pid: std::process::id(),
        root_digest: handle.root_digest(),
        logits,
        nll,
    }
}

pub(crate) fn run_q39_subprocess_eval(pkg_dir: &Path, expected_root: Digest) -> SubprocEvalOutput {
    let exe = std::env::current_exe().unwrap();
    let output = Command::new(&exe)
        .args(["--exact", "tests::t_q39_pos", "--nocapture"])
        .env("TV_Q39_SUBPROC_EVAL_PKG", pkg_dir)
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("TV_Q39_RESULT="))
        .expect("missing TV_Q39_RESULT line from subprocess");
    let parsed: SubprocEvalOutput = serde_json::from_str(line).unwrap();
    assert_ne!(parsed.pid, std::process::id());
    assert_eq!(parsed.root_digest, expected_root);
    parsed
}

pub(crate) fn make_arm_receipt(
    arm: RecoveryArmKind,
    source: ReloadSourceKind,
    pid: Option<u32>,
    split_sha: Digest,
) -> ArmEvalReceipt {
    ArmEvalReceipt {
        arm,
        reload_source: source,
        subprocess_pid: pid,
        package_root_digest: Digest::hash_domain("pkg", &[arm.tag()]),
        dev_select_split_sha256: split_sha,
        proxy_nll: None,
        reloaded_nll: 1.5,
        kl_vs_master: 0.02,
        top1_agree: 0.98,
        code_exec_pass_rate: 0.95,
    }
}

pub(crate) fn build_supernet_fixture(
    supernet_dir: &Path,
) -> (AHandoffManifest, Vec<(String, Digest)>) {
    let v0_hi = Digest::hash_domain("variant", b"l0_int4");
    let v0_lo = Digest::hash_domain("variant", b"l0_int2");
    let v1_hi = Digest::hash_domain("variant", b"l1_int4");
    let v1_lo = Digest::hash_domain("variant", b"l1_int2");

    let graph_ref = Digest::hash_domain("graph", b"supernet_2layer");
    let binding_id = Digest::hash_domain("binding", b"supernet_all4");
    let mut builder = PackageBuilder::new("qwen3_supernet", "rev_q41", graph_ref, binding_id);
    for (pk, vid, bytes) in [
        ("blk.0.w", v0_hi, vec![0x41_u8; 64]),
        ("blk.0.w", v0_lo, vec![0x21_u8; 32]),
        ("blk.1.w", v1_hi, vec![0x42_u8; 64]),
        ("blk.1.w", v1_lo, vec![0x22_u8; 32]),
    ] {
        builder.add_segment(
            SegmentKey::new(pk, vid, SegmentRole::Codes, 0, 0),
            AlignmentTier::Regular64,
            bytes,
        );
        builder.add_segment(
            SegmentKey::new(pk, vid, SegmentRole::Scales, 0, 0),
            AlignmentTier::Regular64,
            f32_to_f16(0.5).to_le_bytes().to_vec(),
        );
    }
    let summary = builder.seal(supernet_dir, None).unwrap();

    let mk =
        |pk: &str, vid: Digest, fmt: &str, bpw: u32, lat: u64, bytes: u64| ApprovedVariantEntry {
            param_key_id: pk.to_owned(),
            variant_id: vid,
            format_id: fmt.to_owned(),
            bpw_x100: bpw,
            measured_latency_us: lat,
            measured_bytes: bytes,
            device_fingerprint: "apple_m4_metal_v1".to_owned(),
        };
    let approved_variants = vec![
        mk("blk.0.w", v0_hi, "tv.sym_int4_v1", 450, 120, 66),
        mk("blk.0.w", v0_lo, "tv.sym_int2_v1", 250, 80, 34),
        mk("blk.1.w", v1_hi, "tv.sym_int4_v1", 450, 125, 66),
        mk("blk.1.w", v1_lo, "tv.sym_int2_v1", 250, 82, 34),
    ];

    let combo_hi = vec![
        AHandoffManifest::variant_selector("blk.0.w", v0_hi),
        AHandoffManifest::variant_selector("blk.1.w", v1_hi),
    ];
    let combo_lo = vec![
        AHandoffManifest::variant_selector("blk.0.w", v0_lo),
        AHandoffManifest::variant_selector("blk.1.w", v1_lo),
    ];
    let unseen_combo = vec![
        AHandoffManifest::variant_selector("blk.0.w", v0_hi),
        AHandoffManifest::variant_selector("blk.1.w", v1_lo),
    ];
    let mut unseen_combination_ids = BTreeSet::new();
    unseen_combination_ids.insert(AHandoffManifest::canonical_combination_id(&unseen_combo));
    unseen_combination_ids.insert("unseen_mixed_hi_lo".to_owned());

    let mut data_roles = BTreeMap::new();
    data_roles.insert("supernet_train".to_owned(), "train_corpus_v1".to_owned());
    data_roles.insert("budget_select".to_owned(), "dev_select_v1".to_owned());

    let manifest = AHandoffManifest {
        schema: HANDOFF_SCHEMA_V1.to_owned(),
        base_package_digest: summary.root_digest,
        approved_variants,
        allowed_subnet_combinations: vec![combo_hi, combo_lo],
        unseen_combination_ids,
        data_roles,
        surgery_map: BTreeMap::new(),
    };
    let all_ids = vec![
        ("blk.0.w".to_owned(), v0_hi),
        ("blk.0.w".to_owned(), v0_lo),
        ("blk.1.w".to_owned(), v1_hi),
        ("blk.1.w".to_owned(), v1_lo),
    ];
    (manifest, all_ids)
}
