#![allow(clippy::unwrap_used)]

use super::*;
use tensvode_distributed_core::SingleProcessComm;

struct DivergentMockComm;
impl CollectiveCommunicator for DivergentMockComm {
    fn rank(&self) -> usize {
        0
    }
    fn world_size(&self) -> usize {
        2
    }
    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(local.to_vec())
    }
    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        Ok(local.to_vec())
    }
    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        // Simulate peer rank holding a different subnet config hash!
        Ok(local.saturating_sub(1))
    }
    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(local.to_vec())
    }
    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(full.to_vec())
    }
}

#[test]
fn t_b1_06_pos() {
    let topo = CheckpointTopology {
        dp_size: 1,
        tp_size: 1,
        cp_size: 1,
        rank: 0,
    };
    let mut tr = ModularSupernetTrainer::try_new(
        ModularStage::S0Check,
        4, // experts 0, 1, 2, 3
        4,
        1234,
        topo,
        "sha256:g-b106",
        "sha256:p-b106",
        "sha256:d-b106",
    )
    .unwrap();
    let x = [0.6_f32, -0.4, 0.8, -0.2];
    let y = [0.5_f32, 0.3, -0.7, 0.4];
    // Subnets touching experts {0, 1, 2} ONLY -> expert 3 (ParamId(13)) stays UNHIT!
    let subnets = vec![
        ActiveSubnetConfig {
            subnet_id: "sub_012".to_string(),
            expert_ids: vec![0, 1, 2],
            loss_weight: 0.5,
        },
        ActiveSubnetConfig {
            subnet_id: "sub_01".to_string(),
            expert_ids: vec![0, 1],
            loss_weight: 0.5,
        },
    ];

    // 1. S0Check does ZERO mutations!
    let before_s0 = tr.params.clone();
    let r0 = tr
        .run_modular_step(&x, &y, &subnets, None, &SingleProcessComm)
        .unwrap();
    assert_eq!(r0.step_after, 0);
    assert_eq!(tr.params, before_s0);

    // 2. S1Adapt updates router/bridge/hit experts while keeping SharedStem (ParamId(0)) & unhit expert 3 frozen!
    tr.set_stage(ModularStage::S1Adapt).unwrap();
    let before_s1 = tr.params.clone();
    let r1 = tr
        .run_modular_step(&x, &y, &subnets, None, &SingleProcessComm)
        .unwrap();
    assert_eq!(r1.amp_action, AmpStepAction::CommitOptimizerStep);
    assert_eq!(tr.params[&ParamId(0)], before_s1[&ParamId(0)]); // SharedStem frozen!
    assert_eq!(tr.params[&ParamId(13)], before_s1[&ParamId(13)]); // Expert 3 unhit!
    assert_eq!(tr.tracker.active_step(ParamId(13)), 0);
    ModularSupernetTrainer::verify_unhit_params_immutable(
        &before_s1,
        &tr.params,
        &r1.updated_param_ids,
    )
    .unwrap();

    // 3. S2JointSubnets: save full snapshot at step 3, resume in fresh trainer, verify exact parity!
    tr.set_stage(ModularStage::S2JointSubnets).unwrap();
    let full_and_min = vec![
        ActiveSubnetConfig {
            subnet_id: "full".to_string(),
            expert_ids: vec![0, 1, 2, 3],
            loss_weight: 0.5,
        },
        ActiveSubnetConfig {
            subnet_id: "min".to_string(),
            expert_ids: vec![0, 2],
            loss_weight: 0.5,
        },
    ];
    let dir = std::env::temp_dir().join(format!("tv_b1_06_pos_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let mut trace_a = Vec::new();
    for s in 0..6 {
        let rec = tr
            .run_modular_step(&x, &y, &full_and_min, None, &SingleProcessComm)
            .unwrap();
        trace_a.push(rec);
        if s == 2 {
            tr.save_supernet_snapshot(&dir, 256).unwrap();
        }
    }

    let mut resumed = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        4,
        4,
        9999, // different initial seed -- must be completely overwritten by snapshot!
        topo,
        "sha256:g-b106",
        "sha256:p-b106",
        "sha256:d-b106",
    )
    .unwrap();
    resumed.restore_supernet_snapshot(&dir).unwrap();
    let mut trace_b = Vec::new();
    for _ in 3..6 {
        trace_b.push(
            resumed
                .run_modular_step(&x, &y, &full_and_min, None, &SingleProcessComm)
                .unwrap(),
        );
    }
    assert_eq!(&trace_a[3..6], &trace_b[..]);
    assert_eq!(tr.params, resumed.params);
    assert_eq!(tr.optimizer.moments, resumed.optimizer.moments);
    assert_eq!(
        tr.tracker.active_steps_map(),
        resumed.tracker.active_steps_map()
    );
    assert_eq!(tr.router_hit_counts, resumed.router_hit_counts);

    // 4. S3Extract freezes weights cleanly
    resumed.set_stage(ModularStage::S3Extract).unwrap();
    let before_s3 = resumed.params.clone();
    resumed
        .run_modular_step(&x, &y, &full_and_min, None, &SingleProcessComm)
        .unwrap();
    assert_eq!(resumed.params, before_s3);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn t_b1_06_neg() {
    let topo = CheckpointTopology {
        dp_size: 2,
        tp_size: 1,
        cp_size: 1,
        rank: 0,
    };
    let mut tr = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        4,
        4,
        55,
        topo,
        "sha256:g-neg",
        "sha256:p-neg",
        "sha256:d-neg",
    )
    .unwrap();
    let x = [0.5_f32, -0.3, 0.7, 0.2];
    let y = [0.1_f32, 0.4, -0.2, 0.6];
    let subnets = vec![ActiveSubnetConfig {
        subnet_id: "sub_01".to_string(),
        expert_ids: vec![0, 1],
        loss_weight: 1.0,
    }];

    // 1. Rank split divergence MUST be rejected!
    assert!(
        tr.run_modular_step(&x, &y, &subnets, None, &DivergentMockComm)
            .is_err()
    );

    // 2. Overflow / Inf gradient produces ZERO partial commit across params, moments, active steps, router stats!
    let before_params = tr.params.clone();
    let before_moments = tr.optimizer.moments.clone();
    let before_active = tr.tracker.active_steps_map().clone();
    let before_hits = tr.router_hit_counts.clone();
    let scale_before = tr.scaler.scale;

    let ovf = tr
        .run_modular_step(&x, &y, &subnets, Some(f32::INFINITY), &SingleProcessComm)
        .unwrap();
    assert_eq!(ovf.amp_action, AmpStepAction::SkipDueToOverflow);
    assert_eq!(tr.params, before_params);
    assert_eq!(tr.optimizer.moments, before_moments);
    assert_eq!(tr.tracker.active_steps_map(), &before_active);
    assert_eq!(tr.router_hit_counts, before_hits);
    assert_eq!(tr.scaler.scale, scale_before * 0.5);

    // 3. Unhit parameter decay audit rejects mutated unhit parameter!
    let mut illegally_decayed = before_params.clone();
    illegally_decayed.get_mut(&ParamId(13)).unwrap()[0] *= 0.99;
    assert!(
        ModularSupernetTrainer::verify_unhit_params_immutable(
            &before_params,
            &illegally_decayed,
            &[ParamId(0), ParamId(1), ParamId(2), ParamId(10), ParamId(11)],
        )
        .is_err()
    );
}

#[test]
fn tv10_softmax_router_backward_matches_finite_diff_counterexample() {
    let topo = CheckpointTopology {
        dp_size: 1,
        tp_size: 1,
        cp_size: 1,
        rank: 0,
    };
    let mut tr = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        2,
        1,
        7,
        topo,
        "sha256:g-tv10",
        "sha256:p-tv10",
        "sha256:d-tv10",
    )
    .unwrap();
    // Exact TV-10 counterexample: experts output 1 and 3, initial router logits [0, 0], target 0.
    tr.params.insert(ParamId(0), vec![0.0_f32]);
    tr.params.insert(ParamId(1), vec![0.0_f32, 0.0_f32]);
    tr.params.insert(ParamId(2), vec![0.0_f32]);
    tr.params.insert(ParamId(10), vec![1.0_f32]);
    tr.params.insert(ParamId(11), vec![3.0_f32]);
    tr.lr = 0.02;
    tr.max_grad_norm = 100.0;

    let (x, y) = ([1.0_f32], [0.0_f32]);
    let subnets = vec![ActiveSubnetConfig {
        subnet_id: "full".to_string(),
        expert_ids: vec![0, 1],
        loss_weight: 1.0,
    }];
    assert!((tr.eval_subnet_output(&[0, 1], &x).unwrap()[0] - 2.0).abs() < 1e-6);

    let step_grads = tr.compute_step_gradients(&x, &y, &subnets, None).unwrap();
    assert!((step_grads.full_loss - 4.0).abs() < 1e-6);
    let grad_router = &step_grads.raw_grads[&ParamId(1)];

    let eps = 1e-3_f32;
    for (k, expected) in [(-2.0_f64), 2.0_f64].into_iter().enumerate() {
        let mut pp = tr.params.clone();
        pp.get_mut(&ParamId(1)).unwrap()[k] += eps;
        let lp = mse_f64(
            &eval_subnet_independent_state(&pp, &x, &[0, 1]).unwrap(),
            &y,
        );
        let mut pm = tr.params.clone();
        pm.get_mut(&ParamId(1)).unwrap()[k] -= eps;
        let lm = mse_f64(
            &eval_subnet_independent_state(&pm, &x, &[0, 1]).unwrap(),
            &y,
        );
        let fd = (lp - lm) / (2.0 * f64::from(eps));
        assert!((f64::from(grad_router[k]) - expected).abs() < 1e-5);
        assert!((f64::from(grad_router[k]) - fd).abs() < 1e-4);
    }

    // Adam step 1 MUST move router logits in OPPOSITE directions (increasing weight on expert 0)!
    let _ = tr
        .run_modular_step(&x, &y, &subnets, None, &SingleProcessComm)
        .unwrap();
    let logits = &tr.params[&ParamId(1)];
    assert!(
        logits[0] > 0.0 && logits[1] < 0.0,
        "expected opposite-sign router updates, got {logits:?}"
    );
    let m_router = &tr.optimizer.moments[&ParamId(1)].m;
    assert!(m_router[0] < 0.0 && m_router[1] > 0.0);
}

#[test]
fn tv10_softmax_router_shift_invariance_and_zero_sum() {
    let topo = CheckpointTopology {
        dp_size: 1,
        tp_size: 1,
        cp_size: 1,
        rank: 0,
    };
    let mut tr = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        5,
        4,
        19,
        topo,
        "sha256:g-shift",
        "sha256:p-shift",
        "sha256:d-shift",
    )
    .unwrap();
    tr.params
        .insert(ParamId(1), vec![1.25_f32, -0.75, 0.35, 2.40, -1.10]);
    let x = [0.7_f32, -0.5, 0.9, -0.3];
    let y = [0.2_f32, 0.6, -0.4, 0.8];
    let cases = [
        vec![ActiveSubnetConfig {
            subnet_id: "sub_134".to_string(),
            expert_ids: vec![1, 3, 4],
            loss_weight: 0.75,
        }],
        vec![ActiveSubnetConfig {
            subnet_id: "full".to_string(),
            expert_ids: vec![0, 1, 2, 3, 4],
            loss_weight: 1.0,
        }],
    ];
    for subnets in &cases {
        let active = &subnets[0].expert_ids;
        let base_probs = softmax_over_experts_f64(&tr.params[&ParamId(1)], active).unwrap();
        let base_out = tr.eval_subnet_output(active, &x).unwrap();
        let base_g = tr.compute_step_gradients(&x, &y, subnets, None).unwrap();
        let grad_r = &base_g.raw_grads[&ParamId(1)];

        let active_sum: f64 = active.iter().map(|&e| f64::from(grad_r[e])).sum();
        assert!(active_sum.abs() < 1e-6, "zero-sum violated: {active_sum}");
        for (e, &g_val) in grad_r.iter().enumerate() {
            if !active.contains(&e) {
                assert_eq!(g_val.to_bits(), 0.0_f32.to_bits());
            }
        }
        let teacher =
            eval_subnet_independent_state(&tr.params, &x, &(0..tr.num_experts).collect::<Vec<_>>())
                .unwrap();
        let ref_vec: &[f32] = if active.len() == tr.num_experts {
            &y
        } else {
            &teacher
        };
        let eps = 1e-3_f32;
        for &e in active {
            let mut pp = tr.params.clone();
            pp.get_mut(&ParamId(1)).unwrap()[e] += eps;
            let lp = subnets[0].loss_weight
                * mse_f64(
                    &eval_subnet_independent_state(&pp, &x, active).unwrap(),
                    ref_vec,
                );
            let mut pm = tr.params.clone();
            pm.get_mut(&ParamId(1)).unwrap()[e] -= eps;
            let lm = subnets[0].loss_weight
                * mse_f64(
                    &eval_subnet_independent_state(&pm, &x, active).unwrap(),
                    ref_vec,
                );
            assert!((f64::from(grad_r[e]) - (lp - lm) / (2.0 * f64::from(eps))).abs() < 1e-4);
        }
        for shift in [7.5_f32, -11.25_f32] {
            // 1. Shifting ONLY active logits leaves active subnet probabilities and forward output invariant.
            let mut active_shifted = tr.clone();
            for &e in active {
                active_shifted.params.get_mut(&ParamId(1)).unwrap()[e] += shift;
            }
            let act_probs =
                softmax_over_experts_f64(&active_shifted.params[&ParamId(1)], active).unwrap();
            let act_out = active_shifted.eval_subnet_output(active, &x).unwrap();
            for (a, b) in base_probs.iter().zip(&act_probs) {
                assert!((a - b).abs() < 1e-6);
            }
            for (a, b) in base_out.iter().zip(&act_out) {
                assert!((a - b).abs() < 1e-6);
            }

            // 2. Shifting ALL router logits leaves teacher, subnet probs, output, loss, and gradients invariant.
            let mut shifted = tr.clone();
            for e in 0..tr.num_experts {
                shifted.params.get_mut(&ParamId(1)).unwrap()[e] += shift;
            }
            let sh_probs = softmax_over_experts_f64(&shifted.params[&ParamId(1)], active).unwrap();
            let sh_out = shifted.eval_subnet_output(active, &x).unwrap();
            let sh_g = shifted
                .compute_step_gradients(&x, &y, subnets, None)
                .unwrap();
            for (a, b) in base_probs.iter().zip(&sh_probs) {
                assert!((a - b).abs() < 1e-6);
            }
            for (a, b) in base_out.iter().zip(&sh_out) {
                assert!((a - b).abs() < 1e-6);
            }
            assert!((base_g.full_loss - sh_g.full_loss).abs() < 1e-6);
            assert!((base_g.joint_subnet_kd_loss - sh_g.joint_subnet_kd_loss).abs() < 1e-6);
            for e in 0..tr.num_experts {
                assert!((grad_r[e] - sh_g.raw_grads[&ParamId(1)][e]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn tv09_export_reload_supernet_and_subnet_bit_exact_forward_parity() {
    let dir = std::env::temp_dir().join(format!("tv09_modular_reload_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let topo = CheckpointTopology {
        dp_size: 1,
        tp_size: 1,
        cp_size: 1,
        rank: 0,
    };
    let mut tr = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        4,
        6,
        42,
        topo,
        "sha256:g-tv09",
        "sha256:p-tv09",
        "sha256:d-tv09",
    )
    .unwrap();
    let x = [0.3_f32, -0.4, 0.5, -0.2, 0.8, -0.1];
    let y = [-0.2_f32, 0.5, 0.1, 0.4, -0.3, 0.6];
    let subnets = vec![
        ActiveSubnetConfig {
            subnet_id: "full".to_string(),
            expert_ids: vec![0, 1, 2, 3],
            loss_weight: 0.6,
        },
        ActiveSubnetConfig {
            subnet_id: "sub_02".to_string(),
            expert_ids: vec![0, 2],
            loss_weight: 0.4,
        },
    ];
    for _ in 0..5 {
        tr.run_modular_step(&x, &y, &subnets, None, &SingleProcessComm)
            .unwrap();
    }
    tr.set_stage(ModularStage::S3Extract).unwrap();

    let probe_x = [-0.6_f32, 0.25, 0.9, -0.75, 0.15, 0.45];
    let ref_full = tr.eval_subnet_output(&[0, 1, 2, 3], &probe_x).unwrap();
    let ref_sub = tr.eval_subnet_output(&[0, 2], &probe_x).unwrap();

    let full_path = dir.join("supernet_weights.tvmodw");
    let sub_path = dir.join("unseen_subnet_weights.tvmodw");
    let full_sha = tr
        .export_weights_snapshot()
        .save_to_path(&full_path)
        .unwrap();
    let sub_sha = tr
        .export_subnet_weights_snapshot(&[0, 2])
        .unwrap()
        .save_to_path(&sub_path)
        .unwrap();
    assert_ne!(full_sha, sub_sha);
    assert!(fs::metadata(&sub_path).unwrap().len() < fs::metadata(&full_path).unwrap().len());

    let reloaded_full = ModularSupernetTrainer::from_weights_snapshot(
        ModularWeightsSnapshot::load_from_path(&full_path).unwrap(),
    )
    .unwrap();
    let reloaded_sub = ModularSupernetTrainer::from_weights_snapshot(
        ModularWeightsSnapshot::load_from_path(&sub_path).unwrap(),
    )
    .unwrap();

    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&ref_full),
        bits(
            &reloaded_full
                .eval_subnet_output(&[0, 1, 2, 3], &probe_x)
                .unwrap()
        )
    );
    assert_eq!(
        bits(&ref_sub),
        bits(&reloaded_full.eval_subnet_output(&[0, 2], &probe_x).unwrap())
    );
    assert_eq!(
        bits(&ref_sub),
        bits(&reloaded_sub.eval_subnet_output(&[0, 2], &probe_x).unwrap())
    );
    assert!(reloaded_sub.eval_subnet_output(&[0, 1], &probe_x).is_err());

    let mut raw = fs::read(&sub_path).unwrap();
    raw[12] ^= 0x01;
    fs::write(&sub_path, &raw).unwrap();
    assert!(ModularWeightsSnapshot::load_from_path(&sub_path).is_err());
    let _ = fs::remove_dir_all(&dir);
}

struct TwoRankTestComm {
    rank: usize,
    enter: std::sync::Arc<std::sync::Barrier>,
    exit: std::sync::Arc<std::sync::Barrier>,
    f32s: std::sync::Arc<std::sync::Mutex<[Vec<f32>; 2]>>,
    f64s: std::sync::Arc<std::sync::Mutex<[Vec<f64>; 2]>>,
    u32s: std::sync::Arc<std::sync::Mutex<[u32; 2]>>,
}

impl TwoRankTestComm {
    fn pair() -> [Self; 2] {
        let (enter, exit) = (
            std::sync::Arc::new(std::sync::Barrier::new(2)),
            std::sync::Arc::new(std::sync::Barrier::new(2)),
        );
        let f32s = std::sync::Arc::new(std::sync::Mutex::new([Vec::new(), Vec::new()]));
        let f64s = std::sync::Arc::new(std::sync::Mutex::new([Vec::new(), Vec::new()]));
        let u32s = std::sync::Arc::new(std::sync::Mutex::new([0_u32; 2]));
        [
            Self {
                rank: 0,
                enter: std::sync::Arc::clone(&enter),
                exit: std::sync::Arc::clone(&exit),
                f32s: std::sync::Arc::clone(&f32s),
                f64s: std::sync::Arc::clone(&f64s),
                u32s: std::sync::Arc::clone(&u32s),
            },
            Self {
                rank: 1,
                enter,
                exit,
                f32s,
                f64s,
                u32s,
            },
        ]
    }
}

impl CollectiveCommunicator for TwoRankTestComm {
    fn rank(&self) -> usize {
        self.rank
    }
    fn world_size(&self) -> usize {
        2
    }
    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        self.f32s.lock().unwrap()[self.rank] = local.to_vec();
        self.enter.wait();
        let out = {
            let s = self.f32s.lock().unwrap();
            s[0].iter().zip(&s[1]).map(|(&a, &b)| a + b).collect()
        };
        self.exit.wait();
        Ok(out)
    }
    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        self.f64s.lock().unwrap()[self.rank] = local.to_vec();
        self.enter.wait();
        let out = {
            let s = self.f64s.lock().unwrap();
            s[0].iter().zip(&s[1]).map(|(&a, &b)| a + b).collect()
        };
        self.exit.wait();
        Ok(out)
    }
    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        self.u32s.lock().unwrap()[self.rank] = local;
        self.enter.wait();
        let out = {
            let s = self.u32s.lock().unwrap();
            s[0].min(s[1])
        };
        self.exit.wait();
        Ok(out)
    }
    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        self.f32s.lock().unwrap()[self.rank] = local.to_vec();
        self.enter.wait();
        let out = {
            let s = self.f32s.lock().unwrap();
            [s[0].as_slice(), s[1].as_slice()].concat()
        };
        self.exit.wait();
        Ok(out)
    }
    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        let sum = self.all_reduce_sum_f32(full)?;
        let half = sum.len() / 2;
        Ok(sum[self.rank * half..(self.rank + 1) * half].to_vec())
    }
}

#[test]
fn tv21_distributed_split_step_distinct_shards_matches_single_rank_batch() {
    let topo = CheckpointTopology {
        dp_size: 2,
        tp_size: 1,
        cp_size: 1,
        rank: 0,
    };
    let base_tr = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        4,
        4,
        101,
        topo,
        "sha256:g-tv21",
        "sha256:p-tv21",
        "sha256:d-tv21",
    )
    .unwrap();
    let subnets = vec![
        ActiveSubnetConfig {
            subnet_id: "full".to_string(),
            expert_ids: vec![0, 1, 2, 3],
            loss_weight: 0.5,
        },
        ActiveSubnetConfig {
            subnet_id: "sub_02".to_string(),
            expert_ids: vec![0, 2],
            loss_weight: 0.5,
        },
    ];
    let (x0, y0) = ([0.8_f32, -0.3, 0.5, 0.2], [0.2_f32, 0.6, -0.4, 0.1]);
    let (x1, y1) = ([-0.5_f32, 0.9, -0.7, 0.4], [0.7_f32, -0.2, 0.3, -0.6]);

    let mut ref_tr = base_tr.clone();
    for _ in 0..4 {
        let g = ref_tr
            .compute_batch_step_gradients(&[(&x0, &y0), (&x1, &y1)], &subnets, None)
            .unwrap();
        let red = ref_tr
            .reduce_step_gradients_with_comm(&g, &SingleProcessComm)
            .unwrap();
        ref_tr.apply_reduced_gradients(&red).unwrap();
    }
    let [c0, c1] = TwoRankTestComm::pair();
    let (r0_tr, r1_tr) = std::thread::scope(|scope| {
        let (mut t0, mut t1) = (base_tr.clone(), base_tr.clone());
        t1.topology.rank = 1;
        let (s0, s1) = (subnets.clone(), subnets.clone());
        let h0 = scope.spawn(move || {
            for _ in 0..4 {
                let g = t0.compute_step_gradients(&x0, &y0, &s0, None).unwrap();
                let red = t0.reduce_step_gradients_with_comm(&g, &c0).unwrap();
                t0.apply_reduced_gradients(&red).unwrap();
            }
            t0
        });
        let h1 = scope.spawn(move || {
            for _ in 0..4 {
                let g = t1.compute_step_gradients(&x1, &y1, &s1, None).unwrap();
                let red = t1.reduce_step_gradients_with_comm(&g, &c1).unwrap();
                t1.apply_reduced_gradients(&red).unwrap();
            }
            t1
        });
        (h0.join().unwrap(), h1.join().unwrap())
    });
    assert_eq!(r0_tr.params, r1_tr.params);
    assert_eq!(r0_tr.optimizer.moments, r1_tr.optimizer.moments);
    for (&pid, ref_vals) in &ref_tr.params {
        for (a, b) in ref_vals.iter().zip(&r0_tr.params[&pid]) {
            assert!(
                (a - b).abs() < 1e-5,
                "parity mismatch on {pid:?}: {a} vs {b}"
            );
        }
    }

    // External flat-buffer AllReduce hook (mirrors CUDA NCCL -> AdamW commit)
    let mut ext_tr = base_tr.clone();
    let g0 = ext_tr
        .compute_step_gradients(&x0, &y0, &subnets, None)
        .unwrap();
    let g1 = ext_tr
        .compute_step_gradients(&x1, &y1, &subnets, None)
        .unwrap();
    let d_global = g0.local_valid_denom + g1.local_valid_denom;
    let f0 = ext_tr
        .flatten_grads_for_allreduce(&g0, g0.local_valid_denom as f64 / d_global as f64, true)
        .unwrap();
    let f1 = ext_tr
        .flatten_grads_for_allreduce(&g1, g1.local_valid_denom as f64 / d_global as f64, true)
        .unwrap();
    let fsum: Vec<f32> = f0.iter().zip(&f1).map(|(&a, &b)| a + b).collect();
    let (reduced_grads, all_finite) = ext_tr.unflatten_reduced_grads(&fsum, 1.0).unwrap();
    let mut active_param_ids = g0.local_hit_params.clone();
    active_param_ids.extend(&g1.local_hit_params);
    let reduced = ReducedModularStepGradients {
        stage: ext_tr.stage,
        full_loss: 0.5 * (g0.full_loss + g1.full_loss),
        joint_subnet_kd_loss: 0.5 * (g0.joint_subnet_kd_loss + g1.joint_subnet_kd_loss),
        teacher_snapshot_digest: g0.teacher_snapshot_digest,
        d_global,
        global_all_finite: all_finite,
        frozen_step_scale: g0.frozen_step_scale,
        grads_are_amp_scaled: true,
        active_param_ids,
        reduced_grads,
        staged_router_hits: g0.staged_router_hits.clone(),
        staged_masks: g0.staged_masks.clone(),
    };
    assert_eq!(
        ext_tr.apply_reduced_gradients(&reduced).unwrap().amp_action,
        AmpStepAction::CommitOptimizerStep
    );
    let mut local_only = base_tr.clone();
    local_only
        .run_modular_step(&x0, &y0, &subnets, None, &SingleProcessComm)
        .unwrap();
    assert_ne!(ext_tr.params, local_only.params);

    let snap = ext_tr.params.clone();
    let mut zero_red = reduced.clone();
    zero_red.d_global = 0;
    assert_eq!(
        ext_tr
            .apply_reduced_gradients(&zero_red)
            .unwrap()
            .amp_action,
        AmpStepAction::ZeroDenominatorBypass
    );
    assert_eq!(ext_tr.params, snap);

    let scale_before = ext_tr.scaler.scale;
    let mut ovf_red = reduced;
    ovf_red.global_all_finite = false;
    assert_eq!(
        ext_tr.apply_reduced_gradients(&ovf_red).unwrap().amp_action,
        AmpStepAction::SkipDueToOverflow
    );
    assert_eq!(ext_tr.params, snap);
    assert_eq!(ext_tr.scaler.scale, scale_before * 0.5);
}

#[test]
fn tv02_router_hit_counts_u64_lossless_and_post_rename_fsync_status() {
    use tensvode_trainer_checkpoint::sharded::{
        POINTER_SWITCHED_DURABILITY_UNCONFIRMED_TAG, ShardedSaveCommitState, ShardedSaveFaultPoint,
        ShardedSaveOutcome, classify_sharded_save_error,
    };

    let dir = std::env::temp_dir().join(format!("tv02_modular_u64_hits_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let topo = CheckpointTopology {
        dp_size: 1,
        tp_size: 1,
        cp_size: 1,
        rank: 0,
    };
    let mut tr = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        4,
        4,
        77,
        topo,
        "sha256:g-tv02-u64",
        "sha256:p-tv02-u64",
        "sha256:d-tv02-u64",
    )
    .unwrap();

    // Exact boundary counts around 2^24 (16_777_216) and beyond f32 precision!
    let expected_counts = BTreeMap::from([
        (0_usize, 16_777_215_u64),
        (1_usize, 16_777_216_u64),
        (2_usize, 16_777_217_u64),
        (3_usize, 1_000_000_000_001_u64),
    ]);
    tr.router_hit_counts = expected_counts.clone();

    // 1. Durable gen 1 save + restore must preserve EVERY u64 count with ZERO precision loss.
    let gen1_outcome = tr.save_supernet_snapshot_detailed(&dir, 256).unwrap();
    assert_eq!(
        gen1_outcome.commit_state(),
        ShardedSaveCommitState::CommittedDurable
    );
    assert!(gen1_outcome.is_durably_committed());

    let mut restored = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        4,
        4,
        999,
        topo,
        "sha256:g-tv02-u64",
        "sha256:p-tv02-u64",
        "sha256:d-tv02-u64",
    )
    .unwrap();
    restored.restore_supernet_snapshot(&dir).unwrap();
    assert_eq!(
        restored.router_hit_counts, expected_counts,
        "u64 router hit counts must survive sharded save/restore with zero f32 rounding"
    );
    assert_eq!(restored.router_hit_counts.get(&2), Some(&16_777_217_u64));
    assert_eq!(
        restored.router_hit_counts.get(&3),
        Some(&1_000_000_000_001_u64)
    );

    // 2. Advance step & bump counts; pre-commit fault leaves gen 1 active and classifies as PreCommitPreviousActive.
    let x = [0.4_f32, -0.3, 0.5, -0.2];
    let y = [0.2_f32, 0.1, -0.4, 0.3];
    let subnets = vec![ActiveSubnetConfig {
        subnet_id: "full".to_string(),
        expert_ids: vec![0, 1, 2, 3],
        loss_weight: 1.0,
    }];
    tr.run_modular_step(&x, &y, &subnets, None, &SingleProcessComm)
        .unwrap();
    let gen2_counts = BTreeMap::from([
        (0_usize, 16_777_215_u64),
        (1_usize, 16_777_216_u64),
        (2_usize, 16_777_217_u64),
        (3_usize, 1_000_000_000_001_u64),
    ]);
    tr.router_hit_counts = gen2_counts.clone();

    let pre_err = tr
        .save_supernet_snapshot_with_fault(
            &dir,
            256,
            Some(&ShardedSaveFaultPoint::RenameManifestPointer),
        )
        .unwrap_err();
    assert_eq!(
        classify_sharded_save_error(&pre_err),
        ShardedSaveCommitState::PreCommitPreviousActive
    );
    assert!(
        !pre_err
            .to_string()
            .contains(POINTER_SWITCHED_DURABILITY_UNCONFIRMED_TAG)
    );
    restored.restore_supernet_snapshot(&dir).unwrap();
    assert_eq!(restored.global_step, 0);

    // 3. Post-rename parent dir fsync fault surfaces explicit PointerSwitchedDurabilityUnconfirmed
    //    while gen 2 (step 1 + exact u64 counts) is ALREADY active!
    let post_outcome = tr
        .save_supernet_snapshot_with_fault(
            &dir,
            256,
            Some(&ShardedSaveFaultPoint::AFTER_POINTER_RENAME_PARENT_DIR_FSYNC),
        )
        .unwrap();
    assert_eq!(
        post_outcome.commit_state(),
        ShardedSaveCommitState::PointerSwitchedDurabilityUnconfirmed
    );
    assert_eq!(
        post_outcome.commit_state().status_str(),
        "pointer_switched_durability_unconfirmed"
    );
    assert!(!post_outcome.is_durably_committed());
    match post_outcome {
        ShardedSaveOutcome::PointerSwitchedDurabilityUnconfirmed {
            manifest,
            generation,
            ..
        } => {
            assert_eq!(generation, 2);
            assert_eq!(manifest.global_step, 1);
        }
        ShardedSaveOutcome::CommittedDurable(_) => {
            panic!("expected PointerSwitchedDurabilityUnconfirmed after parent dir fsync fault")
        }
    }
    restored.restore_supernet_snapshot(&dir).unwrap();
    assert_eq!(restored.global_step, 1);
    assert_eq!(restored.router_hit_counts, gen2_counts);

    let _ = fs::remove_dir_all(&dir);
}
