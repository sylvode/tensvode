use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

static NONCE: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let n = NONCE.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("tv_nemotron_h_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).expect("mkdir");
    d
}

fn make_synthetic_layer(n_group: usize, topk_group: usize) -> NemotronHLatentMoeLayer {
    let h = 8;
    let l = 4;
    let i = 6;
    let sh_i = 5;
    let e = 8;
    let k = 2;
    let group_size = e / n_group;

    let mut router_weight = Vec::with_capacity(e * h);
    for exp in 0..e {
        for col in 0..h {
            router_weight.push((((exp * 11 + col * 7) % 19) as f32 - 9.0) * 0.12);
        }
    }
    // Deliberately pick correction biases strong enough to flip selection order vs raw sigmoid.
    let e_score_correction_bias = vec![0.02, 0.85, -0.40, 0.10, 0.90, -0.25, 0.45, -0.15];
    let fc1_latent_proj: Vec<f32> = (0..l * h)
        .map(|idx| (((idx * 5) % 13) as f32 - 6.0) * 0.08)
        .collect();
    let fc2_latent_proj: Vec<f32> = (0..h * l)
        .map(|idx| (((idx * 7) % 13) as f32 - 6.0) * 0.08)
        .collect();
    let mut experts = Vec::with_capacity(e);
    for exp in 0..e {
        let up_proj: Vec<f32> = (0..i * l)
            .map(|idx| (((idx * 3 + exp * 17) % 17) as f32 - 7.0) * 0.11)
            .collect();
        let down_proj: Vec<f32> = (0..l * i)
            .map(|idx| (((idx * 5 + exp * 13) % 17) as f32 - 8.0) * 0.09)
            .collect();
        experts.push(NemotronHLatentExpert { up_proj, down_proj });
    }
    let shared_up_proj: Vec<f32> = (0..sh_i * h)
        .map(|idx| (((idx * 9) % 15) as f32 - 6.0) * 0.1)
        .collect();
    let shared_down_proj: Vec<f32> = (0..h * sh_i)
        .map(|idx| (((idx * 11) % 15) as f32 - 7.0) * 0.08)
        .collect();

    NemotronHLatentMoeLayer {
        hidden_size: h,
        latent_size: l,
        expert_intermediate_size: i,
        shared_intermediate_size: sh_i,
        top_k: k,
        n_group,
        topk_group,
        routed_scaling_factor: 5.0,
        source_expert_ids: (0..e).collect(),
        expert_group_ids: (0..e).map(|idx| idx / group_size).collect(),
        router_weight,
        e_score_correction_bias,
        fc1_latent_proj,
        fc2_latent_proj,
        experts,
        shared_up_proj,
        shared_down_proj,
    }
}

/// Independent FP64 mathematical reference for Nemotron-H Latent MoE forward pass.
fn fp64_reference_forward(
    layer: &NemotronHLatentMoeLayer,
    x: &[f32],
) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let h = layer.hidden_size;
    let l = layer.latent_size;
    let i_dim = layer.expert_intermediate_size;
    let sh_i = layer.shared_intermediate_size;
    let e = layer.experts.len();

    let mut raw_probs = Vec::with_capacity(e);
    let mut sel_scores = Vec::with_capacity(e);
    for exp in 0..e {
        let mut dot = 0.0_f64;
        for c in 0..h {
            dot += f64::from(layer.router_weight[exp * h + c]) * f64::from(x[c]);
        }
        let sig = 1.0_f64 / (1.0_f64 + (-dot).exp());
        raw_probs.push(sig);
        sel_scores.push(sig + f64::from(layer.e_score_correction_bias[exp]));
    }

    let mut idxs: Vec<usize> = (0..e).collect();
    idxs.sort_by(|&a, &b| {
        sel_scores[b]
            .total_cmp(&sel_scores[a])
            .then_with(|| layer.source_expert_ids[a].cmp(&layer.source_expert_ids[b]))
    });
    idxs.truncate(layer.top_k);

    let sum_u: f64 = idxs.iter().map(|&idx| raw_probs[idx]).sum();
    let weights: Vec<f64> = idxs
        .iter()
        .map(|&idx| (raw_probs[idx] / sum_u) * f64::from(layer.routed_scaling_factor))
        .collect();

    // fc1_latent_proj: H -> L
    let mut z = vec![0.0_f64; l];
    for r in 0..l {
        for c in 0..h {
            z[r] += f64::from(layer.fc1_latent_proj[r * h + c]) * f64::from(x[c]);
        }
    }
    // Experts in latent space L -> I -> L with ungated ReLU^2
    let mut lat_acc = vec![0.0_f64; l];
    for (&idx, &w) in idxs.iter().zip(weights.iter()) {
        let exp = &layer.experts[idx];
        let mut up = vec![0.0_f64; i_dim];
        for r in 0..i_dim {
            for c in 0..l {
                up[r] += f64::from(exp.up_proj[r * l + c]) * z[c];
            }
            let rv = up[r].max(0.0_f64);
            up[r] = rv * rv;
        }
        for r in 0..l {
            let mut acc = 0.0_f64;
            for c in 0..i_dim {
                acc += f64::from(exp.down_proj[r * i_dim + c]) * up[c];
            }
            lat_acc[r] += w * acc;
        }
    }
    // fc2_latent_proj: L -> H
    let mut out = vec![0.0_f64; h];
    for r in 0..h {
        for c in 0..l {
            out[r] += f64::from(layer.fc2_latent_proj[r * l + c]) * lat_acc[c];
        }
    }
    // Shared branch on full H -> shared_I -> H
    let mut sh_up = vec![0.0_f64; sh_i];
    for r in 0..sh_i {
        for c in 0..h {
            sh_up[r] += f64::from(layer.shared_up_proj[r * h + c]) * f64::from(x[c]);
        }
        let rv = sh_up[r].max(0.0_f64);
        sh_up[r] = rv * rv;
    }
    for r in 0..h {
        for c in 0..sh_i {
            out[r] += f64::from(layer.shared_down_proj[r * sh_i + c]) * sh_up[c];
        }
    }

    let source_ids = idxs
        .iter()
        .map(|&idx| layer.source_expert_ids[idx])
        .collect();
    (source_ids, weights, out)
}

#[test]
fn t_a2_09_pos() {
    // 1. Nested llm_config faithful parsing: H=4096, vocab=131072, n_group=1 DISTINCT from Mamba2 n_groups=8.
    let comet_json = r#"{
        "model_type": "nemotron_vl",
        "vision_config": { "hidden_size": 1152, "num_hidden_layers": 27 },
        "llm_config": {
            "model_type": "nemotron_h",
            "hidden_size": 4096,
            "vocab_size": 131072,
            "num_hidden_layers": 52,
            "max_position_embeddings": 1048576,
            "moe_latent_size": 1024,
            "moe_intermediate_size": 2688,
            "moe_shared_expert_intermediate_size": 5376,
            "n_routed_experts": 512,
            "num_experts_per_tok": 22,
            "n_group": 1,
            "topk_group": 1,
            "n_groups": 8,
            "routed_scaling_factor": 5.0,
            "hybrid_override_pattern": "MEMEM*EMEM",
            "mtp_num_hidden_layers": 1
        }
    }"#;
    let cfg = NemotronHConfig::from_json_str(comet_json).expect("parse nested llm_config");
    assert_eq!(cfg.hidden_size, 4096);
    assert_eq!(cfg.vocab_size, 131_072);
    assert_eq!(cfg.moe_latent_size, 1024);
    assert_eq!(cfg.moe_intermediate_size, 2688);
    assert_eq!(cfg.moe_shared_expert_intermediate_size, 5376);
    assert_eq!(cfg.n_routed_experts, 512);
    assert_eq!(cfg.num_experts_per_tok, 22);
    assert_eq!(cfg.n_group, 1, "MoE routing n_group must remain 1");
    assert_eq!(
        cfg.mamba_n_groups,
        Some(8),
        "Mamba2 n_groups must remain distinct as 8"
    );
    assert!((cfg.routed_scaling_factor - 5.0).abs() < 1e-6);
    assert_eq!(cfg.hybrid_override_pattern, "MEMEM*EMEM");
    assert_eq!(cfg.mtp_layers, 1);
    assert_eq!(cfg.declared_context_len, Some(1_048_576));
    assert_eq!(cfg.runtime_context_budget, 1_048_576);
    assert!(cfg.has_vision_config);
    assert!(cfg.has_mamba_layers);

    // 2. Small-tensor Latent MoE forward matches independent FP64 reference (routing IDs,
    //    unbiased x5 weights summing to 5.0, and ReLU^2 outputs).
    let layer = make_synthetic_layer(1, 1);
    let x = [0.4, -0.7, 1.1, 0.2, -0.5, 0.9, -0.3, 0.6];
    let out = layer
        .forward_with_mask(&x, NemotronHLayerOpKind::LatentMoeRelu2, None)
        .expect("latent moe forward");
    let (ref_ids, ref_w, ref_out) = fp64_reference_forward(&layer, &x);
    assert_eq!(out.selected_source_ids, ref_ids);
    let w_sum: f32 = out.selected_weights.iter().sum();
    assert!(
        (w_sum - 5.0).abs() < 1e-5,
        "unbiased normalized weights multiplied by scaling factor 5.0 must sum to 5.0"
    );
    for (&w, &rw) in out.selected_weights.iter().zip(ref_w.iter()) {
        assert!((f64::from(w) - rw).abs() < 1e-5);
    }
    for (&o, &ro) in out.output.iter().zip(ref_out.iter()) {
        assert!((f64::from(o) - ro).abs() < 1e-5);
    }

    // 3. Pre-selection masked parent matches physically extracted subset child identically
    //    for BOTH n_group == 1 and n_group == 2 (group routing).
    let retain = [0, 2, 5, 7];
    let masked = layer
        .forward_with_mask(&x, NemotronHLayerOpKind::LatentMoeRelu2, Some(&retain))
        .expect("masked parent n_group=1");
    let child = layer
        .extract_physical_subset(&retain)
        .expect("physical subset n_group=1");
    let child_out = child
        .forward_with_mask(&x, NemotronHLayerOpKind::LatentMoeRelu2, None)
        .expect("physical child n_group=1");
    assert_eq!(masked, child_out);

    let grouped_layer = make_synthetic_layer(2, 1);
    let masked_g = grouped_layer
        .forward_with_mask(&x, NemotronHLayerOpKind::LatentMoeRelu2, Some(&retain))
        .expect("masked parent n_group=2");
    let child_g = grouped_layer
        .extract_physical_subset(&retain)
        .expect("physical subset n_group=2");
    let child_g_out = child_g
        .forward_with_mask(&x, NemotronHLayerOpKind::LatentMoeRelu2, None)
        .expect("physical child n_group=2");
    assert_eq!(masked_g, child_g_out);
}

#[test]
fn t_a2_09_neg() {
    // 1. Generic SwiGLU substitution on Nemotron-H MUST be strictly rejected.
    let layer = make_synthetic_layer(1, 1);
    let x = [0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7, -0.8];
    assert!(validate_nemotron_h_layer_op(NemotronHLayerOpKind::GenericSwiGlu).is_err());
    assert!(validate_nemotron_h_layer_op(NemotronHLayerOpKind::GenericMoeSwiGlu).is_err());
    assert!(
        layer
            .forward_with_mask(&x, NemotronHLayerOpKind::GenericSwiGlu, None)
            .is_err()
    );
    assert!(
        layer
            .forward_with_mask(&x, NemotronHLayerOpKind::GenericMoeSwiGlu, None)
            .is_err()
    );

    // 2. Metadata-only Comet / Nemotron-H config directory MUST return MetadataOnly and be refused for execution.
    let dir = temp_dir("metadata_only");
    let comet_cfg = r#"{
        "model_type": "nemotron_vl",
        "vision_config": { "hidden_size": 1152 },
        "llm_config": {
            "model_type": "nemotron_h",
            "hidden_size": 4096,
            "vocab_size": 131072,
            "num_hidden_layers": 52,
            "moe_latent_size": 1024,
            "moe_intermediate_size": 2688,
            "moe_shared_expert_intermediate_size": 5376,
            "n_routed_experts": 512,
            "num_experts_per_tok": 22,
            "n_group": 1,
            "topk_group": 1,
            "n_groups": 8,
            "routed_scaling_factor": 5.0,
            "hybrid_override_pattern": "MEMEM*EMEM",
            "mtp_num_hidden_layers": 1
        }
    }"#;
    fs::write(dir.join("config.json"), comet_cfg).expect("write config.json");

    let report = inspect_nemotron_h_artifact(&dir).expect("inspect metadata-only comet");
    assert_eq!(report.readiness, ArtifactReadiness::MetadataOnly);
    assert!(report.require_executable().is_err());
    assert!(
        report
            .unsupported_components
            .iter()
            .any(|c| c.starts_with("mamba2:"))
    );
    assert!(
        report
            .unsupported_components
            .iter()
            .any(|c| c.starts_with("vision:"))
    );
    assert!(
        report
            .unsupported_components
            .iter()
            .any(|c| c.starts_with("mtp:"))
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tv17_nemotron_h_validates_n_group_zero_and_divisibility() {
    let base_cfg = |n_group: usize, topk_group: usize| {
        format!(
            r#"{{"model_type":"nemotron_h","hidden_size":64,"vocab_size":128,"num_hidden_layers":2,"moe_latent_size":16,"moe_intermediate_size":32,"moe_shared_expert_intermediate_size":32,"n_routed_experts":8,"num_experts_per_tok":2,"n_group":{n_group},"topk_group":{topk_group}}}"#
        )
    };
    assert!(NemotronHConfig::from_json_str(&base_cfg(2, 1)).is_ok());
    assert!(NemotronHConfig::from_json_str(&base_cfg(0, 1)).is_err());
    assert!(NemotronHConfig::from_json_str(&base_cfg(2, 0)).is_err());
    assert!(NemotronHConfig::from_json_str(&base_cfg(3, 1)).is_err());
    assert!(NemotronHConfig::from_json_str(&base_cfg(2, 3)).is_err());
}
