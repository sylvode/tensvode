//! Qwen4 Expert Pool identity binding & CUDA/Resident upload preflight parity (`A3.07`).
//!
//! - Binds expert pool cache keys to `(weight_content_digest, surgery_map_digest,
//!   snapshot_generation, isolation_domain)` via SHA-256 so same-shape swapped weights
//!   always force a clean cold miss.
//! - Enforces full CUDA <-> Metal resident MoE preflight parity (`E <= 512`, `k <= 32`,
//!   `k <= E`, `shared_gate_inp.len() == hidden_dim`, cross-layer uniform `(E, expert_ffn,
//!   shared_ffn)`), strictly rejecting non-uniform layers instead of overwriting `moe_dims`.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::Sha256Stream;

use crate::qwen4_gguf::Qwen4LayerWeights;

/// Full cryptographic cache identity for `ExpertPool` (`A3.07`).
///
/// Any change to weights, surgery map, snapshot generation, or isolation domain
/// deterministically produces a distinct non-zero 64-bit fingerprint.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertPoolIdentity {
    pub weight_content_digest: String,
    pub surgery_map_digest: String,
    pub snapshot_generation: u64,
    pub isolation_domain: String,
}

impl ExpertPoolIdentity {
    #[must_use]
    pub fn new(
        weight_content_digest: impl Into<String>,
        surgery_map_digest: impl Into<String>,
        snapshot_generation: u64,
        isolation_domain: impl Into<String>,
    ) -> Self {
        Self {
            weight_content_digest: weight_content_digest.into(),
            surgery_map_digest: surgery_map_digest.into(),
            snapshot_generation,
            isolation_domain: isolation_domain.into(),
        }
    }

    /// Derives a collision-resistant non-zero 64-bit fingerprint via length-delimited SHA-256.
    #[must_use]
    pub fn derive_fingerprint_u64(&self) -> u64 {
        let mut hasher = Sha256Stream::new();
        hasher.update(b"tv-expert-pool-identity/v1\0");
        hasher.update(&(self.weight_content_digest.len() as u64).to_le_bytes());
        hasher.update(self.weight_content_digest.as_bytes());
        hasher.update(&(self.surgery_map_digest.len() as u64).to_le_bytes());
        hasher.update(self.surgery_map_digest.as_bytes());
        hasher.update(&self.snapshot_generation.to_le_bytes());
        hasher.update(&(self.isolation_domain.len() as u64).to_le_bytes());
        hasher.update(self.isolation_domain.as_bytes());
        let digest = hasher.finalize();
        let raw = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        raw.max(1)
    }
}

/// Verified uniform MoE geometry shared across every layer for resident GPU (CUDA/Metal) upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4MoeUniformSpec {
    pub num_experts: usize,
    pub expert_ffn_dim: usize,
    pub shared_ffn_dim: usize,
    pub top_k: usize,
}

/// Platform-independent per-layer MoE shape descriptor checked identically by CUDA and Metal
/// resident upload preflight (`A3.07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerMoeUploadDescriptor {
    pub layer_idx: usize,
    pub router_in_dim: usize,
    pub router_out_dim: usize,
    /// `(num_experts, out_dim, in_dim)`
    pub gate_exps_dims: (usize, usize, usize),
    /// `(num_experts, out_dim, in_dim)`
    pub up_exps_dims: (usize, usize, usize),
    /// `(num_experts, out_dim, in_dim)`
    pub down_exps_dims: (usize, usize, usize),
    /// `(out_dim, in_dim)`
    pub shared_gate_dims: (usize, usize),
    /// `(out_dim, in_dim)`
    pub shared_up_dims: (usize, usize),
    /// `(out_dim, in_dim)`
    pub shared_down_dims: (usize, usize),
    pub shared_gate_inp_len: Option<usize>,
}

/// Authoritative CUDA / Resident GPU MoE upload preflight validator (`A3.07`).
///
/// Enforces full parity between `qwen4_cuda_wire.rs` and `qwen4_resident_upload.rs`:
/// - `1 <= E <= 512`, `1 <= k <= 32`, `k <= E`
/// - `router.in_dim == hidden_dim`
/// - `shared_gate_inp` present AND `len == hidden_dim`
/// - Exact 3D routed slab and 2D shared expert matrix shapes
/// - Strict cross-layer UNIFORM `(E, expert_ffn_dim, shared_ffn_dim)` (never silently overwrites!).
pub fn validate_qwen4_cuda_moe_preflight(
    descriptors: &[LayerMoeUploadDescriptor],
    hidden_dim: usize,
    top_k: usize,
) -> CoreResult<Qwen4MoeUniformSpec> {
    if descriptors.is_empty() || hidden_dim == 0 {
        return Err(CoreError::InvalidLayout(
            "CUDA/resident MoE preflight requires non-empty layers and hidden_dim > 0",
        ));
    }
    if top_k == 0 || top_k > 32 {
        return Err(CoreError::InvalidLayout(
            "CUDA/resident MoE preflight requires 1 <= top_k <= 32",
        ));
    }

    let mut uniform: Option<(usize, usize, usize)> = None;
    for desc in descriptors {
        let num_experts = desc.router_out_dim;
        if num_experts == 0 || num_experts > 512 {
            return Err(CoreError::InvalidLayout(
                "CUDA/resident MoE preflight requires 1 <= expert_count <= 512",
            ));
        }
        if top_k > num_experts {
            return Err(CoreError::InvalidLayout(
                "CUDA/resident MoE preflight requires top_k <= expert_count",
            ));
        }
        if desc.router_in_dim != hidden_dim {
            return Err(CoreError::InvalidLayout(
                "CUDA/resident MoE preflight router input dim mismatch with hidden_dim",
            ));
        }
        if desc.shared_gate_inp_len != Some(hidden_dim) {
            return Err(CoreError::InvalidLayout(
                "CUDA/resident MoE preflight requires shared_gate_inp length == hidden_dim",
            ));
        }

        let expert_ffn_dim = desc.gate_exps_dims.1;
        let shared_ffn_dim = desc.shared_gate_dims.0;
        if expert_ffn_dim == 0 || shared_ffn_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "CUDA/resident MoE preflight expert_ffn_dim and shared_ffn_dim must be > 0",
            ));
        }

        if desc.gate_exps_dims != (num_experts, expert_ffn_dim, hidden_dim)
            || desc.up_exps_dims != (num_experts, expert_ffn_dim, hidden_dim)
            || desc.down_exps_dims != (num_experts, hidden_dim, expert_ffn_dim)
            || desc.shared_gate_dims != (shared_ffn_dim, hidden_dim)
            || desc.shared_up_dims != (shared_ffn_dim, hidden_dim)
            || desc.shared_down_dims != (hidden_dim, shared_ffn_dim)
        {
            return Err(CoreError::InvalidLayout(
                "CUDA/resident MoE preflight routed/shared tensor dimensions mismatch",
            ));
        }

        let cur = (num_experts, expert_ffn_dim, shared_ffn_dim);
        if let Some(prev) = uniform {
            if prev != cur {
                return Err(CoreError::InvalidLayout(
                    "CUDA/resident MoE preflight rejects non-uniform cross-layer (E, expert_ffn, shared_ffn)",
                ));
            }
        } else {
            uniform = Some(cur);
        }
    }

    let (num_experts, expert_ffn_dim, shared_ffn_dim) = uniform.ok_or(CoreError::InvalidLayout(
        "CUDA/resident MoE preflight missing layer descriptors",
    ))?;
    Ok(Qwen4MoeUniformSpec {
        num_experts,
        expert_ffn_dim,
        shared_ffn_dim,
        top_k,
    })
}

/// Validates live `Qwen4LayerWeights` directly for both `qwen4_cuda_wire` and `qwen4_resident_upload`.
#[allow(dead_code)]
pub(crate) fn validate_qwen4_layer_weights_moe_uniformity(
    layers: &[Qwen4LayerWeights],
    hidden_dim: usize,
    top_k: usize,
) -> CoreResult<Qwen4MoeUniformSpec> {
    let mut descs = Vec::with_capacity(layers.len());
    for (idx, layer) in layers.iter().enumerate() {
        if layer.dense_ffn.is_some() {
            return Err(CoreError::InvalidLayout(
                "CUDA/resident MoE preflight rejects dense FFN layers",
            ));
        }
        let desc = layer
            .moe
            .upload_descriptor(idx)
            .ok_or(CoreError::InvalidLayout(
                "CUDA/resident MoE preflight requires resident slabs and shared expert matrices",
            ))?;
        descs.push(desc);
    }
    validate_qwen4_cuda_moe_preflight(&descs, hidden_dim, top_k)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use tensvode_loader_gguf::moe_rewrite::{
        SyntheticQwen4Config, build_synthetic_sharded_qwen4_gguf,
    };
    use tensvode_loader_gguf::{GGML_TYPE_F32, GgufV3Writer, ShardedGgufReader};

    use super::*;
    use crate::qwen4_expert_pool::{
        ExpertKey, ExpertPool, ExpertStreamingMetrics, ExpertTriplePayload,
    };
    use crate::qwen4_gguf::{Qwen4ExpGgufEngine, Qwen4MemoryMode};

    static NONCE: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = NONCE.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!(
            "tv_qwen4_pool_parity_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).expect("mkdir");
        d
    }

    fn payload_of(tag: u8, n: usize) -> ExpertTriplePayload {
        ExpertTriplePayload {
            gate: vec![tag; n],
            up: vec![tag.wrapping_add(1); n],
            down: vec![tag.wrapping_add(2); n],
            ..ExpertTriplePayload::default()
        }
    }

    fn valid_layer_desc(
        layer_idx: usize,
        e: usize,
        eff: usize,
        sff: usize,
        h: usize,
    ) -> LayerMoeUploadDescriptor {
        LayerMoeUploadDescriptor {
            layer_idx,
            router_in_dim: h,
            router_out_dim: e,
            gate_exps_dims: (e, eff, h),
            up_exps_dims: (e, eff, h),
            down_exps_dims: (e, h, eff),
            shared_gate_dims: (sff, h),
            shared_up_dims: (sff, h),
            shared_down_dims: (h, sff),
            shared_gate_inp_len: Some(h),
        }
    }

    #[test]
    fn t_a3_07_pos() {
        // 1. Same-shape models with different weight bytes MUST produce distinct fingerprints
        //    and force a clean cold miss in ExpertPool!
        let dir = temp_dir("a3_07_pos");
        let dir_a = dir.join("model_a");
        let dir_b = dir.join("model_b");
        let cfg = SyntheticQwen4Config {
            main_layers: 2,
            nextn_predict_layers: 0,
            hidden_dim: 32,
            expert_ffn_dim: 16,
            shared_ffn_dim: 16,
            expert_count: 4,
            expert_used_count: 2,
            vocab_size: 8,
            shard_count: 1,
            expert_ggml_type: GGML_TYPE_F32,
        };
        let shards_a = build_synthetic_sharded_qwen4_gguf(&dir_a, &cfg).expect("build model A");

        // Clone model A into model B with IDENTICAL shapes/metadata/counts, modifying only weight bytes!
        fs::create_dir_all(&dir_b).expect("mkdir B");
        let reader_a = ShardedGgufReader::open(&shards_a[0]).expect("open A");
        let mut writer_b = GgufV3Writer::new();
        for (k, v) in reader_a.metadata() {
            writer_b.add_metadata(k.clone(), v.clone());
        }
        let names: Vec<String> = reader_a.tensor_names().map(ToOwned::to_owned).collect();
        for name in names {
            let loc = reader_a.tensor_info(&name).expect("loc");
            let mut raw = reader_a
                .read_tensor_subrange(&name, 0, loc.byte_len)
                .expect("read");
            if name == "blk.0.ffn_gate_inp.weight" && !raw.is_empty() {
                raw[0] ^= 0x5A; // Same shape, swapped weight byte!
            }
            writer_b
                .add_raw_tensor(name, loc.dims.clone(), loc.ggml_type, raw)
                .expect("add tensor");
        }
        let file_b = dir_b.join("model.gguf");
        fs::write(&file_b, writer_b.serialize().expect("serialize B")).expect("write B");

        let eng_a =
            Qwen4ExpGgufEngine::open_with_mode_strict(&shards_a[0], Qwen4MemoryMode::FullResident)
                .expect("open A");
        let eng_b =
            Qwen4ExpGgufEngine::open_with_mode_strict(&file_b, Qwen4MemoryMode::FullResident)
                .expect("open B");
        assert_ne!(
            eng_a.model_fingerprint(),
            eng_b.model_fingerprint(),
            "same-shape swapped weights MUST produce distinct fingerprints"
        );

        // Identity changes along ANY axis (weight_digest, surgery_map, snapshot_gen, isolation_domain) diverge.
        let id_gen1 = ExpertPoolIdentity::new("digest_a", "map_v1", 1, "tenant_a");
        let id_swap_w = ExpertPoolIdentity::new("digest_b", "map_v1", 1, "tenant_a");
        let id_swap_map = ExpertPoolIdentity::new("digest_a", "map_v2", 1, "tenant_a");
        let id_swap_dom = ExpertPoolIdentity::new("digest_a", "map_v1", 1, "tenant_b");
        let id_gen2 = ExpertPoolIdentity::new("digest_b", "map_v2", 2, "tenant_a");
        let fp1 = id_gen1.derive_fingerprint_u64();
        assert_ne!(fp1, id_swap_w.derive_fingerprint_u64());
        assert_ne!(fp1, id_swap_map.derive_fingerprint_u64());
        assert_ne!(fp1, id_swap_dom.derive_fingerprint_u64());
        assert_ne!(fp1, id_gen2.derive_fingerprint_u64());

        // 2. Old in-flight request holds old generation lease cleanly across snapshot rotation,
        //    while new generation cold-misses and loads alongside it!
        let mut pool = ExpertPool::new_with_identity(id_gen1, 4, 4096).expect("pool gen1");
        let mut metrics = ExpertStreamingMetrics::default();
        let k_old = ExpertKey {
            model_fingerprint: fp1,
            layer_idx: 0,
            expert_id: 2,
        };
        let t_old = pool
            .begin_load(k_old, 96, false, &mut metrics)
            .expect("begin_load gen1");
        let lease_old = pool
            .publish_complete(t_old, payload_of(0x11, 32), true, &mut metrics)
            .expect("publish gen1")
            .expect("lease gen1");

        // Rotate pool to generation 2 with swapped weights.
        let fp2 = pool
            .rotate_snapshot_identity(id_gen2)
            .expect("rotate to gen2");
        assert_eq!(pool.snapshot_generation(), 2);

        // New generation lookup for (layer=0, expert=2) MUST cold-miss!
        let k_new = ExpertKey {
            model_fingerprint: fp2,
            layer_idx: 0,
            expert_id: 2,
        };
        assert!(pool.try_acquire_ready(k_new, &mut metrics).is_none());

        // Load new generation expert alongside old in-flight lease.
        let t_new = pool
            .begin_load(k_new, 96, false, &mut metrics)
            .expect("begin_load gen2");
        let lease_new = pool
            .publish_complete(t_new, payload_of(0x99, 32), true, &mut metrics)
            .expect("publish gen2")
            .expect("lease gen2");

        // Retire generation 1 while old request is STILL in flight: old request MUST keep its payload!
        let evicted = pool
            .retire_generation(1, &mut metrics)
            .expect("retire gen1");
        assert_eq!(
            evicted, 0,
            "pinned old-generation slot must not be evicted while in flight"
        );
        assert_eq!(
            pool.get_payload(lease_old)
                .expect("old payload still intact")
                .gate[0],
            0x11
        );
        assert_eq!(
            pool.get_payload(lease_new)
                .expect("new payload intact")
                .gate[0],
            0x99
        );

        // Release both leases cleanly -> zero active leases!
        pool.release_lease(lease_old);
        pool.release_lease(lease_new);
        assert_eq!(pool.total_active_leases(), 0);

        // Valid uniform CUDA/resident MoE preflight passes.
        let descs = vec![
            valid_layer_desc(0, 64, 128, 128, 256),
            valid_layer_desc(1, 64, 128, 128, 256),
        ];
        let spec = validate_qwen4_cuda_moe_preflight(&descs, 256, 8).expect("uniform preflight");
        assert_eq!(spec.num_experts, 64);
        assert_eq!(spec.expert_ffn_dim, 128);
        assert_eq!(spec.shared_ffn_dim, 128);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn t_a3_07_neg() {
        // 1. Partial multi-slot pin failure MUST leak 0 slots and 0 in-flight bytes!
        let id1 = ExpertPoolIdentity::new("w1", "m1", 1, "dom1");
        let fp1 = id1.derive_fingerprint_u64();
        let mut pool = ExpertPool::new_with_identity(id1, 2, 1024).expect("2-slot pool");
        let mut metrics = ExpertStreamingMetrics::default();

        // Populate 1 ready slot, leave slot 1 free.
        let k0 = ExpertKey {
            model_fingerprint: fp1,
            layer_idx: 0,
            expert_id: 0,
        };
        let k1 = ExpertKey {
            model_fingerprint: fp1,
            layer_idx: 0,
            expert_id: 1,
        };
        let k2 = ExpertKey {
            model_fingerprint: fp1,
            layer_idx: 0,
            expert_id: 2,
        };
        let t0 = pool.begin_load(k0, 96, false, &mut metrics).expect("t0");
        pool.publish_complete(t0, payload_of(0x21, 32), false, &mut metrics)
            .expect("publish k0");

        // Atomic ready-batch acquire [k0 (present), k1 (missing)] MUST fail & leak 0 leases!
        assert!(
            pool.acquire_ready_batch_atomic(&[k0, k1], &mut metrics)
                .is_err()
        );
        assert_eq!(pool.total_active_leases(), 0);

        // Atomic load-batch for 3 slots in a 2-slot pool MUST fail on the 3rd slot and roll back slots 0 & 1 -> 0 in-flight bytes!
        assert!(
            pool.begin_load_batch_atomic(
                &[
                    (k1, 96),
                    (k2, 96),
                    (
                        ExpertKey {
                            model_fingerprint: fp1,
                            layer_idx: 1,
                            expert_id: 3
                        },
                        96
                    )
                ],
                false,
                &mut metrics
            )
            .is_err()
        );
        assert_eq!(pool.in_flight_bytes(), 0);
        assert_eq!(pool.total_active_leases(), 0);

        // 2. Stale/late retire MUST be rejected and NEVER evict a newer generation!
        let t_g1 = pool
            .begin_load(k1, 96, false, &mut metrics)
            .expect("load gen1");
        let old_slot_idx = t_g1.slot_idx;
        let old_slot_gen = t_g1.generation;
        pool.publish_complete(t_g1, payload_of(0x31, 32), false, &mut metrics)
            .expect("publish gen1");

        let id2 = ExpertPoolIdentity::new("w2", "m2", 2, "dom1");
        let fp2 = pool.rotate_snapshot_identity(id2).expect("rotate gen2");
        assert_eq!(
            pool.retire_generation(1, &mut metrics)
                .expect("retire gen1"),
            1
        );

        // Load a gen2 expert (which reuses the freed physical slot with a bumped slot generation).
        let k_g2 = ExpertKey {
            model_fingerprint: fp2,
            layer_idx: 0,
            expert_id: 1,
        };
        let t_g2 = pool
            .begin_load(k_g2, 96, false, &mut metrics)
            .expect("load gen2");
        pool.publish_complete(t_g2, payload_of(0x42, 32), false, &mut metrics)
            .expect("publish gen2");

        // Late/duplicate retire of snapshot generation 1 MUST be rejected and keep gen2 resident!
        assert!(pool.retire_generation(1, &mut metrics).is_err());
        assert!(pool.contains_ready(k_g2));

        // Late slot retire carrying stale slot generation MUST be rejected and keep gen2 resident!
        assert!(
            pool.retire_slot_fenced(old_slot_idx, old_slot_gen, &mut metrics)
                .is_err()
        );
        assert!(pool.contains_ready(k_g2));

        // 3. Non-uniform cross-layer CUDA upload & out-of-bounds preflight checks MUST be rejected!
        // (a) Non-uniform expert count across layers (layer 0 E=64 vs layer 1 E=32):
        let non_uniform_e = vec![
            valid_layer_desc(0, 64, 128, 128, 256),
            valid_layer_desc(1, 32, 128, 128, 256),
        ];
        assert!(validate_qwen4_cuda_moe_preflight(&non_uniform_e, 256, 8).is_err());

        // (b) Non-uniform expert_ffn_dim across layers:
        let non_uniform_ffn = vec![
            valid_layer_desc(0, 64, 128, 128, 256),
            valid_layer_desc(1, 64, 256, 128, 256),
        ];
        assert!(validate_qwen4_cuda_moe_preflight(&non_uniform_ffn, 256, 8).is_err());

        // (c) Non-uniform shared_ffn_dim across layers:
        let non_uniform_sff = vec![
            valid_layer_desc(0, 64, 128, 128, 256),
            valid_layer_desc(1, 64, 128, 64, 256),
        ];
        assert!(validate_qwen4_cuda_moe_preflight(&non_uniform_sff, 256, 8).is_err());

        // (d) E > 512 rejected:
        assert!(
            validate_qwen4_cuda_moe_preflight(&[valid_layer_desc(0, 513, 128, 128, 256)], 256, 8)
                .is_err()
        );

        // (e) k > 32 rejected, k > E rejected:
        assert!(
            validate_qwen4_cuda_moe_preflight(&[valid_layer_desc(0, 64, 128, 128, 256)], 256, 33)
                .is_err()
        );
        assert!(
            validate_qwen4_cuda_moe_preflight(&[valid_layer_desc(0, 4, 128, 128, 256)], 256, 8)
                .is_err()
        );

        // (f) Missing or wrong shared_gate_inp shape rejected:
        let mut bad_sgi = valid_layer_desc(0, 64, 128, 128, 256);
        bad_sgi.shared_gate_inp_len = Some(128);
        assert!(validate_qwen4_cuda_moe_preflight(&[bad_sgi], 256, 8).is_err());
        let mut missing_sgi = valid_layer_desc(0, 64, 128, 128, 256);
        missing_sgi.shared_gate_inp_len = None;
        assert!(validate_qwen4_cuda_moe_preflight(&[missing_sgi], 256, 8).is_err());
    }
}
