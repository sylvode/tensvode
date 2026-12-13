//! Metal GPU sparse attention indexer loader (`blk.{i}.indexer.{q_proj,k_proj,q_norm,k_norm}`)
//! for long-context Qwen4 inference (32K to 262K tokens) inside `ResidentQwen4MetalDriver`.
//!
//! Probes all full-attention decoder layers in a `ShardedGgufReader`, decodes their compact
//! indexer projection and RMSNorm weights into FP32, and uploads them into
//! `Qwen4SparseIndexerGpu` whenever `TV_QWEN4_SPARSE_INDEXER=1` or `config.max_seq_len > 8192`
//! (unless explicitly disabled via `TV_QWEN4_SPARSE_INDEXER=0`).

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use tensvode_loader_gguf::ShardedGgufReader;
    use tensvode_metal_core::{
        MAX_INDEXER_SEQ_LEN, Qwen4ResidentConfig, Qwen4SparseIndexerConfig, Qwen4SparseIndexerGpu,
        Qwen4SparseIndexerLayerUpload,
    };

    use crate::qwen4_resident_wire::ResidentQwen4State;

    const DEFAULT_INDEXER_SINK_TOKENS: usize = 4;
    const DEFAULT_INDEXER_LOCAL_WINDOW: usize = 64;
    const LONG_CONTEXT_ACTIVATION_THRESHOLD: usize = 8192;

    #[cfg(test)]
    thread_local! {
        static TEST_INDEXER_ENV_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    #[cfg(test)]
    pub(super) fn set_test_indexer_env_override(enabled: Option<bool>) {
        TEST_INDEXER_ENV_OVERRIDE.with(|cell| cell.set(enabled));
    }

    /// Returns `true` when sparse indexer loading is enabled via `TV_QWEN4_SPARSE_INDEXER=1`
    /// or long-context configuration (`max_seq_len > 8192`), unless explicitly disabled via
    /// `TV_QWEN4_SPARSE_INDEXER=0`.
    pub(crate) fn sparse_indexer_enabled(max_seq_len: usize) -> bool {
        #[cfg(test)]
        if let Some(enabled) = TEST_INDEXER_ENV_OVERRIDE.with(std::cell::Cell::get) {
            return enabled;
        }
        match std::env::var("TV_QWEN4_SPARSE_INDEXER").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => max_seq_len > LONG_CONTEXT_ACTIVATION_THRESHOLD,
        }
    }

    /// Attempts to load all full-attention layers' `blk.{l}.indexer.{q_proj,k_proj,q_norm,k_norm}`
    /// weights from `reader` and construct a GPU-resident `Qwen4SparseIndexerGpu`.
    ///
    /// Gracefully returns `None` when disabled by configuration/environment, when
    /// `full_attn_layer_indices` is empty, when any indexer tensor is absent or shape-mismatched,
    /// or if Metal GPU initialization fails.
    pub(crate) fn try_build_sparse_indexer_from_reader(
        reader: &ShardedGgufReader,
        config: &Qwen4ResidentConfig,
        full_attn_layer_indices: &[usize],
    ) -> Option<Qwen4SparseIndexerGpu> {
        if !sparse_indexer_enabled(config.max_seq_len) || full_attn_layer_indices.is_empty() {
            return None;
        }
        if config.hidden_size == 0 {
            return None;
        }

        let mut expected_q_out: Option<usize> = None;
        let mut expected_head_dim: Option<usize> = None;
        let mut uploads = Vec::with_capacity(full_attn_layer_indices.len());

        for &layer_idx in full_attn_layer_indices {
            let q_name = format!("blk.{layer_idx}.indexer.q_proj.weight");
            let k_name = format!("blk.{layer_idx}.indexer.k_proj.weight");
            let qn_name = format!("blk.{layer_idx}.indexer.q_norm.weight");
            let kn_name = format!("blk.{layer_idx}.indexer.k_norm.weight");

            let q_info = reader.tensor_info(&q_name)?;
            let k_info = reader.tensor_info(&k_name)?;
            let qn_info = reader.tensor_info(&qn_name)?;
            let kn_info = reader.tensor_info(&kn_name)?;

            if q_info.dims.len() != 2 || k_info.dims.len() != 2 {
                return None;
            }
            if q_info.dims[0] != config.hidden_size || k_info.dims[0] != config.hidden_size {
                return None;
            }

            let q_out = q_info.dims[1];
            let head_dim = k_info.dims[1];
            if head_dim == 0 || q_out == 0 || q_out % head_dim != 0 {
                return None;
            }

            let qn_elems: usize = qn_info
                .dims
                .iter()
                .copied()
                .try_fold(1_usize, usize::checked_mul)?;
            let kn_elems: usize = kn_info
                .dims
                .iter()
                .copied()
                .try_fold(1_usize, usize::checked_mul)?;
            if qn_elems != head_dim || kn_elems != head_dim {
                return None;
            }

            match (expected_q_out, expected_head_dim) {
                (Some(prev_q), Some(prev_d)) if prev_q == q_out && prev_d == head_dim => {}
                (None, None) => {
                    expected_q_out = Some(q_out);
                    expected_head_dim = Some(head_dim);
                }
                _ => return None,
            }

            let q_proj = reader.read_tensor_f32(&q_name).ok()?;
            let k_proj = reader.read_tensor_f32(&k_name).ok()?;
            let q_norm = reader.read_tensor_f32(&qn_name).ok()?;
            let k_norm = reader.read_tensor_f32(&kn_name).ok()?;

            uploads.push(Qwen4SparseIndexerLayerUpload {
                q_proj,
                k_proj,
                q_norm,
                k_norm,
            });
        }

        let q_out = expected_q_out?;
        let indexer_head_dim = expected_head_dim?;
        let indexer_heads = q_out / indexer_head_dim;

        let idx_cfg = Qwen4SparseIndexerConfig {
            num_layers: uploads.len(),
            hidden_size: config.hidden_size,
            indexer_heads,
            indexer_head_dim,
            max_seq_len: config.max_seq_len.clamp(1, MAX_INDEXER_SEQ_LEN),
            sink_tokens: DEFAULT_INDEXER_SINK_TOKENS,
            local_window: DEFAULT_INDEXER_LOCAL_WINDOW,
            rms_eps: config.rms_eps,
            rope_dim: 0,
            rope_theta: config.rope_theta,
        };

        Qwen4SparseIndexerGpu::new(idx_cfg, &uploads).ok()
    }

    /// Lazily probes and attaches `Qwen4SparseIndexerGpu` to `ResidentQwen4State` once per session.
    pub(crate) fn try_attach_sparse_indexer_from_reader(
        st: &mut ResidentQwen4State,
        reader: &ShardedGgufReader,
    ) {
        if st.sparse_indexer_attempted {
            return;
        }
        st.sparse_indexer_attempted = true;
        st.sparse_indexer =
            try_build_sparse_indexer_from_reader(reader, &st.config, &st.full_attn_layer_indices);
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unused_imports)]
pub(crate) use imp::{try_attach_sparse_indexer_from_reader, try_build_sparse_indexer_from_reader};

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::path::PathBuf;

    use tensvode_loader_gguf::{GgufV3Writer, GgufValue, ShardedGgufReader};
    use tensvode_metal_core::Qwen4ResidentConfig;

    use super::imp::set_test_indexer_env_override;
    use super::try_build_sparse_indexer_from_reader;

    fn unique_temp_gguf(tag: &str) -> PathBuf {
        let name = format!(
            "tensvode_qwen4_indexer_wire_{tag}_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        std::env::temp_dir().join(name)
    }

    fn test_resident_config(hidden_size: usize, max_seq_len: usize) -> Qwen4ResidentConfig {
        Qwen4ResidentConfig {
            num_layers: 2,
            hidden_size,
            hc_count: 1,
            hc_low_rank: 4,
            vocab_size: 32,
            max_seq_len,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            partial_rotary_dim: 8,
            full_attn_heads: 2,
            full_attn_kv_heads: 1,
            full_attn_head_dim: 16,
            deltanet_num_k_heads: 2,
            deltanet_num_v_heads: 2,
            deltanet_k_dim: 16,
            deltanet_v_dim: 16,
            deltanet_conv_kernel: 4,
            num_experts: 4,
            expert_top_k: 2,
            expert_ffn_dim: 16,
            shared_ffn_dim: 16,
            ple_layer_idx: None,
            ple_conv_kernel: 0,
            ple_conv_dilation: 1,
        }
    }

    #[test]
    fn loads_synthetic_bf16_indexer_from_gguf_and_selects_exact_topk_salient_positions() {
        let hidden_size = 32_usize;
        let indexer_heads = 2_usize;
        let indexer_head_dim = 8_usize;
        let q_out = indexer_heads * indexer_head_dim;

        // Identity projection from hidden[0..indexer_head_dim] into each indexer Q/K head.
        let mut q_proj = vec![0.0_f32; q_out * hidden_size];
        for h in 0..indexer_heads {
            for d in 0..indexer_head_dim {
                let row = h * indexer_head_dim + d;
                q_proj[row * hidden_size + d] = 1.0;
            }
        }
        let mut k_proj = vec![0.0_f32; indexer_head_dim * hidden_size];
        for d in 0..indexer_head_dim {
            k_proj[d * hidden_size + d] = 1.0;
        }
        let q_norm = vec![1.0_f32; indexer_head_dim];
        let k_norm = vec![1.0_f32; indexer_head_dim];

        let gguf_path = unique_temp_gguf("salient_topk");
        let mut writer = GgufV3Writer::new();
        writer.add_metadata(
            "general.architecture",
            GgufValue::Str("qwen4exp".to_string()),
        );
        writer
            .add_bf16_tensor(
                "blk.1.indexer.q_proj.weight",
                vec![hidden_size, q_out],
                &q_proj,
            )
            .unwrap();
        writer
            .add_bf16_tensor(
                "blk.1.indexer.k_proj.weight",
                vec![hidden_size, indexer_head_dim],
                &k_proj,
            )
            .unwrap();
        writer
            .add_f32_tensor(
                "blk.1.indexer.q_norm.weight",
                vec![indexer_head_dim],
                &q_norm,
            )
            .unwrap();
        writer
            .add_f32_tensor(
                "blk.1.indexer.k_norm.weight",
                vec![indexer_head_dim],
                &k_norm,
            )
            .unwrap();
        std::fs::write(&gguf_path, writer.serialize().unwrap()).unwrap();

        let reader = ShardedGgufReader::open(&gguf_path).unwrap();

        // Short context with override disabled must not activate.
        set_test_indexer_env_override(Some(false));
        let short_cfg = test_resident_config(hidden_size, 4096);
        assert!(try_build_sparse_indexer_from_reader(&reader, &short_cfg, &[1]).is_none());

        // Missing indexer layer (layer 0 has no indexer tensors) gracefully returns None.
        set_test_indexer_env_override(Some(true));
        assert!(try_build_sparse_indexer_from_reader(&reader, &short_cfg, &[0, 1]).is_none());

        // Long context (> 8192) activates automatically without env override.
        set_test_indexer_env_override(None);
        let long_cfg = test_resident_config(hidden_size, 16_384);
        let mut gpu = try_build_sparse_indexer_from_reader(&reader, &long_cfg, &[1]).unwrap();
        assert_eq!(gpu.num_layers(), 1);
        assert_eq!(
            gpu.approx_cache_bytes(),
            16_384 * indexer_head_dim * core::mem::size_of::<u16>()
        );
        assert_eq!(gpu.config().indexer_heads, indexer_heads);
        assert_eq!(gpu.config().indexer_head_dim, indexer_head_dim);

        // Stream 80 positions with 4 sinks (0..4), 64 local tokens (16..80), and 12 middle
        // candidates (4..16) where exactly {5, 8, 11, 14} align with the final query.
        let seq_len = 80_usize;
        let k_pool = 72_usize; // 4 sinks + 4 top middle candidates + 64 local tokens
        let salient_positions = [5_usize, 8, 11, 14];

        let mut selected = Vec::new();
        for pos in 0..seq_len {
            let mut hidden = vec![0.0_f32; hidden_size];
            if pos == seq_len - 1 || salient_positions.contains(&pos) {
                hidden[0] = 1.0;
            } else if (4..16).contains(&pos) {
                hidden[1] = 1.0;
            } else {
                hidden[2] = 1.0;
            }
            selected = gpu.step_and_select_topk(0, &hidden, pos, k_pool).unwrap();
        }

        let mut expected: Vec<u32> = Vec::with_capacity(k_pool);
        expected.extend(0_u32..4);
        expected.extend([5_u32, 8, 11, 14]);
        expected.extend(16_u32..80);
        assert_eq!(selected, expected);

        // Verify reset_state clears cache cleanly for a subsequent sequence.
        gpu.reset_state();
        let mut fresh_hidden = vec![0.0_f32; hidden_size];
        fresh_hidden[0] = 1.0;
        let fresh_sel = gpu
            .step_and_select_topk(0, &fresh_hidden, 0, k_pool)
            .unwrap();
        assert_eq!(fresh_sel, vec![0]);

        let _ = std::fs::remove_file(&gguf_path);
    }
}
