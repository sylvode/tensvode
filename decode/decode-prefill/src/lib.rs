//! `tensvode-decode-prefill` — Chunked & prefix-restored prompt prefill strictly enforcing
//! `M <= L - 1` so `prompt[L - 1]` remains the initial `frontier_token` even on 100% cache hit.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_decode_core::SequenceFrontierState;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_state::MaterializedModelState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillStepTelemetry {
    pub prompt_len: usize,
    pub restored_prefix_len: usize,
    pub newly_materialized_tokens: usize,
    pub executed_chunks: usize,
    pub initial_frontier: TokenId,
}

/// Materializes `prompt[restored_len.. L - 1]` onto `initial_state` (which already holds `restored_len <= L - 1`),
/// leaving `prompt[L - 1]` as the unmaterialized `frontier_token` in `Running { prompt_len: L, L, M: L - 1, frontier }`.
pub fn prefill_to_frontier(
    model: &HybridSecurityModel,
    prompt_tokens: &[TokenId],
    initial_state: MaterializedModelState,
    chunk_size: usize,
    backend: &dyn ComputeBackend,
) -> CoreResult<(SequenceFrontierState, MaterializedModelState)> {
    prefill_to_frontier_with_telemetry(model, prompt_tokens, initial_state, chunk_size, backend)
        .map(|(f, s, _)| (f, s))
}

pub fn prefill_to_frontier_with_telemetry(
    model: &HybridSecurityModel,
    prompt_tokens: &[TokenId],
    initial_state: MaterializedModelState,
    chunk_size: usize,
    backend: &dyn ComputeBackend,
) -> CoreResult<(
    SequenceFrontierState,
    MaterializedModelState,
    PrefillStepTelemetry,
)> {
    let l = prompt_tokens.len();
    if l == 0 {
        return Err(CoreError::InvalidLayout(
            "prefill requires prompt_tokens.len() >= 1",
        ));
    }
    if initial_state.materialized_len > l - 1 {
        return Err(CoreError::InvalidLayout(
            "restored prefix violated M <= L - 1 frontier invariant",
        ));
    }

    let restored_prefix_len = initial_state.materialized_len;
    let target_m = l - 1;
    let mut state = initial_state;
    let step_chunk = chunk_size.max(1);
    let mut executed_chunks = 0_usize;
    let mut ctx = ExecutionContext::eager();

    while state.materialized_len < target_m {
        let end = (state.materialized_len + step_chunk).min(target_m);
        let slice = &prompt_tokens[state.materialized_len..end];
        let staged = model.forward_causal_staged(slice, &state, None, backend, &mut ctx)?;
        state = staged.commit_at_slot(
            &state,
            slice.len() - 1,
            model.config.num_kv_heads,
            model.config.head_dim,
        )?;
        executed_chunks += 1;
    }

    let initial_frontier = prompt_tokens[l - 1];
    let frontier_state = SequenceFrontierState::new_running(l, l, target_m, initial_frontier)?;
    Ok((
        frontier_state,
        state,
        PrefillStepTelemetry {
            prompt_len: l,
            restored_prefix_len,
            newly_materialized_tokens: target_m - restored_prefix_len,
            executed_chunks,
            initial_frontier,
        },
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_device::{BackendKind, DeviceDescriptor};
    use tensvode_core_dtype::DType;
    use tensvode_core_types::{ByteSize, DeviceId};

    struct RefBackend(DeviceDescriptor);
    impl ComputeBackend for RefBackend {
        fn descriptor(&self) -> &DeviceDescriptor {
            &self.0
        }
        fn supports_op(&self, _: tensvode_backend_core::LogicalOpKind, _: DType, _: bool) -> bool {
            true
        }
        fn matmul_f32(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let mut out = vec![0.0; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for p in 0..k {
                        acc += f64::from(a[r * k + p]) * f64::from(b[p * n + c]);
                    }
                    out[r * n + c] = acc as f32;
                }
            }
            Ok(out)
        }
        fn rmsnorm_f32(
            &self,
            x: &[f32],
            w: &[f32],
            eps: f32,
            h: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let rows = x.len() / h;
            let mut out = vec![0.0; x.len()];
            for r in 0..rows {
                let s = &x[r * h..(r + 1) * h];
                let ms = s.iter().map(|&v| f64::from(v * v)).sum::<f64>() / (h as f64);
                let inv = (1.0 / (ms + f64::from(eps)).sqrt()) as f32;
                for c in 0..h {
                    out[r * h + c] = s[c] * inv * w[c];
                }
            }
            Ok(out)
        }
    }

    #[test]
    fn chunked_prefill_matches_full_prefill_and_enforces_m_le_l_minus_1() {
        let model = HybridSecurityModel::deterministic_tier0_fixture();
        let backend = RefBackend(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "ref".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1024 * 1024),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        });
        let prompt = [TokenId(2), TokenId(5), TokenId(9), TokenId(11), TokenId(15)];
        let empty = MaterializedModelState::empty(
            model.config.num_gqa_layers,
            model.config.num_recurrent_layers,
            model.config.hidden_dim,
        );

        let (f_chunk1, s_chunk1, tel1) =
            prefill_to_frontier_with_telemetry(&model, &prompt, empty.clone(), 2, &backend)
                .unwrap();
        let (f_full, s_full, tel_full) =
            prefill_to_frontier_with_telemetry(&model, &prompt, empty, 64, &backend).unwrap();

        assert_eq!(f_chunk1, f_full);
        assert_eq!(tel1.executed_chunks, 2);
        assert_eq!(tel_full.executed_chunks, 1);
        assert_eq!(s_chunk1.materialized_len, 4);
        for (u, v) in s_chunk1.recurrent_h[0]
            .iter()
            .zip(s_full.recurrent_h[0].iter())
        {
            assert!((u - v).abs() < 1e-5);
        }
    }
}
