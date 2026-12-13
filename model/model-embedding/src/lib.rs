//! `tensvode-model-embedding` — Vocabulary embedding lookup, tied LM-head weight projection,
//! and structured security-telemetry prefix feature projector.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;

#[derive(Clone, Debug)]
pub struct TokenEmbedding {
    pub table: Vec<f32>,
    pub vocab_size: usize,
    pub hidden_dim: usize,
}

impl TokenEmbedding {
    pub fn forward(&self, tokens: &[TokenId]) -> CoreResult<Vec<f32>> {
        if self.table.len() != self.vocab_size.saturating_mul(self.hidden_dim) {
            return Err(CoreError::InvalidLayout(
                "TokenEmbedding table size does not match vocab_size * hidden_dim",
            ));
        }
        let mut out = Vec::with_capacity(tokens.len() * self.hidden_dim);
        for &tok in tokens {
            let idx = tok.0 as usize;
            if idx >= self.vocab_size {
                return Err(CoreError::InvalidLayout(
                    "token ID exceeds embedding vocab_size",
                ));
            }
            let start = idx * self.hidden_dim;
            out.extend_from_slice(&self.table[start..start + self.hidden_dim]);
        }
        Ok(out)
    }

    /// Tied Embeddings output projection: computes `logits[rows, vocab_size] = hidden[rows, hidden_dim] * E^T`.
    pub fn forward_tied_lm_head(
        &self,
        hidden_states: &[f32],
        rows: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if hidden_states.len() != rows.saturating_mul(self.hidden_dim) {
            return Err(CoreError::InvalidLayout(
                "forward_tied_lm_head hidden_states shape mismatch",
            ));
        }
        let mut table_t = vec![0.0_f32; self.hidden_dim * self.vocab_size];
        for v in 0..self.vocab_size {
            for d in 0..self.hidden_dim {
                table_t[d * self.vocab_size + v] = self.table[v * self.hidden_dim + d];
            }
        }
        backend.matmul_f32(
            hidden_states,
            &table_t,
            rows,
            self.hidden_dim,
            self.vocab_size,
            ctx,
        )
    }
}

/// Projects structured numerical security telemetry (`[feature_dim]` such as packet entropy, port stats, UID flags)
/// into `prefix_tokens` soft embeddings (`[prefix_tokens, hidden_dim]`) prepended to token embeddings.
#[derive(Clone, Debug)]
pub struct SecurityFeaturePrefixProjector {
    pub feature_dim: usize,
    pub prefix_tokens: usize,
    pub hidden_dim: usize,
    pub proj_weight: Vec<f32>, // [feature_dim, prefix_tokens * hidden_dim]
}

impl SecurityFeaturePrefixProjector {
    pub fn project_and_prepend(
        &self,
        structured_features: &[f32],
        token_embeddings: &[f32],
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let out_cols = self.prefix_tokens.saturating_mul(self.hidden_dim);
        if structured_features.len() != self.feature_dim
            || self.proj_weight.len() != self.feature_dim.saturating_mul(out_cols)
            || (self.hidden_dim > 0 && token_embeddings.len() % self.hidden_dim != 0)
        {
            return Err(CoreError::InvalidLayout(
                "SecurityFeaturePrefixProjector input dimension mismatch",
            ));
        }
        let prefix = backend.matmul_f32(
            structured_features,
            &self.proj_weight,
            1,
            self.feature_dim,
            out_cols,
            ctx,
        )?;
        let mut combined = Vec::with_capacity(prefix.len() + token_embeddings.len());
        combined.extend_from_slice(&prefix);
        combined.extend_from_slice(token_embeddings);
        Ok(combined)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_device::{BackendKind, DeviceDescriptor};
    use tensvode_core_dtype::DType;
    use tensvode_core_types::{ByteSize, DeviceId};

    struct MiniBackend(DeviceDescriptor);
    impl ComputeBackend for MiniBackend {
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
                    for p in 0..k {
                        out[r * n + c] += a[r * k + p] * b[p * n + c];
                    }
                }
            }
            Ok(out)
        }
        fn rmsnorm_f32(
            &self,
            x: &[f32],
            _: &[f32],
            _: f32,
            _: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            Ok(x.to_vec())
        }
    }

    #[test]
    fn tied_embeddings_and_security_prefix_projection_compose_cleanly() {
        let b = MiniBackend(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "mini".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1024),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        });
        let emb = TokenEmbedding {
            table: vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.5],
            vocab_size: 3,
            hidden_dim: 2,
        };
        let h = emb.forward(&[TokenId(1)]).unwrap();
        assert_eq!(h, vec![0.0, 1.0]);

        let mut ctx = ExecutionContext::eager();
        let logits = emb.forward_tied_lm_head(&h, 1, &b, &mut ctx).unwrap();
        assert_eq!(logits, vec![0.0, 1.0, 0.5]);

        let proj = SecurityFeaturePrefixProjector {
            feature_dim: 2,
            prefix_tokens: 1,
            hidden_dim: 2,
            proj_weight: vec![1.0, 0.0, 0.0, 1.0],
        };
        let combined = proj
            .project_and_prepend(&[7.0, 8.0], &h, &b, &mut ctx)
            .unwrap();
        assert_eq!(combined, vec![7.0, 8.0, 0.0, 1.0]);
    }
}
