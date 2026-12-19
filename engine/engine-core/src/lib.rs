//! `tensvode-engine-core` — Safe Rust `TensvodeEngine` facade over all 5 security task contracts.

pub mod realtime;
pub use realtime::{
    AppendReceipt, CheckpointRingLedger, DEFAULT_REALTIME_PREFILL_CHUNK,
    DEFAULT_STATE_CHECKPOINT_STRIDE, DecodeStepEvent, DecodeTurnSummary,
    REALTIME_BASELINE_CONTEXT_1M, REALTIME_INITIAL_KV_WINDOW, RealtimeDecodeOptions,
    RealtimeModelCapabilities, RealtimeModelSession, SessionAnchor, StreamInputChunk,
    TruncateReceipt,
};

use std::sync::Arc;
use tensvode_backend_core::ExecutionContext;
use tensvode_core_error::{CoreError, CoreResult};
pub use tensvode_decode_core::SamplingParams;
use tensvode_model_config::ModelConfig;
use tensvode_model_core::{HiddenTapBuffer, HybridSecurityModel, LayerTapSpec};
use tensvode_model_state::MaterializedModelState;
pub use tensvode_runtime_cancel::CancellationToken;
use tensvode_runtime_core::InferenceRuntime;
use tensvode_runtime_metrics::DualGoodputSnapshot;
pub use tensvode_runtime_request::{
    ClassifyRequest, ClassifyResponse, EmbedRequest, EmbedResponse, GenerateRequest,
    GenerateResponse, LengthOverflowPolicy, RedactRequest, RedactResponse, RerankRequest,
    RerankResponse,
};

#[derive(Clone)]
pub struct TensvodeEngine {
    runtime: Arc<InferenceRuntime>,
}

impl TensvodeEngine {
    #[must_use]
    pub fn new(runtime: Arc<InferenceRuntime>) -> Self {
        Self { runtime }
    }

    #[must_use]
    pub fn model_config(&self) -> &ModelConfig {
        &self.runtime.model().config
    }

    #[must_use]
    pub fn model(&self) -> &Arc<HybridSecurityModel> {
        self.runtime.model()
    }

    #[must_use]
    pub fn tokenizer(&self) -> &Arc<dyn tensvode_core_traits::Tokenizer> {
        self.runtime.tokenizer()
    }

    /// Clones this engine with an adapted `HybridSecurityModel`, reusing the loaded tokenizer and
    /// hardware backend without re-reading base safetensors or tokenizer JSON from disk.
    #[must_use]
    pub fn clone_with_model(
        &self,
        model: Arc<HybridSecurityModel>,
        weights_digest_128: [u8; 16],
    ) -> Self {
        Self {
            runtime: self.runtime.clone_with_model(model, weights_digest_128),
        }
    }

    #[must_use]
    pub fn backend_name(&self) -> &str {
        &self.runtime.backend().descriptor().name
    }

    #[must_use]
    pub fn backend_arch_tag(&self) -> &str {
        &self.runtime.backend().descriptor().arch_tag
    }

    #[must_use]
    pub fn has_resident_session(&self) -> bool {
        self.runtime.has_resident_session()
    }

    /// Extracts the last-token `final_norm` hidden vector in a single forward pass (`skip_lm_head`),
    /// preferring the GPU-resident CUDA/Metal session (`used_resident_gpu == true`) with zero host
    /// CPU redecode fallback whenever a resident session is mounted.
    pub fn extract_final_norm_hidden_single_pass(
        &self,
        raw_payload: &[u8],
    ) -> CoreResult<(Vec<f32>, bool)> {
        let enc = self.runtime.tokenizer().encode_bytes(raw_payload, None)?;
        if enc.tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "empty input to extract_final_norm_hidden_single_pass",
            ));
        }
        if let Some(gpu_hidden) = self.runtime.try_resident_final_norm_hidden(&enc.tokens)? {
            return Ok((gpu_hidden, true));
        }
        let h_dim = self.model_config().hidden_dim.max(1);
        let spec = LayerTapSpec {
            capture_final_norm: true,
            capture_layers: Vec::new(),
            max_capture_floats: enc.tokens.len().saturating_mul(h_dim).max(h_dim),
        };
        let base = MaterializedModelState::empty(
            self.model_config().num_gqa_layers,
            self.model_config().num_recurrent_layers,
            self.model_config().hidden_dim,
        );
        let mut buf = HiddenTapBuffer::default();
        let mut ctx = ExecutionContext::eager();
        let _ = self.runtime.model().forward_causal_staged(
            &enc.tokens,
            &base,
            Some((&spec, &mut buf)),
            self.runtime.backend().as_ref(),
            &mut ctx,
        )?;
        let full = buf
            .final_norm_hidden
            .ok_or(CoreError::InvalidLayout("missing final_norm_hidden"))?;
        let last = if full.len() >= h_dim {
            full[full.len() - h_dim..].to_vec()
        } else {
            full
        };
        Ok((last, false))
    }

    /// Evaluates summed response token log-probability directly on the resident GPU session
    /// when available (`Ok(None)` on CPU-only runtimes).
    pub fn try_resident_score_sequence_logprob(
        &self,
        token_ids: &[u32],
        response_start_pos: usize,
    ) -> CoreResult<Option<f64>> {
        self.runtime
            .try_resident_score_sequence_logprob(token_ids, response_start_pos)
    }

    pub fn generate(&self, req: &GenerateRequest) -> CoreResult<GenerateResponse> {
        let cancel = CancellationToken::new();
        self.runtime.generate_streaming(req, &cancel, |_| Ok(()))
    }

    pub fn generate_with_callback<F>(
        &self,
        req: &GenerateRequest,
        cancel: &CancellationToken,
        on_delta: F,
    ) -> CoreResult<GenerateResponse>
    where
        F: FnMut(&str) -> CoreResult<()>,
    {
        self.runtime.generate_streaming(req, cancel, on_delta)
    }

    pub fn classify(&self, req: &ClassifyRequest) -> CoreResult<ClassifyResponse> {
        self.runtime.classify(req)
    }

    pub fn redact(&self, req: &RedactRequest) -> CoreResult<RedactResponse> {
        self.runtime.redact(req)
    }

    pub fn embed(&self, req: &EmbedRequest) -> CoreResult<EmbedResponse> {
        self.runtime.embed(req)
    }

    pub fn rerank(&self, req: &RerankRequest) -> CoreResult<RerankResponse> {
        self.runtime.rerank(req)
    }

    #[must_use]
    pub fn goodput_snapshot(&self) -> DualGoodputSnapshot {
        self.runtime.metrics().snapshot_goodput()
    }

    pub fn shutdown(&self) -> CoreResult<usize> {
        self.runtime.shutdown_workers()
    }

    /// Restricted internal tap probe invoked ONLY by in-process `engine-sdk::EvalInspectionApi`
    /// (NEVER exposed on `server-*` HTTP endpoints).
    pub fn run_local_eval_tap(
        &self,
        raw_payload: &[u8],
        spec: &LayerTapSpec,
    ) -> CoreResult<HiddenTapBuffer> {
        let total_layers =
            self.model_config().num_gqa_layers + self.model_config().num_recurrent_layers;
        for &lid in &spec.capture_layers {
            if lid >= total_layers {
                return Err(CoreError::Config("LayerTapSpec layer index out of bounds"));
            }
        }
        let enc = self.runtime.tokenizer().encode_bytes(raw_payload, None)?;
        if enc.tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "empty input to run_local_eval_tap",
            ));
        }
        let needed_floats = enc
            .tokens
            .len()
            .saturating_mul(self.model_config().hidden_dim);
        if needed_floats > spec.max_capture_floats {
            return Err(CoreError::ResourceExhausted(
                "EvalInspectionApi max_capture_floats quota exceeded",
            ));
        }
        // Fast single-pass GPU-resident path when only final_norm hidden state is requested:
        // completely eliminates single-threaded CPU forward & LM-head GEMV.
        if spec.capture_layers.is_empty()
            && spec.capture_final_norm
            && let Some(gpu_last_hidden) =
                self.runtime.try_resident_final_norm_hidden(&enc.tokens)?
        {
            return Ok(HiddenTapBuffer {
                final_norm_hidden: Some(gpu_last_hidden),
                ..HiddenTapBuffer::default()
            });
        }
        let base = MaterializedModelState::empty(
            self.model_config().num_gqa_layers,
            self.model_config().num_recurrent_layers,
            self.model_config().hidden_dim,
        );
        let mut buf = HiddenTapBuffer::default();
        let mut ctx = ExecutionContext::eager();
        let _ = self.runtime.model().forward_causal_staged(
            &enc.tokens,
            &base,
            Some((spec, &mut buf)),
            self.runtime.backend().as_ref(),
            &mut ctx,
        )?;
        Ok(buf)
    }
}
