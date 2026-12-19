//! D07B/C integration test: real `RuntimeExecutor::execute_generate` bimodal tie speculative
//! coupling verification (`draft_k = 0` vs `draft_k = 1` with true point-mass `delta_c` proposal).

#![allow(clippy::unwrap_used)]

use tensvode_backend_core::{
    ComputeBackend, DType, DeviceDescriptor, ExecutionContext, LogicalOpKind,
};
use tensvode_backend_device::BackendKind;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::{EncodedInput, Tokenizer};
use tensvode_core_types::{ByteSize, ByteSpan, DeviceId, IsolationDomainId, RequestId, TokenId};
use tensvode_decode_core::SamplingParams;
use tensvode_decode_verify::verify_speculative_chain_with_draws;
use tensvode_model_core::HybridSecurityModel;
use tensvode_runtime_executor::RuntimeExecutor;
use tensvode_runtime_request::{GenerateRequest, LengthOverflowPolicy};

struct MiniTokenizer {
    vocab_size: usize,
    table: Vec<[u8; 1]>,
}

impl MiniTokenizer {
    fn new(vocab_size: usize) -> Self {
        let table = (0..vocab_size)
            .map(|i| [b'A'.wrapping_add((i % 26) as u8)])
            .collect();
        Self { vocab_size, table }
    }
}

impl Tokenizer for MiniTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token(&self) -> TokenId {
        TokenId((self.vocab_size - 1) as u32)
    }

    fn bos_token(&self) -> Option<TokenId> {
        None
    }

    fn encode_bytes(&self, raw: &[u8], as_utf8_text: Option<&str>) -> CoreResult<EncodedInput> {
        let mut tokens = Vec::with_capacity(raw.len());
        let mut byte_spans = Vec::with_capacity(raw.len());
        for (idx, &b) in raw.iter().enumerate() {
            tokens.push(TokenId(u32::from(b) % (self.vocab_size as u32)));
            let span = ByteSpan::checked_for_bytes(idx, idx + 1, raw, as_utf8_text)
                .ok_or(CoreError::InvalidLayout("invalid byte span"))?;
            byte_spans.push(span);
        }
        Ok(EncodedInput { tokens, byte_spans })
    }

    fn token_bytes(&self, token: TokenId) -> CoreResult<&[u8]> {
        self.table
            .get(token.0 as usize)
            .map(|arr| arr.as_slice())
            .ok_or(CoreError::InvalidLayout("token out of range"))
    }

    fn decode_batch_lossy(&self, tokens: &[TokenId]) -> CoreResult<String> {
        let mut s = String::with_capacity(tokens.len());
        for &t in tokens {
            let b = self.token_bytes(t)?;
            s.push(b[0] as char);
        }
        Ok(s)
    }

    fn semantic_digest_64(&self) -> u64 {
        0xD07B_0001
    }
}

struct ScalarCpuBackend(DeviceDescriptor);

impl ScalarCpuBackend {
    fn new() -> Self {
        Self(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "d07-scalar-cpu".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1 << 30),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        })
    }
}

impl ComputeBackend for ScalarCpuBackend {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.0
    }

    fn supports_op(&self, _op: LogicalOpKind, _dtype: DType, _backward: bool) -> bool {
        true
    }

    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        _ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let mut out = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for p in 0..k {
                    acc += f64::from(a[i * k + p]) * f64::from(b[p * n + j]);
                }
                out[i * n + j] = acc as f32;
            }
        }
        Ok(out)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        w: &[f32],
        eps: f32,
        hidden: usize,
        _ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let rows = x.len() / hidden;
        let mut out = vec![0.0_f32; x.len()];
        for r in 0..rows {
            let row = &x[r * hidden..(r + 1) * hidden];
            let ms: f64 = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (hidden as f64);
            let inv = (ms + f64::from(eps)).sqrt().recip() as f32;
            for c in 0..hidden {
                out[r * hidden + c] = row[c] * inv * w[c];
            }
        }
        Ok(out)
    }
}

#[test]
fn d07_bimodal_zero_lm_head_mtp_matches_standard_ar_and_rejects_old_softmax_q_bias() {
    // Construct real HybridSecurityModel with zeroed lm_head -> exact bimodal tie [0, 0, ...]
    // with temperature = 1.0, top_k = Some(2) -> exact target p = [0.5, 0.5, 0, ...].
    let mut model = HybridSecurityModel::deterministic_tier0_fixture();
    model.heads.lm_head.weight.fill(0.0);
    let tokenizer = MiniTokenizer::new(model.config.vocab_size);
    let backend = ScalarCpuBackend::new();

    let n_seeds = 256_usize;
    let mut ar_counts = [0_usize; 2];
    let mut mtp_counts = [0_usize; 2];

    for seed in 1..=(n_seeds as u64) {
        let sampling = SamplingParams {
            temperature: 1.0,
            top_k: Some(2),
            top_p: None,
            min_p: None,
            repetition_penalty: 1.0,
            seed,
            json_schema: None,
        };
        let req_ar = GenerateRequest {
            request_id: RequestId(seed),
            domain: IsolationDomainId::authorized_public(),
            prompt: b"A".to_vec(),
            max_new_tokens: 2,
            sampling,
            stop_strings: Vec::new(),
            draft_k: 0,
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
            priority: 0,
        };
        let mut req_mtp = req_ar.clone();
        req_mtp.draft_k = 1;

        let (resp_ar, _, _) = RuntimeExecutor::execute_generate(
            &model,
            &tokenizer,
            &backend,
            &req_ar,
            0,
            None,
            || Ok(()),
            |_| Ok(()),
        )
        .unwrap();
        let (resp_mtp, _, _) = RuntimeExecutor::execute_generate(
            &model,
            &tokenizer,
            &backend,
            &req_mtp,
            0,
            None,
            || Ok(()),
            |_| Ok(()),
        )
        .unwrap();

        assert_eq!(resp_ar.generated_token_count, 2);
        assert_eq!(resp_mtp.generated_token_count, 2);
        let tok_ar = match resp_ar.text.as_bytes()[0] {
            b'A' => 0,
            b'B' => 1,
            other => panic!("unexpected AR token byte {other}"),
        };
        let tok_mtp = match resp_mtp.text.as_bytes()[0] {
            b'A' => 0,
            b'B' => 1,
            other => panic!("unexpected MTP token byte {other}"),
        };
        ar_counts[tok_ar] += 1;
        mtp_counts[tok_mtp] += 1;
    }

    // Hoeffding TVD bound at alpha=1e-4, K=2, n=256: eps = sqrt(ln(4/1e-4)/(2*256)) ~= 0.144.
    let emp_ar_p0 = (ar_counts[0] as f64) / (n_seeds as f64);
    let emp_mtp_p0 = (mtp_counts[0] as f64) / (n_seeds as f64);
    assert!(
        (emp_ar_p0 - 0.5).abs() < 0.144,
        "AR baseline outside Hoeffding bound: ar={ar_counts:?}"
    );
    assert!(
        (emp_mtp_p0 - 0.5).abs() < 0.144,
        "Fixed MTP with true delta_c point-mass q outside Hoeffding bound: mtp={mtp_counts:?}"
    );

    // Negative control: under old buggy softmax q = [0.5, 0.5, 0] with deterministic draft c=0,
    // ratio p(0)/q(0) = 1.0 -> ALWAYS accepts token 0 (100%/0% collapse, TVD = 0.5).
    let old_bug_out = verify_speculative_chain_with_draws(
        &[TokenId(0)],
        &[vec![0.5, 0.5, 0.0]],
        &[vec![0.5, 0.5, 0.0], vec![0.5, 0.5, 0.0]],
        &[0.99],
        0.5,
    )
    .unwrap();
    assert_eq!(old_bug_out.accepted_count, 1);

    // Fixed true point mass q = delta_0 = [1.0, 0.0, 0.0]: u=0.99 >= 0.5/1.0 -> REJECTS and
    // resamples residual max(p - delta_0, 0) = [0.0, 0.5, 0.0] -> emits token 1!
    let fixed_out = verify_speculative_chain_with_draws(
        &[TokenId(0)],
        &[vec![1.0, 0.0, 0.0]],
        &[vec![0.5, 0.5, 0.0], vec![0.5, 0.5, 0.0]],
        &[0.99],
        0.5,
    )
    .unwrap();
    assert_eq!(fixed_out.accepted_count, 0);
    assert_eq!(fixed_out.final_token, TokenId(1));

    // Hard target mask p[0] = 0.0 MUST reject even when u = 0.0!
    let zero_p = verify_speculative_chain_with_draws(
        &[TokenId(0)],
        &[vec![1.0, 0.0, 0.0]],
        &[vec![0.0, 1.0, 0.0], vec![0.0, 1.0, 0.0]],
        &[0.0],
        0.0,
    )
    .unwrap();
    assert_eq!(zero_p.accepted_count, 0);
    assert_eq!(zero_p.final_token, TokenId(1));
}
