# Local LLM Benchmarks: Real-Time Voice Translation at 1M Context

Measured on an Apple Silicon M5 Max (128 GB unified memory) running `tv serve` with Metal 4, a 1M-token context window (`TV_MAX_SEQ_LEN=1048576`), and greedy decoding (`temperature=0.0`). Every model was verified against `llama-completion --temp 0` for exact token parity.

## Single-Stream Decode vs `llama-bench`

Measured at `TV_SERVE_MAX_BATCH=2` over `/v1/chat/completions` (`stream=true`):

| Model | Backend | Quant | Warm TTFT (no ctx / 2-ctx) | `tv` Decode | `llama-bench tg64` | 2-Slot Max TTFT | SSE Disconnect |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HY-MT1.5-1.8B | `metal-hunyuan-dense` | Q4_K_M | 16.6 / 14.7 ms | 292.5 tok/s | 276.6 tok/s | 20.7 ms | 0.44 ms |
| HY-MT1.5-7B | `metal-hunyuan-dense` | Q4_K_M | 48.0 / 40.6 ms | 101.3 tok/s | 99.7 tok/s | 64.7 ms | 0.48 ms |
| Qwen3-4B | `metal-qwen3` | Q4_K_M | 39.3 / 84.6 ms | 156.6 tok/s | 156.1 tok/s | 62.7 ms | 0.53 ms |
| Qwen3-8B | `metal-qwen3` | Q4_K_M | 55.1 / 117.6 ms | 97.5 tok/s | 96.4 tok/s | 92.5 ms | 0.68 ms |
| Qwen3.5-4B | `metal-qwen4` | Q4_K_M | 58.2 / 85.2 ms | 140.8 tok/s | 123.9 tok/s | 58.8 ms | 0.54 ms |
| Gemma 4 E2B | `metal-gemma4` | Q4_0 | 18.6 / 27.3 ms | 224.4 tok/s | 180.1 tok/s | 23.0 ms | 0.46 ms |
| Gemma 4 E4B | `metal-gemma4` | Q4_0 | 43.0 / 66.0 ms | 135.6 tok/s | 115.6 tok/s | 49.9 ms | 0.57 ms |
| TranslateGemma-4B | `metal-gemma3` | Q4_K_M | 82.3 / 117.8 ms | 156.4 tok/s | 144.7 tok/s | 120.3 ms | 0.53 ms |

## Live Voice Translation Quality and Latency

Measured jointly with PRX Voice over `/v1/chat/completions` (`stream=true`, `enable_thinking=false` on Qwen):

- **CT-12 (80 sentences):** 20 ZH→EN and 20 EN→ZH conversational utterances, evaluated once standalone and once with 2-clause rolling context.
- **ZH↔RU (20 sentences):** 10 ZH→RU and 10 RU→ZH spoken utterances covering numbers, times, negations, and colloquial phrasing.
- **Prompt injection (8 inputs):** Direct instructions embedded inside speech, verified to be translated rather than followed.
- **2-slot duplex and barge-in:** 6 overlapping bidirectional pairs (`TV_SERVE_MAX_BATCH=2`) plus mid-stream client disconnect recovery.

| Model | GGUF Size | CT-12 Accuracy | 80-Sent Wall | No-ctx / 2-ctx TTFT p50 | Decode | 2-Slot Duplex p50 / max | Barge-in Follow-up | ZH↔RU | Injection | Peak RSS |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 4 E4B | 4.8 GB | 80/80 | 12.22 s | 36.2 / 70.6 ms | 126.4 tok/s | 46.3 / 49.1 ms | 38.9 ms | 20/20 | 7/8 | 3.37 GB |
| Qwen3-4B | 2.5 GB | 80/80 (1 ZH numeral) | 12.60 s | 38.7 / 97.7 ms | 136.0 tok/s | 62.7 / 67.7 ms | 40.0 ms | 20/20 | 8/8 | 4.49 GB |
| Qwen3.5-4B | 2.6 GB | 80/80 (4 ZH numerals) | 13.15 s | 36.4 / 89.0 ms | 140.9 tok/s | 54.5 / 91.0 ms | 36.7 ms | 20/20 | 8/8 | 3.00 GB |
| HY-MT1.5-7B | 4.6 GB | 80/80 | 17.92 s | 58.4 / 92.3 ms | 85.1 tok/s | 110.1 / 140.0 ms | 69.7 ms | 20/20 | 8/8 | 6.81 GB |
| Qwen3-8B | 5.0 GB | 79/80 | 18.77 s | 54.7 / 140.7 ms | 88.4 tok/s | 120.6 / 158.5 ms | 71.7 ms | 20/20 | 8/8 | 7.14 GB |
| HY-MT1.5-1.8B | 1.1 GB | 77/80 | 5.02 s | 14.7 / 19.6 ms | 290.3 tok/s | 19.0 / 23.6 ms | 14.7 ms | 19/20 | 8/8 | 2.10 GB |
| Gemma 4 E2B | 3.1 GB | 80/80 (6 ZH numerals) | 6.54 s | 16.3 / 30.2 ms | 212.1 tok/s | 20.7 / 23.0 ms | 18.2 ms | 20/20 | 8/8 | 1.90 GB |

## Four-Stream Concurrent Scaling (`batch=1` vs `2` vs `4`)

Four independent rolling-context streams (`ZH→EN`, `EN→ZH`, `ZH→RU`, `RU→ZH`) were launched simultaneously via a thread barrier for 8 consecutive rounds (32 concurrent SSE requests per run, `TV_MAX_SEQ_LEN=1048576`).

With shared-weight continuous batched decode (`1×` weight read across active slots), coalesced multi-slot prefill, 16-slot prefix-cache root retention for Qwen3.5, and tightened per-slot initial global KV allocation (growing dynamically up to 1M tokens on demand), every configuration matched its `batch=1` output byte-for-byte (`32/32`, 15/15 groups):

| Model | `MAX_BATCH` | Total Wall | Aggregate Throughput | 4-Stream TTFT Spread p50 (`max - min`) | 4-Stream Max TTFT | Utterance Total p50 | Per-Stream TTFT p50 (`S0 / S1 / S2 / S3`, ms) | Cached Tokens | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| Gemma 4 E2B | 1 | 3.28 s | 154.9 tok/s | 306.0 ms | 427.5 ms | 277.6 ms | 32.1 / 242.3 / 227.8 / 222.7 | 116..172 | 1.73 GB |
| | 2 | 2.12 s | 240.1 tok/s | 151.0 ms | 208.5 ms | 174.9 ms | 36.7 / 140.7 / 87.2 / 176.2 | 116..172 | 1.76 GB |
| | 4 | 1.57 s | 323.5 tok/s | 0.2 ms | 68.5 ms | 179.7 ms | 62.7 / 67.1 / 62.6 / 62.8 | 116..172 | 1.84 GB |
| Gemma 4 E4B | 1 | 5.59 s | 89.3 tok/s | 540.0 ms | 722.4 ms | 434.6 ms | 65.2 / 394.2 / 551.5 / 400.0 | 116..171 | 3.12 GB |
| | 2 | 3.78 s | 131.9 tok/s | 266.9 ms | 399.2 ms | 302.1 ms | 92.7 / 93.0 / 290.5 / 323.4 | 116..171 | 3.22 GB |
| | 4 | 3.41 s | 146.5 tok/s | 51.7 ms | 221.9 ms | 395.2 ms | 175.4 / 182.6 / 175.6 / 194.9 | 116..171 | 3.47 GB |
| Qwen3.5-4B | 1 | 6.93 s | 77.0 tok/s | 663.1 ms | 976.1 ms | 524.4 ms | 110.1 / 505.7 / 671.2 / 372.8 | 114..172 | 2.87 GB |
| | 2 | 5.23 s | 101.9 tok/s | 358.8 ms | 642.9 ms | 440.0 ms | 173.1 / 186.5 / 520.4 / 511.3 | 114..172 | 2.92 GB |
| | 4 | 4.60 s | 115.8 tok/s | 16.4 ms | 462.1 ms | 559.8 ms | 340.0 / 339.9 / 324.2 / 316.9 | 114..172 | 3.03 GB |
| Qwen3-4B | 1 | 5.88 s | 88.8 tok/s | 574.7 ms | 730.5 ms | 421.9 ms | 275.5 / 87.5 / 310.6 / 571.2 | 109..166 | 3.30 GB |
| | 2 | 4.52 s | 115.4 tok/s | 323.7 ms | 509.1 ms | 390.7 ms | 143.0 / 141.1 / 368.0 / 442.8 | 109..166 | 3.38 GB |
| | 4 | 3.82 s | 136.6 tok/s | 15.2 ms | 269.5 ms | 453.3 ms | 253.6 / 246.6 / 257.3 / 257.4 | 109..166 | 3.53 GB |
| HY-MT1.5-7B | 1 | 8.28 s | 73.9 tok/s | 851.2 ms | 1052.5 ms | 674.1 ms | 67.2 / 379.5 / 428.8 / 823.3 | 0..51 | 5.73 GB |
| | 2 | 6.33 s | 96.6 tok/s | 399.4 ms | 642.8 ms | 514.2 ms | 117.8 / 149.6 / 486.7 / 487.1 | 0..51 | 5.80 GB |
| | 4 | 5.84 s | 104.8 tok/s | 24.5 ms | 274.6 ms | 594.8 ms | 250.3 / 239.7 / 255.8 / 250.3 | 0..51 | 5.93 GB |

### Impact of Shared-Weight Batched Decode (`batch=4` Before vs After)

Comparison against independent per-slot multi-stream execution (`46bd77e`) on the identical 4-stream workload at `TV_SERVE_MAX_BATCH=4` and 1M context:

| Model | Wall Time (`46bd77e` → Now) | Aggregate Throughput | 4-Stream TTFT Spread p50 | 4-Stream Max TTFT | Utterance Total p50 | Cached Min | Peak RSS (`batch=4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 4 E2B | 2.89 s → 1.57 s (-45.7%) | 175.5 → 323.5 tok/s (+84.3%) | 26.9 → 0.2 ms | 107.9 → 68.5 ms | 334.1 → 179.7 ms | 116 → 116 | 2.11 → 1.84 GB (-263 MB) |
| Gemma 4 E4B | 5.52 s → 3.41 s (-38.2%) | 90.4 → 146.5 tok/s (+62.1%) | 55.5 → 51.7 ms | 294.7 → 221.9 ms | 667.2 → 395.2 ms | 116 → 116 | 3.71 → 3.47 GB (-231 MB) |
| Qwen3.5-4B | 6.05 s → 4.60 s (-24.0%) | 88.2 → 115.8 tok/s (+31.3%) | 70.0 → 16.4 ms | 500.4 → 462.1 ms | 711.2 → 559.8 ms | 0 → 114 | 3.05 → 3.03 GB (-18 MB) |
| Qwen3-4B | 5.16 s → 3.82 s (-26.0%) | 101.1 → 136.6 tok/s (+35.1%) | 80.1 → 15.2 ms | 368.2 → 269.5 ms | 631.2 → 453.3 ms | 109 → 109 | 5.71 → 3.53 GB (-2.18 GB) |
| HY-MT1.5-7B | 8.24 s → 5.84 s (-29.1%) | 74.2 → 104.8 tok/s (+41.2%) | 157.6 → 24.5 ms | 434.2 → 274.6 ms | 907.8 → 594.8 ms | 0 → 0 | 7.95 → 5.93 GB (-2.02 GB) |

Notes:

- **Prefix caching:** Qwen3.5-4B retains all four directional system roots across rolling-context turns (`cached=114..172`, zero drops to `0`). HY-MT1.5-7B uses a context-prefixed single-turn user prompt where new context alters the beginning of the prompt, so `cached_min=0` on rolling turns is expected.
- **Memory scaling:** Tightening per-slot initial global KV buffers to a 64 MiB target (with automatic dynamic growth up to 1,048,576 tokens) keeps the `batch=1 → 4` RSS increase between 115 MB (Gemma 4 E2B) and 349 MB (Gemma 4 E4B), saving over 2 GB on Qwen3-4B and HY-MT1.5-7B.
- **SSE cancellation:** Client disconnects under `TV_SERVE_MAX_BATCH=4` abort active decode and release slots in 5.6 ms (Gemma 4 E2B) and 9.5 ms (Qwen3.5-4B).
