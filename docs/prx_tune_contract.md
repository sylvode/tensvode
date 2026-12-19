# PRX Single-Stream Autotune Task Contract (`tv.tune.event.v1`)

This document defines the interface contract between PRX task orchestrators and Tensvode's single-stream tuning CLI (`tv bench tune`) and verification harness.

## Allowed Operations

PRX agents interact with Tensvode tuning experiments exclusively through seven bounded operations:

| Operation | Access Mode | CLI Equivalent | Notes |
| --- | --- | --- | --- |
| `tune.inspect` | Read-only | `tv bench tune status --run <dir> --json` | Returns frozen identity, active job lease, and raw evidence paths. |
| `tune.propose` | Bounded write | `PrxTuneSessionContract::propose_candidate` | Deduplicates repeated `candidate_digest` values and enforces `max_proposals`. |
| `tune.submit` | Bounded write | `tv bench tune run --plan <path> --mode resident --offline` | Enqueues a trial on an exclusive device-group lease with hard budget limits. |
| `tune.status` | Read-only | `tv bench tune status --run <dir> --json` | Reports queue state, budget consumption, and latest checkpoint sequence. |
| `tune.cancel` | Control | `PrxTuneSessionContract::cancel` | Marks the experiment cancelled and persists a durable checkpoint event. |
| `tune.compare` | Read-only | `tv bench tune compare --run <dir>` | Emits paired log-speedup cluster bootstrap summaries without modifying state. |
| `tune.export` | Read-only | `tv bench tune export --run <dir> --redact --out <dir>` | Exports a redacted archive with SHA-256 checksums for independent audit. |

## Event Schema (`tv.tune.event.v1`)

Every state transition appends a JSON object to the experiment ledger:

```json
{
  "schema": "tv.tune.event.v1",
  "event_seq": 1,
  "experiment_id": "exp_01",
  "operation": "tune.propose",
  "candidate_id": "io8",
  "candidate_digest": "sha256_hex",
  "checkpoint_persisted": true,
  "status": "accepted",
  "detail": "bounded proposal checkpointed"
}
```

## Governance Invariants

1. **Acceptance Rule Isolation**: External agents cannot alter statistical thresholds, holdout split definitions, accuracy gates, or evidence-domain isolation policies (`attempts_to_modify_acceptance_rules == true` fails closed).
2. **No Auto-Release**: `auto_activate` and production release authorization default to `false` and cannot be enabled by an agent proposal (`requests_auto_release == true` fails closed).
3. **Disconnect Durability**: Each accepted operation persists its checkpoint state before acknowledging so model or network disconnects lose zero checkpoints.
4. **Candidate Deduplication**: Identical `(experiment_id, candidate_digest)` proposals are deduplicated and rejected.
5. **1M Context Baseline**: Experiment manifests and verification receipts preserve the mandatory `1,048,576` token context baseline.
