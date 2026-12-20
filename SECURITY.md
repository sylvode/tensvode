# Security Policy

## Supported Versions

Security fixes are maintained on the `main` branch and included in tagged releases.

| Version | Supported |
| :--- | :--- |
| `0.6.x` | Yes |
| `< 0.6.0` | No |

## Architectural Security Guarantees

Tensvode is designed with memory safety and multi-tenant isolation as non-negotiable invariants:

- Workspace-wide `unsafe_code = "deny"`, `unwrap_used = "deny"`, and `expect_used = "deny"`, with narrow, audited `// SAFETY:` exemptions limited strictly to SIMD intrinsics, dynamic driver FFI, OS sealing syscalls, and C ABI boundaries.
- Multi-tenant `IsolationDomainId` enforcement across KV prefix caches, NVMe SSD persistence, and concurrent decode slots, with deterministic memory zeroization on eviction and cross-domain reuse.
- Optional ChaCha20-Poly1305 AEAD encryption with branch-commitment AAD binding and HKDF-SHA256 subkey rotation for persisted KV slabs (`TV_QWEN4_SSD_ENCRYPT=1`).
- Zero unsealed `mmap` loading of untrusted artifacts; `memfd` mappings require verified kernel seals (`WRITE | GROW | SHRINK | SEAL`) and post-seal SHA-256 verification.
- Strict separation between in-process evaluation (`EvalInspectionApi`) and HTTP server routes, with fail-closed HTTP request body size limits (`413 Payload Too Large`).

## Licensing Scope

Tensvode source code and binaries in this repository are licensed under the **Apache License, Version 2.0** (`Apache-2.0`). Third-party model weights, tokenizers, datasets, and generated outputs remain subject to their respective upstream licenses and terms of use; Apache-2.0 applies only to Tensvode itself.

## Reporting a Vulnerability

Please do not open public GitHub issues for suspected security vulnerabilities.

Report vulnerabilities privately to **soc@sylvode.org** (aligned with `https://sylvode.org/.well-known/security.txt`) with:

1. A clear description of the issue and affected crate(s) or endpoint(s).
2. Minimal reproduction steps or proof-of-concept input.
3. Expected vs. observed behavior and potential impact.

We acknowledge security reports within 48 hours and coordinate disclosure once a fix is ready.
