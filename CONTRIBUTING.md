# Contributing to Tensvode

Thank you for your interest in contributing to Tensvode (`https://github.com/sylvode/tensvode`).

## Development Prerequisites

- Rust toolchain `1.100.1` (pinned in `rust-toolchain.toml`, Edition `2024`)
- Python 3 (for repository policy and architecture verification scripts)
- Optional hardware backends are dynamically loaded at runtime; no CUDA, ROCm, CANN, Level Zero, or Android SDK is required to compile and test the workspace.

## Engineering Standards

Every pull request must satisfy all automated repository gates:

1. **Workspace Lints**: `unsafe_code = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"` (unit tests may allow `unwrap_used`). Any FFI or SIMD `unsafe` block must carry an explicit `// SAFETY:` justification.
2. **Source File Limits**: Every source file must stay strictly under 2,000 lines and use LF line endings.
3. **Architecture DAG**: Crate dependencies must respect the subsystem layering enforced by `scripts/check_dep_dag.py` and `scripts/oracle.py`.
4. **Zero-SDK Compilation**: `--no-default-features` must compile and pass all tests on clean hosts without vendor SDKs.
5. **Apple Silicon Compatibility**: Metal Shading Language (MSL) kernels must target Metal 2.4/3.0 without Apple9-only instructions so both M2-series and M5-series hardware run cleanly.
6. **Language**: All code, comments, documentation, and commit messages in this repository must be in English.

## Local Verification Commands

Run these checks before opening a pull request:

```bash
python3 scripts/check_source_limits.py
python3 scripts/check_dep_dag.py
python3 scripts/oracle.py
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --no-default-features -- -D warnings
cargo test --workspace --locked --no-default-features
```

On Apple Silicon macOS:

```bash
cargo clippy -p tensvode-metal-core -p tensvode-engine-builder -p tensvode-cli-core --all-targets --locked --no-default-features --features "cpu metal" -- -D warnings
cargo test -p tensvode-metal-kernels -p tensvode-metal-core -p tensvode-engine-builder --locked --no-default-features --features "cpu metal"
```

## Licensing

By submitting a contribution, you agree that your contribution is licensed under the Apache License, Version 2.0 (`LICENSE`).
