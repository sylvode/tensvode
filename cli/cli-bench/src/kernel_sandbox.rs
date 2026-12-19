//! Restricted generated-kernel ABI sandbox & trusted verifier rebuild contract (`U24`, `kernel-provenance.json`).
//!
//! Enforces strict fail-closed isolation:
//! - Only approved Block ABI symbols & sandbox source roots are accepted.
//! - Out-of-scope file edits, toolchain drift, unreviewed resident-pool injection, and execution
//!   timeouts are rejected unconditionally.
//! - Promotion requires exact digest parity with a trusted independent verifier rebuild.

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

/// Approved Block ABI contract symbols permitted inside generated-kernel sandboxes (`U24`).
pub const APPROVED_BLOCK_ABI_SYMBOLS: [&str; 4] = [
    "tv_block_rmsnorm_v1",
    "tv_block_gqa_splitkv_v1",
    "tv_block_swiglu_v1",
    "tv_block_moe_combine_v1",
];

/// Provenance record submitted by a generated-kernel build (`U24`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedKernelSubmission {
    pub candidate_id: String,
    pub entry_symbol: String,
    pub touched_files: Vec<String>,
    pub toolchain_id: String,
    pub isolated_gpu_process: bool,
    pub verifier_rebuilt_digest: Option<String>,
    pub submitted_ptx_digest: String,
    pub reviewed_for_resident_pool: bool,
    pub compile_elapsed_ms: u64,
    pub run_elapsed_ms: u64,
}

/// Governance policy for restricted generated-kernel sandboxes (`U24`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelSandboxPolicy {
    pub allow_generated_code: bool,
    pub allowed_source_prefix: String,
    pub expected_toolchain_id: String,
    pub max_compile_ms: u64,
    pub max_run_ms: u64,
}

impl Default for KernelSandboxPolicy {
    fn default() -> Self {
        Self {
            allow_generated_code: false,
            allowed_source_prefix: "sandbox/kernels/".to_string(),
            expected_toolchain_id: "nvrtc-12.6".to_string(),
            max_compile_ms: 30_000,
            max_run_ms: 10_000,
        }
    }
}

/// Validates a generated-kernel submission against ABI, path, toolchain, timeout, and verifier
/// rebuild rules (`U24`).
pub fn verify_generated_kernel_submission(
    sub: &GeneratedKernelSubmission,
    policy: &KernelSandboxPolicy,
) -> CoreResult<()> {
    if !policy.allow_generated_code {
        return Err(CoreError::Config(
            "generated kernels are disabled by default (allow_generated_code=false)",
        ));
    }
    if !APPROVED_BLOCK_ABI_SYMBOLS.contains(&sub.entry_symbol.as_str()) {
        return Err(CoreError::Config(
            "generated kernel entry_symbol is outside the approved Block ABI whitelist",
        ));
    }
    if sub.touched_files.is_empty() {
        return Err(CoreError::Config(
            "generated kernel submission must declare touched_files",
        ));
    }
    for path in &sub.touched_files {
        if path.contains("..") || !path.starts_with(&policy.allowed_source_prefix) {
            return Err(CoreError::ArtifactVerify(
                "out-of-scope file edit rejected by generated-kernel sandbox",
            ));
        }
    }
    if sub.toolchain_id != policy.expected_toolchain_id {
        return Err(CoreError::ArtifactVerify(
            "toolchain drift rejected by generated-kernel sandbox",
        ));
    }
    if !sub.isolated_gpu_process {
        return Err(CoreError::Config(
            "generated kernel must execute in an isolated GPU trial process",
        ));
    }
    if sub.compile_elapsed_ms > policy.max_compile_ms || sub.run_elapsed_ms > policy.max_run_ms {
        return Err(CoreError::ResourceExhausted(
            "generated kernel compile or execution exceeded sandbox timeout",
        ));
    }
    let Some(rebuilt) = sub.verifier_rebuilt_digest.as_deref() else {
        return Err(CoreError::ArtifactVerify(
            "generated kernel missing trusted verifier rebuild digest",
        ));
    };
    if rebuilt != sub.submitted_ptx_digest {
        return Err(CoreError::ArtifactVerify(
            "generated kernel submitted PTX digest does not match trusted verifier rebuild",
        ));
    }
    if !sub.reviewed_for_resident_pool {
        return Err(CoreError::ArtifactVerify(
            "unreviewed generated kernel refused entry into resident kernel pool",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn valid_sub() -> GeneratedKernelSubmission {
        GeneratedKernelSubmission {
            candidate_id: "gk_01".to_string(),
            entry_symbol: "tv_block_gqa_splitkv_v1".to_string(),
            touched_files: vec!["sandbox/kernels/gqa_v1.cu".to_string()],
            toolchain_id: "nvrtc-12.6".to_string(),
            isolated_gpu_process: true,
            verifier_rebuilt_digest: Some("sha256_abc".to_string()),
            submitted_ptx_digest: "sha256_abc".to_string(),
            reviewed_for_resident_pool: true,
            compile_elapsed_ms: 1_200,
            run_elapsed_ms: 450,
        }
    }

    #[test]
    fn u24_rejects_default_off_out_of_scope_toolchain_drift_unreviewed_and_timeout() {
        let sub = valid_sub();
        // Default policy has allow_generated_code=false -> rejected.
        assert!(verify_generated_kernel_submission(&sub, &KernelSandboxPolicy::default()).is_err());

        let policy = KernelSandboxPolicy {
            allow_generated_code: true,
            ..KernelSandboxPolicy::default()
        };
        verify_generated_kernel_submission(&sub, &policy).unwrap();

        // Out-of-scope edit rejected.
        let mut oos = sub.clone();
        oos.touched_files
            .push("cuda/cuda-kernels/src/cuda_ds41.rs".into());
        assert!(verify_generated_kernel_submission(&oos, &policy).is_err());

        // Toolchain drift rejected.
        let mut tc = sub.clone();
        tc.toolchain_id = "nvrtc-12.4".into();
        assert!(verify_generated_kernel_submission(&tc, &policy).is_err());

        // Unreviewed resident pool injection rejected.
        let mut unrev = sub.clone();
        unrev.reviewed_for_resident_pool = false;
        assert!(verify_generated_kernel_submission(&unrev, &policy).is_err());

        // Timeout rejected.
        let mut to = sub.clone();
        to.run_elapsed_ms = 99_999;
        assert!(verify_generated_kernel_submission(&to, &policy).is_err());

        // Verifier rebuild digest mismatch rejected.
        let mut mm = sub;
        mm.verifier_rebuilt_digest = Some("sha256_tampered".into());
        assert!(verify_generated_kernel_submission(&mm, &policy).is_err());
    }
}
