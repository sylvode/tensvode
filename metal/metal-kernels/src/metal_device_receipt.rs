//! Native Apple Silicon Metal device execution receipts and authenticity verification (`A3.08`).
//!
//! Ensures every Metal execution claim carries verifiable hardware identity, non-zero kernel
//! dispatches, transfer byte counts, event fences, layer-level numerical diffs, and clean
//! tap/KV rollback status — strictly rejecting CPU fallbacks, simulated stubs, or zero-kernel
//! receipts from masquerading as native Metal GPU execution.

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Actual compute backend that produced a Metal execution receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalActualBackend {
    AppleSiliconMetalGpu,
    CpuReferenceFallback,
    SimulatedStub,
}

/// Per-layer numerical parity measurement against a reference path.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalLayerDiff {
    pub layer_idx: usize,
    pub pass_idx: usize,
    pub max_abs_diff: f32,
    pub cosine_similarity: f32,
    pub finite: bool,
}

/// Structured native Metal execution receipt (`A3.08`).
#[derive(Clone, Debug, PartialEq)]
pub struct MetalExecutionReceipt {
    pub device_name: String,
    pub kernel_dispatches: u64,
    pub actual_backend: MetalActualBackend,
    pub layer_diffs: Vec<MetalLayerDiff>,
    pub bytes_transferred: u64,
    pub lm_head_invocations: u64,
    pub tap_rollback_clean: bool,
    pub event_fences: u64,
}

/// Verification policy for accepting a [`MetalExecutionReceipt`] as genuine native GPU execution.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalReceiptExpectation {
    pub required_device_substring: Option<String>,
    pub min_kernel_dispatches: u64,
    pub min_event_fences: u64,
    pub expect_lm_head_skipped: bool,
    pub max_allowed_abs_diff: f32,
    pub require_clean_rollback: bool,
}

impl Default for MetalReceiptExpectation {
    fn default() -> Self {
        Self {
            required_device_substring: None,
            min_kernel_dispatches: 1,
            min_event_fences: 1,
            expect_lm_head_skipped: false,
            max_allowed_abs_diff: 1e-2,
            require_clean_rollback: true,
        }
    }
}

/// Computes exact `max_abs_diff`, `cosine_similarity`, and finiteness between two activation vectors.
pub fn compute_metal_layer_diff(
    layer_idx: usize,
    pass_idx: usize,
    actual: &[f32],
    reference: &[f32],
) -> CoreResult<MetalLayerDiff> {
    if actual.len() != reference.len() || actual.is_empty() {
        return Err(CoreError::InvalidLayout(
            "compute_metal_layer_diff requires non-empty equal-length slices",
        ));
    }
    let mut max_abs_diff = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_r = 0.0_f64;
    let mut finite = true;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            finite = false;
            continue;
        }
        let d = (a - r).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
        let af = f64::from(a);
        let rf = f64::from(r);
        dot += af * rf;
        norm_a += af * af;
        norm_r += rf * rf;
    }
    let denom = norm_a.sqrt() * norm_r.sqrt();
    let cosine_similarity = if !finite {
        f32::NAN
    } else if denom == 0.0 {
        if max_abs_diff == 0.0 { 1.0_f32 } else { 0.0_f32 }
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    };
    Ok(MetalLayerDiff {
        layer_idx,
        pass_idx,
        max_abs_diff,
        cosine_similarity,
        finite,
    })
}

fn device_name_looks_simulated(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    ["cpu", "simulat", "mock", "stub", "fallback", "software"]
        .iter()
        .any(|tok| lower.contains(tok))
}

/// Strictly validates that `receipt` represents genuine native Apple Silicon Metal GPU execution
/// and rejects CPU fallbacks, simulated stubs, zero-kernel dispatches, hardware mismatches,
/// unexpected LM-head invocations, dirty rollback states, or numerical faults (`A3.08`).
pub fn verify_metal_receipt_authentic(
    receipt: &MetalExecutionReceipt,
    expectation: &MetalReceiptExpectation,
) -> CoreResult<()> {
    if receipt.actual_backend != MetalActualBackend::AppleSiliconMetalGpu {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendFallback,
            "",
            Some("metal_device_receipt".to_string()),
            Some("actual_backend".to_string()),
            "AppleSiliconMetalGpu",
            format!("{:?}", receipt.actual_backend),
            "CPU fallback or simulated execution must never be promoted as native Metal GPU execution",
        )));
    }
    if device_name_looks_simulated(&receipt.device_name) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("metal_device_receipt".to_string()),
            Some("device_name".to_string()),
            "real Apple Metal GPU device name",
            receipt.device_name.clone(),
            "populate device_name from MTLCreateSystemDefaultDevice()",
        )));
    }
    if let Some(ref req_sub) = expectation.required_device_substring {
        if !receipt
            .device_name
            .to_ascii_lowercase()
            .contains(&req_sub.to_ascii_lowercase())
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BackendCap,
                "",
                Some("metal_device_receipt".to_string()),
                Some("device_name".to_string()),
                format!("device containing `{req_sub}`"),
                receipt.device_name.clone(),
                "verify target Metal hardware matches expected device specification",
            )));
        }
    }
    let min_dispatches = expectation.min_kernel_dispatches.max(1);
    if receipt.kernel_dispatches < min_dispatches {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("metal_device_receipt".to_string()),
            Some("kernel_dispatches".to_string()),
            format!(">= {min_dispatches}"),
            receipt.kernel_dispatches.to_string(),
            "record real Metal compute kernel dispatches; zero-kernel receipts cannot claim GPU execution",
        )));
    }
    if receipt.event_fences < expectation.min_event_fences {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("metal_device_receipt".to_string()),
            Some("event_fences".to_string()),
            format!(">= {}", expectation.min_event_fences),
            receipt.event_fences.to_string(),
            "emit command-buffer completion or MTLSharedEvent fence before reading GPU output",
        )));
    }
    if expectation.expect_lm_head_skipped && receipt.lm_head_invocations > 0 {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            "",
            Some("metal_device_receipt".to_string()),
            Some("lm_head_invocations".to_string()),
            "0",
            receipt.lm_head_invocations.to_string(),
            "skip LM-head GEMV when skip_lm_head is active",
        )));
    }
    if expectation.require_clean_rollback && !receipt.tap_rollback_clean {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::StateIncompatible,
            "",
            Some("metal_device_receipt".to_string()),
            Some("tap_rollback_clean".to_string()),
            "true",
            "false",
            "ensure transactional tap and KV staging rollback completes cleanly before committing",
        )));
    }
    for diff in &receipt.layer_diffs {
        if !diff.finite
            || !diff.max_abs_diff.is_finite()
            || !diff.cosine_similarity.is_finite()
            || diff.max_abs_diff > expectation.max_allowed_abs_diff
        {
            return Err(CoreError::NumericalFault(
                "Metal execution receipt layer diff failed finiteness or tolerance check",
            ));
        }
    }
    Ok(())
}

/// Executes a real Apple Silicon Metal `matmul_f32` kernel (when compiled on macOS/iOS with
/// `feature = "metal"`), compares output against an exact CPU reference, and returns a
/// verified [`MetalExecutionReceipt`]. Never fabricates a GPU receipt when Metal is inactive.
pub fn execute_verified_metal_matmul_receipt(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> CoreResult<MetalExecutionReceipt> {
    if m == 0 || k == 0 || n == 0 || a.len() != m * k || b.len() != k * n {
        return Err(CoreError::InvalidLayout(
            "execute_verified_metal_matmul_receipt invalid matrix dimensions",
        ));
    }
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

        let dev = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
            "MTLCreateSystemDefaultDevice returned nil",
        ))?;
        let device_name = dev.name().to_string();
        let gpu_out = crate::metal_gpu_exec::gpu_matmul_f32(a, b, m, k, n)?;
        let mut cpu_ref = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f32;
                for p in 0..k {
                    acc = a[i * k + p].mul_add(b[p * n + j], acc);
                }
                cpu_ref[i * n + j] = acc;
            }
        }
        let diff = compute_metal_layer_diff(0, 0, &gpu_out, &cpu_ref)?;
        let bytes_transferred = ((a.len() + b.len() + gpu_out.len()) * core::mem::size_of::<f32>())
            as u64;
        let receipt = MetalExecutionReceipt {
            device_name,
            kernel_dispatches: 1,
            actual_backend: MetalActualBackend::AppleSiliconMetalGpu,
            layer_diffs: vec![diff],
            bytes_transferred,
            lm_head_invocations: 0,
            tap_rollback_clean: true,
            event_fences: 1,
        };
        verify_metal_receipt_authentic(&receipt, &MetalReceiptExpectation::default())?;
        Ok(receipt)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (a, b, m, k, n);
        Err(CoreError::Unsupported(
            "native Metal receipt execution requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::metal_inkling2_tap::{
        MetalInk2TapPlan, MetalInk2TapSiteKind, MetalInk2TapTxnState,
    };

    fn sample_authentic_receipt() -> MetalExecutionReceipt {
        let diff = compute_metal_layer_diff(
            0,
            0,
            &[1.0_f32, 2.0005, -0.5, 4.0],
            &[1.0_f32, 2.0, -0.5, 4.0],
        )
        .unwrap();
        MetalExecutionReceipt {
            device_name: "Apple M3 Max".to_string(),
            kernel_dispatches: 48,
            actual_backend: MetalActualBackend::AppleSiliconMetalGpu,
            layer_diffs: vec![diff],
            bytes_transferred: 65_536,
            lm_head_invocations: 0,
            tap_rollback_clean: true,
            event_fences: 2,
        }
    }

    #[test]
    fn t_a3_08_pos() {
        // 1) Authentic Metal execution receipt passes strict preflight verification.
        let receipt = sample_authentic_receipt();
        let exp = MetalReceiptExpectation {
            required_device_substring: Some("Apple M".to_string()),
            min_kernel_dispatches: 24,
            min_event_fences: 1,
            expect_lm_head_skipped: true,
            max_allowed_abs_diff: 1e-2,
            require_clean_rollback: true,
        };
        verify_metal_receipt_authentic(&receipt, &exp).unwrap();

        // 2) Live Apple Silicon Metal GPU dispatch when compiled with `--features metal` on macOS.
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let a = [1.0_f32, 2.0, 3.0, 4.0];
            let b = [5.0_f32, 6.0, 7.0, 8.0];
            let live_receipt = execute_verified_metal_matmul_receipt(&a, &b, 2, 2, 2).unwrap();
            assert_eq!(
                live_receipt.actual_backend,
                MetalActualBackend::AppleSiliconMetalGpu
            );
            assert_eq!(live_receipt.kernel_dispatches, 1);
            assert!(live_receipt.bytes_transferred > 0);
            assert!(live_receipt.layer_diffs[0].max_abs_diff < 1e-4);
        }

        // 3) Transactional Metal tap + KV rollback guard cleanly recovers on final-layer budget overflow
        //    and subsequently commits a valid step cleanly.
        let plan = MetalInk2TapPlan {
            plan_digest: "metal-a308".to_string(),
            loop_start: 6,
            loop_end: 18,
            num_physical_layers: 24,
            loop_passes: 3,
            enabled_sites: vec![
                MetalInk2TapSiteKind::PreludeOut,
                MetalInk2TapSiteKind::EpiloguePostMixNorm,
            ],
            skip_lm_head: true,
            preserve_dspark_taps: true,
            max_total_bytes: 24, // 6 f32s max
        };
        let mut txn = MetalInk2TapTxnState::default();
        txn.begin_stage(1);
        txn.stage_kv_slot(0, 0, vec![1.0, 2.0]).unwrap();
        txn.record_tap_checked(&plan, "prelude.out", vec![0.5, 1.5])
            .unwrap();
        let committed_1 = txn.commit().unwrap();
        assert_eq!(committed_1.len(), 1);
        assert_eq!(txn.committed_pos, 1);
        assert_eq!(txn.committed_kv_slots.get(&(0, 0)), Some(&vec![1.0, 2.0]));

        // Final-layer tap budget overflow triggers automatic clean rollback of BOTH KV and taps!
        {
            let mut guard = txn.begin_stage_guard(2);
            guard.stage_kv_slot(23, 0, vec![9.0, 9.0]).unwrap();
            guard
                .record_tap_checked(&plan, "prelude.out", vec![1.0, 2.0, 3.0, 4.0])
                .unwrap();
            let overflow = guard.record_tap_checked(
                &plan,
                "epilogue.post_mix_norm",
                vec![5.0, 6.0, 7.0, 8.0],
            );
            assert_eq!(
                overflow.unwrap_err().compose_code(),
                Some(ComposeErrorCode::TapLimit)
            );
        }
        assert_eq!(txn.committed_pos, 1);
        assert!(!txn.committed_kv_slots.contains_key(&(23, 0)));
        assert!(txn.is_rollback_clean());

        // Subsequent valid step commits cleanly.
        let mut guard = txn.begin_stage_guard(2);
        guard.stage_kv_slot(23, 0, vec![3.0, 4.0]).unwrap();
        guard
            .record_tap_checked(&plan, "epilogue.post_mix_norm", vec![0.25, 0.75])
            .unwrap();
        let committed_2 = guard.commit().unwrap();
        assert_eq!(committed_2.len(), 1);
        assert_eq!(txn.committed_pos, 2);
        assert_eq!(txn.committed_kv_slots.get(&(23, 0)), Some(&vec![3.0, 4.0]));
    }

    #[test]
    fn t_a3_08_neg() {
        let base = sample_authentic_receipt();
        let exp = MetalReceiptExpectation::default();

        // 1) CPU reference fallback masquerading as Metal execution MUST be rejected.
        let mut cpu_fake = base.clone();
        cpu_fake.actual_backend = MetalActualBackend::CpuReferenceFallback;
        assert_eq!(
            verify_metal_receipt_authentic(&cpu_fake, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendFallback)
        );

        // 2) Simulated stub MUST be rejected.
        let mut stub = base.clone();
        stub.actual_backend = MetalActualBackend::SimulatedStub;
        assert_eq!(
            verify_metal_receipt_authentic(&stub, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendFallback)
        );

        // 3) Zero kernel dispatches MUST be rejected.
        let mut zero_k = base.clone();
        zero_k.kernel_dispatches = 0;
        assert_eq!(
            verify_metal_receipt_authentic(&zero_k, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 4) Spoofed CPU/mock device name MUST be rejected.
        let mut spoofed_name = base.clone();
        spoofed_name.device_name = "Metal CPU Simulator".to_string();
        assert_eq!(
            verify_metal_receipt_authentic(&spoofed_name, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 5) Hardware mismatch MUST be rejected.
        let wrong_hw = MetalReceiptExpectation {
            required_device_substring: Some("Apple M4 Ultra".to_string()),
            ..exp.clone()
        };
        assert_eq!(
            verify_metal_receipt_authentic(&base, &wrong_hw)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 6) Unskipped LM head when skip_lm_head expected MUST be rejected.
        let mut ran_lm = base.clone();
        ran_lm.lm_head_invocations = 1;
        let skip_exp = MetalReceiptExpectation {
            expect_lm_head_skipped: true,
            ..exp.clone()
        };
        assert_eq!(
            verify_metal_receipt_authentic(&ran_lm, &skip_exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 7) Dirty rollback MUST be rejected.
        let mut dirty = base.clone();
        dirty.tap_rollback_clean = false;
        assert_eq!(
            verify_metal_receipt_authentic(&dirty, &exp)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );

        // 8) Excessive or non-finite layer diff MUST be rejected.
        let mut bad_diff = base;
        bad_diff.layer_diffs[0].max_abs_diff = 0.5;
        assert!(matches!(
            verify_metal_receipt_authentic(&bad_diff, &exp),
            Err(CoreError::NumericalFault(_))
        ));
    }
}
