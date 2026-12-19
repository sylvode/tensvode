//! `tensvode-bench-tensor` — `i128` strided-view boundary & $O(D\log D)$ write-dominance check,
//! tensor slicing, and `RaggedBatchDesc` layout validation overhead benchmark.

use std::time::Instant;
use tensvode_bench_core::{LatencySummaryUs, summarize_latencies_us};
use tensvode_core_error::CoreResult;
use tensvode_core_shape::{DenseViewSpec, RaggedBatchDesc, Shape, Strides, WriteOverlapStatus};

#[derive(Clone, Debug, PartialEq)]
pub struct TensorLayoutBenchReport {
    pub valid_views_checked: usize,
    pub rejected_overlapping_views: usize,
    pub confirmed_overlap_views: usize,
    pub conservative_rejected_views: usize,
    pub false_accepts: usize,
    pub view_check_latency: LatencySummaryUs,
    pub ragged_pack_latency: LatencySummaryUs,
}

#[must_use]
pub fn run_view_validation_iterations(iters: usize) -> usize {
    let mut ok = 0_usize;
    for _ in 0..iters {
        if let (Ok(sh), Ok(st)) = (Shape::new(&[16, 32]), Strides::new(&[32, 1])) {
            if DenseViewSpec::validate(sh, st, 0, 4, 4, 4096, true).is_ok() {
                ok += 1;
            }
        }
    }
    ok
}

pub fn bench_tensor_view_and_ragged_checks(rounds: usize) -> CoreResult<TensorLayoutBenchReport> {
    let r = rounds.max(4);
    let mut view_samples = Vec::with_capacity(r);
    let mut valid_views_checked = 0;
    let mut rejected_overlapping_views = 0;
    let mut confirmed_overlap_views = 0;
    let mut conservative_rejected_views = 0;
    let mut false_accepts = 0;

    let sh_ok = Shape::new(&[8, 16, 32])?;
    let st_ok = Strides::new(&[512, 32, 1])?;
    let sh_alias = Shape::new(&[3, 3])?;
    let st_alias = Strides::new(&[2, 1])?;
    // Non-overlapping coprime strides `[3, 2]` with shape `[2, 2]` -> fails fast dominance (conservative reject).
    let sh_unproven = Shape::new(&[2, 2])?;
    let st_unproven = Strides::new(&[3, 2])?;

    for _ in 0..r {
        let t0 = Instant::now();
        if DenseViewSpec::validate(sh_ok, st_ok, 0, 4, 4, 32_768, true).is_ok() {
            valid_views_checked += 1;
        }
        match DenseViewSpec::check_stride_dominance_checked(
            sh_alias.as_slice(),
            st_alias.as_slice(),
        )? {
            WriteOverlapStatus::ConfirmedOverlap { .. } => {
                confirmed_overlap_views += 1;
                if DenseViewSpec::validate(sh_alias, st_alias, 0, 4, 4, 64, true).is_err() {
                    rejected_overlapping_views += 1;
                } else {
                    false_accepts += 1;
                }
            }
            WriteOverlapStatus::ProvenDisjoint => false_accepts += 1,
            WriteOverlapStatus::UnprovenConservativeReject { .. } => {
                conservative_rejected_views += 1;
            }
        }
        if matches!(
            DenseViewSpec::check_stride_dominance_checked(
                sh_unproven.as_slice(),
                st_unproven.as_slice()
            )?,
            WriteOverlapStatus::UnprovenConservativeReject { .. }
        ) {
            conservative_rejected_views += 1;
        }
        view_samples.push(t0.elapsed().as_micros().max(1) as u64);
    }

    let seqlens = [17_u32, 64, 129, 3, 48, 255, 12, 91];
    let starts = vec![0_u32; seqlens.len()];
    let mut ragged_samples = Vec::with_capacity(r);
    for epoch in 0..r {
        let t0 = Instant::now();
        let _ = RaggedBatchDesc::validate_new(epoch as u64, &seqlens, starts.clone(), 2048, true)?;
        ragged_samples.push(t0.elapsed().as_micros().max(1) as u64);
    }

    Ok(TensorLayoutBenchReport {
        valid_views_checked,
        rejected_overlapping_views,
        confirmed_overlap_views,
        conservative_rejected_views,
        false_accepts,
        view_check_latency: summarize_latencies_us(&view_samples),
        ragged_pack_latency: summarize_latencies_us(&ragged_samples),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn benchmarks_strided_dominance_and_ragged_validation() {
        assert_eq!(run_view_validation_iterations(8), 8);
        let rep = bench_tensor_view_and_ragged_checks(6).unwrap();
        assert_eq!(rep.valid_views_checked, 6);
        assert_eq!(rep.rejected_overlapping_views, 6);
        assert_eq!(rep.confirmed_overlap_views, 6);
        assert_eq!(rep.conservative_rejected_views, 6);
        assert_eq!(rep.false_accepts, 0);
    }
}
