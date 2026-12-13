//! `tensvode-trainer-profiler` — Step phase latency breakdown (`forward`, `backward`, `comm`, `optim`),
//! tokens/sec throughput, MFU (`6 * N * T / dt`) calculator, and bottleneck classifier.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepTimingUs {
    pub forward_us: u64,
    pub backward_us: u64,
    pub comm_us: u64,
    pub optim_us: u64,
}

impl StepTimingUs {
    #[must_use]
    pub const fn total_us(&self) -> u64 {
        self.forward_us
            .saturating_add(self.backward_us)
            .saturating_add(self.comm_us)
            .saturating_add(self.optim_us)
    }

    #[must_use]
    pub fn comm_fraction(&self) -> f64 {
        let tot = self.total_us();
        if tot == 0 {
            0.0
        } else {
            (self.comm_us as f64) / (tot as f64)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingBottleneck {
    ComputeBound,
    CommunicationBound,
    OptimizerStepBound,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepProfileSummary {
    pub mean_step_us: f64,
    pub tokens_per_sec: f64,
    pub achieved_tflops: f64,
    pub mfu_fraction: f64,
    pub bottleneck: TrainingBottleneck,
}

/// Aggregates recorded `StepTimingUs` samples after `warmup_skip` steps and computes achieved
/// TFLOP/s ($6 \cdot N_{\text{params}} \cdot N_{\text{tokens}} / \Delta t$) and Model FLOPs Utilization (`MFU`).
#[must_use]
pub fn summarize_training_profile(
    timings: &[StepTimingUs],
    warmup_skip: usize,
    tokens_per_step: usize,
    active_params: u64,
    device_peak_tflops: f64,
) -> StepProfileSummary {
    let slice = if warmup_skip < timings.len() {
        &timings[warmup_skip..]
    } else {
        timings
    };
    if slice.is_empty() {
        return StepProfileSummary {
            mean_step_us: 0.0,
            tokens_per_sec: 0.0,
            achieved_tflops: 0.0,
            mfu_fraction: 0.0,
            bottleneck: TrainingBottleneck::ComputeBound,
        };
    }

    let n = slice.len() as f64;
    let sum_tot: f64 = slice.iter().map(|s| s.total_us() as f64).sum();
    let sum_comm: f64 = slice.iter().map(|s| s.comm_us as f64).sum();
    let sum_opt: f64 = slice.iter().map(|s| s.optim_us as f64).sum();
    let mean_us = (sum_tot / n).max(1.0);
    let mean_sec = mean_us * 1e-6;

    let tokens_per_sec = (tokens_per_step as f64) / mean_sec;
    // Standard Transformer/Hybrid training FLOPs approximation: 2N forward + 4N backward = 6N FLOPs/token
    let flops_per_step = 6.0 * (active_params as f64) * (tokens_per_step as f64);
    let achieved_tflops = (flops_per_step / mean_sec) * 1e-12;
    let mfu_fraction = if device_peak_tflops > 0.0 {
        (achieved_tflops / device_peak_tflops).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let bottleneck = if sum_comm / sum_tot.max(1.0) > 0.35 {
        TrainingBottleneck::CommunicationBound
    } else if sum_opt / sum_tot.max(1.0) > 0.30 {
        TrainingBottleneck::OptimizerStepBound
    } else {
        TrainingBottleneck::ComputeBound
    };

    StepProfileSummary {
        mean_step_us: mean_us,
        tokens_per_sec,
        achieved_tflops,
        mfu_fraction,
        bottleneck,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiler_skips_warmup_computes_mfu_and_diagnoses_communication_bottleneck() {
        let samples = [
            StepTimingUs {
                forward_us: 50_000, // cold JIT/alloc warmup step
                backward_us: 80_000,
                comm_us: 10_000,
                optim_us: 5_000,
            },
            StepTimingUs {
                forward_us: 4_000,
                backward_us: 6_000,
                comm_us: 8_000, // 8ms / 20ms = 40% comm -> CommunicationBound!
                optim_us: 2_000,
            },
        ];
        let summary = summarize_training_profile(&samples, 1, 4096, 100_000_000, 300.0);
        assert!((summary.mean_step_us - 20_000.0).abs() < 1e-6);
        assert!(summary.tokens_per_sec > 200_000.0);
        assert!(summary.achieved_tflops > 100.0);
        assert!(summary.mfu_fraction > 0.3);
        assert_eq!(summary.bottleneck, TrainingBottleneck::CommunicationBound);
    }
}
