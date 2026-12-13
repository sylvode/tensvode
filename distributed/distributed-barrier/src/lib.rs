//! `tensvode-distributed-barrier` — Step-sequence-checked rendezvous barriers and cross-rank
//! shared-initialization RNG/weight digest consistency verification.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

pub fn sync_barrier(comm: &dyn CollectiveCommunicator) -> CoreResult<()> {
    let _ = comm.all_reduce_min_u32(1)?;
    Ok(())
}

/// Verified step rendezvous barrier: checks that EVERY rank arrives at the exact same `local_step`
/// (detecting rank desynchronization immediately rather than silently corrupting an `AllReduce`!).
pub fn sync_step_verified_barrier(
    local_step: u32,
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<()> {
    let min_step = comm.all_reduce_min_u32(local_step)?;
    let sum_step = comm.all_reduce_sum_f64(&[f64::from(local_step)])?[0];
    let expected_sum = f64::from(min_step) * (comm.world_size().max(1) as f64);
    if min_step != local_step || (sum_step - expected_sum).abs() > 1e-6 {
        return Err(CoreError::ArtifactCorrupted(
            "distributed step barrier detected rank step desynchronization",
        ));
    }
    Ok(())
}

/// Verifies at step 0 (or after checkpoint restore) that all replicated ranks hold byte-identical
/// FP32 master weights by comparing 32-bit folded FNV-1a digests across `comm`!
pub fn verify_replicated_weights_identical(
    local_weights: &[f32],
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<u32> {
    let mut h = 0x811c_9dc5_u32;
    for &w in local_weights {
        if !w.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite master weight detected during cross-rank init audit",
            ));
        }
        let bits = if w == 0.0 { 0_u32 } else { w.to_bits() };
        for b in bits.to_le_bytes() {
            h ^= u32::from(b);
            h = h.wrapping_mul(0x0100_0193);
        }
    }
    let min_h = comm.all_reduce_min_u32(h)?;
    let sum_h = comm.all_reduce_sum_f64(&[f64::from(h)])?[0];
    let expected = f64::from(min_h) * (comm.world_size().max(1) as f64);
    if min_h != h || (sum_h - expected).abs() > 1e-6 {
        return Err(CoreError::ArtifactCorrupted(
            "replicated initial master weights diverged across distributed ranks",
        ));
    }
    Ok(h)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;

    struct BarrierTestComm {
        rank: usize,
        bar: Arc<Barrier>,
        u32s: Arc<Mutex<[u32; 2]>>,
        f64s: Arc<Mutex<[f64; 2]>>,
    }

    impl CollectiveCommunicator for BarrierTestComm {
        fn rank(&self) -> usize {
            self.rank
        }
        fn world_size(&self) -> usize {
            2
        }
        fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
            Ok(local.to_vec())
        }
        fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
            self.f64s.lock().unwrap()[self.rank] = local[0];
            self.bar.wait();
            let s = self.f64s.lock().unwrap().iter().sum();
            self.bar.wait();
            Ok(vec![s])
        }
        fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
            self.u32s.lock().unwrap()[self.rank] = local;
            self.bar.wait();
            let m = *self.u32s.lock().unwrap().iter().min().unwrap();
            self.bar.wait();
            Ok(m)
        }
        fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
            Ok(local.to_vec())
        }
        fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
            Ok(full.to_vec())
        }
    }

    #[test]
    fn step_barrier_catches_rank_step_skew_and_verifies_identical_init_weights() {
        let bar = Arc::new(Barrier::new(2));
        let u32s = Arc::new(Mutex::new([0_u32; 2]));
        let f64s = Arc::new(Mutex::new([0.0_f64; 2]));

        let mut handles = Vec::new();
        for rank in 0..2 {
            let comm = BarrierTestComm {
                rank,
                bar: Arc::clone(&bar),
                u32s: Arc::clone(&u32s),
                f64s: Arc::clone(&f64s),
            };
            handles.push(thread::spawn(move || {
                // Matching step 10 & matching weights succeed!
                sync_step_verified_barrier(10, &comm).unwrap();
                let _ = verify_replicated_weights_identical(&[0.5, -1.25, 0.0], &comm).unwrap();
                // Skewed step (rank 0 at 11 vs rank 1 at 12) MUST be rejected on BOTH ranks!
                sync_step_verified_barrier(11 + (rank as u32), &comm).is_err()
            }));
        }
        for h in handles {
            assert!(h.join().unwrap());
        }
    }
}
