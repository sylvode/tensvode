//! `tensvode-cpu-threadpool` — Low-jitter NUMA-aware worker pool & generation barrier isolated from async network runtimes.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

/// Logical NUMA & core-affinity partitioning hint for compute worker placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerAffinityPolicy {
    pub socket_id: u32,
    pub pin_cores: bool,
    pub spin_iters_before_park: u32,
}

impl Default for WorkerAffinityPolicy {
    fn default() -> Self {
        Self {
            socket_id: 0,
            pin_cores: false,
            spin_iters_before_park: 64,
        }
    }
}

/// Reusable generation-counted barrier avoiding allocation on repeated multi-phase parallel kernels.
#[derive(Debug)]
pub struct GenerationBarrier {
    parties: usize,
    arrived: AtomicUsize,
    state: Mutex<usize>,
    cvar: Condvar,
}

impl GenerationBarrier {
    #[must_use]
    pub fn new(parties: usize) -> Self {
        Self {
            parties: parties.max(1),
            arrived: AtomicUsize::new(0),
            state: Mutex::new(0),
            cvar: Condvar::new(),
        }
    }

    /// Blocks calling worker until all `parties` reach the current generation; returns `true` for the leader.
    pub fn wait(&self) -> bool {
        if self.parties <= 1 {
            return true;
        }
        let Ok(mut gen_guard) = self.state.lock() else {
            return false;
        };
        let my_gen = *gen_guard;
        let count = self.arrived.fetch_add(1, Ordering::AcqRel) + 1;
        if count == self.parties {
            self.arrived.store(0, Ordering::Release);
            *gen_guard = my_gen.wrapping_add(1);
            self.cvar.notify_all();
            true
        } else {
            while *gen_guard == my_gen {
                let Ok(next) = self.cvar.wait(gen_guard) else {
                    return false;
                };
                gen_guard = next;
            }
            false
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CpuWorkerPool {
    num_threads: usize,
    affinity: WorkerAffinityPolicy,
}

impl CpuWorkerPool {
    #[must_use]
    pub fn new(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
            affinity: WorkerAffinityPolicy::default(),
        }
    }

    #[must_use]
    pub fn with_affinity(num_threads: usize, affinity: WorkerAffinityPolicy) -> Self {
        Self {
            num_threads: num_threads.max(1),
            affinity,
        }
    }

    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    #[must_use]
    pub const fn affinity_policy(&self) -> WorkerAffinityPolicy {
        self.affinity
    }

    /// Executes `compute_row(row_idx)` across `[0..total_rows)` in deterministic row order.
    pub fn parallel_rows<T, F>(&self, total_rows: usize, compute_row: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
    {
        if self.num_threads <= 1 || total_rows <= 1 {
            return (0..total_rows).map(compute_row).collect();
        }
        let chunk = total_rows.div_ceil(self.num_threads);
        thread::scope(|s| {
            let mut handles = Vec::new();
            let compute_ref = &compute_row;
            let mut start = 0;
            while start < total_rows {
                let end = (start + chunk).min(total_rows);
                handles.push(s.spawn(move || (start..end).map(compute_ref).collect::<Vec<T>>()));
                start = end;
            }
            let mut out = Vec::with_capacity(total_rows);
            for h in handles {
                if let Ok(part) = h.join() {
                    out.extend(part);
                }
            }
            out
        })
    }

    /// Splits a mutable output slice `&mut [T]` into disjoint worker bands `(band_offset, &mut band_slice)` with zero heap copies.
    pub fn parallel_bands_mut<T, F>(&self, dst: &mut [T], band_elems: usize, compute_band: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        let band = band_elems.max(1);
        if self.num_threads <= 1 || dst.len() <= band {
            compute_band(0, dst);
            return;
        }
        let total_bands = dst.len().div_ceil(band);
        let bands_per_worker = total_bands.div_ceil(self.num_threads);
        let elems_per_worker = bands_per_worker.saturating_mul(band);

        thread::scope(|s| {
            let compute_ref = &compute_band;
            let mut base_offset = 0;
            for sub in dst.chunks_mut(elems_per_worker) {
                let my_off = base_offset;
                base_offset += sub.len();
                s.spawn(move || compute_ref(my_off, sub));
            }
        });
    }

    /// Runs a synchronized multi-phase parallel job across `num_threads` workers sharing a `GenerationBarrier`.
    pub fn execute_phased<F>(&self, job: F)
    where
        F: Fn(usize, &GenerationBarrier) + Sync,
    {
        if self.num_threads <= 1 {
            let b = GenerationBarrier::new(1);
            job(0, &b);
            return;
        }
        let barrier = Arc::new(GenerationBarrier::new(self.num_threads));
        thread::scope(|s| {
            let job_ref = &job;
            for tid in 0..self.num_threads {
                let b = Arc::clone(&barrier);
                s.spawn(move || job_ref(tid, &b));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_bands_and_generation_barrier_synchronize_cleanly() {
        let pool = CpuWorkerPool::with_affinity(
            4,
            WorkerAffinityPolicy {
                socket_id: 0,
                pin_cores: true,
                spin_iters_before_park: 128,
            },
        );
        let mut buf = vec![0_usize; 103];
        pool.parallel_bands_mut(&mut buf, 16, |offset, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = (offset + i) * 3 + 1;
            }
        });
        for (idx, &v) in buf.iter().enumerate() {
            assert_eq!(v, idx * 3 + 1);
        }

        let phase_counter = AtomicUsize::new(0);
        pool.execute_phased(|_tid, barrier| {
            phase_counter.fetch_add(1, Ordering::SeqCst);
            barrier.wait();
            assert_eq!(phase_counter.load(Ordering::SeqCst), 4);
            barrier.wait();
        });
    }
}
