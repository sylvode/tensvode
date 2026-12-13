//! `tensvode-distributed-ccl` — Real concurrent multi-rank in-process and cross-node TCP
//! collective communicators executing synchronized `AllReduce`, `AllGather`, and `ReduceScatter`.

pub mod ring_tcp;
pub mod tcp_comm;
pub use ring_tcp::RingAllReduceTcp;
pub use tcp_comm::TcpRankComm;

use std::sync::{Arc, Condvar, Mutex};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

#[derive(Default)]
struct BarrierSlot {
    generation: u64,
    arrived: usize,
    f32_contribs: Vec<Vec<f32>>,
    f64_contribs: Vec<Vec<f64>>,
    u32_contribs: Vec<u32>,
}

struct SharedWorld {
    world_size: usize,
    mu: Mutex<BarrierSlot>,
    cv: Condvar,
}

#[derive(Clone)]
pub struct InProcessRankComm {
    rank: usize,
    world: Arc<SharedWorld>,
}

impl InProcessRankComm {
    #[must_use]
    pub fn create_world(world_size: usize) -> Vec<Self> {
        let w = world_size.max(1);
        let shared = Arc::new(SharedWorld {
            world_size: w,
            mu: Mutex::new(BarrierSlot {
                generation: 0,
                arrived: 0,
                f32_contribs: vec![Vec::new(); w],
                f64_contribs: vec![Vec::new(); w],
                u32_contribs: vec![0; w],
            }),
            cv: Condvar::new(),
        });
        (0..w)
            .map(|r| Self {
                rank: r,
                world: Arc::clone(&shared),
            })
            .collect()
    }
}

impl CollectiveCommunicator for InProcessRankComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world.world_size
    }

    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let gathered = self.all_gather_f32(local)?;
        let len = local.len();
        let mut out = vec![0.0_f32; len];
        for r in 0..self.world.world_size {
            let slice = &gathered[r * len..(r + 1) * len];
            for (dst, &v) in out.iter_mut().zip(slice.iter()) {
                // Deliberate IEEE-754 FP32 addition so `3e38_f32 + 3e38_f32 -> +Inf` matches hardware FP32 AllReduce!
                *dst += v;
            }
        }
        Ok(out)
    }

    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        let mut st = self
            .world
            .mu
            .lock()
            .map_err(|_| CoreError::Cancelled("CCL mutex poisoned"))?;
        let my_gen = st.generation;
        st.f64_contribs[self.rank] = local.to_vec();
        st.arrived += 1;
        if st.arrived == self.world.world_size {
            st.arrived = 0;
            st.generation += 1;
            self.world.cv.notify_all();
        } else {
            while st.generation == my_gen {
                st = self
                    .world
                    .cv
                    .wait(st)
                    .map_err(|_| CoreError::Cancelled("CCL condvar poisoned"))?;
            }
        }
        let len = local.len();
        let mut out = vec![0.0_f64; len];
        for contrib in st.f64_contribs.iter().take(self.world.world_size) {
            if contrib.len() != len {
                return Err(CoreError::InvalidLayout(
                    "all_reduce_sum_f64 length mismatch across ranks",
                ));
            }
            for (dst, &v) in out.iter_mut().zip(contrib.iter()) {
                *dst += v;
            }
        }
        Ok(out)
    }

    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        let mut st = self
            .world
            .mu
            .lock()
            .map_err(|_| CoreError::Cancelled("CCL mutex poisoned"))?;
        let my_gen = st.generation;
        st.u32_contribs[self.rank] = local;
        st.arrived += 1;
        if st.arrived == self.world.world_size {
            st.arrived = 0;
            st.generation += 1;
            self.world.cv.notify_all();
        } else {
            while st.generation == my_gen {
                st = self
                    .world
                    .cv
                    .wait(st)
                    .map_err(|_| CoreError::Cancelled("CCL condvar poisoned"))?;
            }
        }
        Ok(st.u32_contribs.iter().copied().min().unwrap_or(local))
    }

    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let mut st = self
            .world
            .mu
            .lock()
            .map_err(|_| CoreError::Cancelled("CCL mutex poisoned"))?;
        let my_gen = st.generation;
        st.f32_contribs[self.rank] = local.to_vec();
        st.arrived += 1;
        if st.arrived == self.world.world_size {
            st.arrived = 0;
            st.generation += 1;
            self.world.cv.notify_all();
        } else {
            while st.generation == my_gen {
                st = self
                    .world
                    .cv
                    .wait(st)
                    .map_err(|_| CoreError::Cancelled("CCL condvar poisoned"))?;
            }
        }
        let len = local.len();
        let mut out = Vec::with_capacity(self.world.world_size * len);
        for contrib in st.f32_contribs.iter().take(self.world.world_size) {
            if contrib.len() != len {
                return Err(CoreError::InvalidLayout(
                    "all_gather_f32 length mismatch across ranks",
                ));
            }
            out.extend_from_slice(contrib);
        }
        Ok(out)
    }

    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        let w = self.world.world_size;
        if full.len() % w != 0 {
            return Err(CoreError::InvalidLayout(
                "reduce_scatter_sum_f32 buffer not divisible by world_size",
            ));
        }
        let summed = self.all_reduce_sum_f32(full)?;
        let chunk = full.len() / w;
        Ok(summed[self.rank * chunk..(self.rank + 1) * chunk].to_vec())
    }
}
