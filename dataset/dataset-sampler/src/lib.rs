//! `tensvode-dataset-sampler` — Deterministic `(seed, epoch)` Fisher-Yates index sampler
//! supporting byte-exact mid-epoch checkpoint cursor resume, DDP rank sharding, and
//! legal supernet/subnet sampling (`B1.03`).

pub mod subnet_sampler;
pub use subnet_sampler::{
    LegalSubnetSampler, LegalSubnetSamplerState, LogicalSubnetStep, SubnetDrawRole, SubnetSpec,
    TailBatchPolicy, WeightedSubnetDraw, canonicalize_expert_combo, verify_rank_seed_sync,
    verify_token_accounting,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterministicSamplerState {
    pub master_seed: u64,
    pub epoch: u64,
    pub cursor: usize,
}

#[derive(Clone, Debug)]
pub struct DeterministicEpochSampler {
    dataset_len: usize,
    rank: usize,
    world_size: usize,
    state: DeterministicSamplerState,
    permutation: Vec<usize>,
}

impl DeterministicEpochSampler {
    #[must_use]
    pub fn new(
        dataset_len: usize,
        master_seed: u64,
        epoch: u64,
        rank: usize,
        world_size: usize,
    ) -> Self {
        let perm = build_permutation(dataset_len, master_seed, epoch);
        Self {
            dataset_len,
            rank,
            world_size: world_size.max(1),
            state: DeterministicSamplerState {
                master_seed,
                epoch,
                cursor: 0,
            },
            permutation: perm,
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> DeterministicSamplerState {
        self.state.clone()
    }

    pub fn restore(&mut self, snap: DeterministicSamplerState) {
        self.permutation = build_permutation(self.dataset_len, snap.master_seed, snap.epoch);
        self.state = snap;
    }

    pub fn next_batch_indices(&mut self, per_rank_batch: usize) -> Vec<usize> {
        if self.dataset_len == 0 {
            return Vec::new();
        }
        let global_step_span = per_rank_batch * self.world_size;
        if self.state.cursor + global_step_span > self.dataset_len {
            self.state.epoch += 1;
            self.state.cursor = 0;
            self.permutation =
                build_permutation(self.dataset_len, self.state.master_seed, self.state.epoch);
        }
        let mut out = Vec::with_capacity(per_rank_batch);
        for b in 0..per_rank_batch {
            let idx = (self.state.cursor + self.rank + b * self.world_size) % self.dataset_len;
            out.push(self.permutation[idx]);
        }
        self.state.cursor += global_step_span;
        out
    }
}

fn build_permutation(n: usize, seed: u64, epoch: u64) -> Vec<usize> {
    let mut arr: Vec<usize> = (0..n).collect();
    let mut s = seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for i in (1..n).rev() {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let r = (z ^ (z >> 31)) as usize;
        arr.swap(i, r % (i + 1));
    }
    arr
}
