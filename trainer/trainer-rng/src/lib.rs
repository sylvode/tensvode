//! `tensvode-trainer-rng` — Purpose-separated deterministic PRNG streams (`sampler`, `dropout`,
//! `augment`, `init`) keyed by `(master_seed, stream_tag, rank)` for `N+10` byte-exact resume.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMixStream {
    state: u64,
}

impl SplitMixStream {
    #[must_use]
    pub const fn from_key(master_seed: u64, stream_tag: u64, rank: u64) -> Self {
        let mixed = master_seed
            ^ stream_tag.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ rank.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        Self { state: mixed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1_u32 << 24) as f32))
    }

    #[must_use]
    pub const fn raw_state(&self) -> u64 {
        self.state
    }

    #[must_use]
    pub const fn from_raw_state(state: u64) -> Self {
        Self { state }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainerRngSuite {
    pub sampler: SplitMixStream,
    pub dropout: SplitMixStream,
    pub augment: SplitMixStream,
    pub init: SplitMixStream,
}

impl TrainerRngSuite {
    #[must_use]
    pub const fn new(master_seed: u64, rank: usize) -> Self {
        let r = rank as u64;
        Self {
            sampler: SplitMixStream::from_key(master_seed, 0x5341_4D50, r),
            dropout: SplitMixStream::from_key(master_seed, 0x4452_4F50, r),
            augment: SplitMixStream::from_key(master_seed, 0x4155_474D, r),
            init: SplitMixStream::from_key(master_seed, 0x494E_4954, r),
        }
    }
}
