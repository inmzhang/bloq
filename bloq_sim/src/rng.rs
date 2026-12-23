/// An independent, copyable SplitMix64 sampling stream.
///
/// Moving a stream between simulators is sufficient to resume a branch or
/// isolate a retry. Each sampled measurement advances it once, even when the
/// state predetermines the answer. A forced measurement consumes no draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimRng(u64);

impl SimRng {
    /// Start a reproducible stream. Every seed, including zero, is valid.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The current seed, suitable for persistence and replay with [`Self::new`].
    #[must_use]
    pub const fn state(self) -> u64 {
        self.0
    }

    /// Draw the next 64 bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^ (word >> 31)
    }

    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Compare against the smaller tail before a conversion to floating
    /// point can round a near-unit threshold to exactly one.
    pub(crate) fn sample(&mut self, [plus, minus]: [f64; 2]) -> bool {
        let draw = self.next_u64();
        const RANGE: f64 = (1u128 << 64) as f64;
        if plus <= minus {
            draw >= (plus * RANGE).ceil() as u64
        } else {
            !draw < (minus * RANGE).ceil() as u64
        }
    }

    pub(crate) fn flip(&mut self, probability: f64) -> bool {
        probability == 1.0 || (probability != 0.0 && self.uniform() < probability)
    }
}
