//! Repeatable noise for the tests that compare a fast path with its plain
//! version. Smooth pictures hide mistakes, so the samples are either any
//! value at all or only the two extremes.

use super::sample::{Depth, Sample};

/// A small generator (xorshift64*) with a fixed sequence per seed.
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Noise {
        Noise(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    /// A number from `low` to `high`, both included.
    pub fn between(&mut self, low: i32, high: i32) -> i32 {
        low + (self.next() % (high - low + 1) as u32) as i32
    }

    /// Any sample value.
    pub fn sample<S: Sample>(&mut self, depth: Depth<S>) -> S {
        S::from_i16(self.next() as i16 & depth.max())
    }

    /// 0 or the largest sample.
    pub fn extreme<S: Sample>(&mut self, depth: Depth<S>) -> S {
        if self.next() & 1 == 0 { S::default() } else { S::from_i16(depth.max()) }
    }

    /// `count` samples: extremes only, or any values.
    pub fn samples<S: Sample>(&mut self, count: usize, extremes: bool, depth: Depth<S>) -> Vec<S> {
        (0..count).map(|_| if extremes { self.extreme(depth) } else { self.sample(depth) }).collect()
    }
}
