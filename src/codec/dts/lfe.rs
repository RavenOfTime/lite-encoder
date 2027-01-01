//! The channel for low frequencies, which is sent at 1/64 or 1/128 of the
//! rate (clause C.3.7).

use std::sync::LazyLock;

use super::channels::clip;
use super::filters::{LOW_128, LOW_64, LOW_64_FIXED};

/// How many of the older samples are needed.
pub(super) const REACH: usize = 7;

/// The step of the quantizer, 0.035, in units of 2^-27.
const STEP: i64 = 4_697_620;

/// A sample from its number in the stream and the scale factor of the
/// subframe. Where to round was found by comparing with ffmpeg.
pub(super) fn sample(number: i32, scale: i32) -> i32 {
    let step = (i64::from(scale) * STEP + (1 << 22)) >> 23;
    clip((i64::from(number) * step) >> 4)
}

/// The filters forwards, for samples of 24 bits and sound up to 1.
struct Filters {
    by_64: [f32; 512],
    by_128: [f32; 512],
}

static FILTERS: LazyLock<Filters> = LazyLock::new(|| {
    let whole = |half: &[f64; 256]| {
        std::array::from_fn(|i| (half[mirrored(i)] / f64::from(1 << 23)) as f32)
    };
    Filters { by_64: whole(&LOW_64), by_128: whole(&LOW_128) }
});

/// Where in the first half of a filter to find the factor for `i`.
fn mirrored(i: usize) -> usize {
    i.min(511 - i)
}

/// Turns samples into `spread` times as many. The first [`REACH`] of `samples`
/// are the ones before.
pub(super) fn interpolate(samples: &[i32], spread: u8) -> Vec<f32> {
    let spread = usize::from(spread);
    let mut out = Vec::with_capacity(samples.len().saturating_sub(REACH) * spread);
    let filter = if spread == 64 { &FILTERS.by_64 } else { &FILTERS.by_128 };
    for newest in REACH..samples.len() {
        for k in 0..spread {
            let parts = filter[k..].iter().step_by(spread).zip(samples[..=newest].iter().rev());
            out.push(parts.map(|(&factor, &sample)| factor * sample as f32).sum());
        }
    }
    out
}

/// Makes twice as many samples of the result, for extensions to twice the rate.
///
/// Clause 6.2.4.7 has a filter of five factors for this. Other decoders draw a
/// straight line between two samples instead, and since the sound only goes up
/// to 375 Hz nobody can tell. This does as they do, to give the same samples.
#[derive(Default)]
pub(super) struct Doubler<T> {
    /// The last sample of the frame before.
    before: T,
}

impl<T: Copy> Doubler<T> {
    fn go(&mut self, samples: &[T], between: impl Fn(T, T) -> T) -> Vec<T> {
        let mut out = Vec::with_capacity(2 * samples.len());
        for &sample in samples {
            out.push(between(sample, self.before));
            out.push(between(self.before, sample));
            self.before = sample;
        }
        out
    }
}

impl Doubler<f32> {
    pub(super) fn run(&mut self, samples: &[f32]) -> Vec<f32> {
        self.go(samples, |near, far| 0.25 * near + 0.75 * far)
    }
}

impl Doubler<i32> {
    pub(super) fn run(&mut self, samples: &[i32]) -> Vec<i32> {
        // Not quite a quarter and three of them, as was found by comparing.
        self.go(samples, |near, far| {
            let sum = i64::from(near) * 2_097_471 + i64::from(far) * 6_291_137;
            ((sum + (1 << 22)) >> 23) as i32
        })
    }
}

/// The same in integers, for the base of lossless sound. There it is always 64
/// times as many samples.
pub(super) fn interpolate_fixed(samples: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(samples.len().saturating_sub(REACH) * 64);
    for newest in REACH..samples.len() {
        for k in 0..64 {
            let sum: i64 = (0..8)
                .map(|back| {
                    let factor = LOW_64_FIXED[mirrored(k + 64 * back)];
                    i64::from(factor) * i64::from(samples[newest - back])
                })
                .sum();
            out.push(clip((sum + (1 << 22)) >> 23));
        }
    }
    out
}
