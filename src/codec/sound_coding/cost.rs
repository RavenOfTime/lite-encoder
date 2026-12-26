//! What noise and bits are worth against each other: the terms of the
//! rate-distortion searches.

use super::math::{energy, exp2, log2};

/// Marks what is impossible: more than any real cost.
pub(crate) const FAR: f32 = 1e30;
/// What information takes in practice, as a ratio.
const BITS_PER_INFORMATION: f32 = 1.1;

/// How audible noise is in a band of `partitions`, if it comes to `noise` in
/// units of the threshold, summed over them. It grows a little faster than
/// the noise, so that noise spreads out rather than piling up somewhere.
#[inline(always)]
pub(crate) fn audible(noise: f32, partitions: f32) -> f32 {
    noise * (noise / partitions).sqrt().sqrt()
}

/// The noise in units of the threshold, summed over the partitions, at which
/// a bit more or less for `lines` lines does not pay at `price` per bit: a
/// bit per line takes 6 dB off the noise.
#[inline(always)]
pub(crate) fn worthwhile(price: f32, lines: f32, partitions: f32) -> f32 {
    partitions * exp2(0.8 * log2(price * lines / (1.386 * 1.25 * partitions)))
}

/// Information in values against noise: `log2(1 + x^2 scale) / 2` summed.
#[inline(always)]
pub(crate) fn information(values: &[f32], scale: f32) -> f32 {
    let mut sums = [0.0f32; 4];
    let (whole, rest) = values.as_chunks::<8>();
    for x in whole {
        for i in 0..4 {
            sums[i] += log2((1.0 + x[i] * x[i] * scale) * (1.0 + x[i + 4] * x[i + 4] * scale));
        }
    }
    let rest: f32 = rest.as_chunks::<2>().0.iter().map(|x| log2((1.0 + x[0] * x[0] * scale) * (1.0 + x[1] * x[1] * scale))).sum();
    0.5 * (sums[0] + sums[1] + sums[2] + sums[3] + rest)
}

/// Rough cost of sending a band: bits at `price` each plus audible noise.
#[inline(always)]
pub(crate) fn cost(values: &[f32], audibility: f32, partitions: f32, price: f32) -> f32 {
    let count = values.len() as f32;
    let noise = worthwhile(price, count, partitions);
    let scale = audibility * count / noise;
    // Energy per line in units of the noise that would be left.
    let energy = energy(values) * scale / count;
    price * information(values, scale) * BITS_PER_INFORMATION + audible(noise * energy.min(1.0), partitions)
}
