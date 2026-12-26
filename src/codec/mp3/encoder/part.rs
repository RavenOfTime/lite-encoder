//! One channel of one granule: its lines with all that the search for gains
//! needs to know, band by band, and the quantiser.

use std::ops::Range;
use std::sync::OnceLock;

use super::huffman::{tally, Tally};
use crate::avx2::{self, Kernel};
use crate::codec::sound_coding::cost::{audible, information, worthwhile};
use crate::codec::sound_coding::math::{energy, exp2, log2, sum};
use crate::codec::mp3::bands::{Layout, LINES, MAX_BANDS};
use crate::codec::mp3::spectrum::MAX_VALUE;

/// Gains are counted as `global_gain` is: quarters of a power of two, with 210
/// for a step of 1.
pub(super) const UNIT_GAIN: i32 = 210;
/// Values `global_gain` has.
pub(super) const GAINS: usize = 256;
/// Added before cutting off a fraction. Less than a half: a value rounded down
/// also takes fewer bits.
const ROUNDING: f32 = 0.36;

/// `n^(4/3)` for every magnitude, and on to a power of two.
pub(super) type FourThirds = [f32; 1 << 14];

struct Powers {
    four_thirds: Box<FourThirds>,
    /// `2^((gain - 210) / 4)`: the size of a quantiser step.
    step: [f32; GAINS],
    /// `2^(-3/16 (gain - 210))`: from `|x|^(3/4)` to steps.
    to_steps: [f32; GAINS],
}

fn powers() -> &'static Powers {
    static POWERS: OnceLock<Powers> = OnceLock::new();
    POWERS.get_or_init(|| {
        let quarters = |gain: usize| gain as f64 - f64::from(UNIT_GAIN);
        let mut four_thirds = Box::new([0.0; 1 << 14]);
        for (n, power) in four_thirds.iter_mut().enumerate() {
            *power = (n as f64).powf(4.0 / 3.0) as f32;
        }
        Powers {
            four_thirds,
            step: std::array::from_fn(|gain| (0.25 * quarters(gain)).exp2() as f32),
            to_steps: std::array::from_fn(|gain| (-0.1875 * quarters(gain)).exp2() as f32),
        }
    })
}

/// The size of a quantiser step.
pub(super) fn step(gain: i32) -> f32 {
    powers().step[gain.clamp(0, GAINS as i32 - 1) as usize]
}

pub(super) fn four_thirds() -> &'static FourThirds {
    &powers().four_thirds
}

/// `n^(4/3)`.
#[inline(always)]
pub(super) fn dequantised(table: &FourThirds, n: i32) -> f32 {
    table[(n & 0x3fff) as usize]
}

/// The energy of what quantising with steps of this size leaves.
#[inline(always)]
fn noise(magnitudes: &[f32], q: &[i32], step: f32) -> f32 {
    let table = four_thirds();
    let mut sums = [0.0f32; 4];
    let (fours, rest) = magnitudes.as_chunks::<4>();
    let (q_fours, q_rest) = q.as_chunks::<4>();
    for (m, q) in fours.iter().zip(q_fours) {
        let sizes = [dequantised(table, q[0]), dequantised(table, q[1]), dequantised(table, q[2]), dequantised(table, q[3])];
        for i in 0..4 {
            let error = m[i] - sizes[i] * step;
            sums[i] += error * error;
        }
    }
    for ((sum, m), &q) in sums.iter_mut().zip(rest).zip(q_rest) {
        let error = m - dequantised(table, q) * step;
        *sum += error * error;
    }
    (sums[0] + sums[1]) + (sums[2] + sums[3])
}

/// From `|x|^(3/4)` to quantiser steps.
pub(super) fn to_steps(gain: i32) -> f32 {
    powers().to_steps[gain.clamp(0, GAINS as i32 - 1) as usize]
}

pub(super) struct Part {
    /// The lines in coded order, in the decoder's units.
    pub values: [f32; LINES],
    pub magnitudes: [f32; LINES],
    /// `|x|^(3/4)`, the scale on which the quantiser is uniform.
    pub roots: [f32; LINES],
    /// Audibility of a band's noise per unit of energy: the sum over the ear's
    /// partitions of noise over threshold.
    pub audibility: [f32; MAX_BANDS],
    /// Partitions the band spans, times the share of the granule it lasts.
    pub partitions: [f32; MAX_BANDS],
    pub energy: [f32; MAX_BANDS],
    /// Sum of `|x|^(1/2)`, to which the quantising noise is proportional.
    spread: [f32; MAX_BANDS],
    /// The finest gain at which the largest value still fits, and the coarsest
    /// at which anything is left of the band.
    pub finest: [i32; MAX_BANDS],
    pub coarsest: [i32; MAX_BANDS],
}

impl Part {
    pub(super) fn new() -> Part {
        Part {
            values: [0.0; LINES],
            magnitudes: [0.0; LINES],
            roots: [0.0; LINES],
            audibility: [0.0; MAX_BANDS],
            partitions: [1.0; MAX_BANDS],
            energy: [0.0; MAX_BANDS],
            spread: [0.0; MAX_BANDS],
            finest: [0; MAX_BANDS],
            coarsest: [0; MAX_BANDS],
        }
    }

    /// Work out what the search needs from `values`, after they changed.
    pub(super) fn prepare(&mut self, layout: &Layout) {
        avx2::run(Prepare { part: self, layout });
    }

    #[inline(always)]
    fn work_out(&mut self, layout: &Layout) {
        let mut halves = [0.0f32; LINES];
        for (((x, m), r), h) in self.values.iter().zip(&mut self.magnitudes).zip(&mut self.roots).zip(&mut halves) {
            *m = x.abs();
            *h = m.sqrt();
            *r = *h * h.sqrt();
        }
        for (i, band) in layout.bands.iter().enumerate() {
            let lines = band.start..band.start + band.width;
            self.energy[i] = energy(&self.magnitudes[lines.clone()]);
            self.spread[i] = sum(&halves[lines.clone()]);
            let peak = self.roots[lines].iter().fold(0.0, |peak, &root| if root > peak { root } else { peak });
            let table = &powers().to_steps;
            // Rounding adds less than one step.
            self.finest[i] = table.partition_point(|&g| peak * g >= MAX_VALUE as f32) as i32;
            let top = UNIT_GAIN as f32 + 16.0 / 3.0 * log2((peak / (1.0 - ROUNDING)).max(1e-12));
            self.coarsest[i] = (top as i32).clamp(self.finest[i], GAINS as i32 - 1);
        }
    }

    /// Roughly the bits the values take at `price`: their information against
    /// the noise that is worthwhile then (perceptual entropy; Johnston, 1988).
    pub(super) fn entropy(&self, layout: &Layout, price: f32) -> f32 {
        avx2::run(Entropy { part: self, layout, price })
    }

    #[inline(always)]
    fn find_entropy(&self, layout: &Layout, price: f32) -> f32 {
        let mut bits = 0.0;
        for (i, band) in layout.bands.iter().enumerate() {
            if self.energy[i] == 0.0 {
                continue;
            }
            let count = band.width as f32;
            let scale = self.audibility[i] * count / worthwhile(price, count, self.partitions[i]);
            bits += information(&self.values[band.start..band.start + band.width], scale);
        }
        bits
    }

    /// How audible an error of this energy is in a band.
    #[inline(always)]
    pub(super) fn heard(&self, band: usize, noise: f32) -> f32 {
        audible(noise * self.audibility[band], self.partitions[band])
    }

    /// The gain at which the noise of a band is what is worthwhile at `price`
    /// per bit.
    pub(super) fn ideal_gain(&self, band: usize, width: usize, price: f32) -> i32 {
        let noise = worthwhile(price, width as f32, self.partitions[band]) / self.audibility[band];
        // A quantiser step adds a noise of about 0.148 of its size squared per
        // line, and the steps grow with the root of the value.
        let ideal = UNIT_GAIN as f32 + 8.0 / 3.0 * log2((noise / (0.148 * self.spread[band])).clamp(1e-30, 1e30));
        (ideal.clamp(0.0, 255.0) as i32).min(self.coarsest[band] - 1).max(self.finest[band])
    }

    /// The energy of what quantising with this step leaves of a stretch of lines.
    #[inline(always)]
    pub(super) fn noise(&self, lines: Range<usize>, q: &[i32], step: f32) -> f32 {
        noise(&self.magnitudes[lines], q, step)
    }

    /// Quantise a stretch of lines and tell what that costs and leaves. `q` is
    /// room to work in.
    pub(super) fn try_gain(&self, lines: Range<usize>, gain: i32, q: &mut [i32; LINES]) -> (Tally, f32) {
        let q = &mut q[..lines.len()];
        avx2::run(TryGain { roots: &self.roots[lines.clone()], magnitudes: &self.magnitudes[lines], gain, q })
    }

    /// The quantised magnitudes of a stretch of lines.
    pub(super) fn quantise(&self, lines: Range<usize>, gain: i32, out: &mut [i32]) {
        quantise(&self.roots[lines], to_steps(gain), out);
    }
}

/// Quantise magnitudes given as `|x|^(3/4)`.
#[inline(always)]
fn quantise(roots: &[f32], to_steps: f32, out: &mut [i32]) {
    // Adding 2^23 leaves the value rounded to the nearest whole number in the
    // low bits of the float.
    const SHIFT: f32 = 8_388_608.0;
    for (q, &root) in out.iter_mut().zip(roots) {
        let value = (root * to_steps + (ROUNDING - 0.5)).max(0.0);
        *q = ((value + SHIFT).to_bits() & 0x3fff) as i32;
    }
}

struct Prepare<'a> {
    part: &'a mut Part,
    layout: &'a Layout,
}

impl Kernel for Prepare<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        self.part.work_out(self.layout);
    }
}

struct Entropy<'a> {
    part: &'a Part,
    layout: &'a Layout,
    price: f32,
}

impl Kernel for Entropy<'_> {
    type Output = f32;

    #[inline(always)]
    fn run(self) -> f32 {
        self.part.find_entropy(self.layout, self.price)
    }
}

struct TryGain<'a> {
    roots: &'a [f32],
    magnitudes: &'a [f32],
    gain: i32,
    q: &'a mut [i32],
}

impl Kernel for TryGain<'_> {
    type Output = (Tally, f32);

    #[inline(always)]
    fn run(self) -> (Tally, f32) {
        let q = self.q;
        quantise(self.roots, to_steps(self.gain), q);
        (tally(q), noise(self.magnitudes, q, step(self.gain)))
    }
}

/// How much louder one more unit of noise energy in a band makes its noise,
/// if there is `noise` already.
pub(super) fn slope(part: &Part, band: usize, noise: f32) -> f32 {
    let relative = noise * part.audibility[band] / part.partitions[band];
    // A band without noise would seem to take the first bit of it for free.
    1.25 * part.audibility[band] * exp2(0.25 * log2(relative.max(1e-4)))
}
