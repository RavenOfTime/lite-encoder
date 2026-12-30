//! Which macroblocks get finer steps (RFC 6386, 9.3).
//!
//! Errors show in flat areas and hide among much detail. So the step follows the
//! variance of the samples, in the four sizes that a frame can have.

use super::macroblock::Samples;
use super::rows::{in_parallel, Source};
use crate::codec::vp8::tables::AC_FACTORS;

/// How much of the difference in detail the steps follow. More makes files larger
/// at the same PSNR, and hardly any smaller at the same SSIM.
const STRENGTH: f32 = 0.35;

/// Four quantizers, and which of them each macroblock has, row by row.
pub struct Segments {
    pub quantizers: [u8; 4],
    pub map: Vec<u8>,
}

impl Segments {
    /// All macroblocks with the same quantizer.
    pub fn one(source: &Source, quantizer: u8) -> Self {
        Segments { quantizers: [quantizer; 4], map: vec![0; source.columns() * source.rows()] }
    }

    /// Whether there is more than one quantizer.
    pub fn are_different(&self) -> bool {
        self.quantizers.iter().any(|&quantizer| quantizer != self.quantizers[0])
    }

    /// What suits the picture, with `quantizer` for the parts with as much detail
    /// as there is in the mean.
    pub fn new(source: &Source, quantizer: u8, threads: usize) -> Self {
        // Nothing for those that nobody sees.
        let of_place = |column: usize, row: usize| {
            (!source.is_hidden(column, row)).then(|| detail(&source.macroblock(column, row)))
        };
        let details: Vec<Option<f32>> = in_parallel(source.rows(), threads, |row| {
            (0..source.columns()).map(|column| of_place(column, row)).collect::<Vec<_>>()
        })
        .concat();
        let (sum, count) = details.iter().flatten().fold((0.0, 0u32), |(sum, count), d| (sum + d, count + 1));
        if count == 0 {
            return Self::one(source, quantizer);
        }
        let mean = sum / count as f32;
        // Around four centres, moved to the mean of what is near them until that
        // changes nothing much.
        let all = || details.iter().flatten().copied();
        let (least, most) = (all().fold(f32::MAX, f32::min), all().fold(f32::MIN, f32::max));
        let mut centres: [f32; 4] = std::array::from_fn(|i| least + (most - least) * (i as f32 + 0.5) / 4.0);
        let nearest = |centres: &[f32; 4], d: f32| {
            (1..4).fold(0, |best, i| if (centres[i] - d).abs() < (centres[best] - d).abs() { i } else { best })
        };
        for _ in 0..12 {
            let mut sums = [(0.0, 0u32); 4];
            for &d in details.iter().flatten() {
                let sum = &mut sums[nearest(&centres, d)];
                *sum = (sum.0 + d, sum.1 + 1);
            }
            for (centre, (sum, count)) in centres.iter_mut().zip(sums) {
                if count > 0 {
                    *centre = sum / count as f32;
                }
            }
        }
        let step = f32::from(AC_FACTORS[usize::from(quantizer)]);
        let quantizers = centres.map(|centre| nearest_step(step * (STRENGTH * (centre - mean)).exp2()));
        let map = details.iter().map(|&d| d.map_or(0, |d| nearest(&centres, d) as u8)).collect();
        Segments { quantizers, map }
    }
}

fn nearest_step(step: f32) -> u8 {
    let from = AC_FACTORS.partition_point(|&factor| f32::from(factor) < step).min(127);
    let below = from.saturating_sub(1);
    let distance = |i: usize| (f32::from(AC_FACTORS[i]) - step).abs();
    if distance(below) < distance(from) { below as u8 } else { from as u8 }
}

/// Half the binary logarithm of the variance of the luma of a macroblock.
fn detail(samples: &Samples) -> f32 {
    let (mut sum, mut squares) = (0, 0);
    for &sample in samples[..16].as_flattened() {
        sum += u32::from(sample);
        squares += u32::from(sample) * u32::from(sample);
    }
    // At most 2^24 for the square of the sum in 256ths. Differences among the
    // flattest are of no interest.
    let variance = (squares - ((u64::from(sum) * u64::from(sum)) >> 8) as u32) as f32 / 256.0;
    (variance + 20.0).log2() / 2.0
}
