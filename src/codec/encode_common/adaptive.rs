//! Adaptive quantization: how much finer or coarser than the picture each
//! macroblock should be quantised, from what is in it.
//!
//! An error of the same size is plain to see in a clear sky and lost in
//! grass. The structural similarity index (Wang, Bovik, Sheikh and
//! Simoncelli, 2004) puts it into numbers: over a small block of variance `v`
//! an error of mean square `e` takes about `e / (2 v + c)` off the index. If
//! that is what should be small in the end, bits are best spent where the
//! square of the quantizer's step follows `2 v + c`, as Huang, Ou, Su and Chen
//! work out in "Perceptual rate-distortion optimization using structural
//! similarity index as quality metric" (2010). Going all the way costs much
//! PSNR and leaves busy blocks smeared, so only a part of it is done.

use super::cost::Block;
use super::plane::Plane;
use crate::avx2::{self, Kernel};

/// The largest quantizer of 8-bit video.
const MAX_QP: u8 = 51;

/// The index's own constant: 0.03 of the range of samples, squared.
const LEAST: f64 = 0.03 * 0.03 * 255.0 * 255.0;

/// How much of the way to go.
const STRENGTH: f64 = 0.4;

/// The furthest a macroblock may get away from its picture.
const MOST_FINER: f64 = -8.0;
const MOST_COARSER: f64 = 6.0;

/// Below this mean, samples are dark: errors show more there than their size
/// says, on most screens as blotches. Black is at 16.
const DARK: f64 = 60.0;
/// How much finer black is quantised than anything that is not dark.
const DARK_FINER: f64 = 2.0;

/// What is in a picture, macroblock by macroblock.
#[derive(Debug, Clone, Default)]
pub(crate) struct Texture {
    /// What to add to the picture's quantizer. Their mean is 0.
    offsets: Vec<f32>,
}

/// Mean and variance of an 8x8 block.
#[inline(always)]
fn spread(block: Block<'_>) -> (f64, f64) {
    // By columns, each of which fits its number.
    let (mut sums, mut squares) = ([0u16; 8], [0u32; 8]);
    for r in 0..8 {
        let row = block.row::<8>(r);
        for x in 0..8 {
            sums[x] += u16::from(row[x]);
        }
        for x in 0..8 {
            squares[x] += u32::from(row[x]) * u32::from(row[x]);
        }
    }
    let sum: u32 = sums.into_iter().map(u32::from).sum();
    let squares: u32 = squares.into_iter().sum();
    let mean = f64::from(sum) / 64.0;
    (mean, f64::from(squares) / 64.0 - mean * mean)
}

/// What to add to the quantizer of each macroblock in a row, before the mean
/// of the picture is taken off. The plane's sizes are whole macroblocks.
pub(crate) fn measure_row(luma: &Plane, y: usize) -> Vec<f32> {
    avx2::run(MeasureRow { luma, y })
}

/// See [`measure_row`].
struct MeasureRow<'a> {
    luma: &'a Plane,
    y: usize,
}

impl Kernel for MeasureRow<'_> {
    type Output = Vec<f32>;

    #[inline(always)]
    fn run(self) -> Vec<f32> {
        let width = self.luma.width / 16;
        let mut out = Vec::with_capacity(width);
        for x in 0..width {
            let (mut mean, mut weight) = (0.0, 0.0);
            for (dx, dy) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
                let (m, variance) = spread(self.luma.block((x * 16 + dx) as i32, (self.y * 16 + dy) as i32));
                mean += m / 4.0;
                // An error weighs as much as in the average of the four.
                weight += LEAST / (2.0 * variance + LEAST) / 4.0;
            }
            // The step doubles with every six quantizers, and its square with
            // every three.
            let texture = -3.0 * STRENGTH * weight.log2();
            let dark = DARK_FINER * ((DARK - mean.max(16.0)) / (DARK - 16.0)).max(0.0);
            out.push((texture - dark) as f32);
        }
        out
    }
}

impl Texture {
    /// Takes the results of [`measure_row`] for a whole picture.
    pub(crate) fn new<'a>(rows: impl Iterator<Item = &'a [f32]>) -> Self {
        let mut offsets: Vec<f32> = rows.flatten().copied().collect();
        let mean = offsets.iter().map(|&o| f64::from(o)).sum::<f64>() / offsets.len() as f64;
        for offset in &mut offsets {
            *offset = (f64::from(*offset) - mean).clamp(MOST_FINER, MOST_COARSER) as f32;
        }
        Texture { offsets }
    }

    /// The quantizer of each macroblock in a picture whose own is `qp`.
    pub(crate) fn quantizers(&self, qp: f64) -> Vec<u8> {
        let of = |&offset: &f32| (qp + f64::from(offset)).round().clamp(0.0, MAX_QP.into()) as u8;
        self.offsets.iter().map(of).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(sample: impl Fn(usize, usize) -> u8) -> Plane {
        let mut plane = Plane::new(64, 32, 0);
        for (at, value) in plane.samples.iter_mut().enumerate() {
            *value = sample(at % 64, at / 64);
        }
        plane
    }

    fn quantizers(plane: &Plane, qp: f64) -> Vec<u8> {
        let rows = [0, 1].map(|y| measure_row(plane, y));
        Texture::new(rows.iter().map(Vec::as_slice)).quantizers(qp)
    }

    #[test]
    fn an_even_picture_keeps_its_quantizer() {
        assert_eq!(quantizers(&picture(|_, _| 90), 25.4), [25; 8]);
        assert_eq!(quantizers(&picture(|x, y| (x * 7 % 16 + y * 5 % 16) as u8 * 4 + 90), 30.0), [30; 8]);
        assert_eq!(quantizers(&picture(|_, _| 90), 80.0), [51; 8]);
        assert_eq!(quantizers(&picture(|_, _| 90), -4.0), [0; 8]);
    }

    #[test]
    fn flat_and_dark_blocks_get_finer_ones() {
        // Noise to the left, nothing to the right.
        let half = quantizers(&picture(|x, y| if x < 32 { (x * 37 + y * 91) as u8 | 64 } else { 100 }), 28.0);
        assert!(half[0] >= 31 && half[3] <= 25, "{half:?}");
        // One edge block is enough to need care: three quarters of it are flat.
        let edge = quantizers(&picture(|x, y| if x < 8 && y < 8 { (x * 80) as u8 } else { 100 }), 28.0);
        assert!(edge[0] <= 29, "{edge:?}");
        let dark = quantizers(&picture(|x, _| if x < 32 { 20 } else { 120 }), 28.0);
        assert!(dark[0] < 28 && dark[3] > 28, "{dark:?}");
    }
}
