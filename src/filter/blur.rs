//! Making pictures softer, and sharper.

use super::format::Picture;
use super::tone::check_planar;
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// The mean of a square around every sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoxBlur {
    /// For luma and for chroma, how far the square goes to each side.
    pub radius: [u32; 2],
    /// How often it is done. Three times come close to a Gaussian blur.
    pub times: [u32; 2],
}

impl BoxBlur {
    pub fn run(&self, picture: &mut Picture) -> Result<()> {
        check_planar(picture)?;
        for plane in 0..picture.planes.len() {
            let (radius, times) = (self.radius[plane.min(1)], self.times[plane.min(1)]);
            let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
            if radius as usize * 2 > width.min(height) {
                return Err(Error::Spec(format!(
                    "a blur over {radius} samples to each side is too much for {width}x{height}"
                )));
            }
            if radius == 0 || times == 0 {
                continue;
            }
            let radius = radius as usize;
            let mut row_before = vec![0; width];
            for row in picture.rows_mut(plane) {
                for _ in 0..times {
                    row_before.copy_from_slice(row);
                    mean_across(&row_before, row, radius);
                }
            }
            let stride = picture.strides[plane];
            for _ in 0..times {
                let from = std::mem::take(&mut picture.planes[plane]);
                let mut to = vec![0; stride * height];
                let sums = &mut vec![0; width];
                let samples = MeanDown { from: &from, to: &mut to, stride, height, radius, sums };
                avx2::run(samples);
                picture.planes[plane] = to;
            }
        }
        Ok(())
    }
}

/// A place at most `count` beside a row or column of so many samples, seen in a
/// mirror at its end.
#[inline(always)]
fn mirrored(at: isize, count: usize) -> usize {
    let count = count as isize;
    let at = if at < 0 { -1 - at } else { at };
    let at = if at >= count { 2 * count - 1 - at } else { at };
    at.clamp(0, count - 1) as usize
}

/// `1 / (2 * radius + 1)` of 2^24. The sums it is for have at most 23 bits.
fn share(radius: usize) -> u64 {
    let count = 2 * radius as u64 + 1;
    ((1 << 24) + count / 2) / count
}

fn mean_across(from: &[u8], to: &mut [u8], radius: usize) {
    let (width, share) = (from.len(), share(radius));
    let reach = radius as isize;
    let at = |place: isize| u32::from(from[mirrored(place, width)]);
    let mut sum: u32 = (-reach..=reach).map(at).sum();
    let mean = |sum: u32| ((u64::from(sum) * share + (1 << 23)) >> 24) as u8;
    let (first, last) = (radius.min(width), width.saturating_sub(radius + 1).max(radius.min(width)));
    for (x, to) in to[..first].iter_mut().enumerate() {
        *to = mean(sum);
        sum = sum + at(x as isize + reach + 1) - at(x as isize - reach);
    }
    let middle = to[first..last].iter_mut();
    // Without a look at the ends, where most of the samples are.
    for ((to, new), old) in middle.zip(&from[(first + radius + 1).min(width)..]).zip(from) {
        *to = mean(sum);
        sum = sum + u32::from(*new) - u32::from(*old);
    }
    for (x, to) in to.iter_mut().enumerate().skip(last) {
        *to = mean(sum);
        sum = sum + at(x as isize + reach + 1) - at(x as isize - reach);
    }
}

struct MeanDown<'a> {
    from: &'a [u8],
    to: &'a mut [u8],
    stride: usize,
    height: usize,
    radius: usize,
    /// One for each column, all 0.
    sums: &'a mut [u32],
}

impl Kernel for MeanDown<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let MeanDown { from, to, stride, height, radius, sums } = self;
        let (width, reach) = (sums.len(), radius as isize);
        let row = |at: isize| &from[mirrored(at, height) * stride..][..width];
        for at in -reach..=reach {
            for (sum, sample) in sums.iter_mut().zip(row(at)) {
                *sum += u32::from(*sample);
            }
        }
        // A float has 24 bits, more than the sum. The square is at most half of
        // the picture's side, so there is no sum above 2^22.
        let share = 1.0 / (2 * radius + 1) as f32;
        for (y, to) in to.chunks_mut(stride).take(height).enumerate() {
            let (new, old) = (row(y as isize + reach + 1), row(y as isize - reach));
            for (((to, sum), new), old) in to.iter_mut().zip(sums.iter_mut()).zip(new).zip(old) {
                *to = rounded(*sum as i32 as f32 * share);
                *sum = *sum + u32::from(*new) - u32::from(*old);
            }
        }
    }
}

/// The nearest whole number to one from 0 to 255.
///
/// At 2^23 the last bit of a float stands for 1. A cast would have to ask
/// whether the number is in range, and is slower by half.
#[inline(always)]
pub(super) fn rounded(number: f32) -> u8 {
    (number + 8_388_608.0).to_bits() as u8
}

/// Cut off what is not between 0 and 255.
#[inline(always)]
pub(super) fn limited(number: f32) -> f32 {
    let number = if number > 0.0 { number } else { 0.0 };
    if number < 255.0 { number } else { 255.0 }
}

/// How many rows are blurred across at once, and how many columns down.
const ROWS: usize = 8;
const COLUMNS: usize = 32;

/// A Gaussian blur, made of decaying tails to both sides.
///
/// This is the method of Alvarez and Mazorra, "Signal and image restoration
/// using shock filters and anisotropic diffusion" (1994), as described in
/// Getreuer, "A survey of Gaussian convolution algorithms" (2013). Every step
/// goes over the samples once in each direction, however wide the blur is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussBlur {
    /// Across and down.
    pub sigma: [f64; 2],
    /// More of them come closer to the bell curve.
    pub steps: u32,
    pub planes: [bool; 3],
}

/// The numbers for one direction.
#[derive(Clone, Copy)]
struct Tail {
    /// What is left of a sample one place further.
    decay: f32,
    /// What the first sample stands for: all those before it, equal to it.
    ends: f32,
    /// Brings the sum back to 1, after all steps.
    scale: f32,
}

impl Tail {
    fn new(sigma: f64, steps: u32) -> Self {
        let spread = sigma * sigma / (2.0 * f64::from(steps));
        let decay = (1.0 + 2.0 * spread - (1.0 + 4.0 * spread).sqrt()) / (2.0 * spread);
        Tail {
            decay: decay as f32,
            ends: (1.0 / (1.0 - decay)) as f32,
            scale: (decay / spread).powi(steps as i32) as f32,
        }
    }
}

impl GaussBlur {
    pub fn run(&self, picture: &mut Picture) -> Result<()> {
        check_planar(picture)?;
        // Below this the tails are nothing, and the numbers get out of hand.
        if self.sigma.iter().any(|&sigma| sigma.is_nan() || sigma < 0.01) || self.steps == 0 {
            return Ok(());
        }
        let [across, down] = self.sigma.map(|sigma| Tail::new(sigma, self.steps));
        let mut wide: Vec<f32> = Vec::new();
        let mut rows = Vec::new();
        for plane in 0..picture.planes.len() {
            if !self.planes[plane] {
                continue;
            }
            let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
            let stride = picture.strides[plane];
            let samples = &mut picture.planes[plane];
            wide.clear();
            wide.resize(width * height, 0.0);
            rows.clear();
            rows.resize(width, [0.0; ROWS]);
            let from = samples.chunks(stride * ROWS);
            for (from, to) in from.zip(wide.chunks_mut(width * ROWS)) {
                let steps = self.steps;
                avx2::run(TailsAcross { from, to, stride, rows: &mut rows, tail: across, steps });
            }
            for left in (0..width).step_by(COLUMNS) {
                let (wide, to) = (&mut wide[left..], &mut samples[left..]);
                let columns = COLUMNS.min(width - left);
                let sizes = (columns, width, stride, height);
                avx2::run(TailsDown { wide, to, sizes, tail: down, steps: self.steps });
            }
        }
        Ok(())
    }
}

struct TailsAcross<'a> {
    from: &'a [u8],
    to: &'a mut [f32],
    stride: usize,
    /// Room for the rows, turned so that those of one column are together.
    rows: &'a mut [[f32; ROWS]],
    tail: Tail,
    steps: u32,
}

impl Kernel for TailsAcross<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let TailsAcross { from, to, stride, rows, tail, steps } = self;
        let width = rows.len();
        for (lane, from) in from.chunks(stride).enumerate() {
            for (row, from) in rows.iter_mut().zip(from) {
                row[lane] = f32::from(*from);
            }
        }
        for _ in 0..steps {
            let mut kept = rows[0].map(|sample| sample * (tail.ends - 1.0) / tail.decay);
            for row in rows.iter_mut() {
                for (kept, sample) in kept.iter_mut().zip(row) {
                    *kept = *sample + tail.decay * *kept;
                    *sample = *kept;
                }
            }
            kept = kept.map(|sample| sample * (tail.ends - 1.0) / tail.decay);
            for row in rows.iter_mut().rev() {
                for (kept, sample) in kept.iter_mut().zip(row) {
                    *kept = *sample + tail.decay * *kept;
                    *sample = *kept;
                }
            }
        }
        for (lane, to) in to.chunks_mut(width).enumerate() {
            for (to, row) in to.iter_mut().zip(rows.iter()) {
                *to = row[lane] * tail.scale;
            }
        }
    }
}

struct TailsDown<'a> {
    wide: &'a mut [f32],
    to: &'a mut [u8],
    /// Columns to do, the distance of rows in `wide` and in `to`, and rows.
    sizes: (usize, usize, usize, usize),
    tail: Tail,
    steps: u32,
}

impl Kernel for TailsDown<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let TailsDown { wide, to, sizes: (columns, width, stride, height), tail, steps } = self;
        let first = (tail.ends - 1.0) / tail.decay;
        let mut kept = [0.0; COLUMNS];
        for _ in 0..steps {
            for (kept, sample) in kept.iter_mut().zip(&wide[..columns]) {
                *kept = *sample * first;
            }
            for row in wide.chunks_mut(width).take(height) {
                for (kept, sample) in kept.iter_mut().zip(&mut row[..columns]) {
                    *kept = *sample + tail.decay * *kept;
                    *sample = *kept;
                }
            }
            kept = kept.map(|sample| sample * first);
            for row in wide.chunks_mut(width).take(height).rev() {
                for (kept, sample) in kept.iter_mut().zip(&mut row[..columns]) {
                    *kept = *sample + tail.decay * *kept;
                    *sample = *kept;
                }
            }
        }
        let rows = wide.chunks(width).zip(to.chunks_mut(stride)).take(height);
        for (from, to) in rows {
            for (to, from) in to[..columns].iter_mut().zip(from) {
                *to = rounded(limited(*from * tail.scale));
            }
        }
    }
}

/// The widest square of [`Unsharp`].
pub const MAX_UNSHARP: u32 = 23;

/// Adds what a blur takes away, or takes it away for a negative `amount`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Unsharp {
    /// For luma and for chroma, how many samples the blur covers across and
    /// down. Both are odd.
    pub sizes: [(u32, u32); 2],
    pub amount: [f64; 2],
}

impl Unsharp {
    pub fn run(&self, picture: &mut Picture) -> Result<()> {
        check_planar(picture)?;
        for plane in 0..picture.planes.len() {
            let ((across, down), amount) = (self.sizes[plane.min(1)], self.amount[plane.min(1)]);
            let is_right = |size: u32| size % 2 == 1 && size <= MAX_UNSHARP;
            if !is_right(across) || !is_right(down) {
                return Err(Error::Spec(format!(
                    "{across}x{down} is not a square of odd sides up to {MAX_UNSHARP}"
                )));
            }
            if amount == 0.0 {
                continue;
            }
            let (across, down) = (bell(across), bell(down));
            let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
            let stride = picture.strides[plane];
            let from = std::mem::take(&mut picture.planes[plane]);
            let mut to = vec![0; stride * height];
            // As many rows as the blur covers, blurred across.
            let mut kept = vec![0.0_f32; width * down.len()];
            let mut padded = vec![0.0_f32; width + across.len()];
            let reach = down.len() / 2;
            let mut next = 0;
            for (y, to) in to.chunks_mut(stride).enumerate() {
                while next <= (y + reach).min(height - 1) {
                    let from = &from[next * stride..][..width];
                    let to = &mut kept[next % down.len() * width..][..width];
                    avx2::run(SumAcross { from, to, padded: &mut padded, shares: &across });
                    next += 1;
                }
                let rows: Vec<&[f32]> = (0..down.len())
                    .map(|n| (y + n).saturating_sub(reach).min(height - 1))
                    .map(|row| &kept[row % down.len() * width..][..width])
                    .collect();
                let from = &from[y * stride..][..width];
                let amount = amount as f32;
                avx2::run(Sharpen { from, rows: &rows, shares: &down, amount, to: &mut to[..width] });
            }
            picture.planes[plane] = to;
        }
        Ok(())
    }
}

/// A row of Pascal's triangle with `count` numbers, which add up to 1.
fn bell(count: u32) -> Vec<f32> {
    let mut row = vec![1.0_f64];
    for _ in 1..count {
        let halves = |n: usize| row.get(n).copied().unwrap_or(0.0) / 2.0;
        row = (0..=row.len()).map(|n| halves(n) + if n > 0 { halves(n - 1) } else { 0.0 }).collect();
    }
    row.into_iter().map(|share| share as f32).collect()
}

struct SumAcross<'a> {
    from: &'a [u8],
    to: &'a mut [f32],
    padded: &'a mut [f32],
    shares: &'a [f32],
}

impl Kernel for SumAcross<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let SumAcross { from, to, padded, shares } = self;
        let (width, reach) = (from.len(), shares.len() / 2);
        padded[..reach].fill(f32::from(from[0]));
        for (to, from) in padded[reach..].iter_mut().zip(from) {
            *to = f32::from(*from);
        }
        padded[reach + width..].fill(f32::from(from[width - 1]));
        to.fill(0.0);
        for (n, share) in shares.iter().enumerate() {
            for (to, from) in to.iter_mut().zip(&padded[n..n + width]) {
                *to += *from * share;
            }
        }
    }
}

struct Sharpen<'a> {
    from: &'a [u8],
    rows: &'a [&'a [f32]],
    shares: &'a [f32],
    amount: f32,
    to: &'a mut [u8],
}

impl Kernel for Sharpen<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const BLOCK: usize = 64;
        let Sharpen { from, rows, shares, amount, to } = self;
        for (n, (to, from)) in to.chunks_mut(BLOCK).zip(from.chunks(BLOCK)).enumerate() {
            let mut soft = [0.0_f32; BLOCK];
            for (row, share) in rows.iter().zip(shares) {
                for (soft, sample) in soft.iter_mut().zip(&row[n * BLOCK..]) {
                    *soft += *sample * share;
                }
            }
            for ((to, from), soft) in to.iter_mut().zip(from).zip(&soft) {
                let from = f32::from(*from);
                *to = rounded(limited(from + (from - soft) * amount));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::PixelFormat;
    use super::*;

    /// A dark picture with one white sample.
    fn dot(x: usize, y: usize) -> Picture {
        let mut picture = Picture::new(PixelFormat::Gray, 32, 32).unwrap();
        picture.strides[0] = 35;
        picture.planes[0] = vec![0; 35 * 32];
        picture.planes[0][y * 35 + x] = 255;
        picture
    }

    /// The numbers are ffmpeg's.
    #[test]
    fn dots_spread_as_in_ffmpeg() {
        let mut picture = dot(16, 16);
        BoxBlur { radius: [2; 2], times: [2; 2] }.run(&mut picture).unwrap();
        assert_eq!(picture.row(0, 16)[11..22], [0, 2, 4, 6, 8, 10, 8, 6, 4, 2, 0]);
        let mut picture = dot(0, 0);
        BoxBlur { radius: [2; 2], times: [1; 2] }.run(&mut picture).unwrap();
        assert_eq!([picture.row(0, 1)[..4].to_vec(), picture.row(0, 2)[..4].to_vec()], [
            vec![41, 41, 20, 0],
            vec![20, 20, 10, 0]
        ]);

        let blur = |sigma, steps| GaussBlur { sigma: [sigma; 2], steps, planes: [true; 3] };
        for (x, y, steps, wanted) in [
            (16, 16, 1, [28, 14, 7, 4, 2]),
            (0, 0, 1, [113, 57, 28, 14, 7]),
            (16, 16, 3, [15, 11, 6, 3, 1]),
            (0, 0, 3, [73, 47, 25, 12, 5]),
        ] {
            let mut picture = dot(x, y);
            blur(2.0, steps).run(&mut picture).unwrap();
            let made = &picture.row(0, y)[x..x + 5];
            assert!(made.iter().zip(wanted).all(|(a, b)| a.abs_diff(b) <= 1), "{steps}: {made:?}");
        }

        let soft = |sizes| Unsharp { sizes: [sizes; 2], amount: [-1.0; 2] };
        let mut picture = dot(16, 16);
        soft((5, 5)).run(&mut picture).unwrap();
        assert_eq!(picture.row(0, 16)[13..20], [0, 6, 24, 36, 24, 6, 0]);
        assert_eq!(picture.row(0, 14)[13..20], [0, 1, 4, 6, 4, 1, 0]);
        let mut picture = dot(0, 0);
        soft((7, 3)).run(&mut picture).unwrap();
        assert_eq!(picture.row(0, 0)[..5], [126, 66, 21, 3, 0]);
        assert_eq!(picture.row(0, 1)[..5], [42, 22, 7, 1, 0]);
    }

    /// Plain pictures of any size stay plain, up to the last sample.
    #[test]
    fn plain_pictures_stay_plain() {
        for (width, height) in [(1, 1), (2, 3), (7, 50), (65, 9), (130, 33)] {
            for value in [0, 1, 127, 254, 255] {
                let mut picture = Picture::new(PixelFormat::Yuv420p, width, height).unwrap();
                picture.planes.iter_mut().for_each(|plane| plane.fill(value));
                let before = picture.clone();
                let most = width.min(height).div_ceil(2) / 2;
                BoxBlur { radius: [most; 2], times: [3; 2] }.run(&mut picture).unwrap();
                GaussBlur { sigma: [3.0, 40.0], steps: 2, planes: [true; 3] }
                    .run(&mut picture)
                    .unwrap();
                Unsharp { sizes: [(23, 3); 2], amount: [5.0, -2.0] }.run(&mut picture).unwrap();
                assert_eq!(picture, before, "{width}x{height} of {value}");
            }
        }
        let mut small = Picture::new(PixelFormat::Yuv420p, 8, 8).unwrap();
        assert!(BoxBlur { radius: [2, 3], times: [1; 2] }.run(&mut small).is_err());
        assert!(Unsharp { sizes: [(4, 3); 2], amount: [1.0; 2] }.run(&mut small).is_err());
    }
}
