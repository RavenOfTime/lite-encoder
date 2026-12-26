//! Taking noise out of a film.

use super::format::{Picture, PixelFormat};
use super::tone::check_planar;
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// Noise differs from one sample to the next, and from one picture to the next.
/// So every sample is moved towards those around it that are nearly alike, and
/// then towards what was made of the picture before. What differs by more than
/// a limit has no say: that is an edge, or something that has moved.
#[derive(Debug, Clone)]
pub struct Denoiser {
    /// For luma and for chroma. 0 is off.
    space: [f64; 2],
    time: [f64; 2],
    /// The picture before, as it was made.
    before: Option<Before>,
}

#[derive(Debug, Clone)]
struct Before {
    format: PixelFormat,
    size: (u32, u32),
    planes: Vec<Vec<f32>>,
}

/// The limits for a strength of 1. They were chosen on films with noise of two
/// strengths added, so that as little as possible of both is left and lost.
const SPACE_LIMIT: f64 = 2.5;
const TIME_LIMIT: f64 = 2.0;
/// What a neighbour with the same value counts, next to 1 for the sample.
const SPACE_SHARE: f32 = 0.5;
/// What the picture before counts where nothing has changed.
const TIME_SHARE: f32 = 0.75;

/// Samples that are done together.
const BLOCK: usize = 16;

impl Denoiser {
    /// The strengths are those of ffmpeg's `hqdn3d`, for luma and for chroma.
    pub fn new(space: [f64; 2], time: [f64; 2]) -> Self {
        Denoiser { space, time, before: None }
    }

    /// The pictures of a film have to come one after the other.
    pub fn run(&mut self, picture: &mut Picture) -> Result<()> {
        check_planar(picture)?;
        let size = (picture.width, picture.height);
        let before = self.before.take();
        let before = before.filter(|before| (before.format, before.size) == (picture.format, size));
        let is_first = before.is_none();
        let mut planes = before.map_or(Vec::new(), |before| before.planes);
        for plane in 0..picture.planes.len() {
            let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
            if is_first {
                planes.push(vec![0.0; width * height]);
            }
            let Some(kept) = planes.get_mut(plane) else {
                return Err(Error::Spec("the picture before had fewer planes".into()));
            };
            // At 0 only equal samples would count, which changes nothing.
            let part = |limit: f64, strength: f64| (1.0 / (limit * strength).max(1e-6)) as f32;
            let space = part(SPACE_LIMIT, self.space[plane.min(1)]);
            let time = part(TIME_LIMIT, self.time[plane.min(1)]);
            let share = if is_first { 0.0 } else { TIME_SHARE };
            // Three rows as they were, with one more sample at each end and room
            // for a whole block.
            let mut rows = [0, 1, 2].map(|_| vec![0.0_f32; width + 2 + BLOCK]);
            let mut next = vec![0.0_f32; width.next_multiple_of(BLOCK)];
            load(&mut rows[1], picture.row(plane, 0));
            load(&mut rows[2], picture.row(plane, 1.min(height - 1)));
            let first = rows[1].clone();
            rows[0].copy_from_slice(&first);
            for y in 0..height {
                let near = [&rows[0][..], &rows[1][..], &rows[2][..]];
                let kept = &mut kept[y * width..][..width];
                next[..width].copy_from_slice(kept);
                avx2::run(Calm { rows: near, kept: &mut next, space, time, share });
                kept.copy_from_slice(&next[..width]);
                rows.rotate_left(1);
                load(&mut rows[2], picture.row(plane, (y + 2).min(height - 1)));
                let stride = picture.strides[plane];
                let to = &mut picture.planes[plane][y * stride..][..width];
                avx2::run(Store { from: kept, to });
            }
        }
        self.before = Some(Before { format: picture.format, size, planes });
        Ok(())
    }
}

/// A row of samples with the first and the last one repeated.
fn load(to: &mut [f32], from: &[u8]) {
    let (Some(first), Some(last)) = (from.first(), from.last()) else {
        return;
    };
    to[0] = f32::from(*first);
    for (to, from) in to[1..].iter_mut().zip(from) {
        *to = f32::from(*from);
    }
    to[1 + from.len()..].fill(f32::from(*last));
}

struct Store<'a> {
    from: &'a [f32],
    to: &'a mut [u8],
}

impl Kernel for Store<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (to, from) in self.to.iter_mut().zip(self.from) {
            *to = super::blur::rounded(*from);
        }
    }
}

struct Calm<'a> {
    /// The rows above, at and below the samples.
    rows: [&'a [f32]; 3],
    /// What was made of the picture before, and then of this one. Whole blocks.
    kept: &'a mut [f32],
    /// 1 by the limit.
    space: f32,
    time: f32,
    share: f32,
}

impl Kernel for Calm<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Calm { rows, kept, space, time, share } = self;
        for (n, kept) in kept.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            let at = n * BLOCK;
            let mut here = [0.0; BLOCK];
            take(rows[1], at + 1, &mut here);
            let mut sums = [0.0; BLOCK];
            let mut shares = [1.0; BLOCK];
            for (y, row) in rows.iter().enumerate() {
                for x in 0..3 {
                    if (x, y) == (1, 1) {
                        continue;
                    }
                    let mut near = [0.0; BLOCK];
                    take(row, at + x, &mut near);
                    for i in 0..BLOCK {
                        let away = near[i] - here[i];
                        let part = above_zero(1.0 - away.abs() * space) * SPACE_SHARE;
                        sums[i] += part * away;
                        shares[i] += part;
                    }
                }
            }
            for i in 0..BLOCK {
                let calm = here[i] + sums[i] / shares[i];
                let away = kept[i] - calm;
                kept[i] = calm + away * above_zero(1.0 - away.abs() * time) * share;
            }
        }
    }
}

#[inline(always)]
fn above_zero(number: f32) -> f32 {
    if number > 0.0 { number } else { 0.0 }
}

#[inline(always)]
fn take(row: &[f32], at: usize, to: &mut [f32; BLOCK]) {
    if let Some(from) = row.get(at..).and_then(|row| row.first_chunk::<BLOCK>()) {
        *to = *from;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture with a step in the middle, and noise from a seed.
    fn seen(seed: u32, noise: u32) -> Picture {
        let mut picture = Picture::new(PixelFormat::Yuv420p, 70, 44).unwrap();
        let mut state = seed;
        for (plane, samples) in picture.planes.iter_mut().enumerate() {
            let width = if plane == 0 { 70 } else { 35 };
            for (at, sample) in samples.iter_mut().enumerate() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let base = if at % width < width / 2 { 60 } else { 180 };
                *sample = (base + (state >> 16) % (2 * noise + 1) - noise) as u8;
            }
        }
        picture
    }

    fn error(a: &Picture, b: &Picture) -> f64 {
        let square = |(a, b): (&u8, &u8)| f64::from(a.abs_diff(*b)).powi(2);
        let sum: f64 = a.planes[0].iter().zip(&b.planes[0]).map(square).sum();
        sum / a.planes[0].len() as f64
    }

    #[test]
    fn noise_goes_and_edges_stay() {
        let clean = seen(1, 0);
        let mut still = clean.clone();
        Denoiser::new([4.0, 3.0], [6.0, 4.5]).run(&mut still).unwrap();
        assert_eq!(still, clean);

        let mut denoiser = Denoiser::new([4.0, 3.0], [6.0, 4.5]);
        let mut last = (0.0, 0.0);
        for seed in 1..9 {
            let mut picture = seen(seed, 6);
            let before = error(&picture, &clean);
            denoiser.run(&mut picture).unwrap();
            last = (before, error(&picture, &clean));
        }
        assert!(last.1 < last.0 / 5.0, "{last:?}");
        // A cut leaves nothing of the scene before.
        let mut dark = clean.clone();
        dark.planes.iter_mut().for_each(|plane| plane.fill(5));
        let wanted = dark.clone();
        denoiser.run(&mut dark).unwrap();
        assert_eq!(dark, wanted);
        let mut small = Picture::new(PixelFormat::Yuv420p, 1, 1).unwrap();
        denoiser.run(&mut small).unwrap();
    }

    #[test]
    fn a_strength_of_zero_is_off() {
        let mut denoiser = Denoiser::new([0.0; 2], [0.0; 2]);
        for seed in 1..4 {
            let mut picture = seen(seed, 9);
            denoiser.run(&mut picture).unwrap();
            assert_eq!(picture, seen(seed, 9));
        }
    }
}
