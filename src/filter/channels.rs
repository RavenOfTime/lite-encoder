//! Mixing red, green and blue of YUV pictures.

use super::format::{Picture, PixelFormat};
use super::{Matrix, Range};
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// Makes new red, green and blue out of the old ones.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelMixer {
    /// Rows for the new red, green and blue, columns for the old ones.
    mix: [[f32; 3]; 3],
    to_rgb: [[f32; 3]; 3],
    to_yuv: [[f32; 3]; 3],
    /// Black in luma, and the steps to white in luma and to the ends of chroma.
    black: f32,
    spans: [f32; 2],
}

impl ChannelMixer {
    /// `matrix` and `range` are those of the pictures.
    pub fn new(mix: [[f64; 3]; 3], matrix: Matrix, range: Range) -> Self {
        let single = |rows: [[f64; 3]; 3]| rows.map(|row| row.map(|number| number as f32));
        let (black, spans) = match range {
            Range::Limited => (16.0, [219.0, 224.0]),
            Range::Full => (0.0, [255.0, 255.0]),
        };
        ChannelMixer {
            mix: single(mix),
            to_rgb: single(matrix.yuv_to_rgb()),
            to_yuv: single(matrix.rgb_to_yuv()),
            black,
            spans,
        }
    }

    pub fn run(&self, picture: &mut Picture) -> Result<()> {
        picture.check()?;
        if picture.format != PixelFormat::Yuv420p {
            return Err(Error::Spec(format!("this filter does not work on {}", picture.format.name())));
        }
        let (width, height) = (picture.width as usize, picture.height as usize);
        let half = width.div_ceil(2);
        let strides = [picture.strides[0], picture.strides[1], picture.strides[2]];
        let [luma, u, v] = &mut picture.planes[..] else {
            return Err(Error::Spec("yuv420p has three planes".into()));
        };
        let chroma = u.chunks_mut(strides[1]).zip(v.chunks_mut(strides[2]));
        let mut spare = vec![0; width];
        for (y, (rows, (u, v))) in luma.chunks_mut(2 * strides[0]).zip(chroma).enumerate() {
            let (first, second) = rows.split_at_mut(strides[0].min(rows.len()));
            let first = &mut first[..width];
            // The last row of an odd number stands for two.
            let second = if 2 * y + 1 < height {
                &mut second[..width]
            } else {
                spare.copy_from_slice(first);
                &mut spare[..]
            };
            let (u, v) = (&mut u[..half], &mut v[..half]);
            avx2::run(MixRows { mixer: self, luma: [first, second], u, v });
        }
        Ok(())
    }
}

/// Samples of chroma that are done together.
const BLOCK: usize = 16;

struct MixRows<'a> {
    mixer: &'a ChannelMixer,
    luma: [&'a mut [u8]; 2],
    u: &'a mut [u8],
    v: &'a mut [u8],
}

impl Kernel for MixRows<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let MixRows { mixer, luma: [first, second], u, v } = self;
        let luma = first.chunks_mut(2 * BLOCK).zip(second.chunks_mut(2 * BLOCK));
        for ((first, second), (u, v)) in luma.zip(u.chunks_mut(BLOCK).zip(v.chunks_mut(BLOCK))) {
            block(mixer, [first, second], u, v);
        }
    }
}

/// `a * x + b * y + c * z`.
#[inline(always)]
fn dot(row: &[f32; 3], x: f32, y: f32, z: f32) -> f32 {
    row[0] * x + row[1] * y + row[2] * z
}

#[inline(always)]
fn whole(number: f32) -> u8 {
    super::blur::rounded(super::blur::limited(number))
}

#[inline(always)]
fn unit(number: f32) -> f32 {
    let number = if number > 0.0 { number } else { 0.0 };
    if number < 1.0 { number } else { 1.0 }
}

#[inline(always)]
fn block(mixer: &ChannelMixer, luma: [&mut [u8]; 2], u: &mut [u8], v: &mut [u8]) {
    let ChannelMixer { mix, to_rgb, to_yuv, black, spans: [span, colours] } = mixer;
    // What chroma adds to red, green and blue, once for each sample of luma.
    let mut tint = [[0.0_f32; 2 * BLOCK]; 3];
    for x in 0..2 * BLOCK {
        let at = (x / 2).min(u.len() - 1);
        let (u, v) = (f32::from(u[at]) - 128.0, f32::from(v[at]) - 128.0);
        for (tint, row) in tint.iter_mut().zip(to_rgb) {
            tint[x] = (row[1] * u + row[2] * v) / colours;
        }
    }
    let mut sums = [[0.0_f32; 2 * BLOCK]; 3];
    for row in luma {
        let mut old = [0.0_f32; 2 * BLOCK];
        let last = f32::from(row[row.len() - 1]);
        old.fill((last - black) / span);
        for (old, sample) in old.iter_mut().zip(row.iter()) {
            *old = (f32::from(*sample) - black) / span;
        }
        let mut new = [0.0_f32; 2 * BLOCK];
        let [reds, greens, blues] = &mut sums;
        for x in 0..2 * BLOCK {
            let (red, green, blue) =
                (unit(old[x] + tint[0][x]), unit(old[x] + tint[1][x]), unit(old[x] + tint[2][x]));
            let mixed = [
                unit(dot(&mix[0], red, green, blue)),
                unit(dot(&mix[1], red, green, blue)),
                unit(dot(&mix[2], red, green, blue)),
            ];
            reds[x] += mixed[0];
            greens[x] += mixed[1];
            blues[x] += mixed[2];
            new[x] = dot(&to_yuv[0], mixed[0], mixed[1], mixed[2]) * span + black;
        }
        for (sample, new) in row.iter_mut().zip(&new) {
            *sample = whole(*new);
        }
    }
    for (x, (u, v)) in u.iter_mut().zip(v).enumerate() {
        let [red, green, blue] = [0, 1, 2].map(|n| (sums[n][2 * x] + sums[n][2 * x + 1]) / 4.0);
        *u = whole(dot(&to_yuv[1], red, green, blue) * colours + 128.0);
        *v = whole(dot(&to_yuv[2], red, green, blue) * colours + 128.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAME: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    fn plain(width: u32, height: u32, colour: [u8; 3]) -> Picture {
        let mut picture = Picture::new(PixelFormat::Yuv420p, width, height).unwrap();
        for (plane, value) in picture.planes.iter_mut().zip(colour) {
            plane.fill(value);
        }
        picture
    }

    /// Colours as Y, U and V, with the matrix of BT.601.
    #[test]
    fn channels_go_where_they_are_sent() {
        let swapped = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
        let grey = [[0.3, 0.4, 0.3]; 3];
        for (width, height) in [(1, 1), (7, 5), (32, 2), (70, 3)] {
            for (mix, from, to) in [
                (SAME, [81, 90, 240], [81, 90, 240]),
                (SAME, [120, 140, 110], [120, 140, 110]),
                (swapped, [81, 90, 240], [41, 240, 110]),
                (grey, [81, 90, 240], [82, 128, 128]),
                // Twice the light is white, and no more than that.
                ([[2.0, 2.0, 2.0]; 3], [180, 128, 128], [235, 128, 128]),
            ] {
                let mut picture = plain(width, height, from);
                ChannelMixer::new(mix, Matrix::Bt601, Range::Limited).run(&mut picture).unwrap();
                assert_eq!(picture, plain(width, height, to), "{width}x{height} {from:?}");
            }
        }
    }
}
