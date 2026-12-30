//! From samples to coefficients, for the encoder.
//!
//! A row of macroblocks first becomes samples of 10 bits with twice as many lines
//! of chroma, then coefficients in the order of the stream.

use super::transform::{scan, LEFT_OVER};
use crate::avx2::{self, Kernel};
use crate::media::Frame;

/// Lines of a row of macroblocks, in luma as in the chroma of 4:2:2.
const LINES: usize = 16;

/// A sample of 8 bits as one of 10, with 0 in the middle of the range.
#[inline(always)]
fn deep(sample: i16) -> i16 {
    4 * sample - 512
}

/// The samples of a row of macroblocks, less 512, with whole macroblocks.
#[derive(Debug, Default)]
pub struct Strip {
    planes: [Vec<i16>; 3],
    strides: [usize; 3],
}

impl Strip {
    /// Takes the row at `row` of `frame`. What there is not repeats the last
    /// column and the last line. Samples of the full range are brought to the one of
    /// video, the only one that ProRes has.
    pub fn fill(&mut self, frame: &Frame, row: usize, is_full_range: bool) {
        let (width, height) = (frame.width as usize, frame.height as usize);
        let mbs = width.div_ceil(16);
        self.strides = [16 * mbs, 8 * mbs, 8 * mbs];
        for (plane, out) in self.planes.iter_mut().enumerate() {
            let stride = self.strides[plane];
            out.resize(LINES * stride, 0);
            let (width, height) = match plane {
                0 => (width, height),
                _ => (width.div_ceil(2), height.div_ceil(2)),
            };
            let line = |y: usize| &frame.planes[plane][y.min(height - 1) * frame.strides[plane]..][..width];
            if plane == 0 {
                for (y, out) in out.chunks_exact_mut(stride).enumerate() {
                    avx2::run(Deepen { from: line(LINES * row + y), out });
                }
                continue;
            }
            for (y, out) in out.chunks_exact_mut(2 * stride).enumerate() {
                let y = LINES / 2 * row + y;
                let (upper, lower) = out.split_at_mut(stride);
                let rows = [line(y.saturating_sub(1)), line(y), line(y + 1)];
                avx2::run(Between { rows, upper, lower });
            }
        }
        if is_full_range {
            // Luma from 0 to 255 has 876 steps from 64 on, chroma 896 around the middle.
            let [luma, cb, cr] = &mut self.planes;
            avx2::run(Narrow { samples: luma, steps: 876, zero: -512, becomes: 64 - 512 });
            avx2::run(Narrow { samples: cb, steps: 896, zero: 0, becomes: 0 });
            avx2::run(Narrow { samples: cr, steps: 896, zero: 0, becomes: 0 });
        }
    }
}

/// Fills `out` behind what is there from `width` on.
#[inline(always)]
fn repeat_last(out: &mut [i16], width: usize) {
    let last = out[width - 1];
    out[width..].fill(last);
}

/// Brings samples to a smaller range, in which 4 times 255 of them are so many
/// `steps`, and the one that is `zero` becomes another one.
struct Narrow<'a> {
    samples: &'a mut [i16],
    steps: i32,
    zero: i32,
    becomes: i32,
}

impl Kernel for Narrow<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let factor = ((self.steps << 14) + 510) / 1020;
        let rest = (self.becomes << 14) - self.zero * factor + (1 << 13);
        for sample in self.samples {
            *sample = ((i32::from(*sample) * factor + rest) >> 14) as i16;
        }
    }
}

struct Deepen<'a> {
    from: &'a [u8],
    out: &'a mut [i16],
}

impl Kernel for Deepen<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (out, &from) in self.out.iter_mut().zip(self.from) {
            *out = deep(from.into());
        }
        repeat_last(self.out, self.from.len());
    }
}

/// Makes two lines of chroma of one, which lies in the middle between them: half
/// of each step to the lines around it. Their mean is that line again, so that
/// 4:2:0 made of the file has the chroma it had.
struct Between<'a> {
    /// The line above, this one and the one below.
    rows: [&'a [u8]; 3],
    upper: &'a mut [i16],
    lower: &'a mut [i16],
}

impl Kernel for Between<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Between { rows: [above, this, below], upper, lower } = self;
        let width = this.len();
        for ((((up, low), &above), &this), &below) in
            upper.iter_mut().zip(lower.iter_mut()).zip(above).zip(this).zip(below)
        {
            let [above, this, below] = [above, this, below].map(i16::from);
            let (first, second) = (this - above, below - this);
            // Nothing beyond the lines around it, and flat at a peak.
            let most = 2 * first.abs().min(second.abs());
            let most = if (first ^ second) < 0 { 0 } else { most };
            let step = ((below - above) >> 1).max(-most).min(most);
            *up = deep(this) - step;
            *low = deep(this) + step;
        }
        repeat_last(upper, width);
        repeat_last(lower, width);
    }
}

/// How many blocks of a plane a macroblock has.
pub const BLOCKS_PER_MB: [usize; 3] = [4, 2, 2];

/// Transforms the blocks of a plane of a slice of `mbs` macroblocks.
pub struct Forward<'a> {
    pub strip: &'a Strip,
    pub plane: usize,
    pub first_mb: usize,
    pub mbs: usize,
    /// For each place in the order of the stream the coefficients of all blocks
    /// there, still to be multiplied by [`leftover`].
    pub out: &'a mut [f32],
}

impl Kernel for Forward<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Forward { strip, plane, first_mb, mbs, out } = self;
        let (samples, stride) = (&strip.planes[plane][..], strip.strides[plane]);
        let blocks = mbs * BLOCKS_PER_MB[plane];
        let places = scan(true);
        // Eight blocks at a time, one in each lane.
        for first in (0..blocks).step_by(8) {
            let count = (blocks - first).min(8);
            let mut starts = [0; 8];
            for (i, start) in starts.iter_mut().enumerate() {
                // Those that there are not are the last one again.
                let block = first + i.min(count - 1);
                let (mb, x, y) = match plane {
                    0 => (block / 4, block % 2, block / 2 % 2),
                    _ => (block / 2, 0, block % 2),
                };
                let width = if plane == 0 { 16 } else { 8 };
                *start = (first_mb + mb) * width + 8 * x + 8 * y * stride;
            }
            // Four samples in each number: those of a line in eight blocks, and so on
            // for eight lines.
            let mut fours = [[[0; 8]; 8]; 2];
            for (i, start) in starts.into_iter().enumerate() {
                for y in 0..8 {
                    let line: &[i16; 8] = samples[start + y * stride..].first_chunk().expect("eight samples");
                    fours[0][i][y] = packed([line[0], line[1], line[2], line[3]]);
                    fours[1][i][y] = packed([line[4], line[5], line[6], line[7]]);
                }
            }
            let mut rows = [[0; 64]; 8];
            for (half, rows) in rows.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                turn(&fours[half], rows);
            }
            let mut across = [[0.0; 64]; 8];
            forward(&rows, &mut across);
            let mut columns = [[0.0; 64]; 8];
            for (u, row) in across.iter().enumerate() {
                for (y, eight) in row.as_chunks::<8>().0.iter().enumerate() {
                    columns[y][8 * u..][..8].copy_from_slice(eight);
                }
            }
            // The first array again: a new one would have to be filled with zeros.
            let done = &mut across;
            forward(&columns, done);
            // Checked once here and not for each place.
            let done = done.as_flattened();
            for (&place, out) in places.iter().zip(out.chunks_exact_mut(blocks)) {
                let (u, v) = (usize::from(place / 8), usize::from(place % 8));
                let lanes: &[f32; 8] = done[64 * v + 8 * u..].first_chunk().expect("eight lanes");
                // The length known, this is a single instruction.
                match out[first..].first_chunk_mut::<8>() {
                    Some(out) => *out = *lanes,
                    None => out[first..].copy_from_slice(&lanes[..count]),
                }
            }
        }
    }
}

/// What to multiply the coefficient at each place of the stream by, for weights and
/// a quantiser of 1.
pub fn leftover() -> [f32; 64] {
    // A coefficient of the stream is 4 of the transform, whose fast form leaves a
    // factor to each row and each column, and 8 to all.
    scan(true).map(|place| (4.0 / (8.0 * LEFT_OVER[usize::from(place / 8)] * LEFT_OVER[usize::from(place % 8)])) as f32)
}

/// 64 transforms of eight values each, those at the same place of all rows: the fast
/// one of Arai, Agui and Nakajima, with 5 multiplications.
#[inline(always)]
fn forward<T: Copy + Into<f32>>(x: &[[T; 64]; 8], out: &mut [[f32; 64]; 8]) {
    const HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
    let [y0, y1, y2, y3, y4, y5, y6, y7] = out;
    for i in 0..64 {
        let (a, b, c, d): (f32, f32, f32, f32) = (x0[i].into(), x1[i].into(), x2[i].into(), x3[i].into());
        let (e, f, g, h): (f32, f32, f32, f32) = (x4[i].into(), x5[i].into(), x6[i].into(), x7[i].into());
        let (sums, differences) = ([a + h, b + g, c + f, d + e], [a - h, b - g, c - f, d - e]);

        let (outer, inner) = (sums[0] + sums[3], sums[1] + sums[2]);
        let second = sums[0] - sums[3];
        let middle = (second + (sums[1] - sums[2])) * HALF;
        y0[i] = outer + inner;
        y4[i] = outer - inner;
        y2[i] = second + middle;
        y6[i] = second - middle;

        let low = differences[3] + differences[2];
        let middle = (differences[2] + differences[1]) * HALF;
        let high = differences[1] + differences[0];
        let both = (low - high) * 0.382_683_43;
        let (low, high) = (low * 0.541_196_1 + both, high * 1.306_563 + both);
        let (sum, difference) = (differences[0] + middle, differences[0] - middle);
        y1[i] = sum + high;
        y7[i] = sum - high;
        y5[i] = difference + low;
        y3[i] = difference - low;
    }
}

/// Four samples in one number, the first in the lowest bits.
#[inline(always)]
fn packed(samples: [i16; 4]) -> u64 {
    let [a, b, c, d] = samples.map(|sample| u64::from(sample as u16));
    a | b << 16 | c << 32 | d << 48
}

/// Rows to columns: from four samples of each line of each block to those of all
/// blocks at one place of the line, line by line.
#[inline(always)]
fn turn(from: &[[u64; 8]; 8], to: &mut [[i16; 64]; 4]) {
    const EVEN: u64 = 0x0000_ffff_0000_ffff;
    const LOW: u64 = 0xffff_ffff;
    for (half, blocks) in from.as_chunks::<4>().0.iter().enumerate() {
        let [a, b, c, d] = blocks;
        let mut out = [[0; 8]; 4];
        for y in 0..8 {
            // Samples 0 and 2, or 1 and 3, of two blocks each.
            let (ab, cd) = ((a[y] & EVEN) | (b[y] & EVEN) << 16, (c[y] & EVEN) | (d[y] & EVEN) << 16);
            let (ab_odd, cd_odd) = ((a[y] >> 16 & EVEN) | (b[y] & !EVEN), (c[y] >> 16 & EVEN) | (d[y] & !EVEN));
            out[0][y] = (ab & LOW) | cd << 32;
            out[1][y] = (ab_odd & LOW) | cd_odd << 32;
            out[2][y] = ab >> 32 | (cd & !LOW);
            out[3][y] = ab_odd >> 32 | (cd_odd & !LOW);
        }
        for (to, out) in to.iter_mut().zip(&out) {
            for (eight, &four) in to.as_chunks_mut::<8>().0.iter_mut().zip(out) {
                let samples = [four, four >> 16, four >> 32, four >> 48].map(|sample| sample as i16);
                eight[4 * half..][..4].copy_from_slice(&samples);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn frame(width: usize, height: usize) -> Frame {
        let mut noise = 3_u32;
        let mut plane = |width: usize, height: usize| {
            let sample = |i: usize| {
                noise = noise.wrapping_mul(1_103_515_245).wrapping_add(12345);
                match i % width / 11 % 3 {
                    0 => (i / width * 9) as u8,
                    1 => (noise >> 16) as u8,
                    _ => 255 * (i % 2) as u8,
                }
            };
            (0..width * height).map(sample).collect::<Vec<u8>>()
        };
        let half = (width.div_ceil(2), height.div_ceil(2));
        Frame {
            pts: Duration::ZERO,
            width: width as u32,
            height: height as u32,
            planes: [plane(width, height), plane(half.0, half.1), plane(half.0, half.1)],
            strides: [width, half.0, half.0],
            concealed_macroblocks: 0,
        }
    }

    #[test]
    fn chroma_keeps_its_mean_and_its_range() {
        let frame = frame(70, 45);
        for row in 0..3 {
            let mut strip = Strip::default();
            strip.fill(&frame, row, false);
            assert_eq!(strip.strides, [80, 40, 40]);
            for y in 0..16 {
                let line = (16 * row + y).min(44);
                for x in 0..80 {
                    let sample = i16::from(frame.planes[0][70 * line + x.min(69)]);
                    assert_eq!(strip.planes[0][80 * y + x], 4 * sample - 512);
                }
            }
            for y in 0..8 {
                let at = |y: usize, x: usize| 4 * i16::from(frame.planes[1][35 * y.min(22) + x.min(34)]) - 512;
                for x in 0..40 {
                    let line = 8 * row + y;
                    let [upper, lower] = [0, 1].map(|i| strip.planes[1][40 * (2 * y + i) + x]);
                    let around = [line.saturating_sub(1), line, line + 1].map(|line| at(line.min(22), x));
                    assert_eq!((upper + lower) / 2, around[1]);
                    let range = *around.iter().min().unwrap()..=*around.iter().max().unwrap();
                    assert!(range.contains(&upper) && range.contains(&lower));
                }
            }
        }
        // Lines that rise evenly go on between them.
        let (mut upper, mut lower) = ([0], [0]);
        Between { rows: [&[10], &[20], &[30]], upper: &mut upper, lower: &mut lower }.run();
        assert_eq!((upper[0], lower[0]), (4 * 20 - 10 - 512, 4 * 20 + 10 - 512));
    }

    #[test]
    fn the_full_range_becomes_that_of_video() {
        let mut frame = frame(16, 16);
        let (luma, chroma) = (&mut frame.planes[0], [0, 128, 255, 64]);
        luma.iter_mut().enumerate().for_each(|(i, sample)| *sample = i as u8);
        frame.planes[2].iter_mut().enumerate().for_each(|(i, sample)| *sample = chroma[i % 4]);
        let mut strip = Strip::default();
        strip.fill(&frame, 0, true);
        for (i, sample) in strip.planes[0].iter().enumerate() {
            let expected = 64.0 + i as f64 * 876.0 / 255.0 - 512.0;
            assert!((f64::from(*sample) - expected).abs() < 0.52, "{i}: {sample} {expected}");
        }
        assert_eq!(strip.planes[2][..4], [-450, 0, 446, -225]);
    }

    #[test]
    fn coefficients_are_those_of_the_definition() {
        let frame = frame(16 * 9, 16);
        let mut strip = Strip::default();
        strip.fill(&frame, 0, false);
        let factors = leftover();
        let wave = |k: usize, x: usize| {
            let size = if k == 0 { 0.125_f64.sqrt() } else { 0.5 };
            size * ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos()
        };
        for (plane, first_mb, mbs) in [(0, 0, 8), (0, 8, 1), (1, 0, 8), (2, 4, 4), (2, 6, 2), (1, 8, 1)] {
            let blocks = mbs * BLOCKS_PER_MB[plane];
            let mut both = [vec![0.0; 64 * blocks], vec![0.0; 64 * blocks]];
            let [plain, wide] = &mut both;
            Forward { strip: &strip, plane, first_mb, mbs, out: plain }.run();
            avx2::run(Forward { strip: &strip, plane, first_mb, mbs, out: wide });
            assert!(both[0] == both[1]);
            for block in 0..blocks {
                let (x, y) = match plane {
                    0 => (16 * (first_mb + block / 4) + 8 * (block % 2), 8 * (block / 2 % 2)),
                    _ => (8 * (first_mb + block / 2), 8 * (block % 2)),
                };
                for (i, &place) in scan(true).iter().enumerate() {
                    let (u, v) = (usize::from(place / 8), usize::from(place % 8));
                    let mut expected = 0.0;
                    for j in 0..64 {
                        let sample = strip.planes[plane][(y + j / 8) * strip.strides[plane] + x + j % 8];
                        expected += 4.0 * f64::from(sample) * wave(u, j % 8) * wave(v, j / 8);
                    }
                    let got = f64::from(both[0][i * blocks + block] * factors[i]);
                    assert!((got - expected).abs() < 0.01, "{plane} {block} {u} {v}: {got} {expected}");
                }
            }
        }
    }
}
