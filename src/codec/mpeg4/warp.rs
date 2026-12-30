//! Moving a whole picture: global motion compensation, ISO/IEC 14496-2, 7.7.4
//! to 7.7.6.

use super::header::{Layer, PictureHeader, Quirks};
use super::motion::{Target, Vector};
use super::picture::Lines;

/// Where the samples of a plane come from.
#[derive(Debug, Clone, Copy)]
struct Affine {
    /// The place of its first sample, across and down.
    origin: [i64; 2],
    /// How far that moves with each sample to the right, and with each line.
    right: [i64; 2],
    down: [i64; 2],
    /// All of these have that many bits more than places have.
    shift: u32,
}

impl Affine {
    #[inline(always)]
    fn place(&self, x: i64, y: i64) -> [i64; 2] {
        std::array::from_fn(|i| {
            (self.origin[i] + self.right[i] * x + self.down[i] * y) >> self.shift
        })
    }
}

/// How one picture is moved.
#[derive(Debug, Clone, Copy)]
pub struct Warp {
    luma: Affine,
    chroma: Affine,
    /// Places have this many bits behind the point.
    accuracy: u32,
    rounds_down: bool,
    has_quarter_samples: bool,
    /// How long the vectors in its header can be.
    f_code: u32,
    /// Whether mean vectors are rounded towards zero.
    is_truncated: bool,
}

impl Warp {
    pub fn new(layer: &Layer, header: &PictureHeader, quirks: Quirks) -> Self {
        let accuracy = layer.warp_accuracy + 1;
        let one = 1i64 << accuracy;
        // They count half samples.
        let unit = if quirks.has_short_warp { 1 } else { one / 2 };
        let points = header.warp.map(|point| point.map(|part| unit * i64::from(part)));
        let size = [i64::from(layer.width), i64::from(layer.height)];
        // The first corner, and how far the other two move more than it does.
        let first = points[0];
        let (luma, chroma) = if layer.warp_points < 2 {
            let still = |origin| Affine { origin, right: [one, 0], down: [0, one], shift: 0 };
            (still(first), still(first.map(|part| (part + 1) >> 1)))
        } else {
            // The corners are moved out to the next power of two, so that
            // nothing has to be divided. All in sixteenths from here on.
            let ratio = 16 / one;
            let bits = size.map(|size| {
                let bits = (size - 1).max(0) as u64;
                (64 - bits.leading_zeros()).max(1)
            });
            let moved = |axis: usize| -> [i64; 2] {
                let (whole, power) = (size[axis], 1 << bits[axis]);
                std::array::from_fn(|i| {
                    let corner = if i == axis { 16 * whole } else { 0 };
                    let end = ratio * (first[i] + points[1 + axis][i])
                        + if i == axis { ratio * one * whole } else { 0 };
                    let sum = (whole - power) * ratio * first[i] + power * (end - corner);
                    let start = if i == axis { 16 * power } else { 0 };
                    start + divided(sum, whole) - ratio * first[i]
                })
            };
            let right = moved(0);
            let (right, down, most) = if layer.warp_points == 2 {
                (right, [-right[1], right[0]], bits[0])
            } else {
                let most = bits[0].max(bits[1]);
                let down = moved(1);
                (right.map(|part| part << (most - bits[0])), down.map(|part| part << (most - bits[1])), most)
            };
            let shift = most + ratio.trailing_zeros();
            let half = 1i64 << (shift - 1);
            let luma = Affine { origin: first.map(|part| (part << shift) + half), right, down, shift };
            // Chroma samples lie in the middle between four luma samples.
            let power = 1i64 << most;
            let origin = std::array::from_fn(|i| {
                right[i] + down[i] + 2 * power * ratio * first[i] - 16 * power + 4 * half
            });
            let chroma = Affine {
                origin,
                right: right.map(|part| 4 * part),
                down: down.map(|part| 4 * part),
                shift: shift + 2,
            };
            (luma, chroma)
        };
        Self {
            luma,
            chroma,
            accuracy,
            rounds_down: header.rounds_down,
            has_quarter_samples: layer.has_quarter_samples,
            f_code: header.f_code[0],
            is_truncated: quirks.has_short_warp,
        }
    }

    /// Predicts a block of one plane whose first sample is at `at`.
    pub fn predict(&self, target: Target, source: Lines, plane: usize, at: (usize, usize)) {
        let affine = if plane == 0 { &self.luma } else { &self.chroma };
        let (width, height) = source.end(plane);
        let one = 1i64 << self.accuracy;
        let half = (one * one / 2 - i64::from(self.rounds_down)) as i32;
        let (across, down) = target.size;
        for (y, out) in target.samples.chunks_mut(target.stride).take(down).enumerate() {
            for (x, out) in out[..across].iter_mut().enumerate() {
                let place = affine.place((at.0 + x) as i64, (at.1 + y) as i64);
                let parts = place.map(|part| (part & (one - 1)) as i32);
                let clamped = |more: i64, axis: usize, end: i32| {
                    ((place[axis] >> self.accuracy) + more).clamp(0, i64::from(end) - 1) as usize
                };
                let lines = [clamped(0, 1, height), clamped(1, 1, height)]
                    .map(|line| source.line(plane, line));
                let columns = [clamped(0, 0, width), clamped(1, 0, width)];
                let rest = one as i32;
                let row = |line: &[u8]| {
                    let [a, b] = columns.map(|column| i32::from(line[column]));
                    (rest - parts[0]) * a + parts[0] * b
                };
                let sum = (rest - parts[1]) * row(lines[0]) + parts[1] * row(lines[1]);
                *out = ((sum + half) >> (2 * self.accuracy)) as u8;
            }
        }
    }

    /// The vector that stands for a macroblock when its neighbours are read: the
    /// mean of how far its samples move.
    pub fn vector(&self, at: (usize, usize)) -> Vector {
        let mut sums = [0; 2];
        for y in 0..16 {
            for x in 0..16 {
                let (x, y) = ((at.0 + x) as i64, (at.1 + y) as i64);
                let place = self.luma.place(x, y);
                sums[0] += place[0] - (x << self.accuracy);
                sums[1] += place[1] - (y << self.accuracy);
            }
        }
        // 256 samples, to steps of half or quarter samples.
        let shift = 8 + self.accuracy - if self.has_quarter_samples { 2 } else { 1 };
        let most = 16i64 << self.f_code;
        sums.map(|sum| {
            let mean = if self.is_truncated { sum / (1 << shift) } else { divided(sum, 1 << shift) };
            mean.clamp(-most, most - 1) as i16
        })
    }
}

/// To the nearest number, a half away from zero.
fn divided(a: i64, b: i64) -> i64 {
    (a + if a < 0 { -(b / 2) } else { b / 2 }) / b
}
