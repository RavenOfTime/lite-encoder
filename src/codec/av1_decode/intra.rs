//! Intra prediction (7.11.2) and chroma from luma (7.11.5).
//!
//! The samples around a block are copied into [`Edges`] first; everything
//! after that works on those and on the rows of the block.

use super::frame::Plane;
use super::picture::Stored;
use super::reconstruct::Reconstructor;
use super::sample::{Depth, Sample};
use super::tables::*;
use super::tile::Block;

/// `Sm_Weights_Tx_4x4` (7.11.2.6).
static SMOOTH_4: [u8; 4] = [
    255, 149, 85, 64,
];

/// `Sm_Weights_Tx_8x8` (7.11.2.6).
static SMOOTH_8: [u8; 8] = [
    255, 197, 146, 105, 73, 50, 37, 32,
];

/// `Sm_Weights_Tx_16x16` (7.11.2.6).
static SMOOTH_16: [u8; 16] = [
    255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16,
];

/// `Sm_Weights_Tx_32x32` (7.11.2.6).
static SMOOTH_32: [u8; 32] = [
    255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74, 66, 59, 52, 45,
    39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8,
];

/// `Sm_Weights_Tx_64x64` (7.11.2.6).
static SMOOTH_64: [u8; 64] = [
    255, 248, 240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138, 133,
    127, 121, 116, 111, 106, 101, 96, 91, 86, 82, 77, 73, 69, 65, 61, 57, 54, 50, 47, 44, 41, 38,
    35, 32, 29, 27, 25, 22, 20, 18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
];

/// `Intra_Filter_Taps` (7.11.2.3).
static INTRA_FILTER_TAPS: [[[i8; 7]; 8]; 5] = [
    [
        [-6, 10, 0, 0, 0, 12, 0],
        [-5, 2, 10, 0, 0, 9, 0],
        [-3, 1, 1, 10, 0, 7, 0],
        [-3, 1, 1, 2, 10, 5, 0],
        [-4, 6, 0, 0, 0, 2, 12],
        [-3, 2, 6, 0, 0, 2, 9],
        [-3, 2, 2, 6, 0, 2, 7],
        [-3, 1, 2, 2, 6, 3, 5],
    ],
    [
        [-10, 16, 0, 0, 0, 10, 0],
        [-6, 0, 16, 0, 0, 6, 0],
        [-4, 0, 0, 16, 0, 4, 0],
        [-2, 0, 0, 0, 16, 2, 0],
        [-10, 16, 0, 0, 0, 0, 10],
        [-6, 0, 16, 0, 0, 0, 6],
        [-4, 0, 0, 16, 0, 0, 4],
        [-2, 0, 0, 0, 16, 0, 2],
    ],
    [
        [-8, 8, 0, 0, 0, 16, 0],
        [-8, 0, 8, 0, 0, 16, 0],
        [-8, 0, 0, 8, 0, 16, 0],
        [-8, 0, 0, 0, 8, 16, 0],
        [-4, 4, 0, 0, 0, 0, 16],
        [-4, 0, 4, 0, 0, 0, 16],
        [-4, 0, 0, 4, 0, 0, 16],
        [-4, 0, 0, 0, 4, 0, 16],
    ],
    [
        [-2, 8, 0, 0, 0, 10, 0],
        [-1, 3, 8, 0, 0, 6, 0],
        [-1, 2, 3, 8, 0, 4, 0],
        [0, 1, 2, 3, 8, 2, 0],
        [-1, 4, 0, 0, 0, 3, 10],
        [-1, 3, 4, 0, 0, 4, 6],
        [-1, 2, 3, 4, 0, 4, 4],
        [-1, 2, 2, 3, 4, 3, 3],
    ],
    [
        [-12, 14, 0, 0, 0, 14, 0],
        [-10, 0, 14, 0, 0, 12, 0],
        [-9, 0, 0, 14, 0, 11, 0],
        [-8, 0, 0, 0, 14, 10, 0],
        [-10, 12, 0, 0, 0, 0, 14],
        [-9, 1, 12, 0, 0, 0, 12],
        [-8, 0, 0, 12, 0, 1, 11],
        [-7, 0, 0, 1, 12, 1, 9],
    ],
];

/// `Intra_Edge_Kernel` (7.11.2.12).
const INTRA_EDGE_KERNEL: [[u32; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];

/// `ANGLE_STEP` (3).
const ANGLE_STEP: i32 = 3;

/// `Dr_Intra_Derivative` (9.3), by a third of the angle, rounded down. No two
/// angles that occur share an entry, and those with a 0 do not occur.
const DR_INTRA_DERIVATIVE: [u16; 30] = [
    0, 1023, 547, 372, 273, 215, 178, 151, 132, 116, 102, 0, 90, 80, 71, 64, 57, 51, 45, 40, 35,
    31, 27, 23, 19, 15, 0, 11, 7, 3,
];

/// Where index 0 is in the arrays of [`Edges`]: upsampling writes a little
/// before it.
const ORIGIN: usize = 16;

/// Room for `AboveRow` or `LeftCol`.
type Edge<S> = [S; ORIGIN + 144];

/// `AboveRow` and `LeftCol`.
pub struct Edges<S> {
    above: Edge<S>,
    left: Edge<S>,
    have_above: bool,
    have_left: bool,
}

/// What the directional modes need besides the edges.
#[derive(Debug, Clone, Copy)]
struct Direction {
    /// `pAngle`.
    angle: i32,
    /// `enable_intra_edge_filter`.
    filter_edges: bool,
    /// The output of the intra filter type process (7.11.2.8).
    smooth_neighbour: bool,
    /// Samples above and to the left that are inside the picture:
    /// `Min( w, maxX - x + 1 )` and `Min( h, maxY - y + 1 )`.
    inside: (usize, usize),
}

/// The block of samples to be predicted.
struct Target<'a, S> {
    /// From the block's top left sample on.
    samples: &'a mut [S],
    stride: usize,
    w: usize,
    h: usize,
    depth: Depth<S>,
}

impl<S: Sample> Target<'_, S> {
    fn rows(&mut self) -> impl Iterator<Item = &mut [S]> {
        let w = self.w;
        self.samples.chunks_mut(self.stride).take(self.h).map(move |row| &mut row[..w])
    }
}

/// `Round2Signed()` (4.7).
fn round2_signed(x: i32, n: u32) -> i32 {
    let rounded = (x.abs() + (1 << n >> 1)) >> n;
    if x < 0 {
        -rounded
    } else {
        rounded
    }
}

/// Where a transform block lies and which of its neighbours exist: the
/// inputs of the intra prediction process.
#[derive(Debug, Clone, Copy)]
pub struct Position {
    pub plane: usize,
    pub x: usize,
    pub y: usize,
    pub have_left: bool,
    pub have_above: bool,
    pub have_above_right: bool,
    pub have_below_left: bool,
}

impl<S: Sample> Edges<S> {
    /// Collects the edges of a block of `w` by `h` samples (7.11.2.1).
    /// `row` is the one above the block, if there is one. `max_x` and `max_y`
    /// are the last samples of the plane.
    fn load(
        plane: &Plane<S>,
        row: &[S],
        at: &Position,
        (w, h): (usize, usize),
        (max_x, max_y): (usize, usize),
        depth: Depth<S>,
    ) -> Self {
        let half = 1u16 << (depth.bits() - 1);
        let (x, y, stride) = (at.x, at.y, plane.stride);
        let to_left = |y: usize| plane.data[plane.at(x - 1, y)];
        let (have_above, have_left) = (at.have_above, at.have_left);
        let mut edges = Edges {
            above: [S::default(); ORIGIN + 144],
            left: [S::default(); ORIGIN + 144],
            have_above,
            have_left,
        };
        let above = &mut edges.above[ORIGIN..ORIGIN + w + h];
        if have_above {
            let last = max_x.min(x + if at.have_above_right { 2 * w } else { w } - 1);
            let count = (last + 1 - x).min(w + h);
            above[..count].copy_from_slice(&row[x..x + count]);
            above[count..].fill(row[last]);
        } else if have_left {
            above.fill(to_left(y));
        } else {
            above.fill(S::from_u16(half - 1));
        }
        let left = &mut edges.left[ORIGIN..ORIGIN + w + h];
        if have_left {
            let last = max_y.min(y + if at.have_below_left { 2 * h } else { h } - 1);
            let count = (last + 1 - y).min(w + h);
            let column = plane.data[plane.at(x - 1, y)..].iter().step_by(stride);
            for (to, &from) in left[..count].iter_mut().zip(column) {
                *to = from;
            }
            left[count..].fill(to_left(last));
        } else if have_above {
            left.fill(row[x]);
        } else {
            left.fill(S::from_u16(half + 1));
        }
        let corner = match (have_above, have_left) {
            (true, true) => row[x - 1],
            (true, false) => row[x],
            (false, true) => to_left(y),
            (false, false) => S::from_u16(half),
        };
        edges.above[ORIGIN - 1] = corner;
        edges.left[ORIGIN - 1] = corner;
        edges
    }

    /// `AboveRow` from index 0 on.
    fn above(&self) -> &[S] {
        &self.above[ORIGIN..]
    }

    fn left(&self) -> &[S] {
        &self.left[ORIGIN..]
    }

    /// `AboveRow[ -1 ]`.
    fn corner(&self) -> i32 {
        self.above[ORIGIN - 1].to_i32()
    }

    /// The basic intra prediction process (7.11.2.2), for `PAETH_PRED`: the
    /// neighbour that is nearest to left + above - corner. When two are as
    /// near, left comes before above and above before the corner.
    fn paeth(&self, target: &mut Target<S>) {
        let corner = self.corner();
        for (row, &left) in target.rows().zip(self.left()) {
            let left = left.to_i32();
            for (sample, &above) in row.iter_mut().zip(self.above()) {
                let above = above.to_i32();
                let to_left = (above - corner).abs();
                let to_above = (left - corner).abs();
                let to_corner = (above + left - 2 * corner).abs();
                let nearest = if to_left <= to_above && to_left <= to_corner {
                    left
                } else if to_above <= to_corner {
                    above
                } else {
                    corner
                };
                *sample = S::from_u16(nearest as u16);
            }
        }
    }

    /// The recursive intra prediction process (7.11.2.3): blocks of 4x2
    /// samples, each from the 7 samples around it.
    fn recursive(&self, target: &mut Target<S>, mode: u8) {
        let taps = &INTRA_FILTER_TAPS[usize::from(mode)];
        let (stride, depth) = (target.stride, target.depth);
        for y in (0..target.h).step_by(2) {
            for x in (0..target.w).step_by(4) {
                let mut p = [0i32; 7];
                for (i, p) in p[..5].iter_mut().enumerate() {
                    let sample = if y == 0 {
                        self.above[ORIGIN + x + i - 1]
                    } else if x + i == 0 {
                        self.left[ORIGIN + y - 1]
                    } else {
                        target.samples[(y - 1) * stride + x + i - 1]
                    };
                    *p = sample.to_i32();
                }
                for (i, p) in p[5..].iter_mut().enumerate() {
                    let sample = if x == 0 {
                        self.left[ORIGIN + y + i]
                    } else {
                        target.samples[(y + i) * stride + x - 1]
                    };
                    *p = sample.to_i32();
                }
                for (i, taps) in taps.iter().enumerate() {
                    let sum = taps.iter().zip(&p).map(|(&t, p)| i32::from(t) * p).sum();
                    target.samples[(y + (i >> 2)) * stride + x + (i & 3)] =
                        depth.clip_wide(round2_signed(sum, 4));
                }
            }
        }
    }

    /// The DC intra prediction process (7.11.2.5).
    fn dc(&self, target: &mut Target<S>) {
        let (w, h) = (target.w as u32, target.h as u32);
        let sum = |edge: &[S], n: u32| -> u32 {
            edge[..n as usize].iter().map(|s| s.to_u32()).sum()
        };
        let average = match (self.have_left, self.have_above) {
            (true, true) => {
                (sum(self.left(), h) + sum(self.above(), w) + ((w + h) >> 1)) / (w + h)
            }
            (true, false) => (sum(self.left(), h) + (h >> 1)) / h,
            (false, true) => (sum(self.above(), w) + (w >> 1)) / w,
            (false, false) => 1 << (target.depth.bits() - 1),
        };
        target.rows().for_each(|row| row.fill(S::from_u16(average as u16)));
    }

    /// The smooth intra prediction process (7.11.2.6).
    fn smooth(&self, target: &mut Target<S>, mode: u8) {
        let (w, h) = (target.w, target.h);
        let (weights_x, weights_y) = (smooth_weights(w), smooth_weights(h));
        let (above, left) = (&self.above()[..w], &self.left()[..h]);
        let (last_above, last_left) = (above[w - 1].to_u32(), left[h - 1].to_u32());
        for ((row, &left), &weight_y) in target.rows().zip(left).zip(weights_y) {
            let (left, weight_y) = (left.to_u32(), u32::from(weight_y));
            let below = (256 - weight_y) * last_left;
            let samples = row.iter_mut().zip(above).zip(weights_x);
            match mode {
                SMOOTH_PRED => {
                    for ((sample, &above), &weight_x) in samples {
                        let weight_x = u32::from(weight_x);
                        let sum = weight_y * above.to_u32()
                            + below
                            + weight_x * left
                            + (256 - weight_x) * last_above;
                        *sample = S::from_u16(((sum + 256) >> 9) as u16);
                    }
                }
                SMOOTH_V_PRED => {
                    for ((sample, &above), _) in samples {
                        let sum = weight_y * above.to_u32() + below;
                        *sample = S::from_u16(((sum + 128) >> 8) as u16);
                    }
                }
                _ => {
                    for ((sample, _), &weight_x) in samples {
                        let weight_x = u32::from(weight_x);
                        let sum = weight_x * left + (256 - weight_x) * last_above;
                        *sample = S::from_u16(((sum + 128) >> 8) as u16);
                    }
                }
            }
        }
    }

    /// The directional intra prediction process (7.11.2.4).
    fn directional(&mut self, target: &mut Target<S>, direction: Direction) {
        let angle = direction.angle;
        let (w, h) = (target.w, target.h);
        if angle == 90 {
            let above = &self.above()[..w];
            target.rows().for_each(|row| row.copy_from_slice(above));
            return;
        }
        if angle == 180 {
            target.rows().zip(self.left()).for_each(|(row, &left)| row.fill(left));
            return;
        }
        let (mut upsample_above, mut upsample_left) = (0, 0);
        if direction.filter_edges {
            let smooth = direction.smooth_neighbour;
            if angle > 90 && angle < 180 && w + h >= 24 {
                // The filter corner process (7.11.2.7).
                let sum = self.left[ORIGIN].to_u32() * 5
                    + self.above[ORIGIN - 1].to_u32() * 6
                    + self.above[ORIGIN].to_u32() * 5;
                let corner = S::from_u16(((sum + 8) >> 4) as u16);
                self.above[ORIGIN - 1] = corner;
                self.left[ORIGIN - 1] = corner;
            }
            // How far the angle makes the prediction look along each edge.
            let more_above = if angle < 90 { h } else { 0 };
            let more_left = if angle > 180 { w } else { 0 };
            if self.have_above {
                let strength = edge_filter_strength(w + h, smooth, angle - 90);
                filter_edge(&mut self.above, direction.inside.0 + more_above + 1, strength);
            }
            if self.have_left {
                let strength = edge_filter_strength(w + h, smooth, angle - 180);
                filter_edge(&mut self.left, direction.inside.1 + more_left + 1, strength);
            }
            if use_upsampling(w + h, smooth, angle - 90) {
                upsample_edge(&mut self.above, w + more_above, target.depth);
                upsample_above = 1;
            }
            if use_upsampling(w + h, smooth, angle - 180) {
                upsample_edge(&mut self.left, h + more_left, target.depth);
                upsample_left = 1;
            }
        }
        let step = |angle: i32| usize::from(DR_INTRA_DERIVATIVE[angle as usize / 3]);
        if angle < 90 {
            self.predict_from_above(target, step(angle), upsample_above);
        } else if angle < 180 {
            let steps = (step(180 - angle), step(angle - 90));
            self.predict_from_both(target, steps, (upsample_above, upsample_left));
        } else {
            self.predict_from_left(target, step(270 - angle), upsample_left);
        }
    }

    /// Step 7 of 7.11.2.4: up and to the right.
    fn predict_from_above(&self, target: &mut Target<S>, dx: usize, upsample: usize) {
        let (w, last) = (target.w, (target.w + target.h - 1) << upsample);
        let above = self.above();
        for (y, row) in target.rows().enumerate() {
            let idx = (y + 1) * dx;
            let base = idx >> (6 - upsample);
            let shift = ((idx << upsample) >> 1 & 31) as u32;
            // The samples that come from before the last one.
            let count = (last.saturating_sub(base)).div_ceil(1 << upsample).min(w);
            interpolate(&mut row[..count], &above[base.min(last)..], upsample, shift);
            row[count..].fill(above[last]);
        }
    }

    /// Step 9 of 7.11.2.4: down and to the left. The samples of one column
    /// lie next to each other along the edge.
    fn predict_from_left(&self, target: &mut Target<S>, dy: usize, upsample: usize) {
        let (h, stride) = (target.h, target.stride);
        let left = self.left();
        let mut column = [S::default(); 64];
        for x in 0..target.w {
            let idx = (x + 1) * dy;
            let base = idx >> (6 - upsample);
            let shift = ((idx << upsample) >> 1 & 31) as u32;
            interpolate(&mut column[..h], &left[base..], upsample, shift);
            for (y, &sample) in column[..h].iter().enumerate() {
                target.samples[y * stride + x] = sample;
            }
        }
    }

    /// Step 8 of 7.11.2.4: up and to the left, where the start of each row
    /// comes from the left edge and the rest from the one above.
    fn predict_from_both(
        &self,
        target: &mut Target<S>,
        (dx, dy): (usize, usize),
        (upsample_above, upsample_left): (usize, usize),
    ) {
        let w = target.w;
        for (y, row) in target.rows().enumerate() {
            let back = (y + 1) * dx;
            // The first column whose base isn't before the corner:
            // ( x << 6 ) - back >= -64.
            let from_left = (back.saturating_sub(64)).div_ceil(64).min(w);
            for (x, sample) in row[..from_left].iter_mut().enumerate() {
                let idx = (y << 6) as i32 - ((x + 1) * dy) as i32;
                let base = (idx >> (6 - upsample_left)) + ORIGIN as i32;
                let shift = ((idx << upsample_left) >> 1 & 31) as u32;
                let pair = &self.left[base as usize..][..2];
                *sample = blend(pair[0], pair[1], shift);
            }
            if from_left < w {
                let idx = (from_left << 6) as i32 - back as i32;
                let base = (idx >> (6 - upsample_above)) + ORIGIN as i32;
                let shift = ((idx << upsample_above) >> 1 & 31) as u32;
                let edge = &self.above[base as usize..];
                interpolate(&mut row[from_left..], edge, upsample_above, shift);
            }
        }
    }
}

/// `Round2( a * ( 32 - shift ) + b * shift, 5 )`.
#[inline(always)]
fn blend<S: Sample>(a: S, b: S, shift: u32) -> S {
    S::from_u16(((a.to_u32() * (32 - shift) + b.to_u32() * shift + 16) >> 5) as u16)
}

/// A run of samples at the same distance between two samples of an edge.
#[inline]
fn interpolate<S: Sample>(row: &mut [S], edge: &[S], upsample: usize, shift: u32) {
    if upsample == 0 {
        for (sample, pair) in row.iter_mut().zip(edge.windows(2)) {
            *sample = blend(pair[0], pair[1], shift);
        }
    } else {
        for (sample, pair) in row.iter_mut().zip(edge.windows(2).step_by(2)) {
            *sample = blend(pair[0], pair[1], shift);
        }
    }
}

fn smooth_weights(size: usize) -> &'static [u8] {
    match size {
        4 => &SMOOTH_4,
        8 => &SMOOTH_8,
        16 => &SMOOTH_16,
        32 => &SMOOTH_32,
        _ => &SMOOTH_64,
    }
}

/// The intra edge filter strength selection process (7.11.2.9), where
/// `size` is width and height together.
fn edge_filter_strength(size: usize, smooth_neighbour: bool, delta: i32) -> usize {
    let d = delta.abs();
    // The angles from which on the strength is 1, 2 and 3.
    const NEVER: i32 = 360;
    let from = match (smooth_neighbour, size) {
        (false, ..=8) => [56, NEVER, NEVER],
        (false, 9..=16) => [40, NEVER, NEVER],
        (false, 17..=24) => [8, 16, 32],
        (false, 25..=32) => [0, 4, 32],
        (false, _) => [0, 0, 0],
        (true, ..=8) => [40, 64, NEVER],
        (true, 9..=16) => [20, 48, NEVER],
        (true, 17..=24) => [4, 4, 4],
        (true, _) => [0, 0, 0],
    };
    from.iter().filter(|&&from| d >= from).count()
}

/// The intra edge upsample selection process (7.11.2.10).
fn use_upsampling(size: usize, smooth_neighbour: bool, delta: i32) -> bool {
    let d = delta.abs();
    d > 0 && d < 40 && size <= if smooth_neighbour { 8 } else { 16 }
}

/// The intra edge filter process (7.11.2.12) for `size` samples from index
/// -1 on. The first one stays as it is.
fn filter_edge<S: Sample>(edge: &mut Edge<S>, size: usize, strength: usize) {
    if strength == 0 {
        return;
    }
    let kernel = &INTRA_EDGE_KERNEL[strength - 1];
    // The samples with two copies of the first and last one around them.
    let mut source = [S::default(); 129 + 4];
    let samples = &mut edge[ORIGIN - 1..][..size];
    source[..2].fill(samples[0]);
    source[2..size + 2].copy_from_slice(samples);
    source[size + 2..size + 4].fill(samples[size - 1]);
    for (sample, window) in samples[1..].iter_mut().zip(source[1..].windows(5)) {
        let sum: u32 = window.iter().zip(kernel).map(|(s, k)| s.to_u32() * k).sum();
        *sample = S::from_u16(((sum + 8) >> 4) as u16);
    }
}

/// The intra edge upsample process (7.11.2.11): `count` samples from index 0
/// on and the one before them become twice as many.
fn upsample_edge<S: Sample>(edge: &mut Edge<S>, count: usize, depth: Depth<S>) {
    let mut dup = [0i32; 16 + 3];
    dup[0] = edge[ORIGIN - 1].to_i32();
    for (to, &from) in dup[1..].iter_mut().zip(&edge[ORIGIN - 1..ORIGIN + count]) {
        *to = from.to_i32();
    }
    dup[count + 2] = edge[ORIGIN + count - 1].to_i32();
    edge[ORIGIN - 2] = edge[ORIGIN - 1];
    for (i, d) in dup.windows(4).take(count).enumerate() {
        let sum = -d[0] + 9 * d[1] + 9 * d[2] - d[3];
        edge[ORIGIN + 2 * i - 1] = depth.clip_wide((sum + 8) >> 4);
        edge[ORIGIN + 2 * i] = S::from_u16(d[2] as u16);
    }
}

impl<S: Stored> Reconstructor<'_, S> {
    /// The intra prediction process (7.11.2) for a transform block of the
    /// block `b`.
    pub fn predict_intra(&mut self, b: &Block, at: Position, mode: u8, tx: usize) {
        let (plane, x, y) = (at.plane, at.x, at.y);
        let (w, h) = (1 << TX_WIDTH_LOG2[tx], 1 << TX_HEIGHT_LOG2[tx]);
        let (sx, sy) = self.frame.subsampling(plane);
        let max_x = ((self.frame.mi_cols * 4) >> sx) - 1;
        let max_y = ((self.frame.mi_rows * 4) >> sy) - 1;
        let depth = self.depth();
        let samples = &self.window.planes[plane];
        let row = self.window.row_above(plane, y);
        let mut edges = Edges::load(samples, row, &at, (w, h), (max_x, max_y), depth);
        let filter_intra = b.filter_intra.filter(|_| plane == 0);
        let direction = is_directional_mode(mode).then(|| {
            let delta = b.angle_delta[plane.min(1)];
            let angle = MODE_TO_ANGLE[usize::from(mode)] + delta * ANGLE_STEP;
            let filter_edges = self.seq.enable_intra_edge_filter;
            Direction {
                angle,
                filter_edges,
                smooth_neighbour: filter_edges && self.has_smooth_neighbour(b, plane),
                inside: (w.min(max_x + 1 - x), h.min(max_y + 1 - y)),
            }
        });
        let samples = &mut self.window.planes[plane];
        let from = samples.at(x, y);
        let mut target = Target {
            stride: samples.stride,
            samples: &mut samples.data[from..],
            w,
            h,
            depth,
        };
        if let Some(mode) = filter_intra {
            edges.recursive(&mut target, mode);
        } else if let Some(direction) = direction {
            edges.directional(&mut target, direction);
        } else {
            match mode {
                DC_PRED => edges.dc(&mut target),
                PAETH_PRED => edges.paeth(&mut target),
                _ => edges.smooth(&mut target, mode),
            }
        }
    }

    /// The intra filter type process (7.11.2.8): whether the block above or
    /// to the left uses a smooth mode.
    fn has_smooth_neighbour(&self, b: &Block, plane: usize) -> bool {
        let is_smooth = |row: usize, col: usize| {
            let block = self.frame.block(row, col);
            let mode = if plane == 0 { block.y_mode } else { block.uv_mode };
            (SMOOTH_PRED..=SMOOTH_H_PRED).contains(&mode)
        };
        if plane == 0 {
            return b.avail_up && is_smooth(b.row - 1, b.col)
                || b.avail_left && is_smooth(b.row, b.col - 1);
        }
        // The chroma of small blocks is with the last of the blocks that
        // share it.
        let (sx, sy) = (self.frame.sub_x, self.frame.sub_y);
        b.avail_up_chroma && is_smooth(b.row - 1 - (sy & b.row), b.col | sx)
            || b.avail_left_chroma && is_smooth(b.row | sy, b.col - 1 - (sx & b.col))
    }

    /// The predict chroma from luma process (7.11.5), on top of the DC
    /// prediction that is already in place.
    pub fn predict_chroma_from_luma(
        &mut self,
        b: &Block,
        plane: usize,
        (x, y): (usize, usize),
        tx: usize,
    ) {
        let (log2_w, log2_h) = (TX_WIDTH_LOG2[tx], TX_HEIGHT_LOG2[tx]);
        let (w, h) = (1usize << log2_w, 1usize << log2_h);
        let sub = (self.frame.sub_x, self.frame.sub_y);
        let (max_luma_w, max_luma_h) = self.work.max_luma;
        // Chroma never uses this with more than 32x32 samples.
        let mut luma = [0u16; 32 * 32];
        let source = &self.window.planes[0];
        // The columns that lie inside the luma samples that are decoded.
        let inside = ((max_luma_w >> sub.0) - x).min(w);
        for (i, line) in luma.chunks_exact_mut(w).take(h).enumerate() {
            let luma_y = ((y + i) << sub.1).min(max_luma_h - (1 << sub.1));
            let row = &source.data[source.at(x << sub.0, luma_y)..];
            let below = &source.data[source.at(x << sub.0, luma_y + sub.1)..];
            luma_row(&mut line[..inside], row, below, sub);
            let last = line[inside - 1];
            line[inside..].fill(last);
        }
        let luma = &luma[..w * h];
        let sum: u32 = luma.iter().map(|&v| u32::from(v)).sum();
        let bits = u32::from(log2_w + log2_h);
        let average = (sum + (1 << (bits - 1))) >> bits;
        let alpha = b.cfl_alpha[plane - 1];
        let depth = self.depth();
        let target = &mut self.window.planes[plane];
        for (i, line) in luma.chunks_exact(w).enumerate() {
            let row = &mut target.row_mut(y + i)[x..][..w];
            for (sample, &luma) in row.iter_mut().zip(line) {
                let scaled = round2_signed(alpha * (i32::from(luma) - average as i32), 6);
                *sample = depth.clip_wide(sample.to_i32() + scaled);
            }
        }
    }
}

/// One row of `L` (7.11.5): luma brought to the size of chroma, with 3 bits
/// of fraction.
fn luma_row<S: Sample>(line: &mut [u16], row: &[S], below: &[S], sub: (usize, usize)) {
    let two = |[a, b]: &[S; 2]| a.to_u16() + b.to_u16();
    match sub {
        (0, 0) => line.iter_mut().zip(row).for_each(|(to, a)| *to = a.to_u16() << 3),
        (_, 0) => {
            for (to, a) in line.iter_mut().zip(row.as_chunks::<2>().0) {
                *to = two(a) << 2;
            }
        }
        _ => {
            let pairs = row.as_chunks::<2>().0.iter().zip(below.as_chunks::<2>().0);
            for (to, (a, b)) in line.iter_mut().zip(pairs) {
                *to = (two(a) + two(b)) << 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::inter::References;
    use super::super::testing;
    use super::*;

    /// Edges with the values of `above` and `left` from index 0 on.
    fn edges(above: &[u8], left: &[u8], corner: u8) -> Edges<u8> {
        let edge = |samples: &[u8]| {
            let mut edge = [0; ORIGIN + 144];
            edge[ORIGIN - 1] = corner;
            edge[ORIGIN..ORIGIN + samples.len()].copy_from_slice(samples);
            edge
        };
        Edges { above: edge(above), left: edge(left), have_above: true, have_left: true }
    }

    /// A predicted block of 4x4 samples of 8 bits.
    fn predict_4x4(predict: impl FnOnce(&mut Target<u8>)) -> [[u8; 4]; 4] {
        let mut samples = [[0; 4]; 4];
        let target = samples.as_flattened_mut();
        predict(&mut Target { samples: target, stride: 4, w: 4, h: 4, depth: Depth::new(8) });
        samples
    }

    #[test]
    fn directional_prediction_at_three_angles_by_hand() {
        let above = [10, 20, 30, 40, 50, 60, 70, 80];
        let left = [15, 25, 35, 45, 55, 65, 75, 85];
        let predict = |angle| {
            let direction =
                Direction { angle, filter_edges: false, smooth_neighbour: false, inside: (4, 4) };
            predict_4x4(|target| edges(&above, &left, 5).directional(target, direction))
        };
        // Row y looks 27 / 64 samples further to the right with every row.
        assert_eq!(
            predict(67),
            [[14, 24, 34, 44], [18, 28, 38, 48], [23, 33, 43, 53], [27, 37, 47, 57]]
        );
        // The same along the left edge, down past the block, for columns.
        assert_eq!(
            predict(203),
            [[19, 23, 28, 32], [29, 33, 38, 42], [39, 43, 48, 52], [49, 53, 58, 62]]
        );
        // Up to the left: the first column comes from the left edge as soon
        // as the corner is passed.
        assert_eq!(
            predict(113),
            [[8, 16, 26, 36], [6, 12, 22, 32], [11, 9, 17, 27], [21, 7, 13, 23]]
        );
    }

    #[test]
    fn edge_filters_follow_the_printed_selection() {
        for (w, h) in (2..7).flat_map(|w| (2..7).map(move |h| (1usize << w, 1usize << h))) {
            // A block is at most four times as long as it is wide.
            if w.max(h) > 4 * w.min(h) {
                continue;
            }
            for d in 0..=183i32 {
                // 7.11.2.9, word for word.
                let size = w + h;
                let mut plain = 0;
                if size <= 8 {
                    if d >= 56 {
                        plain = 1;
                    }
                } else if size <= 16 {
                    if d >= 40 {
                        plain = 1;
                    }
                } else if size <= 24 {
                    if d >= 8 {
                        plain = 1;
                    }
                    if d >= 16 {
                        plain = 2;
                    }
                    if d >= 32 {
                        plain = 3;
                    }
                } else if size <= 32 {
                    plain = 1;
                    if d >= 4 {
                        plain = 2;
                    }
                    if d >= 32 {
                        plain = 3;
                    }
                } else {
                    plain = 3;
                }
                let mut smooth = 0;
                if size <= 8 {
                    if d >= 40 {
                        smooth = 1;
                    }
                    if d >= 64 {
                        smooth = 2;
                    }
                } else if size <= 16 {
                    if d >= 20 {
                        smooth = 1;
                    }
                    if d >= 48 {
                        smooth = 2;
                    }
                } else if size > 24 || d >= 4 {
                    smooth = 3;
                }
                let near = d > 0 && d < 40;
                for delta in [d, -d] {
                    let strengths =
                        [false, true].map(|smooth| edge_filter_strength(size, smooth, delta));
                    assert_eq!(strengths, [plain, smooth], "{w}x{h} at {delta}");
                    let upsampling =
                        [false, true].map(|smooth| use_upsampling(size, smooth, delta));
                    assert_eq!(upsampling, [near && size <= 16, near && size <= 8]);
                }
            }
        }
    }

    #[test]
    fn edges_are_filtered_and_upsampled_by_hand() {
        let mut edge = edges(&[20, 40, 80, 80], &[], 0).above;
        // Weights 4, 8, 4; the last sample is repeated.
        filter_edge(&mut edge, 5, 1);
        assert_eq!(edge[ORIGIN - 1..ORIGIN + 4], [0, 20, 45, 70, 80]);
        let mut edge = edges(&[20, 40, 80, 80], &[], 0).above;
        filter_edge(&mut edge, 5, 3);
        assert_eq!(edge[ORIGIN - 1..ORIGIN + 4], [0, 25, 45, 63, 75]);
        // The samples in between have the weights -1, 9, 9, -1.
        let mut edge = edges(&[20, 40, 80, 255], &[], 0).above;
        upsample_edge(&mut edge, 4, Depth::new(8));
        assert_eq!(edge[ORIGIN - 2..ORIGIN + 7], [0, 9, 20, 29, 40, 50, 80, 170, 255]);
    }

    #[test]
    fn paeth_prefers_left_then_above_when_the_corner_is_as_near() {
        let paeth = |above: u8, left: u8| {
            let edges = edges(&[above; 4], &[left; 4], 100);
            predict_4x4(|target| edges.paeth(target))[0][0]
        };
        // left + above - corner is 90: 10 from above and from the corner.
        assert_eq!(paeth(80, 110), 80);
        // The other way round: 10 from left and from the corner. Left and
        // above are only as near as each other when they are equal.
        assert_eq!(paeth(110, 80), 80);
        assert_eq!(paeth(110, 104), 110);
        assert_eq!(paeth(104, 110), 110);
        assert_eq!(paeth(90, 110), 100);
    }

    #[test]
    fn chroma_from_luma_adds_the_distance_from_the_average() {
        let parts = testing::first_frame(testing::DEFAULT);
        let refs = References::default();
        testing::with_reconstructor(&parts, &parts.header, &refs, 0, |_| (), |decoder| {
            for row in 0..8 {
                let row = decoder.window.planes[0].row_mut(row);
                row[..4].fill(100);
                row[4..8].fill(140);
            }
            let mut predict = |plane: usize, alpha: i32, max_luma: (usize, usize)| {
                let mut b = Block::default();
                b.cfl_alpha[plane - 1] = alpha;
                (0..4).for_each(|y| decoder.window.planes[plane].row_mut(y)[..4].fill(60));
                decoder.work.max_luma = max_luma;
                decoder.predict_chroma_from_luma(&b, plane, (0, 0), TX_4X4);
                let rows = [0, 1, 2, 3].map(|y| {
                    let row = &decoder.window.planes[plane].row(y)[..4];
                    [row[0], row[1], row[2], row[3]]
                });
                assert!(rows.iter().all(|row| *row == rows[0]));
                rows[0]
            };
            // The average is 120, and alpha counts in eighths.
            assert_eq!(predict(1, 4, (8, 8)), [50, 50, 70, 70]);
            assert_eq!(predict(2, -4, (8, 8)), [70, 70, 50, 50]);
            // 2.5 is rounded away from 0 on both sides.
            assert_eq!(predict(1, 1, (8, 8)), [57, 57, 63, 63]);
            // Beyond the decoded luma its last column is repeated.
            assert_eq!(predict(1, 4, (4, 4)), [60; 4]);
        });
    }

    #[test]
    fn edges_reach_past_the_block_only_where_samples_exist() {
        let mut plane = Plane::new(16, 16, (16, 16));
        for (i, sample) in plane.data.iter_mut().enumerate() {
            *sample = i as u8;
        }
        let load = |x, y, have_above_right, have_below_left| {
            let at = Position {
                plane: 0,
                x,
                y,
                have_left: x > 0,
                have_above: y > 0,
                have_above_right,
                have_below_left,
            };
            let row = if y > 0 { plane.row(y - 1) } else { &[] };
            let edges = Edges::load(&plane, row, &at, (4, 4), (15, 15), Depth::new(8));
            let eight = |edge: &[u8]| <[u8; 8]>::try_from(&edge[..8]).unwrap();
            (eight(edges.above()), eight(edges.left()), edges.corner())
        };
        let (above, left, corner) = load(4, 4, true, true);
        assert_eq!(above, [52, 53, 54, 55, 56, 57, 58, 59]);
        assert_eq!(left, [67, 83, 99, 115, 131, 147, 163, 179]);
        assert_eq!(corner, 51);
        let (above, left, _) = load(4, 4, false, false);
        assert_eq!(above, [52, 53, 54, 55, 55, 55, 55, 55]);
        assert_eq!(left, [67, 83, 99, 115, 115, 115, 115, 115]);
        // At the end of the picture.
        let (above, left, _) = load(12, 12, true, true);
        assert_eq!(above, [188, 189, 190, 191, 191, 191, 191, 191]);
        assert_eq!(left, [203, 219, 235, 251, 251, 251, 251, 251]);
        // Without neighbours.
        assert_eq!(load(0, 0, false, false), ([127; 8], [129; 8], 128));
        assert_eq!(load(4, 0, false, false), ([3; 8], [3, 19, 35, 51, 51, 51, 51, 51], 3));
        assert_eq!(load(0, 4, false, false).1, [48; 8]);
    }
}
