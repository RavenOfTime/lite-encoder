//! Intra prediction in 32-bit arithmetic, for samples of up to 16 bits: what
//! [`super`] does in 16 bits. The functions have the same names there.

use super::super::sample::{Depth, Sample};
use super::{block_rows, Line};

/// The filtering of 8.4.4.2.3.
pub fn smooth<S: Sample, const N: usize>(line: &Line<S>, strong: bool, depth: Depth<S>) -> Line<S> {
    let mut out = *line;
    let sample = |i: usize| i32::from(line[i].to_u16());
    let (first, corner, last) = (sample(0), sample(2 * N), sample(4 * N));
    let straight = |end: i32, middle: i32| (corner + end - 2 * middle).abs() < 1 << (depth.bits() - 5);
    if strong && N == 32 && straight(first, sample(N)) && straight(last, sample(3 * N)) {
        for i in 0..64 {
            let between = |from: i32, to: i32| S::from_u16((((64 - i) * from + i * to + 32) >> 6) as u16);
            out[i as usize] = between(first, corner);
            out[64 + i as usize] = between(corner, last);
        }
    } else {
        for (from, to) in line.windows(3).zip(&mut out[1..4 * N]) {
            let [a, b, c] = [0, 1, 2].map(|i| u32::from(from[i].to_u16()));
            *to = S::from_u16(((a + 2 * b + c + 2) >> 2) as u16);
        }
    }
    out
}

/// `INTRA_PLANAR` (8-46).
pub fn planar<S: Sample, const N: usize>(area: &mut [S], stride: usize, line: &Line<S>) {
    let sample = |i: usize| i32::from(line[i].to_u16());
    let (above_right, below_left) = (sample(3 * N + 1), sample(N - 1));
    let n = N as i32;
    let mut down = [0; N];
    let mut step = [0; N];
    for x in 0..N {
        // The line down each column, for the row before the first.
        let above = sample(2 * N + 1 + x);
        down[x] = n * above + n;
        step[x] = below_left - above;
    }
    for (y, row) in block_rows::<S, N>(area, stride).enumerate() {
        let left = sample(2 * N - 1 - y);
        for x in 0..N {
            down[x] += step[x];
            let across = n * left + (x as i32 + 1) * (above_right - left);
            row[x] = S::from_u16(((down[x] + across) >> (N.trailing_zeros() + 1)) as u16);
        }
    }
}

/// `INTRA_DC` (8.4.4.2.5).
pub fn dc<S: Sample, const N: usize>(area: &mut [S], stride: usize, line: &Line<S>, edges: bool) {
    let sample = |i: usize| u32::from(line[i].to_u16());
    let sum: u32 = (N..2 * N).chain(2 * N + 1..3 * N + 1).map(sample).sum();
    let value = (sum + N as u32) >> (N.trailing_zeros() + 1);
    for (y, row) in block_rows::<S, N>(area, stride).enumerate() {
        *row = [S::from_u16(value as u16); N];
        if edges {
            let left = sample(2 * N - 1 - y);
            row[0] = S::from_u16(((left + 3 * value + 2) >> 2) as u16);
        }
    }
    if edges {
        for (x, to) in area[..N].iter_mut().enumerate().skip(1) {
            *to = S::from_u16(((sample(2 * N + 1 + x) + 3 * value + 2) >> 2) as u16);
        }
        let around = sample(2 * N - 1) + sample(2 * N + 1);
        area[0] = S::from_u16(((around + 2 * value + 2) >> 2) as u16);
    }
}

/// A sample at the edge of a block predicted along an axis (8-60, 8-68).
#[inline(always)]
pub fn follow<S: Sample>(sample: S, neighbour: S, corner: S, depth: Depth<S>) -> S {
    let [sample, neighbour, corner] = [sample, neighbour, corner].map(|s| i32::from(s.to_u16()));
    depth.clip_long(sample + ((neighbour - corner) >> 1))
}

/// A row of samples `factor` 32nds of the way from those of `near` to those of
/// `far` (8-57).
#[inline(never)]
pub fn between<S: Sample, const N: usize>(near: &[S; N], far: &[S; N], factor: i16, row: &mut [S; N]) {
    let factor = factor as u32;
    for x in 0..N {
        let (a, b) = (u32::from(near[x].to_u16()), u32::from(far[x].to_u16()));
        row[x] = S::from_u16((((32 - factor) * a + factor * b + 16) >> 5) as u16);
    }
}
