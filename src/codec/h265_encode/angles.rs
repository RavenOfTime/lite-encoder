//! Intra prediction for a first look at many modes of the same block, spec
//! 8.4.4.2. What is coded in the end is predicted by the decoder's code.
//!
//! The samples around the block are gathered and smoothed once for all modes.
//! The modes that predict from the left are made like those that predict from
//! above, with everything turned on its side, and stay like that: it makes no
//! difference to a comparison with a source that is turned as well.

use super::field::{at, STRIDES};
use super::grid::{ACROSS, DC, DOWN, PLANAR};
use crate::avx2::{self, Kernel};
use crate::codec::h265::decoder::intra::Available;

/// Samples from one row of a prediction to the next.
pub(super) const ROW: usize = 32;

/// The samples around a block of `n` by `n`, from the lower end of the column
/// to the left up to the corner, which is at `2 * n`, and on to the right end
/// of the row above. The rest is only there to be read.
type Line = [u8; 4 * 32 + 8];

/// A prediction, or a source to compare it with.
pub(super) type Square = [[u8; ROW]; ROW];

/// All that a block may be predicted from.
pub(super) struct Surroundings {
    /// As they are, and seen from the other end.
    plain: [Line; 2],
    smooth: [Line; 2],
    size: usize,
    is_luma: bool,
}

/// `intraPredAngle` of modes 18 to 34, spec table 8-5. Those of 2 to 17 are the
/// same backwards from 34.
const ANGLES: [i8; 17] = [-32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32];

/// `invAngle` of modes 18 to 25, spec table 8-6, without the sign.
const INVERSE: [i32; 8] = [256, 315, 390, 482, 630, 910, 1638, 4096];

impl Surroundings {
    /// Of the block at this place of a component's plane in the field.
    pub(super) fn new(
        plane: &[u8],
        component: usize,
        (x, y): (usize, usize),
        size: usize,
        available: Available,
    ) -> Self {
        let mut line = [0; 4 * 32 + 8];
        gather(&mut line, plane, STRIDES[component], at(component, x, y), size, component == 0, available);
        let is_luma = component == 0;
        let mut around = Surroundings { plain: [line; 2], smooth: [line; 2], size, is_luma };
        if is_luma && size > 4 {
            avx2::run(Smooth { line: &line, out: &mut around.smooth[0], size });
            let [upright, turned] = &mut around.smooth;
            turn_round(upright, turned, size);
        }
        turn_round(&line, &mut around.plain[1], size);
        around
    }

    /// Predicts the block in a mode. Returns whether it lies on its side.
    pub(super) fn predict(&self, mode: u8, out: &mut Square) -> bool {
        let is_turned = (2..18).contains(&mode);
        // From here on as if it were predicted from above.
        let mode = if is_turned { 36 - mode } else { mode };
        // `filterFlag`, spec 8.4.4.2.3.
        let distance = mode.abs_diff(DOWN).min(mode.abs_diff(ACROSS));
        let is_smooth = match self.size {
            8 => distance > 7,
            16 => distance > 1,
            _ => distance > 0,
        };
        let lines = if self.is_luma && self.size > 4 && mode != DC && is_smooth { &self.smooth } else { &self.plain };
        let line = &lines[usize::from(is_turned)];
        let has_edges = self.is_luma && self.size < 32;
        match self.size {
            4 => predict::<4>(line, mode, has_edges, out),
            8 => predict::<8>(line, mode, has_edges, out),
            16 => predict::<16>(line, mode, has_edges, out),
            _ => predict::<32>(line, mode, has_edges, out),
        }
        is_turned
    }
}

fn predict<const N: usize>(line: &Line, mode: u8, has_edges: bool, out: &mut Square) {
    match mode {
        PLANAR => avx2::run(Planar::<N> { line, out }),
        DC => even::<N>(line, has_edges, out),
        _ => {
            let angle = i32::from(ANGLES[usize::from(mode - 18).min(16)]);
            let mut with_side;
            let mut line = line;
            // Samples from before the corner go before it, spec 8-54.
            let count = -((N as i32 * angle) >> 5);
            if count > 1 {
                with_side = *line;
                let inverse = INVERSE[usize::from(mode - 18).min(7)];
                for i in 1..=count {
                    with_side[2 * N - i as usize] = line[2 * N - ((i * inverse + 128) >> 8) as usize];
                }
                line = &with_side;
            }
            avx2::run(Slanted::<N> { line, angle, out });
            if angle == 0 && has_edges {
                let (first, corner) = (i16::from(line[2 * N + 1]), i16::from(line[2 * N]));
                for (row, &left) in out.iter_mut().zip(line[N..2 * N].iter().rev()) {
                    row[0] = (first + ((i16::from(left) - corner) >> 1)).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Gathers the samples around a block, and puts in those that are missing, spec
/// 8.4.4.2.2: each is like the one before it on the line.
fn gather(line: &mut Line, plane: &[u8], stride: usize, at: usize, n: usize, is_luma: bool, available: Available) {
    // Samples that each bit stands for.
    let run = if is_luma { 4 } else { 2 };
    let runs = 2 * n / run;
    let all = u32::MAX >> (32 - runs);
    let (left, above) = (available.left & all, available.above & all);
    let count = (32 - left.leading_zeros()) as usize * run;
    let column = plane[at - 1..].iter().step_by(stride);
    for (to, &from) in line[2 * n - count..2 * n].iter_mut().rev().zip(column) {
        *to = from;
    }
    line[2 * n] = plane[at - stride - 1];
    line[2 * n + 1..][..2 * n].copy_from_slice(&plane[at - stride..][..2 * n]);
    if left == all && above == all && available.corner {
        return;
    }
    let is_there = |i: usize| match i.checked_sub(runs) {
        None => left >> (runs - 1 - i) & 1 != 0,
        Some(0) => available.corner,
        Some(i) => above >> (i - 1) & 1 != 0,
    };
    let place = |i: usize| match i.checked_sub(runs) {
        None => (i * run, (i + 1) * run),
        Some(0) => (2 * n, 2 * n + 1),
        Some(i) => (2 * n + 1 + (i - 1) * run, 2 * n + 1 + i * run),
    };
    let first = (0..=2 * runs).find(|&i| is_there(i));
    let mut last = first.map_or(128, |i| line[place(i).0]);
    for i in 0..=2 * runs {
        let (start, end) = place(i);
        if !is_there(i) {
            line[start..end].fill(last);
        }
        last = line[end - 1];
    }
}

/// The line from its other end.
fn turn_round(line: &Line, out: &mut Line, n: usize) {
    for (to, &from) in out[..=4 * n].iter_mut().rev().zip(line) {
        *to = from;
    }
}

/// The filter of spec 8.4.4.2.3.
struct Smooth<'a> {
    line: &'a Line,
    out: &'a mut Line,
    size: usize,
}

impl Kernel for Smooth<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Smooth { line, out, size: n } = self;
        let ends = [line[0], line[2 * n], line[4 * n]].map(i32::from);
        let [first, corner, last] = ends;
        // Close to the mean of the two ends in the middle.
        let is_straight = |end: i32, middle: u8| (corner + end - 2 * i32::from(middle)).abs() < 8;
        if n == 32 && is_straight(first, line[n]) && is_straight(last, line[3 * n]) {
            for i in 0..64 {
                out[i] = (((64 - i as i32) * first + i as i32 * corner + 32) >> 6) as u8;
                out[64 + i] = (((64 - i as i32) * corner + i as i32 * last + 32) >> 6) as u8;
            }
            return;
        }
        for i in 1..4 * 32 {
            let [a, b, c] = [line[i - 1], line[i], line[i + 1]].map(u16::from);
            out[i] = ((a + 2 * b + c + 2) >> 2) as u8;
        }
        (out[0], out[4 * n]) = (line[0], line[4 * n]);
    }
}

/// Each row is the line above moved by `angle` 32nds of a sample more than the
/// row before, spec 8-56 to 8-59.
struct Slanted<'a, const N: usize> {
    line: &'a Line,
    angle: i32,
    out: &'a mut Square,
}

impl<const N: usize> Kernel for Slanted<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (y, row) in (1..).zip(&mut self.out[..N]) {
            let moved = y * self.angle;
            let from = &self.line[(2 * N as i32 + 1 + (moved >> 5)) as usize..][..N + 1];
            let (near, far): (&[u8; N], &[u8; N]) =
                (from.first_chunk().expect("N of N + 1"), from.last_chunk().expect("N of N + 1"));
            let part = (moved & 31) as u16;
            let row: &mut [u8; N] = row.first_chunk_mut().expect("the largest block fits");
            for x in 0..N {
                row[x] = ((u16::from(near[x]) * (32 - part) + u16::from(far[x]) * part + 16) >> 5) as u8;
            }
        }
    }
}

/// The mean of a line from left to right and one from top to bottom, spec
/// 8.4.4.2.4.
struct Planar<'a, const N: usize> {
    line: &'a Line,
    out: &'a mut Square,
}

impl<const N: usize> Kernel for Planar<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let above: &[u8; N] = self.line[2 * N + 1..].first_chunk().expect("the line is longer");
        let (below, right) = (u16::from(self.line[N - 1]), u16::from(self.line[3 * N + 1]));
        let shift = N.ilog2() + 1;
        for (y, row) in self.out[..N].iter_mut().enumerate() {
            let left = u16::from(self.line[2 * N - 1 - y]);
            let row: &mut [u8; N] = row.first_chunk_mut().expect("the largest block fits");
            let y = y as u16;
            for x in 0..N {
                let n = N as u16;
                let across = (n - 1 - x as u16) * left + (x as u16 + 1) * right;
                let down = (n - 1 - y) * u16::from(above[x]) + (y + 1) * below;
                row[x] = ((across + down + n) >> shift) as u8;
            }
        }
    }
}

/// `INTRA_DC`, spec 8.4.4.2.5.
fn even<const N: usize>(line: &Line, has_edges: bool, out: &mut Square) {
    let (left, above) = (&line[N..2 * N], &line[2 * N + 1..][..N]);
    let sum: u32 = left.iter().chain(above).map(|&sample| u32::from(sample)).sum();
    let mean = (sum + N as u32) >> (N.ilog2() + 1);
    for row in &mut out[..N] {
        row[..N].fill(mean as u8);
    }
    if has_edges {
        let lean = |sample: u8| ((u32::from(sample) + 3 * mean + 2) >> 2) as u8;
        for (to, &from) in out[0].iter_mut().zip(above) {
            *to = lean(from);
        }
        for (row, &from) in out.iter_mut().zip(left.iter().rev()) {
            row[0] = lean(from);
        }
        out[0][0] = ((u32::from(left[N - 1]) + u32::from(above[0]) + 2 * mean + 2) >> 2) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::super::field::Field;
    use super::*;

    /// All modes of all sizes, with every kind of gap in what is around.
    #[test]
    fn every_mode_equals_the_decoders() {
        let mut state = 9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state >> 7
        };
        for round in 0..300 {
            let component = round % 3;
            let mut field = Field::default();
            // Noise, and nearly even areas for the strong filter.
            let range = if round % 2 == 0 { 256 } else { 5 };
            field.fill_with(|| (next() % range + (256 - range) / 2) as u8);
            for log2_size in 2..=if component == 0 { 5 } else { 4 } {
                let size = 1usize << log2_size;
                let place = [next(), next()].map(|place| place as usize % ((64 >> usize::from(component > 0)) / size) * size);
                let available = match next() % 3 {
                    0 => Available { left: u32::MAX, above: u32::MAX, corner: true },
                    1 => Available { left: next() & 3, above: next() & 7, corner: next() & 1 != 0 },
                    _ => Available { left: next(), above: next(), corner: next() & 1 != 0 },
                };
                // What lies below or to the right of the field is never there.
                let around = field.surroundings(component, place.into(), size, available);
                for mode in 0..35 {
                    let mut mine = [[0; ROW]; ROW];
                    let is_turned = around.predict(mode, &mut mine);
                    let mut theirs = field.clone();
                    theirs.predict(component, place.into(), log2_size, mode, available);
                    let theirs = theirs.block(component, place[0], place[1]);
                    for (y, x) in (0..size * size).map(|i| (i / size, i % size)) {
                        let mine = if is_turned { mine[x][y] } else { mine[y][x] };
                        assert_eq!(mine, theirs.at(x, y).samples[0], "{size}x{size} mode {mode} at {x}, {y}, {available:?}");
                    }
                }
            }
        }
    }
}
