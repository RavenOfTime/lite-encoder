//! Intra sample prediction (8.4.4.2).
//!
//! The neighbouring samples of a block are kept as one line that starts at
//! the bottom of the left column, goes up to the corner, and on to the right
//! end of the row above. Along it, putting in missing samples (8.4.4.2.2) is
//! copying the sample before, and smoothing (8.4.4.2.3) is one filter. Seen
//! from its other end, it turns the modes that predict from the left into
//! those that predict from above.
//!
//! The predictions are made a row at a time, for a block size that is known
//! when the code is compiled, so the compiler makes vector instructions of
//! the loops. The tests hold the clauses as they are written, and compare.

mod long;

use super::sample::{Depth, Sample};

/// `INTRA_PLANAR`, `INTRA_DC`, and the two modes along the axes.
const PLANAR: u8 = 0;
const DC: u8 = 1;
const HORIZONTAL: u8 = 10;
const VERTICAL: u8 = 26;
/// The first mode that predicts from the row above.
const FIRST_FROM_ABOVE: u8 = 18;

/// `intraPredAngle` of modes 2 to 34 (table 8-5).
const ANGLE: [i8; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, //
    -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// `invAngle` of modes 11 to 25 (table 8-6).
const INVERSE_ANGLE: [i16; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, //
    -315, -390, -482, -630, -910, -1638, -4096,
];

/// One transform block to predict.
#[derive(Clone, Copy, Debug)]
pub struct IntraBlock {
    /// 0 for luma, 1 and 2 for Cb and Cr.
    pub component: usize,
    /// Its top left sample in the component's plane.
    pub x: usize,
    pub y: usize,
    pub log2_size: u32,
    /// `predModeIntra`, 0 to 34.
    pub mode: u8,
    /// `strong_intra_smoothing_enabled_flag`.
    pub strong_smoothing: bool,
    /// `implicit_rdpcm_enabled_flag && cu_transquant_bypass_flag`, which is
    /// `disableIntraBoundaryFilter` (always false without extensions).
    pub no_boundary_filter: bool,
}

/// Which of a block's neighbouring samples may be used, after the rules for
/// availability (6.4.1) and constrained intra prediction.
///
/// A bit stands for a run of 4 luma samples, so 4 samples of a luma plane
/// and 2 of a 4:2:0 chroma plane, see [`Shape`]. Bit 0 is the run next to the
/// corner.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Available {
    /// The column to the left, from the block's first row down to twice its
    /// height.
    pub left: u32,
    /// The row above, from the block's first column to twice its width.
    pub above: u32,
    /// The sample above and to the left.
    pub corner: bool,
}

/// What the chroma format and the range extension change for a block.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// The samples that each bit of [`Available`] stands for, to the left and
    /// above.
    pub left_run: usize,
    pub above_run: usize,
    /// Whether the neighbouring samples are smoothed where size and mode ask
    /// for it: not without `intra_smoothing_disabled_flag` for luma, and for
    /// chroma in 4:4:4.
    pub smoothed: bool,
}

/// Predicts `block` into `plane` from the samples already around it, in a 4:2:0
/// picture.
pub fn predict<S: Sample>(
    plane: &mut [S],
    stride: usize,
    block: &IntraBlock,
    available: Available,
    depth: Depth<S>,
) {
    let luma = block.component == 0;
    let run = if luma { 4 } else { 2 };
    let shape = Shape { left_run: run, above_run: run, smoothed: luma };
    predict_shaped(plane, stride, block, shape, available, depth);
}

/// The same in any picture.
#[inline(always)]
pub fn predict_shaped<S: Sample>(
    plane: &mut [S],
    stride: usize,
    block: &IntraBlock,
    shape: Shape,
    available: Available,
    depth: Depth<S>,
) {
    match block.log2_size {
        2 => predict_size::<S, 4>(plane, stride, block, shape, available, depth),
        3 => predict_size::<S, 8>(plane, stride, block, shape, available, depth),
        4 => predict_size::<S, 16>(plane, stride, block, shape, available, depth),
        _ => predict_size::<S, 32>(plane, stride, block, shape, available, depth),
    }
}

/// The neighbouring samples `p` of an `N` by `N` block in one line:
/// `p[-1][2 * N - 1]` is first, `p[-1][-1]` is at `2 * N`, and
/// `p[2 * N - 1][-1]` is at `4 * N`. What follows is not used, but may be
/// read.
type Line<S> = [S; 4 * 32 + 2];

/// 8.4.4.2.1 for blocks of `N` by `N` samples.
fn predict_size<S: Sample, const N: usize>(
    plane: &mut [S],
    stride: usize,
    block: &IntraBlock,
    shape: Shape,
    available: Available,
    depth: Depth<S>,
) {
    // A damaged stream may ask for a block outside the plane, however far.
    let last_row = block.y.saturating_add(N - 1).saturating_mul(stride);
    let end = block.x.saturating_add(N);
    if end > stride || last_row.saturating_add(end) > plane.len() {
        return;
    }
    let at = block.y * stride + block.x;
    let luma = block.component == 0;
    let mut line = neighbours::<S, N>(plane, stride, block, shape, available, depth);
    if shape.smoothed && is_smoothed::<N>(block.mode) {
        line = smooth::<S, N>(&line, block.strong_smoothing && luma, depth);
    }
    let edges = luma && N < 32;
    let area = &mut plane[at..];
    match block.mode {
        PLANAR => planar::<S, N>(area, stride, &line),
        DC => dc::<S, N>(area, stride, &line, edges),
        HORIZONTAL => horizontal::<S, N>(area, stride, &line, edges && !block.no_boundary_filter, depth),
        VERTICAL => vertical::<S, N>(area, stride, &line, edges && !block.no_boundary_filter, depth),
        _ => angular::<S, N>(area, stride, &line, block.mode),
    }
}

/// The rows of an `N` by `N` block that starts `area`.
#[inline(always)]
fn block_rows<S: Sample, const N: usize>(area: &mut [S], stride: usize) -> impl Iterator<Item = &mut [S; N]> {
    let rows = area.chunks_mut(stride).take(N);
    rows.map(|row| row.first_chunk_mut().expect("the block is inside the plane"))
}

/// Gathers the neighbouring samples, and puts in those that are missing
/// (8.4.4.2.2).
#[inline(always)]
fn neighbours<S: Sample, const N: usize>(
    plane: &[S],
    stride: usize,
    block: &IntraBlock,
    Shape { left_run, above_run, .. }: Shape,
    mut available: Available,
    depth: Depth<S>,
) -> Line<S> {
    let [all_left, all_above] = [left_run, above_run].map(|run| u32::MAX >> (32 - 2 * N / run));
    // Nothing outside the plane is read, whatever `available` says.
    if block.x == 0 {
        (available.left, available.corner) = (0, false);
    }
    if block.y == 0 {
        (available.above, available.corner) = (0, false);
    }
    let (left, above) = (available.left & all_left, available.above & all_above);

    let mut line: Line<S> = [S::default(); 4 * 32 + 2];
    let at = block.y * stride + block.x;
    if left != 0 {
        let count = (32 - left.leading_zeros()) as usize * left_run;
        let column = plane[at - 1..].iter().step_by(stride);
        for (to, from) in line[2 * N - count..2 * N].iter_mut().rev().zip(column) {
            *to = *from;
        }
    }
    if available.corner {
        line[2 * N] = plane[at - stride - 1];
    }
    if above != 0 {
        let row = &plane[at - stride..];
        if block.x + 2 * N <= stride {
            line[2 * N + 1..][..2 * N].copy_from_slice(&row[..2 * N]);
        } else {
            let count = stride - block.x;
            line[2 * N + 1..][..count].copy_from_slice(&row[..count]);
        }
    }
    if left == all_left && above == all_above && available.corner {
        return line;
    }

    // Two runs of samples that reach to the corner from both sides, or as far
    // as they go, are what most blocks have.
    let reaches = |runs: u32| runs & runs.wrapping_add(1) == 0;
    if available.corner && reaches(left) && reaches(above) {
        let first = 2 * N - left.trailing_ones() as usize * left_run;
        let end = 2 * N + 1 + above.trailing_ones() as usize * above_run;
        let (before, after) = (line[first], line[end - 1]);
        line[..first].fill(before);
        line[end..=4 * N].fill(after);
        return line;
    }
    // The first sample there is, going along the line.
    let mut last = if left != 0 {
        line[2 * N - (32 - left.leading_zeros()) as usize * left_run]
    } else if available.corner {
        line[2 * N]
    } else if above != 0 {
        line[2 * N + 1 + above.trailing_zeros() as usize * above_run]
    } else {
        depth.middle()
    };
    let mut fill = |samples: &mut [S], there: bool| {
        if !there {
            samples.fill(last);
        }
        last = samples[samples.len() - 1];
    };
    for (i, samples) in line[..2 * N].chunks_exact_mut(left_run).enumerate() {
        fill(samples, left >> (2 * N / left_run - 1 - i) & 1 != 0);
    }
    fill(&mut line[2 * N..=2 * N], available.corner);
    for (i, samples) in line[2 * N + 1..=4 * N].chunks_exact_mut(above_run).enumerate() {
        fill(samples, above >> i & 1 != 0);
    }
    line
}

/// `filterFlag` (8.4.4.2.3) of a block whose neighbours are smoothed at all.
#[inline(always)]
fn is_smoothed<const N: usize>(mode: u8) -> bool {
    // `intraHorVerDistThres` (table 8-4).
    let threshold = match N {
        8 => 7,
        16 => 1,
        _ => 0,
    };
    let distance = mode.abs_diff(VERTICAL).min(mode.abs_diff(HORIZONTAL));
    N != 4 && mode != DC && distance > threshold
}

/// The filtering of 8.4.4.2.3. The two ends stay as they are.
#[inline(always)]
fn smooth<S: Sample, const N: usize>(line: &Line<S>, strong: bool, depth: Depth<S>) -> Line<S> {
    if S::LONG {
        return long::smooth::<S, N>(line, strong, depth);
    }
    let mut out = *line;
    let sample = |i: usize| i32::from(line[i].to_u16());
    let (first, corner, last) = (sample(0), sample(2 * N), sample(4 * N));
    // Nearly straight: the middle is close to the mean of the two ends.
    let straight = |end: i32, middle: i32| (corner + end - 2 * middle).abs() < 1 << (depth.bits() - 5);
    if strong && N == 32 && straight(first, sample(N)) && straight(last, sample(3 * N)) {
        // `biIntFlag`: a straight line from the corner to each end.
        let (first, corner, last) = (first as u16, corner as u16, last as u16);
        let (left, above) = out.split_at_mut(64);
        for i in 0..64 {
            left[i] = S::from_u16(((64 - i as u16) * first + i as u16 * corner + 32) >> 6);
            above[i] = S::from_u16(((64 - i as u16) * corner + i as u16 * last + 32) >> 6);
        }
    } else {
        let sides = line.windows(3).zip(&mut out[1..4 * N]);
        for (from, to) in sides {
            let [a, b, c] = [0, 1, 2].map(|i| from[i].to_u16());
            *to = S::from_u16((a + 2 * b + c + 2) >> 2);
        }
    }
    out
}

/// `INTRA_PLANAR` (8.4.4.2.4): the mean of a line from left to right and one
/// from top to bottom.
///
/// (8-45) is a sum of four products. Seen from one sample to the next, the
/// two for the line down only grow by a fixed step in each column, and the two
/// for the line across are one product with the place in the row. The sums are
/// at most `2 * N * 255 + N`, or 65504 for 10 bits. What is in between may go
/// around the end of 16 bits and comes back.
fn planar<S: Sample, const N: usize>(area: &mut [S], stride: usize, line: &Line<S>) {
    if S::LONG {
        return long::planar::<S, N>(area, stride, line);
    }

    /// Places in a row are counted from here, which the product then has too
    /// much. With small factors the compiler would take a shift or an addition
    /// here and there for the product, and no vector instruction for all.
    const FIRST: u16 = 32;

    let above: &[S; N] = line[2 * N + 1..].first_chunk().expect("N samples above");
    let above_right = line[3 * N + 1].to_u16();
    let below_left = line[N - 1].to_u16();
    let left = line[N..2 * N].iter().rev();
    let shift = N.trailing_zeros() + 1;
    let n = N as u16;
    // `(nTbS - 1 - y) * p[x][-1] + (y + 1) * p[-1][nTbS] + nTbS` for the row
    // before the first.
    let mut down = [0; N];
    let mut step = [0; N];
    for x in 0..N {
        down[x] = n * above[x].to_u16() + n;
        step[x] = below_left.wrapping_sub(above[x].to_u16());
    }
    for (row, &left) in block_rows::<S, N>(area, stride).zip(left) {
        let left = left.to_u16();
        let across_step = above_right.wrapping_sub(left);
        let across = (n * left).wrapping_sub(across_step.wrapping_mul(FIRST));
        for x in 0..N {
            down[x] = down[x].wrapping_add(step[x]);
            let across = (x as u16 + 1 + FIRST).wrapping_mul(across_step).wrapping_add(across);
            row[x] = S::from_u16(down[x].wrapping_add(across) >> shift);
        }
    }
}

/// `INTRA_DC` (8.4.4.2.5). With `edges`, the first row and column lean
/// towards the samples next to them.
fn dc<S: Sample, const N: usize>(area: &mut [S], stride: usize, line: &Line<S>, edges: bool) {
    if S::LONG {
        return long::dc::<S, N>(area, stride, line, edges);
    }
    let above = &line[2 * N + 1..][..N];
    let left = &line[N..2 * N];
    let sum = |samples: &[S]| samples.iter().map(|&sample| u32::from(sample.to_u16())).sum::<u32>();
    let value = (sum(above) + sum(left) + N as u32) >> (N.trailing_zeros() + 1);
    let value = value as u16;
    for row in block_rows::<S, N>(area, stride) {
        *row = [S::from_u16(value); N];
    }
    if edges {
        for (to, &from) in area[..N].iter_mut().zip(above) {
            *to = S::from_u16((from.to_u16() + 3 * value + 2) >> 2);
        }
        for (row, &from) in area.chunks_mut(stride).zip(left.iter().rev()) {
            row[0] = S::from_u16((from.to_u16() + 3 * value + 2) >> 2);
        }
        let around = left[N - 1].to_u16() + above[0].to_u16();
        area[0] = S::from_u16((around + 2 * value + 2) >> 2);
    }
}

/// A sample at the edge of a block predicted along an axis, which follows
/// half of what the other neighbours do (8-60, 8-68).
#[inline(always)]
fn follow<S: Sample>(sample: S, neighbour: S, corner: S, depth: Depth<S>) -> S {
    if S::LONG {
        return long::follow(sample, neighbour, corner, depth);
    }
    let step = (neighbour.to_i16() - corner.to_i16()) >> 1;
    depth.clip(sample.to_i16() + step)
}

/// Mode 10 (8.4.4.2.6): `intraPredAngle` is 0, so each row is the sample to
/// its left.
fn horizontal<S: Sample, const N: usize>(
    area: &mut [S],
    stride: usize,
    line: &Line<S>,
    edge: bool,
    depth: Depth<S>,
) {
    let left = line[N..2 * N].iter().rev();
    for (row, &left) in block_rows::<S, N>(area, stride).zip(left) {
        *row = [left; N];
    }
    if edge {
        for (to, &above) in area[..N].iter_mut().zip(&line[2 * N + 1..]) {
            *to = follow(line[2 * N - 1], above, line[2 * N], depth);
        }
    }
}

/// Mode 26 (8.4.4.2.6): each column is the sample above it.
fn vertical<S: Sample, const N: usize>(
    area: &mut [S],
    stride: usize,
    line: &Line<S>,
    edge: bool,
    depth: Depth<S>,
) {
    let above: &[S; N] = line[2 * N + 1..].first_chunk().expect("N samples above");
    for row in block_rows::<S, N>(area, stride) {
        *row = *above;
    }
    if edge {
        for (row, &left) in area.chunks_mut(stride).zip(line[N..2 * N].iter().rev()) {
            row[0] = follow(above[0], left, line[2 * N], depth);
        }
    }
}

/// The other modes of 8.4.4.2.6.
///
/// Those below 18 are the same as those from 18 on with `x` and `y` changed
/// over. So they are predicted from the line turned round, and the block is
/// then turned on its side.
fn angular<S: Sample, const N: usize>(area: &mut [S], stride: usize, line: &Line<S>, mode: u8) {
    let mode = mode.min(34);
    let angle = i32::from(ANGLE[usize::from(mode) - 2]);
    let from_above = mode >= FIRST_FROM_ABOVE;
    let turned;
    let line = if from_above {
        line
    } else {
        let mut other: Line<S> = [S::default(); 4 * 32 + 2];
        let from = line[1..=4 * N].as_chunks::<8>().0.iter().rev();
        for (to, from) in other[..4 * N].as_chunks_mut::<8>().0.iter_mut().zip(from) {
            *to = S::reversed(from);
        }
        other[4 * N] = line[0];
        turned = other;
        &turned
    };

    // `ref`, whose entry 0 is at `2 * N`: the corner, and the samples after
    // it as they are. For a negative angle, samples from before the corner go
    // before it (8-54, 8-62).
    let mut with_side;
    let reference = if angle < 0 {
        with_side = *line;
        let inverse = i32::from(INVERSE_ANGLE[usize::from(mode) - 11]);
        let count = -((N as i32 * angle) >> 5);
        if count > 1 {
            for i in 1..=count {
                let distance = (i * -inverse + 128) >> 8;
                with_side[2 * N - i as usize] = line[2 * N - distance as usize];
            }
        }
        &with_side
    } else {
        line
    };

    if from_above {
        slanted_rows::<S, N>(reference, angle, block_rows::<S, N>(area, stride));
    } else {
        let mut block = [[S::default(); N]; N];
        slanted_rows::<S, N>(reference, angle, block.iter_mut());
        turn::<S, N>(&block, area, stride);
    }
}

/// (8-56) to (8-59): each row is `ref` moved by `angle` 32nds of a sample
/// more than the row before.
#[inline(always)]
fn slanted_rows<'a, S: Sample, const N: usize>(
    reference: &Line<S>,
    angle: i32,
    rows: impl Iterator<Item = &'a mut [S; N]>,
) {
    for (y, row) in (1..).zip(rows) {
        let (index, factor) = ((y * angle) >> 5, ((y * angle) & 31) as i16);
        // From `ref[iIdx + 1]` on. `iIdx` is -N to N.
        let from = &reference[(2 * N as i32 + index + 1) as usize..][..N + 1];
        let near = from.first_chunk().expect("N of N + 1 samples");
        let far = from.last_chunk().expect("N of N + 1 samples");
        if factor == 0 {
            *row = *near;
        } else if S::LONG {
            long::between(near, far, factor, row);
        } else {
            between(near, far, factor, row);
        }
    }
}

/// A row of samples `factor` 32nds of the way from those of `near` to those of
/// `far` (8-57).
///
/// The function is not put into the loops around it, where the compiler would
/// find another way to do it than by vector instructions.
#[inline(never)]
fn between<S: Sample, const N: usize>(near: &[S; N], far: &[S; N], factor: i16, row: &mut [S; N]) {
    for x in 0..N {
        // (32 - iFact) * a + iFact * b, between 32 * a and 32 * b. That and
        // the 16 just fit for 10 bits.
        let (a, b) = (near[x].to_i16(), far[x].to_i16());
        row[x] = S::from_i16((32 * a + factor * (b - a) + 16) >> 5);
    }
}

/// Shuffles 128 samples like two halves of a pack of cards. As the number of
/// a place has seven bits, that moves its highest bit to the lowest place.
#[inline(always)]
pub(super) fn riffle<S: Sample>(from: &[S; 128]) -> [S; 128] {
    let mut to = [S::default(); 128];
    for i in 0..64 {
        to[2 * i] = from[i];
        to[2 * i + 1] = from[64 + i];
    }
    to
}

/// Writes `block` to `area` with rows and columns changed over.
///
/// This is done for 8 rows of 16 samples at a time, or as much as there is.
/// The three bits of the row start above the four bits of the column, and
/// three riffles put them below.
#[inline(always)]
fn turn<S: Sample, const N: usize>(block: &[[S; N]; N], area: &mut [S], stride: usize) {
    const ROWS: usize = 8;
    const COLUMNS: usize = 16;
    for (top, block) in (0..).step_by(ROWS).zip(block.chunks(ROWS)) {
        for left in (0..N).step_by(COLUMNS) {
            let mut samples = [S::default(); ROWS * COLUMNS];
            for (to, from) in samples.as_chunks_mut::<COLUMNS>().0.iter_mut().zip(block) {
                let count = N.min(COLUMNS);
                to[..count].copy_from_slice(&from[left..][..count]);
            }
            let samples = riffle(&riffle(&riffle(&samples)));
            let rows = block_rows::<S, N>(&mut area[left * stride..], stride);
            for (to, from) in rows.zip(samples.as_chunks::<ROWS>().0).take(COLUMNS) {
                let count = N.min(ROWS);
                to[top..][..count].copy_from_slice(&from[..count]);
            }
        }
    }
}

/// The clauses as they are written, and the fast versions against them.
#[cfg(test)]
mod tests {
    use super::super::noise::Noise;
    use super::*;

    /// The samples `p[x][y]` of a block, where they are available. Only
    /// places with `x` or `y` equal to -1 are used.
    #[derive(Clone)]
    struct Samples {
        bit_depth: u32,
        n_tbs: i32,
        left: Vec<Option<i32>>,
        above: Vec<Option<i32>>,
    }

    impl Samples {
        fn new(n_tbs: i32, bit_depth: u32) -> Samples {
            let none = vec![None; 2 * n_tbs as usize + 1];
            Samples { bit_depth, n_tbs, left: none.clone(), above: none }
        }

        fn at(&mut self, x: i32, y: i32) -> &mut Option<i32> {
            if x == -1 { &mut self.left[(y + 1) as usize] } else { assert_eq!(y, -1); &mut self.above[x as usize] }
        }

        fn p(&self, x: i32, y: i32) -> i32 {
            self.clone().at(x, y).expect("a value")
        }

        /// The places in the order of the search in 8.4.4.2.2.
        fn places(&self) -> Vec<(i32, i32)> {
            let n = self.n_tbs;
            (-1..2 * n).rev().map(|y| (-1, y)).chain((0..2 * n).map(|x| (x, -1))).collect()
        }

        /// 8.4.4.2.2.
        fn substitute(&mut self) {
            let places = self.places();
            let middle = 1 << (self.bit_depth - 1);
            let Some(first) = places.iter().find_map(|&(x, y)| *self.at(x, y)) else {
                places.iter().for_each(|&(x, y)| *self.at(x, y) = Some(middle));
                return;
            };
            let n = self.n_tbs;
            if self.at(-1, n * 2 - 1).is_none() {
                *self.at(-1, n * 2 - 1) = Some(first);
            }
            for y in (-1..=n * 2 - 2).rev() {
                if self.at(-1, y).is_none() {
                    *self.at(-1, y) = *self.at(-1, y + 1);
                }
            }
            for x in 0..n * 2 {
                if self.at(x, -1).is_none() {
                    *self.at(x, -1) = *self.at(x - 1, -1);
                }
            }
        }

        /// 8.4.4.2.3.
        fn filter(&mut self, block: &IntraBlock) {
            let n = self.n_tbs;
            let mode = i32::from(block.mode);
            let threshold = match n {
                4 => return,
                8 => 7,
                16 => 1,
                _ => 0,
            };
            if mode == 1 || (mode - 26).abs().min((mode - 10).abs()) <= threshold {
                return;
            }
            let before = self.clone();
            let p = |x, y| before.p(x, y);
            let limit = 1 << (self.bit_depth - 5);
            let bi_int = block.strong_smoothing
                && n == 32
                && (p(-1, -1) + p(n * 2 - 1, -1) - 2 * p(n - 1, -1)).abs() < limit
                && (p(-1, -1) + p(-1, n * 2 - 1) - 2 * p(-1, n - 1)).abs() < limit;
            if bi_int {
                for i in 0..=62 {
                    *self.at(-1, i) = Some(((63 - i) * p(-1, -1) + (i + 1) * p(-1, 63) + 32) >> 6);
                    *self.at(i, -1) = Some(((63 - i) * p(-1, -1) + (i + 1) * p(63, -1) + 32) >> 6);
                }
                return;
            }
            *self.at(-1, -1) = Some((p(-1, 0) + 2 * p(-1, -1) + p(0, -1) + 2) >> 2);
            for i in 0..=n * 2 - 2 {
                *self.at(-1, i) = Some((p(-1, i + 1) + 2 * p(-1, i) + p(-1, i - 1) + 2) >> 2);
                *self.at(i, -1) = Some((p(i - 1, -1) + 2 * p(i, -1) + p(i + 1, -1) + 2) >> 2);
            }
        }
    }

    /// Table 8-5 and table 8-6, column by column.
    const INTRA_PRED_ANGLE: [i32; 35] = [
        0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
        -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
    ];
    const INV_ANGLE: [i32; 26] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482,
        -630, -910, -1638, -4096,
    ];

    /// 8.4.4.2.4 to 8.4.4.2.6. The result is `predSamples[y][x]`.
    fn plain_modes(p: &Samples, block: &IntraBlock) -> Vec<Vec<i32>> {
        let n = p.n_tbs;
        let log2 = n.ilog2();
        let max = (1 << p.bit_depth) - 1;
        let p = |x: i32, y: i32| p.p(x, y);
        let clip1 = |x: i32| x.clamp(0, max);
        let luma = block.component == 0;
        let mode = i32::from(block.mode);
        let mut pred = vec![vec![0; n as usize]; n as usize];
        let mut set = |x: i32, y: i32, value: i32| pred[y as usize][x as usize] = value;
        let everywhere = || (0..n).flat_map(|y| (0..n).map(move |x| (x, y)));
        if mode == 0 {
            for (x, y) in everywhere() {
                let sum = (n - 1 - x) * p(-1, y) + (x + 1) * p(n, -1) + (n - 1 - y) * p(x, -1)
                    + (y + 1) * p(-1, n) + n;
                set(x, y, sum >> (log2 + 1));
            }
        } else if mode == 1 {
            let sum: i32 = (0..n).map(|i| p(i, -1) + p(-1, i)).sum();
            let dc_val = (sum + n) >> (log2 + 1);
            for (x, y) in everywhere() {
                set(x, y, dc_val);
            }
            if luma && n < 32 {
                set(0, 0, (p(-1, 0) + 2 * dc_val + p(0, -1) + 2) >> 2);
                for i in 1..n {
                    set(i, 0, (p(i, -1) + 3 * dc_val + 2) >> 2);
                    set(0, i, (p(-1, i) + 3 * dc_val + 2) >> 2);
                }
            }
        } else {
            let angle = INTRA_PRED_ANGLE[mode as usize];
            let from_above = mode >= 18;
            // The two branches of the clause differ only in what is x and
            // what is y.
            let p = |x, y| if from_above { p(x, y) } else { p(y, x) };
            let mut set = |x, y, value| if from_above { set(x, y, value) } else { set(y, x, value) };
            let mut reference = std::collections::HashMap::new();
            for x in 0..=n {
                reference.insert(x, p(-1 + x, -1));
            }
            if angle < 0 {
                if (n * angle) >> 5 < -1 {
                    for x in (n * angle) >> 5..=-1 {
                        reference.insert(x, p(-1, -1 + ((x * INV_ANGLE[mode as usize] + 128) >> 8)));
                    }
                }
            } else {
                for x in n + 1..=2 * n {
                    reference.insert(x, p(-1 + x, -1));
                }
            }
            for (x, y) in everywhere() {
                let (index, factor) = (((y + 1) * angle) >> 5, ((y + 1) * angle) & 31);
                let value = if factor != 0 {
                    ((32 - factor) * reference[&(x + index + 1)] + factor * reference[&(x + index + 2)] + 16) >> 5
                } else {
                    reference[&(x + index + 1)]
                };
                set(x, y, value);
            }
            if (mode == 26 || mode == 10) && luma && n < 32 && !block.no_boundary_filter {
                for y in 0..n {
                    set(0, y, clip1(p(0, -1) + ((p(-1, y) - p(-1, -1)) >> 1)));
                }
            }
        }
        pred
    }

    /// 8.4.4.2.1, with each sample looked up by itself.
    fn plain_predict<S: Sample>(
        plane: &mut [S],
        stride: usize,
        block: &IntraBlock,
        available: Available,
        bit_depth: u32,
    ) {
        let n = 1i32 << block.log2_size;
        let run = if block.component == 0 { 4 } else { 2 };
        let mut p = Samples::new(n, bit_depth);
        for (x, y) in p.places() {
            let there = match (x, y) {
                (-1, -1) => available.corner,
                (-1, _) => available.left >> (y / run) & 1 != 0,
                _ => available.above >> (x / run) & 1 != 0,
            };
            if there {
                let (x_nb, y_nb) = (block.x as i32 + x, block.y as i32 + y);
                *p.at(x, y) = Some(i32::from(plane[y_nb as usize * stride + x_nb as usize].to_u16()));
            }
        }
        p.substitute();
        if block.component == 0 {
            p.filter(block);
        }
        for (y, row) in plain_modes(&p, block).into_iter().enumerate() {
            for (x, value) in row.into_iter().enumerate() {
                assert!(value >> bit_depth == 0, "not a sample: {value}");
                plane[(block.y + y) * stride + block.x + x] = S::from_i16(value as i16);
            }
        }
    }

    /// The angles are symmetric about each of the three main directions, and
    /// each inverse angle is 256 * 32 over the angle, rounded.
    #[test]
    fn angle_tables_have_their_symmetries() {
        for mode in 2..=34usize {
            assert_eq!(i32::from(ANGLE[mode - 2]), INTRA_PRED_ANGLE[mode]);
            assert_eq!(ANGLE[mode - 2], ANGLE[34 - mode], "mode {mode}");
        }
        for mode in 11..=25usize {
            let inverse = i32::from(INVERSE_ANGLE[mode - 11]);
            assert_eq!(inverse, INV_ANGLE[mode]);
            let exact = 8192.0 / f64::from(ANGLE[mode - 2]);
            assert_eq!(f64::from(inverse), exact.round(), "mode {mode}");
        }
    }

    /// A 4x4 block with 10, 20, 30, 40, 50 ... above it, 100 at the corner
    /// and 60, 70, 80, 90, 100 ... to the left of it.
    fn small_block(mode: u8, component: usize) -> [[u8; 4]; 4] {
        let (stride, mut plane) = (9, vec![0u8; 81]);
        plane[0] = 100;
        for i in 0..8 {
            plane[1 + i] = 10 * (i as u8 + 1);
            plane[(1 + i) * stride] = 60 + 10 * i as u8;
        }
        let block = IntraBlock {
            component,
            x: 1,
            y: 1,
            log2_size: 2,
            mode,
            strong_smoothing: false,
            no_boundary_filter: false,
        };
        predict(&mut plane, stride, &block, Available { left: 15, above: 15, corner: true }, Depth::new(8));
        std::array::from_fn(|y| std::array::from_fn(|x| plane[(y + 1) * stride + 1 + x]))
    }

    /// Worked out by hand from the clauses.
    #[test]
    fn small_blocks_by_hand() {
        // At (0, 0): (3 * 60 + 1 * 50 + 3 * 10 + 1 * 100 + 4) >> 3 = 45.
        // At (3, 0): (0 + 4 * 50 + 3 * 40 + 100 + 4) >> 3 = 53.
        // At (0, 3): (3 * 90 + 50 + 0 + 4 * 100 + 4) >> 3 = 90.
        let planar = small_block(0, 0);
        assert_eq!([planar[0][0], planar[0][3], planar[3][0]], [45, 53, 90]);

        // (10 + 20 + 30 + 40 + 60 + 70 + 80 + 90 + 4) >> 3 = 50. The edges:
        // (60 + 100 + 10 + 2) >> 2 = 43, (20 + 150 + 2) >> 2 = 43, 45, 48,
        // and (70 + 152) >> 2 = 55, 58, 60. Chroma has none.
        let dc = [[43, 43, 45, 48], [55, 50, 50, 50], [58, 50, 50, 50], [60, 50, 50, 50]];
        assert_eq!(small_block(1, 0), dc);
        assert_eq!(small_block(1, 1), [[50; 4]; 4]);

        // The first row of mode 10 is 60 + ((10 - 100) >> 1) = 15 and so on,
        // the first column of mode 26 10 + ((60 - 100) >> 1) = -10, so 0.
        assert_eq!(small_block(10, 0), [[15, 20, 25, 30], [70; 4], [80; 4], [90; 4]]);
        assert_eq!(small_block(26, 0), [[0, 20, 30, 40], [0, 20, 30, 40], [0, 20, 30, 40], [5, 20, 30, 40]]);

        // Mode 34 goes down and to the left, one sample a row, mode 2 up and
        // to the right, and mode 18 along the diagonal from the corner.
        assert_eq!(small_block(34, 0)[0], [20, 30, 40, 50]);
        assert_eq!(small_block(34, 0)[3], [50, 60, 70, 80]);
        assert_eq!(small_block(2, 0)[0], [70, 80, 90, 100]);
        assert_eq!(small_block(18, 0)[1], [60, 100, 10, 20]);
        assert_eq!(small_block(18, 0)[3], [80, 70, 60, 100]);

        // Mode 27 has angle 2: row 0 is (30 * 10 + 2 * 20 + 16) >> 5 = 11.
        assert_eq!(small_block(27, 0)[0], [11, 21, 31, 41]);
        // Mode 25 has angle -2, so `iIdx` is -1 and `iFact` 30 in row 0:
        // (2 * 100 + 30 * 10 + 16) >> 5 = 16, (2 * 10 + 30 * 20 + 16) >> 5.
        assert_eq!(small_block(25, 0)[0], [16, 19, 29, 39]);
    }

    fn check<S: Sample>(
        noise: &mut Noise,
        depth: Depth<S>,
        component: usize,
        log2_size: u32,
        mode: u8,
        kind: usize,
    ) {
        let size = 1usize << log2_size;
        let run = if component == 0 { 4 } else { 2 };
        let (x, y) = (noise.between(0, 3) as usize * 4, noise.between(0, 3) as usize * 4);
        // Every second plane ends right after the block.
        let (more_x, more_y) = (noise.between(0, 1) as usize * size, noise.between(0, 1) as usize * size);
        let (stride, height) = (x + size + more_x, y + size + more_y);
        let mut plane = match kind % 3 {
            0 => noise.samples(stride * height, false, depth),
            1 => noise.samples(stride * height, true, depth),
            // Nearly flat, for the strong filter.
            _ => {
                let scale = 1 << (depth.bits() - 8);
                let mut near = || S::from_i16((100 * scale + noise.between(0, 4 * scale - 1)) as i16);
                (0..stride * height).map(|_| near()).collect()
            }
        };
        let block = IntraBlock {
            component,
            x,
            y,
            log2_size,
            mode,
            strong_smoothing: noise.between(0, 2) != 0,
            no_boundary_filter: noise.between(0, 3) == 0,
        };
        // What there can be, and then all of it, some runs of it, or any part.
        let bits = |samples: usize| u32::MAX.checked_shr(32 - (samples / run) as u32).unwrap_or(0);
        let mut available = Available {
            left: if x == 0 { 0 } else { bits(size + more_y) },
            above: if y == 0 { 0 } else { bits(size + more_x) },
            corner: x != 0 && y != 0,
        };
        match noise.between(0, 3) {
            0 => {}
            1 => {
                available.left &= bits(size);
                available.above &= bits(noise.between(0, 2) as usize * size);
            }
            2 => {
                available.left &= noise.next();
                available.above &= noise.next();
                available.corner &= noise.between(0, 1) == 0;
            }
            _ => {
                available.left &= noise.next() & noise.next() & noise.next();
                available.above &= noise.next() & noise.next() & noise.next();
                available.corner &= noise.between(0, 3) == 0;
            }
        }
        let mut expected = plane.clone();
        plain_predict(&mut expected, stride, &block, available, depth.bits());
        predict(&mut plane, stride, &block, available, depth);
        assert!(plane == expected, "{depth:?} {block:?} {available:?} in {stride} by {height}");
    }

    #[test]
    fn predictions_match_the_plain_ones() {
        predictions_match(Depth::<u8>::new(8));
        for bits in [8, 9, 10] {
            predictions_match(Depth::<u16>::new(bits));
        }
    }

    fn predictions_match<S: Sample>(depth: Depth<S>) {
        let mut noise = Noise::new(1);
        for round in 0..24 {
            for mode in 0..=34 {
                for log2_size in 2..=5 {
                    check(&mut noise, depth, 0, log2_size, mode, round);
                    check(&mut noise, depth, 1 + round % 2, log2_size, mode, round);
                }
            }
        }
    }

    /// The strong filter is for sides that are off a straight line by less than
    /// `1 << (BitDepthY - 5)` at the middle: 8, and 32 for 10 bits. All samples
    /// are 100 but one, which only the strong filter pays no attention to, and
    /// the two ends.
    #[test]
    fn strong_smoothing_starts_below_a_limit() {
        strong_smoothing_starts_below(8, Depth::<u8>::new(8));
        strong_smoothing_starts_below(16, Depth::<u16>::new(9));
        strong_smoothing_starts_below(32, Depth::<u16>::new(10));
    }

    fn strong_smoothing_starts_below<S: Sample>(limit: i32, depth: Depth<S>) {
        let (near, off) = (limit - 1, limit);
        for (below, right) in
            [(0, 0), (near, -near), (-near, near), (off, 0), (0, off), (-off, 0), (0, -off), (off, off)]
        {
            let stride = 65;
            let sample = |value: i32| S::from_i16(value as i16);
            let mut plane = vec![sample(100); stride * stride];
            plane[10 * stride] = sample(200);
            plane[64 * stride] = sample(100 + below);
            plane[64] = sample(100 + right);
            let block = IntraBlock {
                component: 0,
                x: 1,
                y: 1,
                log2_size: 5,
                mode: PLANAR,
                strong_smoothing: true,
                no_boundary_filter: false,
            };
            let available = Available { left: 0xffff, above: 0xffff, corner: true };
            let mut expected = plane.clone();
            plain_predict(&mut expected, stride, &block, available, depth.bits());
            predict(&mut plane, stride, &block, available, depth);
            assert!(plane == expected, "{below} below and {right} to the right");
            let is_strong = plane[10 * stride + 1] < sample(110);
            assert_eq!(is_strong, below.abs().max(right.abs()) < limit, "{below} below and {right} to the right");
        }
    }

    /// A damaged stream must not get past the end of the plane.
    #[test]
    fn impossible_blocks_do_no_harm() {
        let everything = Available { left: u32::MAX, above: u32::MAX, corner: true };
        for component in [0, 1] {
            for log2_size in 2..=5 {
                for mode in [0, 1, 2, 10, 11, 18, 25, 26, 34, 35, 255] {
                    for (x, y) in [(0, 0), (0, 40), (40, 0), (40, 40), (60, 60), (64, 0), (0, 64), (500, 500), (usize::MAX, 0), (0, usize::MAX)] {
                        let block = IntraBlock {
                            component,
                            x,
                            y,
                            log2_size,
                            mode,
                            strong_smoothing: true,
                            no_boundary_filter: false,
                        };
                        predict(&mut [7u8; 64 * 64], 64, &block, everything, Depth::new(8));
                        predict(&mut [7u16; 64 * 64], 64, &block, everything, Depth::new(10));
                        predict(&mut [7u8; 64 * 64], 64, &block, Available::default(), Depth::new(8));
                    }
                }
            }
        }
    }
}
