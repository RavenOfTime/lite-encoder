//! Prediction in 32-bit arithmetic, for samples of up to 16 bits.
//!
//! It is written as 8.5.3.3 has it, with the numbers of `predSamplesLX` as they
//! are and a table for the filters. From 12 bits a sample on, no sum leaves
//! more than 14 of them after the filters any more: `shift1` stays at 4 and
//! `shift3` at 2. With 16 bits a prediction has 20 bits and a sign, and times
//! a weight, for both lists together, 29.

use super::super::sample::Sample;
use super::super::strips::{strip, strip_mut};
use super::{Source, Target, Weights, MAX_PB, MAX_SRC, SRC_ROW};
use crate::avx2::{self, Kernel};

/// `fL` (table 8-11), by the phase in quarter samples.
const LUMA: [[i32; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

/// `fC` (table 8-12), by the phase in eighths of a sample.
const CHROMA: [[i32; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// The samples that go through the same steps together.
const LANES: usize = 8;

/// One list's prediction of a block, `predSamplesLX`.
type Prediction = [[i32; MAX_PB]; MAX_PB];

/// What [`super::Scratch`] is for the other samples.
pub struct Scratch {
    /// The reference samples of the block with the filter's margin.
    src: Box<[[i32; SRC_ROW]; MAX_SRC]>,
    /// Results of the first of two filter passes.
    first: Box<[[i32; MAX_PB]; MAX_SRC]>,
    pred: Box<[Prediction; 2]>,
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            src: Box::new([[0; SRC_ROW]; MAX_SRC]),
            first: Box::new([[0; MAX_PB]; MAX_SRC]),
            pred: Box::new([[[0; MAX_PB]; MAX_PB]; 2]),
        }
    }
}

/// Predicts one plane of a block, `w` by `h` samples.
pub fn predict_plane<S: Sample, const IS_LUMA: bool>(
    sources: &[Option<Source<S>>; 2],
    weights: Option<&Weights>,
    (w, h): (usize, usize),
    scratch: &mut Scratch,
    out: Target<S>,
) {
    let Scratch { src, first, pred } = scratch;
    let bit_depth = out.depth.bits();
    for (source, pred) in sources.iter().zip(pred.iter_mut()) {
        if let Some(source) = source {
            let [fx, fy] = source.frac;
            if IS_LUMA {
                interpolate(source, (w, h), [LUMA[fx], LUMA[fy]], bit_depth, src, first, pred);
            } else {
                interpolate(source, (w, h), [CHROMA[fx], CHROMA[fy]], bit_depth, src, first, pred);
            }
        }
    }
    // The equations 8-262 to 8-264, and 8-275 to 8-277, whose offset is added
    // before the shift, which comes to the same.
    let shift1 = 14u32.saturating_sub(bit_depth).max(2);
    let (log2_wd, [(w0, o0), (w1, o1)]) = match weights {
        Some(weights) => (weights.log2_wd, weights.lists),
        None => (shift1, [(1, 0); 2]),
    };
    let [first, second] = &**pred;
    let one = |weight, offset| ([weight, 0], (1 << (log2_wd - 1)) + (offset << log2_wd), log2_wd);
    let (weights, round, shift) = match sources {
        [Some(_), Some(_)] => ([w0, w1], (o0 + o1 + 1) << log2_wd, log2_wd + 1),
        [Some(_), None] => one(w0, o0),
        _ => one(w1, o1),
    };
    let preds = if sources[0].is_some() { [first, second] } else { [second, first] };
    avx2::run(Combined { preds, weights, round, shift, w, h, out });
}

/// `predSamplesLX` (8.5.3.3.3) with the `filters` for each direction.
fn interpolate<S: Sample, const TAPS: usize>(
    source: &Source<S>,
    (w, h): (usize, usize),
    filters: [[i32; TAPS]; 2],
    bit_depth: u32,
    src: &mut [[i32; SRC_ROW]; MAX_SRC],
    first: &mut [[i32; MAX_PB]; MAX_SRC],
    out: &mut Prediction,
) {
    let before = TAPS / 2 - 1;
    let [fx, fy] = source.frac;
    let (x, src_w) = if fx != 0 { (source.x - before as i64, w + TAPS - 1) } else { (source.x, w) };
    let (y, src_h) = if fy != 0 { (source.y - before as i64, h + TAPS - 1) } else { (source.y, h) };
    let (max_x, max_y) = (source.plane.width as i64 - 1, source.plane.height as i64 - 1);
    // The columns that repeat the first sample, and the end of those that lie
    // in the picture. The rest repeats the last sample.
    let left = (-x).clamp(0, src_w as i64) as usize;
    let end = (max_x + 1 - x).clamp(left as i64, src_w as i64) as usize;
    let from = x.clamp(0, max_x) as usize;
    for (row, src) in src[..src_h].iter_mut().enumerate() {
        let line = source.plane.line((y + row as i64).clamp(0, max_y) as usize);
        src[..left].fill(i32::from(line[0].to_u16()));
        for (to, sample) in src[left..end].iter_mut().zip(&line[from..]) {
            *to = i32::from(sample.to_u16());
        }
        src[end..src_w].fill(i32::from(line[max_x as usize].to_u16()));
    }
    let two = [fx != 0, fy != 0];
    avx2::run(Filtered { src, src_h, filters, two, bit_depth, w, h, first, out });
}

/// The filters of [`interpolate`], once the samples are fetched.
struct Filtered<'a, const TAPS: usize> {
    src: &'a [[i32; SRC_ROW]; MAX_SRC],
    src_h: usize,
    filters: [[i32; TAPS]; 2],
    /// Whether to filter along the rows and down the columns.
    two: [bool; 2],
    bit_depth: u32,
    w: usize,
    h: usize,
    first: &'a mut [[i32; MAX_PB]; MAX_SRC],
    out: &'a mut Prediction,
}

impl<const TAPS: usize> Kernel for Filtered<'_, TAPS> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { src, src_h, filters: [across, down], two, bit_depth, w, h, first, out } = self;
        let shift1 = (bit_depth - 8).min(4);
        let along = |row: &[i32; SRC_ROW], out: &mut [i32; MAX_PB]| {
            for x in (0..w).step_by(LANES) {
                let sums = sum(&across, |k| strip(row, x + k));
                *strip_mut(out, x) = sums.map(|sum| sum >> shift1);
            }
        };
        match two {
            [false, false] => {
                let shift3 = 14u32.saturating_sub(bit_depth).max(2);
                for (row, out) in src.iter().zip(out).take(h) {
                    for (to, sample) in out[..w].iter_mut().zip(row) {
                        *to = sample << shift3;
                    }
                }
            }
            [true, false] => {
                for (row, out) in src.iter().zip(out).take(h) {
                    along(row, out);
                }
            }
            [false, true] => down_columns(&down, src, shift1, w, &mut out[..h]),
            [true, true] => {
                for (row, out) in src.iter().zip(first.iter_mut()).take(src_h) {
                    along(row, out);
                }
                down_columns(&down, first, 6, w, &mut out[..h]);
            }
        }
    }
}

/// Filters `w` columns down the rows of `src`; the filter of an output row
/// starts at the source row of the same number.
#[inline(always)]
fn down_columns<const TAPS: usize, const ROW: usize>(
    filter: &[i32; TAPS],
    src: &[[i32; ROW]; MAX_SRC],
    shift: u32,
    w: usize,
    out: &mut [[i32; MAX_PB]],
) {
    for (rows, out) in src.windows(TAPS).zip(out) {
        for x in (0..w).step_by(LANES) {
            let sums = sum(filter, |k| strip(&rows[k], x));
            *strip_mut(out, x) = sums.map(|sum| sum >> shift);
        }
    }
}

/// The sums of a filter's coefficients times the samples under each.
#[inline(always)]
fn sum<'a, const TAPS: usize>(
    filter: &[i32; TAPS],
    samples: impl Fn(usize) -> &'a [i32; LANES],
) -> [i32; LANES] {
    let mut sums = [0; LANES];
    for (k, coefficient) in filter.iter().enumerate() {
        for (sum, sample) in sums.iter_mut().zip(samples(k)) {
            *sum += coefficient * sample;
        }
    }
    sums
}

/// The end of [`predict_plane`]: `(sum of weight * prediction + round) >>
/// shift`, clipped. With one list the second weight is 0.
struct Combined<'a, S> {
    preds: [&'a Prediction; 2],
    weights: [i32; 2],
    round: i32,
    shift: u32,
    w: usize,
    h: usize,
    out: Target<'a, S>,
}

impl<S: Sample> Kernel for Combined<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { preds: [first, second], weights: [w0, w1], round, shift, w, h, out } = self;
        let depth = out.depth;
        for ((a, b), out) in first.iter().zip(second).zip(out.rows()).take(h) {
            let mut row = [S::default(); MAX_PB];
            let lanes = row.as_chunks_mut::<LANES>().0;
            let values = a.as_chunks::<LANES>().0.iter().zip(b.as_chunks::<LANES>().0);
            for (to, (a, b)) in lanes.iter_mut().zip(values).take(w.div_ceil(LANES)) {
                for i in 0..LANES {
                    to[i] = depth.clip_long((a[i] * w0 + b[i] * w1 + round) >> shift);
                }
            }
            out[..w].copy_from_slice(&row[..w]);
        }
    }
}
