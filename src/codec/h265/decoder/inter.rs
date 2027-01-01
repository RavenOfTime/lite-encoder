//! H.265 inter prediction samples (spec 8.5.3.3): fractional sample
//! interpolation (8.5.3.3.3), default and explicit weighted sample
//! prediction (8.5.3.3.4), and the explicit weights derived from the
//! prediction weight table (7.4.7.3).
//!
//! `shift1` is the bits a sample has beyond 8, `shift2` is 6, and `shift3` is
//! what is left of 6 after `shift1`. So the predictions of all bit depths are of
//! the same size, and only the last step, the weighting, brings them back to
//! that of the samples.
//!
//! Blocks are filtered in 16-bit arithmetic, over strips of columns whose
//! width is known when the code is compiled, so the compiler turns the
//! loops into vector instructions by itself. Where a sum could need more bits,
//! what goes into it is split in two, see [`Part`]. The spec's own per-sample
//! wording is kept in the tests, and the fast paths are checked against it.

mod long;

use std::marker::PhantomData;
use std::sync::atomic::{Ordering, compiler_fence};
use crate::avx2::{self, Kernel};
use crate::Error;
use crate::codec::h265::slice::{SliceHeader, SLICE_B};

use super::motion::{InterSlice, Mv, PredBlock, StoredMotion};
use super::picture::Picture;
use super::reference::{Near, RefPlane};
use super::sample::{Depth, Filter, Part, Sample};
use super::strips::{for_each_strip, strip, strip_mut};

/// The largest prediction block side.
const MAX_PB: usize = 64;
/// Reference rows and columns an 8-tap filter reads around a block.
const MAX_SRC: usize = MAX_PB + 7;

/// `WpOffsetHalfRangeC` without `high_precision_offsets_enabled_flag`. Offsets
/// are in units of 8-bit samples then, whatever the bit depth.
const WP_OFFSET_HALF_RANGE_C: i32 = 128;

/// Explicit weighted prediction tables of one slice (spec 7.4.7.3).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PredWeights {
    pub luma_log2_denom: u32,
    /// `ChromaLog2WeightDenom`.
    pub chroma_log2_denom: u32,
    /// `(LumaWeightLX, luma_offset_lX)` per list and reference index.
    pub luma: [Vec<(i32, i32)>; 2],
    /// `(ChromaWeightLX, ChromaOffsetLX)` per list, reference index, and
    /// Cb then Cr.
    pub chroma: [Vec<[(i32, i32); 2]>; 2],
    /// `high_precision_offsets_enabled_flag`: offsets are in units of samples.
    pub high_precision: bool,
}

/// `ChromaOffsetLX` from a chroma weight and the coded
/// `delta_chroma_offset_lX` (spec equation 7-56). `half` is
/// `WpOffsetHalfRangeC`.
pub fn chroma_offset(weight: i32, log2_denom: u32, delta_offset: i32, half: i32) -> i32 {
    (half - ((half * weight) >> log2_denom) + delta_offset).clamp(-half, half - 1)
}

impl PredWeights {
    /// Derive the weights and offsets of a slice that codes
    /// `pred_weight_table()`. `precise_chroma` is `BitDepthC` where there is
    /// `high_precision_offsets_enabled_flag`.
    pub fn from_header(sh: &SliceHeader, precise_chroma: Option<u32>) -> Result<PredWeights, Error> {
        let half = precise_chroma.map_or(WP_OFFSET_HALF_RANGE_C, |bits| 1 << (bits - 1));
        let luma_log2_denom = u32::from(sh.luma_log2_weight_denom);
        let chroma_denom =
            i32::from(sh.luma_log2_weight_denom) + i32::from(sh.delta_chroma_log2_weight_denom);
        if !(0..=7).contains(&chroma_denom) {
            return Err(Error::Decode(format!(
                "H.265 ChromaLog2WeightDenom {chroma_denom} is outside 0..=7"
            )));
        }
        let chroma_log2_denom = chroma_denom as u32;
        let mut weights = PredWeights {
            luma_log2_denom,
            chroma_log2_denom,
            high_precision: precise_chroma.is_some(),
            ..PredWeights::default()
        };
        let lists = if sh.slice_type == SLICE_B { 2 } else { 1 };
        for list in 0..lists {
            let (active, luma_flags, chroma_flags, luma_deltas, luma_offsets, chroma_deltas, chroma_offsets) =
                if list == 0 {
                    (
                        usize::from(sh.num_ref_idx_l0_active_minus1) + 1,
                        &sh.luma_weight_l0_flag,
                        &sh.chroma_weight_l0_flag,
                        &sh.delta_luma_weight_l0,
                        &sh.luma_offset_l0,
                        &sh.delta_chroma_weight_l0,
                        &sh.chroma_offset_l0,
                    )
                } else {
                    (
                        usize::from(sh.num_ref_idx_l1_active_minus1) + 1,
                        &sh.luma_weight_l1_flag,
                        &sh.chroma_weight_l1_flag,
                        &sh.delta_luma_weight_l1,
                        &sh.luma_offset_l1,
                        &sh.delta_chroma_weight_l1,
                        &sh.chroma_offset_l1,
                    )
                };
            for i in 0..active {
                let luma = if luma_flags.get(i).copied().unwrap_or(0) != 0 {
                    (
                        (1 << luma_log2_denom) + i32::from(luma_deltas.get(i).copied().unwrap_or(0)),
                        luma_offsets.get(i).copied().unwrap_or(0),
                    )
                } else {
                    (1 << luma_log2_denom, 0)
                };
                weights.luma[list].push(luma);
                let mut chroma = [(1 << chroma_log2_denom, 0); 2];
                if chroma_flags.get(i).copied().unwrap_or(0) != 0 {
                    let deltas = chroma_deltas.get(i).copied().unwrap_or([0, 0]);
                    let offsets = chroma_offsets.get(i).copied().unwrap_or([0, 0]);
                    for j in 0..2 {
                        let weight = (1 << chroma_log2_denom) + i32::from(deltas[j]);
                        chroma[j] = (weight, chroma_offset(weight, chroma_log2_denom, offsets[j], half));
                    }
                }
                weights.chroma[list].push(chroma);
            }
        }
        Ok(weights)
    }

    /// The weights of plane `c_idx`, of samples with `bit_depth`, for a block
    /// with these reference indices. An index without an entry gets the default
    /// weight.
    fn of_block(&self, c_idx: usize, ref_idx: [i8; 2], bit_depth: u32) -> Weights {
        let denom = if c_idx == 0 { self.luma_log2_denom } else { self.chroma_log2_denom };
        let pick = |list: usize| {
            let index = ref_idx[list].max(0) as usize;
            let entry = if c_idx == 0 {
                self.luma[list].get(index).copied()
            } else {
                self.chroma[list].get(index).map(|pair| pair[c_idx - 1])
            };
            let (weight, offset) = entry.unwrap_or((1 << denom, 0));
            (weight, if self.high_precision { offset } else { offset << (bit_depth - 8) })
        };
        Weights {
            log2_wd: denom + 14u32.saturating_sub(bit_depth).max(2),
            lists: [pick(0), pick(1)],
        }
    }
}

/// Where one list's prediction of a block comes from: the reference plane,
/// the integer position of the block's top-left sample in it, and the
/// fractional phase, in quarter samples for luma and eighths for chroma.
#[derive(Clone, Copy)]
struct Source<'a, S> {
    plane: RefPlane<'a, S>,
    x: i64,
    y: i64,
    frac: [usize; 2],
}

/// The explicit weights of one block in one plane: `log2WD` and `(w, o)`
/// per list (spec 8.5.3.3.4.3). The offsets are in units of samples.
#[derive(Clone, Copy)]
struct Weights {
    log2_wd: u32,
    lists: [(i32, i32); 2],
}

/// Samples per row of the margin buffer: the widest block and its margin,
/// in whole groups of 8.
const SRC_ROW: usize = MAX_PB + 8;

/// Predictions are kept this much below the spec's `predSamplesLX`. The
/// spec's values can be anything from -16880 to 33247 (a block filtered
/// both ways, with every sample at its worst, and 10 bits), one bit too many for
/// `i16`; moved down they lie in -25072..=25055.
const BIAS: i32 = 8192;

/// One list's prediction of a block, `predSamplesLX - BIAS`.
type Prediction = [[i16; MAX_PB]; MAX_PB];

/// Working memory for the prediction of one block. It lives as long as the
/// picture and is never cleared: each block writes the part it reads.
pub struct Scratch {
    /// The reference samples of the block with the filter's margin, split at
    /// `shift1`. For 8 bits only the high part is used.
    src: Parts<SRC_ROW>,
    /// Results of the first of two filter passes: see [`first_pass`].
    first: Parts<MAX_PB>,
    pred: Box<[Prediction; 2]>,
    /// The same for samples that need 32-bit arithmetic, once there are any.
    long: Option<Box<long::Scratch>>,
}

/// Numbers in two parts, for a filter to go over each: see [`Part`].
struct Parts<const ROW: usize> {
    high: Box<[[i16; ROW]; MAX_SRC]>,
    low: Box<[[i16; ROW]; MAX_SRC]>,
}

impl<const ROW: usize> Parts<ROW> {
    fn new() -> Self {
        Parts { high: Box::new([[0; ROW]; MAX_SRC]), low: Box::new([[0; ROW]; MAX_SRC]) }
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            src: Parts::new(),
            first: Parts::new(),
            pred: Box::new([[[0; MAX_PB]; MAX_PB]; 2]),
            long: None,
        }
    }
}

/// Copy the `w` by `h` reference samples whose top-left is `(x0, y0)` into
/// `src`, split at `shift1`. A position outside the plane takes the nearest
/// sample inside it, so a vector may point anywhere. The rows are filled in
/// groups of 8 samples, so up to 7 more than `w` may be written.
fn fetch<S: Sample>(
    plane: &RefPlane<S>,
    (x0, y0): (i64, i64),
    w: usize,
    h: usize,
    shift1: u32,
    src: &mut Parts<SRC_ROW>,
) {
    let whole = w.next_multiple_of(8);
    let (max_x, max_y) = (plane.width as i64 - 1, plane.height as i64 - 1);
    let inside = x0 >= 0
        && y0 >= 0
        && x0 + whole as i64 - 1 <= max_x
        && y0 + h as i64 - 1 <= max_y;
    let src = Rows { high: &mut src.high[..h], low: &mut src.low[..h] };
    if inside {
        let (x, y) = (x0 as usize, y0 as usize);
        if let Some(samples) = plane.piece(x, y, h) {
            return fetch_piece(samples, plane.width, whole, shift1, src);
        }
        let (mut y, mut rest) = (y, src);
        while !rest.high.is_empty() {
            let (lines, count) = plane.lines_from(y);
            let count = count.min(rest.high.len());
            let (now, later) = rest.split_at(count);
            fetch_piece(&lines[x..], plane.width, whole, shift1, now);
            (y, rest) = (y + count, later);
        }
        return;
    }
    // The columns that repeat the first sample, and the end of those that
    // lie in the picture. The rest repeats the last sample.
    let left = (-x0).clamp(0, w as i64) as usize;
    let end = (max_x + 1 - x0).clamp(left as i64, w as i64) as usize;
    let x = x0.clamp(0, max_x) as usize;
    let mut out = [S::default(); SRC_ROW];
    for (row, (high, low)) in src.high.iter_mut().zip(src.low).enumerate() {
        let y = (y0 + row as i64).clamp(0, max_y) as usize;
        let line = plane.line(y);
        out[..left].fill(line[0]);
        out[left..end].copy_from_slice(&line[x..x + end - left]);
        out[end..w].fill(line[max_x as usize]);
        for x in (0..whole).step_by(8) {
            S::split::<8>(strip(&out, x), shift1, strip_mut(high, x), strip_mut(low, x));
        }
    }
}

/// Some rows of [`Parts`].
struct Rows<'a> {
    high: &'a mut [[i16; SRC_ROW]],
    low: &'a mut [[i16; SRC_ROW]],
}

impl<'a> Rows<'a> {
    /// The first `count` rows, and those after them.
    fn split_at(self, count: usize) -> (Rows<'a>, Rows<'a>) {
        let (high, later_high) = self.high.split_at_mut(count);
        let (low, later_low) = self.low.split_at_mut(count);
        (Rows { high, low }, Rows { high: later_high, low: later_low })
    }
}

/// Copy `whole` samples of each row, a multiple of 8, for a part of a block
/// that lies in one piece in the picture.
fn fetch_piece<S: Sample>(from: &[S], stride: usize, whole: usize, shift1: u32, src: Rows) {
    avx2::run(Piece { from, stride, whole, shift1, src });
}

/// The arguments of [`fetch_piece`].
struct Piece<'a, S> {
    from: &'a [S],
    stride: usize,
    whole: usize,
    shift1: u32,
    src: Rows<'a>,
}

impl<S: Sample> Kernel for Piece<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { from, stride, whole, shift1, src } = self;
        // The widths of square blocks, with and without a filter's margin.
        match whole {
            8 => fetch_rows::<S, 8>(from, stride, shift1, src),
            16 => fetch_rows::<S, 16>(from, stride, shift1, src),
            24 => fetch_rows::<S, 24>(from, stride, shift1, src),
            32 => fetch_rows::<S, 32>(from, stride, shift1, src),
            40 => fetch_rows::<S, 40>(from, stride, shift1, src),
            64 => fetch_rows::<S, 64>(from, stride, shift1, src),
            72 => fetch_rows::<S, 72>(from, stride, shift1, src),
            _ => {
                for (row, (high, low)) in src.high.iter_mut().zip(src.low).enumerate() {
                    let line = &from[row * stride..][..whole];
                    for x in (0..whole).step_by(8) {
                        S::split::<8>(strip(line, x), shift1, strip_mut(high, x), strip_mut(low, x));
                    }
                }
            }
        }
    }
}

/// Copy `W` samples of each row.
#[inline(always)]
fn fetch_rows<S: Sample, const W: usize>(from: &[S], stride: usize, shift1: u32, src: Rows) {
    for (row, (high, low)) in src.high.iter_mut().zip(src.low).enumerate() {
        S::split::<W>(strip(from, row * stride), shift1, strip_mut(high, 0), strip_mut(low, 0));
    }
}

/// The filter of an integer position, so that it is not a case of its own.
#[derive(Clone, Copy)]
struct Whole;

impl Filter for Whole {
    const TAPS: usize = 1;

    #[inline(always)]
    fn sum<const W: usize>(self, samples: [&[i16; W]; 8]) -> [i16; W] {
        let mut sums = *samples[0];
        for sum in &mut sums {
            *sum <<= 6;
        }
        sums
    }
}

// The filters below are for samples of 8 bits. Their negative coefficients add
// up to at least -24 and their positive ones to at most 88, so no sum of any of
// their terms leaves -6120..=22440 and `i16` holds it.

/// The luma filter `fL` of quarter-sample phase 1, 2 or 3 (spec table
/// 8-11), with like coefficients gathered to save multiplications.
#[derive(Clone, Copy)]
struct Luma<const PHASE: usize>;

impl<const PHASE: usize> Filter for Luma<PHASE> {
    const TAPS: usize = 8;

    #[inline(always)]
    fn sum<const W: usize>(self, samples: [&[i16; W]; 8]) -> [i16; W] {
        let mut sums = [0; W];
        for (i, sum) in sums.iter_mut().enumerate() {
            let s = |k: usize| samples[k][i];
            *sum = match PHASE {
                1 => 58 * s(3) + 17 * s(4) - 5 * (2 * s(2) + s(5)) + 4 * s(1) + s(6) - s(0),
                2 => 40 * (s(3) + s(4)) - 11 * (s(2) + s(5)) + 4 * (s(1) + s(6)) - (s(0) + s(7)),
                _ => 58 * s(4) + 17 * s(3) - 5 * (2 * s(5) + s(2)) + 4 * s(6) + s(1) - s(7),
            };
        }
        sums
    }
}

/// The chroma filter `fC` of eighth-sample phase 1 to 7 (spec table 8-12),
/// likewise. Phases 5 to 7 are 3 to 1 with the samples in reverse.
#[derive(Clone, Copy)]
struct Chroma<const PHASE: usize>;

impl<const PHASE: usize> Filter for Chroma<PHASE> {
    const TAPS: usize = 4;

    #[inline(always)]
    fn sum<const W: usize>(self, samples: [&[i16; W]; 8]) -> [i16; W] {
        let mut sums = [0; W];
        for (i, sum) in sums.iter_mut().enumerate() {
            let s = |k: usize| samples[if PHASE > 4 { 3 - k } else { k }][i];
            *sum = match PHASE {
                1 | 7 => 58 * s(1) + 10 * s(2) - 2 * (s(0) + s(3)),
                2 | 6 => 54 * s(1) + 16 * s(2) - 2 * (2 * s(0) + s(3)),
                3 | 5 => 46 * s(1) + 28 * s(2) - 2 * (3 * s(0) + 2 * s(3)),
                _ => 36 * (s(1) + s(2)) - 4 * (s(0) + s(3)),
            };
        }
        sums
    }
}

/// Ends each turn of a loop over rows. It is no instruction, only a point
/// that the compiler moves no reads and writes across. Without it the
/// compiler may choose to work on one column of 8 rows at a time, which
/// takes many times longer, as those samples are not together in memory.
#[inline(always)]
fn row_done() {
    compiler_fence(Ordering::SeqCst);
}

/// The samples under each coefficient for `W` places in a row: the row from
/// `x` on, then from one sample further on, and so on.
#[inline(always)]
fn along<F: Filter, const W: usize>(row: &[i16; SRC_ROW], x: usize) -> [&[i16; W]; 8] {
    let row = &row[x..x + W + F::TAPS - 1];
    std::array::from_fn(|k| strip(row, k.min(F::TAPS - 1)))
}

/// The samples under each coefficient for `W` places in a row, when the
/// filter runs down the columns: one row for each coefficient.
#[inline(always)]
fn down<F: Filter, const W: usize, const ROW: usize>(
    rows: &[[i16; ROW]],
    x: usize,
) -> [&[i16; W]; 8] {
    std::array::from_fn(|k| strip(&rows[k.min(F::TAPS - 1)], x))
}

/// The results of [`along_rows`] and [`down_columns`] for one row.
#[inline(always)]
fn put_sums<const W: usize>(mut sums: [i16; W], x: usize, out: &mut [i16; MAX_PB]) {
    for sum in &mut sums {
        *sum -= BIAS as i16;
    }
    *strip_mut(out, x) = sums;
    row_done();
}

/// Filter `W` columns along the first rows of `src`, one output row for each
/// row of `out`. `x` is the first output column, whose filter starts at source
/// column `x`.
#[inline(always)]
fn along_rows<S: Sample, F: Filter, const W: usize>(
    filter: F,
    src: &Parts<SRC_ROW>,
    x: usize,
    shift1: u32,
    out: &mut [[i16; MAX_PB]],
) {
    for ((high, low), out) in src.high.iter().zip(src.low.iter()).zip(out) {
        let part = |part| along::<F, W>(if part == Part::High { high } else { low }, x);
        put_sums(S::filtered::<F, W>(filter, part, shift1), x, out);
    }
}

/// Filter `W` columns down the rows of `src`; the filter of an output row
/// starts at the source row of the same number.
#[inline(always)]
fn down_columns<S: Sample, F: Filter, const W: usize>(
    filter: F,
    src: &Parts<SRC_ROW>,
    x: usize,
    shift1: u32,
    out: &mut [[i16; MAX_PB]],
) {
    let rows = src.high.windows(F::TAPS).zip(src.low.windows(F::TAPS));
    for ((high, low), out) in rows.zip(out) {
        let part = |part| down::<F, W, SRC_ROW>(if part == Part::High { high } else { low }, x);
        put_sums(S::filtered::<F, W>(filter, part, shift1), x, out);
    }
}

/// The first of two passes over `W` columns and `rows` rows: filter along the
/// rows of `src`, not rounded to samples, for [`second_pass`] to filter down
/// the columns, `(sum of coefficient * row) >> 6`.
///
/// That second sum needs more than 16 bits, so each result `t` of the first
/// pass is kept in two parts, `64 * high + low`, and the second filter runs
/// over each: `sum(c * t) >> 6` is exactly
/// `sum(c * high) + (sum(c * low) >> 6)`. Taking the bias from `t` first
/// takes it from the end result too, since the coefficients add up to 64.
/// `high` then lies in -224..=223 and `low` in 0..=63, and since the
/// coefficients' sizes add up to at most 112, no partial sum leaves
/// -25088..=25088.
#[inline(always)]
fn first_pass<S: Sample, F: Filter, const W: usize>(
    filter: F,
    src: &Parts<SRC_ROW>,
    x: usize,
    shift1: u32,
    (rows, first): (usize, &mut Parts<MAX_PB>),
) {
    let Parts { high, low } = first;
    let src = src.high.iter().zip(src.low.iter()).take(rows);
    for (((src_high, src_low), high), low) in src.zip(high.iter_mut()).zip(low.iter_mut()) {
        let part = |part| along::<F, W>(if part == Part::High { src_high } else { src_low }, x);
        let sums = S::filtered::<F, W>(filter, part, shift1);
        let (mut highs, mut lows) = ([0; W], [0; W]);
        for (i, sum) in sums.iter().enumerate() {
            let t = sum - BIAS as i16;
            highs[i] = t >> 6;
            lows[i] = t & 63;
        }
        *strip_mut(high, x) = highs;
        *strip_mut(low, x) = lows;
        row_done();
    }
}

/// The second pass, down the columns of what [`first_pass`] left. It is the
/// same for all samples.
#[inline(always)]
fn second_pass<F: Filter, const W: usize>(
    filter: F,
    first: &Parts<MAX_PB>,
    x: usize,
    out: &mut [[i16; MAX_PB]],
) {
    let rows = first.high.windows(F::TAPS).zip(first.low.windows(F::TAPS));
    for ((high, low), out) in rows.zip(out) {
        let part = |part| down::<F, W, MAX_PB>(if part == Part::High { high } else { low }, x);
        *strip_mut(out, x) = u16::filtered::<F, W>(filter, part, 6);
        row_done();
    }
}

/// `predSamplesLX - BIAS` of a `w` by `h` block (spec 8.5.3.3.3), into the
/// top-left of `out`. Filters work on whole groups of 8 columns, so up to 7
/// columns more than `w` are written.
fn interpolate<S: Sample, const LUMA: bool>(
    source: &Source<S>,
    (w, h): (usize, usize),
    depth: Depth<S>,
    src: &mut Parts<SRC_ROW>,
    first: &mut Parts<MAX_PB>,
    out: &mut Prediction,
) {
    let taps = if LUMA { 8 } else { 4 };
    let before = (taps / 2 - 1) as i64;
    let [fx, fy] = source.frac;
    let (x, src_w) = if fx != 0 { (source.x - before, w + taps - 1) } else { (source.x, w) };
    let (y, src_h) = if fy != 0 { (source.y - before, h + taps - 1) } else { (source.y, h) };
    let shift1 = depth.bits() - 8;
    fetch(&source.plane, (x, y), src_w, src_h, shift1, src);
    let out = &mut out[..h];
    avx2::run(Filtered::<S, LUMA> { src, src_h, frac: [fx, fy], w, shift1, first, out, of: PhantomData });
}

/// The filters of [`interpolate`], once the samples are fetched.
struct Filtered<'a, S, const LUMA: bool> {
    src: &'a Parts<SRC_ROW>,
    src_h: usize,
    frac: [usize; 2],
    w: usize,
    shift1: u32,
    first: &'a mut Parts<MAX_PB>,
    out: &'a mut [[i16; MAX_PB]],
    of: PhantomData<S>,
}

impl<S: Sample, const LUMA: bool> Kernel for Filtered<'_, S, LUMA> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { src, src_h, frac: [fx, fy], w, shift1, first, out, .. } = self;
        // Groups of 8 columns, 16 at a time where the width allows.
        let whole = w.next_multiple_of(8);
        // `$pass` with the filter of phase `$phase` as a type of its own.
        macro_rules! pass {
            (@$type:expr, |$filter:ident, $x:ident, $width:ident| $pass:expr) => {{
                let $filter = $type;
                for_each_strip!(whole, |$x, $width| $pass)
            }};
            ($phase:expr, |$filter:ident, $x:ident, $width:ident| $pass:expr) => {
                match (LUMA, $phase) {
                    (_, 0) => pass!(@Whole, |$filter, $x, $width| $pass),
                    (true, 1) => pass!(@Luma::<1>, |$filter, $x, $width| $pass),
                    (true, 2) => pass!(@Luma::<2>, |$filter, $x, $width| $pass),
                    (true, _) => pass!(@Luma::<3>, |$filter, $x, $width| $pass),
                    (false, 1) => pass!(@Chroma::<1>, |$filter, $x, $width| $pass),
                    (false, 2) => pass!(@Chroma::<2>, |$filter, $x, $width| $pass),
                    (false, 3) => pass!(@Chroma::<3>, |$filter, $x, $width| $pass),
                    (false, 4) => pass!(@Chroma::<4>, |$filter, $x, $width| $pass),
                    (false, 5) => pass!(@Chroma::<5>, |$filter, $x, $width| $pass),
                    (false, 6) => pass!(@Chroma::<6>, |$filter, $x, $width| $pass),
                    (false, _) => pass!(@Chroma::<7>, |$filter, $x, $width| $pass),
                }
            };
        }
        if fy == 0 {
            pass!(fx, |filter, x, W| along_rows::<S, _, W>(filter, src, x, shift1, out));
        } else if fx == 0 {
            pass!(fy, |filter, x, W| down_columns::<S, _, W>(filter, src, x, shift1, out));
        } else {
            pass!(fx, |filter, x, W| first_pass::<S, _, W>(filter, src, x, shift1, (src_h, first)));
            pass!(fy, |filter, x, W| second_pass::<_, W>(filter, first, x, out));
        }
    }
}

/// Copy a block at an integer position. Only for one list and no weights,
/// where the prediction is the reference sample itself.
fn copy_block<S: Sample>(source: &Source<S>, w: usize, h: usize, out: &mut [S], out_stride: usize) {
    let plane = &source.plane;
    let (max_x, max_y) = (plane.width as i64 - 1, plane.height as i64 - 1);
    let out = out.chunks_mut(out_stride).take(h);
    if source.is_whole(w, h) {
        let (x, y) = (source.x as usize, source.y as usize);
        match plane.piece(x, y, h) {
            Some(samples) => {
                for (out, line) in out.zip(samples.chunks(plane.width)) {
                    out[..w].copy_from_slice(&line[..w]);
                }
            }
            None => {
                for (out, line) in out.zip(plane.rows(x, y)) {
                    out[..w].copy_from_slice(&line[..w]);
                }
            }
        }
        return;
    }
    for (row, out) in out.enumerate() {
        let line = plane.line((source.y + row as i64).clamp(0, max_y) as usize);
        for (col, out) in out[..w].iter_mut().enumerate() {
            *out = line[(source.x + col as i64).clamp(0, max_x) as usize];
        }
    }
}

/// Average two blocks at integer positions inside their planes: what
/// default bi-prediction comes to there, `(64a + 64b + 64) >> 7` for 8 bits.
fn average_blocks<S: Sample>(
    [a, b]: [&Source<S>; 2],
    w: usize,
    h: usize,
    out: &mut [S],
    out_stride: usize,
) {
    let out = out.chunks_mut(out_stride).take(h);
    let [piece_a, piece_b] = [a, b].map(|s| s.plane.piece(s.x as usize, s.y as usize, h));
    if let (Some(piece_a), Some(piece_b)) = (piece_a, piece_b) {
        let lines = piece_a.chunks(a.plane.width).zip(piece_b.chunks(b.plane.width));
        return average_rows(lines, w, out);
    }
    let [a, b] = [a, b].map(|s| s.plane.rows(s.x as usize, s.y as usize));
    average_rows(a.zip(b), w, out);
}

/// The rows of `out` decide how many there are: `lines` may have no end.
#[inline(always)]
fn average_rows<'a, 'b, S: Sample>(
    lines: impl Iterator<Item = (&'a [S], &'a [S])>,
    w: usize,
    out: impl Iterator<Item = &'b mut [S]>,
) {
    for (out, (a, b)) in out.zip(lines) {
        let (a, b) = (&a[..w], &b[..w]);
        for_each_strip!(w, |x, W| {
            let (a, b): ([S; W], [S; W]) = (*strip(a, x), *strip(b, x));
            let out: &mut [S; W] = strip_mut(out, x);
            for i in 0..W {
                let (a, b) = (a[i].to_u16(), b[i].to_u16());
                // The other way needs no more bits than the samples have.
                let mean = if S::LONG { (a | b) - ((a ^ b) >> 1) } else { (a + b + 1) >> 1 };
                out[i] = S::from_u16(mean);
            }
        });
    }
}

/// Where the samples of a block go: from its first one on, the length of a row
/// of the plane, and what the samples are like.
struct Target<'a, S> {
    samples: &'a mut [S],
    stride: usize,
    depth: Depth<S>,
}

impl<'a, S: Sample> Target<'a, S> {
    fn rows(self) -> impl Iterator<Item = &'a mut [S]> {
        self.samples.chunks_mut(self.stride)
    }
}

/// Default weighting of one list (spec 8.5.3.3.4.2): `(pred + 32) >> 6` for 8
/// bits, clipped. The sum saturates, which only happens far above the largest
/// sample.
#[inline(always)]
fn put_one<S: Sample>(pred: &Prediction, w: usize, h: usize, out: Target<S>) {
    let depth = out.depth;
    let shift1 = 14 - depth.bits();
    let round = BIAS as i16 + (1 << (shift1 - 1));
    for (pred, out) in pred.iter().zip(out.rows()).take(h) {
        for_each_strip!(w, |x, W| {
            let pred: [i16; W] = *strip(pred, x);
            let out: &mut [S; W] = strip_mut(out, x);
            for i in 0..W {
                out[i] = depth.clip(pred[i].saturating_add(round) >> shift1);
            }
        });
    }
}

/// Default weighting of two lists: `(pred0 + pred1 + 64) >> 7` for 8 bits,
/// clipped. Both sums saturate, the first at either end; either way the result
/// is already past 0 or at the largest sample by then.
#[inline(always)]
fn put_two<S: Sample>(preds: &[Prediction; 2], w: usize, h: usize, out: Target<S>) {
    let depth = out.depth;
    let shift2 = 15 - depth.bits();
    let round = 2 * BIAS as i16 + (1 << (shift2 - 1));
    let [first, second] = preds;
    for ((a, b), out) in first.iter().zip(second).zip(out.rows()).take(h) {
        for_each_strip!(w, |x, W| {
            let (a, b): ([i16; W], [i16; W]) = (*strip(a, x), *strip(b, x));
            let out: &mut [S; W] = strip_mut(out, x);
            for i in 0..W {
                let sum = a[i].saturating_add(b[i]).saturating_add(round);
                out[i] = depth.clip(sum >> shift2);
            }
        });
    }
}

/// Explicit weighting of one list (spec 8.5.3.3.4.3). The offset is added
/// before the shift, which comes to the same.
#[inline(always)]
fn put_one_weighted<S: Sample>(
    pred: &Prediction,
    log2_wd: u32,
    (weight, offset): (i32, i32),
    w: usize,
    h: usize,
    out: Target<S>,
) {
    let max = i32::from(out.depth.max());
    let round = if log2_wd >= 1 { 1 << (log2_wd - 1) } else { 0 };
    let round = round + (offset << log2_wd) + BIAS * weight;
    let weight = narrow(weight);
    for (pred, out) in pred.iter().zip(out.rows()).take(h) {
        for_each_strip!(w, |x, W| {
            let pred: [i16; W] = *strip(pred, x);
            let out: &mut [S; W] = strip_mut(out, x);
            for i in 0..W {
                let value = (i32::from(pred[i]) * i32::from(weight) + round) >> log2_wd;
                out[i] = S::from_i16(value.clamp(0, max) as i16);
            }
        });
    }
}

/// Explicit weighting of two lists (spec 8.5.3.3.4.3).
#[inline(always)]
fn put_two_weighted<S: Sample>(
    preds: &[Prediction; 2],
    weights: &Weights,
    w: usize,
    h: usize,
    out: Target<S>,
) {
    let max = i32::from(out.depth.max());
    let [first, second] = preds;
    let [(w0, o0), (w1, o1)] = weights.lists;
    let shift = weights.log2_wd + 1;
    let round = ((o0 + o1 + 1) << weights.log2_wd) + BIAS * (w0 + w1);
    let (w0, w1) = (narrow(w0), narrow(w1));
    for ((a, b), out) in first.iter().zip(second).zip(out.rows()).take(h) {
        for_each_strip!(w, |x, W| {
            let (a, b): ([i16; W], [i16; W]) = (*strip(a, x), *strip(b, x));
            let out: &mut [S; W] = strip_mut(out, x);
            for i in 0..W {
                let sum = i32::from(a[i]) * i32::from(w0) + i32::from(b[i]) * i32::from(w1);
                out[i] = S::from_i16(((sum + round) >> shift).clamp(0, max) as i16);
            }
        });
    }
}

/// A weight in 16 bits, for which there are faster multiplications. It is at
/// most 1 << 7 with an 8-bit difference (spec 7.4.7.3), so it fits.
fn narrow(weight: i32) -> i16 {
    weight.clamp(-128, 255) as i16
}

/// Predict one plane of a block, `w` by `h` samples, into the top-left of
/// `out`: interpolate from each list in use, then combine with the default
/// weights (spec 8.5.3.3.4.2) or the explicit ones (8.5.3.3.4.3).
fn predict_plane<S: Sample, const LUMA: bool>(
    sources: &[Option<Source<S>>; 2],
    weights: Option<&Weights>,
    (w, h): (usize, usize),
    scratch: &mut Scratch,
    out: Target<S>,
) {
    if weights.is_none() {
        match sources {
            [Some(source), None] | [None, Some(source)] if source.frac == [0, 0] => {
                return copy_block(source, w, h, out.samples, out.stride);
            }
            [Some(a), Some(b)] if a.is_whole(w, h) && b.is_whole(w, h) => {
                return average_blocks([a, b], w, h, out.samples, out.stride);
            }
            _ => {}
        }
    }
    if S::LONG {
        let scratch = scratch.long.get_or_insert_default();
        return long::predict_plane::<S, LUMA>(sources, weights, (w, h), scratch, out);
    }
    let Scratch { src, first, pred, .. } = scratch;
    for (source, pred) in sources.iter().zip(pred.iter_mut()) {
        if let Some(source) = source {
            interpolate::<S, LUMA>(source, (w, h), out.depth, src, first, pred);
        }
    }
    // One function for each way: in one for all of them, the compiler gives up
    // on vector instructions for some.
    let (both, size) = (sources.iter().all(Option::is_some), (w, h));
    let list = usize::from(sources[0].is_none());
    match (both, weights) {
        (false, None) => avx2::run(Combined::<S, ONE> { pred, list, weights: &EVEN, size, out }),
        (true, None) => avx2::run(Combined::<S, TWO> { pred, list, weights: &EVEN, size, out }),
        (false, Some(weights)) => {
            avx2::run(Combined::<S, ONE_WEIGHTED> { pred, list, weights, size, out });
        }
        (true, Some(weights)) => {
            avx2::run(Combined::<S, TWO_WEIGHTED> { pred, list, weights, size, out });
        }
    }
}

/// The ways of [`Combined`].
const ONE: u8 = 0;
const TWO: u8 = 1;
const ONE_WEIGHTED: u8 = 2;
const TWO_WEIGHTED: u8 = 3;

/// For the ways that have no weights and don't read them.
const EVEN: Weights = Weights { log2_wd: 0, lists: [(1, 0); 2] };

/// The end of [`predict_plane`]: makes samples of what the lists in use gave.
struct Combined<'a, S, const WAY: u8> {
    pred: &'a [Prediction; 2],
    /// The list in use, if it is only one.
    list: usize,
    weights: &'a Weights,
    size: (usize, usize),
    out: Target<'a, S>,
}

impl<S: Sample, const WAY: u8> Kernel for Combined<'_, S, WAY> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { pred, list, weights, size: (w, h), out } = self;
        match WAY {
            ONE => put_one(&pred[list], w, h, out),
            TWO => put_two(pred, w, h, out),
            ONE_WEIGHTED => {
                put_one_weighted(&pred[list], weights.log2_wd, weights.lists[list], w, h, out);
            }
            _ => put_two_weighted(pred, weights, w, h, out),
        }
    }
}

impl<S: Sample> Source<'_, S> {
    /// Whether the `w` by `h` block lies at an integer position with every
    /// sample inside the plane.
    fn is_whole(&self, w: usize, h: usize) -> bool {
        self.frac == [0, 0]
            && self.x >= 0
            && self.y >= 0
            && self.x + w as i64 <= self.plane.width as i64
            && self.y + h as i64 <= self.plane.height as i64
    }
}

/// The source of plane `c_idx` of a block at luma `(x0, y0)` with vector
/// `mv`. A luma vector is in quarter samples (spec 8.5.3.3.3.1); the same
/// numbers are eighths of a sample where chroma has half the size
/// (8.5.3.3.3.2). Where it has all of it they are quarters, or twice as many
/// eighths, which are what the chroma filters go by.
fn source<'a, S: Sample>(
    reference: Near<'a, S>,
    c_idx: usize,
    x0: usize,
    y0: usize,
    mv: Mv,
) -> Source<'a, S> {
    let (across, down) = reference.chroma().shifts::<S>(c_idx);
    let frac = |v: i16, halved: u32| {
        let frac = (v & ((4 << halved) - 1)) as usize;
        if c_idx > 0 && halved == 0 { 2 * frac } else { frac }
    };
    Source {
        plane: reference.plane(c_idx),
        x: (x0 >> across) as i64 + i64::from(mv[0] >> (2 + across)),
        y: (y0 >> down) as i64 + i64::from(mv[1] >> (2 + down)),
        frac: [frac(mv[0], across), frac(mv[1], down)],
    }
}

/// Predict the samples of one inter prediction block and write them into
/// the picture (spec 8.5.3.3).
pub fn predict_block<S: Sample>(
    pic: &mut Picture<S>,
    inter: &InterSlice<S>,
    scratch: &mut Scratch,
    pb: &PredBlock,
    stored: &StoredMotion,
) {
    let motion = &stored.motion;
    let mut refs: [Option<Near<S>>; 2] = [None, None];
    for (list, slot) in refs.iter_mut().enumerate() {
        if motion.uses(list) {
            let index = usize::try_from(motion.ref_idx[list]).ok();
            let Some(entry) = index.and_then(|index| inter.lists[list].get(index)) else {
                return;
            };
            // The first line that is read, or one of the first.
            let y = pb.y as i32 + i32::from(motion.mv[list][1] >> 2) - 3;
            *slot = Some(entry.pic.near(y.clamp(0, pic.height as i32 - 1) as usize));
        }
    }
    if refs[0].is_none() && refs[1].is_none()
        || pb.w > MAX_PB
        || pb.h > MAX_PB
        || pb.w == 0
        || pb.h == 0
        || pb.x + pb.w > pic.width
        || pb.y + pb.h > pic.height
    {
        return;
    }
    let chroma = pic.window.chroma;
    for c_idx in 0..chroma.count::<S>() {
        let (across, down) = chroma.shifts::<S>(c_idx);
        let size = (pb.w >> across, pb.h >> down);
        let sources: [Option<Source<S>>; 2] = std::array::from_fn(|list| {
            refs[list].map(|reference| source(reference, c_idx, pb.x, pb.y, motion.mv[list]))
        });
        let (stride, depth) = (pic.window.strides[c_idx], pic.window.depths[c_idx]);
        let weights = inter.weights.as_ref().map(|table| table.of_block(c_idx, motion.ref_idx, depth.bits()));
        let at = pic.window.at(c_idx, pb.x >> across, pb.y >> down);
        let out = Target { samples: &mut pic.window.plane(c_idx)[at..], stride, depth };
        if c_idx == 0 {
            predict_plane::<S, true>(&sources, weights.as_ref(), size, scratch, out);
        } else {
            predict_plane::<S, false>(&sources, weights.as_ref(), size, scratch, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h265::decoder::noise::Noise;
    use crate::codec::h265::decoder::sample::{Full, Wide};
    use crate::codec::h265::decoder::reference::{tests::eight, tests::ready, BandLayout, Format, RefPicture};
    use crate::codec::h265::slice::SLICE_P;

    #[test]
    fn chroma_offset_is_derived_from_the_coded_delta() {
        // Weight 64 at denominator 6 is unit gain: the offset is the delta.
        assert_eq!(chroma_offset(64, 6, -20, 128), -20);
        // A negative weight: 128 - ((128 * -3) >> 2) - 300 = 128 + 96 - 300.
        assert_eq!(chroma_offset(-3, 2, -300, 128), -76);
        // Clipped to -128..127.
        assert_eq!(chroma_offset(-3, 2, 100, 128), 127);
        assert_eq!(chroma_offset(64, 2, -500, 128), -128);
        // In samples of 10 bits, 512 - ((512 * -3) >> 2) - 1000 = -104.
        assert_eq!(chroma_offset(-3, 2, -1000, 512), -104);
        assert_eq!(chroma_offset(-3, 2, 1000, 512), 511);
    }

    #[test]
    fn prediction_weights_from_a_p_slice_header() {
        let sh = SliceHeader {
            slice_type: SLICE_P,
            num_ref_idx_l0_active_minus1: 1,
            luma_log2_weight_denom: 6,
            delta_chroma_log2_weight_denom: -2,
            luma_weight_l0_flag: vec![1, 0],
            chroma_weight_l0_flag: vec![1, 0],
            delta_luma_weight_l0: vec![-10, 0],
            luma_offset_l0: vec![5, 0],
            delta_chroma_weight_l0: vec![[-20, 3], [0, 0]],
            chroma_offset_l0: vec![[-300, 4], [0, 0]],
            ..SliceHeader::default()
        };
        let weights = PredWeights::from_header(&sh, None).unwrap();
        assert_eq!(weights.luma_log2_denom, 6);
        assert_eq!(weights.chroma_log2_denom, 4);
        assert_eq!(weights.luma[0], [(54, 5), (64, 0)]);
        // Cb: weight 16 - 20 = -4, offset 128 - ((128 * -4) >> 4) - 300 = -140,
        // clipped to -128. Cr: weight 19, offset 128 - 152 + 4 = -20.
        assert_eq!(weights.chroma[0][0], [(-4, -128), (19, -20)]);
        assert_eq!(weights.chroma[0][1], [(16, 0), (16, 0)]);
        assert!(weights.luma[1].is_empty());
        // With high_precision_offsets_enabled_flag and 10 bits half the range is
        // 512: 512 + 128 - 300 = 340, and 512 - 608 + 4 = -92.
        let precise = PredWeights::from_header(&sh, Some(10)).unwrap();
        assert_eq!(precise.chroma[0][0], [(-4, 340), (19, -92)]);
        assert_eq!(precise.luma, weights.luma);
        assert_eq!(precise.of_block(1, [0, 0], 10).lists[0], (-4, 340));
        assert_eq!(weights.of_block(1, [0, 0], 10).lists[0], (-4, -128 * 4));

        let bad = SliceHeader {
            luma_log2_weight_denom: 1,
            delta_chroma_log2_weight_denom: -2,
            ..sh
        };
        assert!(PredWeights::from_header(&bad, None).is_err());
    }

    /// The spec's own wording, one sample at a time in 32 bits. The fast
    /// paths have to give the same numbers.
    mod plain {
        use super::*;

        /// `fL`, spec table 8-11; phase 0 is the integer position.
        pub const LUMA_FILTER: [[i32; 8]; 4] = [
            [0, 0, 0, 64, 0, 0, 0, 0],
            [-1, 4, -10, 58, 17, -5, 1, 0],
            [-1, 4, -11, 40, 40, -11, 4, -1],
            [0, 1, -5, 17, 58, -10, 4, -1],
        ];

        /// Chroma interpolation filter coefficients `fC` by eighth-sample phase,
        /// spec table 8-12.
        pub const CHROMA_FILTER: [[i16; 4]; 8] = [
            [0, 64, 0, 0],
            [-2, 58, 10, -2],
            [-4, 54, 16, -2],
            [-6, 46, 28, -4],
            [-4, 36, 36, -4],
            [-4, 28, 46, -6],
            [-2, 16, 54, -4],
            [-2, 10, 58, -2],
        ];

        /// The filter coefficients of a phase, as eight taps around the
        /// sample at index 3.
        fn taps(luma: bool, phase: usize) -> [i32; 8] {
            if luma {
                return LUMA_FILTER[phase];
            }
            let [a, b, c, d] = CHROMA_FILTER[phase].map(i32::from);
            [0, 0, a, b, c, d, 0, 0]
        }

        /// `predSamplesLX` of a block (spec 8.5.3.3.3), row by row.
        pub fn interpolate<S: Sample>(
            luma: bool,
            source: &Source<S>,
            (w, h): (usize, usize),
            bit_depth: u32,
        ) -> Vec<i32> {
            let (shift1, shift3) = ((bit_depth - 8).min(4), (14 - bit_depth as i32).max(2));
            let plane = &source.plane;
            let at = |x: i64, y: i64| {
                let x = x.clamp(0, plane.width as i64 - 1) as usize;
                let y = y.clamp(0, plane.height as i64 - 1) as usize;
                i32::from(plane.line(y)[x].to_u16())
            };
            let [fx, fy] = source.frac;
            let (along, down) = (taps(luma, fx), taps(luma, fy));
            let row_sum = |x: i64, y: i64| -> i32 {
                (0..8).map(|k| along[k] * at(x + k as i64 - 3, y)).sum::<i32>() >> shift1
            };
            let mut out = Vec::with_capacity(w * h);
            for y in (source.y..).take(h) {
                for x in (source.x..).take(w) {
                    out.push(match (fx != 0, fy != 0) {
                        (false, false) => at(x, y) << shift3,
                        (true, false) => row_sum(x, y),
                        (false, true) => {
                            (0..8).map(|k| down[k] * at(x, y + k as i64 - 3)).sum::<i32>() >> shift1
                        }
                        (true, true) => {
                            let sum: i32 =
                                (0..8).map(|k| down[k] * row_sum(x, y + k as i64 - 3)).sum();
                            sum >> 6
                        }
                    });
                }
            }
            out
        }

        /// The weighted sample prediction (spec 8.5.3.3.4.2 and 8.5.3.3.4.3)
        /// of the predictions in use.
        pub fn combine<S: Sample>(
            preds: &[Option<Vec<i32>>; 2],
            weights: Option<&Weights>,
            bit_depth: u32,
        ) -> Vec<S> {
            let shift1 = (14 - bit_depth as i32).max(2);
            let shift2 = shift1 + 1;
            let count = preds.iter().flatten().map(Vec::len).next().expect("a prediction");
            let one = |list: usize, i: usize| preds[list].as_ref().map(|pred| pred[i]);
            (0..count)
                .map(|i| {
                    let value = match (one(0, i), one(1, i), weights) {
                        (Some(a), Some(b), None) => (a + b + (1 << (shift2 - 1))) >> shift2,
                        (Some(a), Some(b), Some(Weights { log2_wd, lists: [(w0, o0), (w1, o1)] })) => {
                            (a * w0 + b * w1 + ((o0 + o1 + 1) << log2_wd)) >> (log2_wd + 1)
                        }
                        (a, b, weights) => {
                            let first = usize::from(a.is_none());
                            let a = a.or(b).expect("a prediction");
                            match weights {
                                None => (a + (1 << (shift1 - 1))) >> shift1,
                                Some(Weights { log2_wd, lists }) => {
                                    let (w, o) = lists[first];
                                    ((a * w + (1 << (log2_wd - 1))) >> log2_wd) + o
                                }
                            }
                        }
                    };
                    S::from_i16(value.clamp(0, (1 << bit_depth) - 1) as i16)
                })
                .collect()
        }
    }

    /// Predict a block with the fast code and with the plain code, and
    /// compare first the predictions of each list and then the samples.
    fn compare<S: Sample>(
        luma: bool,
        depth: Depth<S>,
        sources: [Option<Source<S>>; 2],
        weights: Option<&Weights>,
        (w, h): (usize, usize),
        scratch: &mut Scratch,
    ) {
        let about = || {
            let place = sources.map(|s| s.map(|s| (s.x, s.y, s.frac)));
            let weights = weights.map(|w| (w.log2_wd, w.lists));
            format!("{} bits, luma {luma}, {w}x{h} from {place:?}, weights {weights:?}", depth.bits())
        };
        let expected = sources.map(|s| s.map(|s| plain::interpolate(luma, &s, (w, h), depth.bits())));
        for (source, expected) in sources.iter().zip(&expected) {
            let (Some(source), Some(expected)) = (source, expected) else { continue };
            if S::LONG {
                // Its predictions are not to be had, only the samples below.
                break;
            }
            let Scratch { src, first, pred, .. } = &mut *scratch;
            if luma {
                interpolate::<S, true>(source, (w, h), depth, src, first, &mut pred[0]);
            } else {
                interpolate::<S, false>(source, (w, h), depth, src, first, &mut pred[0]);
            }
            for (row, expected) in expected.chunks(w).enumerate() {
                let fast: Vec<i32> =
                    pred[0][row][..w].iter().map(|&v| i32::from(v) + BIAS).collect();
                assert_eq!(fast, expected, "prediction, row {row}, {}", about());
            }
        }
        // The samples around the block must stay as they are.
        const STRIDE: usize = 70;
        let untouched = S::from_i16(77);
        let mut out = vec![untouched; STRIDE * (h + 1)];
        let target = Target { samples: &mut out, stride: STRIDE, depth };
        if luma {
            predict_plane::<S, true>(&sources, weights, (w, h), scratch, target);
        } else {
            predict_plane::<S, false>(&sources, weights, (w, h), scratch, target);
        }
        let samples = plain::combine(&expected, weights, depth.bits());
        for (row, out) in out.chunks(STRIDE).enumerate() {
            let inside = if row < h { w } else { 0 };
            if row < h {
                assert_eq!(out[..w], samples[row * w..][..w], "samples, row {row}, {}", about());
            }
            assert!(out[inside..].iter().all(|&v| v == untouched), "beside row {row}, {}", about());
        }
    }

    /// The size of the planes that blocks are taken from.
    const PLANE: (usize, usize) = (96, 80);

    /// A picture whose luma plane, or both of whose chroma planes, have the
    /// samples `data` line by line. Its bands are of any size.
    fn picture<S: Sample>(noise: &mut Noise, luma: bool, depth: Depth<S>, data: &[S]) -> RefPicture<S> {
        let (width, height) = PLANE;
        let sub = if luma { 1 } else { 2 };
        let log2_ctb = noise.between(4, 6) as u32;
        let rows = (height * sub).div_ceil(1 << log2_ctb);
        let first = noise.between(1, rows as i32) as usize;
        let row_ends: Vec<usize> = match noise.between(0, 2) {
            0 => (0..rows).map(|row| if row < first { first } else { rows }).collect(),
            _ => (1..=rows).collect(),
        };
        let format =
            Format { width: width * sub, height: height * sub, bit_depths: [depth.bits(); 2], ..Format::default() };
        let layout = BandLayout::new(format, log2_ctb, &row_ends);
        ready(0, layout, |_, x, y| data[(y * width + x) % data.len()], |_, _| StoredMotion::default())
    }

    fn weights(noise: &mut Noise, bit_depth: u32) -> Weights {
        // An offset is any 8-bit value and a weight the denominator with an
        // 8-bit difference (spec 7.4.7.3).
        let denom = noise.between(0, 7) as u32;
        let mut pick = || {
            ((1 << denom) + noise.between(-128, 127), noise.between(-128, 127) << (bit_depth - 8))
        };
        Weights { lists: [pick(), pick()], log2_wd: denom + 14u32.saturating_sub(bit_depth).max(2) }
    }

    /// `log2WD`, and offsets in units of samples (8.5.3.3.4.3).
    #[test]
    fn weights_of_a_block_follow_the_bit_depth() {
        let table = PredWeights {
            luma_log2_denom: 6,
            chroma_log2_denom: 4,
            luma: [vec![(54, 5)], vec![(70, -3)]],
            chroma: [vec![[(12, 1), (20, -128)]], vec![[(16, 127), (18, 9)]]],
            high_precision: false,
        };
        let seen = |c_idx, ref_idx, bit_depth| {
            let weights = table.of_block(c_idx, ref_idx, bit_depth);
            (weights.log2_wd, weights.lists)
        };
        assert_eq!(seen(0, [0, 0], 8), (12, [(54, 5), (70, -3)]));
        assert_eq!(seen(0, [0, 0], 10), (10, [(54, 20), (70, -12)]));
        assert_eq!(seen(2, [0, 0], 9), (9, [(20, -256), (18, 18)]));
        // An index without an entry.
        assert_eq!(seen(1, [0, 1], 10), (8, [(12, 4), (16, 0)]));
        // `shift1` is never below 2.
        assert_eq!(seen(0, [0, 0], 12), (8, [(54, 80), (70, -48)]));
        assert_eq!(seen(0, [0, 0], 16), (8, [(54, 5 << 8), (70, -3 << 8)]));
    }

    /// Every block width with every fraction, one list, two lists, and both
    /// with explicit weights.
    #[test]
    fn every_width_and_fraction_matches_the_plain_filter() {
        every_width_and_fraction(Depth::<u8>::new(8));
        for bits in [8, 9, 10] {
            every_width_and_fraction(Depth::<u16>::new(bits));
        }
        every_width_and_fraction(Depth::<Wide>::new(10));
        for bits in [8, 12, 14, 16] {
            every_width_and_fraction(Depth::<Full>::new(bits));
        }
    }

    fn every_width_and_fraction<S: Sample>(depth: Depth<S>) {
        let mut noise = Noise::new(1);
        let mut scratch = Scratch::default();
        let size = PLANE.0 * PLANE.1;
        for extremes in [false, true] {
            let (first, second) = (noise.samples(size, extremes, depth), noise.samples(size, extremes, depth));
            for luma in [true, false] {
                let pictures = [&first, &second].map(|data| picture(&mut noise, luma, depth, data));
                let planes = pictures.each_ref().map(|picture| picture.near(0).plane(usize::from(!luma)));
                let phases = if luma { 4 } else { 8 };
                let widths: &[usize] =
                    if luma { &[4, 8, 12, 16, 24, 32, 48, 64] } else { &[2, 4, 6, 8, 12, 16, 24, 32] };
                for &w in widths {
                    for phase in 0..phases * phases {
                        let h = [w, w / 2, 6][phase % 3].min(if extremes { 8 } else { 64 });
                        let mut pick = |plane| {
                            Some(Source {
                                plane,
                                x: i64::from(noise.between(-3, (PLANE.0 - w) as i32 + 3)),
                                y: i64::from(noise.between(-3, (PLANE.1 - h) as i32 + 3)),
                                frac: [phase % phases, phase / phases],
                            })
                        };
                        let (a, b) = (pick(planes[0]), pick(planes[1]));
                        let table = weights(&mut noise, depth.bits());
                        for weights in [None, Some(&table)] {
                            for lists in [[a, None], [None, b], [a, b]] {
                                compare(luma, depth, lists, weights, (w, h), &mut scratch);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Blocks at every distance from each edge of the picture, from far
    /// outside on one side to far outside on the other.
    #[test]
    fn every_picture_edge_matches_the_plain_filter() {
        every_picture_edge(Depth::<u8>::new(8));
        every_picture_edge(Depth::<u16>::new(10));
        every_picture_edge(Depth::<Full>::new(12));
    }

    fn every_picture_edge<S: Sample>(depth: Depth<S>) {
        let mut noise = Noise::new(2);
        let mut scratch = Scratch::default();
        let data = noise.samples(PLANE.0 * PLANE.1, false, depth);
        for luma in [true, false] {
            let picture = picture(&mut noise, luma, depth, &data);
            let plane = picture.near(0).plane(usize::from(!luma));
            for (w, h) in [(8, 4), (12, 16), (16, 8), (4, 6)] {
                for frac in [[0, 0], [2, 0], [0, 1], [3, 2]] {
                    let mut at = |x: i64, y: i64| {
                        let source = Some(Source { plane, x, y, frac });
                        compare(luma, depth, [source, None], None, (w, h), &mut scratch);
                        if frac == [0, 0] {
                            compare(luma, depth, [source, source], None, (w, h), &mut scratch);
                        }
                    };
                    let near = |size: usize, block: usize| {
                        let (size, block) = (size as i64, block as i64);
                        (-block - 9..=9).chain(size - block - 9..=size + 9)
                    };
                    near(PLANE.0, w).for_each(|x| at(x, 20));
                    near(PLANE.1, h).for_each(|y| at(20, y));
                    // The corners, and as far away as a vector reaches.
                    for x in [-8200, -1, PLANE.0 as i64 - w as i64 + 1, 9000] {
                        for y in [-8200, -1, PLANE.1 as i64 - h as i64 + 1, 9000] {
                            at(x, y);
                        }
                    }
                }
            }
        }
    }

    /// The samples that drive each filter to its largest and smallest
    /// result: the largest sample where the coefficients of both directions together are
    /// positive and 0 elsewhere, or the other way round.
    #[test]
    fn the_largest_and_smallest_sums_match_the_plain_filter() {
        // The ranges that `BIAS` was chosen for.
        assert_eq!(largest_and_smallest_sums(Depth::<u8>::new(8)), (-16830, 33150));
        assert_eq!(largest_and_smallest_sums(Depth::<u16>::new(9)), (-16863, 33215));
        assert_eq!(largest_and_smallest_sums(Depth::<u16>::new(10)), (-16880, 33247));
        // More bits have 32 for them, and nothing is taken off.
        assert_eq!(largest_and_smallest_sums(Depth::<Full>::new(12)), (-16893, 33271));
        largest_and_smallest_sums(Depth::<Full>::new(16));
    }

    fn largest_and_smallest_sums<S: Sample>(depth: Depth<S>) -> (i32, i32) {
        let (width, height) = PLANE;
        let mut noise = Noise::new(3);
        let mut scratch = Scratch::default();
        let (mut low, mut high) = (0, 0);
        for luma in [true, false] {
            let phases = if luma { 4 } else { 8 };
            for phase in 0..phases * phases {
                let frac = [phase % phases, phase / phases];
                let sign = |phase: usize, at: usize| {
                    let coefficient = if luma {
                        plain::LUMA_FILTER[phase][at % 8]
                    } else {
                        i32::from(plain::CHROMA_FILTER[phase][at % 4])
                    };
                    coefficient >= 0
                };
                for largest in [true, false] {
                    let mut data = vec![S::default(); width * height];
                    for y in 0..height {
                        for x in 0..width {
                            let positive = sign(frac[0], x) == sign(frac[1], y);
                            data[y * width + x] = if positive == largest { S::from_i16(depth.max()) } else { S::default() };
                        }
                    }
                    let picture = picture(&mut noise, luma, depth, &data);
                    let source = Source { plane: picture.near(0).plane(usize::from(!luma)), x: 8, y: 8, frac };
                    let sums = plain::interpolate(luma, &source, (16, 16), depth.bits());
                    low = low.min(*sums.iter().min().unwrap());
                    high = high.max(*sums.iter().max().unwrap());
                    compare(luma, depth, [Some(source), None], None, (16, 16), &mut scratch);
                    compare(luma, depth, [Some(source); 2], None, (16, 16), &mut scratch);
                }
            }
        }
        (low, high)
    }

    fn reference(width: usize, height: usize) -> RefPicture<u8> {
        let layout = BandLayout::new(eight(width, height), 4, &[1]);
        ready(0, layout, |_, x, y| (x * 7 + y * 3) as u8, |_, _| StoredMotion::default())
    }

    /// `predSamplesL0` of a luma block at `(x0, y0)`.
    fn luma_samples<const N: usize>(pic: &RefPicture<u8>, x0: usize, y0: usize, mv: Mv) -> [[i32; N]; N] {
        let Scratch { mut src, mut first, mut pred, .. } = Scratch::default();
        let source = source(pic.near(0), 0, x0, y0, mv);
        interpolate::<u8, true>(&source, (N, N), Depth::new(8), &mut src, &mut first, &mut pred[0]);
        std::array::from_fn(|y| std::array::from_fn(|x| i32::from(pred[0][y][x]) + BIAS))
    }

    #[test]
    fn integer_vectors_copy_and_far_vectors_clamp_to_the_coded_picture() {
        let pic = reference(16, 8);
        let out: [[i32; 4]; 4] = luma_samples(&pic, 4, 2, [4, 8]);
        assert_eq!(out[0][0], i32::from(pic.near(0).plane(0).line(4)[5]) << 6);
        // A vector 2^15 quarter samples to the left reads column 0.
        let out: [[i32; 4]; 4] = luma_samples(&pic, 4, 2, [-32768, 0]);
        for (row, out) in out.iter().enumerate() {
            for &value in out {
                assert_eq!(value, i32::from(pic.near(0).plane(0).line(2 + row)[0]) << 6);
            }
        }
        // One far to the bottom right reads the last sample.
        let out: [[i32; 4]; 4] = luma_samples(&pic, 4, 2, [32767, 32767]);
        assert!(out.iter().flatten().all(|&v| v == i32::from(pic.near(0).plane(0).line(7)[15]) << 6));
    }

    #[test]
    fn half_sample_luma_filter_on_a_ramp() {
        // A horizontal ramp of step 7 interpolates at the half position to
        // the midpoint: the 8 taps sum to 64.
        let pic = reference(32, 8);
        let [[half]] = luma_samples::<1>(&pic, 10, 3, [2, 0]);
        let a = i32::from(pic.near(0).plane(0).line(3)[10]);
        let b = i32::from(pic.near(0).plane(0).line(3)[11]);
        assert_eq!(half, (a + b) * 32);
        // The quarter phases are mirror images of each other.
        let [[quarter]] = luma_samples::<1>(&pic, 10, 3, [1, 0]);
        let [[three_quarter]] = luma_samples::<1>(&pic, 10, 3, [3, 0]);
        let expect_quarter: i32 = plain::LUMA_FILTER[1]
            .iter()
            .enumerate()
            .map(|(k, &c)| c * i32::from(pic.near(0).plane(0).line(3)[7 + k]))
            .sum();
        assert_eq!(quarter, expect_quarter);
        assert_ne!(quarter, three_quarter);
    }
}
