//! H.265 inter prediction samples (spec 8.5.3.3): fractional sample
//! interpolation (8.5.3.3.3), default and explicit weighted sample
//! prediction (8.5.3.3.4), and the explicit weights derived from the
//! prediction weight table (7.4.7.3).
//!
//! Samples are 8-bit, so `shift1` is 0, `shift2` 6 and `shift3` 6.
//!
//! Blocks are filtered in 16-bit arithmetic, over strips of columns whose
//! width is known when the code is compiled, so the compiler turns the
//! loops into vector instructions by itself. The spec's own per-sample
//! wording is kept in the tests, and the fast paths are checked against it.

use std::sync::atomic::{Ordering, compiler_fence};
use crate::Error;
use crate::codec::h265::slice::{SliceHeader, SLICE_B};

use super::dpb::RefPicture;
use super::motion::{InterSlice, Mv, PredBlock, StoredMotion};
use super::picture::Picture;
use super::strips::{for_each_strip, strip, strip_mut};

/// The largest prediction block side.
const MAX_PB: usize = 64;
/// Reference rows and columns an 8-tap filter reads around a block.
const MAX_SRC: usize = MAX_PB + 7;

/// `wpOffsetHalfRangeC` for 8-bit chroma without high-precision offsets.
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
}

/// `ChromaOffsetLX` from a chroma weight and the coded
/// `delta_chroma_offset_lX` (spec equation 7-56).
pub fn chroma_offset(weight: i32, log2_denom: u32, delta_offset: i32) -> i32 {
    let half = WP_OFFSET_HALF_RANGE_C;
    (half - ((half * weight) >> log2_denom) + delta_offset).clamp(-half, half - 1)
}

impl PredWeights {
    /// Derive the weights and offsets of a slice that codes
    /// `pred_weight_table()`.
    pub fn from_header(sh: &SliceHeader) -> Result<PredWeights, Error> {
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
                        chroma[j] = (weight, chroma_offset(weight, chroma_log2_denom, offsets[j]));
                    }
                }
                weights.chroma[list].push(chroma);
            }
        }
        Ok(weights)
    }

    /// The weights of plane `c_idx` for a block with these reference
    /// indices. An index without an entry gets the default weight.
    fn of_block(&self, c_idx: usize, ref_idx: [i8; 2]) -> Weights {
        let denom = if c_idx == 0 { self.luma_log2_denom } else { self.chroma_log2_denom };
        let pick = |list: usize| {
            let index = ref_idx[list].max(0) as usize;
            let entry = if c_idx == 0 {
                self.luma[list].get(index).copied()
            } else {
                self.chroma[list].get(index).map(|pair| pair[c_idx - 1])
            };
            entry.unwrap_or((1 << denom, 0))
        };
        Weights {
            log2_wd: denom + 6,
            lists: [pick(0), pick(1)],
        }
    }
}

/// One plane of a reference picture.
#[derive(Clone, Copy)]
struct RefPlane<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

/// Where one list's prediction of a block comes from: the reference plane,
/// the integer position of the block's top-left sample in it, and the
/// fractional phase, in quarter samples for luma and eighths for chroma.
#[derive(Clone, Copy)]
struct Source<'a> {
    plane: RefPlane<'a>,
    x: i64,
    y: i64,
    frac: [usize; 2],
}

/// The explicit weights of one block in one plane: `log2WD` and `(w, o)`
/// per list (spec 8.5.3.3.4.3).
#[derive(Clone, Copy)]
struct Weights {
    log2_wd: u32,
    lists: [(i32, i32); 2],
}

/// Samples per row of the margin buffer: the widest block and its margin,
/// in whole groups of 8.
const SRC_ROW: usize = MAX_PB + 8;

/// Predictions are kept this much below the spec's `predSamplesLX`. The
/// spec's values can be anything from -16830 to 33150 (a block filtered
/// both ways, with every sample at its worst), one bit too many for `i16`;
/// moved down they lie in -25022..=24958.
const BIAS: i32 = 8192;

/// One list's prediction of a block, `predSamplesLX - BIAS`.
type Prediction = [[i16; MAX_PB]; MAX_PB];

/// Working memory for the prediction of one block. It lives as long as the
/// picture and is never cleared: each block writes the part it reads.
pub struct Scratch {
    /// The reference samples of the block with the filter's margin.
    src: Box<[[i16; SRC_ROW]; MAX_SRC]>,
    first: Box<FirstPass>,
    pred: Box<[Prediction; 2]>,
}

/// Results of the first of two filter passes, in two parts: see
/// [`first_pass`].
struct FirstPass {
    high: [[i16; MAX_PB]; MAX_SRC],
    low: [[i16; MAX_PB]; MAX_SRC],
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            src: Box::new([[0; SRC_ROW]; MAX_SRC]),
            first: Box::new(FirstPass {
                high: [[0; MAX_PB]; MAX_SRC],
                low: [[0; MAX_PB]; MAX_SRC],
            }),
            pred: Box::new([[[0; MAX_PB]; MAX_PB]; 2]),
        }
    }
}

/// Copy the `w` by `h` reference samples whose top-left is `(x0, y0)` into
/// `src`. A position outside the plane takes the nearest sample inside it,
/// so a vector may point anywhere. The rows are filled in groups of 8
/// samples, so up to 7 more than `w` may be written.
fn fetch(
    plane: &RefPlane,
    (x0, y0): (i64, i64),
    w: usize,
    h: usize,
    src: &mut [[i16; SRC_ROW]; MAX_SRC],
) {
    let whole = w.next_multiple_of(8);
    let (max_x, max_y) = (plane.width as i64 - 1, plane.height as i64 - 1);
    let inside = x0 >= 0
        && y0 >= 0
        && x0 + whole as i64 - 1 <= max_x
        && y0 + h as i64 - 1 <= max_y;
    if inside {
        let from = &plane.data[y0 as usize * plane.stride + x0 as usize..];
        let src = &mut src[..h];
        // The widths of square blocks, with and without a filter's margin.
        return match whole {
            8 => fetch_rows::<8>(from, plane.stride, src),
            16 => fetch_rows::<16>(from, plane.stride, src),
            24 => fetch_rows::<24>(from, plane.stride, src),
            32 => fetch_rows::<32>(from, plane.stride, src),
            40 => fetch_rows::<40>(from, plane.stride, src),
            64 => fetch_rows::<64>(from, plane.stride, src),
            72 => fetch_rows::<72>(from, plane.stride, src),
            _ => {
                for (row, out) in src.iter_mut().enumerate() {
                    let line = &from[row * plane.stride..][..whole];
                    for x in (0..whole).step_by(8) {
                        widen::<8>(strip(line, x), strip_mut(out, x));
                    }
                }
            }
        };
    }
    // The columns that repeat the first sample, and the end of those that
    // lie in the picture. The rest repeats the last sample.
    let left = (-x0).clamp(0, w as i64) as usize;
    let end = (max_x + 1 - x0).clamp(left as i64, w as i64) as usize;
    let x = x0.clamp(0, max_x) as usize;
    for (row, out) in src[..h].iter_mut().enumerate() {
        let y = (y0 + row as i64).clamp(0, max_y) as usize;
        let line = &plane.data[y * plane.stride..][..plane.width];
        let (before, rest) = out[..w].split_at_mut(left);
        let (within, after) = rest.split_at_mut(end - left);
        before.fill(i16::from(line[0]));
        for (out, &sample) in within.iter_mut().zip(&line[x..]) {
            *out = i16::from(sample);
        }
        after.fill(i16::from(line[max_x as usize]));
    }
}

/// Copy `W` samples of each row, for a block that lies in the picture.
fn fetch_rows<const W: usize>(from: &[u8], stride: usize, src: &mut [[i16; SRC_ROW]]) {
    for (row, out) in src.iter_mut().enumerate() {
        widen::<W>(strip(from, row * stride), strip_mut(out, 0));
    }
}

/// The same samples in 16 bits.
#[inline(always)]
fn widen<const W: usize>(from: &[u8; W], to: &mut [i16; W]) {
    let mut wide = [0; W];
    for (wide, &sample) in wide.iter_mut().zip(from) {
        *wide = i16::from(sample);
    }
    *to = wide;
}

/// An interpolation filter over reference samples, 0 to 255. Its negative
/// coefficients add up to at least -24 and its positive ones to at most 88,
/// so no sum of any of its terms leaves -6120..=22440 and `i16` holds it.
trait Filter: Copy {
    const TAPS: usize;

    /// The filter over `W` places at once: `s[k][i]` is the sample under
    /// coefficient `k` at place `i`. Entries from `TAPS` on are not used.
    ///
    /// The result comes as an array of its own, not through a reference.
    /// Then the compiler sees that writing it changes no sample, and makes
    /// vector instructions of the loops.
    fn sum<const W: usize>(self, s: [&[i16; W]; 8]) -> [i16; W];
}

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

/// Filter `W` columns along the rows of `src`, one output row for each row
/// of `out`. `x` is the first output column, whose filter starts at source
/// column `x`.
#[inline(always)]
fn along_rows<F: Filter, const W: usize>(
    filter: F,
    src: &[[i16; SRC_ROW]],
    x: usize,
    out: &mut [[i16; MAX_PB]],
) {
    for (src, out) in src.iter().zip(out) {
        let mut sums = filter.sum::<W>(along::<F, W>(src, x));
        for sum in &mut sums {
            *sum -= BIAS as i16;
        }
        *strip_mut(out, x) = sums;
        row_done();
    }
}

/// Filter `W` columns down the rows of `src`; the filter of an output row
/// starts at the source row of the same number.
#[inline(always)]
fn down_columns<F: Filter, const W: usize>(
    filter: F,
    src: &[[i16; SRC_ROW]],
    x: usize,
    out: &mut [[i16; MAX_PB]],
) {
    for (src, out) in src.windows(F::TAPS).zip(out) {
        let mut sums = filter.sum::<W>(down::<F, W, SRC_ROW>(src, x));
        for sum in &mut sums {
            *sum -= BIAS as i16;
        }
        *strip_mut(out, x) = sums;
        row_done();
    }
}

/// The first of two passes over `W` columns: filter along the rows of
/// `src`, unrounded, for [`second_pass`] to filter down the columns,
/// `(sum of coefficient * row) >> 6`.
///
/// That second sum needs more than 16 bits, so each result `t` of the first
/// pass is kept in two parts, `64 * high + low`, and the second filter runs
/// over each: `sum(c * t) >> 6` is exactly
/// `sum(c * high) + (sum(c * low) >> 6)`. Taking the bias from `t` first
/// takes it from the end result too, since the coefficients add up to 64.
/// `high` then lies in -224..=222 and `low` in 0..=63, and since the
/// coefficients' sizes add up to at most 112, no partial sum leaves
/// -25088..=25088.
#[inline(always)]
fn first_pass<F: Filter, const W: usize>(
    filter: F,
    src: &[[i16; SRC_ROW]],
    x: usize,
    first: &mut FirstPass,
) {
    let FirstPass { high, low } = first;
    for ((src, high), low) in src.iter().zip(high).zip(low) {
        let sums = filter.sum::<W>(along::<F, W>(src, x));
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

/// The second pass, down the columns of what [`first_pass`] left.
#[inline(always)]
fn second_pass<F: Filter, const W: usize>(
    filter: F,
    first: &FirstPass,
    x: usize,
    out: &mut [[i16; MAX_PB]],
) {
    let rows = first.high.windows(F::TAPS).zip(first.low.windows(F::TAPS));
    for ((high, low), out) in rows.zip(out) {
        let mut sums = filter.sum::<W>(down::<F, W, MAX_PB>(high, x));
        let lows = filter.sum::<W>(down::<F, W, MAX_PB>(low, x));
        for (sum, low) in sums.iter_mut().zip(lows) {
            *sum += low >> 6;
        }
        *strip_mut(out, x) = sums;
        row_done();
    }
}

/// `predSamplesLX - BIAS` of a `w` by `h` block (spec 8.5.3.3.3), into the
/// top-left of `out`. Filters work on whole groups of 8 columns, so up to 7
/// columns more than `w` are written.
fn interpolate<const LUMA: bool>(
    source: &Source,
    w: usize,
    h: usize,
    src: &mut [[i16; SRC_ROW]; MAX_SRC],
    first: &mut FirstPass,
    out: &mut Prediction,
) {
    let taps = if LUMA { 8 } else { 4 };
    let before = (taps / 2 - 1) as i64;
    let [fx, fy] = source.frac;
    let (x, src_w) = if fx != 0 { (source.x - before, w + taps - 1) } else { (source.x, w) };
    let (y, src_h) = if fy != 0 { (source.y - before, h + taps - 1) } else { (source.y, h) };
    fetch(&source.plane, (x, y), src_w, src_h, src);
    let (src, out) = (&src[..src_h], &mut out[..h]);
    // Groups of 8 columns, 16 at a time where the width allows.
    let whole = w.next_multiple_of(8);
    // `$pass` with the filter of phase `$phase` as a type of its own.
    macro_rules! pass {
        ($pass:ident, $phase:expr, $from:expr, $to:expr) => {
            match (LUMA, $phase) {
                (true, 1) => pass!($pass as Luma<1>, $from, $to),
                (true, 2) => pass!($pass as Luma<2>, $from, $to),
                (true, _) => pass!($pass as Luma<3>, $from, $to),
                (false, 1) => pass!($pass as Chroma<1>, $from, $to),
                (false, 2) => pass!($pass as Chroma<2>, $from, $to),
                (false, 3) => pass!($pass as Chroma<3>, $from, $to),
                (false, 4) => pass!($pass as Chroma<4>, $from, $to),
                (false, 5) => pass!($pass as Chroma<5>, $from, $to),
                (false, 6) => pass!($pass as Chroma<6>, $from, $to),
                (false, _) => pass!($pass as Chroma<7>, $from, $to),
            }
        };
        ($pass:ident as $filter:ident<$phase:literal>, $from:expr, $to:expr) => {
            for_each_strip!(whole, |x, W| $pass::<_, W>($filter::<$phase>, $from, x, $to))
        };
    }
    if fx == 0 && fy == 0 {
        for_each_strip!(whole, |x, W| for (src, out) in src.iter().zip(out.iter_mut()) {
            let mut samples: [i16; W] = *strip(src, x);
            for sample in &mut samples {
                *sample = (*sample << 6) - BIAS as i16;
            }
            *strip_mut(out, x) = samples;
        });
    } else if fy == 0 {
        pass!(along_rows, fx, src, out);
    } else if fx == 0 {
        pass!(down_columns, fy, src, out);
    } else {
        pass!(first_pass, fx, src, first);
        pass!(second_pass, fy, first, out);
    }
}

/// Copy a block at an integer position. Only for one list and no weights,
/// where the prediction is the reference sample itself.
fn copy_block(source: &Source, w: usize, h: usize, out: &mut [u8], out_stride: usize) {
    let plane = &source.plane;
    let (max_x, max_y) = (plane.width as i64 - 1, plane.height as i64 - 1);
    let inside_x = source.x >= 0 && source.x + w as i64 - 1 <= max_x;
    for (row, out) in out.chunks_mut(out_stride).take(h).enumerate() {
        let y = (source.y + row as i64).clamp(0, max_y) as usize;
        let line = &plane.data[y * plane.stride..][..plane.width];
        if inside_x {
            out[..w].copy_from_slice(&line[source.x as usize..][..w]);
        } else {
            for (col, out) in out[..w].iter_mut().enumerate() {
                *out = line[(source.x + col as i64).clamp(0, max_x) as usize];
            }
        }
    }
}

/// Average two blocks at integer positions inside their planes: what
/// default bi-prediction comes to there, `(64a + 64b + 64) >> 7`.
fn average_blocks(
    [a, b]: [&Source; 2],
    w: usize,
    h: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    let first = [a, b].map(|s| s.y as usize * s.plane.stride + s.x as usize);
    for (row, out) in out.chunks_mut(out_stride).take(h).enumerate() {
        let a = &a.plane.data[first[0] + row * a.plane.stride..][..w];
        let b = &b.plane.data[first[1] + row * b.plane.stride..][..w];
        for_each_strip!(w, |x, W| {
            let (a, b): (&[u8; W], &[u8; W]) = (strip(a, x), strip(b, x));
            let out: &mut [u8; W] = strip_mut(out, x);
            for i in 0..W {
                out[i] = ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8;
            }
        });
    }
}

/// Default weighting of one list (spec 8.5.3.3.4.2): `(pred + 32) >> 6`,
/// clipped. The sum saturates, which only happens far above 255.
fn put_one(pred: &Prediction, w: usize, h: usize, out: &mut [u8], out_stride: usize) {
    const ROUND: i16 = BIAS as i16 + 32;
    for (pred, out) in pred.iter().zip(out.chunks_mut(out_stride)).take(h) {
        for_each_strip!(w, |x, W| {
            let pred: &[i16; W] = strip(pred, x);
            let out: &mut [u8; W] = strip_mut(out, x);
            for i in 0..W {
                out[i] = (pred[i].saturating_add(ROUND) >> 6).clamp(0, 255) as u8;
            }
        });
    }
}

/// Default weighting of two lists: `(pred0 + pred1 + 64) >> 7`, clipped.
/// Both sums saturate, the first at either end; either way the result is
/// already past 0 or 255 by then.
fn put_two(preds: &[Prediction; 2], w: usize, h: usize, out: &mut [u8], out_stride: usize) {
    const ROUND: i16 = 2 * BIAS as i16 + 64;
    let [first, second] = preds;
    for ((a, b), out) in first.iter().zip(second).zip(out.chunks_mut(out_stride)).take(h) {
        for_each_strip!(w, |x, W| {
            let (a, b): (&[i16; W], &[i16; W]) = (strip(a, x), strip(b, x));
            let out: &mut [u8; W] = strip_mut(out, x);
            for i in 0..W {
                let sum = a[i].saturating_add(b[i]).saturating_add(ROUND);
                out[i] = (sum >> 7).clamp(0, 255) as u8;
            }
        });
    }
}

/// Explicit weighting of one list (spec 8.5.3.3.4.3). The offset is added
/// before the shift, which comes to the same.
fn put_one_weighted(
    pred: &Prediction,
    log2_wd: u32,
    (weight, offset): (i32, i32),
    w: usize,
    h: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    let round = if log2_wd >= 1 { 1 << (log2_wd - 1) } else { 0 };
    let round = round + (offset << log2_wd) + BIAS * weight;
    let weight = narrow(weight);
    for (pred, out) in pred.iter().zip(out.chunks_mut(out_stride)).take(h) {
        for_each_strip!(w, |x, W| {
            let pred: &[i16; W] = strip(pred, x);
            let out: &mut [u8; W] = strip_mut(out, x);
            for i in 0..W {
                let value = (i32::from(pred[i]) * i32::from(weight) + round) >> log2_wd;
                out[i] = value.clamp(0, 255) as u8;
            }
        });
    }
}

/// Explicit weighting of two lists (spec 8.5.3.3.4.3).
fn put_two_weighted(
    preds: &[Prediction; 2],
    weights: &Weights,
    w: usize,
    h: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    let [first, second] = preds;
    let [(w0, o0), (w1, o1)] = weights.lists;
    let shift = weights.log2_wd + 1;
    let round = ((o0 + o1 + 1) << weights.log2_wd) + BIAS * (w0 + w1);
    let (w0, w1) = (narrow(w0), narrow(w1));
    for ((a, b), out) in first.iter().zip(second).zip(out.chunks_mut(out_stride)).take(h) {
        for_each_strip!(w, |x, W| {
            let (a, b): (&[i16; W], &[i16; W]) = (strip(a, x), strip(b, x));
            let out: &mut [u8; W] = strip_mut(out, x);
            for i in 0..W {
                let sum = i32::from(a[i]) * i32::from(w0) + i32::from(b[i]) * i32::from(w1);
                out[i] = ((sum + round) >> shift).clamp(0, 255) as u8;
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
fn predict_plane<const LUMA: bool>(
    sources: &[Option<Source>; 2],
    weights: Option<&Weights>,
    (w, h): (usize, usize),
    scratch: &mut Scratch,
    out: &mut [u8],
    out_stride: usize,
) {
    if weights.is_none() {
        match sources {
            [Some(source), None] | [None, Some(source)] if source.frac == [0, 0] => {
                return copy_block(source, w, h, out, out_stride);
            }
            [Some(a), Some(b)] if a.is_whole(w, h) && b.is_whole(w, h) => {
                return average_blocks([a, b], w, h, out, out_stride);
            }
            _ => {}
        }
    }
    let Scratch { src, first, pred } = scratch;
    for (source, pred) in sources.iter().zip(pred.iter_mut()) {
        if let Some(source) = source {
            interpolate::<LUMA>(source, w, h, src, first, pred);
        }
    }
    match (sources, weights) {
        ([Some(_), Some(_)], None) => put_two(pred, w, h, out, out_stride),
        ([Some(_), Some(_)], Some(weights)) => {
            put_two_weighted(pred, weights, w, h, out, out_stride);
        }
        _ => {
            let list = usize::from(sources[0].is_none());
            match weights {
                None => put_one(&pred[list], w, h, out, out_stride),
                Some(weights) => {
                    let Weights { log2_wd, lists } = *weights;
                    put_one_weighted(&pred[list], log2_wd, lists[list], w, h, out, out_stride);
                }
            }
        }
    }
}

impl Source<'_> {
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
/// numbers are eighths of a sample in 4:2:0 chroma (8.5.3.3.3.2).
fn source(reference: &RefPicture, c_idx: usize, x0: usize, y0: usize, mv: Mv) -> Source<'_> {
    let (shift, sub) = if c_idx == 0 { (2, 1) } else { (3, 2) };
    let frac = |v: i16| (v & ((1 << shift) - 1)) as usize;
    Source {
        plane: RefPlane {
            data: &reference.planes[c_idx],
            stride: reference.strides[c_idx],
            width: reference.width / sub,
            height: reference.height / sub,
        },
        x: (x0 / sub) as i64 + i64::from(mv[0] >> shift),
        y: (y0 / sub) as i64 + i64::from(mv[1] >> shift),
        frac: [frac(mv[0]), frac(mv[1])],
    }
}

/// Predict the samples of one inter prediction block and write them into
/// the picture (spec 8.5.3.3).
pub fn predict_block(
    pic: &mut Picture,
    inter: &InterSlice,
    scratch: &mut Scratch,
    pb: &PredBlock,
    stored: &StoredMotion,
) {
    let motion = &stored.motion;
    let mut refs: [Option<&RefPicture>; 2] = [None, None];
    for (list, slot) in refs.iter_mut().enumerate() {
        if motion.uses(list) {
            let index = usize::try_from(motion.ref_idx[list]).ok();
            let Some(entry) = index.and_then(|index| inter.lists[list].get(index)) else {
                return;
            };
            *slot = Some(&entry.pic);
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
    for c_idx in 0..3 {
        let sub = if c_idx == 0 { 1 } else { 2 };
        let size = (pb.w / sub, pb.h / sub);
        let sources: [Option<Source>; 2] = std::array::from_fn(|list| {
            refs[list].map(|reference| source(reference, c_idx, pb.x, pb.y, motion.mv[list]))
        });
        let weights = inter.weights.as_ref().map(|table| table.of_block(c_idx, motion.ref_idx));
        let stride = pic.strides[c_idx];
        let out = &mut pic.planes[c_idx][pb.y / sub * stride + pb.x / sub..];
        if c_idx == 0 {
            predict_plane::<true>(&sources, weights.as_ref(), size, scratch, out, stride);
        } else {
            predict_plane::<false>(&sources, weights.as_ref(), size, scratch, out, stride);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h265::decoder::noise::Noise;
    use crate::codec::h265::slice::SLICE_P;

    #[test]
    fn chroma_offset_is_derived_from_the_coded_delta() {
        // Weight 64 at denominator 6 is unit gain: the offset is the delta.
        assert_eq!(chroma_offset(64, 6, -20), -20);
        // A negative weight: 128 - ((128 * -3) >> 2) - 300 = 128 + 96 - 300.
        assert_eq!(chroma_offset(-3, 2, -300), -76);
        // Clipped to -128..127.
        assert_eq!(chroma_offset(-3, 2, 100), 127);
        assert_eq!(chroma_offset(64, 2, -500), -128);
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
        let weights = PredWeights::from_header(&sh).unwrap();
        assert_eq!(weights.luma_log2_denom, 6);
        assert_eq!(weights.chroma_log2_denom, 4);
        assert_eq!(weights.luma[0], [(54, 5), (64, 0)]);
        // Cb: weight 16 - 20 = -4, offset 128 - ((128 * -4) >> 4) - 300 = -140,
        // clipped to -128. Cr: weight 19, offset 128 - 152 + 4 = -20.
        assert_eq!(weights.chroma[0][0], [(-4, -128), (19, -20)]);
        assert_eq!(weights.chroma[0][1], [(16, 0), (16, 0)]);
        assert!(weights.luma[1].is_empty());

        let bad = SliceHeader {
            luma_log2_weight_denom: 1,
            delta_chroma_log2_weight_denom: -2,
            ..sh
        };
        assert!(PredWeights::from_header(&bad).is_err());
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
        pub fn interpolate(luma: bool, source: &Source, w: usize, h: usize) -> Vec<i32> {
            let plane = &source.plane;
            let at = |x: i64, y: i64| {
                let x = x.clamp(0, plane.width as i64 - 1) as usize;
                let y = y.clamp(0, plane.height as i64 - 1) as usize;
                i32::from(plane.data[y * plane.stride + x])
            };
            let [fx, fy] = source.frac;
            let (along, down) = (taps(luma, fx), taps(luma, fy));
            let row_sum = |x: i64, y: i64| -> i32 {
                (0..8).map(|k| along[k] * at(x + k as i64 - 3, y)).sum()
            };
            let mut out = Vec::with_capacity(w * h);
            for y in (source.y..).take(h) {
                for x in (source.x..).take(w) {
                    out.push(match (fx != 0, fy != 0) {
                        (false, false) => at(x, y) << 6,
                        (true, false) => row_sum(x, y),
                        (false, true) => (0..8).map(|k| down[k] * at(x, y + k as i64 - 3)).sum(),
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
        pub fn combine(preds: &[Option<Vec<i32>>; 2], weights: Option<&Weights>) -> Vec<u8> {
            let count = preds.iter().flatten().map(Vec::len).next().expect("a prediction");
            let one = |list: usize, i: usize| preds[list].as_ref().map(|pred| pred[i]);
            (0..count)
                .map(|i| {
                    let value = match (one(0, i), one(1, i), weights) {
                        (Some(a), Some(b), None) => (a + b + 64) >> 7,
                        (Some(a), Some(b), Some(Weights { log2_wd, lists: [(w0, o0), (w1, o1)] })) => {
                            (a * w0 + b * w1 + ((o0 + o1 + 1) << log2_wd)) >> (log2_wd + 1)
                        }
                        (a, b, weights) => {
                            let first = usize::from(a.is_none());
                            let a = a.or(b).expect("a prediction");
                            match weights {
                                None => (a + 32) >> 6,
                                Some(Weights { log2_wd, lists }) => {
                                    let (w, o) = lists[first];
                                    ((a * w + (1 << (log2_wd - 1))) >> log2_wd) + o
                                }
                            }
                        }
                    };
                    value.clamp(0, 255) as u8
                })
                .collect()
        }
    }

    /// Predict a block with the fast code and with the plain code, and
    /// compare first the predictions of each list and then the samples.
    fn compare(
        luma: bool,
        sources: [Option<Source>; 2],
        weights: Option<&Weights>,
        (w, h): (usize, usize),
        scratch: &mut Scratch,
    ) {
        let about = || {
            let place = sources.map(|s| s.map(|s| (s.x, s.y, s.frac)));
            let weights = weights.map(|w| (w.log2_wd, w.lists));
            format!("luma {luma}, {w}x{h} from {place:?}, weights {weights:?}")
        };
        let expected = sources.map(|s| s.map(|s| plain::interpolate(luma, &s, w, h)));
        for (source, expected) in sources.iter().zip(&expected) {
            let (Some(source), Some(expected)) = (source, expected) else { continue };
            let Scratch { src, first, pred } = &mut *scratch;
            if luma {
                interpolate::<true>(source, w, h, src, first, &mut pred[0]);
            } else {
                interpolate::<false>(source, w, h, src, first, &mut pred[0]);
            }
            for (row, expected) in expected.chunks(w).enumerate() {
                let fast: Vec<i32> =
                    pred[0][row][..w].iter().map(|&v| i32::from(v) + BIAS).collect();
                assert_eq!(fast, expected, "prediction, row {row}, {}", about());
            }
        }
        // The samples around the block must stay as they are.
        const STRIDE: usize = 70;
        let mut out = vec![77u8; STRIDE * (h + 1)];
        if luma {
            predict_plane::<true>(&sources, weights, (w, h), scratch, &mut out, STRIDE);
        } else {
            predict_plane::<false>(&sources, weights, (w, h), scratch, &mut out, STRIDE);
        }
        let samples = plain::combine(&expected, weights);
        for (row, out) in out.chunks(STRIDE).enumerate() {
            let inside = if row < h { w } else { 0 };
            if row < h {
                assert_eq!(out[..w], samples[row * w..][..w], "samples, row {row}, {}", about());
            }
            assert!(out[inside..].iter().all(|&v| v == 77), "beside row {row}, {}", about());
        }
    }

    const PLANE: (usize, usize, usize) = (96, 80, 99);

    fn plane(data: &[u8]) -> RefPlane<'_> {
        let (width, height, stride) = PLANE;
        RefPlane { data, stride, width, height }
    }

    fn weights(noise: &mut Noise) -> Weights {
        // An offset is any 8-bit value and a weight the denominator with an
        // 8-bit difference (spec 7.4.7.3).
        let denom = noise.between(0, 7) as u32;
        let mut pick = || ((1 << denom) + noise.between(-128, 127), noise.between(-128, 127));
        Weights { lists: [pick(), pick()], log2_wd: denom + 6 }
    }

    /// Every block width with every fraction, one list, two lists, and both
    /// with explicit weights.
    #[test]
    fn every_width_and_fraction_matches_the_plain_filter() {
        let mut noise = Noise::new(1);
        let mut scratch = Scratch::default();
        let size = PLANE.1 * PLANE.2;
        for extremes in [false, true] {
            let (first, second) = (noise.samples(size, extremes), noise.samples(size, extremes));
            for luma in [true, false] {
                let phases = if luma { 4 } else { 8 };
                let widths: &[usize] =
                    if luma { &[4, 8, 12, 16, 24, 32, 48, 64] } else { &[2, 4, 6, 8, 12, 16, 24, 32] };
                for &w in widths {
                    for phase in 0..phases * phases {
                        let h = [w, w / 2, 6][phase % 3].min(if extremes { 8 } else { 64 });
                        let mut pick = |data| {
                            Some(Source {
                                plane: plane(data),
                                x: i64::from(noise.between(-3, (PLANE.0 - w) as i32 + 3)),
                                y: i64::from(noise.between(-3, (PLANE.1 - h) as i32 + 3)),
                                frac: [phase % phases, phase / phases],
                            })
                        };
                        let (a, b) = (pick(&first), pick(&second));
                        let table = weights(&mut noise);
                        for weights in [None, Some(&table)] {
                            for lists in [[a, None], [None, b], [a, b]] {
                                compare(luma, lists, weights, (w, h), &mut scratch);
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
        let mut noise = Noise::new(2);
        let mut scratch = Scratch::default();
        let data = noise.samples(PLANE.1 * PLANE.2, false);
        for luma in [true, false] {
            for (w, h) in [(8, 4), (12, 16), (16, 8), (4, 6)] {
                for frac in [[0, 0], [2, 0], [0, 1], [3, 2]] {
                    let mut at = |x: i64, y: i64| {
                        let source = Some(Source { plane: plane(&data), x, y, frac });
                        compare(luma, [source, None], None, (w, h), &mut scratch);
                        if frac == [0, 0] {
                            compare(luma, [source, source], None, (w, h), &mut scratch);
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
    /// result: 255 where the coefficients of both directions together are
    /// positive and 0 elsewhere, or the other way round.
    #[test]
    fn the_largest_and_smallest_sums_match_the_plain_filter() {
        let (width, height, stride) = PLANE;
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
                    let mut data = vec![0u8; stride * height];
                    for y in 0..height {
                        for x in 0..width {
                            let positive = sign(frac[0], x) == sign(frac[1], y);
                            data[y * stride + x] = if positive == largest { 255 } else { 0 };
                        }
                    }
                    let source = Source { plane: plane(&data), x: 8, y: 8, frac };
                    let sums = plain::interpolate(luma, &source, 16, 16);
                    low = low.min(*sums.iter().min().unwrap());
                    high = high.max(*sums.iter().max().unwrap());
                    compare(luma, [Some(source), None], None, (16, 16), &mut scratch);
                    compare(luma, [Some(source); 2], None, (16, 16), &mut scratch);
                }
            }
        }
        // The range that `BIAS` was chosen for.
        assert_eq!((low, high), (-16830, 33150));
    }

    fn reference(width: usize, height: usize) -> RefPicture {
        let mut pic = RefPicture::generated(0, width, height);
        for (i, sample) in pic.planes[0].iter_mut().enumerate() {
            *sample = ((i % width) * 7 + (i / width) * 3) as u8;
        }
        pic
    }

    /// `predSamplesL0` of a luma block at `(x0, y0)`.
    fn luma_samples<const N: usize>(pic: &RefPicture, x0: usize, y0: usize, mv: Mv) -> [[i32; N]; N] {
        let Scratch { mut src, mut first, mut pred } = Scratch::default();
        interpolate::<true>(&source(pic, 0, x0, y0, mv), N, N, &mut src, &mut first, &mut pred[0]);
        std::array::from_fn(|y| std::array::from_fn(|x| i32::from(pred[0][y][x]) + BIAS))
    }

    #[test]
    fn integer_vectors_copy_and_far_vectors_clamp_to_the_coded_picture() {
        let pic = reference(16, 8);
        let out: [[i32; 4]; 4] = luma_samples(&pic, 4, 2, [4, 8]);
        assert_eq!(out[0][0], i32::from(pic.planes[0][4 * 16 + 5]) << 6);
        // A vector 2^15 quarter samples to the left reads column 0.
        let out: [[i32; 4]; 4] = luma_samples(&pic, 4, 2, [-32768, 0]);
        for (row, out) in out.iter().enumerate() {
            for &value in out {
                assert_eq!(value, i32::from(pic.planes[0][(2 + row) * 16]) << 6);
            }
        }
        // One far to the bottom right reads the last sample.
        let out: [[i32; 4]; 4] = luma_samples(&pic, 4, 2, [32767, 32767]);
        assert!(out.iter().flatten().all(|&v| v == i32::from(pic.planes[0][7 * 16 + 15]) << 6));
    }

    #[test]
    fn half_sample_luma_filter_on_a_ramp() {
        // A horizontal ramp of step 7 interpolates at the half position to
        // the midpoint: the 8 taps sum to 64.
        let pic = reference(32, 8);
        let [[half]] = luma_samples::<1>(&pic, 10, 3, [2, 0]);
        let a = i32::from(pic.planes[0][3 * 32 + 10]);
        let b = i32::from(pic.planes[0][3 * 32 + 11]);
        assert_eq!(half, (a + b) * 32);
        // The quarter phases are mirror images of each other.
        let [[quarter]] = luma_samples::<1>(&pic, 10, 3, [1, 0]);
        let [[three_quarter]] = luma_samples::<1>(&pic, 10, 3, [3, 0]);
        let expect_quarter: i32 = plain::LUMA_FILTER[1]
            .iter()
            .enumerate()
            .map(|(k, &c)| c * i32::from(pic.planes[0][3 * 32 + 7 + k]))
            .sum();
        assert_eq!(quarter, expect_quarter);
        assert_ne!(quarter, three_quarter);
    }
}
