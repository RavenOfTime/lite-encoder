//! Predicting blocks from other pictures: samples between samples, spec
//! 8.5.3.3.3, and putting two predictions together, spec 8.5.3.3.4.

use super::cost::{average, Block};
use super::fade::Weight;
use crate::avx2::{self, Kernel};

/// Samples from one row to the next in the buffers here.
pub(super) const ROW: usize = 64;

/// A prediction before it is rounded, less [`BIAS`]: 64 for each level.
pub(super) type Fine = [i16; ROW * ROW];

/// The middle of what the filters give, so that all of it fits 16 bits.
const BIAS: i16 = 8192;

/// Rows of the first of two filters: as many as the block has, and those that
/// the second one reads around it.
const FIRST: usize = ROW + 7;

/// Room for the results of the first of two filters. Its results need more bits
/// than are left for the second one, so they are kept as `64 * high + low`, and
/// the second one goes over both.
#[derive(Clone)]
pub(super) struct Halves {
    high: [i16; ROW * FIRST],
    low: [i16; ROW * FIRST],
}

impl Default for Halves {
    fn default() -> Self {
        Halves { high: [0; ROW * FIRST], low: [0; ROW * FIRST] }
    }
}

/// How far before the block the samples have to begin, both ways.
pub(super) const fn before(luma: bool) -> i32 {
    if luma { 3 } else { 1 }
}

/// Predicts a block of luma or chroma. `from` begins [`before`] so many samples
/// to the left and above its first whole sample. `phase` is how far it is
/// behind that, in quarters of a sample of luma or eighths of chroma.
///
/// Up to 7 more columns are written than there are in the block.
pub(super) fn between(
    luma: bool,
    from: Block,
    phase: (usize, usize),
    (width, height): (usize, usize),
    first: &mut Halves,
    out: &mut Fine,
) {
    match luma {
        true => avx2::run(Between::<true> { from, phase, width, height, first, out }),
        false => avx2::run(Between::<false> { from, phase, width, height, first, out }),
    }
}

struct Between<'a, const LUMA: bool> {
    from: Block<'a>,
    phase: (usize, usize),
    width: usize,
    height: usize,
    first: &'a mut Halves,
    out: &'a mut Fine,
}

/// One of the filters of spec tables 8-11 and 8-12.
///
/// The negative factors add up to at least -24 and the positive ones to at most
/// 88, so for samples of 8 bits no sum of any of the terms leaves -6120 to
/// 22440.
trait Filter {
    const TAPS: usize;
    fn sum(s: [i16; 8]) -> i16;
}

struct Whole;
struct Luma<const PHASE: usize>;
struct Chroma<const PHASE: usize>;

impl Filter for Whole {
    const TAPS: usize = 1;

    #[inline(always)]
    fn sum(s: [i16; 8]) -> i16 {
        s[0] << 6
    }
}

impl<const PHASE: usize> Filter for Luma<PHASE> {
    const TAPS: usize = 8;

    #[inline(always)]
    fn sum(s: [i16; 8]) -> i16 {
        match PHASE {
            1 => 58 * s[3] + 17 * s[4] - 5 * (2 * s[2] + s[5]) + 4 * s[1] + s[6] - s[0],
            2 => 40 * (s[3] + s[4]) - 11 * (s[2] + s[5]) + 4 * (s[1] + s[6]) - (s[0] + s[7]),
            _ => 58 * s[4] + 17 * s[3] - 5 * (2 * s[5] + s[2]) + 4 * s[6] + s[1] - s[7],
        }
    }
}

impl<const PHASE: usize> Filter for Chroma<PHASE> {
    const TAPS: usize = 4;

    #[inline(always)]
    fn sum(s: [i16; 8]) -> i16 {
        // Those behind the middle are the ones before it the other way round.
        let [a, b, c, d] = if PHASE > 4 { [s[3], s[2], s[1], s[0]] } else { [s[0], s[1], s[2], s[3]] };
        match PHASE {
            1 | 7 => 58 * b + 10 * c - 2 * (a + d),
            2 | 6 => 54 * b + 16 * c - 2 * (2 * a + d),
            3 | 5 => 46 * b + 28 * c - 2 * (3 * a + 2 * d),
            _ => 36 * (b + c) - 4 * (a + d),
        }
    }
}

/// `W` samples from each of the places that a filter reads, `step` apart.
#[inline(always)]
fn taps<F: Filter, T, const W: usize>(from: &[T], step: usize) -> [&[T; W]; 8] {
    std::array::from_fn(|k| from[k.min(F::TAPS - 1) * step..].first_chunk().expect("the block lies inside"))
}

macro_rules! filtered {
    ($filter:ty, $taps:ident, $i:ident) => {
        <$filter>::sum([
            $taps[0][$i].into(),
            $taps[1][$i].into(),
            $taps[2][$i].into(),
            $taps[3][$i].into(),
            $taps[4][$i].into(),
            $taps[5][$i].into(),
            $taps[6][$i].into(),
            $taps[7][$i].into(),
        ])
    };
}

/// Filters `W` columns of samples, with the samples for a filter `step` apart.
#[inline(always)]
fn samples<F: Filter, const W: usize>(from: Block, step: usize, height: usize, out: &mut [i16]) {
    for y in 0..height {
        let taps = taps::<F, u8, W>(&from.samples[y * from.stride..], step);
        let out: &mut [i16; W] = out[y * ROW..].first_chunk_mut().expect("the block fits");
        for i in 0..W {
            out[i] = filtered!(F, taps, i) - BIAS;
        }
    }
}

/// The first of two filters, along the rows.
#[inline(always)]
fn halves<F: Filter, const W: usize>(from: Block, height: usize, x: usize, first: &mut Halves) {
    for y in 0..height {
        let taps = taps::<F, u8, W>(&from.samples[y * from.stride..], 1);
        let high: &mut [i16; W] = first.high[y * ROW + x..].first_chunk_mut().expect("the block fits");
        let low: &mut [i16; W] = first.low[y * ROW + x..].first_chunk_mut().expect("the block fits");
        for i in 0..W {
            let sum = filtered!(F, taps, i) - BIAS;
            high[i] = sum >> 6;
            low[i] = sum & 63;
        }
    }
}

/// The second one, down the columns. As the factors add up to 64, a bias that
/// was taken off before is taken off the result.
#[inline(always)]
fn joined<F: Filter, const W: usize>(first: &Halves, height: usize, x: usize, out: &mut [i16]) {
    for y in 0..height {
        let high = taps::<F, i16, W>(&first.high[y * ROW + x..], ROW);
        let low = taps::<F, i16, W>(&first.low[y * ROW + x..], ROW);
        let out: &mut [i16; W] = out[y * ROW..].first_chunk_mut().expect("the block fits");
        for i in 0..W {
            out[i] = filtered!(F, high, i) + (filtered!(F, low, i) >> 6);
        }
    }
}

/// Runs `$call` with the filter for a phase as the type `$filter`.
macro_rules! with_filter {
    ($luma:expr, $phase:expr, $filter:ident => $call:expr) => {
        match ($luma, $phase) {
            (_, 0) => { type $filter = Whole; $call }
            (true, 1) => { type $filter = Luma<1>; $call }
            (true, 2) => { type $filter = Luma<2>; $call }
            (true, _) => { type $filter = Luma<3>; $call }
            (false, 1) => { type $filter = Chroma<1>; $call }
            (false, 2) => { type $filter = Chroma<2>; $call }
            (false, 3) => { type $filter = Chroma<3>; $call }
            (false, 4) => { type $filter = Chroma<4>; $call }
            (false, 5) => { type $filter = Chroma<5>; $call }
            (false, 6) => { type $filter = Chroma<6>; $call }
            (false, _) => { type $filter = Chroma<7>; $call }
        }
    };
}

/// Runs `$call` for strips of 32 or 16 columns, and of 8 if that is enough at
/// the end, with their width as the constant `$w`.
macro_rules! in_strips {
    ($width:expr, |$x:ident, $w:ident| $call:expr) => {{
        let mut $x = 0;
        while $x < $width {
            if $width - $x >= 32 {
                const $w: usize = 32;
                $call;
                $x += 32;
            } else if $width - $x > 8 {
                const $w: usize = 16;
                $call;
                $x += 16;
            } else {
                const $w: usize = 8;
                $call;
                $x += 8;
            }
        }
    }};
}

impl<const LUMA: bool> Kernel for Between<'_, LUMA> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Between { from, phase: (across, down), width, height, first, out } = self;
        let before = before(LUMA) as usize;
        if down == 0 {
            let from = from.at(if across == 0 { before } else { 0 }, before);
            with_filter!(LUMA, across, F => {
                in_strips!(width, |x, W| samples::<F, W>(from.at(x, 0), 1, height, &mut out[x..]))
            });
        } else if across == 0 {
            let from = from.at(before, 0);
            with_filter!(LUMA, down, F => {
                in_strips!(width, |x, W| samples::<F, W>(from.at(x, 0), from.stride, height, &mut out[x..]))
            });
        } else {
            let rows = height + if LUMA { 7 } else { 3 };
            with_filter!(LUMA, across, F => {
                in_strips!(width, |x, W| halves::<F, W>(from.at(x, 0), rows, x, first))
            });
            with_filter!(LUMA, down, F => {
                in_strips!(width, |x, W| joined::<F, W>(first, height, x, &mut out[x..]))
            });
        }
    }
}

/// Rounds a prediction to samples, or the mean of two. `out` has `stride`
/// samples from one row to the next; up to 7 more columns are written than
/// there are in the block.
pub(super) fn round(fine: &Fine, other: Option<&Fine>, size: (usize, usize), out: &mut [u8], stride: usize) {
    avx2::run(Round { fine, other, size, out, stride });
}

struct Round<'a> {
    fine: &'a Fine,
    other: Option<&'a Fine>,
    size: (usize, usize),
    out: &'a mut [u8],
    stride: usize,
}

impl Kernel for Round<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Round { fine, other, size: (width, height), out, stride } = self;
        let mut wide = [0; ROW];
        for y in 0..height {
            let fine: &[i16; ROW] = fine[y * ROW..].first_chunk().expect("the block fits");
            if let Some(other) = other {
                let other: &[i16; ROW] = other[y * ROW..].first_chunk().expect("the block fits");
                in_strips!(width, |x, W| {
                    for i in x..x + W {
                        // Two times the bias after the shift.
                        wide[i] = ((fine[i] + other[i] + 64) >> 7) + 128;
                    }
                });
            } else {
                in_strips!(width, |x, W| {
                    for i in x..x + W {
                        wide[i] = (fine[i] + (BIAS + 32)) >> 6;
                    }
                });
            }
            let out = &mut out[y * stride..];
            in_strips!(width, |x, W| {
                narrow::<W>(wide[x..].first_chunk().expect("the block fits"), &mut out[x..]);
            });
        }
    }
}

/// Puts numbers back into the range of samples.
#[inline(always)]
fn narrow<const W: usize>(wide: &[i16; W], out: &mut [u8]) {
    let out: &mut [u8; W] = out.first_chunk_mut().expect("the block fits");
    for i in 0..W {
        out[i] = wide[i].clamp(0, 255) as u8;
    }
}

/// The same with a weight and an offset for each, spec 8.5.3.3.4.3.
pub(super) fn round_weighed(
    (fine, weight): (&Fine, Weight),
    other: Option<(&Fine, Weight)>,
    (width, height): (usize, usize),
    out: &mut [u8],
    stride: usize,
) {
    // What is one level in a prediction.
    let shift = u32::from(weight.log2_denom) + 6;
    let bias = i32::from(BIAS);
    for y in 0..height {
        let out = &mut out[y * stride..][..width];
        let row = &fine[y * ROW..][..width];
        if let Some((other, second)) = other {
            let offsets = (weight.offset + second.offset + 1) << shift;
            for ((out, &a), &b) in out.iter_mut().zip(row).zip(&other[y * ROW..]) {
                let sum = (i32::from(a) + bias) * weight.weight + (i32::from(b) + bias) * second.weight;
                *out = ((sum + offsets) >> (shift + 1)).clamp(0, 255) as u8;
            }
        } else {
            for (out, &a) in out.iter_mut().zip(row) {
                let scaled = ((i32::from(a) + bias) * weight.weight + (1 << (shift - 1))) >> shift;
                *out = (scaled + weight.offset).clamp(0, 255) as u8;
            }
        }
    }
}

/// The mean of two blocks of samples, halves rounded up.
pub(super) fn mean(a: Block, b: Block, size: (usize, usize), out: &mut [u8; ROW * ROW]) {
    avx2::run(Mean { a, b, size, out });
}

struct Mean<'a> {
    a: Block<'a>,
    b: Block<'a>,
    size: (usize, usize),
    out: &'a mut [u8; ROW * ROW],
}

impl Kernel for Mean<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Mean { a, b, size: (width, height), out } = self;
        for y in 0..height {
            in_strips!(width, |x, W| {
                let a: &[u8; W] = a.samples[y * a.stride + x..].first_chunk().expect("the block lies inside");
                let b: &[u8; W] = b.samples[y * b.stride + x..].first_chunk().expect("the block lies inside");
                average(a, b, out[y * ROW + x..].first_chunk_mut().expect("the block fits"));
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LUMA: [[i32; 8]; 4] = [
        [0, 0, 0, 64, 0, 0, 0, 0],
        [-1, 4, -10, 58, 17, -5, 1, 0],
        [-1, 4, -11, 40, 40, -11, 4, -1],
        [0, 1, -5, 17, 58, -10, 4, -1],
    ];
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

    /// Spec 8.5.3.3.3 as it stands there, for one sample.
    fn plain(at: impl Fn(i32, i32) -> i32, across: &[i32], down: &[i32]) -> i32 {
        let before = across.len() as i32 / 2 - 1;
        let along = |y: i32| -> i32 { across.iter().enumerate().map(|(i, f)| f * at(i as i32 - before, y)).sum() };
        let (whole_across, whole_down) = (across.contains(&64), down.contains(&64));
        let columns = |of: &dyn Fn(i32) -> i32| -> i32 {
            down.iter().enumerate().map(|(i, f)| f * of(i as i32 - before)).sum()
        };
        match (whole_across, whole_down) {
            (true, true) => at(0, 0) << 6,
            (false, true) => along(0),
            (true, false) => columns(&|y| at(0, y)),
            (false, false) => columns(&along) >> 6,
        }
    }

    #[test]
    fn filters_match_their_definition() {
        let stride = 96;
        // Extremes next to each other reach the ends of the range.
        let samples: Vec<u8> = (0..stride * 80u32 as usize)
            .map(|i| match i * 7919 % 13 {
                0..4 => 255,
                4..8 => 0,
                _ => (i * 31 % 251) as u8,
            })
            .collect();
        let (mut first, mut out) = (Halves::default(), [0; ROW * ROW]);
        for luma in [true, false] {
            let phases = if luma { 4 } else { 8 };
            for phase in 0..phases * phases {
                let (across, down) = (phase % phases, phase / phases);
                for (width, height) in [(8, 4), (4, 8), (12, 16), (24, 32), (64, 64)] {
                    between(luma, Block::new(&samples, stride), (across, down), (width, height), &mut first, &mut out);
                    let before = before(luma);
                    for (x, y) in (0..height).flat_map(|y| (0..width).map(move |x| (x, y))) {
                        let at = |dx: i32, dy: i32| {
                            let (x, y) = (x as i32 + before + dx, y as i32 + before + dy);
                            i32::from(samples[y as usize * stride + x as usize])
                        };
                        let expected = match luma {
                            true => plain(at, &LUMA[across], &LUMA[down]),
                            false => plain(at, &CHROMA[across], &CHROMA[down]),
                        };
                        assert_eq!(i32::from(out[y * ROW + x]) + i32::from(BIAS), expected, "{luma} {phase} {x} {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn rounding_matches_its_definition() {
        let numbers = |step: i32| -> Fine { std::array::from_fn(|i| ((i as i32 * step) % 28560 - 14312) as i16) };
        let (a, b) = (numbers(7919), numbers(104729));
        let (mut one, mut two, mut weighed) = (vec![0; ROW * ROW], vec![0; ROW * ROW], vec![0; ROW * ROW]);
        round(&a, None, (64, 64), &mut one, ROW);
        round(&a, Some(&b), (64, 64), &mut two, ROW);
        for i in 0..ROW * ROW {
            let (a, b) = (i32::from(a[i]) + 8192, i32::from(b[i]) + 8192);
            assert_eq!(i32::from(one[i]), ((a + 32) >> 6).clamp(0, 255));
            assert_eq!(i32::from(two[i]), ((a + b + 64) >> 7).clamp(0, 255));
        }
        // Weights that change nothing.
        let same = Weight { log2_denom: 5, weight: 32, offset: 0 };
        round_weighed((&a, same), None, (64, 64), &mut weighed, ROW);
        assert_eq!(weighed, one);
        round_weighed((&a, same), Some((&b, same)), (64, 64), &mut weighed, ROW);
        assert_eq!(weighed, two);
    }
}
