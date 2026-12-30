//! Prediction from another picture (spec 8.5.2), and the planes between its
//! samples that make searching fast.

use crate::avx2::{self, Kernel};
use crate::codec::encode_common::plane::Plane;
use crate::codec::vp9::tables::SUBPEL_FILTERS;

/// Rows or columns that the filters read before and after a block.
const BEFORE: usize = 3;
const AROUND: usize = 7;

/// Where a prediction goes and what it is made of. Positions are in sixteenths
/// of a sample of the plane.
pub(super) struct Motion<'a> {
    pub(super) plane: &'a Plane,
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) filter: u8,
    /// To be averaged with what is there already: the second one of two.
    pub(super) average: bool,
}

/// Predicts a block of `wide` by `high` samples.
pub(super) fn predict(out: &mut [u8], stride: usize, motion: Motion, wide: usize, high: usize) {
    match (wide, motion.average) {
        (4, false) => avx2::run(Prediction::<4, false> { out, stride, motion, high }),
        (4, true) => avx2::run(Prediction::<4, true> { out, stride, motion, high }),
        (8, false) => avx2::run(Prediction::<8, false> { out, stride, motion, high }),
        (8, true) => avx2::run(Prediction::<8, true> { out, stride, motion, high }),
        (16, false) => avx2::run(Prediction::<16, false> { out, stride, motion, high }),
        (16, true) => avx2::run(Prediction::<16, true> { out, stride, motion, high }),
        (32, false) => avx2::run(Prediction::<32, false> { out, stride, motion, high }),
        (32, true) => avx2::run(Prediction::<32, true> { out, stride, motion, high }),
        (_, false) => avx2::run(Prediction::<64, false> { out, stride, motion, high }),
        (_, true) => avx2::run(Prediction::<64, true> { out, stride, motion, high }),
    }
}

struct Prediction<'a, const W: usize, const AVERAGE: bool> {
    out: &'a mut [u8],
    stride: usize,
    motion: Motion<'a>,
    high: usize,
}

#[inline(always)]
fn at<const N: usize>(samples: &[u8], from: usize) -> &[u8; N] {
    samples[from..].first_chunk().expect("inside the plane")
}

/// One row: the sums of eight samples each, by their weights. The two weights
/// in the middle are never negative, and the others never add up to more than
/// 16 bits, so only the last two additions can go too far; and what is too large
/// becomes 255 in any case.
#[inline(always)]
fn weigh<const N: usize>(from: [&[u8; N]; 8], taps: &[i16; 8]) -> [u8; N] {
    let mut out = [0; N];
    for i in 0..N {
        let part = |t: usize| i16::from(from[t][i]).wrapping_mul(taps[t]);
        let outer = part(0).wrapping_add(part(1)).wrapping_add(part(2));
        let outer = outer.wrapping_add(part(5)).wrapping_add(part(6)).wrapping_add(part(7));
        let sum = outer.saturating_add(part(3)).saturating_add(part(4));
        out[i] = (sum.saturating_add(64) >> 7).clamp(0, 255) as u8;
    }
    out
}

#[inline(always)]
fn put<const N: usize, const AVERAGE: bool>(out: &mut [u8], new: &[u8; N]) {
    let out: &mut [u8; N] = out.first_chunk_mut().expect("a whole row");
    if AVERAGE {
        for (old, &new) in out.iter_mut().zip(new) {
            *old = ((u16::from(*old) + u16::from(new) + 1) >> 1) as u8;
        }
    } else {
        *out = *new;
    }
}

impl<const W: usize, const AVERAGE: bool> Kernel for Prediction<'_, W, AVERAGE> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Prediction { out, stride, motion, high } = self;
        let Motion { plane, x, y, filter, .. } = motion;
        let filters = &SUBPEL_FILTERS[usize::from(filter & 3)];
        let (across, down) = (&filters[(x & 15) as usize], &filters[(y & 15) as usize]);
        let start = plane.offset(x >> 4, y >> 4);
        let from = &plane.samples[..];
        match (x & 15 != 0, y & 15 != 0) {
            (false, false) => {
                for r in 0..high {
                    put::<W, AVERAGE>(&mut out[r * stride..], at(from, start + r * plane.stride));
                }
            }
            (true, false) => {
                for r in 0..high {
                    let row = start + r * plane.stride - BEFORE;
                    let new = weigh::<W>(std::array::from_fn(|t| at(from, row + t)), across);
                    put::<W, AVERAGE>(&mut out[r * stride..], &new);
                }
            }
            (false, true) => {
                for r in 0..high {
                    let row = start + r * plane.stride - BEFORE * plane.stride;
                    let new = weigh::<W>(std::array::from_fn(|t| at(from, row + t * plane.stride)), down);
                    put::<W, AVERAGE>(&mut out[r * stride..], &new);
                }
            }
            (true, true) => {
                let mut between = [[0u8; W]; 64 + AROUND];
                for (r, new) in between.iter_mut().enumerate().take(high + AROUND) {
                    let row = start + r * plane.stride - BEFORE * plane.stride - BEFORE;
                    *new = weigh::<W>(std::array::from_fn(|t| at(from, row + t)), across);
                }
                for r in 0..high {
                    let new = weigh::<W>(std::array::from_fn(|t| &between[r + t]), down);
                    put::<W, AVERAGE>(&mut out[r * stride..], &new);
                }
            }
        }
    }
}

/// How far into the margin there are samples between the others.
pub(super) const BETWEEN_MARGIN: usize = 88;

/// The luma of a picture half a sample further to the right, down, and both, as
/// the regular filter makes it.
pub(super) struct Halves(pub(super) [Plane; 3]);

/// Which of [`Halves`] a piece of work is to make.
pub(super) fn half_plane(from: &Plane, which: usize) -> Plane {
    let mut out = Plane::new(from.width, from.height, from.margin);
    let taps = &SUBPEL_FILTERS[0][8];
    let reach = from.margin - BETWEEN_MARGIN;
    let rows = reach..from.height + 2 * from.margin - reach;
    let stride = from.stride;
    // The rows that the filter reads are kept until the last one that does.
    let mut lines = vec![0u8; if which == 2 { stride * 8 } else { 0 }];
    let across = |y: usize, line: &mut [u8]| {
        let row = &from.samples[y * stride..][..stride];
        avx2::run(Line { out: &mut line[BEFORE..stride - 4], from: std::array::from_fn(|t| &row[t..]), taps });
    };
    if which == 2 {
        for t in 0..7 {
            let y = rows.start - BEFORE + t;
            across(y, &mut lines[y % 8 * stride..][..stride]);
        }
    }
    for y in rows {
        let line = &mut out.samples[y * stride..][..stride];
        match which {
            0 => across(y, line),
            1 => {
                let from = std::array::from_fn(|t| &from.samples[(y + t - BEFORE) * stride..][..stride]);
                avx2::run(Line { out: line, from, taps });
            }
            _ => {
                let last = y + 4;
                across(last, &mut lines[last % 8 * stride..][..stride]);
                let from = std::array::from_fn(|t| &lines[(y + t - BEFORE) % 8 * stride..][..stride]);
                avx2::run(Line { out: line, from, taps });
            }
        }
    }
    out
}

/// [`weigh`] for a line of any length.
struct Line<'a> {
    out: &'a mut [u8],
    from: [&'a [u8]; 8],
    taps: &'a [i16; 8],
}

impl Kernel for Line<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const N: usize = 32;
        let (blocks, rest) = self.out.as_chunks_mut::<N>();
        let done = blocks.len() * N;
        for (i, out) in blocks.iter_mut().enumerate() {
            *out = weigh::<N>(self.from.map(|from| at(from, i * N)), self.taps);
        }
        for (i, out) in rest.iter_mut().enumerate() {
            [*out] = weigh::<1>(self.from.map(|from| at(from, done + i)), self.taps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane() -> Plane {
        let mut plane = Plane::new(80, 72, 96);
        let mut state = 9u32;
        for y in 0..72 {
            for x in 0..80 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let at = plane.offset(x, y);
                // Black and white next to each other are the hardest case.
                plane.samples[at] = if x < 40 { (state >> 24) as u8 } else { ((state >> 24 & 1) * 255) as u8 };
            }
        }
        plane.extend(0..72);
        plane
    }

    /// By the formula of the standard, on numbers that have room for anything.
    fn plain(plane: &Plane, x: i32, y: i32, filter: u8) -> u8 {
        let taps = |fraction: i32| SUBPEL_FILTERS[usize::from(filter)][fraction as usize].map(i32::from);
        let round = |sum: i32| ((sum + 64) >> 7).clamp(0, 255);
        let row = |r: i32| {
            let sample = |t: i32| i32::from(plane.samples[plane.offset((x >> 4) + t - 3, r)]);
            round(taps(x & 15).iter().zip(0..).map(|(&tap, t)| tap * sample(t)).sum())
        };
        round(taps(y & 15).iter().zip(0..).map(|(&tap, t)| tap * row((y >> 4) + t - 3)).sum()) as u8
    }

    #[test]
    fn predictions_follow_the_formula() {
        let plane = plane();
        for (wide, high) in [(4, 4), (8, 16), (16, 8), (32, 32), (64, 64)] {
            for filter in 0..3 {
                for (x, y) in [(0, 0), (5, 0), (0, 11), (7, 9), (-33, 130), (1000, -300), (8, 8)] {
                    let mut out = vec![100; 64 * 64];
                    let motion = |average| Motion { plane: &plane, x, y, filter, average };
                    predict(&mut out, 64, motion(false), wide, high);
                    let mut both = vec![100; 64 * 64];
                    predict(&mut both, 64, motion(true), wide, high);
                    for (i, (&one, &both)) in out.iter().zip(&both).enumerate() {
                        let (r, c) = ((i / 64) as i32, (i % 64) as i32);
                        if c < wide as i32 && r < high as i32 {
                            assert_eq!(one, plain(&plane, x + 16 * c, y + 16 * r, filter), "{wide} {filter} {x} {y} {i}");
                            assert_eq!(u16::from(both), (101 + u16::from(one)) / 2);
                        } else {
                            assert_eq!((one, both), (100, 100));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn half_samples_are_what_a_prediction_gives() {
        let plane = plane();
        for (which, (x, y)) in [(8, 0), (0, 8), (8, 8)].into_iter().enumerate() {
            let half = half_plane(&plane, which);
            for (c, r) in [(0, 0), (79, 71), (-80, -80), (159, 151), (40, -7), (3, 60)] {
                let found = half.samples[half.offset(c, r)];
                assert_eq!(found, plain(&plane, 16 * c + x, 16 * r + y, 0), "{which}: {c} {r}");
            }
        }
    }
}
