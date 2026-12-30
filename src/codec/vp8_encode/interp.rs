//! Predicting from other pictures (RFC 6386, section 18).
//!
//! The filters are those of the decoder. What differs is where the samples are:
//! an encoder reads each place many times, so the pictures here lie in one piece,
//! with a [`MARGIN`] that repeats the samples at the edges.

use super::search::Blocks;
use super::vectors::Vectors;
use crate::avx2::{self, Kernel};
use crate::codec::encode_common::plane::{Mv, Picture, Plane};
use crate::codec::vp8::inter::weigh;

/// What a picture has on each side of its luma, half of it in chroma. A vector
/// goes to the macroblock just outside at most, one that a part of a macroblock
/// takes over from its neighbour a macroblock further, and the filters read three
/// samples more.
pub const MARGIN: usize = 48;

/// The weights of six samples by the fraction in eighths (18.3).
const TAPS: [[i16; 6]; 8] = [
    [0, 0, 128, 0, 0, 0],
    [0, -6, 123, 12, -1, 0],
    [2, -11, 108, 36, -8, 1],
    [0, -9, 93, 50, -6, 0],
    [3, -16, 77, 77, -16, 3],
    [0, -6, 50, 93, -9, 0],
    [1, -8, 36, 108, -11, 2],
    [0, -1, 12, 123, -6, 0],
];

/// The first of the six samples is so many before the one at the place.
const BEFORE: usize = 2;

/// What a kernel works on: `from` starts [`BEFORE`] lines above the block and as
/// many samples to the left of it.
struct Area<'a> {
    to: &'a mut [u8],
    stride: usize,
    from: &'a [u8],
    from_stride: usize,
    high: usize,
}

struct Across<'a, const W: usize>(Area<'a>, &'static [i16; 6]);
struct Down<'a, const W: usize>(Area<'a>, &'static [i16; 6]);
struct Both<'a, const W: usize>(Area<'a>, [&'static [i16; 6]; 2]);

#[inline(always)]
fn samples<const W: usize>(line: &[u8]) -> &[u8; W] {
    line.first_chunk().expect("inside the margin")
}

#[inline(always)]
fn samples_mut<const W: usize>(line: &mut [u8]) -> &mut [u8; W] {
    line.first_chunk_mut().expect("there is room")
}

#[inline(always)]
fn across<const W: usize>(to: &mut [u8; W], line: &[u8], taps: &[i16; 6]) {
    let line = &line[..W + 5];
    weigh(to, std::array::from_fn(|tap| samples(&line[tap..])), taps);
}

impl<const W: usize> Kernel for Across<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Across(Area { to, stride, from, from_stride, high }, taps) = self;
        for y in 0..high {
            across::<W>(samples_mut(&mut to[y * stride..]), &from[(y + BEFORE) * from_stride..], taps);
        }
    }
}

impl<const W: usize> Kernel for Down<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Down(Area { to, stride, from, from_stride, high }, taps) = self;
        for y in 0..high {
            let lines = std::array::from_fn(|tap| samples(&from[(y + tap) * from_stride + BEFORE..]));
            weigh::<W>(samples_mut(&mut to[y * stride..]), lines, taps);
        }
    }
}

impl<const W: usize> Kernel for Both<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Both(Area { to, stride, from, from_stride, high }, taps) = self;
        let mut between = [[0; W]; 21];
        for (y, line) in between.iter_mut().enumerate().take(high + 5) {
            across::<W>(line, &from[y * from_stride..], taps[0]);
        }
        for y in 0..high {
            let lines: &[[u8; W]; 6] = between[y..].first_chunk().expect("five lines more");
            weigh::<W>(samples_mut(&mut to[y * stride..]), lines.each_ref(), taps[1]);
        }
    }
}

/// What is around a macroblock's place in another picture, at whole samples and
/// half a sample to the right of them, below, and both. The first line and column
/// are one sample before the place, and 18 of each are of use.
pub struct Surroundings([[[u8; 32]; 18]; 4]);

struct Fill<'a> {
    to: &'a mut [[[u8; 32]; 18]; 4],
    /// From [`BEFORE`] lines and samples before the first of them on.
    from: &'a [u8],
    stride: usize,
}

impl Kernel for Fill<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Fill { to: [whole, right, below, both], from, stride } = self;
        let taps = &TAPS[4];
        let mut lines = [[0; 32]; 18 + 5];
        for (line, from) in lines.iter_mut().zip(from.chunks(stride)) {
            across::<32>(line, from, taps);
        }
        right.copy_from_slice(&lines[BEFORE..][..18]);
        for (y, whole) in whole.iter_mut().enumerate() {
            *whole = *samples(&from[(y + BEFORE) * stride + BEFORE..]);
        }
        for (y, below) in below.iter_mut().enumerate() {
            weigh::<32>(below, std::array::from_fn(|tap| samples(&from[(y + tap) * stride + BEFORE..])), taps);
        }
        for (y, both) in both.iter_mut().enumerate() {
            weigh::<32>(both, std::array::from_fn(|tap| &lines[y + tap]), taps);
        }
    }
}

/// The mean of two macroblocks, block by block.
struct Mean<'a>([&'a [[u8; 32]; 16]; 2], [usize; 2], &'a mut Blocks);

impl Kernel for Mean<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Mean([a, b], [first, second], to) = self;
        for y in 0..16 {
            let (a, b): (&[u8; 16], &[u8; 16]) = (samples(&a[y][first & 3..]), samples(&b[y][second & 3..]));
            let mut mean = [0; 16];
            for x in 0..16 {
                mean[x] = ((u16::from(a[x]) + u16::from(b[x]) + 1) >> 1) as u8;
            }
            to[y % 4].as_chunks_mut::<4>().0[y / 4] = *mean.as_chunks().0.first_chunk().expect("four of four");
        }
    }
}

impl Surroundings {
    pub fn new() -> Box<Self> {
        Box::new(Surroundings([[[0; 32]; 18]; 4]))
    }

    /// Looks at the place `(x, y)` in whole samples.
    pub fn fill(&mut self, plane: &Plane, (x, y): (i32, i32)) {
        let first = 1 + BEFORE as i32;
        let from = &plane.samples[plane.offset(x - first, y - first)..];
        avx2::run(Fill { to: &mut self.0, from, stride: plane.stride });
    }

    /// About what a macroblock is that is less than a sample from the place, in
    /// quarters: exact at whole and half samples, and else the mean of the two next
    /// to it.
    #[inline]
    pub fn between(&self, (x, y): (i32, i32), to: &mut Blocks) {
        // In halves of a sample: which of the four that is in, and where.
        let there = |x: i32, y: i32| {
            let which = (x & 1 | (y & 1) << 1) as usize;
            let lines = self.0[which][((y >> 1) + 1) as usize..].first_chunk().expect("near the place");
            (lines, ((x >> 1) + 1) as usize)
        };
        let (left, up) = (x >> 1, y >> 1);
        let (odd, even) = (x & 1, y & 1);
        // Of the two diagonals the one with those that are filtered only once.
        let (a, b) = if odd & even == 1 && (left + up) & 1 == 0 {
            (there(left + 1, up), there(left, up + 1))
        } else {
            (there(left, up), there(left + odd, up + even))
        };
        avx2::run(Mean([a.0, b.0], [a.1, b.1], to));
    }
}

/// Predicts `W` by `high` samples, at most 16, from the place `(x, y)` in eighths of
/// a sample.
#[inline]
pub fn predict<const W: usize>(to: &mut [u8], stride: usize, plane: &Plane, (x, y): (i32, i32), high: usize) {
    let before = BEFORE as i32;
    let from = &plane.samples[plane.offset((x >> 3) - before, (y >> 3) - before)..];
    let area = Area { to, stride, from, from_stride: plane.stride, high };
    let (across, down) = ((x & 7) as usize, (y & 7) as usize);
    match (across, down) {
        (0, 0) => {
            for y in 0..high {
                let line = &from[(y + BEFORE) * plane.stride + BEFORE..];
                area.to[y * stride..][..W].copy_from_slice(&line[..W]);
            }
        }
        (_, 0) => avx2::run(Across::<W>(area, &TAPS[across])),
        (0, _) => avx2::run(Down::<W>(area, &TAPS[down])),
        _ => avx2::run(Both::<W>(area, [&TAPS[across], &TAPS[down]])),
    }
}

/// The luma of the macroblock at `(column, row)`, as 16 lines of 16.
pub fn predict_luma(to: &mut [[u8; 16]; 16], picture: &Picture, (column, row): (usize, usize), how: &Vectors) {
    let (x, y) = (8 * 16 * column as i32, 8 * 16 * row as i32);
    let plane = &picture.luma;
    let to = to.as_flattened_mut();
    let there = |mv: Mv, dx: usize, dy: usize| {
        (x + 8 * dx as i32 + 2 * i32::from(mv.x), y + 8 * dy as i32 + 2 * i32::from(mv.y))
    };
    match how {
        Vectors::One(mv) => predict::<16>(to, 16, plane, there(*mv, 0, 0), 16),
        Vectors::Several(parts, all) if parts.are_sixteenths() => {
            for (i, &mv) in all.iter().enumerate() {
                let (dx, dy) = (i % 4 * 4, i / 4 * 4);
                predict::<4>(&mut to[16 * dy + dx..], 16, plane, there(mv, dx, dy), 4);
            }
        }
        Vectors::Several(_, all) => {
            for (dx, dy) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
                predict::<8>(&mut to[16 * dy + dx..], 16, plane, there(all[dy + dx / 4], dx, dy), 8);
            }
        }
    }
}

/// Both planes of chroma, as eight lines with those of Cb to the left.
pub fn predict_chroma(to: &mut [[u8; 16]; 8], picture: &Picture, (column, row): (usize, usize), how: &Vectors) {
    let (x, y) = (8 * 8 * column as i32, 8 * 8 * row as i32);
    let to = to.as_flattened_mut();
    match how {
        // A chroma sample is two luma samples wide, so a quarter of a luma sample is
        // an eighth here.
        Vectors::One(mv) => {
            for (plane, from) in picture.chroma.iter().enumerate() {
                predict::<8>(&mut to[8 * plane..], 16, from, (x + i32::from(mv.x), y + i32::from(mv.y)), 8);
            }
        }
        Vectors::Several(_, all) => {
            for (dx, dy) in [(0, 0), (4, 0), (0, 4), (4, 4)] {
                // The mean of the vectors of the four luma blocks in the same place
                // (18.1).
                let first = 2 * dy + dx / 2;
                let four = [first, first + 1, first + 4, first + 5].map(|i| all[i]);
                let mean = |of: fn(&Mv) -> i16| {
                    let sum: i32 = four.iter().map(|mv| i32::from(of(mv))).sum();
                    (sum.abs() + 2) / 4 * sum.signum()
                };
                let there = (x + 8 * dx as i32 + mean(|mv| mv.x), y + 8 * dy as i32 + mean(|mv| mv.y));
                for (plane, from) in picture.chroma.iter().enumerate() {
                    predict::<4>(&mut to[16 * dy + 8 * plane + dx..], 16, from, there, 4);
                }
            }
        }
    }
}
