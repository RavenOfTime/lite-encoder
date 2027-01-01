//! The samples a macroblock is predicted with, 7.6.4 and 7.6.7.

use super::blocks::Samples;
use super::search::{Vector, View};
use crate::avx2::{self, Kernel};
use crate::codec::encode_common::cost::average;
use crate::codec::encode_common::plane::Picture;
use crate::codec::mpeg2::tables::kind::{BACKWARD, FORWARD, INTRA};

pub const BOTH: u8 = FORWARD | BACKWARD;

/// Where a macroblock comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Motion {
    /// `FORWARD`, `BACKWARD` or both.
    pub directions: u8,
    /// Whether each field has a vector of its own.
    pub has_fields: bool,
    /// By direction, and then by the field of the macroblock. Without fields, both
    /// are the same. Down, those of fields count lines of a field.
    pub vectors: [[Vector; 2]; 2],
    /// Whether a field comes from the lower one of the other picture.
    pub is_lower: [[bool; 2]; 2],
}

impl Motion {
    pub const INTRA: Self = Self::whole(INTRA, [[0; 2]; 2]);

    /// One vector for all lines.
    pub const fn whole(directions: u8, [forward, backward]: [Vector; 2]) -> Self {
        let vectors = [[forward; 2], [backward; 2]];
        Self { directions, has_fields: false, vectors, is_lower: [[false; 2]; 2] }
    }

    pub fn has(&self, direction: usize) -> bool {
        self.directions & FORWARD << direction != 0
    }
}

/// Copies the samples of a macroblock of a picture.
pub fn load(picture: &Picture, (x, row): (usize, usize), blocks: usize, out: &mut Samples) {
    let (luma, chroma) = out.split_at_mut(16);
    let from = picture.luma.block(16 * x as i32, 16 * row as i32);
    for (y, line) in luma.iter_mut().enumerate() {
        *line = *from.row::<16>(y);
    }
    let lines = 4 * blocks - 16;
    let [cb, cr] = picture.chroma.each_ref().map(|plane| plane.block(8 * x as i32, (lines * row) as i32));
    for (y, line) in chroma[..lines].iter_mut().enumerate() {
        line[..8].copy_from_slice(cb.row::<8>(y));
        line[8..].copy_from_slice(cr.row::<8>(y));
    }
}

/// Predicts a macroblock from one picture, or with the mean of two.
pub fn compensate_all(from: [&Picture; 2], motion: &Motion, place: (usize, usize), blocks: usize, out: &mut Samples) {
    let mut is_second = false;
    for (direction, from) in from.into_iter().enumerate().filter(|&(direction, _)| motion.has(direction)) {
        let vectors = motion.vectors[direction];
        if motion.has_fields {
            for (field, vector) in vectors.into_iter().enumerate() {
                let lines = Lines::Field { to: field, from: motion.is_lower[direction][field].into() };
                put_moved(from, vector, place, lines, blocks, is_second, out);
            }
        } else {
            put_moved(from, vectors[0], place, Lines::All, blocks, is_second, out);
        }
        is_second = true;
    }
}

/// Predicts a macroblock.
pub fn compensate(from: &Picture, vector: Vector, place: (usize, usize), blocks: usize, out: &mut Samples) {
    put_moved(from, vector, place, Lines::All, blocks, false, out);
}

/// Which lines of a macroblock are predicted from which ones of a picture.
#[derive(Clone, Copy)]
enum Lines {
    All,
    /// Every other one: 0 for the upper field, 1 for the lower one.
    Field { to: usize, from: usize },
}

/// Sets a macroblock to what is at another place, or to the mean of that and what
/// is there if it is the second one.
fn put_moved(
    from: &Picture,
    vector: Vector,
    (x, row): (usize, usize),
    lines: Lines,
    blocks: usize,
    is_second: bool,
    out: &mut Samples,
) {
    let (luma, chroma) = out.split_at_mut(16);
    let (to, first, step) = match lines {
        Lines::All => (0, 0, 1),
        Lines::Field { to, from } => (to, from, 2),
    };
    let chroma_lines = 4 * blocks - 16;
    // Rounded towards zero, 7.6.3.7.
    let half = [vector[0] / 2, if chroma_lines == 16 { vector[1] } else { vector[1] / 2 }];
    let view = |plane, (x, y): (usize, usize)| {
        let view = View::new(plane, x as i32, (y + first) as i32);
        View { stride: step * view.stride, ..view }
    };
    let halves = |vector: Vector| vector.map(|part| part & 1 != 0);
    let samples = view(&from.luma, (16 * x, 16 * row));
    let movement = Move::<16> {
        to: &mut luma.as_flattened_mut()[16 * to..],
        step: 16 * step,
        lines: 16 / step,
        from: samples.from(vector.map(|part| part >> 1)),
        stride: samples.stride,
        halves: halves(vector),
        is_second,
    };
    avx2::run(movement);
    for (i, plane) in from.chroma.iter().enumerate() {
        let samples = view(plane, (8 * x, chroma_lines * row));
        let movement = Move::<8> {
            to: &mut chroma.as_flattened_mut()[16 * to + 8 * i..],
            step: 16 * step,
            lines: chroma_lines / step,
            from: samples.from(half.map(|part| part >> 1)),
            stride: samples.stride,
            halves: halves(half),
            is_second,
        };
        avx2::run(movement);
    }
}

/// The mean of two predictions.
pub struct Mean<'a>(pub &'a Samples, pub &'a Samples, pub &'a mut Samples);

impl Kernel for Mean<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let pairs = self.0.as_flattened().as_chunks::<32>().0.iter().zip(self.1.as_flattened().as_chunks().0);
        for (out, (a, b)) in self.2.as_flattened_mut().as_chunks_mut().0.iter_mut().zip(pairs) {
            average::<32>(a, b, out);
        }
    }
}

/// A block to predict from samples of another picture.
struct Move<'a, const WIDTH: usize> {
    to: &'a mut [u8],
    /// From one line of the block to the next.
    step: usize,
    lines: usize,
    from: &'a [u8],
    stride: usize,
    /// Whether it lies half a sample to the right and down.
    halves: [bool; 2],
    is_second: bool,
}

impl<const WIDTH: usize> Kernel for Move<'_, WIDTH> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        if self.is_second { self.put::<true>() } else { self.put::<false>() }
    }
}

impl<const WIDTH: usize> Move<'_, WIDTH> {
    #[inline(always)]
    fn put<const SECOND: bool>(self) {
        let Self { to, step, lines, from, stride, halves, .. } = self;
        let row = |line: usize, dx: usize| -> &[u8; WIDTH] {
            from[line * stride + dx..].first_chunk().expect("the block lies in the picture")
        };
        // The last line can end before its step does.
        for (y, line) in to.chunks_mut(step).take(lines).enumerate() {
            let Some(line) = line.first_chunk_mut::<WIDTH>() else { return };
            let new = match halves {
                [false, false] => *row(y, 0),
                [true, false] => mean(row(y, 0), row(y, 1)),
                [false, true] => mean(row(y, 0), row(y + 1, 0)),
                [true, true] => {
                    let (a, b, c, d) = (row(y, 0), row(y, 1), row(y + 1, 0), row(y + 1, 1));
                    std::array::from_fn(|x| {
                        let sum = u16::from(a[x]) + u16::from(b[x]) + u16::from(c[x]) + u16::from(d[x]);
                        ((sum + 2) >> 2) as u8
                    })
                }
            };
            *line = if SECOND { mean(line, &new) } else { new };
        }
    }
}

/// The mean of each pair, a half rounded up.
#[inline(always)]
fn mean<const WIDTH: usize>(a: &[u8; WIDTH], b: &[u8; WIDTH]) -> [u8; WIDTH] {
    std::array::from_fn(|x| ((u16::from(a[x]) + u16::from(b[x]) + 1) >> 1) as u8)
}
