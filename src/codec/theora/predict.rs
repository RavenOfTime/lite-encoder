//! Predicting blocks from another picture (7.9.1).
//!
//! A vector points at samples or in between them. In between, two samples are
//! averaged, never more: the one that is reached by rounding both parts of the
//! vector towards 0, and the one by rounding them away from it. Beyond its edges
//! a picture goes on with the samples at the edge.

use super::picture::Plane;
use super::syntax::{Vector, Vectors};

/// The samples to average: the first place, and how much further the second is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    whole: (i32, i32),
    rest: (i32, i32),
}

impl Step {
    /// `shifts` say how fine the vector is in this plane: 1 for halves of a
    /// sample, 2 for quarters.
    #[inline(always)]
    pub fn new(vector: Vector, shifts: (u32, u32)) -> Step {
        let split = |part: i8, shift: u32| {
            let size = i32::from(part).abs();
            let sign = i32::from(part).signum();
            ((size >> shift) * sign, i32::from(size & ((1 << shift) - 1) != 0) * sign)
        };
        let (x, y) = (split(vector.x, shifts.0), split(vector.y, shifts.1));
        Step { whole: (x.0, y.0), rest: (x.1, y.1) }
    }
}

/// The vector of a block of chroma: the mean of those of the blocks of luma in
/// the same place, rounded away from 0 (7.5.2).
#[inline(always)]
pub fn chroma_vector(vectors: &Vectors, (across, down): (u32, u32), (x, y): (usize, usize)) -> Vector {
    let first = 2 * y + x;
    let mean = |of: fn(&Vector) -> i8| {
        let mut sum = 0;
        for y in 0..1 << down {
            for x in 0..1 << across {
                sum += i32::from(of(&vectors[(first + 2 * y + x) & 3]));
            }
        }
        let shift = across + down;
        (((sum.abs() + (1 << shift >> 1)) >> shift) * sum.signum()) as i8
    };
    Vector { x: mean(|vector| vector.x), y: mean(|vector| vector.y) }
}

/// Eight lines of eight samples at `(x, y)`, and the distance between them.
#[inline(always)]
fn block<'a>(plane: &'a Plane, x: i32, y: i32, scratch: &'a mut [u8; 64]) -> (&'a [u8], usize) {
    let (width, height) = (plane.size.width(), plane.size.height());
    if x >= 0 && y >= 0 && x as usize + 8 <= width && y as usize + 8 <= height {
        let (samples, lines) = plane.lines_from(y as usize);
        if lines >= 8 {
            return (&samples[x as usize..], width);
        }
    }
    gather(plane, x, y, scratch);
    (scratch, 8)
}

/// The same line by line, beyond the edges as well.
#[inline(never)]
fn gather(plane: &Plane, x: i32, y: i32, scratch: &mut [u8; 64]) {
    let (width, height) = (plane.size.width() as i32, plane.size.height() as i32);
    for (y, out) in (y..).zip(scratch.as_chunks_mut::<8>().0) {
        let line = plane.line(y.clamp(0, height - 1) as usize);
        if x >= 0 && x + 8 <= width {
            out.copy_from_slice(&line[x as usize..x as usize + 8]);
        } else {
            for (x, out) in (x..).zip(out) {
                *out = line[x.clamp(0, width - 1) as usize];
            }
        }
    }
}

/// Predicts the block at `(x, y)`, which goes to the start of `to`.
#[inline(always)]
pub fn predict(to: &mut [u8], stride: usize, plane: &Plane, (x, y): (i32, i32), step: Step) {
    let (x, y) = (x + step.whole.0, y + step.whole.1);
    let mut scratch = [0; 64];
    let (first, from) = block(plane, x, y, &mut scratch);
    // Places are counted here: iterators over lines would divide to find how many.
    let (to, first) = (&mut to[..7 * stride + 8], &first[..7 * from + 8]);
    if step.rest == (0, 0) {
        for line in 0..8 {
            to[line * stride..][..8].copy_from_slice(&first[line * from..][..8]);
        }
        return;
    }
    let mut scratch = [0; 64];
    let (second, second_from) = block(plane, x + step.rest.0, y + step.rest.1, &mut scratch);
    let second = &second[..7 * second_from + 8];
    for line in 0..8 {
        let to = &mut to[line * stride..][..8];
        let (first, second) = (&first[line * from..][..8], &second[line * second_from..][..8]);
        for ((to, &a), &b) in to.iter_mut().zip(first).zip(second) {
            *to = (a & b) + ((a ^ b) >> 1);
        }
    }
}
