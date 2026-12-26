//! Making a prediction out of a block of another picture: ITU-T H.262, 7.6.4
//! and 7.6.7.

use super::picture::{Room, Source};

/// Half samples to the right and down.
pub type Vector = [i32; 2];

/// A block of the picture that is being decoded.
pub struct Target<'a> {
    /// From its first sample on.
    pub samples: &'a mut [u8],
    /// How far it is from one of its lines to the next.
    pub stride: usize,
    /// 16 or 8 across, and 16, 8 or 4 down.
    pub size: (usize, usize),
}

/// Predicts one block of one plane. `at` is where it lies in `source`, `stride`
/// how many samples a line of the plane has. With `is_second` the result is the
/// mean of this prediction and what is in `target` already.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn predict(
    target: Target,
    source: &impl Source,
    plane: usize,
    stride: usize,
    at: (usize, usize),
    vector: Vector,
    is_second: bool,
    room: &mut Room,
) {
    let (width, height) = target.size;
    let (half_x, half_y) = (vector[0] & 1 != 0, vector[1] & 1 != 0);
    let from = (at.0 as i32 + (vector[0] >> 1), at.1 as i32 + (vector[1] >> 1));
    let size = (width + usize::from(half_x), height + usize::from(half_y));
    let (block, step) = source.block(plane, stride, from, size, room);
    let (to, to_step) = (target.samples, target.stride);
    match (width, is_second) {
        (16, false) => by_half::<16, false>(to, to_step, block, step, height, half_x, half_y),
        (16, true) => by_half::<16, true>(to, to_step, block, step, height, half_x, half_y),
        (_, false) => by_half::<8, false>(to, to_step, block, step, height, half_x, half_y),
        (_, true) => by_half::<8, true>(to, to_step, block, step, height, half_x, half_y),
    }
}

fn by_half<const WIDTH: usize, const SECOND: bool>(
    to: &mut [u8],
    to_step: usize,
    from: &[u8],
    step: usize,
    height: usize,
    half_x: bool,
    half_y: bool,
) {
    // The last line can end before its step does.
    let lines = to.chunks_mut(to_step).take(height);
    let row = |line: usize, dx: usize| -> &[u8; WIDTH] {
        from[line * step + dx..].first_chunk().expect("the block is as large as was asked for")
    };
    match (half_x, half_y) {
        (false, false) => put::<WIDTH, SECOND>(lines, |y| *row(y, 0)),
        (true, false) => put::<WIDTH, SECOND>(lines, |y| mean(row(y, 0), row(y, 1))),
        (false, true) => put::<WIDTH, SECOND>(lines, |y| mean(row(y, 0), row(y + 1, 0))),
        (true, true) => put::<WIDTH, SECOND>(lines, |y| {
            let (a, b, c, d) = (row(y, 0), row(y, 1), row(y + 1, 0), row(y + 1, 1));
            std::array::from_fn(|x| {
                let sum = u16::from(a[x]) + u16::from(b[x]) + u16::from(c[x]) + u16::from(d[x]);
                ((sum + 2) >> 2) as u8
            })
        }),
    }
}

/// Fills each line with what `samples` gives for its number.
#[inline(always)]
fn put<'a, const WIDTH: usize, const SECOND: bool>(
    lines: impl Iterator<Item = &'a mut [u8]>,
    samples: impl Fn(usize) -> [u8; WIDTH],
) {
    for (y, line) in lines.enumerate() {
        let Some(line) = line.first_chunk_mut::<WIDTH>() else { return };
        let new = samples(y);
        *line = if SECOND { mean(line, &new) } else { new };
    }
}

/// The mean of each pair, a half rounded up.
#[inline(always)]
fn mean<const WIDTH: usize>(a: &[u8; WIDTH], b: &[u8; WIDTH]) -> [u8; WIDTH] {
    std::array::from_fn(|x| ((u16::from(a[x]) + u16::from(b[x]) + 1) >> 1) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Samples without any order.
    fn noise(seed: u32, count: usize) -> Vec<u8> {
        let mut state = seed;
        std::iter::repeat_with(|| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .take(count)
        .collect()
    }

    fn check<const WIDTH: usize>(height: usize) {
        const STEP: usize = 40;
        let from = noise(1, 17 * STEP + 17);
        let at = |x: usize, y: usize| u32::from(from[y * STEP + x]);
        for (half_x, half_y) in [(false, false), (true, false), (false, true), (true, true)] {
            let (dx, dy) = (usize::from(half_x), usize::from(half_y));
            // Averaging the same sample again changes nothing in these.
            let single = |x: usize, y: usize| match dx + dy {
                2 => (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1) + 2) / 4,
                _ => (at(x, y) + at(x + dx, y + dy)).div_ceil(2),
            };
            let before = noise(2, height * 20);
            let mut first = before.clone();
            by_half::<WIDTH, false>(&mut first, 20, &from, STEP, height, half_x, half_y);
            let mut second = before.clone();
            by_half::<WIDTH, true>(&mut second, 20, &from, STEP, height, half_x, half_y);
            for (i, &old) in before.iter().enumerate() {
                let (x, y) = (i % 20, i / 20);
                if x < WIDTH {
                    assert_eq!(u32::from(first[i]), single(x, y));
                    let mean = (u32::from(old) + single(x, y)).div_ceil(2);
                    assert_eq!(u32::from(second[i]), mean);
                } else {
                    assert_eq!((first[i], second[i]), (old, old));
                }
            }
        }
    }

    #[test]
    fn half_samples_are_means_rounded_up() {
        check::<16>(16);
        check::<16>(8);
        check::<8>(8);
        check::<8>(4);
    }
}
