//! Making a prediction out of a block of another picture: ISO/IEC 14496-2,
//! 7.5.2 and 7.5.9.1, and quarter samples.

use super::header::QuarterChroma;
use super::picture::{Lines, Room, LARGEST};
use crate::avx2::{self, Kernel};

/// Steps of half or quarter samples, to the right and down.
pub type Vector = [i16; 2];

/// A block of the picture that is being decoded.
pub struct Target<'a> {
    /// From its first sample on.
    pub samples: &'a mut [u8],
    /// How far it is from one of its lines to the next.
    pub stride: usize,
    /// 16 or 8 across, and as many or half as many down.
    pub size: (usize, usize),
}

/// How a prediction is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Way {
    /// Whether vectors for luma count quarter samples.
    pub is_quarter: bool,
    /// What becomes of those for chroma.
    pub chroma: QuarterChroma,
    /// Whether results between samples are rounded down.
    pub rounds_down: bool,
    /// The result becomes the mean of this prediction and what is there
    /// already.
    pub is_second: bool,
}

/// Predicts one block of one plane from a place in half samples.
#[inline(always)]
pub fn predict_half(
    target: Target,
    source: Lines,
    plane: usize,
    at: (usize, usize),
    vector: [i32; 2],
    way: Way,
    room: &mut Room,
) {
    let (width, height) = target.size;
    let (half_x, half_y) = (vector[0] & 1 != 0, vector[1] & 1 != 0);
    let from = (at.0 as i32 + (vector[0] >> 1), at.1 as i32 + (vector[1] >> 1));
    let size = (width + usize::from(half_x), height + usize::from(half_y));
    let (from, step) = source.block(plane, from, size, room);
    let halves = Halves { to: target.samples, to_step: target.stride, from, step, height };
    match (width, way.is_second, way.rounds_down) {
        (16, false, false) => halves.put::<16, false, false>(half_x, half_y),
        (16, false, true) => halves.put::<16, false, true>(half_x, half_y),
        (16, true, _) => halves.put::<16, true, false>(half_x, half_y),
        (_, false, false) => halves.put::<8, false, false>(half_x, half_y),
        (_, false, true) => halves.put::<8, false, true>(half_x, half_y),
        (_, true, _) => halves.put::<8, true, false>(half_x, half_y),
    }
}

struct Halves<'a> {
    to: &'a mut [u8],
    to_step: usize,
    from: &'a [u8],
    step: usize,
    height: usize,
}

impl Halves<'_> {
    /// `DOWN` only comes without `SECOND`: B pictures always round up.
    fn put<const WIDTH: usize, const SECOND: bool, const DOWN: bool>(
        self,
        half_x: bool,
        half_y: bool,
    ) {
        let Self { to, to_step, from, step, height } = self;
        // The last line can end before its step does.
        let lines = to.chunks_mut(to_step).take(height);
        let row = |line: usize, dx: usize| -> &[u8; WIDTH] {
            from[line * step + dx..].first_chunk().expect("the block is as large as was asked for")
        };
        match (half_x, half_y) {
            (false, false) => put_lines::<WIDTH, SECOND>(lines, |y| *row(y, 0)),
            (true, false) => {
                put_lines::<WIDTH, SECOND>(lines, |y| mean::<WIDTH, DOWN>(row(y, 0), row(y, 1)));
            }
            (false, true) => {
                put_lines::<WIDTH, SECOND>(lines, |y| mean::<WIDTH, DOWN>(row(y, 0), row(y + 1, 0)));
            }
            (true, true) => put_lines::<WIDTH, SECOND>(lines, |y| {
                let (a, b, c, d) = (row(y, 0), row(y, 1), row(y + 1, 0), row(y + 1, 1));
                let half = 2 - u16::from(DOWN);
                std::array::from_fn(|x| {
                    let sum = u16::from(a[x]) + u16::from(b[x]) + u16::from(c[x]) + u16::from(d[x]);
                    ((sum + half) >> 2) as u8
                })
            }),
        }
    }
}

/// Fills each line with what `samples` gives for its number.
#[inline(always)]
fn put_lines<'a, const WIDTH: usize, const SECOND: bool>(
    lines: impl Iterator<Item = &'a mut [u8]>,
    samples: impl Fn(usize) -> [u8; WIDTH],
) {
    for (y, line) in lines.enumerate() {
        let Some(line) = line.first_chunk_mut::<WIDTH>() else { return };
        let new = samples(y);
        *line = if SECOND { mean::<WIDTH, false>(line, &new) } else { new };
    }
}

/// The mean of each pair, a half rounded up or `DOWN`.
#[inline(always)]
fn mean<const WIDTH: usize, const DOWN: bool>(a: &[u8; WIDTH], b: &[u8; WIDTH]) -> [u8; WIDTH] {
    let half = u16::from(!DOWN);
    std::array::from_fn(|x| ((u16::from(a[x]) + u16::from(b[x]) + half) >> 1) as u8)
}

/// Predicts a block of luma from a place in quarter samples.
#[inline(always)]
pub fn predict_quarter(
    target: Target,
    source: Lines,
    at: (usize, usize),
    vector: [i32; 2],
    way: Way,
    room: &mut Room,
) {
    let (parts_x, parts_y) = ((vector[0] & 3) as usize, (vector[1] & 3) as usize);
    if parts_x | parts_y == 0 {
        let whole = [vector[0] >> 1, vector[1] >> 1];
        return predict_half(target, source, 0, at, whole, way, room);
    }
    let (width, height) = target.size;
    let from = (at.0 as i32 + (vector[0] >> 2), at.1 as i32 + (vector[1] >> 2));
    let size = (width + usize::from(parts_x > 0), height + usize::from(parts_y > 0));
    let (from, step) = source.block(0, from, size, room);
    let (to, to_step) = (target.samples, target.stride);
    let quarters = Quarters { to, to_step, from, step, height, parts_x, parts_y };
    match (width, way.is_second, way.rounds_down) {
        (16, false, false) => avx2::run(Filter::<16, false, false>(quarters)),
        (16, false, true) => avx2::run(Filter::<16, false, true>(quarters)),
        (16, true, _) => avx2::run(Filter::<16, true, false>(quarters)),
        (_, false, false) => avx2::run(Filter::<8, false, false>(quarters)),
        (_, false, true) => avx2::run(Filter::<8, false, true>(quarters)),
        (_, true, _) => avx2::run(Filter::<8, true, false>(quarters)),
    }
}

struct Quarters<'a> {
    to: &'a mut [u8],
    to_step: usize,
    from: &'a [u8],
    step: usize,
    height: usize,
    /// Quarters of a sample to the right and down, 0 to 3.
    parts_x: usize,
    parts_y: usize,
}

struct Filter<'a, const WIDTH: usize, const SECOND: bool, const DOWN: bool>(Quarters<'a>);

impl<const WIDTH: usize, const SECOND: bool, const DOWN: bool> Kernel
    for Filter<'_, WIDTH, SECOND, DOWN>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Quarters { to, to_step, from, step, height, parts_x, parts_y } = self.0;
        let lines = height + usize::from(parts_y > 0);
        let mut across = [[0; WIDTH]; LARGEST];
        for (y, out) in across.iter_mut().enumerate().take(lines) {
            let line = &from[y * step..];
            *out = if parts_x == 0 {
                *line.first_chunk().expect("the block is as large as was asked for")
            } else {
                filter_across::<WIDTH, DOWN>(line, parts_x)
            };
        }
        let lines = to.chunks_mut(to_step).take(height);
        if parts_y == 0 {
            return put_lines::<WIDTH, SECOND>(lines, |y| across[y]);
        }
        put_lines::<WIDTH, SECOND>(lines, |y| {
            // Beyond its edges the block is mirrored.
            let row = |line: usize| &across[mirrored(line, height)];
            let half = filter::<WIDTH, DOWN>([
                row(y),
                row(y + 1),
                row(y + 2),
                row(y + 3),
                row(y + 4),
                row(y + 5),
                row(y + 6),
                row(y + 7),
            ]);
            match parts_y {
                1 => mean::<WIDTH, DOWN>(&across[y], &half),
                2 => half,
                _ => mean::<WIDTH, DOWN>(&across[y + 1], &half),
            }
        });
    }
}

/// Which of the samples 0 to `size` stands for number `index` - 3.
#[inline(always)]
fn mirrored(index: usize, size: usize) -> usize {
    if index < 3 {
        2 - index
    } else if index > size + 3 {
        2 * size + 4 - index
    } else {
        index - 3
    }
}

/// One line at `parts` quarters of a sample to the right.
#[inline(always)]
fn filter_across<const WIDTH: usize, const DOWN: bool>(line: &[u8], parts: usize) -> [u8; WIDTH] {
    let mut wide = [0; LARGEST + 6];
    wide[3..4 + WIDTH].copy_from_slice(&line[..=WIDTH]);
    for i in 0..3 {
        wide[i] = line[2 - i];
        wide[4 + WIDTH + i] = line[WIDTH - i];
    }
    let from = |i: usize| -> &[u8; WIDTH] { wide[i..].first_chunk().expect("it has 23 samples") };
    let half = filter::<WIDTH, DOWN>([
        from(0),
        from(1),
        from(2),
        from(3),
        from(4),
        from(5),
        from(6),
        from(7),
    ]);
    match parts {
        1 => mean::<WIDTH, DOWN>(from(3), &half),
        2 => half,
        _ => mean::<WIDTH, DOWN>(from(4), &half),
    }
}

/// The samples in the middle between those of the fourth and the fifth line.
#[inline(always)]
fn filter<const WIDTH: usize, const DOWN: bool>(from: [&[u8; WIDTH]; 8]) -> [u8; WIDTH] {
    let half = 16 - i16::from(DOWN);
    std::array::from_fn(|x| {
        let pair = |i: usize| i16::from(from[i][x]) + i16::from(from[7 - i][x]);
        let sum = 20 * pair(3) - 6 * pair(2) + 3 * pair(1) - pair(0);
        ((sum + half) >> 5).clamp(0, 255) as u8
    })
}

impl Way {
    /// The chroma vector in half samples for a macroblock with one vector.
    #[inline(always)]
    pub fn chroma(&self, vector: [i32; 2]) -> [i32; 2] {
        const LATE: [u8; 8] = [0, 0, 1, 1, 1, 1, 1, 2];
        vector.map(|part| match (self.is_quarter, self.chroma) {
            (false, _) => chroma_of(part),
            (true, QuarterChroma::Usual) => chroma_of(part / 2),
            (true, QuarterChroma::Early) => chroma_of(part >> 1 | part & 1),
            (true, QuarterChroma::Late) => {
                2 * (part >> 3) + i32::from(LATE[part as usize & 7])
            }
        })
    }

    /// The same for a macroblock with four.
    #[inline(always)]
    pub fn chroma_of_four(&self, vectors: &[Vector; 4]) -> [i32; 2] {
        // Sixteenths of a sample that become half samples, table 7-7.
        const HALVES: [u8; 16] = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2];
        std::array::from_fn(|i| {
            let halves = |vector: &Vector| i32::from(vector[i]) / if self.is_quarter { 2 } else { 1 };
            let sum: i32 = vectors.iter().map(halves).sum();
            (sum >> 4) * 2 + i32::from(HALVES[sum as usize & 15])
        })
    }

    /// The same for one field.
    #[inline(always)]
    pub fn chroma_of_field(&self, vector: [i32; 2]) -> [i32; 2] {
        let [x, y] = vector;
        if self.is_quarter { [chroma_of(x / 2), chroma_of(y >> 1)] } else { vector.map(chroma_of) }
    }
}

/// A chroma vector in half samples from a luma vector in half samples: whatever
/// lies between two half samples becomes one, table 7-10.
#[inline(always)]
pub fn chroma_of(luma: i32) -> i32 {
    luma >> 1 | luma & 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_vectors_come_from_quarter_samples_in_three_ways() {
        let of = |chroma: QuarterChroma| {
            let way = Way { is_quarter: true, chroma, ..Way::default() };
            [-9, -8, -7, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|part| way.chroma([part, 0])[0])
        };
        assert_eq!(of(QuarterChroma::Usual), [-2, -2, -1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]);
        assert_eq!(of(QuarterChroma::Early), [-3, -2, -1, -1, 0, 1, 1, 1, 1, 1, 1, 1, 2, 3]);
        assert_eq!(of(QuarterChroma::Late), [-2, -2, -2, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2]);
    }

    #[test]
    fn four_vectors_make_one_for_chroma() {
        let way = Way::default();
        let of = |sum: i16| way.chroma_of_four(&[[sum, 0], [0, 0], [0, 0], [0, -sum]]);
        let expected = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2];
        for (sum, expected) in expected.into_iter().enumerate() {
            assert_eq!(of(sum as i16), [expected, -expected], "{sum}");
        }
    }
}
