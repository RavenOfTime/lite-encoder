//! Making a prediction out of a block of another picture: ISO/IEC 14496-2,
//! 7.5.2 and 7.5.9.1, and quarter samples.

use super::header::QuarterChroma;
use super::picture::{Found, Lines, Room, LARGEST};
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

/// A block of another picture at a place in half samples. It is the same for Cb
/// and Cr.
pub struct HalfBlock<'a> {
    source: Lines<'a>,
    place: Found,
    from: (i32, i32),
    /// With the samples that are needed beyond the block.
    size: (usize, usize),
    half_x: bool,
    half_y: bool,
}

impl<'a> HalfBlock<'a> {
    /// The block of `size` that is `vector` away from `at`.
    #[inline(always)]
    pub fn new(
        source: Lines<'a>,
        plane: usize,
        at: (usize, usize),
        size: (usize, usize),
        vector: [i32; 2],
    ) -> Self {
        let (half_x, half_y) = (vector[0] & 1 != 0, vector[1] & 1 != 0);
        let from = (at.0 as i32 + (vector[0] >> 1), at.1 as i32 + (vector[1] >> 1));
        let size = (size.0 + usize::from(half_x), size.1 + usize::from(half_y));
        Self { source, place: source.find(plane, from, size), from, size, half_x, half_y }
    }

    /// Predicts `target` from it.
    #[inline(always)]
    pub fn predict(&self, target: Target, plane: usize, way: Way, room: &mut Room) {
        let (from, step) = self.source.block(plane, self.place, self.from, self.size, room);
        put_halves(target, from, step, [self.half_x, self.half_y], way);
    }
}

/// Predicts `target` from the block at the start of `from`, or from half a
/// sample to the right or below that.
#[inline(always)]
pub fn put_halves(target: Target, from: &[u8], step: usize, half: [bool; 2], way: Way) {
    let (width, height) = target.size;
    let halves = Halves { to: target.samples, to_step: target.stride, from, step, height };
    let [half_x, half_y] = half;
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
    #[inline(always)]
    fn put<const WIDTH: usize, const SECOND: bool, const DOWN: bool>(
        self,
        half_x: bool,
        half_y: bool,
    ) {
        match (half_x, half_y) {
            (false, false) => avx2::run(Whole::<WIDTH, SECOND>(self)),
            (true, false) => avx2::run(Between::<WIDTH, SECOND, DOWN, false>(self)),
            (false, true) => avx2::run(Between::<WIDTH, SECOND, DOWN, true>(self)),
            (true, true) => avx2::run(Middle::<WIDTH, SECOND, DOWN>(self)),
        }
    }
}

struct Whole<'a, const WIDTH: usize, const SECOND: bool>(Halves<'a>);

impl<const WIDTH: usize, const SECOND: bool> Kernel for Whole<'_, WIDTH, SECOND> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Halves { to, to_step, from, step, height } = self.0;
        for y in 0..height {
            put_line::<WIDTH, SECOND>(line_of_mut(to, y, to_step), line_of(from, y, step, 0));
        }
    }
}

/// Between two samples beside each other or one `BELOW` the other.
struct Between<'a, const WIDTH: usize, const SECOND: bool, const DOWN: bool, const BELOW: bool>(
    Halves<'a>,
);

impl<const WIDTH: usize, const SECOND: bool, const DOWN: bool, const BELOW: bool> Kernel
    for Between<'_, WIDTH, SECOND, DOWN, BELOW>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Halves { to, to_step, from, step, height } = self.0;
        let next = if BELOW { step } else { next_sample() };
        for y in 0..height {
            let (a, b) = (line_of(from, y, step, 0), line_of(from, y, step, next));
            put_mean::<WIDTH, SECOND, DOWN>(line_of_mut(to, y, to_step), a, b);
        }
    }
}

/// In the middle of four samples.
struct Middle<'a, const WIDTH: usize, const SECOND: bool, const DOWN: bool>(Halves<'a>);

impl<const WIDTH: usize, const SECOND: bool, const DOWN: bool> Kernel
    for Middle<'_, WIDTH, SECOND, DOWN>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Halves { to, to_step, from, step, height } = self.0;
        let next = next_sample();
        let pairs = |y: usize| [line_of(from, y, step, 0), line_of(from, y, step, next)];
        // The sums of a line are needed twice.
        let mut above = [0; WIDTH];
        add::<WIDTH>(pairs(0), &mut above);
        for y in 0..height {
            let mut below = [0; WIDTH];
            add::<WIDTH>(pairs(y + 1), &mut below);
            put_quarter::<WIDTH, SECOND, DOWN>(line_of_mut(to, y, to_step), &above, &below);
            above = below;
        }
    }
}

/// 1, but the compiler does not know. It would make one line out of another that
/// begins a sample later, which takes longer than reading both.
#[inline(always)]
fn next_sample() -> usize {
    std::hint::black_box(1) & 1
}

/// Line `y` of a block that begins at `more`.
///
/// Small numbers cannot overflow when they are added as large ones. So there is
/// only one check left to make for a line.
#[inline(always)]
pub fn line_of<const WIDTH: usize>(from: &[u8], y: usize, step: usize, more: usize) -> &[u8; WIDTH] {
    let at = (y as u32 * step as u32) as usize + more as u32 as usize;
    from[at..at + WIDTH].as_array().expect("it was cut to this length")
}

#[inline(always)]
fn line_of_mut<const WIDTH: usize>(to: &mut [u8], y: usize, step: usize) -> &mut [u8; WIDTH] {
    let at = (y as u32 * step as u32) as usize;
    to[at..at + WIDTH].as_mut_array().expect("it was cut to this length")
}

// Lines are functions of their own because the compiler only takes arguments for
// certain not to overlap. Without that it goes sample by sample.

/// Sets a line, or makes it the mean of what is there and `new`.
#[inline(always)]
fn put_line<const WIDTH: usize, const SECOND: bool>(to: &mut [u8; WIDTH], new: &[u8; WIDTH]) {
    for x in 0..WIDTH {
        to[x] = if SECOND { mean::<false>(to[x], new[x]) } else { new[x] };
    }
}

/// The same with the mean of two lines.
#[inline(always)]
fn put_mean<const WIDTH: usize, const SECOND: bool, const DOWN: bool>(
    to: &mut [u8; WIDTH],
    a: &[u8; WIDTH],
    b: &[u8; WIDTH],
) {
    for x in 0..WIDTH {
        let new = mean::<DOWN>(a[x], b[x]);
        to[x] = if SECOND { mean::<false>(to[x], new) } else { new };
    }
}

#[inline(always)]
fn add<const WIDTH: usize>([a, b]: [&[u8; WIDTH]; 2], sums: &mut [u16; WIDTH]) {
    for x in 0..WIDTH {
        sums[x] = u16::from(a[x]) + u16::from(b[x]);
    }
}

/// The same with a quarter of two lines of sums.
#[inline(always)]
fn put_quarter<const WIDTH: usize, const SECOND: bool, const DOWN: bool>(
    to: &mut [u8; WIDTH],
    above: &[u16; WIDTH],
    below: &[u16; WIDTH],
) {
    let half = 2 - u16::from(DOWN);
    for x in 0..WIDTH {
        let new = ((above[x] + below[x] + half) >> 2) as u8;
        to[x] = if SECOND { mean::<false>(to[x], new) } else { new };
    }
}

/// The mean of two samples, a half rounded up or `DOWN`.
#[inline(always)]
fn mean<const DOWN: bool>(a: u8, b: u8) -> u8 {
    if DOWN {
        // Processors have an instruction that rounds up, but none for this.
        !mean::<false>(!a, !b)
    } else {
        // Half of `a + b + 1`, without a step to 16 bits.
        (a | b) - ((a ^ b) >> 1)
    }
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
        return HalfBlock::new(source, 0, at, target.size, whole).predict(target, 0, way, room);
    }
    let (width, height) = target.size;
    let from = (at.0 as i32 + (vector[0] >> 2), at.1 as i32 + (vector[1] >> 2));
    let size = (width + usize::from(parts_x > 0), height + usize::from(parts_y > 0));
    let (from, step) = source.block(0, source.find(0, from, size), from, size, room);
    put_quarters(target, from, step, [parts_x, parts_y], way);
}

/// Predicts a block of luma from the samples behind each other in memory, `parts`
/// quarters of a sample to the right and down. Not both of those are 0.
#[inline(always)]
pub fn put_quarters(target: Target, from: &[u8], step: usize, parts: [usize; 2], way: Way) {
    let [parts_x, parts_y] = parts;
    let (width, height) = target.size;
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

/// How many samples or lines the filter wants before and after a block, which
/// are those inside of it mirrored.
const BEYOND: usize = 3;
/// The largest block with those, and one more to have an even number.
const WITH_BEYOND: usize = LARGEST + 2 * BEYOND + 1;

/// Samples of a line, with 16 bits from the beginning to the end: the compiler
/// takes eight single bytes apart.
type Line<const WIDTH: usize> = [i16; WIDTH];

impl<const WIDTH: usize, const SECOND: bool, const DOWN: bool> Kernel
    for Filter<'_, WIDTH, SECOND, DOWN>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Quarters { to, to_step, from, step, height, parts_x, parts_y } = self.0;
        let count = height + usize::from(parts_y > 0);
        let mut across = [[0; WIDTH]; WITH_BEYOND];
        let lines = &mut across[BEYOND..][..count];
        if parts_x == 0 {
            for (y, out) in lines.iter_mut().enumerate() {
                widen(line_of(from, y, step, 0), out);
            }
        } else {
            // All lines first and then the filter: reading what has just been
            // written in parts takes long.
            let mut wide = [[0; WITH_BEYOND]; LARGEST];
            for (y, wide) in wide.iter_mut().enumerate().take(count) {
                let out = wide[BEYOND..].first_chunk_mut::<WIDTH>().expect("there is room");
                widen(line_of(from, y, step, 0), out);
                wide[BEYOND + WIDTH] = i16::from(line_of::<1>(from, y, step, WIDTH)[0]);
                for i in 0..BEYOND {
                    wide[i] = wide[2 * BEYOND - 1 - i];
                    wide[BEYOND + WIDTH + 1 + i] = wide[BEYOND + WIDTH - i];
                }
            }
            let next = next_sample();
            for (wide, out) in wide.iter().zip(lines) {
                let from = |i: usize| -> &Line<WIDTH> {
                    wide[i * next..].first_chunk().expect("it has seven samples more")
                };
                let all = [from(0), from(1), from(2), from(3), from(4), from(5), from(6), from(7)];
                filter::<WIDTH, DOWN>(all, out);
                if parts_x != 2 {
                    mix::<WIDTH, DOWN>(out, from(if parts_x == 1 { 3 } else { 4 }));
                }
            }
        }
        if parts_y == 0 {
            for (y, new) in across[BEYOND..].iter().enumerate().take(height) {
                put_wide::<WIDTH, SECOND>(line_of_mut(to, y, to_step), new);
            }
            return;
        }
        for i in 0..BEYOND {
            across[i] = across[2 * BEYOND - 1 - i];
            across[BEYOND + height + 1 + i] = across[BEYOND + height - i];
        }
        for (y, from) in across.array_windows::<8>().enumerate().take(height) {
            let mut new = [0; WIDTH];
            filter::<WIDTH, DOWN>(from.each_ref(), &mut new);
            if parts_y != 2 {
                mix::<WIDTH, DOWN>(&mut new, &from[if parts_y == 1 { 3 } else { 4 }]);
            }
            put_wide::<WIDTH, SECOND>(line_of_mut(to, y, to_step), &new);
        }
    }
}

#[inline(always)]
fn widen<const WIDTH: usize>(from: &[u8; WIDTH], out: &mut Line<WIDTH>) {
    for x in 0..WIDTH {
        out[x] = i16::from(from[x]);
    }
}

/// The samples in the middle between those of the fourth and the fifth line.
#[inline(always)]
fn filter<const WIDTH: usize, const DOWN: bool>(from: [&Line<WIDTH>; 8], out: &mut Line<WIDTH>) {
    let half = 16 - i16::from(DOWN);
    let [a, b, c, d, e, f, g, h] = from;
    for x in 0..WIDTH {
        let sum = 20 * (d[x] + e[x]) - 6 * (c[x] + f[x]) + 3 * (b[x] + g[x]) - (a[x] + h[x]);
        out[x] = ((sum + half) >> 5).clamp(0, 255);
    }
}

/// Makes `samples` the mean of what they are and `other`.
#[inline(always)]
fn mix<const WIDTH: usize, const DOWN: bool>(samples: &mut Line<WIDTH>, other: &Line<WIDTH>) {
    for x in 0..WIDTH {
        samples[x] = (samples[x] + other[x] + i16::from(!DOWN)) >> 1;
    }
}

/// Sets a line, or makes it the mean of what is there and `new`.
#[inline(always)]
fn put_wide<const WIDTH: usize, const SECOND: bool>(to: &mut [u8; WIDTH], new: &Line<WIDTH>) {
    for x in 0..WIDTH {
        to[x] = if SECOND { (i16::from(to[x]) + new[x] + 1) >> 1 } else { new[x] } as u8;
    }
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
