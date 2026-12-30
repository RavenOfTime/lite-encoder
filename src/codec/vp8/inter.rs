//! Predicting macroblocks from another picture (RFC 6386, section 18).
//!
//! A motion vector points between samples in steps of a quarter in luma and of an
//! eighth in chroma. What lies there is made by a filter across, then one down.
//! Both round and clip, so their order matters. A fraction of 0 leaves the samples
//! as they are, so that filter can be left out.

use super::modes::{Macroblock, Split, Vector};
use super::header::FilterMode;
use super::picture::{Picture, Plane};
use super::window::Window;
use crate::avx2::{self, Kernel};

/// The filters read so many samples before the first one of a block.
const BEFORE: usize = 2;
/// And so many after the last.
const AFTER: usize = 3;
const AROUND: usize = BEFORE + AFTER;
/// The largest block has 16 lines and as many samples in each.
const LARGEST: usize = 16 + AROUND;
/// The distance between the lines of a block on its way.
const LINE: usize = 32;
type Scratch = [u8; LINE * LARGEST];

/// The weights of six samples by the fraction in eighths. They add up to 128.
type Filters = [[i16; 6]; 8];

/// Version 0 (18.3). The odd ones are for chroma only.
const SIX_TAPS: Filters = [
    [0, 0, 128, 0, 0, 0],
    [0, -6, 123, 12, -1, 0],
    [2, -11, 108, 36, -8, 1],
    [0, -9, 93, 50, -6, 0],
    [3, -16, 77, 77, -16, 3],
    [0, -6, 50, 93, -9, 0],
    [1, -8, 36, 108, -11, 2],
    [0, -1, 12, 123, -6, 0],
];

/// The other versions: a mean of the two samples next to the place.
const TWO_TAPS: Filters = {
    let mut filters = [[0; 6]; 8];
    let mut i = 0;
    while i < 8 {
        filters[i][BEFORE] = 128 - 16 * i as i16;
        filters[i][BEFORE + 1] = 16 * i as i16;
        i += 1;
    }
    filters
};

/// How the version of a frame predicts (9.1).
#[derive(Clone, Copy)]
pub struct Interpolation {
    filters: &'static Filters,
    /// Chroma vectors point at whole samples.
    whole_chroma: bool,
}

impl Interpolation {
    pub fn new(version: u8) -> Self {
        Interpolation {
            filters: if version == 0 { &SIX_TAPS } else { &TWO_TAPS },
            whole_chroma: version == 3,
        }
    }

    fn chroma(&self, vector: (i32, i32)) -> (i32, i32) {
        if self.whole_chroma { (vector.0 & !7, vector.1 & !7) } else { vector }
    }
}

/// Predicts an inter macroblock at `(column, row)` into the window.
pub fn predict(window: &mut Window, picture: &Picture, how: Interpolation, mb: &Macroblock, at: (usize, usize)) {
    let (column, row) = at;
    let strides = window.strides;
    let eighths = |vector: Vector| (2 * i32::from(vector.x), 2 * i32::from(vector.y));
    // Puts a block at `(x, y)` in its macroblock.
    let mut put = |plane: usize, (x, y): (usize, usize), vector: (i32, i32), size: usize| {
        let shift = super::picture::ROW_SHIFT[plane];
        let place = Place { x: (column << shift) + x, y: (row << shift) + y, vector };
        let (to, start) = window.plane(plane, column);
        let to = &mut to[start + y * strides[plane] + x..];
        block(to, strides[plane], &picture.plane(plane), how.filters, place, size);
    };
    if mb.kind != FilterMode::Split {
        put(0, (0, 0), eighths(mb.vector), 16);
        // A chroma sample is two luma samples wide, so a quarter of a luma
        // sample is an eighth here.
        let vector = how.chroma((mb.vector.x.into(), mb.vector.y.into()));
        put(1, (0, 0), vector, 8);
        put(2, (0, 0), vector, 8);
        return;
    }
    if mb.split == Split::Sixteenths {
        for (block, &vector) in mb.vectors.iter().enumerate() {
            put(0, (block % 4 * 4, block / 4 * 4), eighths(vector), 4);
        }
    } else {
        // Each quarter has one vector, whether it is a part or half of one.
        for (x, y) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
            put(0, (x, y), eighths(mb.vectors[y + x / 4]), 8);
        }
    }
    for (x, y) in [(0, 0), (4, 0), (0, 4), (4, 4)] {
        // The mean of the vectors of the four luma blocks in the same place
        // (18.1).
        let first = 2 * y + x / 2;
        let four = [first, first + 1, first + 4, first + 5].map(|block| mb.vectors[block]);
        let mean = |of: fn(Vector) -> i16| {
            let sum: i32 = four.iter().map(|&vector| i32::from(of(vector))).sum();
            (sum.abs() + 2) / 4 * sum.signum()
        };
        let vector = how.chroma((mean(|vector| vector.x), mean(|vector| vector.y)));
        put(1, (x, y), vector, 4);
        put(2, (x, y), vector, 4);
    }
}

/// Where a block is and where its samples come from.
#[derive(Clone, Copy)]
struct Place {
    x: usize,
    y: usize,
    /// In eighths of a sample of this plane.
    vector: (i32, i32),
}

/// Predicts a block of `size` by `size` samples.
fn block(to: &mut [u8], stride: usize, plane: &Plane, filters: &'static Filters, place: Place, size: usize) {
    let x = place.x as i32 + (place.vector.0 >> 3) - BEFORE as i32;
    let y = place.y as i32 + (place.vector.1 >> 3) - BEFORE as i32;
    let fractions = ((place.vector.0 & 7) as usize, (place.vector.1 & 7) as usize);
    // All that any filter could read. Blocks near an edge that would not read
    // beyond it are few.
    let around = (size + AROUND) as i32;
    let is_inside = x >= 0 && y >= 0 && x + around <= plane.width as i32 && y + around <= plane.height as i32;
    let mut scratch: Scratch;
    let lines = if is_inside {
        Lines::of(plane, x as usize, y as usize, size + AROUND)
    } else {
        scratch = [0; LINE * LARGEST];
        copy_clamped(&mut scratch, plane, x, y, size + AROUND);
        Lines { pieces: [(&scratch, size + AROUND), (&[], 0), (&[], 0)], stride: LINE }
    };
    match size {
        16 => sized::<16>(to, stride, lines, filters, fractions),
        8 => sized::<8>(to, stride, lines, filters, fractions),
        _ => sized::<4>(to, stride, lines, filters, fractions),
    }
}

/// Copies `size` lines of as many samples each from `(x, y)`. Beyond its edges a
/// picture goes on forever with the samples there (18.1).
#[cold]
fn copy_clamped(to: &mut Scratch, plane: &Plane, x: i32, y: i32, size: usize) {
    let (right, bottom) = (plane.width as i32 - 1, plane.height as i32 - 1);
    for (line, to) in to.as_chunks_mut::<LINE>().0.iter_mut().take(size).enumerate() {
        let (from, _) = plane.lines_from((y + line as i32).clamp(0, bottom) as usize);
        for (column, to) in to[..size].iter_mut().enumerate() {
            *to = from[(x + column as i32).clamp(0, right) as usize];
        }
    }
}

/// The samples a block is made of, which can lie in up to three bands. They start
/// [`BEFORE`] samples above it and to its left.
struct Lines<'a> {
    /// Each with the number of lines in it.
    pieces: [(&'a [u8], usize); 3],
    stride: usize,
}

impl<'a> Lines<'a> {
    #[inline(always)]
    fn of(plane: &Plane<'a>, x: usize, y: usize, count: usize) -> Self {
        let mut pieces: [(&[u8], usize); 3] = [(&[], 0); 3];
        let mut done = 0;
        for piece in &mut pieces {
            if done < count {
                let (samples, lines) = plane.lines_from(y + done);
                *piece = (&samples[x..], lines.min(count - done));
                done += piece.1;
            }
        }
        Lines { pieces, stride: plane.stride }
    }

    /// Calls `with` for each line of the block and [`AFTER`] more, with its
    /// number and its samples. With `ABOVE` it starts with the [`BEFORE`] lines
    /// above the block.
    #[inline(always)]
    fn each(&self, skip: usize, count: usize, mut with: impl FnMut(usize, &[u8])) {
        let mut number = 0;
        for (samples, lines) in self.pieces {
            for line in 0..lines {
                if number >= skip && number - skip < count {
                    with(number - skip, &samples[line * self.stride..]);
                }
                number += 1;
            }
        }
    }
}

#[inline(always)]
fn sized<const N: usize>(
    to: &mut [u8],
    stride: usize,
    lines: Lines,
    filters: &'static Filters,
    (across, down): (usize, usize),
) {
    let (across_by, down_by) = (&filters[across], &filters[down]);
    match (across, down) {
        (0, 0) => lines.each(BEFORE, N, |y, line| to[y * stride..][..N].copy_from_slice(&line[BEFORE..][..N])),
        (_, 0) => avx2::run(Across::<N> { to, stride, lines, taps: across_by }),
        (0, _) => avx2::run(Down::<N> { to, stride, lines, taps: down_by }),
        _ => avx2::run(Both::<N> { to, stride, lines, taps: (across_by, down_by) }),
    }
}

struct Across<'a, const N: usize> {
    to: &'a mut [u8],
    stride: usize,
    lines: Lines<'a>,
    taps: &'static [i16; 6],
}

impl<const N: usize> Kernel for Across<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Across { to, stride, lines, taps } = self;
        lines.each(BEFORE, N, |y, line| across::<N>(samples_mut(&mut to[y * stride..]), line, taps));
    }
}

struct Down<'a, const N: usize> {
    to: &'a mut [u8],
    stride: usize,
    lines: Lines<'a>,
    taps: &'static [i16; 6],
}

impl<const N: usize> Kernel for Down<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let mut between = [0; LINE * LARGEST];
        self.lines.each(0, N + AROUND, |y, line| {
            between[y * LINE..][..N].copy_from_slice(&line[BEFORE..][..N]);
        });
        down::<N>(self.to, self.stride, &between, self.taps);
    }
}

struct Both<'a, const N: usize> {
    to: &'a mut [u8],
    stride: usize,
    lines: Lines<'a>,
    taps: (&'static [i16; 6], &'static [i16; 6]),
}

impl<const N: usize> Kernel for Both<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let mut between = [0; LINE * LARGEST];
        self.lines.each(0, N + AROUND, |y, line| {
            across::<N>(samples_mut(&mut between[y * LINE..]), line, self.taps.0);
        });
        down::<N>(self.to, self.stride, &between, self.taps.1);
    }
}

/// `N` samples of `row` from `at` on.
#[inline(always)]
fn samples<const N: usize>(row: &[u8], at: usize) -> &[u8; N] {
    row[at..at + N].try_into().expect("N samples")
}

#[inline(always)]
fn samples_mut<const N: usize>(row: &mut [u8]) -> &mut [u8; N] {
    (&mut row[..N]).try_into().expect("N samples")
}

/// One line of the first pass. `line` starts [`BEFORE`] samples to the left.
#[inline(always)]
fn across<const N: usize>(to: &mut [u8; N], line: &[u8], taps: &[i16; 6]) {
    let line = &line[..N + AROUND];
    weigh(to, std::array::from_fn(|tap| samples(line, tap)), taps);
}

/// The second pass. `from` starts [`BEFORE`] lines above.
#[inline(always)]
fn down<const N: usize>(to: &mut [u8], stride: usize, from: &Scratch, taps: &[i16; 6]) {
    for y in 0..N {
        let from = std::array::from_fn(|tap| samples(from, (y + tap) * LINE));
        weigh::<N>(samples_mut(&mut to[y * stride..]), from, taps);
    }
}

/// The sum of six samples each, weighted by `taps`, rounded and clipped.
///
/// The two middle weights are never negative and the four others together stay
/// within 16 bits. So those come first and the two middle ones are added with
/// saturation: a sum that does not fit is far more than 255 after the shift.
#[inline(always)]
pub(crate) fn weigh<const N: usize>(to: &mut [u8; N], from: [&[u8; N]; 6], taps: &[i16; 6]) {
    for i in 0..N {
        let product = |tap: usize| i16::from(from[tap][i]).wrapping_mul(taps[tap]);
        let outer = product(0).wrapping_add(product(1)).wrapping_add(product(4)).wrapping_add(product(5));
        let sum = outer.saturating_add(product(2)).saturating_add(product(3));
        to[i] = (sum.saturating_add(64) >> 7).clamp(0, 255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::super::picture::tests::picture;
    use super::super::picture::Layout;
    use super::*;

    /// Section 18.3 sample by sample: a line of six results across, each clipped,
    /// then one down. `sample` gives the reference, `x` and `y` are in eighths.
    fn described(sample: &impl Fn(i32, i32) -> u8, filters: &Filters, x: i32, y: i32) -> u8 {
        let weigh = |taps: &[i16; 6], from: [u8; 6]| {
            let sum: i32 = taps.iter().zip(from).map(|(&tap, sample)| i32::from(tap) * i32::from(sample)).sum();
            ((sum + 64) >> 7).clamp(0, 255) as u8
        };
        let (left, top) = ((x >> 3) - 2, (y >> 3) - 2);
        let across = |line: i32| {
            weigh(&filters[(x & 7) as usize], std::array::from_fn(|i| sample(left + i as i32, top + line)))
        };
        weigh(&filters[(y & 7) as usize], std::array::from_fn(|i| across(i as i32)))
    }

    fn next(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state >> 8
    }

    /// Mostly black and white: that reaches the ends of the filters' range.
    fn noise(plane: usize, x: usize, y: usize) -> u8 {
        let mut state = ((1 + plane + 3 * x + 1000 * y) as u32).wrapping_mul(0x9e37_79b9) | 1;
        next(&mut state);
        match next(&mut state) % 5 {
            0 | 1 => 0,
            2 | 3 => 255,
            _ => next(&mut state) as u8,
        }
    }

    /// Macroblocks of all kinds with vectors of all sizes, at every place in a
    /// picture of 3x4 macroblocks and pointing far out of it too.
    #[test]
    fn macroblocks_are_predicted_as_the_rfc_describes() {
        let (width, height) = (3 * 16, 4 * 16);
        let picture = picture(width as u16, height as u16, noise);
        let layout = Layout::new(width as u16, height as u16);
        let mut state = 0x1234_5678;
        let mut window = Window::default();
        window.begin_picture(&layout, None);
        for round in 0..1000 {
            let version = (round % 4) as u8;
            let how = Interpolation::new(version);
            let mut part = || {
                let reach = [4, 40, 300, 5000][next(&mut state) as usize % 4];
                (next(&mut state) as i32 % (2 * reach + 1) - reach) as i16
            };
            let mut vector = || Vector { x: part(), y: part() };
            let mut mb = Macroblock { kind: FilterMode::Vector, vector: vector(), ..Macroblock::default() };
            match round / 4 % 4 {
                0 | 1 => mb.vectors = [mb.vector; 16],
                2 => {
                    mb.split = Split::Sixteenths;
                    mb.vectors = std::array::from_fn(|_| vector());
                }
                _ => {
                    mb.split = Split::Quarters;
                    let four = [vector(), vector(), vector(), vector()];
                    mb.vectors = std::array::from_fn(|block| four[block / 8 * 2 + block % 4 / 2]);
                }
            }
            if round / 4 % 4 > 1 {
                mb.kind = FilterMode::Split;
            }
            let (column, row) = (next(&mut state) as usize % 3, next(&mut state) as usize % 4);
            predict(&mut window, &picture, how, &mb, (column, row));
            for p in 0..3 {
                let size = [16, 8, 8][p];
                let stride = layout.strides[p];
                let (plane, at) = window.plane(p, column);
                let (right, bottom) = ((size * 3 - 1) as i32, (size * 4 - 1) as i32);
                let sample =
                    |x: i32, y: i32| noise(p, x.clamp(0, right) as usize, y.clamp(0, bottom) as usize);
                for y in 0..size {
                    for x in 0..size {
                        let (across, down) = if p == 0 {
                            let vector = mb.vectors[y / 4 * 4 + x / 4];
                            (2 * i32::from(vector.x), 2 * i32::from(vector.y))
                        } else {
                            // The four luma blocks in the same place, in eighths
                            // of a luma sample.
                            let first = y / 4 * 8 + x / 4 * 2;
                            let sum = |of: fn(&Vector) -> i16| -> i32 {
                                [0, 1, 4, 5].iter().map(|i| 2 * i32::from(of(&mb.vectors[first + i]))).sum()
                            };
                            let mean = |s: i32| if s >= 0 { (s + 4) >> 3 } else { -((-s + 4) >> 3) };
                            let full = if version == 3 { !7 } else { !0 };
                            (mean(sum(|vector| vector.x)) & full, mean(sum(|vector| vector.y)) & full)
                        };
                        let place = (((column * size + x) * 8) as i32 + across, ((row * size + y) * 8) as i32 + down);
                        let expected = described(&sample, how.filters, place.0, place.1);
                        assert_eq!(
                            plane[at + y * stride + x],
                            expected,
                            "round {round}, plane {p}, ({x}, {y}), {mb:?} at ({column}, {row})"
                        );
                    }
                }
            }
        }
    }

    /// The version of the filters for every processor gives the same.
    #[test]
    fn both_versions_of_the_filters_agree() {
        let samples: Vec<u8> = (0..32 * 24).map(|i| noise(0, i % 32, i / 32)).collect();
        for filters in [&SIX_TAPS, &TWO_TAPS] {
            for (across, down) in (1..8).flat_map(|across| (1..8).map(move |down| (across, down))) {
                let taps = (&filters[across], &filters[down]);
                let lines = || Lines { pieces: [(&samples, 21), (&[], 0), (&[], 0)], stride: 32 };
                let (mut plain, mut wide) = (vec![0; 16 * 16], vec![0; 16 * 16]);
                Both::<16> { to: &mut plain, stride: 16, lines: lines(), taps }.run();
                avx2::run(Both::<16> { to: &mut wide, stride: 16, lines: lines(), taps });
                assert_eq!(plain, wide);
                Across::<16> { to: &mut plain, stride: 16, lines: lines(), taps: taps.0 }.run();
                avx2::run(Across::<16> { to: &mut wide, stride: 16, lines: lines(), taps: taps.0 });
                assert_eq!(plain, wide);
                Down::<16> { to: &mut plain, stride: 16, lines: lines(), taps: taps.1 }.run();
                avx2::run(Down::<16> { to: &mut wide, stride: 16, lines: lines(), taps: taps.1 });
                assert_eq!(plain, wide);
            }
        }
    }
}
