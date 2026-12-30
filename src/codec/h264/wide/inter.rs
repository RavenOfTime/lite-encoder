//! Inter prediction, 8.4.2, with samples of any depth and chroma planes of any
//! shape.

use std::marker::PhantomData;

use super::super::format::Chroma;
use super::super::inter::Weight;
use super::super::picture::WidePlane;
use super::super::recon::Place;
use crate::avx2::{self, Kernel};

/// The samples of up to 16 lines of up to 16 samples.
type Block = [[u16; 16]; 16];

/// The lines a block is interpolated from: up to 16 and five more. Luma starts
/// two lines above the block and two samples to the left of it.
type Rows<'a> = [&'a [u16]; 21];

/// Room for blocks on their way. It is kept for all blocks of a slice, because
/// clearing it for each of them took a quarter of the time.
#[derive(Debug, Clone, Default)]
pub struct Scratch {
    /// What is outside the reference picture, with the samples inside it that
    /// are in the same block.
    area: [[u16; 21]; 21],
    /// The predictions from one or two pictures.
    blocks: [Block; 2],
    /// The second of two predictions whose mean is a quarter off.
    other: Block,
}

/// A place in a reference picture: the first sample of a block and, for both
/// directions, how far behind it the wanted one is, in quarters or eighths.
#[derive(Debug, Clone, Copy)]
struct Spot {
    x: i32,
    y: i32,
    across: usize,
    down: usize,
}

/// What a plane is interpolated like.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// With six taps and quarters of a sample. Chroma of 4:4:4 too.
    Luma,
    /// With two taps and eighths of a sample. `Half` is as high as luma.
    Chroma(Chroma),
}

impl Shape {
    /// Where the block at `(x, y)` of the luma plane comes from.
    #[inline(always)]
    fn spot(self, (x, y): (i32, i32), (mx, my): (i32, i32)) -> Spot {
        let fourths = |at: i32, v: i32| (at + (v >> 2), (v & 3) as usize);
        let eighths = |at: i32, v: i32| (at / 2 + (v >> 3), (v & 7) as usize);
        let ((x, across), (y, down)) = match self {
            Shape::Luma => (fourths(x, mx), fourths(y, my)),
            Shape::Chroma(Chroma::Half) => {
                let (y, down) = fourths(y, my);
                (eighths(x, mx), (y, 2 * down))
            }
            Shape::Chroma(_) => (eighths(x, mx), eighths(y, my)),
        };
        Spot { x, y, across, down }
    }
}

/// How the predictions from one or two pictures become one.
#[derive(Debug, Clone, Copy)]
pub enum Combine {
    /// Their mean.
    Plain,
    /// 8.4.2.3.2. The offsets are for 8 bits a sample.
    Weighted([Weight; 2]),
}

/// A block of one plane.
pub struct Prediction<'a, 'p> {
    pub plane: &'a mut [u16],
    pub to: Place,
    pub height: usize,
    pub shape: Shape,
    /// The place of the block in the luma plane.
    pub at: (i32, i32),
    /// The reference pictures and the vectors.
    pub sources: [Option<(WidePlane<'p>, (i32, i32))>; 2],
    pub combine: Combine,
    /// Bits a sample.
    pub depth: u8,
}

impl Prediction<'_, '_> {
    /// Predicts a block with this many columns in its plane.
    pub fn run(self, width: usize, scratch: &mut Scratch) {
        match (width, self.depth) {
            (16, ..=10) => self.sized::<16, Short>(scratch),
            (8, ..=10) => self.sized::<8, Short>(scratch),
            (4, ..=10) => self.sized::<4, Short>(scratch),
            (_, ..=10) => self.sized::<2, Short>(scratch),
            (16, _) => self.sized::<16, Long>(scratch),
            (8, _) => self.sized::<8, Long>(scratch),
            (4, _) => self.sized::<4, Long>(scratch),
            _ => self.sized::<2, Long>(scratch),
        }
    }

    fn sized<const W: usize, S: Sums>(self, scratch: &mut Scratch) {
        let Prediction { plane, to, height, shape, at, sources, combine, depth } = self;
        let Scratch { area, blocks, other } = scratch;
        let most = (1 << depth) - 1;
        let two = sources[1].is_some();
        for (source, out) in sources.into_iter().zip(blocks.iter_mut()) {
            let Some((reference, mv)) = source else { break };
            let spot = shape.spot(at, mv);
            let out = &mut out[..height];
            if (spot.across, spot.down) == (0, 0) {
                let rows = fetch(&reference, (spot.x, spot.y), (W, height), area);
                avx2::run(Whole::<W> { rows: &rows, first: 0, out });
            } else if shape == Shape::Luma {
                let around = (spot.x - 2, spot.y - 2);
                let rows = fetch(&reference, around, (W + 5, height + 5), area);
                luma::<W, S>(&rows, spot, out, &mut other[..height], most);
            } else {
                let rows = fetch(&reference, (spot.x, spot.y), (W + 1, height + 1), area);
                avx2::run(Between::<W, S> { rows: &rows, spot, out, sums: PhantomData });
            }
        }
        let [own, other] = &*blocks;
        let (own, other) = (&own[..height], &other[..height]);
        match (combine, two) {
            (Combine::Plain, false) => avx2::run(Single::<W> { plane, to, own }),
            (Combine::Plain, true) => avx2::run(Mean::<W> { plane, to, own, other }),
            (Combine::Weighted([weight, _]), false) => {
                avx2::run(WeighOne::<W> { plane, to, own, weight, depth });
            }
            (Combine::Weighted(weights), true) => {
                avx2::run(WeighTwo::<W> { plane, to, own, other, weights, depth });
            }
        }
    }
}

/// `lines` lines of `columns` samples of a picture from `(x, y)` on. Outside the
/// picture its edge goes on; such blocks are put together in `area`.
#[inline(always)]
fn fetch<'a>(
    plane: &WidePlane<'a>,
    (x, y): (i32, i32),
    (columns, lines): (usize, usize),
    area: &'a mut [[u16; 21]; 21],
) -> Rows<'a> {
    let mut rows: Rows<'a> = [&[]; 21];
    let line = |y: i32| plane.line(y.clamp(0, plane.height as i32 - 1) as usize);
    if x >= 0 && x as usize + columns <= plane.width {
        if y >= 0 && y as usize + lines <= plane.height {
            plane.block((x as usize, y as usize), columns, &mut rows[..lines]);
            return rows;
        }
        for (row, y) in rows[..lines].iter_mut().zip(y..) {
            *row = &line(y)[x as usize..][..columns];
        }
        return rows;
    }
    for ((row, to), y) in rows[..lines].iter_mut().zip(area).zip(y..) {
        let from = line(y);
        for (to, x) in to[..columns].iter_mut().zip(x..) {
            *to = from[x.clamp(0, plane.width as i32 - 1) as usize];
        }
        *row = &to[..columns];
    }
    rows
}

/// How to add up samples. With 10 bits a sample all sums fit into 16 bits,
/// which is half the registers.
trait Sums {
    /// What a line has halfway between its samples, before it is rounded.
    type Sum: Copy + Default;

    /// The sum of the six taps of 8.4.2.2.1.
    fn taps(samples: [u16; 6]) -> Self::Sum;
    /// The sample that such a sum stands for.
    fn halfway(sum: Self::Sum, most: u16) -> u16;
    /// The sample that six such sums, one below the other, stand for.
    fn halfway_both(sums: [Self::Sum; 6], most: u16) -> u16;
    /// The mean of samples with weights that add up to 64.
    fn weighted(samples: [u16; 4], weights: [u16; 4]) -> u16;
}

/// Up to 10 bits a sample.
struct Short;

/// More.
struct Long;

#[inline(always)]
fn taps([a, b, c, d, e, f]: [i32; 6]) -> i32 {
    a + f - 5 * (b + e) + 20 * (c + d)
}

impl Sums for Short {
    /// Less than the real sum, by [`Short::LESS`]: that one is from -10 to 42
    /// times the largest sample, which is 1023.
    type Sum = i16;

    #[inline(always)]
    fn taps([a, b, c, d, e, f]: [u16; 6]) -> i16 {
        let more = a + f + 20 * (c + d);
        more.wrapping_sub(5 * (b + e)).wrapping_sub(Self::LESS) as i16
    }

    #[inline(always)]
    fn halfway(sum: i16, most: u16) -> u16 {
        // The shift leaves LESS / 32 to be added again.
        let sample = ((sum + 16) >> 5) + (Self::LESS / 32) as i16;
        sample.clamp(0, most as i16) as u16
    }

    #[inline(always)]
    fn halfway_both(sums: [i16; 6], most: u16) -> u16 {
        // The six weights add up to 32.
        let sum = taps(sums.map(i32::from)) + 32 * i32::from(Self::LESS);
        ((sum + 512) >> 10).clamp(0, most.into()) as u16
    }

    #[inline(always)]
    fn weighted(samples: [u16; 4], weights: [u16; 4]) -> u16 {
        let ([a, b, c, d], [of_a, of_b, of_c, of_d]) = (samples, weights);
        (a * of_a + b * of_b + c * of_c + d * of_d + 32) >> 6
    }
}

impl Short {
    /// In the middle of the sums.
    const LESS: u16 = 16 * 1024;
}

impl Sums for Long {
    type Sum = i32;

    #[inline(always)]
    fn taps(samples: [u16; 6]) -> i32 {
        taps(samples.map(i32::from))
    }

    #[inline(always)]
    fn halfway(sum: i32, most: u16) -> u16 {
        ((sum + 16) >> 5).clamp(0, most.into()) as u16
    }

    #[inline(always)]
    fn halfway_both(sums: [i32; 6], most: u16) -> u16 {
        ((taps(sums) + 512) >> 10).clamp(0, most.into()) as u16
    }

    #[inline(always)]
    fn weighted(samples: [u16; 4], weights: [u16; 4]) -> u16 {
        let ([a, b, c, d], [of_a, of_b, of_c, of_d]) =
            (samples.map(u32::from), weights.map(u32::from));
        ((a * of_a + b * of_b + c * of_c + d * of_d + 32) >> 6) as u16
    }
}

/// The first `W` samples of a line of a block. A copy: if the loops read the line
/// itself, the compiler has to expect that they write to it as well, and makes
/// no vector instructions.
#[inline(always)]
fn line<const W: usize>(line: &[u16]) -> [u16; W] {
    *line.first_chunk().expect("as wide as the block")
}

/// The six samples around each place halfway between those of a row, by columns.
#[inline(always)]
fn beside<const W: usize>(row: &[u16]) -> [[u16; W]; 6] {
    let row = &row[..W + 5];
    [line(row), line(&row[1..]), line(&row[2..]), line(&row[3..]), line(&row[4..]), line(&row[5..])]
}

#[inline(always)]
fn line_mut<const W: usize>(line: &mut [u16]) -> &mut [u16; W] {
    line.first_chunk_mut().expect("as wide as the block")
}

/// The samples themselves, from the one numbered `first` on in every row.
struct Whole<'a, const W: usize> {
    rows: &'a [&'a [u16]],
    first: usize,
    out: &'a mut [[u16; 16]],
}

impl<const W: usize> Kernel for Whole<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (out, row) in self.out.iter_mut().zip(self.rows) {
            *line_mut::<W>(out) = line(&row[self.first..]);
        }
    }
}

/// Halfway between the samples of a row.
struct Across<'a, const W: usize, S> {
    rows: &'a [&'a [u16]],
    out: &'a mut [[u16; 16]],
    most: u16,
    sums: PhantomData<S>,
}

impl<const W: usize, S: Sums> Kernel for Across<'_, W, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (out, row) in self.out.iter_mut().zip(self.rows) {
            let (out, [a, b, c, d, e, f]) = (line_mut::<W>(out), beside::<W>(row));
            for i in 0..W {
                out[i] = S::halfway(S::taps([a[i], b[i], c[i], d[i], e[i], f[i]]), self.most);
            }
        }
    }
}

/// Halfway between two rows, from the sample numbered `first` on.
struct Down<'a, const W: usize, S> {
    rows: &'a [&'a [u16]],
    first: usize,
    out: &'a mut [[u16; 16]],
    most: u16,
    sums: PhantomData<S>,
}

impl<const W: usize, S: Sums> Kernel for Down<'_, W, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (out, rows) in self.out.iter_mut().zip(self.rows.windows(6)) {
            let out = line_mut::<W>(out);
            let &[a, b, c, d, e, f] = rows else { unreachable!("windows of six") };
            let [a, b, c] = [line::<W>(&a[self.first..]), line(&b[self.first..]), line(&c[self.first..])];
            let [d, e, f] = [line::<W>(&d[self.first..]), line(&e[self.first..]), line(&f[self.first..])];
            for i in 0..W {
                out[i] = S::halfway(S::taps([a[i], b[i], c[i], d[i], e[i], f[i]]), self.most);
            }
        }
    }
}

/// Halfway both ways.
struct Both<'a, const W: usize, S> {
    rows: &'a [&'a [u16]],
    out: &'a mut [[u16; 16]],
    most: u16,
    sums: PhantomData<S>,
}

impl<const W: usize, S: Sums> Kernel for Both<'_, W, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let mut sums = [[S::Sum::default(); W]; 21];
        for (sums, row) in sums.iter_mut().zip(&self.rows[..self.out.len() + 5]) {
            let [a, b, c, d, e, f] = beside::<W>(row);
            for i in 0..W {
                sums[i] = S::taps([a[i], b[i], c[i], d[i], e[i], f[i]]);
            }
        }
        for (out, rows) in self.out.iter_mut().zip(sums.windows(6)) {
            let out = line_mut::<W>(out);
            let [a, b, c, d, e, f] = rows else { unreachable!("windows of six") };
            for i in 0..W {
                out[i] = S::halfway_both([a[i], b[i], c[i], d[i], e[i], f[i]], self.most);
            }
        }
    }
}

/// The mean of two predictions, in place of the first.
struct Quarter<'a, const W: usize> {
    out: &'a mut [[u16; 16]],
    other: &'a [[u16; 16]],
}

impl<const W: usize> Kernel for Quarter<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (out, other) in self.out.iter_mut().zip(self.other) {
            let (own, other) = (line::<W>(out), line::<W>(other));
            let out = line_mut::<W>(out);
            for i in 0..W {
                out[i] = (own[i] + other[i] + 1) >> 1;
            }
        }
    }
}

/// 8.4.2.2.1. Samples a quarter off are means of the two nearest ones that are
/// whole or halfway.
fn luma<const W: usize, S: Sums>(
    rows: &Rows<'_>,
    Spot { across, down, .. }: Spot,
    out: &mut [[u16; 16]],
    other: &mut [[u16; 16]],
    most: u16,
) {
    let sums = PhantomData::<S>;
    // Three quarters are one quarter before the next.
    let (right, below) = (2 + (across >> 1), 2 + (down >> 1));
    let (beside, level) = (&rows[below..], &rows[2..]);
    match (across, down) {
        (_, 0) => avx2::run(Across::<W, S> { rows: level, out: &mut *out, most, sums }),
        (0, _) => avx2::run(Down::<W, S> { rows, first: 2, out: &mut *out, most, sums }),
        (2, _) | (_, 2) => avx2::run(Both::<W, S> { rows, out: &mut *out, most, sums }),
        _ => avx2::run(Across::<W, S> { rows: beside, out: &mut *out, most, sums }),
    }
    match (across, down) {
        (0 | 2, 0 | 2) => return,
        (_, 0) => avx2::run(Whole::<W> { rows: level, first: right, out: &mut *other }),
        (0, _) => avx2::run(Whole::<W> { rows: beside, first: 2, out: &mut *other }),
        (2, _) => avx2::run(Across::<W, S> { rows: beside, out: &mut *other, most, sums }),
        _ => avx2::run(Down::<W, S> { rows, first: right, out: &mut *other, most, sums }),
    }
    avx2::run(Quarter::<W> { out, other });
}

/// Eighths of a sample, 8.4.2.2.2.
struct Between<'a, const W: usize, S> {
    rows: &'a [&'a [u16]],
    spot: Spot,
    out: &'a mut [[u16; 16]],
    sums: PhantomData<S>,
}

impl<const W: usize, S: Sums> Kernel for Between<'_, W, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let (across, down) = (self.spot.across as u16, self.spot.down as u16);
        let weights =
            [(8 - across) * (8 - down), across * (8 - down), (8 - across) * down, across * down];
        for (out, rows) in self.out.iter_mut().zip(self.rows.windows(2)) {
            let out = line_mut::<W>(out);
            let (upper, lower) = (&rows[0][..W + 1], &rows[1][..W + 1]);
            let [a, b] = [line::<W>(upper), line(&upper[1..])];
            let [c, d] = [line::<W>(lower), line(&lower[1..])];
            for i in 0..W {
                out[i] = S::weighted([a[i], b[i], c[i], d[i]], weights);
            }
        }
    }
}

/// Where a finished block goes, line by line.
#[inline(always)]
fn into_plane<const W: usize>(plane: &mut [u16], to: Place, y: usize) -> &mut [u16; W] {
    line_mut(&mut plane[to.at(0, y)..])
}

/// One prediction as it is.
struct Single<'a, const W: usize> {
    plane: &'a mut [u16],
    to: Place,
    own: &'a [[u16; 16]],
}

impl<const W: usize> Kernel for Single<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (y, own) in self.own.iter().enumerate() {
            *into_plane::<W>(self.plane, self.to, y) = line(own);
        }
    }
}

/// The mean of two.
struct Mean<'a, const W: usize> {
    plane: &'a mut [u16],
    to: Place,
    own: &'a [[u16; 16]],
    other: &'a [[u16; 16]],
}

impl<const W: usize> Kernel for Mean<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (y, (own, other)) in self.own.iter().zip(self.other).enumerate() {
            let (own, other) = (line::<W>(own), line::<W>(other));
            let out = into_plane::<W>(self.plane, self.to, y);
            for i in 0..W {
                out[i] = (own[i] + other[i] + 1) >> 1;
            }
        }
    }
}

/// One with a weight.
struct WeighOne<'a, const W: usize> {
    plane: &'a mut [u16],
    to: Place,
    own: &'a [[u16; 16]],
    weight: Weight,
    depth: u8,
}

impl<const W: usize> Kernel for WeighOne<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Weight { log2_denom, weight, offset } = self.weight;
        let (round, offset) = ((1 << log2_denom) >> 1, offset << (self.depth - 8));
        let most = (1 << self.depth) - 1;
        for (y, own) in self.own.iter().enumerate() {
            let own = line::<W>(own);
            let out = into_plane::<W>(self.plane, self.to, y);
            for i in 0..W {
                let sum = i32::from(own[i]) * weight + round;
                out[i] = ((sum >> log2_denom) + offset).clamp(0, most) as u16;
            }
        }
    }
}

/// Two with a weight each.
struct WeighTwo<'a, const W: usize> {
    plane: &'a mut [u16],
    to: Place,
    own: &'a [[u16; 16]],
    other: &'a [[u16; 16]],
    weights: [Weight; 2],
    depth: u8,
}

impl<const W: usize> Kernel for WeighTwo<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let [first, second] = self.weights;
        let (shift, round) = (first.log2_denom + 1, 1 << first.log2_denom);
        let offset = (first.offset << (self.depth - 8)) + (second.offset << (self.depth - 8));
        let (offset, most) = ((offset + 1) >> 1, (1 << self.depth) - 1);
        for (y, (own, other)) in self.own.iter().zip(self.other).enumerate() {
            let (own, other) = (line::<W>(own), line::<W>(other));
            let out = into_plane::<W>(self.plane, self.to, y);
            for i in 0..W {
                let sum = i32::from(own[i]) * first.weight + i32::from(other[i]) * second.weight;
                out[i] = (((sum + round) >> shift) + offset).clamp(0, most) as u16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::format::SampleFormat;
    use super::super::super::picture::{Picture, RefPicture, Structure};
    use super::*;

    struct Noise(u32);

    impl Noise {
        fn next(&mut self, below: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % below
        }

        /// Half of them black or white, because then the sums are the largest.
        fn samples(&mut self, count: usize, most: u32) -> Vec<u16> {
            let mut one = || match self.next(4) {
                0 => 0,
                1 => most as u16,
                _ => self.next(most + 1) as u16,
            };
            (0..count).map(|_| one()).collect()
        }
    }

    const WIDTH_MBS: usize = 3;
    const HEIGHT_MBS: usize = 4;

    /// A picture of noise and its planes. In two fields, if `in_fields`.
    fn picture(format: SampleFormat, in_fields: bool, noise: &mut Noise) -> (Picture, [Vec<u16>; 3]) {
        let sizes = format.mb_sizes();
        let planes: [Vec<u16>; 3] = std::array::from_fn(|plane| {
            let (columns, lines) = sizes[plane];
            let count = columns * WIDTH_MBS * lines * HEIGHT_MBS;
            noise.samples(count, (1 << format.depths[plane.min(1)]) - 1)
        });
        let stash = Default::default();
        let (picture, mut writers) = if in_fields {
            let (picture, writers) = Picture::in_fields(format, WIDTH_MBS, HEIGHT_MBS, &stash);
            (picture, Vec::from(writers))
        } else {
            let (picture, writer) = Picture::of(format, WIDTH_MBS, HEIGHT_MBS, &stash);
            (picture, vec![writer])
        };
        let fields = writers.len();
        for row in 0..HEIGHT_MBS / fields {
            for (parity, writer) in writers.iter_mut().enumerate() {
                for (plane, samples) in planes.iter().enumerate() {
                    let (width, lines) = (sizes[plane].0 * WIDTH_MBS, sizes[plane].1);
                    let of_field = samples.chunks_exact(width).skip(parity).step_by(fields);
                    for line in of_field.skip(row * lines).take(lines) {
                        writer.wide_lines(plane, line);
                    }
                }
                writer.end_row();
            }
        }
        (picture, planes)
    }

    /// Table 8-12: the samples of 8.4.2.2.1 by their letters.
    fn luma_at(at: &dyn Fn(i32, i32) -> i32, most: i32, (dx, dy): (i32, i32)) -> i32 {
        let across = |y: i32| taps(std::array::from_fn(|i| at(i as i32 - 2, y)));
        let down = |x: i32| taps(std::array::from_fn(|i| at(x, i as i32 - 2)));
        let half = |sum: i32| ((sum + 16) >> 5).clamp(0, most);
        let mean = |a: i32, b: i32| (a + b + 1) >> 1;
        let (b, h, m, s) = (half(across(0)), half(down(0)), half(down(1)), half(across(1)));
        let j = taps(std::array::from_fn(|i| across(i as i32 - 2)));
        let j = ((j + 512) >> 10).clamp(0, most);
        match (dx, dy) {
            (0, 0) => at(0, 0),
            (1, 0) => mean(at(0, 0), b),
            (2, 0) => b,
            (3, 0) => mean(at(1, 0), b),
            (0, 1) => mean(at(0, 0), h),
            (0, 2) => h,
            (0, 3) => mean(at(0, 1), h),
            (1, 1) => mean(b, h),
            (2, 1) => mean(b, j),
            (3, 1) => mean(b, m),
            (1, 2) => mean(h, j),
            (2, 2) => j,
            (3, 2) => mean(j, m),
            (1, 3) => mean(h, s),
            (2, 3) => mean(j, s),
            _ => mean(s, m),
        }
    }

    /// Blocks of all sizes, wherever their vectors point, in every format and
    /// from frames and fields, against the formulas sample by sample.
    #[test]
    fn blocks_are_predicted_as_the_standard_has_it() {
        let noise = &mut Noise(1);
        for (chroma, depths) in [
            (Chroma::Quarter, [10, 10]),
            (Chroma::Half, [8, 12]),
            (Chroma::Full, [14, 14]),
            (Chroma::Half, [14, 9]),
        ] {
            let format = SampleFormat { chroma, depths, ..SampleFormat::COMMON };
            for (in_fields, part) in [
                (false, Structure::Frame),
                (false, Structure::Bottom),
                (true, Structure::Frame),
                (true, Structure::Top),
            ] {
                let (picture, planes) = picture(format, in_fields, noise);
                let reference = RefPicture { picture: &picture, part };
                let mut scratch = Scratch::default();
                for round in 0..400 {
                    let plane = round % 3;
                    let (columns, lines) = format.mb_sizes()[plane];
                    let depth = format.depths[plane.min(1)];
                    let most = (1 << depth) - 1;
                    let shape = match plane == 0 || chroma == Chroma::Full {
                        true => Shape::Luma,
                        false => Shape::Chroma(chroma),
                    };
                    let (width, height) =
                        [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)][round / 3 % 7];
                    let at = (4 * noise.next(12) as i32, 4 * noise.next(12) as i32);
                    let mut mv = || noise.next(200) as i32 - 100;
                    let mvs = [(mv(), mv()), (mv(), mv())];
                    let two = noise.next(2) == 1;
                    let mut weight = || Weight {
                        log2_denom: 3,
                        weight: noise.next(120) as i32 - 60,
                        offset: noise.next(100) as i32 - 50,
                    };
                    let combine = match round % 4 {
                        0 | 1 => Combine::Plain,
                        _ => Combine::Weighted([weight(), weight()]),
                    };

                    let mut out = vec![0; 24 * 20];
                    let to = Place { first: 24 + 3, stride: 24 };
                    let (w, h) = (width * columns / 16, height * lines / 16);
                    let source = reference.wide(plane);
                    let prediction = Prediction {
                        plane: &mut out,
                        to,
                        height: h,
                        shape,
                        at,
                        sources: [Some((source, mvs[0])), two.then_some((source, mvs[1]))],
                        combine,
                        depth,
                    };
                    prediction.run(w, &mut scratch);

                    let (step, first) = match part {
                        Structure::Frame => (1, 0),
                        Structure::Top => (2, 0),
                        Structure::Bottom => (2, 1),
                    };
                    let (all, high) = (columns * WIDTH_MBS, lines * HEIGHT_MBS / step);
                    let sample = |x: i32, y: i32| {
                        let y = y.clamp(0, high as i32 - 1) as usize * step + first;
                        i32::from(planes[plane][y * all + x.clamp(0, all as i32 - 1) as usize])
                    };
                    let predicted = |(mx, my): (i32, i32), x: i32, y: i32| {
                        if shape == Shape::Luma {
                            let (x, y) = (at.0 + (mx >> 2) + x, at.1 + (my >> 2) + y);
                            return luma_at(&|i, j| sample(x + i, y + j), most, (mx & 3, my & 3));
                        }
                        let (y, fy) = match chroma {
                            Chroma::Half => (at.1 + (my >> 2) + y, (my & 3) << 1),
                            _ => (at.1 / 2 + (my >> 3) + y, my & 7),
                        };
                        let (x, fx) = (at.0 / 2 + (mx >> 3) + x, mx & 7);
                        let upper = (8 - fx) * sample(x, y) + fx * sample(x + 1, y);
                        let lower = (8 - fx) * sample(x, y + 1) + fx * sample(x + 1, y + 1);
                        ((8 - fy) * upper + fy * lower + 32) >> 6
                    };
                    for y in 0..20 {
                        for x in 0..24 {
                            let got = i32::from(out[y * 24 + x]);
                            let inside = (3..3 + w).contains(&x) && (1..1 + h).contains(&y);
                            if !inside {
                                assert_eq!(got, 0, "{round}: beside the block");
                                continue;
                            }
                            let of = |mv| predicted(mv, x as i32 - 3, y as i32 - 1);
                            let (a, b) = (of(mvs[0]), of(mvs[1]));
                            let want = match (combine, two) {
                                (Combine::Plain, false) => a,
                                (Combine::Plain, true) => (a + b + 1) >> 1,
                                (Combine::Weighted([v, _]), false) => {
                                    ((a * v.weight + 4) >> 3) + (v.offset << (depth - 8))
                                }
                                (Combine::Weighted([v, w]), true) => {
                                    let offset = (v.offset << (depth - 8)) + (w.offset << (depth - 8));
                                    ((a * v.weight + b * w.weight + 8) >> 4) + ((offset + 1) >> 1)
                                }
                            };
                            let want = want.clamp(0, most);
                            assert_eq!(got, want, "{format:?} {part:?} {round}: {x}, {y}");
                        }
                    }
                }
            }
        }
    }
}
