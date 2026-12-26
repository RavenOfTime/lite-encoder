//! The block inter prediction process (7.11.3.4): the filters between the
//! samples of a reference, with the rounding of 7.11.3.2.
//!
//! The filters work on strips of 16 columns, or of eight in a narrow block.
//! Every coefficient of the specification's filters is even, so the tables
//! hold the halves: with 8 bit samples a sum then fits in 16 bits. Other sums
//! need 32 bits and work on pairs, whose two products one instruction adds.
//!
//! The filters are kernels for [`crate::avx2`]. Each step is a loop of its own
//! over the rows of a strip, and so simple a loop is what the compiler turns
//! into vectors of all its columns.

use super::inter::{Pieces, Source, BIAS, MAX_BLOCK};
use crate::avx2::{self, Kernel};

/// Rows of a strip with the seven more that a filter looks at.
const STRIP_ROWS: usize = MAX_BLOCK + 7;
/// Samples in a row and rows of what a block can need from a reference that
/// is twice as large.
const MAX_SOURCE: usize = 2 * MAX_BLOCK + 8;
const EDGE_STRIDE: usize = MAX_SOURCE;

/// Rounding and clipping of 7.11.3.1 and 7.11.3.2. With `PREP` the result is
/// one of two predictions to be combined, an `i16` in the bits of a `u16`,
/// [`BIAS`] lower when the samples have more than 8 bits. Without it the
/// result is a sample.
#[derive(Debug, Clone, Copy)]
pub struct Rounding<const PREP: bool> {
    pub bit_depth: u8,
}

/// See [`Rounding`].
pub trait Output: Copy {
    /// `InterRound0`.
    fn first_shift(self) -> u32;
    /// The result from a sum of the second filter with whole coefficients.
    fn finish(self, sum: i32) -> u16;
}

impl<const PREP: bool> Output for Rounding<PREP> {
    fn first_shift(self) -> u32 {
        if self.bit_depth == 12 { 5 } else { 3 }
    }

    #[inline(always)]
    fn finish(self, sum: i32) -> u16 {
        let (round, shift) = self.second();
        // The sum is twice that with halved coefficients.
        self.close((sum + 2 * round) >> (shift + 1))
    }
}

impl<const PREP: bool> Rounding<PREP> {
    /// For a sum of halved coefficients and samples along a row, when there
    /// is no filter down the columns: what to add and how far to shift. The
    /// second filter would only multiply by 128, so its rounding is part of
    /// this one.
    fn along(self) -> (i32, u32) {
        let first = if self.bit_depth == 12 { 8 } else { 2 };
        if PREP { self.first() } else { (32 + first, 6) }
    }

    /// The same without a filter along the rows.
    fn down(self) -> (i32, u32) {
        if PREP { self.first() } else { (32, 6) }
    }

    /// `InterRound0`, for halved coefficients.
    fn first(self) -> (i32, u32) {
        if self.bit_depth == 12 { (8, 4) } else { (2, 2) }
    }

    /// `InterRound1`, for halved coefficients.
    fn second(self) -> (i32, u32) {
        match (PREP, self.bit_depth) {
            (true, _) => (32, 6),
            (false, 12) => (128, 8),
            (false, _) => (512, 10),
        }
    }

    /// `Clip1()`, or the bias of a prediction.
    #[inline(always)]
    fn close(self, value: i32) -> u16 {
        if PREP {
            (value - self.bias()) as i16 as u16
        } else {
            value.clamp(0, (1 << self.bit_depth) - 1) as u16
        }
    }

    /// How much lower the result is kept.
    #[inline(always)]
    fn bias(self) -> i32 {
        if PREP && self.bit_depth > 8 { BIAS } else { 0 }
    }
}

/// A pair of coefficients as often as there are products of it at once.
type Pairs = [i16; 16];

/// The eight coefficients of a filter.
struct Taps {
    taps: [i16; 8],
    /// Whether the first and the last one are 0, as in most filters.
    is_short: bool,
}

impl Taps {
    fn new(taps: &[i8; 8]) -> Taps {
        Taps { taps: taps.map(i16::from), is_short: taps[0] | taps[7] == 0 }
    }

    /// The pairs of the coefficients in the middle, each times `scale`.
    fn pairs(&self, scale: i16) -> [TapPairs; 2] {
        let first = usize::from(self.is_short);
        let of = |k: usize, i: usize| {
            self.taps.get(first + 2 * k + i % 2).map_or(0, |tap| tap * scale)
        };
        [std::array::from_fn(|k| std::array::from_fn(|i| of(k, i))); 2]
    }
}

/// The pairs of a filter. There are two copies, for the even and the odd rows:
/// if every row had the same ones, the compiler would take them apart once
/// before its loop, and not find the instruction that adds two products.
type TapPairs = [Pairs; 4];

/// Buffers of the filters. Each block writes what it reads.
pub struct Buffers {
    /// A part of a reference with the samples outside of it.
    edge: Box<[u16]>,
    /// The first pass from a reference of another size.
    wide_rows: Box<[[i16; MAX_BLOCK]]>,
    strip: Box<Strip>,
}

/// What the filters keep of a strip of 8 or 16 columns.
struct Strip {
    /// Rows of a reference with more than 8 bits, one behind the other.
    source: [[i16; 32]; STRIP_ROWS],
    /// The rows after the first filter or straight from the reference.
    rows: [i16; 16 * STRIP_ROWS],
    /// Each row with the next one, their samples in turns.
    pairs: [Pairs; STRIP_ROWS],
    /// The sums along the rows for the even and for the odd columns, or those
    /// down the columns for the first and the last eight.
    even: [i32; 8 * STRIP_ROWS],
    odd: [i32; 8 * STRIP_ROWS],
}

impl Strip {
    /// Runs [`Columns`] on the rows for `h` results.
    fn columns<const L: usize, const H: usize, const N: usize, const SHIFT: u32>(
        &mut self,
        h: usize,
        last: Last,
        out: (&mut [u16], usize, usize),
    ) {
        let Strip { rows, pairs, even, odd, .. } = self;
        let rows = &rows.as_chunks::<L>().0[..h + 7];
        let sums = [even.as_chunks_mut().0, odd.as_chunks_mut().0];
        avx2::run(Columns::<L, H, N, SHIFT> { rows, pairs, sums, last, out });
    }
}

impl Default for Buffers {
    fn default() -> Self {
        Buffers {
            edge: vec![0; EDGE_STRIDE * MAX_SOURCE].into(),
            wide_rows: vec![[0; MAX_BLOCK]; MAX_SOURCE].into(),
            strip: Box::new(Strip {
                source: [[0; 32]; STRIP_ROWS],
                rows: [0; 16 * STRIP_ROWS],
                pairs: [[0; 16]; STRIP_ROWS],
                even: [0; 8 * STRIP_ROWS],
                odd: [0; 8 * STRIP_ROWS],
            }),
        }
    }
}

/// The first `N` samples of each row, as long as there are rows. The
/// iterators of the standard library would begin with a division.
#[inline(always)]
fn lines<const N: usize>(mut data: &[u16], stride: usize) -> impl Iterator<Item = &[u16; N]> {
    std::iter::from_fn(move || {
        let line = data.first_chunk();
        data = data.get(stride..).unwrap_or_default();
        line
    })
}

/// The block inter prediction process from a reference of the same size:
/// `w` by `h` samples from the position `start` in sixteenths of a sample.
/// Whole blocks are 2, 4 or a multiple of 8 samples wide.
#[allow(clippy::too_many_arguments)]
pub fn predict_unscaled<const PREP: bool>(
    rounding: Rounding<PREP>,
    source: Source,
    start: (i32, i32),
    filters: [&[[i8; 8]; 16]; 2],
    (w, h): (usize, usize),
    out: &mut [u16],
    out_stride: usize,
    buffers: &mut Buffers,
) {
    let (x, y) = (start.0 >> 4, start.1 >> 4);
    let filter = |of: &[[i8; 8]; 16], at: i32| {
        (at & 15 != 0).then(|| Taps::new(&of[(at & 15) as usize]))
    };
    let along = filter(filters[1], start.0);
    let down = filter(filters[0], start.1);
    let (before_x, more_x) = if along.is_some() { (3, 7) } else { (0, 0) };
    let (before_y, more_y) = if down.is_some() { (3, 7) } else { (0, 0) };
    let whole = w.next_multiple_of(8);
    let Buffers { edge, strip, .. } = buffers;
    let source = source.pieces(
        x - before_x,
        y - before_y,
        whole + more_x,
        h + more_y,
        edge,
        EDGE_STRIDE,
    );
    let block = Block { source, size: (w, h), out, out_stride, strip };
    // A block of at least 16 columns is done in strips of 16.
    if w < 16 {
        block.predict::<PREP, 8, 4, 1, 15>(rounding, along, down);
    } else {
        block.predict::<PREP, 16, 8, 2, 23>(rounding, along, down);
    }
}

/// `h` rows of a block without a fraction, from rows `stride` samples apart.
fn copy<const PREP: bool>(
    rounding: Rounding<PREP>,
    data: &[u16],
    stride: usize,
    (w, h): (usize, usize),
    out: &mut [u16],
    out_stride: usize,
) {
    let shift = match (PREP, rounding.bit_depth) {
        (false, _) => 0,
        (true, 12) => 2,
        (true, _) => 4,
    };
    let bias = rounding.bias() as u16;
    match w {
        16.. => avx2::run(Whole::<16> { data, stride, size: (w, h), shift, bias, out, out_stride }),
        8.. => avx2::run(Whole::<8> { data, stride, size: (8, h), shift, bias, out, out_stride }),
        4.. => avx2::run(Whole::<4> { data, stride, size: (4, h), shift, bias, out, out_stride }),
        _ => avx2::run(Whole::<2> { data, stride, size: (2, h), shift, bias, out, out_stride }),
    }
}

/// See [`copy`]. A block is `L` samples wide, or a multiple of 16 with `L` 16.
struct Whole<'a, const L: usize> {
    data: &'a [u16],
    stride: usize,
    size: (usize, usize),
    /// How many more bits the results have, and how much lower they are.
    shift: u32,
    bias: u16,
    out: &'a mut [u16],
    out_stride: usize,
}

impl<const L: usize> Kernel for Whole<'_, L> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { data, stride, size: (w, h), shift, bias, out, out_stride } = self;
        let w = if L < 16 { L } else { w };
        for y in 0..h {
            let row = data[y * stride..][..w].as_chunks::<L>().0;
            let out = out[y * out_stride..][..w].as_chunks_mut::<L>().0;
            for (out, row) in out.iter_mut().zip(row) {
                *out = row.map(|sample| (sample << (shift & 15)).wrapping_sub(bias));
            }
        }
    }
}

/// A block to be filtered, in strips of `L` columns.
struct Block<'a> {
    /// The block in the reference. It starts three rows above and three
    /// samples to the left of its place when there is a filter that way.
    source: Pieces<'a>,
    size: (usize, usize),
    out: &'a mut [u16],
    out_stride: usize,
    strip: &'a mut Strip,
}

// The numbers of lanes that belong together: `L` columns are `2 * M` and
// `8 * H`, and a filter along the rows sees `S`, which is seven more.
impl Block<'_> {
    fn predict<
        const PREP: bool,
        const L: usize,
        const M: usize,
        const H: usize,
        const S: usize,
    >(
        self,
        rounding: Rounding<PREP>,
        along: Option<Taps>,
        down: Option<Taps>,
    ) {
        let is_small = rounding.bit_depth == 8;
        let range = if PREP { (i16::MIN, i16::MAX) } else { (0, (1 << rounding.bit_depth) - 1) };
        // The kernels shift by a constant. Where that is more than has to be,
        // the coefficients and what is added are larger in return.
        let scaled = |(add, shift): (i32, u32), bias: i32, wanted: u32| {
            ((add - (bias << shift)) << (wanted - shift), 1 << (wanted - shift))
        };
        let bias = rounding.bias();
        match (along, down) {
            (None, None) => {
                let Block { source, size: (w, _), out, out_stride, .. } = self;
                for (data, rows) in source.iter() {
                    let out = &mut out[rows.start * out_stride..];
                    copy(rounding, data, source.stride, (w, rows.len()), out, out_stride);
                }
            }
            (Some(along), None) => {
                let (add, scale) = scaled(rounding.along(), bias, ONLY_SHIFT);
                let (block, taps, pairs) = (self, along.taps, along.pairs(scale));
                match (is_small, along.is_short) {
                    (true, true) => avx2::run(AlongSmall::<L, S, 6, PREP> { block, taps }),
                    (true, false) => avx2::run(AlongSmall::<L, S, 8, PREP> { block, taps }),
                    (false, true) => {
                        avx2::run(Along::<L, M, S, 6> { block, pairs: &pairs, add, range });
                    }
                    (false, false) => {
                        avx2::run(Along::<L, M, S, 8> { block, pairs: &pairs, add, range });
                    }
                }
            }
            (None, Some(down)) => {
                let (add, scale) = scaled(rounding.down(), bias, ONLY_SHIFT);
                let (block, taps, pairs) = (self, down.taps, down.pairs(scale));
                match (is_small, down.is_short) {
                    (true, true) => avx2::run(DownSmall::<L, 6, PREP> { block, taps }),
                    (true, false) => avx2::run(DownSmall::<L, 8, PREP> { block, taps }),
                    (false, true) => block.down::<L, H, 6>((&pairs, add, range)),
                    (false, false) => block.down::<L, H, 8>((&pairs, add, range)),
                }
            }
            (Some(along), Some(down)) => {
                let (add, scale) = scaled(rounding.first(), 0, FIRST_SHIFT);
                let pairs = along.pairs(scale);
                let first =
                    if is_small { First::Small(&along.taps) } else { First::Large(&pairs, add) };
                let (add, scale) = scaled(rounding.second(), bias, LAST_SHIFT);
                let last = (&down.pairs(scale), add, range);
                match (along.is_short, down.is_short) {
                    (true, true) => self.both::<L, M, H, S, 6, 6>(first, last),
                    (true, false) => self.both::<L, M, H, S, 6, 8>(first, last),
                    (false, true) => self.both::<L, M, H, S, 8, 6>(first, last),
                    (false, false) => self.both::<L, M, H, S, 8, 8>(first, last),
                }
            }
        }
    }

    /// A filter down the columns of samples with more than 8 bits and nothing
    /// else.
    fn down<const L: usize, const H: usize, const N: usize>(self, last: Last) {
        let Block { source, size: (w, h), out, out_stride, strip } = self;
        for x in (0..w).step_by(L) {
            load::<L, L>(&source, x, &mut strip.rows.as_chunks_mut::<L>().0[..h + 7]);
            strip.columns::<L, H, N, ONLY_SHIFT>(h, last, (&mut out[x..], out_stride, w - x));
        }
    }

    /// A filter along the rows and then one down the columns.
    fn both<
        const L: usize,
        const M: usize,
        const H: usize,
        const S: usize,
        const ALONG: usize,
        const DOWN: usize,
    >(
        self,
        first: First,
        last: Last,
    ) {
        let Block { source, size: (w, h), out, out_stride, strip } = self;
        let source = &source;
        for x in (0..w).step_by(L) {
            match first {
                First::Small(taps) => {
                    let rows = &mut strip.rows.as_chunks_mut::<L>().0[..h + 7];
                    avx2::run(Rows::<L, S, ALONG> { source, x, taps, rows });
                }
                First::Large(pairs, add) => {
                    let h = h + 7;
                    avx2::run(LargeRows::<L, M, S, ALONG> { source, x, h, pairs, add, strip });
                }
            }
            strip.columns::<L, H, DOWN, LAST_SHIFT>(h, last, (&mut out[x..], out_stride, w - x));
        }
    }
}

/// The first of two filters: its coefficients, for more than 8 bits in pairs
/// and with what is added to the sums.
#[derive(Clone, Copy)]
enum First<'a> {
    Small(&'a [i16; 8]),
    Large(&'a [TapPairs; 2], i32),
}

/// The last filter down the columns: its coefficients, what is added to the
/// sums, and the range of the results.
type Last<'a> = (&'a [TapPairs; 2], i32, (i16, i16));

/// How far the sums of an only filter are shifted.
const ONLY_SHIFT: u32 = 6;
/// The same for the first of two filters, for samples of more than 8 bits.
const FIRST_SHIFT: u32 = 4;
/// And for the second one.
const LAST_SHIFT: u32 = 15;

/// A filter along the rows of 8 bit samples and nothing else.
struct AlongSmall<'a, const L: usize, const S: usize, const N: usize, const PREP: bool> {
    block: Block<'a>,
    taps: [i16; 8],
}

impl<const L: usize, const S: usize, const N: usize, const PREP: bool> Kernel
    for AlongSmall<'_, L, S, N, PREP>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Block { source, size: (w, _), out, out_stride, .. } = self.block;
        let add = if PREP { 2 } else { 34 };
        for (data, rows) in source.iter() {
            let out = &mut out[rows.start * out_stride..];
            for x in (0..w).step_by(L) {
                let lines = lines::<S>(&data[x..], source.stride);
                for (line, out) in lines.zip(out[x..].chunks_mut(out_stride)).take(rows.len()) {
                    let sum = weigh::<L, N>(|k, i| line[k + i] as i16, &self.taps, add);
                    put(out, w - x, close_small::<L, PREP>(&sum));
                }
            }
        }
    }
}

/// A filter down the columns of 8 bit samples and nothing else.
struct DownSmall<'a, const L: usize, const N: usize, const PREP: bool> {
    block: Block<'a>,
    taps: [i16; 8],
}

impl<const L: usize, const N: usize, const PREP: bool> Kernel for DownSmall<'_, L, N, PREP> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Block { source, size: (w, h), out, out_stride, strip } = self.block;
        let add = if PREP { 2 } else { 32 };
        let rows = &mut strip.rows.as_chunks_mut::<L>().0[..h + 7];
        for x in (0..w).step_by(L) {
            load::<L, L>(&source, x, rows);
            let lines = rows.array_windows::<8>().zip(out[x..].chunks_mut(out_stride));
            for (rows, out) in lines {
                let sum = weigh::<L, N>(|k, i| rows[k][i], &self.taps, add);
                put(out, w - x, close_small::<L, PREP>(&sum));
            }
        }
    }
}

/// A filter along the rows of samples with more than 8 bits and nothing else.
struct Along<'a, const L: usize, const M: usize, const S: usize, const N: usize> {
    block: Block<'a>,
    pairs: &'a [TapPairs; 2],
    add: i32,
    /// Of the results.
    range: (i16, i16),
}

impl<const L: usize, const M: usize, const S: usize, const N: usize> Kernel
    for Along<'_, L, M, S, N>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Block { source, size: (w, h), out, out_stride, strip } = self.block;
        for x in (0..w).step_by(L) {
            let (even, odd) = sums_along::<L, M, S, N>(&source, x, h, self.pairs, self.add, strip);
            for ((even, odd), out) in even.iter().zip(odd).zip(out[x..].chunks_mut(out_stride)) {
                put(out, w - x, limit(&join::<L, M, ONLY_SHIFT>(even, odd), self.range));
            }
        }
    }
}

/// The first of two filters, along the rows of 8 bit samples from column `x`
/// on.
struct Rows<'a, const L: usize, const S: usize, const N: usize> {
    source: &'a Pieces<'a>,
    x: usize,
    taps: &'a [i16; 8],
    rows: &'a mut [[i16; L]],
}

impl<const L: usize, const S: usize, const N: usize> Kernel for Rows<'_, L, S, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (data, range) in self.source.iter() {
            let lines = lines::<S>(&data[self.x..], self.source.stride);
            for (row, line) in self.rows[range].iter_mut().zip(lines) {
                let sum = weigh::<L, N>(|k, i| line[k + i] as i16, self.taps, 2);
                *row = close_small::<L, true>(&sum).map(|value| value as i16);
            }
        }
    }
}

/// The same for `h` rows of samples with more than 8 bits.
struct LargeRows<'a, const L: usize, const M: usize, const S: usize, const N: usize> {
    source: &'a Pieces<'a>,
    x: usize,
    h: usize,
    pairs: &'a [TapPairs; 2],
    add: i32,
    strip: &'a mut Strip,
}

impl<const L: usize, const M: usize, const S: usize, const N: usize> Kernel
    for LargeRows<'_, L, M, S, N>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { source, x, h, pairs, add, strip } = self;
        sums_along::<L, M, S, N>(source, x, h, pairs, add, strip);
        let sums = strip.even.as_chunks::<M>().0.iter().zip(strip.odd.as_chunks::<M>().0);
        let rows = &mut strip.rows.as_chunks_mut::<L>().0[..h];
        for (row, (even, odd)) in rows.iter_mut().zip(sums) {
            *row = join::<L, M, FIRST_SHIFT>(even, odd);
        }
    }
}

/// `N` rows, or `N` places in a row, weighted. With 8 bit samples a sum fits
/// in 16 bits: no filter's coefficients of one sign add up to more than 92.
/// `at` gets a number from 0 to 7.
#[inline(always)]
fn weigh<const L: usize, const N: usize>(
    at: impl Fn(usize, usize) -> i16,
    taps: &[i16; 8],
    add: i16,
) -> [i16; L] {
    let mut sum = [add; L];
    for (k, &tap) in taps.iter().enumerate().skip((8 - N) / 2).take(N) {
        for (i, sum) in sum.iter_mut().enumerate() {
            *sum = sum.wrapping_add(at(k, i).wrapping_mul(tap));
        }
    }
    sum
}

/// The results of the only filter of 8 bit samples, or of the first one.
#[inline(always)]
fn close_small<const L: usize, const PREP: bool>(sum: &[i16; L]) -> [u16; L] {
    sum.map(|sum| if PREP { (sum >> 2) as u16 } else { (sum >> 6).clamp(0, 255) as u16 })
}

/// Writes a row of a strip with `left` columns up to the end of the block.
#[inline(always)]
fn put<const L: usize>(out: &mut [u16], left: usize, row: [u16; L]) {
    if left >= L {
        out[..L].copy_from_slice(&row);
    } else {
        out[..left].copy_from_slice(&row[..left]);
    }
}

#[inline(always)]
fn limit<const L: usize>(row: &[i16; L], (least, most): (i16, i16)) -> [u16; L] {
    row.map(|value| value.max(least).min(most) as u16)
}

/// Takes the columns from `x` on from the reference.
#[inline(always)]
fn load<const L: usize, const W: usize>(source: &Pieces, x: usize, rows: &mut [[i16; W]]) {
    for (data, range) in source.iter() {
        for (row, line) in rows[range].iter_mut().zip(lines::<L>(&data[x..], source.stride)) {
            row[..L].copy_from_slice(&line.map(|sample| sample as i16));
        }
    }
}

/// Adds products two by two, for which there is an instruction. The compiler
/// finds it in this order.
#[inline(always)]
fn add_products<const L: usize, const M: usize>(
    values: &[i16; L],
    taps: &[i16; L],
    sums: &mut [i32; M],
) {
    let mut products = [0; L];
    for i in 0..L {
        products[i] = i32::from(values[i]) * i32::from(taps[i]);
    }
    for i in 0..M {
        sums[i] += products[2 * i + 1] + products[2 * i];
    }
}

/// The sums of a filter along `count` rows from column `x` on, those of the
/// even and those of the odd columns. A pair of coefficients meets the samples
/// for the even ones side by side, and one sample further those for the odd
/// ones, so none has to be moved.
#[inline(always)]
fn sums_along<'a, const L: usize, const M: usize, const S: usize, const N: usize>(
    source: &Pieces,
    x: usize,
    count: usize,
    pairs: &[TapPairs; 2],
    add: i32,
    strip: &'a mut Strip,
) -> (&'a [[i32; M]], &'a [[i32; M]]) {
    let Strip { source: lines, even, odd, .. } = strip;
    let lines = &mut lines[..count];
    // From here the rows follow each other at a constant distance, which makes
    // the short loops below twice as fast.
    load::<S, 32>(source, x, lines);
    let mut sums = [even, odd].map(|sums| &mut sums.as_chunks_mut::<M>().0[..count]);
    for (odd, sums) in sums.iter_mut().enumerate() {
        sums.fill([add; M]);
        // One pass for each pair. With all of them in one loop there is no
        // vector code for 16 bytes.
        #[allow(clippy::needless_range_loop)]
        for k in 0..N / 2 {
            let at = (8 - N) / 2 + 2 * k + odd;
            for (y, (sums, line)) in sums.iter_mut().zip(&*lines).enumerate() {
                let taps = pairs[y & 1][k].first_chunk().expect("L is 16 at most");
                let values = line[at..].first_chunk().expect("a row has 32");
                add_products::<L, M>(values, taps, sums);
            }
        }
    }
    let [even, odd] = sums;
    (even, odd)
}

/// The results of a row from the sums of its even and its odd columns. All of
/// them fit in 16 bits.
#[inline(always)]
fn join<const L: usize, const M: usize, const SHIFT: u32>(
    even: &[i32; M],
    odd: &[i32; M],
) -> [i16; L] {
    let mut both = [0; M];
    for i in 0..M {
        both[i] = (even[i] >> SHIFT) as u32 & 0xffff | (odd[i] as u32) << (16 - SHIFT) & !0xffff;
    }
    let mut row = [0; L];
    for i in 0..M {
        row[2 * i] = both[i] as i16;
        row[2 * i + 1] = (both[i] >> 16) as i16;
    }
    row
}

/// A filter down the columns of a strip, with 32 bits for the sums.
struct Columns<'a, const L: usize, const H: usize, const N: usize, const SHIFT: u32> {
    /// Seven more than in the results.
    rows: &'a [[i16; L]],
    pairs: &'a mut [Pairs],
    /// For the first eight columns and for the others.
    sums: [&'a mut [[i32; 8]]; 2],
    last: Last<'a>,
    /// The place of the results, the samples from row to row and the columns up
    /// to the end of the block.
    out: (&'a mut [u16], usize, usize),
}

impl<const L: usize, const H: usize, const N: usize, const SHIFT: u32> Kernel
    for Columns<'_, L, H, N, SHIFT>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { rows, pairs, mut sums, last: (taps, add, range), out } = self;
        let (out, out_stride, left) = out;
        for (half, sums) in sums.iter_mut().enumerate().take(H) {
            let pairs = &mut pairs[..rows.len() - 1];
            for ([a, b], pairs) in rows.array_windows::<2>().zip(&mut *pairs) {
                // Copies, since the compiler doesn't know that `pairs` lies
                // somewhere else.
                let [a, b]: [[i16; 8]; 2] =
                    [a, b].map(|row| *row[8 * half..].first_chunk().expect("L is 8 or 16"));
                for i in 0..8 {
                    pairs[2 * i] = a[i];
                    pairs[2 * i + 1] = b[i];
                }
            }
            let sums = &mut sums[..rows.len() - 7];
            sums.fill([add; 8]);
            for k in 0..N / 2 {
                let pairs = &pairs[(8 - N) / 2 + 2 * k..];
                for (y, (sums, pairs)) in sums.iter_mut().zip(pairs).enumerate() {
                    add_products::<16, 8>(pairs, &taps[y & 1][k], sums);
                }
            }
        }
        let count = rows.len() - 7;
        let [first, second] = sums.map(|sums| &sums[..count]);
        for ((first, second), out) in first.iter().zip(second).zip(out.chunks_mut(out_stride)) {
            let mut row = [0; L];
            for (half, sums) in [first, second].into_iter().enumerate().take(H) {
                for i in 0..8 {
                    // The limits are those of the type, which there is an
                    // instruction for.
                    let sum = (sums[i] >> SHIFT).clamp(-0x8000, 0x7fff) as i16;
                    row[8 * half + i] = sum.max(range.0).min(range.1) as u16;
                }
            }
            put(out, left, row);
        }
    }
}

/// The block inter prediction process (7.11.3.4) from a reference of another
/// size: every sample has its own position, `step` apart in 1024ths of a
/// sample.
#[allow(clippy::too_many_arguments)]
pub fn predict_scaled<const PREP: bool>(
    rounding: Rounding<PREP>,
    source: Source,
    start: (i32, i32),
    step: (i32, i32),
    filters: [&[[i8; 8]; 16]; 2],
    (w, h): (usize, usize),
    out: &mut [u16],
    out_stride: usize,
    buffers: &mut Buffers,
) {
    // Whole samples and the filter for the fraction.
    let position = |start: i32, step: i32, i: usize, filter: usize| {
        let p = (start & 1023) + step * i as i32;
        ((p >> 10) as usize, &filters[filter][(p >> 6 & 15) as usize])
    };
    let source_w = position(start.0, step.0, w - 1, 1).0 + 8;
    let source_h = position(start.1, step.1, h - 1, 0).0 + 8;
    let (data, stride) = source.area(
        (start.0 >> 10) - 3,
        (start.1 >> 10) - 3,
        source_w,
        source_h,
        &mut buffers.edge,
        EDGE_STRIDE,
    );
    let sum_of = |samples: [i32; 8], taps: &[i8; 8]| -> i32 {
        samples.iter().zip(taps).map(|(s, &t)| s * i32::from(t)).sum()
    };
    let rows = &mut buffers.wide_rows[..source_h];
    let (add, shift) = rounding.first();
    for (y, row) in rows.iter_mut().enumerate() {
        for (c, value) in row[..w].iter_mut().enumerate() {
            let (at, taps) = position(start.0, step.0, c, 1);
            let samples: &[u16; 8] =
                data[y * stride + at..].first_chunk().expect("the area holds them");
            let samples = samples.map(i32::from);
            *value = ((sum_of(samples, taps) + add) >> shift) as i16;
        }
    }
    let (add, shift) = rounding.second();
    for (r, out) in out.chunks_mut(out_stride).take(h).enumerate() {
        let (at, taps) = position(start.1, step.1, r, 0);
        let rows: &[[i16; MAX_BLOCK]; 8] =
            rows[at..at + 8].try_into().expect("the rows are filtered");
        for (c, value) in out[..w].iter_mut().enumerate() {
            let samples = std::array::from_fn(|k| i32::from(rows[k][c]));
            *value = rounding.close((sum_of(samples, taps) + add) >> shift);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::frame::Plane;
    use super::super::inter_tables::SUBPEL_FILTERS;
    use super::super::picture::{Parsed, Picture};
    use super::super::testing;
    use super::*;

    const WIDTH: usize = 40;
    /// High enough for bands of 56, 64 and 24 rows.
    const HEIGHT: usize = 144;

    /// The block inter prediction process (7.11.3.4) as it is printed, with
    /// the rounding variables of 7.11.3.2. The positions are in 1024ths of a
    /// sample.
    fn direct(
        (bit_depth, is_compound): (u8, bool),
        plane: &Plane,
        (start_x, start_y): (i32, i32),
        (step_x, step_y): (i32, i32),
        kinds: [usize; 2],
        (w, h): (usize, usize),
    ) -> Vec<i32> {
        let (first, second) = match (bit_depth, is_compound) {
            (12, false) => (5, 9),
            (12, true) => (5, 7),
            (_, false) => (3, 11),
            (_, true) => (3, 7),
        };
        let round = |v: i32, shift: u32| (v + (1 << (shift - 1))) >> shift;
        // The table has halved coefficients.
        let taps = |kind: usize, at: i32| {
            SUBPEL_FILTERS[kind][(at >> 6 & 15) as usize].map(|c| 2 * i32::from(c))
        };
        let sample = |x: i32, y: i32| {
            let x = x.clamp(0, plane.width as i32 - 1) as usize;
            let y = y.clamp(0, plane.height as i32 - 1) as usize;
            i32::from(plane.row(y)[x])
        };
        let mut out = Vec::new();
        for r in 0..h as i32 {
            let y = (start_y & 1023) + step_y * r;
            for c in 0..w as i32 {
                let x = start_x + step_x * c;
                let filter = taps(kinds[1], x);
                let row = |t: i32| {
                    let y = (start_y >> 10) + (y >> 10) + t - 3;
                    let sum = (0..8).map(|t| filter[t as usize] * sample((x >> 10) + t - 3, y));
                    round(sum.sum(), first)
                };
                let filter = taps(kinds[0], y);
                out.push(round((0..8).map(|t| filter[t as usize] * row(t)).sum(), second));
            }
        }
        out
    }

    /// A picture of samples that are random, or for an odd `seed` only the
    /// lowest and the highest, on which sums get largest.
    fn noise(seed: u32, bit_depth: u8) -> Plane {
        let mut plane = Plane::new(WIDTH, HEIGHT, (WIDTH, HEIGHT));
        let mut state = seed;
        let max = (1u32 << bit_depth) - 1;
        for sample in &mut plane.data {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let random = state >> 16;
            *sample = if seed & 1 == 0 { random & max } else { max * (random & 1) } as u16;
        }
        plane
    }

    /// The plane as the luma of a picture of its size.
    fn picture_of(plane: &Plane) -> Picture {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = (*parts.header).clone();
        let size = &mut header.size;
        (size.width, size.upscaled_width) = (WIDTH as u32, WIDTH as u32);
        size.height = HEIGHT as u32;
        (size.mi_cols, size.mi_rows) = (WIDTH as u32 / 4, HEIGHT as u32 / 4);
        // The samples beside the picture must not count.
        let sample = |i: usize, x: usize, y: usize| {
            if i == 0 && x < WIDTH && y < HEIGHT { plane.row(y)[x] } else { 0x5555 }
        };
        testing::finished(&parts.seq, &header, sample, Parsed::default())
    }

    /// Compares both kinds of prediction with the printed process.
    fn check<const PREP: bool>(bit_depth: u8) {
        let rounding = Rounding::<PREP> { bit_depth };
        let max = (1 << bit_depth) - 1;
        let bias = if bit_depth > 8 { BIAS } else { 0 };
        let mut buffers = Buffers::default();
        // Starts inside and outside the picture and right before the end of a
        // band, with and without a fraction on either side, in 16ths.
        let starts = [
            (48, 64), (53, 64), (48, 75), (-93, 71), (600, 377), (5, -200), (137, 129),
            (48, 53 * 16), (53, 53 * 16), (48, 53 * 16 + 5), (137, 117 * 16 + 7),
            (600, 118 * 16 + 9), (60, 140 * 16 + 3),
        ];
        let sizes = [(4, 4), (8, 8), (16, 8), (2, 2), (8, 16), (16, 64), (8, 128)];
        for (i, start) in starts.into_iter().enumerate() {
            let plane = noise(i as u32 + 4, bit_depth);
            let picture = picture_of(&plane);
            for (j, size) in sizes.into_iter().enumerate() {
                let kinds = [(i + j) % 6, (i + 2 * j + 1) % 6];
                let filters = kinds.map(|kind| &SUBPEL_FILTERS[kind]);
                let source = Source { picture: &picture, plane: 0, sub: (0, 0) };
                for step in [(1024, 1024), (2048, 1500), (700, 512)] {
                    // The fraction below a 16th only matters with a scale.
                    let at = (start.0 * 64, start.1 * 64);
                    let at = if step.0 == 1024 { at } else { (at.0 + 33, at.1 + 60) };
                    let mut out = vec![0; size.0 * size.1];
                    if step.0 == 1024 {
                        predict_unscaled(
                            rounding, source, start, filters, size, &mut out, size.0, &mut buffers,
                        );
                    } else {
                        predict_scaled(
                            rounding, source, at, step, filters, size, &mut out, size.0,
                            &mut buffers,
                        );
                    }
                    let expected: Vec<u16> =
                        direct((bit_depth, PREP), &plane, at, step, kinds, size)
                            .into_iter()
                            .map(|v| if PREP { v - bias } else { v.clamp(0, max) } as u16)
                            .collect();
                    assert_eq!(out, expected, "{bit_depth} bits, {start:?} {size:?} {step:?}");
                }
            }
        }
    }

    #[test]
    fn predictions_round_as_printed_at_every_bit_depth() {
        for bit_depth in [8, 10, 12] {
            check::<false>(bit_depth);
            check::<true>(bit_depth);
        }
    }
}
