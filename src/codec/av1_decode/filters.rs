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

use super::byte_filters;
use super::inter::{Piece, Pieces, Source, BIAS, MAX_BLOCK};
use super::lanes::{in_pairs, lines, lines_mut, row_by_row, spread};
use super::picture::Stored;
use super::sample::{Depth, Sample};
use crate::avx2::{self, Kernel};

/// Rows of a strip with the seven more that a filter looks at.
pub const STRIP_ROWS: usize = MAX_BLOCK + 7;
/// Samples in a row and rows of what a block can need from a reference that
/// is twice as large.
const MAX_SOURCE: usize = 2 * MAX_BLOCK + 8;
const EDGE_STRIDE: usize = MAX_SOURCE;

/// Rounding and clipping of 7.11.3.1 and 7.11.3.2. With `PREP` the result is
/// one of two predictions to be combined, an `i16`, [`BIAS`] lower when the
/// samples have more than 8 bits. Without it the result is a sample.
#[derive(Debug, Clone, Copy)]
pub struct Rounding<S, const PREP: bool> {
    pub depth: Depth<S>,
}

/// See [`Rounding`].
pub trait Output: Copy {
    /// Of the reference.
    type Sample: Stored;
    /// What the results are.
    type Value: Copy + Default;
    const PREP: bool;

    fn depth(self) -> Depth<Self::Sample>;

    /// The result for a sample that needs no filter: `shift` bits larger and
    /// `bias` lower.
    fn whole(sample: Self::Sample, shift: u32, bias: i16) -> Self::Value;

    /// `Clip1()` for a result that is a sample.
    fn limit(self, value: i16) -> Self::Value;

    /// Writes the results of a strip, of which `left` columns or all count, to
    /// rows of `stride`.
    fn store<const L: usize>(
        self,
        results: &[[i16; L]],
        samples: &mut [[Self::Sample; 16]],
        out: &mut [Self::Value],
        stride: usize,
        left: usize,
    );

    /// Results for the even and for the odd columns, in order.
    fn joined(self, even: &[i16; 16], odd: &[i16; 16]) -> [Self::Value; 32];

    /// `InterRound0`.
    fn first_shift(self) -> u32 {
        if self.depth().bits() == 12 { 5 } else { 3 }
    }

    /// The result from a sum of the second filter with whole coefficients.
    #[inline(always)]
    fn finish(self, sum: i32) -> Self::Value {
        let (round, shift) = self.second();
        // The sum is twice that with halved coefficients.
        self.close((sum + 2 * round) >> (shift + 1))
    }

    /// For a sum of halved coefficients and samples along a row, when there
    /// is no filter down the columns: what to add and how far to shift. The
    /// second filter would only multiply by 128, so its rounding is part of
    /// this one.
    fn along(self) -> (i32, u32) {
        let first = if self.depth().bits() == 12 { 8 } else { 2 };
        if Self::PREP { self.first() } else { (32 + first, 6) }
    }

    /// The same without a filter along the rows.
    fn down(self) -> (i32, u32) {
        if Self::PREP { self.first() } else { (32, 6) }
    }

    /// `InterRound0`, for halved coefficients.
    fn first(self) -> (i32, u32) {
        if self.depth().bits() == 12 { (8, 4) } else { (2, 2) }
    }

    /// The second of two filters.
    fn last_of_two(self, taps: &Taps) -> ColumnTaps {
        ColumnTaps::new::<LAST_SHIFT>(taps, self.second(), self.bias())
    }

    /// `InterRound1`, for halved coefficients.
    fn second(self) -> (i32, u32) {
        match (Self::PREP, self.depth().bits()) {
            (true, _) => (32, 6),
            (false, 12) => (128, 8),
            (false, _) => (512, 10),
        }
    }

    /// The result from a rounded sum.
    #[inline(always)]
    fn close(self, value: i32) -> Self::Value {
        self.limit((value - self.bias()).clamp(-0x8000, 0x7fff) as i16)
    }

    /// How much lower the result is kept.
    #[inline(always)]
    fn bias(self) -> i32 {
        if Self::PREP && self.depth().bits() > 8 { BIAS } else { 0 }
    }
}

impl<S: Stored> Output for Rounding<S, true> {
    type Sample = S;
    type Value = i16;
    const PREP: bool = true;

    #[inline(always)]
    fn depth(self) -> Depth<S> {
        self.depth
    }

    #[inline(always)]
    fn whole(sample: S, shift: u32, bias: i16) -> i16 {
        (sample.to_i16() << (shift & 15)).wrapping_sub(bias)
    }

    #[inline(always)]
    fn limit(self, value: i16) -> i16 {
        value
    }

    #[inline(always)]
    fn store<const L: usize>(
        self,
        results: &[[i16; L]],
        _: &mut [[S; 16]],
        out: &mut [i16],
        stride: usize,
        left: usize,
    ) {
        spread(results, out, stride, left);
    }

    #[inline(always)]
    fn joined(self, even: &[i16; 16], odd: &[i16; 16]) -> [i16; 32] {
        let mut results = [0; 32];
        for (i, pair) in results.as_chunks_mut().0.iter_mut().enumerate() {
            *pair = [even[i], odd[i]];
        }
        results
    }
}

impl<S: Stored> Output for Rounding<S, false> {
    type Sample = S;
    type Value = S;
    const PREP: bool = false;

    #[inline(always)]
    fn depth(self) -> Depth<S> {
        self.depth
    }

    #[inline(always)]
    fn whole(sample: S, _: u32, _: i16) -> S {
        sample
    }

    #[inline(always)]
    fn limit(self, value: i16) -> S {
        self.depth.clip(value)
    }

    #[inline(always)]
    fn store<const L: usize>(
        self,
        results: &[[i16; L]],
        samples: &mut [[S; 16]],
        out: &mut [S],
        stride: usize,
        left: usize,
    ) {
        if L == 16 {
            for (out, row) in lines_mut::<S, L>(out, stride).zip(results) {
                row_by_row();
                *out = row.map(|value| self.limit(value));
            }
            return;
        }
        // The compiler makes no vectors of fewer than 16 bytes, so two rows of
        // eight samples are done at once.
        let (pairs, last) = results.as_flattened().as_chunks::<16>();
        let samples = &mut samples[..pairs.len() + usize::from(!last.is_empty())];
        for (samples, row) in samples.iter_mut().zip(pairs) {
            row_by_row();
            *samples = row.map(|value| self.limit(value));
        }
        if let ([.., samples], false) = (&mut *samples, last.is_empty()) {
            for (sample, &value) in samples.iter_mut().zip(last) {
                *sample = self.limit(value);
            }
        }
        let rows = &samples.as_flattened().as_chunks::<L>().0[..results.len()];
        spread(rows, out, stride, left);
    }

    #[inline(always)]
    fn joined(self, even: &[i16; 16], odd: &[i16; 16]) -> [S; 32] {
        S::joined(even, odd, self.depth.max())
    }
}

/// A pair of coefficients as often as there are products of it at once.
type Pairs = [i16; 16];

/// The eight coefficients of a filter.
pub struct Taps {
    pub taps: [i16; 8],
    /// Whether the first and the last one are 0, as in most filters.
    pub is_short: bool,
}

impl Taps {
    fn new(taps: &[i8; 8]) -> Taps {
        Taps { taps: taps.map(i16::from), is_short: taps[0] | taps[7] == 0 }
    }
}

/// The pairs of a filter. For the sums along the rows there are two copies, for
/// the even and the odd rows: if every row had the same ones, the compiler would
/// take them apart once before its loop, and not find the instruction that adds
/// two products.
///
/// Every row loads one. Where a table happened to lie across two pages of memory
/// that took as long as the rest of the filter, so its place is a multiple of
/// the size of a vector.
#[derive(Clone, Copy)]
#[repr(align(32))]
struct TapPairs([Pairs; 4]);

impl TapPairs {
    /// The pairs of the coefficients in the middle, each times `scale`.
    fn new(taps: &Taps, scale: i16) -> TapPairs {
        let first = usize::from(taps.is_short);
        let of = |k: usize, i: usize| {
            taps.taps.get(first + 2 * k + i % 2).map_or(0, |tap| tap * scale)
        };
        TapPairs(std::array::from_fn(|k| std::array::from_fn(|i| of(k, i))))
    }
}

/// Buffers of the filters. Each block writes what it reads.
pub struct Buffers<S> {
    /// A part of a reference with the samples outside of it.
    edge: Box<[S]>,
    /// The first pass from a reference of another size.
    wide_rows: Box<[[i16; MAX_BLOCK]]>,
    strip: Box<Strip>,
    /// Results of a strip of eight columns, two rows in each.
    samples: Box<[[S; 16]]>,
}

impl<S> Buffers<S> {
    /// Room for a block from a reference, in rows of [`MAX_BLOCK`].
    pub fn edge(&mut self) -> &mut [S] {
        &mut self.edge
    }
}

/// What the filters keep of a strip of 8 or 16 columns. All rows are aligned
/// like the whole.
#[repr(align(64))]
pub struct Strip {
    /// Rows of the reference, one behind the other, so that the loops over
    /// them are simple.
    pub source: [[i16; 32]; STRIP_ROWS],
    /// The rows after the first filter or straight from the reference. A block of 32
    /// columns with 8 bit samples has twice as many, first those of the even columns.
    pub rows: [i16; 2 * 16 * STRIP_ROWS],
    /// And after a filter down their columns.
    pub results: [i16; 2 * 16 * MAX_BLOCK],
    /// Each row with the next one, their samples in turns.
    pub pairs: [[i16; 2]; 16 * STRIP_ROWS],
    /// The same for bytes: the even columns of 32, then the odd ones.
    pub bytes: [[[u8; 32]; 2]; STRIP_ROWS],
    /// The sums along the rows for the even and for the odd columns, or those
    /// of one row down the columns.
    pub even: [i32; 8 * STRIP_ROWS],
    pub odd: [i32; 8 * STRIP_ROWS],
}

impl Strip {
    /// Runs [`Columns`] on the rows for `h` results.
    fn columns<O: Output, const L: usize, const N: usize, const SHIFT: u32>(
        &mut self,
        h: usize,
        last: &ColumnTaps,
        rounding: O,
        samples: &mut [[O::Sample; 16]],
        out: Place<O>,
    ) {
        let Strip { rows, results, pairs, even, .. } = self;
        let rows = &rows.as_chunks::<L>().0[..h + 7];
        let pairs = &mut pairs.as_chunks_mut::<L>().0[..h + 6];
        let results = &mut results.as_chunks_mut::<L>().0[..h];
        let sums = even.as_chunks_mut().0;
        let columns = Columns::<O, L, N, SHIFT> {
            rows, pairs, sums, last, rounding, results, samples, out,
        };
        avx2::run(columns);
    }

    /// Makes `h` rows of [`Self::rows`] from the sums of the even and the odd
    /// columns.
    #[inline(always)]
    fn join<const L: usize, const M: usize, const SHIFT: u32>(&mut self, h: usize) -> &[[i16; L]] {
        let rows = &mut self.rows.as_chunks_mut::<L>().0[..h];
        let sums = self.even.as_chunks::<M>().0.iter().zip(self.odd.as_chunks::<M>().0);
        for (row, (even, odd)) in rows.iter_mut().zip(sums) {
            row_by_row();
            *row = join::<L, M, SHIFT>(even, odd);
        }
        rows
    }
}

impl<S: Sample> Default for Buffers<S> {
    fn default() -> Self {
        Buffers {
            edge: vec![S::default(); EDGE_STRIDE * MAX_SOURCE].into(),
            wide_rows: vec![[0; MAX_BLOCK]; MAX_SOURCE].into(),
            samples: vec![[S::default(); 16]; MAX_BLOCK / 2].into(),
            strip: Box::new(Strip {
                source: [[0; 32]; STRIP_ROWS],
                rows: [0; 2 * 16 * STRIP_ROWS],
                results: [0; 2 * 16 * MAX_BLOCK],
                pairs: [[0; 2]; 16 * STRIP_ROWS],
                bytes: [[[0; 32]; 2]; STRIP_ROWS],
                even: [0; 8 * STRIP_ROWS],
                odd: [0; 8 * STRIP_ROWS],
            }),
        }
    }
}

/// The block inter prediction process from a reference of the same size:
/// `w` by `h` samples from the position `start` in sixteenths of a sample.
/// Whole blocks are 2, 4 or a multiple of 8 samples wide.
#[allow(clippy::too_many_arguments)]
pub fn predict_unscaled<O: Output>(
    rounding: O,
    source: Source<O::Sample>,
    start: (i32, i32),
    filters: [&[[i8; 8]; 16]; 2],
    (w, h): (usize, usize),
    out: &mut [O::Value],
    out_stride: usize,
    buffers: &mut Buffers<O::Sample>,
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
    let Buffers { edge, strip, samples, .. } = buffers;
    let source = source.pieces(
        x - before_x,
        y - before_y,
        whole + more_x,
        h + more_y,
        edge,
        EDGE_STRIDE,
    );
    let block = Block { rounding, source, size: (w, h), out, out_stride, strip, samples };
    if along.is_none() && down.is_none() {
        block.copy();
    } else if O::Sample::IS_SMALL {
        byte_filters::predict(block, along, down);
    // A block of at least 16 columns is done in strips of 16.
    } else if w < 16 {
        block.predict::<8, 4, 15>(along, down);
    } else {
        block.predict::<16, 8, 23>(along, down);
    }
}

impl<O: Output> Block<'_, O> {
    /// A block without a fraction.
    fn copy(self) {
        let Block { rounding, source, size: (w, _), out, out_stride, .. } = self;
        for Piece { data, stride, rows } in source.iter() {
            let out = &mut out[rows.start * out_stride..];
            copy(rounding, data, *stride, (w, rows.len()), out, out_stride);
        }
    }
}

/// `h` rows of a block without a fraction, from rows `stride` samples apart.
fn copy<O: Output>(
    rounding: O,
    data: &[O::Sample],
    stride: usize,
    (w, h): (usize, usize),
    out: &mut [O::Value],
    out_stride: usize,
) {
    let shift = if rounding.depth().bits() == 12 { 2 } else { 4 };
    let bias = rounding.bias() as i16;
    let size = (w, h);
    match w {
        16.. => avx2::run(Whole::<O, 16> { data, stride, size, shift, bias, out, out_stride }),
        8.. => avx2::run(Whole::<O, 8> { data, stride, size, shift, bias, out, out_stride }),
        4.. => avx2::run(Whole::<O, 4> { data, stride, size, shift, bias, out, out_stride }),
        _ => avx2::run(Whole::<O, 2> { data, stride, size, shift, bias, out, out_stride }),
    }
}

/// See [`copy`]. A block is `L` samples wide, or a multiple of 16 with `L` 16.
struct Whole<'a, O: Output, const L: usize> {
    data: &'a [O::Sample],
    stride: usize,
    size: (usize, usize),
    /// Of [`Output::whole`].
    shift: u32,
    bias: i16,
    out: &'a mut [O::Value],
    out_stride: usize,
}

impl<O: Output, const L: usize> Kernel for Whole<'_, O, L> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { data, stride, size: (w, h), shift, bias, out, out_stride } = self;
        let w = if L < 16 { L } else { w };
        for y in 0..h {
            let row = data[y * stride..][..w].as_chunks::<L>().0;
            let out = out[y * out_stride..][..w].as_chunks_mut::<L>().0;
            for (out, row) in out.iter_mut().zip(row) {
                *out = row.map(|sample| O::whole(sample, shift, bias));
            }
        }
    }
}

/// A block to be filtered.
pub struct Block<'a, O: Output> {
    pub rounding: O,
    /// The block in the reference. It starts three rows above and three
    /// samples to the left of its place when there is a filter that way.
    pub source: Pieces<'a, O::Sample>,
    pub size: (usize, usize),
    pub out: &'a mut [O::Value],
    pub out_stride: usize,
    pub strip: &'a mut Strip,
    pub samples: &'a mut [[O::Sample; 16]],
}

// The numbers of lanes that belong together: `L` columns are `2 * M`, and a
// filter along the rows sees `S`, which is seven more.
impl<O: Output> Block<'_, O> {
    /// Filters samples of more than 8 bits.
    fn predict<const L: usize, const M: usize, const S: usize>(
        self,
        along: Option<Taps>,
        down: Option<Taps>,
    ) {
        let rounding = self.rounding;
        match (along, down) {
            // That is a copy.
            (None, None) => {}
            (Some(along), None) => {
                let (add, scale) = scaled(rounding.along(), rounding.bias(), ONLY_SHIFT);
                let (block, pairs) = (self, &[TapPairs::new(&along, scale); 2]);
                if along.is_short {
                    avx2::run(Along::<O, L, M, S, 6> { block, pairs, add });
                } else {
                    avx2::run(Along::<O, L, M, S, 8> { block, pairs, add });
                }
            }
            (None, Some(down)) => {
                let last = &ColumnTaps::new::<ONLY_SHIFT>(&down, rounding.down(), rounding.bias());
                if down.is_short { self.down::<L, 6>(last) } else { self.down::<L, 8>(last) }
            }
            (Some(along), Some(down)) => {
                let (add, scale) = scaled(rounding.first(), 0, FIRST_SHIFT);
                let first = &[TapPairs::new(&along, scale); 2];
                let last = &rounding.last_of_two(&down);
                match (along.is_short, down.is_short) {
                    (true, true) => self.both::<L, M, S, 6, 6>(first, add, last),
                    (true, false) => self.both::<L, M, S, 6, 8>(first, add, last),
                    (false, true) => self.both::<L, M, S, 8, 6>(first, add, last),
                    (false, false) => self.both::<L, M, S, 8, 8>(first, add, last),
                }
            }
        }
    }

    /// A filter down the columns and nothing else.
    fn down<const L: usize, const N: usize>(self, last: &ColumnTaps) {
        let Block { rounding, source, size: (w, h), out, out_stride, strip, samples } = self;
        for x in (0..w).step_by(L) {
            load::<O::Sample, L, L, L>(&source, x, &mut strip.rows.as_chunks_mut::<L>().0[..h + 7]);
            let out = (&mut out[x..], out_stride, w - x);
            strip.columns::<O, L, N, ONLY_SHIFT>(h, last, rounding, samples, out);
        }
    }

    /// A filter along the rows and then one down the columns.
    fn both<
        const L: usize,
        const M: usize,
        const S: usize,
        const ALONG: usize,
        const DOWN: usize,
    >(
        self,
        pairs: &[TapPairs; 2],
        add: i32,
        last: &ColumnTaps,
    ) {
        let Block { rounding, source, size: (w, h), out, out_stride, strip, samples } = self;
        let source = &source;
        for x in (0..w).step_by(L) {
            avx2::run(Rows::<_, L, M, S, ALONG> { source, x, h: h + 7, pairs, add, strip });
            let out = (&mut out[x..], out_stride, w - x);
            strip.columns::<O, L, DOWN, LAST_SHIFT>(h, last, rounding, samples, out);
        }
    }
}

/// The kernels shift by a constant. Where that is more than has to be, the
/// coefficients and what is added are larger in return: gives what to add, with
/// `bias` taken off the results, and how much larger the coefficients are.
fn scaled((add, shift): (i32, u32), bias: i32, wanted: u32) -> (i32, i16) {
    ((add - (bias << shift)) << (wanted - shift), 1 << (wanted - shift))
}

/// The last filter, down the columns: its coefficients and what is added to the
/// sums.
pub struct ColumnTaps {
    pairs: TapPairs,
    add: i32,
}

impl ColumnTaps {
    /// `add` and `shift` as for [`scaled`], for sums that are shifted by `SHIFT`.
    fn new<const SHIFT: u32>(taps: &Taps, add_and_shift: (i32, u32), bias: i32) -> ColumnTaps {
        let (add, scale) = scaled(add_and_shift, bias, SHIFT);
        ColumnTaps { pairs: TapPairs::new(taps, scale), add }
    }
}

/// Where the results of a strip go, the samples from row to row there, and the
/// columns up to the end of the block.
type Place<'a, O> = (&'a mut [<O as Output>::Value], usize, usize);

/// How far the sums of an only filter are shifted.
const ONLY_SHIFT: u32 = 6;
/// The same for the first of two filters, for samples of more than 8 bits.
const FIRST_SHIFT: u32 = 4;
/// And for the second one.
pub const LAST_SHIFT: u32 = 15;

/// A filter along the rows of samples with more than 8 bits and nothing else.
struct Along<'a, O: Output, const L: usize, const M: usize, const S: usize, const N: usize> {
    block: Block<'a, O>,
    pairs: &'a [TapPairs; 2],
    add: i32,
}

impl<O: Output, const L: usize, const M: usize, const S: usize, const N: usize> Kernel
    for Along<'_, O, L, M, S, N>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Block { rounding, source, size: (w, h), out, out_stride, strip, samples } = self.block;
        for x in (0..w).step_by(L) {
            sums_along::<_, L, M, S, N>(&source, x, h, self.pairs, self.add, strip);
            let rows = strip.join::<L, M, ONLY_SHIFT>(h);
            rounding.store(rows, samples, &mut out[x..], out_stride, w - x);
        }
    }
}

/// The first of two filters, along `h` rows from column `x` on.
struct Rows<'a, T, const L: usize, const M: usize, const S: usize, const N: usize> {
    source: &'a Pieces<'a, T>,
    x: usize,
    h: usize,
    pairs: &'a [TapPairs; 2],
    add: i32,
    strip: &'a mut Strip,
}

impl<T: Sample, const L: usize, const M: usize, const S: usize, const N: usize> Kernel
    for Rows<'_, T, L, M, S, N>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { source, x, h, pairs, add, strip } = self;
        sums_along::<_, L, M, S, N>(source, x, h, pairs, add, strip);
        strip.join::<L, M, FIRST_SHIFT>(h);
    }
}

/// Takes `S` columns from `x` on from the reference, `L` or seven more.
#[inline(always)]
fn load<T: Sample, const L: usize, const S: usize, const W: usize>(
    source: &Pieces<T>,
    x: usize,
    rows: &mut [[i16; W]],
) {
    for piece in source.iter() {
        let lines = lines::<_, S>(&piece.data[x..], piece.stride);
        for (row, line) in rows[piece.rows.clone()].iter_mut().zip(lines) {
            row_by_row();
            // Two whole vectors, though they share some samples.
            let first: &[T; L] = line.first_chunk().expect("S is not less than L");
            row[..L].copy_from_slice(&first.map(|sample| sample.to_i16()));
            if S > L {
                let last: &[T; L] = line.last_chunk().expect("S is not less than L");
                row[S - L..S].copy_from_slice(&last.map(|sample| sample.to_i16()));
            }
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
fn sums_along<T: Sample, const L: usize, const M: usize, const S: usize, const N: usize>(
    source: &Pieces<T>,
    x: usize,
    count: usize,
    pairs: &[TapPairs; 2],
    add: i32,
    strip: &mut Strip,
) {
    let Strip { source: lines, even, odd, .. } = strip;
    let lines = &mut lines[..count];
    // From here the rows follow each other at a constant distance, which makes
    // the short loops below twice as fast.
    load::<T, L, S, 32>(source, x, lines);
    let mut sums = [even, odd].map(|sums| &mut sums.as_chunks_mut::<M>().0[..count]);
    for (odd, sums) in sums.iter_mut().enumerate() {
        sums.fill([add; M]);
        // One pass for each pair. With all of them in one loop there is no
        // vector code for 16 bytes.
        #[allow(clippy::needless_range_loop)]
        for k in 0..N / 2 {
            let at = (8 - N) / 2 + 2 * k + odd;
            for (y, (sums, line)) in sums.iter_mut().zip(&*lines).enumerate() {
                let taps = pairs[y & 1].0[k].first_chunk().expect("L is 16 at most");
                let values = line[at..].first_chunk().expect("a row has 32");
                add_products::<L, M>(values, taps, sums);
            }
        }
    }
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
struct Columns<'a, O: Output, const L: usize, const N: usize, const SHIFT: u32> {
    /// Seven more than in the results.
    rows: &'a [[i16; L]],
    pairs: &'a mut [[[i16; 2]; L]],
    /// The sums of eight columns for every row, or those of one row.
    sums: &'a mut [[i32; 8]],
    last: &'a ColumnTaps,
    rounding: O,
    results: &'a mut [[i16; L]],
    samples: &'a mut [[O::Sample; 16]],
    out: Place<'a, O>,
}

impl<O: Output, const L: usize, const N: usize, const SHIFT: u32> Kernel
    for Columns<'_, O, L, N, SHIFT>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { rows, pairs, sums, last, rounding, results, samples, out } = self;
        weigh_columns::<L, N, SHIFT>(rows, pairs, sums, last, results);
        let (out, out_stride, left) = out;
        rounding.store(results, samples, out, out_stride, left);
    }
}

/// The sums and results of [`Columns`].
#[inline(always)]
pub fn weigh_columns<const L: usize, const N: usize, const SHIFT: u32>(
    rows: &[[i16; L]],
    pairs: &mut [[[i16; 2]; L]],
    sums: &mut [[i32; 8]],
    last: &ColumnTaps,
    results: &mut [[i16; L]],
) {
    let ColumnTaps { pairs: TapPairs(taps), add } = last;
    for ([a, b], pairs) in rows.array_windows::<2>().zip(&mut *pairs) {
        row_by_row();
        *pairs = in_pairs(a, b);
    }
    let pairs = &*pairs;
    let taps = &taps[..N / 2];
    // The rows that meet the pairs of coefficients number k.
    let rows_of = |k: usize| &pairs[(8 - N) / 2 + 2 * k..];
    if L == 8 {
        let sums = &mut sums[..results.len()];
        sums.fill([*add; 8]);
        for (k, taps) in taps.iter().enumerate() {
            for (sums, pairs) in sums.iter_mut().zip(rows_of(k)) {
                row_by_row();
                add_products::<16, 8>(&halves(pairs)[0], taps, sums);
            }
        }
        for (result, sums) in results.iter_mut().zip(sums) {
            row_by_row();
            *result = close_sums::<L, SHIFT>(sums);
        }
    } else {
        let sums: &mut [[i32; 8]; 2] = sums.first_chunk_mut().expect("there is a row");
        for (y, result) in results.iter_mut().enumerate() {
            // The sums go through the memory after each pair of
            // coefficients. Otherwise the compiler adds all products in
            // another order, and doesn't find the instruction for two of
            // them any more.
            *sums = [[*add; 8]; 2];
            for (k, taps) in taps.iter().enumerate() {
                for (sums, pairs) in sums.iter_mut().zip(halves(&rows_of(k)[y])) {
                    add_products::<16, 8>(pairs, taps, sums);
                    row_by_row();
                }
            }
            *result = close_sums::<L, SHIFT>(sums.as_flattened());
        }
    }
}

/// The pairs of a row by the eight columns that belong together.
#[inline(always)]
fn halves<const L: usize>(pairs: &[[i16; 2]; L]) -> &[[i16; 16]] {
    pairs.as_flattened().as_chunks().0
}

/// The results of a row from its sums. The limits are those of the type, which
/// there is an instruction for.
#[inline(always)]
fn close_sums<const L: usize, const SHIFT: u32>(sums: &[i32]) -> [i16; L] {
    let sums: &[i32; L] = sums.first_chunk().expect("there are as many as columns");
    let mut row = [0; L];
    for i in 0..L {
        row[i] = (sums[i] >> SHIFT).clamp(-0x8000, 0x7fff) as i16;
    }
    row
}

/// The block inter prediction process (7.11.3.4) from a reference of another
/// size: every sample has its own position, `step` apart in 1024ths of a
/// sample.
#[allow(clippy::too_many_arguments)]
pub fn predict_scaled<O: Output>(
    rounding: O,
    source: Source<O::Sample>,
    start: (i32, i32),
    step: (i32, i32),
    filters: [&[[i8; 8]; 16]; 2],
    (w, h): (usize, usize),
    out: &mut [O::Value],
    out_stride: usize,
    buffers: &mut Buffers<O::Sample>,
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
            let samples: &[O::Sample; 8] =
                data[y * stride + at..].first_chunk().expect("the area holds them");
            let samples = samples.map(O::Sample::to_i32);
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
    use super::super::picture::{Parsed, Picture, Stored};
    use super::super::sequence::SequenceHeader;
    use super::super::testing;
    use super::*;
    use std::sync::Arc;

    const WIDTH: usize = 40;
    /// High enough for bands of 56, 64 and 24 rows.
    const HEIGHT: usize = 144;

    /// The block inter prediction process (7.11.3.4) as it is printed, with
    /// the rounding variables of 7.11.3.2. The positions are in 1024ths of a
    /// sample.
    fn direct(
        (bit_depth, is_compound): (u8, bool),
        plane: &Plane<u16>,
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
    fn noise(seed: u32, bit_depth: u8) -> Plane<u16> {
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
    fn picture_of(plane: &Plane<u16>, bit_depth: u8) -> Picture {
        let parts = testing::first_frame(testing::DEFAULT);
        let seq = SequenceHeader { bit_depth, ..(*parts.seq).clone() };
        let mut header = (*parts.header).clone();
        let size = &mut header.size;
        (size.width, size.upscaled_width) = (WIDTH as u32, WIDTH as u32);
        size.height = HEIGHT as u32;
        (size.mi_cols, size.mi_rows) = (WIDTH as u32 / 4, HEIGHT as u32 / 4);
        // The samples beside the picture must not count.
        let sample = |i: usize, x: usize, y: usize| {
            if i == 0 && x < WIDTH && y < HEIGHT { plane.row(y)[x] } else { 0x55 }
        };
        testing::finished(&Arc::new(seq), &header, sample, Parsed::default())
    }

    /// Compares both kinds of prediction with the printed process.
    fn check<S: Stored, const PREP: bool>(bit_depth: u8)
    where
        Rounding<S, PREP>: Output<Sample = S>,
        <Rounding<S, PREP> as Output>::Value: Into<i32>,
    {
        let rounding = Rounding::<S, PREP> { depth: Depth::new(bit_depth) };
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
        let sizes = [
            (4, 4), (8, 8), (16, 8), (2, 2), (8, 16), (16, 64), (8, 128), (32, 16), (64, 32),
        ];
        for (i, start) in starts.into_iter().enumerate() {
            let plane = noise(i as u32 + 4, bit_depth);
            let picture = picture_of(&plane, bit_depth);
            for (j, size) in sizes.into_iter().enumerate() {
                let kinds = [(i + j) % 6, (i + 2 * j + 1) % 6];
                let filters = kinds.map(|kind| &SUBPEL_FILTERS[kind]);
                let source = Source::new(&picture, 0, (0, 0));
                for step in [(1024, 1024), (2048, 1500), (700, 512)] {
                    // The fraction below a 16th only matters with a scale.
                    let at = (start.0 * 64, start.1 * 64);
                    let at = if step.0 == 1024 { at } else { (at.0 + 33, at.1 + 60) };
                    let mut out = vec![Default::default(); size.0 * size.1];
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
                    let out: Vec<i32> = out.into_iter().map(Into::into).collect();
                    let expected: Vec<i32> =
                        direct((bit_depth, PREP), &plane, at, step, kinds, size)
                            .into_iter()
                            .map(|v| if PREP { v - bias } else { v.clamp(0, max) })
                            .collect();
                    assert_eq!(out, expected, "{bit_depth} bits, {start:?} {size:?} {step:?}");
                }
            }
        }
    }

    #[test]
    fn predictions_round_as_printed_at_every_bit_depth() {
        check::<u8, false>(8);
        check::<u8, true>(8);
        for bit_depth in [10, 12] {
            check::<u16, false>(bit_depth);
            check::<u16, true>(bit_depth);
        }
    }
}
