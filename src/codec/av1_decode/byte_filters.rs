//! The filters of [`super::filters`] for samples of 8 bits.
//!
//! All coefficients fit in a byte, and so there is an instruction that
//! multiplies samples by them and adds the products two by two. It takes as
//! long as one for 16 bits and does twice as much. It wants the samples of a
//! pair side by side. Along a row they are so already: for the even columns
//! from the first sample on, and for the odd ones from the second. So these
//! come apart, and stay so until they are results. Putting them in order
//! earlier would take as long as the filter.
//!
//! This is for processors with AVX2 and for 32 columns at a time. In narrower
//! blocks nothing is gained. The kernels for these multiply 16 bits, as do those
//! for all blocks on other processors.

use super::filters::{
    weigh_columns, Block, ColumnTaps, Output, Strip, Taps, LAST_SHIFT, STRIP_ROWS,
};
use super::inter::{Piece, MAX_BLOCK};
use super::lanes::{lines, lines_mut, row_by_row};
use super::sample::Sample;
use crate::avx2::{self, Kernel};

/// The pairs of coefficients of a filter, each as often as there are products
/// of it at once.
#[repr(align(32))]
struct Pairs([[i8; 32]; 4]);

impl Pairs {
    #[inline(always)]
    fn new(taps: &Taps) -> Pairs {
        let first = usize::from(taps.is_short);
        let mut pairs = [[0; 32]; 4];
        for (k, pairs) in pairs.iter_mut().enumerate() {
            let of = |i: usize| taps.taps.get(first + 2 * k + i).map_or(0, |&tap| tap as i8);
            pairs.as_chunks_mut().0.fill([of(0), of(1)]);
        }
        Pairs(pairs)
    }
}

/// Filters a block along the rows, down the columns or first the one and then
/// the other.
pub fn predict<O: Output>(block: Block<O>, along: Option<Taps>, down: Option<Taps>) {
    match block.size.0 {
        32.. if avx2::available() => predict_wide(block, along, down),
        16.. => predict_words::<O, 16, 23>(block, along, down),
        _ => predict_words::<O, 8, 15>(block, along, down),
    }
}

/// The same for a multiple of 32 columns.
fn predict_wide<O: Output>(block: Block<O>, along: Option<Taps>, down: Option<Taps>) {
    match (along, down) {
        (Some(along), None) => {
            let taps = &Pairs::new(&along);
            if along.is_short {
                avx2::run(Along::<O, 6> { block, taps });
            } else {
                avx2::run(Along::<O, 8> { block, taps });
            }
        }
        (None, Some(down)) => {
            let taps = &Pairs::new(&down);
            if down.is_short {
                avx2::run(Down::<O, 6> { block, taps });
            } else {
                avx2::run(Down::<O, 8> { block, taps });
            }
        }
        (Some(along), Some(down)) => {
            let (first, last) = (&Pairs::new(&along), &block.rounding.last_of_two(&down));
            match (along.is_short, down.is_short) {
                (true, true) => avx2::run(Both::<O, 6, 6> { block, first, last }),
                (true, false) => avx2::run(Both::<O, 6, 8> { block, first, last }),
                (false, true) => avx2::run(Both::<O, 8, 6> { block, first, last }),
                (false, false) => avx2::run(Both::<O, 8, 8> { block, first, last }),
            }
        }
        (None, None) => {}
    }
}

/// The same with 16 bits, by 16 or up to 8 columns. A filter along the rows needs
/// `S` samples for them, which is seven more.
fn predict_words<O: Output, const L: usize, const S: usize>(
    block: Block<O>,
    along: Option<Taps>,
    down: Option<Taps>,
) {
    match (along, down) {
        (Some(along), None) => {
            let taps = along.taps;
            if along.is_short {
                avx2::run(WordsAlong::<O, L, S, 6> { block, taps });
            } else {
                avx2::run(WordsAlong::<O, L, S, 8> { block, taps });
            }
        }
        (None, Some(down)) => {
            let taps = down.taps;
            if down.is_short {
                avx2::run(WordsDown::<O, L, 6> { block, taps });
            } else {
                avx2::run(WordsDown::<O, L, 8> { block, taps });
            }
        }
        (Some(along), Some(down)) => {
            let (first, last) = (along.taps, &block.rounding.last_of_two(&down));
            match (along.is_short, down.is_short) {
                (true, true) => avx2::run(WordsBoth::<O, L, S, 6, 6> { block, first, last }),
                (true, false) => avx2::run(WordsBoth::<O, L, S, 6, 8> { block, first, last }),
                (false, true) => avx2::run(WordsBoth::<O, L, S, 8, 6> { block, first, last }),
                (false, false) => avx2::run(WordsBoth::<O, L, S, 8, 8> { block, first, last }),
            }
        }
        (None, None) => {}
    }
}

/// The samples that a filter along 32 columns needs.
const WIDE_LINE: usize = 32 + 7;

/// A filter along the rows and nothing else.
struct Along<'a, O: Output, const N: usize> {
    block: Block<'a, O>,
    taps: &'a Pairs,
}

impl<O: Output, const N: usize> Kernel for Along<'_, O, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Block { rounding, source, size: (w, _), out, out_stride, .. } = self.block;
        let add = if O::PREP { 2 } else { 34 };
        for x in (0..w).step_by(32) {
            for piece in source.iter() {
                let out = &mut out[piece.rows.start * out_stride + x..];
                let lines = lines_of::<O, WIDE_LINE>(piece, x).take(piece.rows.len());
                for (out, line) in lines_mut::<_, 32>(out, out_stride).zip(lines) {
                    row_by_row();
                    let (mut even, mut odd) = ([0; 16], [0; 16]);
                    weigh_line::<N>(&mut even, &mut odd, line, self.taps, add);
                    close::<O>(&mut even);
                    close::<O>(&mut odd);
                    *out = rounding.joined(&even, &odd);
                }
            }
        }
    }
}

/// A filter down the columns and nothing else.
struct Down<'a, O: Output, const N: usize> {
    block: Block<'a, O>,
    taps: &'a Pairs,
}

impl<O: Output, const N: usize> Kernel for Down<'_, O, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Block { rounding, source, size: (w, h), out, out_stride, strip, .. } = self.block;
        // Entry y has the rows y - 1 and y.
        let pairs = &mut strip.bytes[..h + 7];
        let add = if O::PREP { 2 } else { 32 };
        for x in (0..w).step_by(32) {
            let mut above = [0; 32];
            for piece in source.iter() {
                let rows = lines_of::<O, 32>(piece, x);
                for (pairs, row) in pairs[piece.rows.clone()].iter_mut().zip(rows) {
                    row_by_row();
                    *pairs = in_pairs(&above, row);
                    above = *row;
                }
            }
            let rows = pairs.array_windows::<8>();
            for (out, rows) in lines_mut::<_, 32>(&mut out[x..], out_stride).zip(rows) {
                row_by_row();
                let (mut even, mut odd) = ([0; 16], [0; 16]);
                let at = |k: usize| &rows[((8 - N) / 2 + 1 + k) & 7];
                weigh::<N>(&mut even, [0, 2, 4, 6].map(|k| &at(k)[0]), self.taps, add);
                weigh::<N>(&mut odd, [0, 2, 4, 6].map(|k| &at(k)[1]), self.taps, add);
                close::<O>(&mut even);
                close::<O>(&mut odd);
                *out = rounding.joined(&even, &odd);
            }
        }
    }
}

/// A filter along the rows and then one down the columns.
struct Both<'a, O: Output, const N: usize, const M: usize> {
    block: Block<'a, O>,
    first: &'a Pairs,
    last: &'a ColumnTaps,
}

impl<O: Output, const N: usize, const M: usize> Kernel for Both<'_, O, N, M> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { block, first, last } = self;
        let Block { rounding, source, size: (w, h), out, out_stride, strip, .. } = block;
        let Strip { rows, results, pairs, even: sums, .. } = strip;
        // The even columns have their rows one behind the other, and so do the
        // odd ones.
        let (even, odd) = rows.as_chunks_mut::<16>().0.split_at_mut(STRIP_ROWS);
        let (even, odd) = (&mut even[..h + 7], &mut odd[..h + 7]);
        let (even_results, odd_results) = results.as_chunks_mut::<16>().0.split_at_mut(MAX_BLOCK);
        let (even_results, odd_results) = (&mut even_results[..h], &mut odd_results[..h]);
        let pairs = &mut pairs.as_chunks_mut::<16>().0[..h + 6];
        let sums = sums.as_chunks_mut().0;
        for x in (0..w).step_by(32) {
            for piece in source.iter() {
                let lines = lines_of::<O, WIDE_LINE>(piece, x);
                let rows = even[piece.rows.clone()].iter_mut().zip(&mut odd[piece.rows.clone()]);
                for ((even, odd), line) in rows.zip(lines) {
                    row_by_row();
                    let mut sums = [[0; 16]; 2];
                    let [first_sums, second_sums] = &mut sums;
                    weigh_line::<N>(first_sums, second_sums, line, first, 2);
                    *even = sums[0].map(|sum| sum >> 2);
                    *odd = sums[1].map(|sum| sum >> 2);
                }
            }
            weigh_columns::<16, M, LAST_SHIFT>(even, pairs, sums, last, even_results);
            weigh_columns::<16, M, LAST_SHIFT>(odd, pairs, sums, last, odd_results);
            let results = even_results.iter().zip(&*odd_results);
            for (out, (even, odd)) in lines_mut::<_, 32>(&mut out[x..], out_stride).zip(results) {
                row_by_row();
                *out = rounding.joined(even, odd);
            }
        }
    }
}

/// `S` samples of each row from column `x` on, as many as are asked for.
#[inline(always)]
fn lines_of<'a, O: Output, const S: usize>(
    piece: &Piece<'a, O::Sample>,
    x: usize,
) -> impl Iterator<Item = &'a [u8; S]> {
    lines(&O::Sample::bytes(piece.data)[x..], piece.stride)
}

/// The results of the only filter.
#[inline(always)]
fn close<O: Output>(sums: &mut [i16; 16]) {
    for sum in sums {
        *sum >>= if O::PREP { 2 } else { 6 };
    }
}

/// The sums along a row, for the even and for the odd columns.
#[inline(always)]
fn weigh_line<const N: usize>(
    even: &mut [i16; 16],
    odd: &mut [i16; 16],
    line: &[u8; WIDE_LINE],
    taps: &Pairs,
    add: i16,
) {
    let first = (8 - N) / 2;
    weigh::<N>(even, [0, 2, 4, 6].map(|k| part(line, (first + k) & 7)), taps, add);
    weigh::<N>(odd, [1, 3, 5, 7].map(|k| part(line, (first + k) & 7)), taps, add);
}

/// 32 bytes from `at` on.
#[inline(always)]
fn part(bytes: &[u8], at: usize) -> &[u8; 32] {
    bytes[at..].first_chunk().expect("a line is long enough")
}

/// `N` samples weighted, which are side by side in pairs. The sums fit in 16
/// bits: no filter's coefficients of one sign add up to more than 92.
#[inline(always)]
fn weigh<const N: usize>(sums: &mut [i16; 16], places: [&[u8; 32]; 4], taps: &Pairs, add: i16) {
    let mut products = [[0; 16]; 4];
    // Not in a loop, which the compiler would take apart.
    multiply(&mut products[0], places[0], &taps.0[0]);
    multiply(&mut products[1], places[1], &taps.0[1]);
    multiply(&mut products[2], places[2], &taps.0[2]);
    if N == 8 {
        multiply(&mut products[3], places[3], &taps.0[3]);
    }
    for i in 0..16 {
        // Such sums can't be put in another order, which keeps vectors whole.
        let outer = products[0][i].saturating_add(products[3][i]);
        let inner = products[1][i].saturating_add(products[2][i]);
        sums[i] = outer.saturating_add(inner).saturating_add(add);
    }
}

/// The sums of two products. No sum is outside the limits. They belong to the
/// instruction, which the compiler doesn't find without them.
#[inline(always)]
fn multiply(sums: &mut [i16; 16], samples: &[u8; 32], taps: &[i8; 32]) {
    for i in 0..16 {
        let first = i32::from(samples[2 * i]) * i32::from(taps[2 * i]);
        let second = i32::from(samples[2 * i + 1]) * i32::from(taps[2 * i + 1]);
        sums[i] = (first + second).clamp(-0x8000, 0x7fff) as i16;
    }
}

/// The samples of two rows side by side, of the even and of the odd columns.
#[inline(always)]
fn in_pairs(a: &[u8; 32], b: &[u8; 32]) -> [[u8; 32]; 2] {
    let mut pairs = [[0; 32]; 2];
    let [even, odd] = &mut pairs;
    let rows = a.as_chunks().0.iter().zip(b.as_chunks().0);
    let places = even.as_chunks_mut().0.iter_mut().zip(odd.as_chunks_mut().0);
    for ((&a, &b), (even, odd)) in rows.zip(places) {
        let (a, b) = (u16::from_le_bytes(a), u16::from_le_bytes(b));
        *even = (a & 0xff | b << 8).to_le_bytes();
        *odd = (a >> 8 | b & 0xff00).to_le_bytes();
    }
    pairs
}

/// A filter along the rows and nothing else, by `L` columns.
struct WordsAlong<'a, O: Output, const L: usize, const S: usize, const N: usize> {
    block: Block<'a, O>,
    taps: [i16; 8],
}

impl<O: Output, const L: usize, const S: usize, const N: usize> Kernel
    for WordsAlong<'_, O, L, S, N>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Block { rounding, source, size: (w, h), out, out_stride, strip, samples } = self.block;
        let rows = &mut strip.rows.as_chunks_mut::<L>().0[..h];
        for x in (0..w).step_by(L) {
            for piece in source.iter() {
                let (rows, taps) = (&mut rows[piece.rows.clone()], &self.taps);
                let lines = lines_of::<O, S>(piece, x);
                if O::PREP {
                    weigh_lines_of_words::<L, S, N, 2>(rows, lines, taps, 2);
                } else {
                    weigh_lines_of_words::<L, S, N, 6>(rows, lines, taps, 34);
                }
            }
            rounding.store(rows, samples, &mut out[x..], out_stride, w - x);
        }
    }
}

/// A filter down the columns and nothing else, by `L` columns.
struct WordsDown<'a, O: Output, const L: usize, const N: usize> {
    block: Block<'a, O>,
    taps: [i16; 8],
}

impl<O: Output, const L: usize, const N: usize> Kernel for WordsDown<'_, O, L, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Block { rounding, source, size: (w, h), out, out_stride, strip, samples } = self.block;
        let Strip { rows, results, .. } = strip;
        let rows = &mut rows.as_chunks_mut::<L>().0[..h + 7];
        let results = &mut results.as_chunks_mut::<L>().0[..h];
        let (add, shift) = if O::PREP { (2, 2) } else { (32, 6) };
        for x in (0..w).step_by(L) {
            for piece in source.iter() {
                let lines = lines_of::<O, L>(piece, x);
                for (row, line) in rows[piece.rows.clone()].iter_mut().zip(lines) {
                    row_by_row();
                    *row = widen(line);
                }
            }
            for (result, rows) in results.iter_mut().zip(rows.array_windows::<8>()) {
                row_by_row();
                let sums = weigh_words::<L, N>(|k| rows[k], &self.taps, add);
                *result = sums.map(|sum| sum >> shift);
            }
            rounding.store(results, samples, &mut out[x..], out_stride, w - x);
        }
    }
}

/// A filter along the rows and then one down the columns, by `L` columns.
struct WordsBoth<
    'a,
    O: Output,
    const L: usize,
    const S: usize,
    const N: usize,
    const M: usize,
> {
    block: Block<'a, O>,
    first: [i16; 8],
    last: &'a ColumnTaps,
}

impl<O: Output, const L: usize, const S: usize, const N: usize, const M: usize> Kernel
    for WordsBoth<'_, O, L, S, N, M>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { block, first, last } = self;
        let Block { rounding, source, size: (w, h), out, out_stride, strip, samples } = block;
        let Strip { rows, results, pairs, even: sums, .. } = strip;
        let rows = &mut rows.as_chunks_mut::<L>().0[..h + 7];
        let pairs = &mut pairs.as_chunks_mut::<L>().0[..h + 6];
        let results = &mut results.as_chunks_mut::<L>().0[..h];
        let sums = sums.as_chunks_mut().0;
        for x in (0..w).step_by(L) {
            for piece in source.iter() {
                let lines = lines_of::<O, S>(piece, x);
                weigh_lines_of_words::<L, S, N, 2>(&mut rows[piece.rows.clone()], lines, &first, 2);
            }
            weigh_columns::<L, M, LAST_SHIFT>(rows, pairs, sums, last, results);
            rounding.store(results, samples, &mut out[x..], out_stride, w - x);
        }
    }
}

/// The sums along rows of `L` columns, shifted by `SHIFT`. The samples are read
/// from the reference for each coefficient. From a copy with 16 bits for
/// each, written just before, they would come too late.
#[inline(always)]
fn weigh_lines_of_words<
    'a,
    const L: usize,
    const S: usize,
    const N: usize,
    const SHIFT: u32,
>(
    rows: &mut [[i16; L]],
    lines: impl Iterator<Item = &'a [u8; S]>,
    taps: &[i16; 8],
    add: i16,
) {
    for (row, line) in rows.iter_mut().zip(lines) {
        row_by_row();
        let at = |k: usize| widen(line[k..].first_chunk().expect("k is at most 7"));
        *row = weigh_words::<L, N>(at, taps, add).map(|sum| sum >> SHIFT);
    }
}

/// `N` rows, or `N` places in a row, weighted, see [`weigh`]. `at` gives a copy
/// of the one of a number from 0 to 7: the compiler doesn't know that the
/// results go somewhere else.
#[inline(always)]
fn weigh_words<const L: usize, const N: usize>(
    at: impl Fn(usize) -> [i16; L],
    taps: &[i16; 8],
    add: i16,
) -> [i16; L] {
    let mut sum = [add; L];
    for (k, &tap) in taps.iter().enumerate().skip((8 - N) / 2).take(N) {
        for (sum, value) in sum.iter_mut().zip(at(k)) {
            *sum = sum.wrapping_add(value.wrapping_mul(tap));
        }
    }
    sum
}

/// Not with `map`, which would take eight bytes out of one number.
#[inline(always)]
fn widen<const L: usize>(samples: &[u8; L]) -> [i16; L] {
    let mut wide = [0; L];
    for (wide, sample) in wide.iter_mut().zip(samples) {
        *wide = i16::from(*sample);
    }
    wide
}
