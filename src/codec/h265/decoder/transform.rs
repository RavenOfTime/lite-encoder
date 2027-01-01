//! Residual samples from scaled transform coefficients (8.6.2, 8.6.4) and
//! their addition to the prediction (8.6.7).
//!
//! The transform is a product with the matrix of 8.6.4.2, once down the
//! columns and once along the rows. Three things make it fast:
//!
//! - The matrix is symmetric, which halves the work again and again: see
//!   [`dct_lanes`].
//! - Most coefficients are 0. Columns and rows beyond the last coefficient
//!   are left out.
//! - Eight columns, or rows, go through the same steps at once, written as a
//!   loop over lanes that the compiler turns into vector instructions.
//!
//! The tests hold the clauses as they are written, and compare.

pub(super) mod long;

use crate::avx2::{self, Kernel};
use super::sample::{Coefficient, Depth, Sample};

/// `bdShift` (8-295), without `extended_precision_processing_flag`.
fn bd_shift(bit_depth: u32) -> u32 {
    20 - bit_depth
}

/// The shift after the first transform (8-314).
const FIRST_SHIFT: u32 = 7;

/// How a transform block's coefficients become residual samples.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Transform {
    /// The DCT-like transform of 8.6.4.2, `trType` 0.
    Dct,
    /// The 4x4 transform of intra luma blocks, `trType` 1.
    Dst,
    /// `transform_skip_flag`.
    Skip,
}

/// `transMatrixCol0to15` (8-319), one line for each `n`. Column `31 - m` of
/// the whole matrix (8-321) is column `m` with the odd lines negated.
const MATRIX: [[i8; 16]; 32] = [
    [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
    [90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4],
    [90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90],
    [90, 82, 67, 46, 22, -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13],
    [89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89],
    [88, 67, 31, -13, -54, -82, -90, -78, -46, -4, 38, 73, 90, 85, 61, 22],
    [87, 57, 9, -43, -80, -90, -70, -25, 25, 70, 90, 80, 43, -9, -57, -87],
    [85, 46, -13, -67, -90, -73, -22, 38, 82, 88, 54, -4, -61, -90, -78, -31],
    [83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83],
    [82, 22, -54, -90, -61, 13, 78, 85, 31, -46, -90, -67, 4, 73, 88, 38],
    [80, 9, -70, -87, -25, 57, 90, 43, -43, -90, -57, 25, 87, 70, -9, -80],
    [78, -4, -82, -73, 13, 85, 67, -22, -88, -61, 31, 90, 54, -38, -90, -46],
    [75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75],
    [73, -31, -90, -22, 78, 67, -38, -90, -13, 82, 61, -46, -88, -4, 85, 54],
    [70, -43, -87, 9, 90, 25, -80, -57, 57, 80, -25, -90, -9, 87, 43, -70],
    [67, -54, -78, 38, 85, -22, -90, 4, 90, 13, -88, -31, 82, 46, -73, -61],
    [64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64],
    [61, -73, -46, 82, 31, -88, -13, 90, -4, -90, 22, 85, -38, -78, 54, 67],
    [57, -80, -25, 90, -9, -87, 43, 70, -70, -43, 87, 9, -90, 25, 80, -57],
    [54, -85, -4, 88, -46, -61, 82, 13, -90, 38, 67, -78, -22, 90, -31, -73],
    [50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50],
    [46, -90, 38, 54, -90, 31, 61, -88, 22, 67, -85, 13, 73, -82, 4, 78],
    [43, -90, 57, 25, -87, 70, 9, -80, 80, -9, -70, 87, -25, -57, 90, -43],
    [38, -88, 73, -4, -67, 90, -46, -31, 85, -78, 13, 61, -90, 54, 22, -82],
    [36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36],
    [31, -78, 90, -61, 4, 54, -88, 82, -38, -22, 73, -90, 67, -13, -46, 85],
    [25, -70, 90, -80, 43, 9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -25],
    [22, -61, 85, -90, 73, -38, -4, 46, -78, 90, -82, 54, -13, -31, 67, -88],
    [18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18],
    [13, -38, 61, -78, 88, -90, 85, -73, 54, -31, 4, 22, -46, 67, -82, 90],
    [9, -25, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 25, -9],
    [4, -13, 22, -31, 38, -46, 54, -61, 67, -73, 78, -82, 85, -88, 90, -90],
];

/// Turns the scaled coefficients `d` of one block into its residual samples
/// `r`, in place: 8.6.2 from step 2 on, `bdShift` included.
///
/// With more than 8 bits a sample, damaged coefficients can give a residual
/// that does not fit into 16 bits. It is clipped to them: the sum with a sample
/// is clipped to the range of samples, which is far within.
///
/// `block` holds `1 << (2 * log2_size)` values, row by row. All values
/// outside its first `columns` columns and `rows` rows are 0. A block of
/// another length than its size says is left as it is.
///
/// This is for all samples but [`Full`](super::sample::Full), whose
/// coefficients do not fit: see [`long`].
pub fn residual(
    transform: Transform,
    log2_size: u32,
    block: &mut [i16],
    columns: usize,
    rows: usize,
    bit_depth: u32,
) {
    let shift = bd_shift(bit_depth);
    let log2_size = log2_size.clamp(2, 5);
    let Some(block) = block.get_mut(..1 << (2 * log2_size)) else {
        return;
    };
    match (transform, log2_size) {
        (Transform::Skip, _) => skip(log2_size, block, shift),
        (Transform::Dst, _) => both_ways::<4, 2, 4, 1, true>(block, columns, rows, shift),
        (Transform::Dct, _) if columns <= 1 && rows <= 1 => dc_only(block, shift),
        (Transform::Dct, 2) => both_ways::<4, 2, 4, 1, false>(block, columns, rows, shift),
        (Transform::Dct, 3) => both_ways::<8, 4, 8, 1, false>(block, columns, rows, shift),
        (Transform::Dct, 4) => both_ways::<16, 8, 8, 2, false>(block, columns, rows, shift),
        (Transform::Dct, _) => both_ways::<32, 16, 8, 4, false>(block, columns, rows, shift),
    }
}

/// A block with `transform_skip_flag` (8-298, 8-299).
fn skip(log2_size: u32, block: &mut [i16], bd_shift: u32) {
    // `tsShift` is at most 10, so 32 bits are plenty.
    let ts_shift = 5 + log2_size;
    for value in block {
        *value = (((i32::from(*value) << ts_shift) + (1 << (bd_shift - 1))) >> bd_shift) as i16;
    }
}

/// The transform of a block with nothing but its first coefficient. Its line
/// of the matrix is all 64, so every sample comes out the same.
fn dc_only(block: &mut [i16], bd_shift: u32) {
    // Neither shift is below 6, so the result needs no clipping.
    let once = |x: i16, shift: u32| ((64 * i32::from(x) + (1 << (shift - 1))) >> shift) as i16;
    let sample = once(once(block[0], FIRST_SHIFT), bd_shift);
    block.fill(sample);
}

/// Two neighbouring values of one lane. The transforms put their results out
/// like this because it halves the work of turning a block on its side.
type Pair = [i16; 2];

/// The two transforms of 8.6.4.1 for a block of `N` by `N` values, and the
/// rounding of (8-299).
///
/// `LANES` columns, then rows, are done at once, `STRIPS` times. `HALF` is
/// `N / 2`.
fn both_ways<
    const N: usize,
    const HALF: usize,
    const LANES: usize,
    const STRIPS: usize,
    const DST: bool,
>(
    block: &mut [i16],
    columns: usize,
    rows: usize,
    bd_shift: u32,
) {
    let block: &mut [[i16; N]; N] =
        block.as_chunks_mut().0.first_chunk_mut().expect("a whole block");
    let (columns, rows) = (columns.clamp(1, N), rows.clamp(1, N));
    let mut pairs = [[[0; 2]; LANES]; HALF];
    // `g` on its side: `LANES` rows together, and of those one column after
    // the other, as the second transform reads them.
    let mut g = [[[0; LANES]; N]; STRIPS];
    for first in (0..columns).step_by(LANES) {
        let mut d = [[0; LANES]; N];
        for (d, row) in d.iter_mut().zip(block.iter()).take(rows) {
            d.copy_from_slice(&row[first..first + LANES]);
        }
        lanes::<N, HALF, LANES, DST>(&d, rows, FIRST_SHIFT, &mut pairs);
        for (g, pairs) in g.iter_mut().zip(pairs.chunks(LANES / 2)) {
            turn(pairs, g[first..first + LANES].iter_mut());
        }
    }
    for (rows, g) in block.chunks_mut(LANES).zip(&g) {
        lanes::<N, HALF, LANES, DST>(g, columns, bd_shift, &mut pairs);
        for (strip, pairs) in pairs.chunks(LANES / 2).enumerate() {
            let squares = rows.iter_mut().map(|row| {
                row[strip * LANES..].first_chunk_mut::<LANES>().expect("a strip of the row")
            });
            turn(pairs, squares);
        }
    }
}

/// Turns a square of `LANES` by `LANES` values on its side: `lines` gets the
/// values of one lane each.
#[inline(always)]
fn turn<'a, const LANES: usize>(
    pairs: &[[Pair; LANES]],
    lines: impl Iterator<Item = &'a mut [i16; LANES]>,
) {
    for (lane, line) in lines.enumerate() {
        for (to, from) in line.as_chunks_mut::<2>().0.iter_mut().zip(pairs) {
            *to = from[lane];
        }
    }
}

/// The one-dimensional transform (8.6.4.2) of `LANES` lists at once, with the
/// rounding and clipping after it. `x[j]` holds value `j` of every list, 0
/// from `nonzero` on.
#[inline(always)]
fn lanes<const N: usize, const HALF: usize, const LANES: usize, const DST: bool>(
    x: &[[i16; LANES]; N],
    nonzero: usize,
    shift: u32,
    y: &mut [[Pair; LANES]; HALF],
) {
    if LANES == 4 {
        // Four lanes are too few for the compiler to make vector instructions,
        // so they go with four empty ones.
        let mut wide = [[0; 8]; N];
        for (to, from) in wide.iter_mut().zip(x) {
            to[..4].copy_from_slice(&from[..4]);
        }
        let mut wide_y = [[[0; 2]; 8]; HALF];
        lanes::<N, HALF, 8, DST>(&wide, nonzero, shift, &mut wide_y);
        for (to, from) in y.iter_mut().zip(&wide_y) {
            to[..4].copy_from_slice(&from[..4]);
        }
    } else if DST {
        avx2::run(Dst::<N, HALF, LANES> { x, shift, y });
    } else if N == 4 || nonzero <= 4 {
        avx2::run(Dct::<N, HALF, LANES, 4> { x, shift, y });
    } else if N == 8 || nonzero <= 8 {
        avx2::run(Dct::<N, HALF, LANES, 8> { x, shift, y });
    } else if N == 16 || nonzero <= 16 {
        avx2::run(Dct::<N, HALF, LANES, 16> { x, shift, y });
    } else {
        avx2::run(Dct::<N, HALF, LANES, 32> { x, shift, y });
    }
}

/// The arguments of [`dst_lanes`].
struct Dst<'a, const N: usize, const HALF: usize, const LANES: usize> {
    x: &'a [[i16; LANES]; N],
    shift: u32,
    y: &'a mut [[Pair; LANES]; HALF],
}

impl<const N: usize, const HALF: usize, const LANES: usize> Kernel for Dst<'_, N, HALF, LANES> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        dst_lanes(self.x, self.shift, self.y);
    }
}

/// The arguments of [`dct_lanes`].
struct Dct<'a, const N: usize, const HALF: usize, const LANES: usize, const NONZERO: usize> {
    x: &'a [[i16; LANES]; N],
    shift: u32,
    y: &'a mut [[Pair; LANES]; HALF],
}

impl<const N: usize, const HALF: usize, const LANES: usize, const NONZERO: usize> Kernel
    for Dct<'_, N, HALF, LANES, NONZERO>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        dct_lanes::<N, HALF, LANES, NONZERO>(self.x, self.shift, self.y);
    }
}

/// Rounding is part of the sum already. The clipping is that of (8-314). After
/// the second transform it changes nothing with 8 bits, as the sums are below
/// `2^27`, and [`residual`] says why it does no harm with more.
///
/// The shift is not known when the code is compiled. If it were, the compiler
/// would leave out clipping that changes nothing, and with it the one vector
/// instruction that narrows and clips.
#[inline(always)]
fn finish(sum: i32, shift: u32) -> i16 {
    (sum >> shift).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// The transform for `trType` 1 (8-315), with the matrix (8-316).
#[inline(always)]
fn dst_lanes<const N: usize, const HALF: usize, const LANES: usize>(
    x: &[[i16; LANES]; N],
    shift: u32,
    y: &mut [[Pair; LANES]; HALF],
) {
    let round = 1 << (shift - 1);
    for lane in 0..LANES {
        let value = |j: usize| i32::from(x[j][lane]);
        let (a, b, c, d) = (value(0), value(1), value(2), value(3));
        // Every column of the matrix adds up to at most 296 in size, far
        // from 2^31 for 16-bit values.
        let y0 = 29 * a + 74 * b + 84 * c + 55 * d + round;
        let y1 = 55 * a + 74 * b - 29 * c - 84 * d + round;
        let y2 = 74 * a - 74 * c + 74 * d + round;
        let y3 = 84 * a - 74 * b + 55 * c - 29 * d + round;
        y[0][lane] = [finish(y0, shift), finish(y1, shift)];
        y[1][lane] = [finish(y2, shift), finish(y3, shift)];
    }
}

/// The sums `y[i]` of one lane, before rounding.
type Sums = [i32; 32];

/// The transform for `trType` 0 (8-317), for lists that are 0 from `NONZERO`
/// on.
///
/// Column `m` and column `31 - m` of the matrix are equal in the even lines
/// and opposite in the odd ones. So with `E` the sum over the even `j` and
/// `O` the sum over the odd ones, `y[i] = E[i] + O[i]` and
/// `y[N - 1 - i] = E[i] - O[i]`. The even lines hold the matrix for half the
/// size, so `E` is itself a transform, of `N / 2` values, and is split the
/// same way, down to two values: `64 * x[0] + 64 * x[1]` and
/// `64 * x[0] - 64 * x[1]`.
///
/// No sum can overflow: the sizes in a column of the matrix add up to at most
/// 32 * 90 = 2880, times 32768 is below 2^27, and every partial sum here is a
/// sum of some of these products and the rounding.
#[inline(always)]
fn dct_lanes<const N: usize, const HALF: usize, const LANES: usize, const NONZERO: usize>(
    x: &[[i16; LANES]; N],
    shift: u32,
    y: &mut [[Pair; LANES]; HALF],
) {
    // Loops with this many steps would stay loops, and keep the one over the
    // lanes from becoming vector instructions. So they are written out.
    macro_rules! for_each {
        (|$i:ident| $body:block; $($index:literal)*) => { $( { const $i: usize = $index; $body } )* };
    }
    let round = 1 << (shift - 1);
    for lane in 0..LANES {
        let mut list = [0i16; 32];
        for_each!(|J| { if J < NONZERO { list[J] = x[J][lane]; } };
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
        let first = 64 * i32::from(list[0]) + round;
        let middle = 64 * i32::from(list[N / 2]);
        let mut sums = [0i32; 32];
        sums[0] = first + middle;
        sums[1] = first - middle;
        double::<4, N, NONZERO>(&list, &mut sums);
        double::<8, N, NONZERO>(&list, &mut sums);
        double::<16, N, NONZERO>(&list, &mut sums);
        double::<32, N, NONZERO>(&list, &mut sums);
        for_each!(|I| { if I < HALF {
            y[I][lane] = [finish(sums[2 * I], shift), finish(sums[2 * I + 1], shift)];
        } }; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    }
}

/// From the transform of `SIZE / 2` values in `sums`, `E`, makes that of
/// `SIZE` values, whose even ones are the same and whose odd ones are every
/// odd multiple of `N / SIZE` in `list`.
#[inline(always)]
fn double<const SIZE: usize, const N: usize, const NONZERO: usize>(list: &[i16; 32], sums: &mut Sums) {
    macro_rules! outputs {
        ($($i:literal)*) => { $( if $i < SIZE / 2 {
            let mut both = [sums[$i]; 2];
            two_terms::<SIZE, N, NONZERO, $i, 1>(list, &mut both);
            two_terms::<SIZE, N, NONZERO, $i, 5>(list, &mut both);
            two_terms::<SIZE, N, NONZERO, $i, 9>(list, &mut both);
            two_terms::<SIZE, N, NONZERO, $i, 13>(list, &mut both);
            two_terms::<SIZE, N, NONZERO, $i, 17>(list, &mut both);
            two_terms::<SIZE, N, NONZERO, $i, 21>(list, &mut both);
            two_terms::<SIZE, N, NONZERO, $i, 25>(list, &mut both);
            two_terms::<SIZE, N, NONZERO, $i, 29>(list, &mut both);
            sums[$i] = both[0];
            sums[SIZE - 1 - $i] = both[1];
        } )* };
    }
    if SIZE <= N {
        outputs!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    }
}

/// Adds terms `J` and `J + 2` of `O[I]` to `y[I]` and takes them from
/// `y[SIZE - 1 - I]`.
///
/// The sum of two products of 16-bit numbers is one instruction, but only if
/// the compiler sees it as one value. Using it twice makes sure of that:
/// a sum used once would be mixed with the next.
#[inline(always)]
fn two_terms<
    const SIZE: usize,
    const N: usize,
    const NONZERO: usize,
    const I: usize,
    const J: usize,
>(
    list: &[i16; 32],
    both: &mut [i32; 2],
) {
    let step = N / SIZE;
    if J < SIZE && J * step < NONZERO {
        let [a, b] = const {
            if J < SIZE {
                [MATRIX[J * 32 / SIZE][I] as i32, MATRIX[(J + 2) * 32 / SIZE][I] as i32]
            } else {
                [0; 2]
            }
        };
        let terms = a * i32::from(list[J * step]) + b * i32::from(list[(J + 2) * step]);
        both[0] += terms;
        both[1] -= terms;
    }
}

/// Adds a residual block, row by row, to the samples of `plane` from `at`
/// on, `size` wide and high, clipping to `depth`. A block that is not inside
/// the plane is left out.
pub fn add_residual<S: Sample>(
    plane: &mut [S],
    at: usize,
    stride: usize,
    size: usize,
    residual: &[S::Coefficient],
    depth: Depth<S>,
) {
    let end = stride.saturating_mul(size.saturating_sub(1)).saturating_add(size).saturating_add(at);
    if size > stride || end > plane.len() {
        return;
    }
    match size {
        4 => avx2::run(Add::<S, 4> { plane, at, stride, residual, depth }),
        8 => avx2::run(Add::<S, 8> { plane, at, stride, residual, depth }),
        16 => avx2::run(Add::<S, 16> { plane, at, stride, residual, depth }),
        32 => avx2::run(Add::<S, 32> { plane, at, stride, residual, depth }),
        _ => {}
    }
}

/// The picture construction process (8.6.7) for one width.
struct Add<'a, S: Sample, const N: usize> {
    plane: &'a mut [S],
    at: usize,
    stride: usize,
    residual: &'a [S::Coefficient],
    depth: Depth<S>,
}

impl<S: Sample, const N: usize> Kernel for Add<'_, S, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { plane, at, stride, residual, depth } = self;
        let rows = plane[at..].chunks_mut(stride);
        for (row, residual) in rows.zip(residual.as_chunks::<N>().0.iter().take(N)) {
            let row: &mut [S; N] = row.first_chunk_mut().expect("the block is inside the plane");
            for (sample, residual) in row.iter_mut().zip(residual) {
                *sample = if S::LONG {
                    // 28 bits at most, see `modification.rs`.
                    depth.clip_long(residual.to_i32() + i32::from(sample.to_u16()))
                } else {
                    // Saturation comes long after the end of the sample range.
                    depth.clip((residual.to_i32() as i16).saturating_add(sample.to_i16()))
                };
            }
        }
    }
}

/// The clauses as they are written, and the fast versions against them.
#[cfg(test)]
mod tests {
    use super::super::noise::Noise;
    use super::super::sample::{Coefficient, Full, Wide};
    use super::*;

    /// `transMatrixCol16to31` (8-321).
    const COLUMNS_16_TO_31: [[i8; 16]; 32] = [
        [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
        [-4, -13, -22, -31, -38, -46, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90],
        [-90, -87, -80, -70, -57, -43, -25, -9, 9, 25, 43, 57, 70, 80, 87, 90],
        [13, 38, 61, 78, 88, 90, 85, 73, 54, 31, 4, -22, -46, -67, -82, -90],
        [89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89],
        [-22, -61, -85, -90, -73, -38, 4, 46, 78, 90, 82, 54, 13, -31, -67, -88],
        [-87, -57, -9, 43, 80, 90, 70, 25, -25, -70, -90, -80, -43, 9, 57, 87],
        [31, 78, 90, 61, 4, -54, -88, -82, -38, 22, 73, 90, 67, 13, -46, -85],
        [83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83],
        [-38, -88, -73, -4, 67, 90, 46, -31, -85, -78, -13, 61, 90, 54, -22, -82],
        [-80, -9, 70, 87, 25, -57, -90, -43, 43, 90, 57, -25, -87, -70, 9, 80],
        [46, 90, 38, -54, -90, -31, 61, 88, 22, -67, -85, -13, 73, 82, 4, -78],
        [75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75],
        [-54, -85, 4, 88, 46, -61, -82, 13, 90, 38, -67, -78, 22, 90, 31, -73],
        [-70, 43, 87, -9, -90, -25, 80, 57, -57, -80, 25, 90, 9, -87, -43, 70],
        [61, 73, -46, -82, 31, 88, -13, -90, -4, 90, 22, -85, -38, 78, 54, -67],
        [64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64],
        [-67, -54, 78, 38, -85, -22, 90, 4, -90, 13, 88, -31, -82, 46, 73, -61],
        [-57, 80, 25, -90, 9, 87, -43, -70, 70, 43, -87, -9, 90, -25, -80, 57],
        [73, 31, -90, 22, 78, -67, -38, 90, -13, -82, 61, 46, -88, 4, 85, -54],
        [50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50],
        [-78, -4, 82, -73, -13, 85, -67, -22, 88, -61, -31, 90, -54, -38, 90, -46],
        [-43, 90, -57, -25, 87, -70, -9, 80, -80, 9, 70, -87, 25, 57, -90, 43],
        [82, -22, -54, 90, -61, -13, 78, -85, 31, 46, -90, 67, 4, -73, 88, -38],
        [36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36],
        [-85, 46, 13, -67, 90, -73, 22, 38, -82, 88, -54, -4, 61, -90, 78, -31],
        [-25, 70, -90, 80, -43, -9, 57, -87, 87, -57, 9, 43, -80, 90, -70, 25],
        [88, -67, 31, 13, -54, 82, -90, 78, -46, 4, 38, -73, 90, -85, 61, -22],
        [18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18],
        [-90, 82, -67, 46, -22, -4, 31, -54, 73, -85, 90, -88, 78, -61, 38, -13],
        [-9, 25, -43, 57, -70, 80, -87, 90, -90, 87, -80, 70, -57, 43, -25, 9],
        [90, -90, 88, -85, 82, -78, 73, -67, 61, -54, 46, -38, 31, -22, 13, -4],
    ];

    /// The transform matrix for `trType` 1 (8-316).
    const DST_MATRIX: [[i32; 4]; 4] =
        [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

    /// `transMatrix[m][n]` (8-318, 8-320).
    fn trans_matrix(m: usize, n: usize) -> i32 {
        i32::from(if m < 16 { MATRIX[n][m] } else { COLUMNS_16_TO_31[n][m - 16] })
    }

    /// 8.6.4.2.
    fn plain_one_way(x: &[i32], dst: bool) -> Vec<i32> {
        let n_tbs = x.len();
        let step = 32 / n_tbs;
        let entry = |i: usize, j: usize| if dst { DST_MATRIX[j][i] } else { trans_matrix(i, j * step) };
        (0..n_tbs).map(|i| (0..n_tbs).map(|j| entry(i, j) * x[j]).sum()).collect()
    }

    /// 8.6.2 from step 2 on, with 8.6.4.1. Arrays are `[y][x]` here.
    ///
    /// With more than 8 bits the result may not fit into 16 bits. It is cut off
    /// there, which changes no sample once it is added and clipped (8.6.7).
    fn plain_residual(transform: Transform, log2_size: u32, d: &[i16], bit_depth: u32) -> Vec<i16> {
        let n_tbs = 1usize << log2_size;
        let d = |x: usize, y: usize| i32::from(d[y * n_tbs + x]);
        let bd_shift = 20 - bit_depth;
        let mut r = vec![vec![0; n_tbs]; n_tbs];
        if transform == Transform::Skip {
            let ts_shift = 5 + log2_size;
            for (y, r) in r.iter_mut().enumerate() {
                for (x, r) in r.iter_mut().enumerate() {
                    *r = d(x, y) << ts_shift;
                }
            }
        } else {
            let dst = transform == Transform::Dst;
            let mut g = vec![vec![]; n_tbs];
            for x in 0..n_tbs {
                let column: Vec<i32> = (0..n_tbs).map(|y| d(x, y)).collect();
                for (g, e) in g.iter_mut().zip(plain_one_way(&column, dst)) {
                    g.push(((e + 64) >> 7).clamp(-32768, 32767));
                }
            }
            for (r, g) in r.iter_mut().zip(&g) {
                *r = plain_one_way(g, dst);
            }
        }
        let round = |r: i32| (r + (1 << (bd_shift - 1))) >> bd_shift;
        let fits = |r: i32| if bit_depth == 8 { i16::try_from(r).expect("16 bits").into() } else { r };
        r.iter().flatten().map(|&r| fits(round(r)).clamp(-32768, 32767) as i16).collect()
    }

    /// The matrix has the symmetries the fast transform is made of, and its
    /// lines are nearly orthogonal and of one length, as those of a DCT are.
    #[test]
    fn matrix_is_symmetric_and_orthogonal() {
        for n in 0..32 {
            let sign = if n % 2 == 0 { 1 } else { -1 };
            for m in 0..32 {
                assert_eq!(trans_matrix(m, n), sign * trans_matrix(31 - m, n), "({m}, {n})");
                // The even lines are those of the matrix for half the size.
                if n % 2 == 0 && m < 8 {
                    let sign = if n.is_multiple_of(4) { 1 } else { -1 };
                    assert_eq!(trans_matrix(m, n), sign * trans_matrix(15 - m, n), "({m}, {n})");
                }
                let phase = (2 * m + 1) as f64 * n as f64 * std::f64::consts::PI / 64.0;
                let exact = if n == 0 { 64.0 } else { 64.0 * 2f64.sqrt() * phase.cos() };
                assert!((exact - f64::from(trans_matrix(m, n))).abs() < 2.0, "({m}, {n})");
            }
            for other in 0..32 {
                let dot: i32 = (0..32).map(|m| trans_matrix(m, n) * trans_matrix(m, other)).sum();
                let expected = if n == other { 32 * 64 * 64 } else { 0 };
                assert!((dot - expected).abs() < 400, "lines {n} and {other}: {dot}");
            }
        }
        for (a, line) in DST_MATRIX.iter().enumerate() {
            for (b, other) in DST_MATRIX.iter().enumerate() {
                let dot: i32 = line.iter().zip(other).map(|(line, other)| line * other).sum();
                let expected = if a == b { 4 * 64 * 64 } else { 0 };
                assert!((dot - expected).abs() < 50, "lines {a} and {b}: {dot}");
            }
        }
    }

    /// Worked out by hand from the clauses.
    #[test]
    fn small_blocks_by_hand() {
        // One coefficient of 1000. The columns give 29000, 55000, 74000 and
        // 84000, so `g` is 227, 430, 578 and 656, and row 0 is
        // (227 * 29 + 2048) >> 12 = 2, and so on.
        let mut block = [0; 16];
        block[0] = 1000;
        residual(Transform::Dst, 2, &mut block, 1, 1, 8);
        assert_eq!(block, [2, 3, 4, 5, 3, 6, 8, 9, 4, 8, 10, 12, 5, 9, 12, 13]);

        // `g` is 320 and 160 in every row: (64 * 320 + 83 * 160 + 2048) >> 12
        // = 8, then with 36, -36 and -83.
        let mut block = [0; 16];
        block[..2].copy_from_slice(&[640, 320]);
        residual(Transform::Dct, 2, &mut block, 2, 1, 8);
        assert_eq!(block, [8, 6, 4, 2, 8, 6, 4, 2, 8, 6, 4, 2, 8, 6, 4, 2]);

        // (100 * 128 + 2048) >> 12 = 3, and -3 the other way.
        let mut block = [0; 16];
        block[..2].copy_from_slice(&[100, -100]);
        residual(Transform::Skip, 2, &mut block, 2, 1, 8);
        assert_eq!(block[..3], [3, -3, 0]);
        // With 10 bits (100 * 128 + 512) >> 10 = 13, and -12.
        block[..2].copy_from_slice(&[100, -100]);
        residual(Transform::Skip, 2, &mut block, 2, 1, 10);
        assert_eq!(block[..3], [13, -12, 0]);
    }

    /// One coefficient: small, at an end of its range, or anything.
    fn coefficient(noise: &mut Noise, kind: usize) -> i16 {
        match kind {
            0 => noise.between(-60, 60) as i16,
            1 => [i16::MIN, i16::MAX][noise.between(0, 1) as usize],
            2 => noise.between(-32768, 32767) as i16,
            // Mostly zeros.
            _ if noise.between(0, 7) == 0 => noise.between(-2000, 2000) as i16,
            _ => 0,
        }
    }

    #[test]
    fn transforms_match_the_plain_ones() {
        let mut noise = Noise::new(1);
        let kinds = [
            (Transform::Dst, 2),
            (Transform::Skip, 2),
            (Transform::Skip, 3),
            (Transform::Skip, 5),
            (Transform::Dct, 2),
            (Transform::Dct, 3),
            (Transform::Dct, 4),
            (Transform::Dct, 5),
        ];
        for (transform, log2_size) in kinds {
            let size = 1usize << log2_size;
            for round in 0..600 {
                // Every number of columns and rows, in different company.
                let columns = 1 + round % size;
                let rows = if round < 100 { columns } else { noise.between(1, size as i32) as usize };
                let mut block = vec![0; size * size];
                for row in block.chunks_mut(size).take(rows) {
                    for value in &mut row[..columns] {
                        *value = coefficient(&mut noise, round % 4);
                    }
                }
                let bit_depth = [8, 10, 8, 9][round / 4 % 4];
                let expected = plain_residual(transform, log2_size, &block, bit_depth);
                residual(transform, log2_size, &mut block, columns, rows, bit_depth);
                assert_eq!(block, expected, "{transform:?} {size}, {columns} by {rows}, {bit_depth} bits");
            }
        }
    }

    /// The largest sums there can be: each coefficient at the end of its
    /// range that has the sign of one matrix column. Nothing may overflow.
    #[test]
    fn worst_case_blocks_match_the_plain_ones() {
        for log2_size in 2..=5 {
            let size = 1usize << log2_size;
            for m in 0..size {
                for flip in [false, true] {
                    let worst = |n: usize| (trans_matrix(m, n * 32 / size) < 0) != flip;
                    let block: Vec<i16> = (0..size * size)
                        .map(|i| if worst(i / size) != worst(i % size) { i16::MIN } else { i16::MAX })
                        .collect();
                    for bit_depth in [8, 9, 10] {
                        let mut block = block.clone();
                        let expected = plain_residual(Transform::Dct, log2_size, &block, bit_depth);
                        residual(Transform::Dct, log2_size, &mut block, size, size, bit_depth);
                        assert_eq!(block, expected, "size {size}, column {m}, {bit_depth} bits");
                    }
                }
            }
        }
    }

    /// The same as [`plain_residual`] with `CoeffMin`, `CoeffMax` and `bdShift`
    /// for any number of bits, and nothing cut off.
    fn plain_long(transform: Transform, log2_size: u32, d: &[i32], bd_shift: u32, range: u32) -> Vec<i32> {
        let n_tbs = 1usize << log2_size;
        let d = |x: usize, y: usize| i64::from(d[y * n_tbs + x]);
        let one_way = |x: &[i64]| -> Vec<i64> {
            let step = 32 / n_tbs;
            let entry = |i: usize, j: usize| match transform {
                Transform::Dst => i64::from(DST_MATRIX[j][i]),
                _ => i64::from(trans_matrix(i, j * step)),
            };
            (0..n_tbs).map(|i| (0..n_tbs).map(|j| entry(i, j) * x[j]).sum()).collect()
        };
        let mut r = vec![0; n_tbs * n_tbs];
        if transform == Transform::Skip {
            for (i, r) in r.iter_mut().enumerate() {
                *r = d(i % n_tbs, i / n_tbs) << (5 + log2_size);
            }
        } else {
            let most = (1i64 << range) - 1;
            let mut g = vec![0; n_tbs * n_tbs];
            for x in 0..n_tbs {
                let column: Vec<i64> = (0..n_tbs).map(|y| d(x, y)).collect();
                for (y, e) in one_way(&column).into_iter().enumerate() {
                    g[y * n_tbs + x] = ((e + 64) >> 7).clamp(-most - 1, most);
                }
            }
            for (r, g) in r.chunks_mut(n_tbs).zip(g.chunks(n_tbs)) {
                r.copy_from_slice(&one_way(g));
            }
        }
        r.iter().map(|r| i32::try_from((r + (1 << (bd_shift - 1))) >> bd_shift).expect("32 bits")).collect()
    }

    /// Blocks of samples with 8 to 16 bits, with and without
    /// extended_precision_processing_flag: random ones, ones at the ends of the
    /// range, and a lone first coefficient.
    #[test]
    fn long_transforms_match_the_plain_ones() {
        let mut noise = Noise::new(4);
        let kinds = [Transform::Dst, Transform::Skip, Transform::Dct];
        for round in 0..3000 {
            let transform = kinds[round % 3];
            let log2_size = if transform == Transform::Dst { 2 } else { noise.between(2, 5) as u32 };
            let size = 1usize << log2_size;
            let bit_depth = [8, 10, 12, 14, 16][noise.between(0, 4) as usize];
            let extended = noise.between(0, 1) == 1;
            let range = if extended { 15.max(bit_depth + 6) } else { 15 };
            let (columns, rows) = match noise.between(0, 3) {
                0 => (1, 1),
                _ => (noise.between(1, size as i32) as usize, noise.between(1, size as i32) as usize),
            };
            let most = (1 << range) - 1;
            let mut block = vec![0; size * size];
            for row in block.chunks_mut(size).take(rows) {
                for value in &mut row[..columns] {
                    *value = match round / 3 % 3 {
                        0 => noise.between(-60, 60),
                        1 => [-most - 1, most][noise.between(0, 1) as usize],
                        _ => noise.between(-most - 1, most),
                    };
                }
            }
            let bd_shift = (20 - bit_depth).max(if extended { 11 } else { 0 });
            let expected = plain_long(transform, log2_size, &block, bd_shift, range);
            long::residual(transform, log2_size, &mut block, (columns, rows), bd_shift, range);
            assert_eq!(block, expected, "{transform:?} {size}, {columns} by {rows}, {bit_depth} bits, {range}");
        }
    }

    /// 8.6.7, and nothing outside the block may change.
    #[test]
    fn residuals_are_added_and_clipped() {
        added_and_clipped(Depth::<u8>::new(8));
        for bits in [8, 9, 10] {
            added_and_clipped(Depth::<u16>::new(bits));
        }
        added_and_clipped(Depth::<Wide>::new(10));
        for bits in [8, 12, 16] {
            added_and_clipped(Depth::<Full>::new(bits));
        }
    }

    fn added_and_clipped<S: Sample>(depth: Depth<S>) {
        let mut noise = Noise::new(2);
        for round in 0..200 {
            let size = 4usize << (round % 4);
            let (stride, height) = (size + round % 5, size + 3);
            let samples = noise.samples(stride * height, round % 3 == 0, depth);
            let residual: Vec<S::Coefficient> = (0..size * size)
                .map(|_| match round % 6 {
                    // Residual samples have up to 17 bits with their sign.
                    5 => S::Coefficient::nearest(noise.between(-65535, 65535)),
                    kind => S::Coefficient::nearest(coefficient(&mut noise, kind % 3).into()),
                })
                .collect();
            let (x, y) = (round % 5, round % 4);
            let mut plane = samples.clone();
            add_residual(&mut plane, y * stride + x, stride, size, &residual, depth);
            for (i, (&got, &before)) in plane.iter().zip(&samples).enumerate() {
                let (column, row) = (i % stride, i / stride);
                let inside = (x..x + size).contains(&column) && (y..y + size).contains(&row);
                let expected = if inside {
                    let residual = residual[(row - y) * size + column - x];
                    (i32::from(before.to_u16()) + residual.to_i32()).clamp(0, (1 << depth.bits()) - 1)
                } else {
                    i32::from(before.to_u16())
                };
                assert_eq!(i32::from(got.to_u16()), expected, "size {size} at ({column}, {row})");
            }
        }
    }

    /// Blocks that are not where they say, or not as large, are left out.
    #[test]
    fn impossible_blocks_do_no_harm() {
        for transform in [Transform::Dct, Transform::Dst, Transform::Skip] {
            for log2_size in [0, 1, 2, 3, 4, 5, 6, 31, 32, u32::MAX] {
                for (columns, rows) in [(0, 0), (1, 1), (0, 4), (33, 1), (usize::MAX, usize::MAX)] {
                    residual(transform, log2_size, &mut [i16::MIN; 32 * 32], columns, rows, 10);
                    residual(transform, log2_size, &mut [i16::MIN; 15], columns, rows, 8);
                    residual(transform, log2_size, &mut [], columns, rows, 8);
                }
            }
        }
        let mut plane = vec![7; 40 * 40];
        let add_residual = |plane: &mut [u8], at, stride, size, residual: &[i16]| {
            add_residual(plane, at, stride, size, residual, Depth::new(8));
        };
        for size in [0, 4, 8, 16, 32] {
            for at in [40 * 40 - 3, 40 * 40, 40 * 41, usize::MAX] {
                add_residual(&mut plane, at, 40, size, &[1; 32 * 32]);
            }
            add_residual(&mut plane, 0, usize::MAX, size.max(4), &[1; 32 * 32]);
            add_residual(&mut plane, 0, 3, size, &[1; 32 * 32]);
            add_residual(&mut plane, 0, 0, size, &[1; 32 * 32]);
            add_residual(&mut plane, 0, 40, size, &[]);
        }
        for size in [1, 5, 33, usize::MAX] {
            add_residual(&mut plane, 0, 40, size, &[1; 32 * 32]);
        }
        assert!(plane.iter().all(|&sample| sample == 7));
    }
}
