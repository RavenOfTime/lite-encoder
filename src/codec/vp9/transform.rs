//! VP9 inverse transforms and reconstruction: the butterfly functions
//! (spec 8.7.1.1), the inverse DCT with its permutation (8.7.1.2, 8.7.1.3),
//! the inverse ADST at 4, 8 and 16 points (8.7.1.4 to 8.7.1.9), the inverse
//! Walsh-Hadamard transform (8.7.1.10), the 2D inverse transform (8.7.2) and
//! the final add of the reconstruct process (8.6.2).
//!
//! The 1D transforms are written out step by step for one row or column,
//! and run for eight of them (four for 4x4 blocks) at a time, which the
//! compiler turns into vector code. The array T is kept as `i16`: the spec
//! requires its values to fit in 16 bits for 8-bit video. A damaged stream
//! can break that, and then values wrap or saturate. `transform_spec` holds the
//! same transforms as the spec writes them, and the tests compare the two.

use super::tables::{ADST_ADST, ADST_DCT, COS64_LOOKUP, DCT_ADST, DCT_DCT, SINPI_1_9, SINPI_2_9, SINPI_3_9, SINPI_4_9};
use crate::avx2::{self, Kernel};

/// cos64( angle ), spec 8.7.1.1.
const fn cos64(angle: i32) -> i32 {
    let angle2 = (angle & 127) as usize;
    match angle2 {
        0..=32 => COS64_LOOKUP[angle2],
        33..=64 => -COS64_LOOKUP[64 - angle2],
        65..=96 => -COS64_LOOKUP[angle2 - 64],
        _ => COS64_LOOKUP[128 - angle2],
    }
}

/// sin64( angle ) = cos64( angle - 32 ).
const fn sin64(angle: i32) -> i32 {
    cos64(angle - 32)
}

/// Round2( x, 14 ), kept to 16 bits. The clamp only matters for damaged
/// streams, and is a single instruction in vector code. Cutting off the high
/// bits is slower, as it hides from the compiler that 16-bit multiplications
/// are enough.
#[inline(always)]
fn round14(x: i32) -> i16 {
    ((x + (1 << 13)) >> 14).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// As `round14`, but keeping the low 16 bits. Better for the sums of the
/// ADST, whose terms have more than 16 bits anyway.
#[inline(always)]
fn round14_low(x: i32) -> i16 {
    ((x + (1 << 13)) >> 14) as i16
}

/// The array T for one row or column.
type T = [i16; 32];

/// B( a, b, angle, 0 ), spec 8.7.1.1. The two products of 16-bit values
/// with a cosine and sine add up to less than 2^30.
#[inline(always)]
fn b<const ANGLE: i32>(t: &mut T, a: usize, b: usize) {
    let (cos, sin) = const { (cos64(ANGLE), sin64(ANGLE)) };
    let (x, y) = (i32::from(t[a]), i32::from(t[b]));
    t[a] = round14(x * cos - y * sin);
    t[b] = round14(x * sin + y * cos);
}

/// B( a, b, angle, 1 ): as `b`, with the two results swapped.
#[inline(always)]
fn b_flip<const ANGLE: i32>(t: &mut T, a: usize, b: usize) {
    let (cos, sin) = const { (cos64(ANGLE), sin64(ANGLE)) };
    let (x, y) = (i32::from(t[a]), i32::from(t[b]));
    t[a] = round14(x * sin + y * cos);
    t[b] = round14(x * cos - y * sin);
}

/// H( a, b, 0 ). H( a, b, 1 ) is H( b, a, 0 ).
#[inline(always)]
fn h(t: &mut T, a: usize, b: usize) {
    let (x, y) = (t[a], t[b]);
    t[a] = x.wrapping_add(y);
    t[b] = x.wrapping_sub(y);
}

/// The array S of the ADST, with 14 more bits than T.
type S = [i32; 16];

/// SB( a, b, angle, 1 ).
#[inline(always)]
fn sb<const ANGLE: i32>(t: &T, s: &mut S, a: usize, b: usize) {
    let (cos, sin) = const { (cos64(ANGLE), sin64(ANGLE)) };
    let (x, y) = (i32::from(t[a]), i32::from(t[b]));
    s[a] = x * sin + y * cos;
    s[b] = x * cos - y * sin;
}

/// SH( a, b ). Both values are below 2^30, so the sum fits.
#[inline(always)]
fn sh(t: &mut T, s: &S, a: usize, b: usize) {
    t[a] = round14_low(s[a] + s[b]);
    t[b] = round14_low(s[a] - s[b]);
}

/// brev( numBits, x ), spec 8.7.1.1.
const fn brev(num_bits: u32, x: usize) -> usize {
    x.reverse_bits() >> (usize::BITS - num_bits)
}

/// Inverse DCT array permutation (8.7.1.2) for `N` points: where each input
/// goes. A constant, since the compiler only vectorises the transforms when
/// it knows all positions.
const fn dct_input_places<const N: usize>() -> [usize; N] {
    let mut places = [0; N];
    let mut i = 0;
    while i < N {
        places[i] = brev(N.trailing_zeros(), i);
        i += 1;
    }
    places
}

// The inverse DCT process (8.7.1.3), with its loops written out for each
// size. Each size starts with the next smaller one on the first half.

#[inline(always)]
fn dct4(t: &mut T) {
    b_flip::<16>(t, 0, 1);
    b::<24>(t, 2, 3);
    h(t, 0, 3);
    h(t, 1, 2);
}

#[inline(always)]
fn dct8(t: &mut T) {
    dct4(t);
    b::<28>(t, 4, 7);
    b::<12>(t, 5, 6);
    h(t, 4, 5);
    h(t, 7, 6);
    b_flip::<16>(t, 6, 5);
    for i in 0..4 {
        h(t, i, 7 - i);
    }
}

#[inline(always)]
fn dct16(t: &mut T) {
    dct8(t);
    // Step 2.
    b::<30>(t, 8, 15);
    b::<14>(t, 9, 14);
    b::<22>(t, 10, 13);
    b::<6>(t, 11, 12);
    // Step 3.
    h(t, 8, 9);
    h(t, 11, 10);
    h(t, 12, 13);
    h(t, 15, 14);
    // Step 5.
    b_flip::<24>(t, 14, 9);
    b_flip::<72>(t, 10, 13);
    h(t, 8, 11);
    h(t, 15, 12);
    h(t, 9, 10);
    h(t, 14, 13);
    // Step 6.
    b_flip::<16>(t, 13, 10);
    b_flip::<16>(t, 12, 11);
    // Step 7.
    for i in 0..8 {
        h(t, i, 15 - i);
    }
}

#[inline(always)]
fn dct32(t: &mut T) {
    dct16(t);
    // Step 2.
    b::<31>(t, 16, 31);
    b::<15>(t, 17, 30);
    b::<23>(t, 18, 29);
    b::<7>(t, 19, 28);
    b::<27>(t, 20, 27);
    b::<11>(t, 21, 26);
    b::<19>(t, 22, 25);
    b::<3>(t, 23, 24);
    // Step 3.
    for i in 0..4 {
        h(t, 16 + 4 * i, 17 + 4 * i);
        h(t, 19 + 4 * i, 18 + 4 * i);
    }
    // Step 4.
    b_flip::<28>(t, 30, 17);
    b_flip::<84>(t, 22, 25);
    b_flip::<12>(t, 26, 21);
    b_flip::<68>(t, 18, 29);
    for i in 0..2 {
        h(t, 16 + i, 19 - i);
        h(t, 23 - i, 20 + i);
        h(t, 24 + i, 27 - i);
        h(t, 31 - i, 28 + i);
    }
    // Step 5.
    b_flip::<24>(t, 29, 18);
    b_flip::<72>(t, 21, 26);
    b_flip::<24>(t, 28, 19);
    b_flip::<72>(t, 20, 27);
    for i in 0..4 {
        h(t, 16 + i, 23 - i);
        h(t, 31 - i, 24 + i);
    }
    // Step 6.
    for i in 0..4 {
        b_flip::<16>(t, 27 - i, 20 + i);
    }
    // Step 7.
    for i in 0..16 {
        h(t, i, 31 - i);
    }
}

/// Inverse ADST4 (8.7.1.6), with each output written as one sum of
/// products. The wrapping only matters on the way: each sum fits.
#[inline(always)]
fn adst4(t: &mut T) {
    const S1: i32 = SINPI_1_9 as i32;
    const S2: i32 = SINPI_2_9 as i32;
    const S3: i32 = SINPI_3_9 as i32;
    const S4: i32 = SINPI_4_9 as i32;
    let [t0, t1, t2, t3] = [t[0], t[1], t[2], t[3]].map(i32::from);
    let x0 = t0 * S1 + t2 * S4 + t3 * S2;
    let x1 = t0 * S2 - t2 * S1 - t3 * S4;
    let x2 = t0 * S3 - t2 * S3 + t3 * S3;
    let x3 = t1 * S3;
    t[0] = round14_low(x0 + x3);
    t[1] = round14_low(x1 + x3);
    t[2] = round14_low(x2);
    t[3] = round14_low(x0.wrapping_add(x1).wrapping_sub(x3));
}

/// ADST input array permutation (8.7.1.4), as where each input goes.
const fn adst_input_places<const N: usize>() -> [usize; N] {
    let mut places = [0; N];
    let mut i = 0;
    while i < N / 2 {
        places[N - 1 - 2 * i] = 2 * i;
        places[2 * i] = 2 * i + 1;
        i += 1;
    }
    places
}

/// ADST output array permutation (8.7.1.5), as where each output comes
/// from. The spec combines each bit of the position with the one above it,
/// and then reverses their order.
const fn adst_output_sources<const N: usize>() -> [usize; N] {
    let mut sources = [0; N];
    let mut i = 0;
    while i < N {
        sources[i] = brev(N.trailing_zeros(), i ^ (i >> 1));
        i += 1;
    }
    sources
}

#[inline(always)]
fn adst_output_permutation<const N: usize>(t: &mut T) {
    let copy = *t;
    for i in 0..N {
        t[i] = copy[const { adst_output_sources::<N>() }[i]];
    }
}

/// Inverse ADST8 (8.7.1.7).
#[inline(always)]
fn adst8(t: &mut T) {
    let mut s = [0; 16];
    sb::<30>(t, &mut s, 0, 1);
    sb::<22>(t, &mut s, 2, 3);
    sb::<14>(t, &mut s, 4, 5);
    sb::<6>(t, &mut s, 6, 7);
    for i in 0..4 {
        sh(t, &s, i, 4 + i);
    }
    sb::<24>(t, &mut s, 4, 5);
    sb::<8>(t, &mut s, 7, 6);
    sh(t, &s, 4, 6);
    sh(t, &s, 5, 7);
    h(t, 0, 2);
    h(t, 1, 3);
    b_flip::<16>(t, 2, 3);
    b_flip::<16>(t, 6, 7);
    adst_output_permutation::<8>(t);
    for i in [1, 3, 5, 7] {
        t[i] = t[i].wrapping_neg();
    }
}

/// Inverse ADST16 (8.7.1.8).
#[inline(always)]
fn adst16(t: &mut T) {
    let mut s = [0; 16];
    sb::<31>(t, &mut s, 0, 1);
    sb::<27>(t, &mut s, 2, 3);
    sb::<23>(t, &mut s, 4, 5);
    sb::<19>(t, &mut s, 6, 7);
    sb::<15>(t, &mut s, 8, 9);
    sb::<11>(t, &mut s, 10, 11);
    sb::<7>(t, &mut s, 12, 13);
    sb::<3>(t, &mut s, 14, 15);
    for i in 0..8 {
        sh(t, &s, i, 8 + i);
    }
    sb::<28>(t, &mut s, 8, 9);
    sb::<12>(t, &mut s, 10, 11);
    sb::<{ -4 }>(t, &mut s, 12, 13);
    sb::<{ -20 }>(t, &mut s, 14, 15);
    for i in 0..4 {
        sh(t, &s, 8 + i, 12 + i);
        h(t, i, 4 + i);
    }
    for i in [0, 8] {
        sb::<24>(t, &mut s, 4 + i, 5 + i);
        sb::<8>(t, &mut s, 7 + i, 6 + i);
        sh(t, &s, 4 + i, 6 + i);
        sh(t, &s, 5 + i, 7 + i);
        h(t, i, 2 + i);
        h(t, 1 + i, 3 + i);
    }
    b::<48>(t, 2, 3);
    b::<112>(t, 6, 7);
    b::<112>(t, 10, 11);
    b::<48>(t, 14, 15);
    adst_output_permutation::<16>(t);
    for i in [1, 3, 13, 15] {
        t[i] = t[i].wrapping_neg();
    }
}

/// Where each input goes before `transform_1d`. The ADST4 has no
/// permutation.
const fn input_places<const N: usize, const ADST: bool>() -> [usize; N] {
    match (N, ADST) {
        (4, true) => {
            let mut places = [0; N];
            let mut i = 0;
            while i < N {
                places[i] = i;
                i += 1;
            }
            places
        }
        (_, true) => adst_input_places::<N>(),
        _ => dct_input_places::<N>(),
    }
}

/// The inverse DCT or, with `ADST`, the inverse ADST (8.7.1.9) of `N`
/// points, on inputs in the order of `input_places`.
#[inline(always)]
fn transform_1d<const N: usize, const ADST: bool>(t: &mut T) {
    match (N, ADST) {
        (4, false) => dct4(t),
        (8, false) => dct8(t),
        (16, false) => dct16(t),
        (32, false) => dct32(t),
        (4, true) => adst4(t),
        (8, true) => adst8(t),
        (16, true) => adst16(t),
        _ => unreachable!("VP9 has no ADST of {N} points"),
    }
}

/// Transforms `LANES` rows or columns: `input[ k ]` holds value `k` of each
/// of them. Values from `NONZERO` onwards are taken as 0, which leaves out
/// most of the work.
#[inline(always)]
fn transform_lanes<const N: usize, const LANES: usize, const NONZERO: usize, const ADST: bool>(
    input: &[[i16; LANES]; N],
    output: &mut [[i16; LANES]; N],
) {
    for lane in 0..LANES {
        let mut t = [0; 32];
        for k in 0..NONZERO {
            t[const { input_places::<N, ADST>() }[k]] = input[k][lane];
        }
        transform_1d::<N, ADST>(&mut t);
        for k in 0..N {
            output[k][lane] = t[k];
        }
    }
}

/// Where the coefficient in this row and column of a block is kept: strips
/// of eight rows (four for a 4x4 block), and in each strip the values of
/// column 0, then those of column 1, and so on. That is the order the row
/// transforms read them in.
pub fn coefficient_index(tx_size: usize, row: usize, col: usize) -> usize {
    let lanes = if tx_size == 0 { 4 } else { 8 };
    (row / lanes) * (lanes << (tx_size + 2)) + col * lanes + row % lanes
}

/// The coefficients of one block and room to transform them.
pub struct Residual {
    /// In the order of `coefficient_index`, and all 0 between two blocks.
    pub coefs: [i16; 1024],
    /// The results of the row transforms, in the same order. What is left
    /// here from earlier blocks is never read.
    between: [i16; 1024],
}

impl Default for Residual {
    fn default() -> Self {
        Residual {
            coefs: [0; 1024],
            between: [0; 1024],
        }
    }
}

/// The reconstruct process (8.6.2) from step 3 on: the 2D inverse transform
/// (8.7.2) of the coefficients, added to the block at the start of `dst`.
/// They are cleared for the next block. `seen` is the bitwise OR of the
/// indexes of all non-zero ones.
pub fn reconstruct(
    dst: &mut [u8],
    stride: usize,
    residual: &mut Residual,
    tx_size: u8,
    tx_type: u8,
    lossless: bool,
    seen: usize,
) {
    debug_assert!(matches!(tx_type, DCT_DCT | ADST_DCT | DCT_ADST | ADST_ADST));
    match (tx_size, tx_type) {
        _ if lossless => add_wht(dst, stride, &mut residual.coefs),
        (0, DCT_DCT) => add_transform::<4, 4, false, false>(dst, stride, residual, seen),
        (0, ADST_DCT) => add_transform::<4, 4, false, true>(dst, stride, residual, seen),
        (0, DCT_ADST) => add_transform::<4, 4, true, false>(dst, stride, residual, seen),
        (0, _) => add_transform::<4, 4, true, true>(dst, stride, residual, seen),
        (1, DCT_DCT) => add_transform::<8, 8, false, false>(dst, stride, residual, seen),
        (1, ADST_DCT) => add_transform::<8, 8, false, true>(dst, stride, residual, seen),
        (1, DCT_ADST) => add_transform::<8, 8, true, false>(dst, stride, residual, seen),
        (1, _) => add_transform::<8, 8, true, true>(dst, stride, residual, seen),
        (2, DCT_DCT) => add_transform::<16, 8, false, false>(dst, stride, residual, seen),
        (2, ADST_DCT) => add_transform::<16, 8, false, true>(dst, stride, residual, seen),
        (2, DCT_ADST) => add_transform::<16, 8, true, false>(dst, stride, residual, seen),
        (2, _) => add_transform::<16, 8, true, true>(dst, stride, residual, seen),
        _ => add_transform::<32, 8, false, false>(dst, stride, residual, seen),
    }
}

/// Step 4 of 8.6.2 for one row: adds Round2( T, SHIFT ) and clips.
#[inline(always)]
fn add_row<const LANES: usize, const SHIFT: u32>(pixels: &mut [u8; LANES], values: &[i16; LANES]) {
    for (pixel, value) in pixels.iter_mut().zip(values) {
        let residual = value.saturating_add(1 << (SHIFT - 1)) >> SHIFT;
        *pixel = (i16::from(*pixel) + residual).clamp(0, 255) as u8;
    }
}

/// `reconstruct` for `N` by `N` values, with an ADST for the rows or the
/// columns where asked.
fn add_transform<const N: usize, const LANES: usize, const ROW_ADST: bool, const COL_ADST: bool>(
    dst: &mut [u8],
    stride: usize,
    residual: &mut Residual,
    seen: usize,
) {
    let Residual { coefs, between } = residual;
    if seen == 0 && !ROW_ADST && !COL_ADST {
        // Only the DC value is there. Every output of a DCT is then the
        // same, and so is every row and column.
        let dc = round14(i32::from(coefs[0]) * cos64(16));
        let dc = round14(i32::from(dc) * cos64(16));
        coefs[0] = 0;
        for row in dst.chunks_mut(stride).take(N) {
            for pixels in row[..N].as_chunks_mut::<LANES>().0 {
                add_transformed_row::<N, LANES>(pixels, &[dc; LANES]);
            }
        }
        return;
    }
    // All non-zero values are inside a square of these sizes, at the low
    // frequencies.
    let strip_len = N * LANES;
    let up_to = |bits: usize| (bits + 1).next_power_of_two().max(4);
    let rows = up_to(seen / strip_len * LANES + seen % LANES);
    let cols = up_to(seen % strip_len / LANES);

    // Row transforms. Rows of zeros are left out: their results are 0.
    let between = between.as_chunks_mut::<LANES>().0.as_chunks_mut::<N>().0;
    let strips = coefs.as_chunks_mut::<LANES>().0.as_chunks_mut::<N>().0;
    for (strip, out) in strips.iter_mut().zip(&mut *between).take(rows.div_ceil(LANES)) {
        transform_first::<N, LANES, ROW_ADST>(strip, out, cols);
        strip[..cols].fill([0; LANES]);
    }
    // Column transforms, and the sum. A register with 32 bytes has room for
    // twice as many columns, if there are as many.
    let between = &*between;
    if N >= 16 && avx2::available() {
        avx2::run(Columns::<N, LANES, COL_ADST> { dst, stride, between, rows });
    } else {
        add_columns::<N, LANES, LANES, COL_ADST>(dst, stride, between, rows);
    }
}

/// The column transforms of a block with 16 or 32 columns, 16 at a time.
struct Columns<'a, const N: usize, const STRIP: usize, const ADST: bool> {
    dst: &'a mut [u8],
    stride: usize,
    between: &'a [[[i16; STRIP]; N]],
    rows: usize,
}

impl<const N: usize, const STRIP: usize, const ADST: bool> Kernel for Columns<'_, N, STRIP, ADST> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Columns { dst, stride, between, rows } = self;
        add_columns::<N, STRIP, 16, ADST>(dst, stride, between, rows);
    }
}

/// Transforms the columns, `LANES` at a time, and adds the results to the block.
/// `between` has the rows in strips of `STRIP`, of which the first `rows` are
/// not all 0.
#[inline(always)]
fn add_columns<const N: usize, const STRIP: usize, const LANES: usize, const ADST: bool>(
    dst: &mut [u8],
    stride: usize,
    between: &[[[i16; STRIP]; N]],
    rows: usize,
) {
    let mut input = [[0i16; LANES]; N];
    let mut output = [[0i16; LANES]; N];
    for col in (0..N).step_by(LANES) {
        for (input, strip) in input.as_chunks_mut::<STRIP>().0.iter_mut().zip(between).take(rows.div_ceil(STRIP)) {
            let squares = &strip.as_chunks::<STRIP>().0[col / STRIP..];
            for (part, square) in squares.iter().enumerate().take(LANES / STRIP) {
                let columns = transpose(square);
                for (input, column) in input.iter_mut().zip(&columns) {
                    input[STRIP * part..][..STRIP].copy_from_slice(column);
                }
            }
        }
        if LANES == STRIP {
            transform_first::<N, LANES, ADST>(&input, &mut output, rows);
        } else {
            transform_first_here::<N, LANES, ADST>(&input, &mut output, rows);
        }
        for (row, values) in dst.chunks_mut(stride).zip(&output) {
            let pixels = row[col..].first_chunk_mut().expect("the block is inside the row");
            add_transformed_row::<N, LANES>(pixels, values);
        }
    }
}

/// `add_row` with the shift for a transform size, Min( 6, n + 2 ).
#[inline(always)]
fn add_transformed_row<const N: usize, const LANES: usize>(pixels: &mut [u8; LANES], values: &[i16; LANES]) {
    match N {
        4 => add_row::<LANES, 4>(pixels, values),
        8 => add_row::<LANES, 5>(pixels, values),
        _ => add_row::<LANES, 6>(pixels, values),
    }
}

/// `transform_lanes` for values that are 0 from `nonzero` onwards, which is
/// a power of two from 4 to `N`.
#[inline(always)]
fn transform_first_here<const N: usize, const LANES: usize, const ADST: bool>(
    input: &[[i16; LANES]; N],
    output: &mut [[i16; LANES]; N],
    nonzero: usize,
) {
    // The ADST has no such short versions: its first steps mix the values
    // at both ends.
    if nonzero >= N || ADST {
        transform_lanes::<N, LANES, N, ADST>(input, output);
    } else if nonzero == 4 {
        transform_lanes::<N, LANES, 4, ADST>(input, output);
    } else if nonzero == 8 {
        transform_lanes::<N, LANES, 8, ADST>(input, output);
    } else {
        transform_lanes::<N, LANES, 16, ADST>(input, output);
    }
}

/// `transform_first_here` as a function of its own, which the rows and the
/// columns of all transform types share.
#[inline(never)]
fn transform_first<const N: usize, const LANES: usize, const ADST: bool>(
    input: &[[i16; LANES]; N],
    output: &mut [[i16; LANES]; N],
    nonzero: usize,
) {
    transform_first_here::<N, LANES, ADST>(input, output, nonzero);
}

/// Turns `LANES` rows of `LANES` values into columns.
#[inline(always)]
fn transpose<const LANES: usize>(rows: &[[i16; LANES]; LANES]) -> [[i16; LANES]; LANES] {
    // Interleaves the first half of the rows with the second. Row and column
    // have as many bits in their number as this has to be done. By way of 32-bit
    // numbers, since the compiler moves the values one by one otherwise.
    let mut values = *rows;
    for _ in 0..LANES.trailing_zeros() {
        let mut mixed = [[0; LANES]; LANES];
        for i in 0..LANES / 2 {
            let (a, b) = (&values[i], &values[LANES / 2 + i]);
            for half in 0..2 {
                let from = LANES / 2 * half;
                let mut pairs = [0u32; LANES];
                for k in 0..LANES / 2 {
                    pairs[k] = u32::from(a[from + k] as u16) | u32::from(b[from + k] as u16) << 16;
                }
                for k in 0..LANES / 2 {
                    mixed[2 * i + half][2 * k] = pairs[k] as i16;
                    mixed[2 * i + half][2 * k + 1] = (pairs[k] >> 16) as i16;
                }
            }
        }
        values = mixed;
    }
    values
}

/// The inverse Walsh-Hadamard transform (8.7.1.10).
fn inverse_wht(t: [i32; 4], shift: u32) -> [i32; 4] {
    let [mut a, mut c, mut d, mut b] = t.map(|value| value >> shift);
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    [a, b, c, d]
}

/// `reconstruct` for a lossless 4x4 block. 16-bit input keeps all values
/// far inside 32 bits.
fn add_wht(dst: &mut [u8], stride: usize, coefs: &mut [i16; 1024]) {
    let mut rows = [[0; 4]; 4];
    for (i, row) in rows.iter_mut().enumerate() {
        let values = std::array::from_fn(|j| i32::from(coefs[coefficient_index(0, i, j)]));
        *row = inverse_wht(values, 2);
    }
    coefs[..16].fill(0);
    for j in 0..4 {
        let column = inverse_wht(rows.map(|row| row[j]), 0);
        for (row, residual) in dst.chunks_mut(stride).zip(column) {
            row[j] = (i32::from(row[j]) + residual).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::transform_spec as spec;
    use super::*;

    /// Runs `transform_lanes` on eight copies of `t`, and checks it against
    /// the spec's process.
    fn transform<const N: usize, const ADST: bool>(t: &mut [i32; 32]) {
        let input: [[i16; 8]; N] = std::array::from_fn(|k| [t[k] as i16; 8]);
        let mut output = [[0; 8]; N];
        transform_lanes::<N, 8, N, ADST>(&input, &mut output);
        if ADST {
            spec::inverse_adst(t, &mut [0; 32], N.trailing_zeros());
        } else {
            spec::inverse_dct(t, &mut [0; 32], N.trailing_zeros());
        }
        for (expected, lanes) in t.iter().zip(output) {
            assert_eq!(lanes.map(i32::from), [*expected; 8]);
        }
    }

    fn inverse_dct(t: &mut [i32; 32], n: u32) {
        match n {
            2 => transform::<4, false>(t),
            3 => transform::<8, false>(t),
            4 => transform::<16, false>(t),
            _ => transform::<32, false>(t),
        }
    }

    fn inverse_adst(t: &mut [i32; 32], n: u32) {
        match n {
            2 => transform::<4, true>(t),
            3 => transform::<8, true>(t),
            _ => transform::<16, true>(t),
        }
    }

    /// The residual of a block of `coefs` (row by row): what `reconstruct`
    /// adds to a grey block, checked against the spec's process.
    fn residual(coefs: &[i32], tx_size: u8, tx_type: u8, lossless: bool) -> Vec<i32> {
        let n0 = 4usize << tx_size;
        let mut stored = Residual {
            // Left over from an earlier block.
            between: [-7; 1024],
            ..Residual::default()
        };
        let mut seen = 0;
        for (pos, &coef) in coefs.iter().enumerate().filter(|(_, &coef)| coef != 0) {
            let index = coefficient_index(usize::from(tx_size), pos / n0, pos % n0);
            stored.coefs[index] = coef as i16;
            seen |= index;
        }
        // A row is longer than the block, and the rest of it must not change.
        let stride = n0 + 3;
        let mut pixels = vec![128u8; stride * n0];
        reconstruct(&mut pixels, stride, &mut stored, tx_size, tx_type, lossless, seen);
        assert!(stored.coefs == [0; 1024], "coefficients are left");

        let mut expected = coefs.to_vec();
        spec::inverse_transform_2d(&mut expected, u32::from(tx_size) + 2, tx_type, lossless, n0);
        let mut expected_pixels = vec![128u8; stride * n0];
        spec::add_residual(&mut expected_pixels, stride, &mut expected, u32::from(tx_size) + 2);
        assert!(pixels == expected_pixels, "size {n0} type {tx_type}");
        pixels
            .chunks(stride)
            .flat_map(|row| &row[..n0])
            .map(|&pixel| i32::from(pixel) - 128)
            .collect()
    }

    /// The inverse DCT the butterflies compute, with real cosines: DC
    /// weighted by 1 / sqrt(2), every other basis function by 1.
    fn float_idct(input: &[f64]) -> Vec<f64> {
        let n = input.len();
        (0..n)
            .map(|x| {
                (0..n)
                    .map(|k| {
                        let ck = if k == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                        let angle = (2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / (2 * n) as f64;
                        ck * input[k] * angle.cos()
                    })
                    .sum::<f64>()
            })
            .collect()
    }

    #[test]
    fn dct_of_a_dc_impulse_is_flat() {
        // A DC impulse through the spec's process for every size: each
        // output is Round2( 1000 * 11585, 14 ) = 707.
        for n in 2..=5u32 {
            let mut t = [0i32; 32];
            t[0] = 1000;
            inverse_dct(&mut t, n);
            for (i, &v) in t[..1 << n].iter().enumerate() {
                assert_eq!(v, 707, "n {n} output {i}");
            }
        }
    }

    #[test]
    fn dct_of_each_impulse_follows_the_cosine() {
        // Each basis function matches the real-valued transform within the
        // rounding of the butterflies.
        for n in 2..=5u32 {
            let n0 = 1usize << n;
            for k in 0..n0 {
                let mut t = [0i32; 32];
                    t[k] = 4096;
                inverse_dct(&mut t, n);
                let mut input = vec![0.0; n0];
                input[k] = 4096.0;
                let expected = float_idct(&input);
                for i in 0..n0 {
                    let want = expected[i];
                    assert!(
                        (f64::from(t[i]) - want).abs() <= 4.0,
                        "n {n} k {k} i {i}: {} vs {want}",
                        t[i]
                    );
                }
            }
        }
    }

    #[test]
    fn transform_sizes_on_an_impulse_match_hand_values() {
        // A DC coefficient of 64 through the whole 2D process. Rows: only
        // row 0 is nonzero, each entry Round2(64 * 11585, 14) = 45. Columns:
        // Round2(45 * 11585, 14) = 32, then the final shift.
        for (n, expected) in [(2u32, 2), (3, 1), (4, 1), (5, 1)] {
            let n0 = 1usize << n;
            let mut coefs = vec![0i32; n0 * n0];
            coefs[0] = 64;
            let coefs = residual(&coefs, n as u8 - 2, DCT_DCT, false);
            assert!(coefs.iter().all(|&v| v == expected), "n {n}: {:?}", &coefs[..4]);
        }
        // A larger DC value keeps precision at 32x32: 4000 -> 2828 -> 2000,
        // Round2(2000, 6) = 31.
        let mut coefs = vec![0i32; 1024];
        coefs[0] = 4000;
        let coefs = residual(&coefs, 3, DCT_DCT, false);
        assert!(coefs.iter().all(|&v| v == 31));
    }

    #[test]
    fn adst4_matches_the_spec_formula() {
        // T = [100, 0, 0, 0]: s0 = 528300, s1 = 992900, x3 = 0, v = 100,
        // s7 = 1337700. Outputs Round2 by 14.
        let mut t = [0i32; 32];
        t[0] = 100;
        inverse_adst(&mut t, 2);
        assert_eq!(&t[..4], &[32, 61, 82, 93]);
        let mut t = [0i32; 32];
        t[..4].copy_from_slice(&[10, -20, 30, -40]);
        inverse_adst(&mut t, 2);
        // s0 = 52830, s1 = 99290, s2 = -267540, s3 = 456360, s4 = 158490,
        // s5 = -397160, s6 = -608480, v = -60, s7 = -802620.
        // x0 = 112030, x1 = 549280, x2 = -802620, x3 = -267540.
        assert_eq!(&t[..4], &[-9, 17, -49, 57]);
    }

    #[test]
    fn adst8_and_16_follow_the_sine_basis() {
        // The VP9 ADST is a DST-IV-like transform: for an impulse at k, the
        // output i is close to sin(pi * (2i + 1) * (2k + 1) / (4 N)), scaled.
        for n in [3u32, 4] {
            let n0 = 1usize << n;
            for k in 0..n0 {
                let mut t = [0i32; 32];
                    t[k] = 4096;
                inverse_adst(&mut t, n);
                let scale = 4096.0 * (2.0 / n0 as f64).sqrt() * (n0 as f64 / 2.0).sqrt();
                for (i, &got) in t[..n0].iter().enumerate() {
                    let angle = std::f64::consts::PI * ((2 * i + 1) * (2 * k + 1)) as f64 / (4 * n0) as f64;
                    let want = scale * angle.sin();
                    assert!(
                        (f64::from(got) - want).abs() <= 4.0,
                        "n {n} k {k} i {i}: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn wht_round_trip_values() {
        // A DC-only lossless block: rows with shift 2, columns with shift 0.
        let mut coefs = vec![0i32; 16];
        coefs[0] = 40;
        let coefs = residual(&coefs, 0, DCT_DCT, true);
        // Row 0: a = 10, e = 5, T = [5, 5, 5, 5]. Columns of [5, 0, 0, 0]:
        // e = 2, T = [3, 2, 2, 2].
        assert_eq!(coefs, vec![3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]);
        // a = 4, d = -3, e = 3, b = -2, c = 6, a = 6, d = 3.
        assert_eq!(inverse_wht([7, -3, 2, 5], 0), [6, -2, 6, 3]);
    }

    #[test]
    fn add_residual_clips_and_clears() {
        // DC values of 176 and -176 in a 4x4 block give 124 and -124 after
        // the rows, 88 and -88 after the columns, and then 96 >> 4 = 6 and
        // -80 >> 4 = -5.
        for (dc, expected) in [(176, [255, 6, 106, 107]), (-176, [245, 0, 95, 96])] {
            let mut dst = [250u8, 0, 100, 101].repeat(4);
            let mut residual = Residual::default();
            residual.coefs[0] = dc;
            reconstruct(&mut dst, 4, &mut residual, 0, DCT_DCT, false, 0);
            assert_eq!(dst, expected.repeat(4));
            assert!(residual.coefs == [0; 1024]);
        }
    }

    #[test]
    fn blocks_match_the_spec_process() {
        let mut state = 0x2545_f491u32;
        let mut random = |limit: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) % limit
        };
        for tx_size in 0..4u8 {
            let n0 = 4usize << tx_size;
            for tx_type in [DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST] {
                if tx_size == 3 && tx_type != DCT_DCT {
                    continue;
                }
                // Values inside every rectangle that has a path of its own.
                let extents = [1, 4, 8, 9, 16, 24, 32];
                for rows in extents.into_iter().filter(|&rows| rows <= n0) {
                    for cols in extents.into_iter().filter(|&cols| cols <= n0) {
                        for round in 0..6 {
                            let mut coefs = vec![0i32; n0 * n0];
                            // One value in the last row and column, and
                            // some others.
                            let limit = [40, 300, 1500][round % 3];
                            let count = 1 + random(2 + (rows * cols) as u32 / 4).min(20);
                            for k in 0..count {
                                let row = if k == 0 { rows - 1 } else { random(rows as u32) as usize };
                                let col = if k == 0 { cols - 1 } else { random(cols as u32) as usize };
                                coefs[row * n0 + col] = random(2 * limit) as i32 - limit as i32;
                            }
                            residual(&coefs, tx_size, tx_type, false);
                            if tx_size == 0 {
                                residual(&coefs, 0, DCT_DCT, true);
                            }
                        }
                    }
                }
            }
        }
    }
}
