//! Scaling and inverse transforms of residual blocks: 8.5.10 to 8.5.13, with
//! the scaling factors of 8.5.9 and the default scaling lists of tables 7-3
//! and 7-4.
//!
//! H.264 has no floating-point DCT. Its transforms are sums and shifts of
//! integers, so that every decoder gets the same samples, and the scaling
//! factors make up for basis functions of different lengths. Scaling and
//! transform therefore only make sense together.
//!
//! # Sixteen bits
//!
//! For every step these clauses forbid a stream to produce a value outside
//! -2^(7 + bitDepth) to 2^(7 + bitDepth) - 1. At a bit depth of 8, the only
//! one decoded here, that is the range of `i16`. So blocks are `i16`, eight
//! values fit in one vector register, and the transforms add with wrapping. A
//! valid stream never makes them wrap. In a damaged one the block comes out
//! wrong, as it would anyway, but nothing overflows. Only scaling multiplies
//! in 32 bits, since its limit holds for the result and not for the product
//! (the notes at the end of 8.5.10 and 8.5.11.2 point that out).
//!
//! # Layout
//!
//! Element (i, j) of a block, row i and column j, is at `i * width + j`.

use super::residual::{ZIGZAG_4X4, ZIGZAG_8X8};

/// The matrix v of equation 8-315, by `qP % 6`: `normAdjust4x4` for positions
/// where row and column are both even, both odd, and the rest.
const NORM_ADJUST_4X4: [[i16; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// The column of [`NORM_ADJUST_4X4`] for a position, equation 8-314.
const fn norm_class_4x4(pos: usize) -> usize {
    let (i, j) = (pos / 4, pos % 4);
    match (i % 2, j % 2) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

/// `normAdjust4x4( m, i, j )` for every position.
const NORM_4X4: [[i16; 16]; 6] = {
    let mut table = [[0; 16]; 6];
    let mut at = 0;
    while at < 6 * 16 {
        let (m, pos) = (at / 16, at % 16);
        table[m][pos] = NORM_ADJUST_4X4[m][norm_class_4x4(pos)];
        at += 1;
    }
    table
};

/// The matrix v of equation 8-318, by `qP % 6`: `normAdjust8x8` for its six
/// classes of positions.
const NORM_ADJUST_8X8: [[i16; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// The column of [`NORM_ADJUST_8X8`] for a position, equation 8-317. The
/// conditions stand in the standard's order.
const fn pos_class_8x8(pos: usize) -> usize {
    let (i, j) = (pos / 8, pos % 8);
    if i % 4 == 0 && j % 4 == 0 {
        0
    } else if i % 2 == 1 && j % 2 == 1 {
        1
    } else if i % 4 == 2 && j % 4 == 2 {
        2
    } else if (i % 4 == 0 && j % 2 == 1) || (i % 2 == 1 && j % 4 == 0) {
        3
    } else if (i % 4 == 0 && j % 4 == 2) || (i % 4 == 2 && j % 4 == 0) {
        4
    } else {
        5
    }
}

/// `normAdjust8x8( m, i, j )` for every position.
const NORM_8X8: [[i16; 64]; 6] = {
    let mut table = [[0; 64]; 6];
    let mut at = 0;
    while at < 6 * 64 {
        let (m, pos) = (at / 64, at % 64);
        table[m][pos] = NORM_ADJUST_8X8[m][pos_class_8x8(pos)];
        at += 1;
    }
    table
};

/// `Flat_4x4_16` of 7.4.2.1.1: the weights in force when a stream has no
/// scaling matrix.
pub const FLAT_WEIGHT_SCALE_4X4: [u8; 16] = [16; 16];

/// `Flat_8x8_16` of 7.4.2.1.1.
pub const FLAT_WEIGHT_SCALE_8X8: [u8; 64] = [16; 64];

/// Table 7-3, `Default_4x4_Intra`. The table lists it in zig-zag order, this
/// is the block it stands for (8.5.6).
pub const DEFAULT_SCALING_LIST_4X4_INTRA: [u8; 16] = from_zigzag_4x4(&[
    6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
]);

/// Table 7-3, `Default_4x4_Inter`, as a block.
pub const DEFAULT_SCALING_LIST_4X4_INTER: [u8; 16] = from_zigzag_4x4(&[
    10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
]);

/// Table 7-4, `Default_8x8_Intra`, as a block (8.5.7).
pub const DEFAULT_SCALING_LIST_8X8_INTRA: [u8; 64] = from_zigzag_8x8(&[
    6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, //
    23, 23, 23, 23, 23, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, //
    27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31, //
    31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
]);

/// Table 7-4, `Default_8x8_Inter`, as a block.
pub const DEFAULT_SCALING_LIST_8X8_INTER: [u8; 64] = from_zigzag_8x8(&[
    9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, //
    21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 24, 24, 24, 24, //
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27, //
    27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
]);

const fn from_zigzag_4x4(list: &[u8; 16]) -> [u8; 16] {
    let mut block = [0; 16];
    let mut k = 0;
    while k < 16 {
        block[ZIGZAG_4X4[k]] = list[k];
        k += 1;
    }
    block
}

const fn from_zigzag_8x8(list: &[u8; 64]) -> [u8; 64] {
    let mut block = [0; 64];
    let mut k = 0;
    while k < 64 {
        block[ZIGZAG_8X8[k]] = list[k];
        k += 1;
    }
    block
}

/// Stores a scaled coefficient, which the standard allows no more than 16
/// bits. One that a faulty stream makes larger becomes the nearest value.
#[inline(always)]
fn saturate(value: i32) -> i16 {
    value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// `( c * LevelScale ) << shift`, for the equations that shift left.
#[inline(always)]
fn scale_up(level: i16, level_scale: i16, shift: usize) -> i16 {
    saturate((i32::from(level) * i32::from(level_scale)) << shift)
}

/// `( c * LevelScale + 2^( shift - 1 ) ) >> shift`, for the equations that
/// shift right.
#[inline(always)]
fn scale_down(level: i16, level_scale: i16, shift: usize) -> i16 {
    let product = i32::from(level) * i32::from(level_scale);
    saturate((product + (1 << (shift - 1))) >> shift)
}

/// The loop of the two scaling processes: `LevelScale` is weight times norm
/// (equations 8-313 and 8-316), at most 255 * 58. `unity` is the qP at which
/// the equations neither shift left nor right.
#[inline(always)]
fn scale_block<const N: usize>(
    block: &mut [i16; N],
    qp: u8,
    unity: usize,
    norm: &[i16; N],
    weight_scale: &[u8; N],
) {
    let period = usize::from(qp) / 6;
    let coefficients = block.iter_mut().zip(norm.iter().zip(weight_scale));
    if usize::from(qp) >= unity {
        let shift = period - unity / 6;
        for (c, (&norm, &weight)) in coefficients {
            *c = scale_up(*c, norm * i16::from(weight), shift);
        }
    } else {
        let shift = unity / 6 - period;
        for (c, (&norm, &weight)) in coefficients {
            *c = scale_down(*c, norm * i16::from(weight), shift);
        }
    }
}

/// `LevelScale4x4( m, i, j )` for every position, equation 8-313.
#[inline]
pub(super) fn level_scale_4x4(m: usize, weight_scale: &[u8; 16]) -> [i16; 16] {
    level_scale(&NORM_4X4[m], weight_scale)
}

/// `LevelScale8x8( m, i, j )` for every position, equation 8-316.
#[inline]
pub(super) fn level_scale_8x8(m: usize, weight_scale: &[u8; 64]) -> [i16; 64] {
    level_scale(&NORM_8X8[m], weight_scale)
}

/// Weight times norm, at most 255 * 58.
#[inline(always)]
fn level_scale<const N: usize>(norm: &[i16; N], weight_scale: &[u8; N]) -> [i16; N] {
    let mut scale = *norm;
    for (scale, &weight) in scale.iter_mut().zip(weight_scale) {
        *scale *= i16::from(weight);
    }
    scale
}

/// Scaling process for residual 4x4 blocks, 8.5.12.1.
///
/// `skip_dc` leaves element (0, 0) as it is (equation 8-335), for the blocks
/// whose DC coefficient comes scaled from [`dequant_luma_dc`] or
/// [`dequant_chroma_dc`].
#[inline]
pub fn dequant_4x4(block: &mut [i16; 16], qp: u8, weight_scale: &[u8; 16], skip_dc: bool) {
    let dc = block[0];
    scale_block(block, qp, 24, &NORM_4X4[usize::from(qp) % 6], weight_scale);
    if skip_dc {
        block[0] = dc;
    }
}

/// Scaling process for residual 8x8 blocks, 8.5.13.1.
#[inline]
pub fn dequant_8x8(block: &mut [i16; 64], qp: u8, weight_scale: &[u8; 64]) {
    scale_block(block, qp, 36, &NORM_8X8[usize::from(qp) % 6], weight_scale);
}

/// `LevelScale4x4( qP % 6, 0, 0 )`, which the two DC processes use for all
/// their values.
#[inline]
fn dc_level_scale(qp: u8, weight_scale: &[u8; 16]) -> i16 {
    i16::from(weight_scale[0]) * NORM_4X4[usize::from(qp) % 6][0]
}

/// Scaling and transformation process for the DC coefficients of an
/// `Intra_16x16` macroblock, 8.5.10.
///
/// `dc` is the array c on entry and dcY on return: element (i, j) belongs to
/// the 4x4 block in row i and column j of the macroblock.
pub fn dequant_luma_dc(dc: &mut [i16; 16], qp: u8, weight_scale: &[u8; 16]) {
    hadamard_4x4(dc);
    let level_scale = dc_level_scale(qp, weight_scale);
    let period = usize::from(qp) / 6;
    if period >= 6 {
        for f in dc {
            *f = scale_up(*f, level_scale, period - 6);
        }
    } else {
        for f in dc {
            *f = scale_down(*f, level_scale, 6 - period);
        }
    }
}

/// Equation 8-320: the array times the same matrix of ones and minus ones
/// from the left and from the right.
fn hadamard_4x4(block: &mut [i16; 16]) {
    /// Multiplies a column of four values by the matrix.
    fn product([c0, c1, c2, c3]: [i16; 4]) -> [i16; 4] {
        let (a, b) = (c0.wrapping_add(c1), c2.wrapping_add(c3));
        let (c, d) = (c0.wrapping_sub(c1), c2.wrapping_sub(c3));
        [
            a.wrapping_add(b), // 1  1  1  1
            a.wrapping_sub(b), // 1  1 -1 -1
            c.wrapping_sub(d), // 1 -1 -1  1
            c.wrapping_add(d), // 1 -1  1 -1
        ]
    }
    side_by_side(block, product);
    transpose::<4, 16>(block);
    side_by_side(block, product);
    transpose::<4, 16>(block);
}

/// Scaling and transformation process for chroma DC coefficients with
/// `ChromaArrayType` 1, 8.5.11.
pub fn dequant_chroma_dc(dc: &mut [i16; 4], qp: u8, weight_scale: &[u8; 16]) {
    // Equation 8-324: [1 1; 1 -1] times c times [1 1; 1 -1].
    let [c00, c01, c10, c11] = *dc;
    let (top, top_difference) = (c00.wrapping_add(c01), c00.wrapping_sub(c01));
    let (bottom, bottom_difference) = (c10.wrapping_add(c11), c10.wrapping_sub(c11));
    let f = [
        top.wrapping_add(bottom),
        top_difference.wrapping_add(bottom_difference),
        top.wrapping_sub(bottom),
        top_difference.wrapping_sub(bottom_difference),
    ];

    // Equation 8-326.
    let level_scale = i32::from(dc_level_scale(qp, weight_scale));
    let period = usize::from(qp) / 6;
    *dc = f.map(|f| saturate(((i32::from(f) * level_scale) << period) >> 5));
}

/// The one-dimensional transform of 8.5.12.2, equations 8-338 to 8-345.
#[inline(always)]
pub(super) fn transform_4([d0, d1, d2, d3]: [i16; 4]) -> [i16; 4] {
    let e0 = d0.wrapping_add(d2);
    let e1 = d0.wrapping_sub(d2);
    let e2 = (d1 >> 1).wrapping_sub(d3);
    let e3 = d1.wrapping_add(d3 >> 1);
    [
        e0.wrapping_add(e3),
        e1.wrapping_add(e2),
        e1.wrapping_sub(e2),
        e0.wrapping_sub(e3),
    ]
}

/// The one-dimensional transform of 8.5.13.2, equations 8-358 to 8-381.
#[inline(always)]
pub(super) fn transform_8([d0, d1, d2, d3, d4, d5, d6, d7]: [i16; 8]) -> [i16; 8] {
    let e0 = d0.wrapping_add(d4);
    let e1 = d5.wrapping_sub(d3).wrapping_sub(d7).wrapping_sub(d7 >> 1);
    let e2 = d0.wrapping_sub(d4);
    let e3 = d1.wrapping_add(d7).wrapping_sub(d3).wrapping_sub(d3 >> 1);
    let e4 = (d2 >> 1).wrapping_sub(d6);
    let e5 = d7.wrapping_sub(d1).wrapping_add(d5).wrapping_add(d5 >> 1);
    let e6 = d2.wrapping_add(d6 >> 1);
    let e7 = d3.wrapping_add(d5).wrapping_add(d1).wrapping_add(d1 >> 1);

    let f0 = e0.wrapping_add(e6);
    let f1 = e1.wrapping_add(e7 >> 2);
    let f2 = e2.wrapping_add(e4);
    let f3 = e3.wrapping_add(e5 >> 2);
    let f4 = e2.wrapping_sub(e4);
    let f5 = (e3 >> 2).wrapping_sub(e5);
    let f6 = e0.wrapping_sub(e6);
    let f7 = e7.wrapping_sub(e1 >> 2);

    [
        f0.wrapping_add(f7),
        f2.wrapping_add(f5),
        f4.wrapping_add(f3),
        f6.wrapping_add(f1),
        f6.wrapping_sub(f1),
        f4.wrapping_sub(f3),
        f2.wrapping_sub(f5),
        f0.wrapping_sub(f7),
    ]
}

/// Runs `transform` on every column of a block. The columns do not depend on
/// each other, so the compiler works on all of them at once.
#[inline(always)]
fn side_by_side<const N: usize, const AREA: usize>(
    block: &mut [i16; AREA],
    transform: impl Fn([i16; N]) -> [i16; N],
) {
    let input = *block;
    for column in 0..N {
        let mut d = [0; N];
        for (row, d) in d.iter_mut().enumerate() {
            *d = input[row * N + column];
        }
        let transformed = transform(d);
        for (row, &value) in transformed.iter().enumerate() {
            block[row * N + column] = value;
        }
    }
}

/// Exchanges rows and columns.
///
/// An element's place in the array is its row number followed by its column
/// number, in binary. Interleaving the two halves of the array moves the top
/// bit of every place to the bottom, so after as many steps as a row number
/// has bits, row and column have changed places.
#[inline(always)]
fn transpose<const N: usize, const AREA: usize>(block: &mut [i16; AREA]) {
    let mut other = [0; AREA];
    for step in 0..N.trailing_zeros() {
        if step % 2 == 0 {
            interleave_halves(block, &mut other);
        } else {
            interleave_halves(&other, block);
        }
    }
    if N.trailing_zeros() % 2 == 1 {
        *block = other;
    }
}

/// One step of [`transpose`]: takes one element of the first half, one of the
/// second half, and so on.
///
/// A function call on purpose. Alone, the loop becomes two instructions for
/// eight pairs. Inlined, the compiler sees that several steps in a row only
/// rename places, and moves every element on its own, which takes longer.
#[inline(never)]
fn interleave_halves<const AREA: usize>(from: &[i16; AREA], to: &mut [i16; AREA]) {
    let (first, second) = from.split_at(AREA / 2);
    for (pair, (&a, &b)) in to.as_chunks_mut().0.iter_mut().zip(first.iter().zip(second)) {
        *pair = [a, b];
    }
}

/// Transformation process for residual 4x4 blocks, 8.5.12.2: scaled
/// coefficients in, residual samples out.
///
/// The rows come first and the columns second. The order matters, because the
/// shifts inside [`transform_4`] round.
pub fn inverse_4x4(block: &mut [i16; 16]) {
    if let Some(residual) = only_dc(block) {
        block.fill(residual);
        return;
    }
    transpose::<4, 16>(block);
    side_by_side(block, transform_4);
    transpose::<4, 16>(block);
    side_by_side(block, transform_4);
    for h in block {
        *h = round(*h);
    }
}

/// Transformation process for residual 8x8 blocks, 8.5.13.2, as
/// [`inverse_4x4`].
pub fn inverse_8x8(block: &mut [i16; 64]) {
    if let Some(residual) = only_dc(block) {
        block.fill(residual);
        return;
    }
    transpose::<8, 64>(block);
    side_by_side(block, transform_8);
    transpose::<8, 64>(block);
    side_by_side(block, transform_8);
    for m in block {
        *m = round(*m);
    }
}

/// Equations 8-354 and 8-406.
#[inline(always)]
pub(super) fn round(h: i16) -> i16 {
    h.wrapping_add(32) >> 6
}

/// The residual of every sample of a block that has no coefficient but the
/// first one. Both transforms copy that coefficient to all positions.
#[inline(always)]
fn only_dc<const AREA: usize>(block: &[i16; AREA]) -> Option<i16> {
    let mut ac = *block;
    ac[0] = 0;
    let any = ac.iter().fold(0, |any, &c| any | c);
    (any == 0).then(|| round(block[0]))
}

/// Adds a residual block to the prediction, with the clipping of `Clip1`
/// (equations 8-299, 8-302, 8-303 and 8-308). `offset` is the first sample of
/// the block in the plane `dst`.
#[inline(always)]
fn add_residual<const N: usize>(dst: &mut [u8], offset: usize, stride: usize, block: &[i16]) {
    for (i, residual) in block.as_chunks::<N>().0.iter().enumerate() {
        let row = offset + i * stride;
        for (sample, &residual) in dst[row..row + N].iter_mut().zip(residual) {
            // A residual is an `i16` shifted right by 6.
            *sample = (i16::from(*sample) + residual).clamp(0, 255) as u8;
        }
    }
}

/// [`add_residual`] for a 4x4 block.
pub fn add_residual_4x4(dst: &mut [u8], offset: usize, stride: usize, block: &[i16; 16]) {
    add_residual::<4>(dst, offset, stride, block);
}

/// [`add_residual`] for an 8x8 block.
pub fn add_residual_8x8(dst: &mut [u8], offset: usize, stride: usize, block: &[i16; 64]) {
    add_residual::<8>(dst, offset, stride, block);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A DC-only block must reconstruct to a flat residual, because the DC
    /// basis function is constant. This is the one property of the transform
    /// that can be checked without transcribing spec test vectors.
    #[test]
    fn dc_only_block_is_flat() {
        for dc in [-512, -64, -1, 0, 1, 64, 512] {
            let mut block = [0i16; 16];
            block[0] = dc;
            inverse_4x4(&mut block);

            let expected: i16 = (dc + 32) >> 6;
            assert!(
                block.iter().all(|&v| v == expected),
                "dc {dc} gave {block:?}, expected all {expected}"
            );
        }
    }

    /// A damaged stream can hold levels far past what the spec allows. They
    /// must go through every step without a panic (tests are built with
    /// overflow checks), at every QP and with the largest weights.
    #[test]
    fn impossible_levels_do_not_overflow() {
        for level in [i16::MIN, -(1 << 14) - 1, 1 << 14, i16::MAX] {
            for qp in 0..=51 {
                for other in [level, level.wrapping_neg(), !level, 0] {
                    let mut small: [i16; 16] =
                        std::array::from_fn(|i| if i % 3 == 0 { level } else { other });
                    let mut dc = small;
                    let mut chroma = [level, other, level, other];
                    let mut large: [i16; 64] = std::array::from_fn(|i| small[i % 16]);
                    let mut unscaled = (small, large);
                    dequant_luma_dc(&mut dc, qp, &[255; 16]);
                    dequant_chroma_dc(&mut chroma, qp, &[255; 16]);
                    dequant_4x4(&mut small, qp, &[255; 16], false);
                    dequant_8x8(&mut large, qp, &[255; 64]);
                    inverse_4x4(&mut small);
                    inverse_8x8(&mut large);
                    inverse_4x4(&mut unscaled.0);
                    inverse_8x8(&mut unscaled.1);
                    // Whatever came out, adding it must work too.
                    let mut plane = [0u8; 64];
                    add_residual_4x4(&mut plane, 0, 8, &small);
                    add_residual_4x4(&mut plane, 0, 8, &unscaled.0);
                    add_residual_8x8(&mut plane, 0, 8, &large);
                    add_residual_8x8(&mut plane, 0, 8, &unscaled.1);
                }
            }
        }
    }

    /// The transforms of 8.5.12.2 and 8.5.13.2 as the standard writes them:
    /// an array per set of intermediate values, 32 bits wide, no shortcut.
    ///
    /// Returns `None` for coefficients that make any of them leave the range
    /// the standard allows for 8-bit video.
    mod as_written {
        const RANGE: std::ops::RangeInclusive<i32> = -(1 << 15)..=(1 << 15) - 1;

        /// A transformed row or column, and the values on the way to it.
        type Row<const N: usize> = ([i32; N], Vec<i32>);

        /// One row or column of the 4x4 transform.
        fn row_4(d: [i32; 4]) -> Row<4> {
            let e = [d[0] + d[2], d[0] - d[2], (d[1] >> 1) - d[3], d[1] + (d[3] >> 1)];
            let f = [e[0] + e[3], e[1] + e[2], e[1] - e[2], e[0] - e[3]];
            (f, e.to_vec())
        }

        /// One row or column of the 8x8 transform.
        fn row_8(d: [i32; 8]) -> Row<8> {
            let e = [
                d[0] + d[4],
                -d[3] + d[5] - d[7] - (d[7] >> 1),
                d[0] - d[4],
                d[1] + d[7] - d[3] - (d[3] >> 1),
                (d[2] >> 1) - d[6],
                -d[1] + d[7] + d[5] + (d[5] >> 1),
                d[2] + (d[6] >> 1),
                d[3] + d[5] + d[1] + (d[1] >> 1),
            ];
            let f = [
                e[0] + e[6],
                e[1] + (e[7] >> 2),
                e[2] + e[4],
                e[3] + (e[5] >> 2),
                e[2] - e[4],
                (e[3] >> 2) - e[5],
                e[0] - e[6],
                e[7] - (e[1] >> 2),
            ];
            let g = [
                f[0] + f[7],
                f[2] + f[5],
                f[4] + f[3],
                f[6] + f[1],
                f[6] - f[1],
                f[4] - f[3],
                f[2] - f[5],
                f[0] - f[7],
            ];
            (g, [e, f].concat())
        }

        fn two_passes<const N: usize>(
            coefficients: &[i16],
            transform: fn([i32; N]) -> Row<N>,
        ) -> Option<Vec<i16>> {
            let mut block: Vec<i32> = coefficients.iter().map(|&c| i32::from(c)).collect();
            let mut in_range = true;
            for i in 0..N {
                let (out, inside) = transform(std::array::from_fn(|j| block[i * N + j]));
                in_range &= inside.iter().chain(&out).all(|v| RANGE.contains(v));
                for (j, v) in out.into_iter().enumerate() {
                    block[i * N + j] = v;
                }
            }
            for j in 0..N {
                let (out, inside) = transform(std::array::from_fn(|i| block[i * N + j]));
                in_range &= inside.iter().all(|v| RANGE.contains(v));
                // The last sums have to leave room for the rounding term.
                in_range &= out.iter().all(|&v| RANGE.contains(&v) && RANGE.contains(&(v + 32)));
                for (i, v) in out.into_iter().enumerate() {
                    block[i * N + j] = v;
                }
            }
            in_range.then(|| block.iter().map(|&v| ((v + 32) >> 6) as i16).collect())
        }

        pub fn inverse_4x4(coefficients: &[i16; 16]) -> Option<Vec<i16>> {
            two_passes(coefficients, row_4)
        }

        pub fn inverse_8x8(coefficients: &[i16; 64]) -> Option<Vec<i16>> {
            two_passes(coefficients, row_8)
        }
    }

    /// Pseudo-random numbers (xorshift), so that every run checks the same.
    struct Random(u32);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }

        /// A block with about one coefficient in `sparsity` not zero, each
        /// below `limit` in size.
        fn block<const AREA: usize>(&mut self, sparsity: u32, limit: i32) -> [i16; AREA] {
            std::array::from_fn(|_| {
                if self.next().is_multiple_of(sparsity) {
                    (self.next() as i32 % limit) as i16
                } else {
                    0
                }
            })
        }
    }

    /// Wrapping 16-bit arithmetic must give what the standard's formulas give
    /// for every block it allows, up to the largest coefficients.
    #[test]
    fn the_transforms_match_the_formulas_on_every_allowed_block() {
        let mut random = Random(0x2645_1234);
        let mut allowed = [0; 2];
        for round in 0..20_000u32 {
            let sparsity = [1, 2, 6, 20][round as usize % 4];
            let limit = [16, 300, 2500, 8000, 32768][round as usize % 5];
            let small: [i16; 16] = random.block(sparsity, limit);
            if let Some(expected) = as_written::inverse_4x4(&small) {
                let mut block = small;
                inverse_4x4(&mut block);
                assert_eq!(block[..], expected[..], "4x4 {small:?}");
                allowed[0] += 1;
            }
            let large: [i16; 64] = random.block(sparsity, limit);
            if let Some(expected) = as_written::inverse_8x8(&large) {
                let mut block = large;
                inverse_8x8(&mut block);
                assert_eq!(block[..], expected[..], "8x8 {large:?}");
                allowed[1] += 1;
            }
        }
        assert!(allowed.iter().all(|&n| n > 5_000), "too few blocks were compared: {allowed:?}");
    }

    /// The scaling equations with 64-bit numbers, for every QP, against levels
    /// up to the largest whose result the standard allows.
    #[test]
    fn scaling_matches_the_equations_up_to_the_largest_levels() {
        let mut random = Random(77);
        /// Equations 8-321, 8-322, 8-336, 8-337, 8-356 and 8-357, which only
        /// differ in the QP where the shift changes direction.
        fn scaled(c: i16, level_scale: i64, qp: u8, unity: i64) -> i64 {
            let shift = i64::from(qp) / 6 - unity / 6;
            let product = i64::from(c) * level_scale;
            if shift >= 0 {
                product << shift
            } else {
                (product + (1 << (-shift - 1))) >> -shift
            }
        }
        let fits = |v: i64| (-32768..=32767).contains(&v);
        for qp in 0..=51u8 {
            let m = usize::from(qp) % 6;
            for limit in [4, 60, 1000, 32768] {
                let weights: [u8; 64] = std::array::from_fn(|_| 1 + (random.next() % 255) as u8);
                let weights_4x4: [u8; 16] = weights[..16].try_into().unwrap();

                let levels: [i16; 64] = random.block(1, limit);
                let mut block = levels;
                dequant_8x8(&mut block, qp, &weights);
                for pos in 0..64 {
                    let level_scale =
                        i64::from(weights[pos]) * i64::from(NORM_ADJUST_8X8[m][pos_class_8x8(pos)]);
                    let expected = scaled(levels[pos], level_scale, qp, 36);
                    assert!(!fits(expected) || i64::from(block[pos]) == expected, "8x8 qp {qp}");
                }

                let levels: [i16; 16] = random.block(1, limit);
                let mut block = levels;
                dequant_4x4(&mut block, qp, &weights_4x4, false);
                for pos in 0..16 {
                    let level_scale =
                        i64::from(weights[pos]) * i64::from(NORM_ADJUST_4X4[m][norm_class_4x4(pos)]);
                    let expected = scaled(levels[pos], level_scale, qp, 24);
                    assert!(!fits(expected) || i64::from(block[pos]) == expected, "4x4 qp {qp}");
                }

                // One coefficient alone gives the same f everywhere, up to
                // its sign.
                let level_scale = i64::from(weights[0]) * i64::from(NORM_ADJUST_4X4[m][0]);
                let mut dc = [0i16; 16];
                dc[0] = levels[0];
                dequant_luma_dc(&mut dc, qp, &weights_4x4);
                let expected = scaled(levels[0], level_scale, qp, 36);
                assert!(!fits(expected) || dc.iter().all(|&v| i64::from(v) == expected));

                // Equation 8-326.
                let mut dc = [levels[0], 0, 0, 0];
                dequant_chroma_dc(&mut dc, qp, &weights_4x4);
                let expected = ((i64::from(levels[0]) * level_scale) << (qp / 6)) >> 5;
                assert!(!fits(expected) || dc.iter().all(|&v| i64::from(v) == expected));
            }
        }
    }

    /// Equations 8-320 and 8-324, multiplied out.
    #[test]
    fn the_dc_transforms_are_the_matrix_products_of_the_standard() {
        const M4: [[i32; 4]; 4] = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1]];
        const M2: [[i32; 2]; 2] = [[1, 1], [1, -1]];
        let mut random = Random(5);
        for _ in 0..200 {
            let c: [i16; 16] = random.block(1, 500);
            let mut f = c;
            hadamard_4x4(&mut f);
            for i in 0..4 {
                for j in 0..4 {
                    let expected: i32 = (0..16)
                        .map(|at| M4[i][at / 4] * i32::from(c[at]) * M4[at % 4][j])
                        .sum();
                    assert_eq!(i32::from(f[i * 4 + j]), expected, "luma f{i}{j}");
                }
            }

            let c: [i16; 4] = random.block(1, 500);
            // Weight 16 and qP 6 make the scale 10 * 16 * 2 / 32, which is 10.
            let mut dc = c;
            dequant_chroma_dc(&mut dc, 6, &[16; 16]);
            for i in 0..2 {
                for j in 0..2 {
                    let f: i32 = (0..4)
                        .map(|at| M2[i][at / 2] * i32::from(c[at]) * M2[at % 2][j])
                        .sum();
                    assert_eq!(i32::from(dc[i * 2 + j]), f * 10, "chroma f{i}{j}");
                }
            }
        }
    }

    /// The DC-only fast path must agree with the full inverse transform at
    /// every possible DC coefficient, not just at the flat value the shortcut
    /// returns.
    #[test]
    fn dc_only_fast_path_matches_full_transform_for_every_dc() {
        for dc in -2048..=2047 {
            let mut fast = [0i16; 16];
            fast[0] = dc;
            let full = as_written::inverse_4x4(&fast).expect("in range");
            inverse_4x4(&mut fast);
            assert_eq!(fast[..], full[..], "4x4 dc {dc}");

            let mut fast = [0i16; 64];
            fast[0] = dc;
            let full = as_written::inverse_8x8(&fast).expect("in range");
            inverse_8x8(&mut fast);
            assert_eq!(fast[..], full[..], "8x8 dc {dc}");
        }
    }

    #[test]
    fn flat_weight_scale_fast_path_matches_generic_dequant() {
        for qp in 0..=51u8 {
            for skip_dc in [false, true] {
                let mut fast = [3i16, -7, 2, 11, 5, -1, 8, 16, -4, 6, 0, 9, -13, 4, 7, -2];
                let mut generic = fast.map(i32::from);
                dequant_4x4(&mut fast, qp, &FLAT_WEIGHT_SCALE_4X4, skip_dc);
                // Generic path via the same formula with a non-flat branch
                // forced: compute directly from the weight and the norm.
                let q = qp as usize;
                let (m, sh) = (q % 6, q / 6);
                let start = usize::from(skip_dc);
                for (pos, value) in generic.iter_mut().enumerate().skip(start) {
                    let s = i32::from(FLAT_WEIGHT_SCALE_4X4[pos]) * i32::from(NORM_4X4[m][pos]);
                    *value = if qp >= 24 {
                        (*value * s) << (sh - 4)
                    } else {
                        (*value * s + (1 << (4 - sh - 1))) >> (4 - sh)
                    };
                    *value = (*value).clamp(-32768, 32767);
                }
                assert_eq!(fast.map(i32::from), generic, "4x4 qp {qp} skip_dc {skip_dc}");
            }
        }
    }

    /// The transform is linear on even coefficients, so superposition must
    /// hold there. This catches butterfly wiring mistakes a DC-only test
    /// cannot see, because it exercises every basis function.
    ///
    /// Odd coefficients are excluded deliberately: the `>> 1` terms make the
    /// integer transform only piecewise linear on them, which is by design.
    #[test]
    fn even_coefficients_superpose() {
        let a: [i16; 16] = [
            80, -16, 32, 4, -8, 24, 0, -12, 16, 8, -4, 20, 0, -28, 12, 36,
        ];
        let b: [i16; 16] = [
            -24, 40, -8, 16, 12, -20, 28, 4, -32, 0, 24, -8, 20, 16, -12, 8,
        ];

        let mut ta = a;
        inverse_4x4(&mut ta);
        let mut tb = b;
        inverse_4x4(&mut tb);

        let mut sum = [0i16; 16];
        for i in 0..16 {
            sum[i] = a[i] + b[i];
        }
        inverse_4x4(&mut sum);

        for i in 0..16 {
            // The separate transforms round once each, the combined one only
            // once in total, so they may differ by a single unit.
            let combined = ta[i] + tb[i];
            assert!(
                (sum[i] - combined).abs() <= 1,
                "position {i}: sum {} vs separate {combined}",
                sum[i]
            );
        }
    }

    /// The Hadamard transform is its own inverse up to a factor of 4 per
    /// dimension, so applying it twice must scale by 16.
    #[test]
    fn hadamard_4x4_is_involutive_up_to_scale() {
        let original: [i16; 16] = [5, -3, 8, 1, 0, 7, -2, 4, 9, -6, 3, -1, 2, 5, -8, 6];
        let mut block = original;
        hadamard_4x4(&mut block);
        hadamard_4x4(&mut block);

        for i in 0..16 {
            assert_eq!(block[i], original[i] * 16, "position {i}");
        }
    }

    /// Dequantisation must be monotonic in qP: raising the quantiser can only
    /// widen the reconstructed step size. A sign or shift error in the
    /// qP < 24 branch shows up here as a discontinuity at the boundary.
    #[test]
    fn dequant_step_grows_with_qp() {
        let mut previous = 0;
        for qp in 0..=51u8 {
            let mut block = [0i16; 16];
            block[0] = 1;
            dequant_4x4(&mut block, qp, &FLAT_WEIGHT_SCALE_4X4, false);
            assert!(
                block[0] >= previous,
                "qp {qp} produced step {} after {previous}",
                block[0]
            );
            previous = block[0];
        }
    }

    /// qP increasing by 6 doubles the quantisation step, by construction: that
    /// is why `normAdjust` has exactly six rows.
    #[test]
    fn dequant_doubles_every_six_qp() {
        for qp in 24..=45u8 {
            let mut low = [0i16; 16];
            low[5] = 3;
            dequant_4x4(&mut low, qp, &FLAT_WEIGHT_SCALE_4X4, false);

            let mut high = [0i16; 16];
            high[5] = 3;
            dequant_4x4(&mut high, qp + 6, &FLAT_WEIGHT_SCALE_4X4, false);

            assert_eq!(high[5], low[5] * 2, "qp {qp} to {}", qp + 6);
        }
    }

    #[test]
    fn dequant_skip_dc_leaves_position_zero_alone() {
        let mut block = [7i16; 16];
        dequant_4x4(&mut block, 30, &FLAT_WEIGHT_SCALE_4X4, true);
        assert_eq!(block[0], 7);
        assert_ne!(block[1], 7);
    }

    #[test]
    fn dc_only_8x8_block_is_flat() {
        for dc in [-512, -64, -1, 0, 1, 64, 512] {
            let mut block = [0i16; 64];
            block[0] = dc;
            inverse_8x8(&mut block);

            let expected: i16 = (dc + 32) >> 6;
            assert!(
                block.iter().all(|&v| v == expected),
                "dc {dc} did not give a flat {expected}"
            );
        }
    }

    /// Same superposition argument as the 4x4 case. Coefficients are multiples
    /// of 8 because the 8x8 butterflies use `>> 2` as well as `>> 1`, so
    /// linearity only holds where neither shift truncates.
    #[test]
    fn even_coefficients_superpose_8x8() {
        let mut a = [0i16; 64];
        let mut b = [0i16; 64];
        for i in 0..64 {
            a[i] = ((i as i16 % 7) - 3) * 8;
            b[i] = ((i as i16 % 5) - 2) * 16;
        }

        let mut ta = a;
        inverse_8x8(&mut ta);
        let mut tb = b;
        inverse_8x8(&mut tb);

        let mut sum = [0i16; 64];
        for i in 0..64 {
            sum[i] = a[i] + b[i];
        }
        inverse_8x8(&mut sum);

        for i in 0..64 {
            let combined = ta[i] + tb[i];
            assert!(
                (sum[i] - combined).abs() <= 1,
                "position {i}: sum {} vs separate {combined}",
                sum[i]
            );
        }
    }

    /// The norm of a position is the product of a row's and a column's, so a
    /// mixed class is the geometric mean of the two it is made of. And six
    /// steps of qP double the scale, so each step is a sixth of an octave.
    #[test]
    fn the_norm_tables_have_the_proportions_of_the_transforms() {
        let mean = |a: i16, b: i16| f64::from(a * b).sqrt();
        for v in NORM_ADJUST_4X4 {
            assert!((f64::from(v[2]) - mean(v[0], v[1])).abs() < 0.6, "4x4 {v:?}");
        }
        for v in NORM_ADJUST_8X8 {
            for (mixed, a, b) in [(3, 0, 1), (4, 0, 2), (5, 1, 2)] {
                assert!((f64::from(v[mixed]) - mean(v[a], v[b])).abs() < 0.9, "8x8 {v:?}");
            }
        }
        for m in 0..6 {
            let growth = 2f64.powf(m as f64 / 6.0);
            let close = |v: i16, first: i16| (f64::from(v) / f64::from(first) / growth - 1.0).abs();
            assert!((0..3).all(|c| close(NORM_ADJUST_4X4[m][c], NORM_ADJUST_4X4[0][c]) < 0.06));
            assert!((0..6).all(|c| close(NORM_ADJUST_8X8[m][c], NORM_ADJUST_8X8[0][c]) < 0.06));
        }
    }

    /// The default lists weigh horizontal and vertical detail alike, and finer
    /// detail never less than coarser.
    #[test]
    fn the_default_scaling_lists_are_symmetric_and_never_fall() {
        fn check(block: &[u8], n: usize) {
            for i in 0..n {
                for j in 0..n {
                    let here = block[i * n + j];
                    assert_eq!(here, block[j * n + i], "({i}, {j})");
                    assert!(j == 0 || block[i * n + j - 1] <= here, "({i}, {j})");
                }
            }
        }
        check(&DEFAULT_SCALING_LIST_4X4_INTRA, 4);
        check(&DEFAULT_SCALING_LIST_4X4_INTER, 4);
        check(&DEFAULT_SCALING_LIST_8X8_INTRA, 8);
        check(&DEFAULT_SCALING_LIST_8X8_INTER, 8);
    }

    /// Every 8x8 raster position must land in exactly one of the six classes,
    /// and all six must be reachable. A misordered match arm in
    /// `pos_class_8x8` silently shadows a class, which this catches.
    #[test]
    fn pos_class_8x8_covers_all_six_classes() {
        let mut seen = [0u32; 6];
        for pos in 0..64 {
            seen[pos_class_8x8(pos)] += 1;
        }
        assert!(
            seen.iter().all(|&n| n > 0),
            "unreachable position class: {seen:?}"
        );
        assert_eq!(seen.iter().sum::<u32>(), 64);
        // Class 0 is the (i%4==0, j%4==0) lattice: 2x2 of them per 8x8.
        assert_eq!(seen[0], 4);
    }

    #[test]
    fn dequant_8x8_doubles_every_six_qp() {
        for qp in 36..=45u8 {
            let mut low = [0i16; 64];
            low[9] = 3;
            dequant_8x8(&mut low, qp, &FLAT_WEIGHT_SCALE_8X8);

            let mut high = [0i16; 64];
            high[9] = 3;
            dequant_8x8(&mut high, qp + 6, &FLAT_WEIGHT_SCALE_8X8);

            assert_eq!(high[9], low[9] * 2, "qp {qp} to {}", qp + 6);
        }
    }

    #[test]
    fn dequant_8x8_step_grows_with_qp() {
        let mut previous = 0;
        for qp in 0..=51u8 {
            let mut block = [0i16; 64];
            block[0] = 1;
            dequant_8x8(&mut block, qp, &FLAT_WEIGHT_SCALE_8X8);
            assert!(
                block[0] >= previous,
                "qp {qp} gave {} after {previous}",
                block[0]
            );
            previous = block[0];
        }
    }

    #[test]
    fn add_residual_clips_both_ends() {
        let mut plane = vec![250u8; 32];
        let mut block = [20i16; 16];
        block[0] = -300;
        add_residual_4x4(&mut plane, 0, 8, &block);

        assert_eq!(plane[0], 0, "large negative residual must clamp to 0");
        assert_eq!(plane[1], 255, "250 + 20 must clamp to 255");
        // Outside the 4x4 window, untouched.
        assert_eq!(plane[4], 250);
    }
}
