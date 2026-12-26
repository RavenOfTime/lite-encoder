//! The 8x8 discrete cosine transform and its inverse (clause A.3.3), in
//! `f32`.
//!
//! Both are the scaled transform of Arai, Agui and Nakajima ("A fast DCT-SQ
//! scheme for images", 1988): five multiplications for eight samples, once
//! each coefficient has been multiplied by a factor of its own, which goes
//! into the quantiser. The results differ from those in double precision by
//! about a thousandth of a sample value.

use std::f32::consts::SQRT_2;
use std::f64::consts::{PI, SQRT_2 as WIDE_SQRT_2};

use super::tables::ZIGZAG;

/// Rows or columns next to each other, on which the same steps are done.
type Lanes = [[f32; 8]; 8];

/// The coefficients of a block: the one for `v` half waves down and `u` across
/// is at `[u][v]`. Going by columns saves turning the block once.
pub(super) type Block = Lanes;

// 2 cos(pi / 8), and twice the difference and the sum of cos(pi / 8) and
// cos(3 pi / 8).
const TWICE_COS_1: f32 = 1.847_759_1;
const COS_1_LESS_COS_3: f32 = 1.082_392_2;
const COS_1_PLUS_COS_3: f32 = 2.613_126;

/// Adding this to a number from 0 to 255 leaves the nearest whole number in
/// the low bits.
const ROUNDER: f32 = 12_582_912.0;

/// What the first coefficient has more than it should, to undo the level shift
/// of clause A.3.1.
pub(super) const LEVEL_SHIFT: f32 = 128.0;

/// Where in a block the coefficient of each step of the zig-zag order goes, as
/// `8 * u + v`.
pub(super) const PLACES: [u8; 64] = {
    let mut places = [0; 64];
    let mut i = 0;
    while i < 64 {
        places[i] = ZIGZAG[i] % 8 * 8 + ZIGZAG[i] / 8;
        i += 1;
    }
    places
};

/// The factor of a coefficient in one direction: 1 for the first, and
/// sqrt(2) cos(k pi / 16) for the others.
fn factor(k: usize) -> f64 {
    if k == 0 {
        1.0
    } else {
        WIDE_SQRT_2 * (k as f64 * PI / 16.0).cos()
    }
}

/// What to multiply each quantised coefficient by before [`inverse`], for
/// quantisers in zig-zag order.
pub(super) fn inverse_factors(quantisers: &[u16; 64]) -> [f32; 64] {
    std::array::from_fn(|i| {
        let (row, column) = (usize::from(ZIGZAG[i] / 8), usize::from(ZIGZAG[i] % 8));
        (f64::from(quantisers[i]) * factor(row) * factor(column) / 8.0) as f32
    })
}

/// What to multiply each result of [`forward`] by to get the coefficient of
/// clause A.3.3, in the order of a block.
pub(super) fn forward_factors() -> [f32; 64] {
    std::array::from_fn(|i| (1.0 / (8.0 * factor(i / 8) * factor(i % 8))) as f32)
}

/// Turn four rows into columns, of four samples each from column `x` on.
#[inline(always)]
fn turned_quarter<const N: usize>(rows: &[[f32; N]], x: usize) -> [[f32; 4]; 4] {
    let row = |i: usize| -> [f32; 4] { std::array::from_fn(|j| rows[i][x + j]) };
    let (a, b, c, d) = (row(0), row(1), row(2), row(3));
    let low = |a: [f32; 4], b: [f32; 4]| [a[0], b[0], a[1], b[1]];
    let high = |a: [f32; 4], b: [f32; 4]| [a[2], b[2], a[3], b[3]];
    let (ac, bd) = (low(a, c), low(b, d));
    let (first, second) = (low(ac, bd), high(ac, bd));
    let (ac, bd) = (high(a, c), high(b, d));
    [first, second, low(ac, bd), high(ac, bd)]
}

/// Turn rows into columns.
#[inline(always)]
fn turned(lanes: &Lanes) -> Lanes {
    let mut out = [[0.0; 8]; 8];
    for (y, x) in [(0, 0), (0, 4), (4, 0), (4, 4)] {
        let quarter = turned_quarter(&lanes[y..y + 4], x);
        for (out, row) in out[x..x + 4].iter_mut().zip(&quarter) {
            out[y..y + 4].copy_from_slice(row);
        }
    }
    out
}

/// The inverse transform of eight lanes of eight.
#[inline(always)]
fn inverse_lanes(from: &Lanes) -> Lanes {
    let mut out = [[0.0; 8]; 8];
    for i in 0..8 {
        let at = |k: usize| from[k][i];
        // Coefficients 0, 2, 4 and 6 give the half that is the same from both
        // ends.
        let (sum, difference) = (at(0) + at(4), at(0) - at(4));
        let outer = at(2) + at(6);
        let inner = (at(2) - at(6)) * SQRT_2 - outer;
        let even = [sum + outer, difference + inner, difference - inner, sum - outer];
        // The others give the half that changes its sign.
        let (a, b) = (at(5) + at(3), at(5) - at(3));
        let (c, d) = (at(1) + at(7), at(1) - at(7));
        let shared = (b + d) * TWICE_COS_1;
        let odd_0 = c + a;
        let odd_1 = shared - b * COS_1_PLUS_COS_3 - odd_0;
        let odd_2 = (c - a) * SQRT_2 - odd_1;
        let odd_3 = shared - d * COS_1_LESS_COS_3 - odd_2;
        let odd = [odd_0, odd_1, odd_2, odd_3];
        for k in 0..4 {
            out[k][i] = even[k] + odd[k];
            out[7 - k][i] = even[k] - odd[k];
        }
    }
    out
}

/// The same for `N` lanes in which the last four coefficients are 0.
#[inline(always)]
fn inverse_short_lanes<const N: usize>(from: &[[f32; N]; 4]) -> [[f32; N]; 8] {
    let mut out = [[0.0; N]; 8];
    for i in 0..N {
        let at = |k: usize| from[k][i];
        let inner = at(2) * (SQRT_2 - 1.0);
        let even = [at(0) + at(2), at(0) + inner, at(0) - inner, at(0) - at(2)];
        let shared = (at(1) - at(3)) * TWICE_COS_1;
        let odd_0 = at(1) + at(3);
        let odd_1 = shared + at(3) * COS_1_PLUS_COS_3 - odd_0;
        let odd_2 = (at(1) - at(3)) * SQRT_2 - odd_1;
        let odd_3 = shared - at(1) * COS_1_LESS_COS_3 - odd_2;
        let odd = [odd_0, odd_1, odd_2, odd_3];
        for k in 0..4 {
            out[k][i] = even[k] + odd[k];
            out[7 - k][i] = even[k] - odd[k];
        }
    }
    out
}

/// The nearest whole number to a value, which has 16 bits at most unless a
/// file is damaged.
#[inline(always)]
fn rounded(value: f32) -> i16 {
    (value + ROUNDER).to_bits() as i16
}

#[inline(always)]
fn samples(lanes: &Lanes) -> [[u8; 8]; 8] {
    // In two steps, for each of which there is an instruction.
    let mut whole = [0i16; 64];
    for (whole, &value) in whole.iter_mut().zip(lanes.as_flattened()) {
        *whole = rounded(value);
    }
    let mut out = [[0; 8]; 8];
    for (out, &value) in out.as_flattened_mut().iter_mut().zip(&whole) {
        *out = value.clamp(0, 255) as u8;
    }
    out
}

/// The rows of samples of a block whose coefficients have been multiplied by
/// [`inverse_factors`], and the first one raised by [`LEVEL_SHIFT`].
pub(super) fn inverse(block: &Block) -> [[u8; 8]; 8] {
    samples(&inverse_lanes(&turned(&inverse_lanes(block))))
}

/// [`inverse`] for a block in which only `[u][v]` below 4 are not 0.
pub(super) fn inverse_small(block: &Block) -> [[u8; 8]; 8] {
    let corner: [[f32; 4]; 4] = std::array::from_fn(|u| std::array::from_fn(|v| block[u][v]));
    let lanes = inverse_short_lanes(&corner);
    let (left, right) = (turned_quarter(&lanes[..4], 0), turned_quarter(&lanes[4..], 0));
    let mut rows = [[0.0; 8]; 4];
    for (row, (left, right)) in rows.iter_mut().zip(left.iter().zip(&right)) {
        row[..4].copy_from_slice(left);
        row[4..].copy_from_slice(right);
    }
    samples(&inverse_short_lanes(&rows))
}

/// [`inverse`] for a block with nothing but its first coefficient.
#[inline]
pub(super) fn inverse_flat(first: f32) -> [[u8; 8]; 8] {
    [[rounded(first).clamp(0, 255) as u8; 8]; 8]
}

/// The transform of eight lanes of eight.
#[inline(always)]
fn forward_lanes(from: &Lanes) -> Lanes {
    let mut out = [[0.0; 8]; 8];
    for i in 0..8 {
        let sum = |k: usize| from[k][i] + from[7 - k][i];
        let difference = |k: usize| from[k][i] - from[7 - k][i];
        let (outer, inner) = (sum(0) + sum(3), sum(1) + sum(2));
        out[0][i] = outer + inner;
        out[4][i] = outer - inner;
        let across = sum(0) - sum(3);
        let turned = (sum(1) - sum(2) + across) / SQRT_2;
        out[2][i] = across + turned;
        out[6][i] = across - turned;
        let a = difference(2) + difference(3);
        let b = difference(1) + difference(2);
        let c = difference(0) + difference(1);
        // cos(3 pi / 8), and it with cos(pi / 8) taken away and added.
        let shared = (a - c) * 0.382_683_43;
        let low = a * 0.541_196_1 + shared;
        let high = c * 1.306_563 + shared;
        let middle = b / SQRT_2;
        let (near, far) = (difference(0) + middle, difference(0) - middle);
        out[1][i] = near + high;
        out[7][i] = near - high;
        out[5][i] = far + low;
        out[3][i] = far - low;
    }
    out
}

/// The coefficients of a block of samples, less 128 each, not yet multiplied
/// by [`forward_factors`].
pub(super) fn forward(rows: &Lanes) -> Block {
    forward_lanes(&turned(&forward_lanes(rows)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sums of clause A.3.3 in double precision.
    fn cosine(x: usize, u: usize) -> f64 {
        let first = if u == 0 { 0.5f64.sqrt() } else { 1.0 };
        first * ((2 * x + 1) as f64 * u as f64 * PI / 16.0).cos()
    }

    fn noise(state: &mut u32) -> i32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*state >> 16) as i32
    }

    #[test]
    fn the_inverse_transform_is_exact() {
        let mut state = 1;
        let mut largest = 0f64;
        for round in 0..2000 {
            // From one coefficient to all of them, and from small to large.
            let count = [1, 2, 10, 64][round % 4];
            let mut quantisers = [0; 64];
            let mut levels = [0i32; 64];
            for i in 0..count {
                quantisers[i] = (noise(&mut state) % 40 + 1) as u16;
                levels[i] = noise(&mut state) % 21 - 10;
            }
            let factors = inverse_factors(&quantisers);
            let mut block = [[0.0; 8]; 8];
            for i in 0..64 {
                block.as_flattened_mut()[usize::from(PLACES[i])] = levels[i] as f32 * factors[i];
            }
            block[0][0] += LEVEL_SHIFT;
            let got = inverse(&block);
            for (y, row) in got.iter().enumerate() {
                for (x, &sample) in row.iter().enumerate() {
                    let terms = (0..64).map(|i| {
                        let (v, u) = (usize::from(ZIGZAG[i] / 8), usize::from(ZIGZAG[i] % 8));
                        let coefficient = f64::from(levels[i] * i32::from(quantisers[i]));
                        coefficient * cosine(x, u) * cosine(y, v) / 4.0
                    });
                    let exact = (terms.sum::<f64>() + 128.0).clamp(0.0, 255.0);
                    largest = largest.max((exact - f64::from(sample)).abs());
                }
            }
            if count == 1 {
                assert_eq!(got, inverse_flat(block[0][0]));
            }
            if count <= 10 {
                let small = inverse_small(&block);
                let pairs = got.as_flattened().iter().zip(small.as_flattened());
                assert!(pairs.clone().all(|(a, b)| a.abs_diff(*b) <= 1));
                assert!(pairs.filter(|(a, b)| a != b).count() < 2);
            }
        }
        // Half a step comes from the rounding.
        assert!(largest < 0.501, "{largest}");
    }

    #[test]
    fn the_transform_is_exact() {
        let mut state = 9;
        for _ in 0..200 {
            let rows: Lanes = std::array::from_fn(|_| {
                std::array::from_fn(|_| (noise(&mut state) % 256 - 128) as f32)
            });
            let factors = forward_factors();
            for (i, value) in forward(&rows).as_flattened().iter().enumerate() {
                let (u, v) = (i / 8, i % 8);
                let terms = rows.iter().enumerate().flat_map(|(y, row)| {
                    let row = row.iter().enumerate();
                    row.map(move |(x, &s)| f64::from(s) * cosine(x, u) * cosine(y, v) / 4.0)
                });
                let exact: f64 = terms.sum();
                assert!((f64::from(value * factors[i]) - exact).abs() < 1e-3);
            }
        }
    }
}
