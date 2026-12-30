//! How far blocks are apart, for the sizes that H.265 has: squared differences
//! and Hadamard-transformed ones, see [`super::cost`]. Blocks are 4 to 64
//! samples wide and high.

use super::cost::{satd, Block};
use crate::avx2::{self, Kernel};

/// Sum of squared differences.
pub(super) fn squares(a: Block, b: Block, width: usize, height: usize) -> u32 {
    match width {
        4 => avx2::run(Squares::<4> { a, b, height }),
        8 => avx2::run(Squares::<8> { a, b, height }),
        16 => avx2::run(Squares::<16> { a, b, height }),
        32 => avx2::run(Squares::<32> { a, b, height }),
        _ => avx2::run(Squares::<64> { a, b, height }),
    }
}

struct Squares<'a, const W: usize> {
    a: Block<'a>,
    b: Block<'a>,
    height: usize,
}

impl<const W: usize> Kernel for Squares<'_, W> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        for y in 0..self.height {
            let (a, b) = (self.a.row::<W>(y), self.b.row::<W>(y));
            for x in 0..W {
                let difference = i16::from(a[x]) - i16::from(b[x]);
                sum += i32::from(difference) * i32::from(difference);
            }
        }
        sum as u32
    }
}

/// `source` less `prediction`, for a square block, row by row.
pub(super) fn residual(source: Block, prediction: Block, size: usize, out: &mut [i16]) {
    match size {
        4 => avx2::run(Difference::<4> { source, prediction, out }),
        8 => avx2::run(Difference::<8> { source, prediction, out }),
        16 => avx2::run(Difference::<16> { source, prediction, out }),
        _ => avx2::run(Difference::<32> { source, prediction, out }),
    }
}

struct Difference<'a, const N: usize> {
    source: Block<'a>,
    prediction: Block<'a>,
    out: &'a mut [i16],
}

impl<const N: usize> Kernel for Difference<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (y, out) in self.out.as_chunks_mut::<N>().0.iter_mut().take(N).enumerate() {
            let (source, prediction) = (self.source.row::<N>(y), self.prediction.row::<N>(y));
            for x in 0..N {
                out[x] = i16::from(source[x]) - i16::from(prediction[x]);
            }
        }
    }
}

/// Sum of the absolute values after a Hadamard transform of 8x8 differences, a
/// quarter of it; or of 4x4 differences, and half of it, where a side of the
/// block is no multiple of 8.
pub(super) fn hadamard(a: Block, b: Block, width: usize, height: usize) -> u32 {
    if width.is_multiple_of(16) && height.is_multiple_of(8) {
        return avx2::run(Hadamard { a, b, width, height });
    }
    if width.is_multiple_of(8) && height.is_multiple_of(8) {
        let mut sum = 0;
        for x in (0..width).step_by(8) {
            for y in (0..height).step_by(16) {
                let pair = |block: Block| {
                    let mut rows = [[0; 16]; 8];
                    for (r, row) in rows.iter_mut().enumerate() {
                        row[..8].copy_from_slice(block.at(x, y).row::<8>(r));
                        if y + 8 < height {
                            row[8..].copy_from_slice(block.at(x, y + 8).row::<8>(r));
                        }
                    }
                    rows
                };
                let (a, b) = (pair(a), pair(b));
                let [a, b] = [&a, &b].map(|rows| Block::new(rows.as_flattened(), 16));
                sum += avx2::run(Hadamard { a, b, width: 16, height: 8 });
            }
        }
        return sum;
    }
    match width {
        4 => satd::<4>(a, b, height),
        8 => satd::<8>(a, b, height),
        12 => satd::<4>(a, b, height) + satd::<8>(a.at(4, 0), b.at(4, 0), height),
        _ => (0..width).step_by(16).map(|x| satd::<16>(a.at(x, 0), b.at(x, 0), height)).sum(),
    }
}

struct Hadamard<'a> {
    a: Block<'a>,
    b: Block<'a>,
    width: usize,
    height: usize,
}

/// The differences of four samples, and the first butterfly between columns:
/// sums of neighbours, and differences of neighbours. Each result is two
/// numbers `low + (high << 16)`, both with a sign, for columns 0 and 1 and for
/// columns 2 and 3. Sums and differences of such pairs are pairs again.
#[inline(always)]
fn in_pairs(a: &[u8; 16], b: &[u8; 16], at: usize) -> (i32, i32) {
    let four = |row: &[u8; 16]| u32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
    let pair = |samples: u32, shift: u32| (samples >> shift & 0x00ff_00ff) as i32;
    let (a, b) = (four(a), four(b));
    let even = pair(a, 0) - pair(b, 0);
    let odd = pair(a, 8) - pair(b, 8);
    (even + odd, even - odd)
}

/// The larger size of the two numbers in a pair: half of what the last
/// butterfly between them adds up to.
#[inline(always)]
fn larger(pair: i32) -> i32 {
    let (low, high) = (pair << 16 >> 16, (pair + 0x8000) >> 16);
    low.abs().max(high.abs())
}

impl Kernel for Hadamard<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        for y in (0..self.height).step_by(8) {
            for x in (0..self.width).step_by(16) {
                let (a, b) = (self.a.at(x, y), self.b.at(x, y));
                // For each row the pairs of two blocks side by side, after the
                // butterfly between the halves of each.
                let mut rows = [[0i32; 8]; 8];
                for (r, row) in rows.iter_mut().enumerate() {
                    let (a, b) = (a.row::<16>(r), b.row::<16>(r));
                    for i in 0..2 {
                        let (left0, left1) = in_pairs(a, b, 8 * i);
                        let (right0, right1) = in_pairs(a, b, 8 * i + 4);
                        row[i] = left0 + right0;
                        row[2 + i] = left0 - right0;
                        row[4 + i] = left1 + right1;
                        row[6 + i] = left1 - right1;
                    }
                }
                let mut part = 0;
                #[allow(clippy::needless_range_loop)]
                for lane in 0..8 {
                    let d = |r: usize| rows[r][lane];
                    let (a0, a1, a2, a3) = (d(0) + d(4), d(1) + d(5), d(2) + d(6), d(3) + d(7));
                    let (b0, b1, b2, b3) = (d(0) - d(4), d(1) - d(5), d(2) - d(6), d(3) - d(7));
                    let four = |a: i32, b: i32, c: i32, d: i32| {
                        let (s0, s1, s2, s3) = (a + b, a - b, c + d, c - d);
                        larger(s0 + s2) + larger(s0 - s2) + larger(s1 + s3) + larger(s1 - s3)
                    };
                    part += four(a0, a1, a2, a3) + four(b0, b1, b2, b3);
                }
                sum += part;
            }
        }
        // The larger ones are half the sum, and a quarter of that is wanted.
        (sum as u32).div_ceil(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(seed: u32) -> Vec<u8> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        (0..80 * 64).map(|_| next()).collect()
    }

    /// The transform of one 8x8 block by its definition: an entry of the matrix
    /// is negative where row and column number share an odd number of bits.
    fn plain(a: Block, b: Block) -> u32 {
        let sign = |a: usize, b: usize| 1 - 2 * ((a & b).count_ones() % 2) as i32;
        let mut sum = 0;
        for i in 0..64 {
            let term = |j: usize| {
                let (x, y) = (j % 8, j / 8);
                let difference = i32::from(a.row::<8>(y)[x]) - i32::from(b.row::<8>(y)[x]);
                sign(i % 8, x) * sign(i / 8, y) * difference
            };
            sum += (0..64).map(term).sum::<i32>().unsigned_abs();
        }
        sum
    }

    #[test]
    fn transformed_differences_match_their_definition() {
        let (a, b) = (samples(1), samples(2));
        let (a, b) = (Block::new(&a, 80), Block::new(&b, 80));
        for (width, height) in [(8, 8), (8, 16), (8, 24), (16, 8), (16, 16), (24, 32), (64, 64), (32, 24)] {
            let mut sum = 0;
            for i in 0..width * height / 64 {
                let (x, y) = (i * 8 % width, i * 8 / width * 8);
                sum += plain(a.at(x, y), b.at(x, y));
            }
            // Blocks that are done one or two at a time are rounded for
            // themselves.
            let found = hadamard(a, b, width, height);
            assert!(found.abs_diff(sum / 4) <= (width * height / 64) as u32, "{width}x{height}: {found}, {}", sum / 4);
        }
    }

    #[test]
    fn squares_add_up() {
        let (a, b) = (samples(3), samples(4));
        let (a, b) = (Block::new(&a, 80), Block::new(&b, 80));
        for size in [4, 8, 16, 32, 64] {
            let at = |block: Block, i: usize| i64::from(block.samples[i / size * 80 + i % size]);
            let sum: i64 = (0..size * size).map(|i| (at(a, i) - at(b, i)).pow(2)).sum();
            assert_eq!(i64::from(squares(a, b, size, size)), sum);
            if size < 64 {
                let mut out = vec![0; size * size];
                residual(a, b, size, &mut out);
                assert_eq!(out.iter().map(|&d| i64::from(d).pow(2)).sum::<i64>(), sum);
            }
        }
    }
}
