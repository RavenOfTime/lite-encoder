//! How far blocks are apart, for the sizes that VP9 has: squared differences
//! and Hadamard-transformed ones, see [`crate::codec::encode_common::cost`]. Blocks are 4 to 64
//! samples wide and high.

use crate::codec::encode_common::cost::{satd, Block};
use crate::avx2::{self, Kernel};
use crate::codec::encode_common::plane::Plane;

/// Sum of absolute differences, or something above `most` once that is certain.
pub(super) fn difference_up_to(a: Block, b: Block, width: usize, height: usize, most: u32) -> u32 {
    match width {
        4 => avx2::run(Absolute::<4> { a, b, height, most }),
        8 => avx2::run(Absolute::<8> { a, b, height, most }),
        16 => avx2::run(Absolute::<16> { a, b, height, most }),
        32 => avx2::run(Absolute::<32> { a, b, height, most }),
        _ => avx2::run(Absolute::<64> { a, b, height, most }),
    }
}

struct Absolute<'a, const W: usize> {
    a: Block<'a>,
    b: Block<'a>,
    height: usize,
    most: u32,
}

impl<const W: usize> Kernel for Absolute<'_, W> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        // Sixteen rows at a time, then a look at the sum so far.
        for top in (0..self.height).step_by(16) {
            for y in top..self.height.min(top + 16) {
                let (a, b) = (self.a.row::<W>(y), self.b.row::<W>(y));
                let mut row = 0;
                for x in 0..W {
                    // Written like this the compiler finds the instruction for it.
                    row += (i32::from(a[x]) - i32::from(b[x])).unsigned_abs();
                }
                sum += row;
            }
            if sum > self.most {
                break;
            }
        }
        sum
    }
}

/// The mean of two blocks, in lines of 64 samples.
pub(super) fn mean(a: Block, b: Block, width: usize, height: usize, out: &mut [u8; 4096]) {
    match width {
        4 => avx2::run(Mean::<4> { a, b, height, out }),
        8 => avx2::run(Mean::<8> { a, b, height, out }),
        16 => avx2::run(Mean::<16> { a, b, height, out }),
        32 => avx2::run(Mean::<32> { a, b, height, out }),
        _ => avx2::run(Mean::<64> { a, b, height, out }),
    }
}

struct Mean<'a, const W: usize> {
    a: Block<'a>,
    b: Block<'a>,
    height: usize,
    out: &'a mut [u8; 4096],
}

impl<const W: usize> Kernel for Mean<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (y, out) in self.out.as_chunks_mut::<64>().0.iter_mut().take(self.height).enumerate() {
            let (a, b) = (self.a.row::<W>(y), self.b.row::<W>(y));
            if W < 16 {
                // Four samples in one number: what both have, and half of what
                // only one of them has, rounded up.
                let fours = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0);
                for (out, (&a, &b)) in out.as_chunks_mut::<4>().0.iter_mut().zip(fours) {
                    let (a, b) = (u32::from_ne_bytes(a), u32::from_ne_bytes(b));
                    *out = ((a | b) - ((a ^ b) >> 1 & 0x7f7f_7f7f)).to_ne_bytes();
                }
            } else {
                // From copies, or the compiler takes the samples one by one.
                let parts = a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0);
                for (out, (&a, &b)) in out.as_chunks_mut::<16>().0.iter_mut().zip(parts) {
                    let mut mean = [0; 16];
                    for x in 0..16 {
                        mean[x] = ((u16::from(a[x]) + u16::from(b[x]) + 1) >> 1) as u8;
                    }
                    *out = mean;
                }
            }
        }
    }
}

/// The squared differences between lines of samples and these rows of a plane.
pub(super) fn squares_of_rows(samples: &[u8], stride: usize, plane: &Plane, rows: std::ops::Range<usize>) -> u64 {
    rows.zip(samples.chunks(stride)).map(|(y, line)| avx2::run(Line { a: line, b: plane.row(y) })).sum()
}

struct Line<'a> {
    a: &'a [u8],
    b: &'a [u8],
}

impl Kernel for Line<'_> {
    type Output = u64;

    #[inline(always)]
    fn run(self) -> u64 {
        let mut sum = 0;
        // Few enough at a time that the squares fit 32 bits.
        for (a, b) in self.a[..self.b.len()].chunks(4096).zip(self.b.chunks(4096)) {
            let mut part = 0;
            for (&a, &b) in a.iter().zip(b) {
                let difference = i16::from(a) - i16::from(b);
                part += i32::from(difference) * i32::from(difference);
            }
            sum += part as u64;
        }
        sum
    }
}

/// `source` less `prediction`, for a square block, row by row.
pub(super) fn residual(source: Block, prediction: Block, size: usize, out: &mut [i16; 1024]) {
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

/// The sum of the squares of a square block, and the largest sum of 8x8 values in
/// it, whatever its sign. `size` is 8 to 32.
pub(super) fn squares_and_sums(values: &[i16; 1024], size: usize) -> (u32, u32) {
    match size {
        8 => avx2::run(SquaresAndSums::<8>(values)),
        16 => avx2::run(SquaresAndSums::<16>(values)),
        _ => avx2::run(SquaresAndSums::<32>(values)),
    }
}

struct SquaresAndSums<'a, const N: usize>(&'a [i16; 1024]);

impl<const N: usize> Kernel for SquaresAndSums<'_, N> {
    type Output = (u32, u32);

    #[inline(always)]
    fn run(self) -> (u32, u32) {
        let (mut squares, mut largest) = (0, 0);
        for eight in self.0[..N * N].as_chunks::<N>().0.as_chunks::<8>().0 {
            let mut sums = [0i16; N];
            for row in eight {
                let mut line = 0;
                for x in 0..N {
                    line += i32::from(row[x]) * i32::from(row[x]);
                    // Eight times 255 at most.
                    sums[x] += row[x];
                }
                squares += line as u32;
            }
            for sums in sums.as_chunks::<8>().0 {
                let sum: i32 = sums.iter().map(|&sum| i32::from(sum)).sum();
                largest = largest.max(sum.unsigned_abs());
            }
        }
        (squares, largest)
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

/// About the same for large blocks, from half of their samples: every other
/// piece of 16x8, like the fields of one colour on a chessboard.
pub(super) fn hadamard_of_half(a: Block, b: Block, width: usize, height: usize) -> u32 {
    if width < 32 || height < 32 {
        return hadamard(a, b, width, height);
    }
    2 * avx2::run(Chessboard { a, b, width, height })
}

struct Chessboard<'a> {
    a: Block<'a>,
    b: Block<'a>,
    width: usize,
    height: usize,
}

impl Kernel for Chessboard<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        for y in (0..self.height).step_by(8) {
            for x in ((y & 8) * 2..self.width).step_by(32) {
                sum += Hadamard { a: self.a.at(x, y), b: self.b.at(x, y), width: 16, height: 8 }.run();
            }
        }
        sum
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
                #[allow(clippy::needless_range_loop)] // Of all rows at once.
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
    fn differences_and_their_squares_add_up() {
        let samples = [samples(3), samples(4)];
        let [a, b] = samples.each_ref().map(|samples| Block::new(samples, 80));
        let off = |x: usize, y: usize| i64::from(samples[0][y * 80 + x]) - i64::from(samples[1][y * 80 + x]);
        for size in [4, 8, 16, 32] {
            let mut out = [0; 1024];
            residual(a, b, size, &mut out);
            assert!((0..size * size).all(|i| i64::from(out[i]) == off(i % size, i / size)));
        }
        let mut plane = Plane::new(64, 48, 0);
        plane.samples.copy_from_slice(&samples[1][..64 * 48]);
        let line = |y: usize| (0..64).map(move |x| (y * 80 + x, y * 64 + x));
        let sum: u64 = (5..9).flat_map(line).map(|(a, b)| u64::from(samples[0][a].abs_diff(samples[1][b])).pow(2)).sum();
        assert_eq!(squares_of_rows(&samples[0][5 * 80..], 80, &plane, 5..9), sum);
        for (width, height) in [(4, 8), (8, 4), (16, 32), (32, 16), (64, 64)] {
            let sum: i64 = (0..width * height).map(|i| off(i % width, i / width).abs()).sum();
            assert_eq!(i64::from(difference_up_to(a, b, width, height, u32::MAX)), sum);
        }
    }
}
