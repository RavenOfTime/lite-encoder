//! How far two blocks of samples are apart: sums of absolute differences
//! (SAD), of absolute Hadamard-transformed differences (SATD) and of squared
//! differences (SSD).
//!
//! SAD is the cheapest. SATD follows the size of the coded residual much
//! better, because the transform concentrates it the way the real one does.
//! SSD is what PSNR measures, and what the final choices minimise.
//!
//! All of them run over rows of known width, so that the compiler can use
//! vector instructions.

use super::transform8::{transposed, Square};

/// A block of samples inside a larger area: it starts at the first sample,
/// and each row is `stride` after the one before.
#[derive(Clone, Copy)]
pub(super) struct Block<'a> {
    pub(super) samples: &'a [u8],
    pub(super) stride: usize,
}

impl<'a> Block<'a> {
    #[inline(always)]
    pub(super) fn new(samples: &'a [u8], stride: usize) -> Self {
        Block { samples, stride }
    }

    /// The first `W` samples of row `y`.
    #[inline(always)]
    pub(super) fn row<const W: usize>(&self, y: usize) -> &'a [u8; W] {
        self.samples[y * self.stride..].first_chunk().expect("the block lies inside its plane")
    }

    /// The same area from column `x` and row `y` on.
    #[inline(always)]
    pub(super) fn at(&self, x: usize, y: usize) -> Block<'a> {
        Block { samples: &self.samples[y * self.stride + x..], stride: self.stride }
    }
}

/// Sum of absolute differences of `W` by `height` samples.
#[inline]
pub(super) fn sad<const W: usize>(a: Block<'_>, b: Block<'_>, height: usize) -> u32 {
    let mut sum = 0;
    for y in 0..height {
        let (a, b) = (a.row::<W>(y), b.row::<W>(y));
        let mut row = 0;
        for x in 0..W {
            row += (i32::from(a[x]) - i32::from(b[x])).unsigned_abs();
        }
        sum += row;
    }
    sum
}

/// Sum of squared differences.
#[inline]
pub(super) fn ssd<const N: usize>(a: &[u8; N], b: &[u8; N]) -> u32 {
    let mut sum = 0;
    for (a, b) in a.as_chunks::<64>().0.iter().zip(b.as_chunks::<64>().0) {
        // A square fits 16 bits without its sign.
        let mut squares = [0u16; 64];
        for i in 0..64 {
            let d = i16::from(a[i]) - i16::from(b[i]);
            squares[i] = d.wrapping_mul(d) as u16;
        }
        sum += squares.iter().map(|&square| u32::from(square)).sum::<u32>();
    }
    sum
}

/// SAD of a whole macroblock, by its four 8x8 quarters in raster order.
#[inline]
pub(super) fn sad_quarters(a: Block<'_>, b: Block<'_>) -> [u32; 4] {
    let mut sums = [0; 4];
    for half in 0..2 {
        let (mut left, mut right) = (0, 0);
        for y in half * 8..half * 8 + 8 {
            let (a, b) = (a.row::<16>(y), b.row::<16>(y));
            let part = |columns: std::ops::Range<usize>| -> u32 {
                columns.map(|x| (i32::from(a[x]) - i32::from(b[x])).unsigned_abs()).sum()
            };
            left += part(0..8);
            right += part(8..16);
        }
        sums[half * 2] = left;
        sums[half * 2 + 1] = right;
    }
    sums
}

/// Sum of absolute values after a 4x4 Hadamard transform of the differences,
/// halved, over `W` by `height` samples. Both are multiples of 4, and `W` is
/// at most 16.
#[inline]
pub(super) fn satd<const W: usize>(a: Block<'_>, b: Block<'_>, height: usize) -> u32 {
    let mut sum = 0;
    if W == 8 && height.is_multiple_of(8) {
        // Rows 0 to 3 next to rows 4 to 7 fill the same registers as a block
        // of twice the width.
        for y in (0..height).step_by(8) {
            sum += satd_square(a.at(0, y), b.at(0, y));
        }
        return sum;
    }
    for y in (0..height).step_by(4) {
        let mut d = [[0i16; W]; 4];
        for (r, row) in d.iter_mut().enumerate() {
            *row = first_step(a.row(y + r), b.row(y + r));
        }
        sum += remaining_steps(&d);
    }
    sum
}

/// SATD of a whole macroblock, by its four 8x8 quarters in raster order.
#[inline]
pub(super) fn satd_quarters(a: Block<'_>, b: Block<'_>) -> [u32; 4] {
    [(0, 0), (8, 0), (0, 8), (8, 8)].map(|(x, y)| satd_square(a.at(x, y), b.at(x, y)))
}

/// SATD of 8x8 samples.
///
/// Never inlined, like the other small loops of this kind: on its own the
/// compiler reliably makes vector instructions of it, and inside larger
/// functions it often does not.
#[inline(never)]
fn satd_square(a: Block<'_>, b: Block<'_>) -> u32 {
    let mut rows = [[[0u8; 16]; 4]; 2];
    for (block, rows) in [a, b].into_iter().zip(&mut rows) {
        for (r, row) in rows.iter_mut().enumerate() {
            row[..8].copy_from_slice(block.row::<8>(r));
            row[8..].copy_from_slice(block.row::<8>(r + 4));
        }
    }
    let mut d = [[0i16; 16]; 4];
    for (r, d) in d.iter_mut().enumerate() {
        *d = first_step(&rows[0][r], &rows[1][r]);
    }
    remaining_steps(&d)
}

/// Differences of one row, and the first butterfly between columns: sums of
/// neighbours in the first half of the result, differences in the second.
#[inline(always)]
fn first_step<const W: usize>(a: &[u8; W], b: &[u8; W]) -> [i16; W] {
    // Two samples read as one 16-bit number are taken apart again with a
    // mask and a shift, which needs no shuffling of vector lanes.
    let pair = |row: &[u8; W], i: usize| u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
    let mut out = [0; W];
    for i in 0..W / 2 {
        let (a, b) = (pair(a, i), pair(b, i));
        let even = (a & 0xff) as i16 - (b & 0xff) as i16;
        let odd = (a >> 8) as i16 - (b >> 8) as i16;
        out[i] = even + odd;
        out[W / 2 + i] = even - odd;
    }
    out
}

/// The butterflies between rows, and the last one between columns.
#[inline(always)]
fn remaining_steps<const W: usize>(d: &[[i16; W]; 4]) -> u32 {
    let mut t = [[0i16; W]; 4];
    for i in 0..W {
        let (s0, s1) = (d[0][i] + d[1][i], d[0][i] - d[1][i]);
        let (s2, s3) = (d[2][i] + d[3][i], d[2][i] - d[3][i]);
        t[0][i] = (s0 + s2).abs();
        t[1][i] = (s0 - s2).abs();
        t[2][i] = (s1 + s3).abs();
        t[3][i] = (s1 - s3).abs();
    }
    // The last butterfly makes `x + y` and `x - y`, whose absolute values
    // add up to twice the larger of |x| and |y|. Dropping the factor 2 is
    // the halving.
    let mut sum = 0;
    for row in &t {
        for i in 0..W / 2 {
            sum += i32::from(row[2 * i].max(row[2 * i + 1]));
        }
    }
    sum as u32
}

/// What [`satd`] measures, but with one transform over 8x8 differences: closer
/// to what the 8x8 transform makes of them.
#[inline(never)]
pub(super) fn hadamard(d: &Square) -> u32 {
    /// Two of the three butterflies in one direction, and the third if `LAST`.
    #[inline(always)]
    fn pass<const LAST: bool>(d: &Square) -> Square {
        let mut out = [[0; 8]; 8];
        for i in 0..8 {
            let (s0, s1) = (d[0][i] + d[4][i], d[1][i] + d[5][i]);
            let (s2, s3) = (d[2][i] + d[6][i], d[3][i] + d[7][i]);
            let (d0, d1) = (d[0][i] - d[4][i], d[1][i] - d[5][i]);
            let (d2, d3) = (d[2][i] - d[6][i], d[3][i] - d[7][i]);
            let (a0, a1, a2, a3) = (s0 + s2, s1 + s3, s0 - s2, s1 - s3);
            let (b0, b1, b2, b3) = (d0 + d2, d1 + d3, d0 - d2, d1 - d3);
            let last = |a: i16, b: i16| if LAST { (a + b, a - b) } else { (a.abs(), b.abs()) };
            (out[0][i], out[1][i]) = last(a0, a1);
            (out[2][i], out[3][i]) = last(a2, a3);
            (out[4][i], out[5][i]) = last(b0, b1);
            (out[6][i], out[7][i]) = last(b2, b3);
        }
        out
    }
    let t = pass::<false>(&transposed(&pass::<true>(d)));
    // The last butterfly as in `satd`, with twice the larger one of each two.
    // A transform of twice the size makes values twice as large.
    let mut sums = [0i32; 8];
    for i in 0..8 {
        for r in 0..4 {
            sums[i] += i32::from(t[2 * r][i].max(t[2 * r + 1][i]));
        }
    }
    (sums.iter().sum::<i32>() as u32).div_ceil(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u32);
    impl Random {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }
    }

    /// The Hadamard cost of one 4x4 block by its definition.
    fn plain_satd(d: [[i32; 4]; 4]) -> u32 {
        const H: [[i32; 4]; 4] = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1]];
        let mut sum = 0;
        for u in H {
            for v in H {
                let mut c = 0;
                for y in 0..4 {
                    for x in 0..4 {
                        c += u[y] * d[y][x] * v[x];
                    }
                }
                sum += c.unsigned_abs();
            }
        }
        sum / 2
    }

    /// One transform of twice the size, by its definition: each entry of the
    /// matrix is negative where the row and column numbers share an odd number
    /// of bits.
    #[test]
    fn hadamard_matches_its_definition() {
        let mut random = Random(77);
        let sign = |a: usize, b: usize| 1 - 2 * ((a & b).count_ones() % 2) as i32;
        for spread in [1, 20, 511] {
            for _ in 0..50 {
                let d: [[i16; 8]; 8] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| (random.below(spread) as i32 - spread as i32 / 2) as i16)
                });
                let mut sum = 0;
                for v in 0..8 {
                    for h in 0..8 {
                        let places = (0..64).map(|i| (i / 8, i % 8));
                        let c: i32 = places
                            .map(|(y, x)| i32::from(d[y][x]) * sign(v, y) * sign(h, x))
                            .sum();
                        sum += c.unsigned_abs();
                    }
                }
                assert_eq!(hadamard(&d), sum.div_ceil(2).div_ceil(2));
            }
        }
        assert_eq!(hadamard(&[[255; 8]; 8]), 255 * 16);
    }

    #[test]
    fn satd_of_known_blocks() {
        let flat = [10u8; 16];
        let cost = |a: &[u8; 16]| satd::<4>(Block::new(a, 4), Block::new(&flat, 4), 4);
        assert_eq!(cost(&flat), 0);
        // A flat difference of 1 is one coefficient of 16.
        assert_eq!(cost(&[11; 16]), 8);
        // One sample 2 apart touches all sixteen coefficients.
        let mut one = flat;
        one[5] = 12;
        assert_eq!(cost(&one), 16);
        // Columns 1 and 3 brighter by 1: two coefficients of 8.
        let stripes: [u8; 16] = std::array::from_fn(|i| 10 + (i % 2) as u8);
        assert_eq!(cost(&stripes), 8);
    }

    fn check<const W: usize>(random: &mut Random, height: usize) {
        let (sa, sb) = (16 + random.below(5) as usize, 16 + random.below(5) as usize);
        let spread = 1 + random.below(255);
        let a: Vec<u8> = (0..sa * 16).map(|_| random.below(spread) as u8).collect();
        let b: Vec<u8> = (0..sb * 16).map(|_| random.below(spread) as u8).collect();
        let d = |x: usize, y: usize| i32::from(a[y * sa + x]) - i32::from(b[y * sb + x]);
        let (mut plain, mut absolute) = (0, 0);
        for y in 0..height {
            for x in 0..W {
                absolute += d(x, y).unsigned_abs();
                if x % 4 == 0 && y % 4 == 0 {
                    plain += plain_satd(std::array::from_fn(|r| std::array::from_fn(|c| d(x + c, y + r))));
                }
            }
        }
        let (a, b) = (Block::new(&a, sa), Block::new(&b, sb));
        assert_eq!(satd::<W>(a, b, height), plain, "{W}x{height}");
        assert_eq!(sad::<W>(a, b, height), absolute, "{W}x{height}");
    }

    #[test]
    fn costs_match_their_definitions_for_every_block_size() {
        let mut random = Random(3);
        for _ in 0..200 {
            check::<16>(&mut random, 16);
            check_quarters(&mut random);
            check::<16>(&mut random, 8);
            check::<8>(&mut random, 16);
            check::<8>(&mut random, 8);
            check::<8>(&mut random, 4);
            check::<4>(&mut random, 8);
            check::<4>(&mut random, 4);
        }
    }

    fn check_quarters(random: &mut Random) {
        let mut noise = || -> Vec<u8> { (0..400).map(|_| random.below(256) as u8).collect() };
        let (a, b) = (noise(), noise());
        let (a, b) = (Block::new(&a[3..], 16), Block::new(&b[5..], 24));
        for (i, (x, y)) in [(0, 0), (8, 0), (0, 8), (8, 8)].into_iter().enumerate() {
            assert_eq!(sad_quarters(a, b)[i], sad::<8>(a.at(x, y), b.at(x, y), 8));
            assert_eq!(satd_quarters(a, b)[i], satd::<8>(a.at(x, y), b.at(x, y), 8));
        }
    }

    #[test]
    fn extreme_blocks_do_not_overflow() {
        let (black, white) = ([0u8; 256], [255u8; 256]);
        let (a, b) = (Block::new(&black, 16), Block::new(&white, 16));
        assert_eq!(sad::<16>(a, b, 16), 255 * 256);
        assert_eq!(satd::<16>(a, b, 16), 16 * 255 * 8);
        assert_eq!(ssd(&black, &white), 255 * 255 * 256);
        assert_eq!(ssd(&white, &black), 255 * 255 * 256);
    }
}
