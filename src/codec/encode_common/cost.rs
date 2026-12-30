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

use crate::avx2::{self, Kernel};

/// A block of samples inside a larger area: it starts at the first sample,
/// and each row is `stride` after the one before.
#[derive(Clone, Copy)]
pub(crate) struct Block<'a> {
    pub(crate) samples: &'a [u8],
    pub(crate) stride: usize,
}

impl<'a> Block<'a> {
    #[inline(always)]
    pub(crate) fn new(samples: &'a [u8], stride: usize) -> Self {
        Block { samples, stride }
    }

    /// The first `W` samples of row `y`.
    #[inline(always)]
    pub(crate) fn row<const W: usize>(&self, y: usize) -> &'a [u8; W] {
        self.samples[y * self.stride..].first_chunk().expect("the block lies inside its plane")
    }

    /// Its rows, sixteen at least, each with all that follows up to the next.
    /// Going through these takes fewer checks than [`Self::row`]. The area has
    /// to go on for a whole stride after the last row.
    #[inline(always)]
    fn rows(&self) -> std::slice::ChunksExact<'a, u8> {
        let rows = self.samples.chunks_exact(self.stride);
        debug_assert!(rows.len() >= 16);
        rows
    }

    /// The same area from column `x` and row `y` on.
    #[inline(always)]
    pub(crate) fn at(&self, x: usize, y: usize) -> Block<'a> {
        Block { samples: &self.samples[y * self.stride + x..], stride: self.stride }
    }
}

/// Sum of absolute differences of `W` by `height` samples.
#[inline]
pub(crate) fn sad<const W: usize>(a: Block<'_>, b: Block<'_>, height: usize) -> u32 {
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

/// SAD of a whole macroblock, or something above `most` once that is certain.
///
/// These two are never inlined: in the middle of a search the compiler moves
/// parts of them around, and then cannot use the instruction that sums up
/// sixteen differences.
#[inline(never)]
pub(crate) fn sad_up_to(a: &[u8; 256], b: Block<'_>, most: u32) -> u32 {
    let mut rest = b.rows();
    let mut sum = 0;
    for half in a.as_chunks::<128>().0 {
        for (a, b) in half.as_chunks().0.iter().zip(&mut rest) {
            sum += sad_row(a, b.first_chunk().expect("a stride is longer"));
        }
        if sum > most {
            break;
        }
    }
    sum
}

/// The same against the mean of two blocks.
#[inline(never)]
pub(crate) fn sad_of_mean_up_to(a: &[u8; 256], b: Block<'_>, c: Block<'_>, most: u32) -> u32 {
    let mut rest = b.rows().zip(c.rows());
    let mut sum = 0;
    for half in a.as_chunks::<128>().0 {
        for (a, (b, c)) in half.as_chunks().0.iter().zip(&mut rest) {
            let mut mean = [0; 16];
            let wide = |row: &[u8]| *row.first_chunk().expect("a stride is longer");
            average(&wide(b), &wide(c), &mut mean);
            sum += sad_row(a, &mean);
        }
        if sum > most {
            break;
        }
    }
    sum
}

#[inline(always)]
fn sad_row(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    let mut sum = 0;
    for x in 0..16 {
        sum += u32::from(a[x].abs_diff(b[x]));
    }
    sum
}

/// Sum of squared differences.
#[inline]
pub(crate) fn ssd<const N: usize>(a: &[u8; N], b: &[u8; N]) -> u32 {
    avx2::run(Squares { a, b })
}

struct Squares<'a, const N: usize> {
    a: &'a [u8; N],
    b: &'a [u8; N],
}

impl<const N: usize> Kernel for Squares<'_, N> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        for i in 0..N {
            let d = i16::from(self.a[i]) - i16::from(self.b[i]);
            sum += i32::from(d) * i32::from(d);
        }
        sum as u32
    }
}

/// SAD of a whole macroblock, by its four 8x8 quarters in raster order.
#[inline(never)]
pub(crate) fn sad_quarters(a: Block<'_>, b: Block<'_>) -> [u32; 4] {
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
pub(crate) fn satd<const W: usize>(a: Block<'_>, b: Block<'_>, height: usize) -> u32 {
    if W == 16 && height == 16 {
        return satd_quarters(&Fours::new(a), b).iter().sum();
    }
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

/// The 4x4 blocks of a macroblock side by side: `rows[r]` holds row `r` of
/// every block, and the blocks go from left to right and then down. A
/// transform then does the same to all blocks at once, without moving samples
/// between lanes.
pub(crate) struct Fours {
    rows: [[[u8; 16]; 4]; 4],
}

impl Fours {
    /// Copying is a function of its own, because the compiler takes these
    /// rows to pieces when it sees what is done with them.
    #[inline(never)]
    pub(crate) fn new(area: Block<'_>) -> Self {
        let mut rows = [[[0; 16]; 4]; 4];
        let samples = &area.samples[..15 * area.stride + 16];
        for y in 0..16 {
            rows[y % 4][y / 4] = *samples[y * area.stride..].first_chunk().expect("16 samples a row");
        }
        Self { rows }
    }

    #[inline(always)]
    fn blocks(&self) -> SideBySide<'_> {
        self.rows.each_ref().map(|row| row.as_flattened().as_chunks().0.first_chunk().expect("16 blocks"))
    }
}

/// SATD of a whole macroblock, by its four 8x8 quarters in raster order.
#[inline]
pub(crate) fn satd_quarters(a: &Fours, b: Block<'_>) -> [u32; 4] {
    let sums = satd_of_blocks(a.blocks(), Fours::new(b).blocks());
    [0, 2, 8, 10].map(|first| sums[first] + sums[first + 1] + sums[first + 4] + sums[first + 5])
}

/// SATD of sixteen pairs of 4x4 blocks.
#[inline]
pub(crate) fn satd_of_blocks(a: SideBySide<'_>, b: SideBySide<'_>) -> [u32; 16] {
    avx2::run(BlockSatds { a, b })
}

/// Rows 0 to 3 of sixteen blocks.
type SideBySide<'a> = [&'a [[u8; 4]; 16]; 4];

struct BlockSatds<'a> {
    a: SideBySide<'a>,
    b: SideBySide<'a>,
}

impl Kernel for BlockSatds<'_> {
    type Output = [u32; 16];

    #[inline(always)]
    fn run(self) -> [u32; 16] {
        let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (self.a, self.b);
        let mut sums = [0; 16];
        // One long loop over the blocks. The compiler unrolls short ones and
        // then fails to put the blocks into one register.
        for i in 0..16 {
            let (p0, q0) = in_pairs(a0[i], b0[i]);
            let (p1, q1) = in_pairs(a1[i], b1[i]);
            let (p2, q2) = in_pairs(a2[i], b2[i]);
            let (p3, q3) = in_pairs(a3[i], b3[i]);
            sums[i] = larger_ones([p0, p1, p2, p3]) + larger_ones([q0, q1, q2, q3]);
        }
        sums
    }
}

/// The differences of four samples, and the first butterfly between columns:
/// sums of neighbours, and differences of neighbours. Each result is two
/// numbers `low + (high << 16)`, both with a sign, for columns 0 and 1 and for
/// columns 2 and 3. Sums and differences of such pairs are pairs again.
#[inline(always)]
fn in_pairs(a: [u8; 4], b: [u8; 4]) -> (i32, i32) {
    let pair = |samples: [u8; 4], shift: u32| (u32::from_le_bytes(samples) >> shift & 0x00ff_00ff) as i32;
    let even = pair(a, 0) - pair(b, 0);
    let odd = pair(a, 8) - pair(b, 8);
    (even + odd, even - odd)
}

/// The rest of the transform for such pairs, as in [`remaining_steps`].
#[inline(always)]
fn larger_ones([a, b, c, d]: [i32; 4]) -> u32 {
    let larger = |pair: i32| {
        let (low, high) = (pair << 16 >> 16, (pair + 0x8000) >> 16);
        low.abs().max(high.abs()) as u32
    };
    let (s0, s1, s2, s3) = (a + b, a - b, c + d, c - d);
    larger(s0 + s2) + larger(s0 - s2) + larger(s1 + s3) + larger(s1 - s3)
}

/// The rows of sixteen 8x8 blocks, each cut into a left and a right half:
/// `[row][half][block]`.
pub(crate) type WideRows = [[[[u8; 4]; 16]; 2]; 8];

/// What [`satd`] measures, but with one transform over the 8x8 differences
/// between a block and each of sixteen others: closer to what the 8x8
/// transform makes of them.
pub(crate) fn satd_of_wide(block: &[u8; 64], others: &WideRows) -> [u32; 16] {
    avx2::run(WideSatds { block, others })
}

struct WideSatds<'a> {
    block: &'a [u8; 64],
    others: &'a WideRows,
}

impl Kernel for WideSatds<'_> {
    type Output = [u32; 16];

    #[inline(always)]
    fn run(self) -> [u32; 16] {
        let halves = self.block.as_chunks::<4>().0;
        let mut sums = [0; 16];
        for (i, sum) in sums.iter_mut().enumerate() {
            let mut columns = [[0; 8]; 4];
            for r in 0..8 {
                let [left, right] = &self.others[r];
                let (left0, left1) = in_pairs(halves[2 * r], left[i]);
                let (right0, right1) = in_pairs(halves[2 * r + 1], right[i]);
                columns[0][r] = left0 + right0;
                columns[1][r] = left0 - right0;
                columns[2][r] = left1 + right1;
                columns[3][r] = left1 - right1;
            }
            let [a, b, c, d] = columns;
            // A transform of twice the size makes values twice as large.
            *sum = (down_eight(a) + down_eight(b) + down_eight(c) + down_eight(d)).div_ceil(2);
        }
        sums
    }
}

/// The butterflies between the eight rows of a block, and the last one
/// between its columns, for pairs as [`in_pairs`] makes them.
#[inline(always)]
fn down_eight(d: [i32; 8]) -> u32 {
    let sums = [d[0] + d[4], d[1] + d[5], d[2] + d[6], d[3] + d[7]];
    let differences = [d[0] - d[4], d[1] - d[5], d[2] - d[6], d[3] - d[7]];
    larger_ones(sums) + larger_ones(differences)
}

/// The average of two rows, rounding halves up, spec 8-249.
#[inline(always)]
pub(crate) fn average<const W: usize>(a: &[u8; W], b: &[u8; W], out: &mut [u8; W]) {
    // The same as `(a + b + 1) / 2`, but without a step to 16 bits. With one
    // the compiler does not find the instruction for a sum of differences
    // when it is asked for that of an average.
    for i in 0..W {
        out[i] = (a[i] | b[i]) - ((a[i] ^ b[i]) >> 1);
    }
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
    fn wide_satd_matches_its_definition() {
        let mut random = Random(77);
        let sign = |a: usize, b: usize| 1 - 2 * ((a & b).count_ones() % 2) as i32;
        for spread in [1, 20, 511] {
            for _ in 0..50 {
                let block: [u8; 64] = std::array::from_fn(|_| random.below(256) as u8);
                let others: WideRows = std::array::from_fn(|y| {
                    std::array::from_fn(|half| {
                        std::array::from_fn(|_| {
                            std::array::from_fn(|x| {
                                let away = random.below(spread) as i32 - spread as i32 / 2;
                                (i32::from(block[y * 8 + half * 4 + x]) + away).clamp(0, 255) as u8
                            })
                        })
                    })
                });
                let costs = satd_of_wide(&block, &others);
                for (b, cost) in costs.into_iter().enumerate() {
                    let d = |y: usize, x: usize| {
                        i32::from(block[y * 8 + x]) - i32::from(others[y][x / 4][b][x % 4])
                    };
                    let mut sum = 0;
                    for v in 0..8 {
                        for h in 0..8 {
                            let places = (0..64).map(|i| (i / 8, i % 8));
                            let c: i32 = places.map(|(y, x)| d(y, x) * sign(v, y) * sign(h, x)).sum();
                            sum += c.unsigned_abs();
                        }
                    }
                    assert_eq!(cost, sum.div_ceil(2).div_ceil(2));
                }
            }
        }
        assert_eq!(satd_of_wide(&[255; 64], &[[[[0; 4]; 16]; 2]; 8]), [255 * 16; 16]);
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
            assert_eq!(satd_quarters(&Fours::new(a), b)[i], satd::<8>(a.at(x, y), b.at(x, y), 8));
        }
    }

    /// What is above the limit only has to stay above it.
    #[test]
    fn sums_that_stop_early_are_exact_up_to_the_limit() {
        let mut random = Random(8);
        for round in 0..200 {
            let spread = 1 + random.below(255);
            let mut noise = || -> Vec<u8> { (0..24 * 16).map(|_| random.below(spread) as u8).collect() };
            let (a, b, c) = (noise(), noise(), noise());
            let a: &[u8; 256] = a.first_chunk().expect("more than enough");
            let mean: Vec<u8> = b.iter().zip(&c).map(|(&b, &c)| b.midpoint(c) + ((b ^ c) & 1)).collect();
            let block = |samples| Block::new(samples, 24);
            let (one, both) = (sad::<16>(Block::new(a, 16), block(&b), 16), sad::<16>(Block::new(a, 16), block(&mean), 16));
            for (exact, measure) in [
                (one, &(|most| sad_up_to(a, block(&b), most)) as &dyn Fn(u32) -> u32),
                (both, &|most| sad_of_mean_up_to(a, block(&b), block(&c), most)),
            ] {
                for most in [u32::MAX, exact, exact + round] {
                    assert_eq!(measure(most), exact);
                }
                for most in (0..exact).step_by(97) {
                    assert!(measure(most) > most);
                }
            }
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
