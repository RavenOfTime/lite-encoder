//! The 8x8 transform of High profile, forward and back, and its quantiser.
//!
//! A pass over one direction works on whole rows, eight samples at a time,
//! with a transposition between the two. Coefficients are left transposed:
//! `[horizontal frequency][vertical frequency]`. The way back then starts
//! with the horizontal direction, as spec 8.5.13 has it, and needs no more
//! than one transposition either.

use super::cavlc::MAX_LEVEL;
use super::transform::ONE;
use crate::avx2::{self, Kernel};
use crate::codec::h264::residual::ZIGZAG_8X8;

/// Samples as `[row][column]`, or coefficients and levels transposed.
pub(super) type Square = [[i16; 8]; 8];

/// Where each step of the scan is in a transposed block, as `row * 8 +
/// column`.
pub(super) const SCAN: [u8; 64] = {
    let mut scan = [0; 64];
    let mut i = 0;
    while i < 64 {
        let raster = ZIGZAG_8X8[i];
        scan[i] = (raster % 8 * 8 + raster / 8) as u8;
        i += 1;
    }
    scan
};

/// The bit for each place of a transposed block, which is its step of the
/// scan, in one of four words of sixteen.
const BITS: [[u16; 64]; 4] = {
    let mut bits = [[0; 64]; 4];
    let mut i = 0;
    while i < 64 {
        bits[i / 16][SCAN[i] as usize] = 1 << (i % 16);
        i += 1;
    }
    bits
};

/// How far a block of samples in raster order is from its prediction.
#[inline(never)]
pub(super) fn difference(source: &[u8; 64], prediction: &[u8; 64]) -> Square {
    let mut out = [[0; 8]; 8];
    let rows = source.as_chunks::<8>().0.iter().zip(prediction.as_chunks::<8>().0);
    for (out, (source, prediction)) in out.iter_mut().zip(rows) {
        for i in 0..8 {
            out[i] = i16::from(source[i]) - i16::from(prediction[i]);
        }
    }
    out
}

/// Adds what the way back gave to a prediction, spec 8.5.14.
#[inline(never)]
pub(super) fn add(samples: &mut [u8; 64], residual: &Square) {
    for (samples, residual) in samples.as_chunks_mut::<8>().0.iter_mut().zip(residual) {
        for i in 0..8 {
            samples[i] = i16::from(samples[i]).saturating_add(residual[i]).clamp(0, 255) as u8;
        }
    }
}

#[inline(always)]
fn transposed(c: &Square) -> Square {
    // Three rounds of interleaving, each a vector instruction per row.
    #[inline(always)]
    fn round(c: &Square) -> Square {
        let mut out = [[0; 8]; 8];
        for i in 0..4 {
            for k in 0..4 {
                out[2 * i][2 * k] = c[i][k];
                out[2 * i][2 * k + 1] = c[i + 4][k];
                out[2 * i + 1][2 * k] = c[i][k + 4];
                out[2 * i + 1][2 * k + 1] = c[i + 4][k + 4];
            }
        }
        out
    }
    round(&round(&round(c)))
}

/// The forward transform. Its matrix is that of the inverse one, turned
/// around, and the steps are those of Gordon, Marpe and Wiegand, "Simplified
/// use of 8x8 transforms" (JVT-I022, 2003). No sum exceeds 64 * 255.
#[inline(never)]
pub(super) fn forward(c: &mut Square) {
    #[inline(always)]
    fn pass(d: &Square) -> Square {
        let mut out = [[0; 8]; 8];
        for i in 0..8 {
            let (s0, s1) = (d[0][i] + d[7][i], d[1][i] + d[6][i]);
            let (s2, s3) = (d[2][i] + d[5][i], d[3][i] + d[4][i]);
            let (d0, d1) = (d[0][i] - d[7][i], d[1][i] - d[6][i]);
            let (d2, d3) = (d[2][i] - d[5][i], d[3][i] - d[4][i]);
            let (a0, a1, a2, a3) = (s0 + s3, s1 + s2, s0 - s3, s1 - s2);
            out[0][i] = a0 + a1;
            out[2][i] = a2 + (a3 >> 1);
            out[4][i] = a0 - a1;
            out[6][i] = (a2 >> 1) - a3;
            let a4 = d1 + d2 + d0 + (d0 >> 1);
            let a5 = d0 - d3 - d2 - (d2 >> 1);
            let a6 = d0 + d3 - d1 - (d1 >> 1);
            let a7 = d1 - d2 + d3 + (d3 >> 1);
            out[1][i] = a4 + (a7 >> 2);
            out[3][i] = a5 + (a6 >> 2);
            out[5][i] = a6 - (a5 >> 2);
            out[7][i] = (a4 >> 2) - a7;
        }
        out
    }
    *c = pass(&transposed(&pass(c)));
}

/// The inverse transform, spec 8.5.13, with its final rounding shift. The
/// input must be [`legal`].
#[inline(never)]
pub(super) fn inverse(c: &mut Square) {
    #[inline(always)]
    fn pass<const ROUND: i16, const SHIFT: i16>(d: &Square) -> Square {
        let mut out = [[0; 8]; 8];
        for i in 0..8 {
            let at = |k: usize| d[k][i];
            let first = at(0).wrapping_add(ROUND);
            let (a0, a2) = (first.wrapping_add(at(4)), first.wrapping_sub(at(4)));
            let a4 = (at(2) >> 1).wrapping_sub(at(6));
            let a6 = at(2).wrapping_add(at(6) >> 1);
            let (b0, b6) = (a0.wrapping_add(a6), a0.wrapping_sub(a6));
            let (b2, b4) = (a2.wrapping_add(a4), a2.wrapping_sub(a4));
            let a1 = at(5).wrapping_sub(at(3)).wrapping_sub(at(7)).wrapping_sub(at(7) >> 1);
            let a3 = at(1).wrapping_add(at(7)).wrapping_sub(at(3)).wrapping_sub(at(3) >> 1);
            let a5 = at(7).wrapping_sub(at(1)).wrapping_add(at(5)).wrapping_add(at(5) >> 1);
            let a7 = at(3).wrapping_add(at(5)).wrapping_add(at(1)).wrapping_add(at(1) >> 1);
            let (b1, b7) = (a1.wrapping_add(a7 >> 2), a7.wrapping_sub(a1 >> 2));
            let (b3, b5) = (a3.wrapping_add(a5 >> 2), (a3 >> 2).wrapping_sub(a5));
            out[0][i] = b0.wrapping_add(b7) >> SHIFT;
            out[1][i] = b2.wrapping_add(b5) >> SHIFT;
            out[2][i] = b4.wrapping_add(b3) >> SHIFT;
            out[3][i] = b6.wrapping_add(b1) >> SHIFT;
            out[4][i] = b6.wrapping_sub(b1) >> SHIFT;
            out[5][i] = b4.wrapping_sub(b3) >> SHIFT;
            out[6][i] = b2.wrapping_sub(b5) >> SHIFT;
            out[7][i] = b0.wrapping_sub(b7) >> SHIFT;
        }
        out
    }
    *c = pass::<32, 6>(&transposed(&pass::<0, 0>(c)));
}

/// Whether every value on the way back fits 16 bits, which spec 8.5.13
/// demands of a stream. As for 4x4 blocks this looks at the sum of the sizes,
/// but here a coefficient of odd frequency can count one and a half times in
/// each direction.
fn legal(c: &Square) -> bool {
    let mut sums = [0u16; 8];
    for (x, row) in c.iter().enumerate() {
        for i in 0..8 {
            let size = row[i].unsigned_abs();
            let more = if x % 2 == 1 { size.div_ceil(2) } else { 0 };
            sums[i] = sums[i].saturating_add(size).saturating_add(more);
        }
    }
    let weighed = |(i, sum): (usize, u16)| match i % 2 {
        0 => u32::from(sum),
        _ => (3 * u32::from(sum)).div_ceil(2),
    };
    sums.into_iter().enumerate().map(weighed).sum::<u32>() <= (i16::MAX - 64) as u32
}

/// `normAdjust8x8`, spec equation 8-318, for the six classes of places.
const NORM: [[u32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// Which column of [`NORM`] a place uses, spec equation 8-317. It is the same
/// for a transposed block.
const fn class(row: usize, column: usize) -> usize {
    match (row % 4, column % 4) {
        (0, 0) => 0,
        (1 | 3, 1 | 3) => 1,
        (2, 2) => 2,
        (0, 1 | 3) | (1 | 3, 0) => 3,
        (0, 2) | (2, 0) => 4,
        _ => 5,
    }
}

/// 2 to the power 24 over the norm and over what the transform multiplies a
/// coefficient of this class by, going forward and back: the squares of the
/// lengths of the two rows of its matrix, which are 8, 289/32 or 5.
const fn factor(norm: u32, class: usize) -> u32 {
    // Of the product, over 1024.
    let square = [64 * 1024, 289 * 289, 25 * 1024, 8 * 289 * 32, 40 * 1024, 5 * 289 * 32][class];
    let (a, b) = (1u64 << 34, norm as u64 * square as u64);
    ((2 * a + b) / (2 * b)) as u32
}

/// How to quantise 8x8 blocks at one quantizer. The step is that of the 4x4
/// blocks.
#[derive(Debug, Clone)]
pub(super) struct Quantiser {
    /// `level = (|c| + rounding) * factor >> 16 + octave`, transposed.
    factors: [[u16; 8]; 8],
    rounding: [[u16; 8]; 8],
    /// `qp / 6`: the step doubles with each.
    octave: u32,
    /// What a decoder multiplies a level by, before a shift by `octave - 2`.
    scale: [[i16; 8]; 8],
}

impl Quantiser {
    /// `rounding` is what is added before rounding down, in units of [`ONE`].
    pub(super) fn new(qp: u8, rounding: i32) -> Self {
        let (octave, norm) = (u32::from(qp) / 6, NORM[usize::from(qp) % 6]);
        let each = |of: &dyn Fn(u32, usize) -> u32| -> [[u32; 8]; 8] {
            std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    let class = class(r, c);
                    of(norm[class], class)
                })
            })
        };
        let factors = each(&factor);
        Quantiser {
            factors: factors.map(|row| row.map(|f| f as u16)),
            rounding: factors.map(|row| {
                row.map(|f| ((rounding as u32) << (16 + octave)).div_ceil(f * ONE as u32) as u16)
            }),
            octave,
            scale: each(&|norm, _| norm).map(|row| row.map(|norm| norm as i16)),
        }
    }

    /// Quantises a block into `levels`, with sign, and returns where the
    /// levels other than 0 are: one bit per step of the scan.
    pub(super) fn quantise(&self, c: &Square, levels: &mut Square) -> u64 {
        avx2::run(ToLevels { q: self, c, levels })
    }

    /// The size of a coefficient as an unrounded level, in units of [`ONE`],
    /// by its step of the scan.
    #[inline(always)]
    pub(super) fn exact(&self, c: &Square, step: usize) -> i32 {
        let at = usize::from(SCAN[step & 63] & 63);
        let size = i32::from(c[at / 8][at % 8].unsigned_abs());
        (size * i32::from(self.factors[at / 8][at % 8])) >> (8 + self.octave)
    }

    /// Levels back to coefficients, spec 8.5.13 with flat scaling lists.
    /// Returns whether they are [`legal`].
    pub(super) fn restore(&self, levels: &Square, c: &mut Square) -> bool {
        // The exact answer is at most 9/4 of all sizes, and what rounding up
        // adds.
        const ALWAYS: u32 = (i16::MAX as u32 - 64 - 32) * 4 / 9;
        avx2::run(FromLevels { q: self, levels, c }) <= ALWAYS || legal(c)
    }
}

/// Returns the sum of the coefficients' sizes.
struct FromLevels<'a> {
    q: &'a Quantiser,
    levels: &'a Square,
    c: &'a mut Square,
}

impl Kernel for FromLevels<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let levels = self.levels.as_flattened();
        let scale = self.q.scale.as_flattened();
        let c: &mut [i16; 64] = self.c.as_flattened_mut().first_chunk_mut().expect("64 places");
        let octave = self.q.octave & 15;
        if octave >= 2 {
            for ((c, level), scale) in c.iter_mut().zip(levels).zip(scale) {
                *c = level.wrapping_mul(scale << (octave - 2));
            }
        } else {
            let shift = 2 - octave;
            for ((c, level), scale) in c.iter_mut().zip(levels).zip(scale) {
                let product = i32::from(*level) * i32::from(*scale);
                *c = ((product + (1 << (shift - 1))) >> shift) as i16;
            }
        }
        c.iter().map(|c| u32::from(c.unsigned_abs())).sum()
    }
}

struct ToLevels<'a> {
    q: &'a Quantiser,
    c: &'a Square,
    levels: &'a mut Square,
}

impl Kernel for ToLevels<'_> {
    type Output = u64;

    #[inline(always)]
    fn run(self) -> u64 {
        let octave = self.q.octave & 15;
        let all = |rows: &[[u16; 8]; 8]| -> [u16; 64] { *rows.as_flattened().first_chunk().expect("64 places") };
        let (factors, rounding) = (all(&self.q.factors), all(&self.q.rounding));
        let c: &[i16; 64] = self.c.as_flattened().first_chunk().expect("64 places");
        let levels: &mut [i16; 64] = self.levels.as_flattened_mut().first_chunk_mut().expect("64 places");
        let [mut m0, mut m1, mut m2, mut m3] = [0u16; 4];
        // One loop over all places, which the compiler does not unroll before
        // it puts them into whole registers.
        for i in 0..64 {
            let size = u32::from(c[i].unsigned_abs() + rounding[i]);
            let level = ((size * u32::from(factors[i])) >> 16) as u16 >> octave;
            let sign = c[i] >> 15;
            levels[i] = ((level as i16).min(MAX_LEVEL) ^ sign) - sign;
            let found = if level == 0 { 0 } else { u16::MAX };
            m0 |= found & BITS[0][i];
            m1 |= found & BITS[1][i];
            m2 |= found & BITS[2][i];
            m3 |= found & BITS[3][i];
        }
        [m3, m2, m1, m0].into_iter().fold(0, |mask, word| mask << 16 | u64::from(word))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::transform::{dequant_8x8, inverse_8x8, FLAT_WEIGHT_SCALE_8X8};

    struct Random(u32);
    impl Random {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }

        fn square(&mut self, limit: i32) -> Square {
            std::array::from_fn(|_| std::array::from_fn(|_| (self.below(2 * limit as u32 + 1) as i32 - limit) as i16))
        }
    }

    fn turned(c: &Square) -> Square {
        std::array::from_fn(|r| std::array::from_fn(|i| c[i][r]))
    }

    #[test]
    fn blocks_are_transposed() {
        let c = Random(5).square(3000);
        assert_eq!(transposed(&c), turned(&c));
    }

    /// The matrix that spec 8.5.13 implies, over 8.
    const MATRIX: [[i32; 8]; 8] = [
        [8, 8, 8, 8, 8, 8, 8, 8],
        [12, 10, 6, 3, -3, -6, -10, -12],
        [8, 4, -4, -8, -8, -4, 4, 8],
        [10, -3, -12, -6, 6, 12, 3, -10],
        [8, -8, -8, 8, 8, -8, -8, 8],
        [6, -12, 3, 10, -10, -3, 12, -6],
        [4, -8, 8, -4, -4, 8, -8, 4],
        [3, -6, 10, -12, 12, -10, 6, -3],
    ];

    /// Close to the matrix product. The shifts on the way round down.
    #[test]
    fn forward_transform_is_the_matrix_product() {
        let mut random = Random(7);
        for round in 0..300 {
            let mut block = random.square(255);
            if round < 64 {
                // The largest result each coefficient can have.
                for y in 0..8 {
                    for x in 0..8 {
                        let sign = MATRIX[round / 8][y].signum() * MATRIX[round % 8][x].signum();
                        block[y][x] = 255 * sign as i16;
                    }
                }
            }
            let mut c = block;
            forward(&mut c);
            for v in 0..8 {
                for h in 0..8 {
                    let mut sum = 0;
                    for y in 0..8 {
                        for x in 0..8 {
                            sum += MATRIX[v][y] * i32::from(block[y][x]) * MATRIX[h][x];
                        }
                    }
                    let error = f64::from(sum) / 64.0 - f64::from(c[h][v]);
                    assert!(error.abs() < 12.0, "round {round}, ({h}, {v}): {} for {}", c[h][v], sum / 64);
                }
            }
        }
    }

    /// Restoring and transforming back must be exactly what a decoder does,
    /// at every quantizer.
    #[test]
    fn restore_and_inverse_match_the_decoder() {
        let mut random = Random(99);
        let mut checked = 0;
        for qp in 0..52u8 {
            let q = Quantiser::new(qp, 128);
            for round in 0..40 {
                let mut levels = random.square(1 + (8000 >> (qp / 6)) / 58);
                // Most blocks hold a few large levels.
                if round % 4 != 0 {
                    let limit = 1 + (16_000 >> (qp / 6)) / 20;
                    levels = [[0; 8]; 8];
                    for _ in 0..round % 4 {
                        let at = random.below(64) as usize;
                        levels[at / 8][at % 8] = (random.below(2 * limit + 1) as i32 - limit as i32) as i16;
                    }
                }
                let mut c = [[0; 8]; 8];
                assert_eq!(q.restore(&levels, &mut c), legal(&c));
                if !legal(&c) {
                    continue;
                }
                checked += 1;
                inverse(&mut c);
                let mut block: [i16; 64] = *turned(&levels).as_flattened().first_chunk().unwrap();
                dequant_8x8(&mut block, qp, &FLAT_WEIGHT_SCALE_8X8);
                inverse_8x8(&mut block);
                assert_eq!(c.as_flattened(), block, "QP {qp}");
            }
        }
        assert!(checked > 1500, "{checked}");
    }

    /// Whatever `legal` lets through stays inside 16 bits, checked by doing
    /// the same with 32.
    #[test]
    fn legal_blocks_do_not_overflow() {
        fn pass(d: [i32; 8]) -> ([i32; 8], i32) {
            let (a0, a2) = (d[0] + d[4], d[0] - d[4]);
            let (a4, a6) = ((d[2] >> 1) - d[6], d[2] + (d[6] >> 1));
            let a1 = d[5] - d[3] - d[7] - (d[7] >> 1);
            let a3 = d[1] + d[7] - d[3] - (d[3] >> 1);
            let a5 = d[7] - d[1] + d[5] + (d[5] >> 1);
            let a7 = d[3] + d[5] + d[1] + (d[1] >> 1);
            let b = [a0 + a6, a1 + (a7 >> 2), a2 + a4, a3 + (a5 >> 2)];
            let e = [a2 - a4, (a3 >> 2) - a5, a0 - a6, a7 - (a1 >> 2)];
            let out = [b[0] + e[3], b[2] + e[1], e[0] + b[3], e[2] + b[1]];
            let rest = [e[2] - b[1], e[0] - b[3], b[2] - e[1], b[0] - e[3]];
            let all = [[a0, a1, a2, a3, a4, a5, a6, a7], [b[0], b[1], b[2], b[3], e[0], e[1], e[2], e[3]]];
            let most = all.as_flattened().iter().chain(&out).chain(&rest).map(|v| v.abs()).max();
            (std::array::from_fn(|i| if i < 4 { out[i] } else { rest[i - 4] }), most.unwrap())
        }
        let mut random = Random(12);
        let (mut legal_ones, mut closest) = (0, 0);
        for _ in 0..40_000 {
            let mut c = [[0i16; 8]; 8];
            for _ in 0..1 + random.below(6) {
                let at = random.below(64) as usize;
                let most = 1 << (9 + random.below(7));
                let size = random.below(most) as i16;
                c[at / 8][at % 8] = if random.below(2) == 0 { size } else { -size };
            }
            if !legal(&c) {
                continue;
            }
            legal_ones += 1;
            let mut most = 0;
            let mut between = [[0; 8]; 8];
            for i in 0..8 {
                let (out, size) = pass(std::array::from_fn(|k| i32::from(c[k][i])));
                most = most.max(size);
                for k in 0..8 {
                    between[k][i] = out[k];
                }
            }
            for mut row in between {
                row[0] += 32;
                most = most.max(pass(row).1);
            }
            assert!(most <= i32::from(i16::MAX), "{most} from {c:?}");
            closest = closest.max(most);
        }
        assert!(legal_ones > 10_000 && closest > 30_000, "{legal_ones} blocks, up to {closest}");
    }

    /// With rounding to nearest, a coefficient comes back within half a step
    /// at every quantizer and place.
    #[test]
    fn quantising_stays_within_half_a_step() {
        for qp in 0..52u8 {
            let q = Quantiser::new(qp, 128);
            for start in (-16_000i16..16_000).step_by(37) {
                let c: Square = std::array::from_fn(|r| std::array::from_fn(|i| start + (r * 8 + i) as i16));
                let mut levels = [[0; 8]; 8];
                let mask = q.quantise(&c, &mut levels);
                for (step, &at) in SCAN.iter().enumerate() {
                    let at = usize::from(at);
                    let (c0, level) = (c[at / 8][at % 8], levels[at / 8][at % 8]);
                    assert_eq!(mask >> step & 1 == 1, level != 0);
                    let size = 65536.0 * f64::from(1u32 << (qp / 6)) / f64::from(q.factors[at / 8][at % 8]);
                    if level.abs() < MAX_LEVEL {
                        let error = f64::from(c0) - f64::from(level) * size;
                        assert!(error.abs() <= size / 2.0 + 1.0, "QP {qp}: {c0} became {level}");
                    }
                    let exact = f64::from(q.exact(&c, step)) / 256.0;
                    assert!((exact - f64::from(c0).abs() / size).abs() < 0.01);
                }
            }
        }
    }

    /// Whole blocks come back with the error that the step allows, which is
    /// the same as for 4x4 blocks.
    #[test]
    fn whole_blocks_survive_both_directions() {
        let mut random = Random(5);
        for qp in 0..52u8 {
            let q = Quantiser::new(qp, 128);
            let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
            let mut squares = 0.0;
            for _ in 0..50 {
                let before = random.square(50);
                let (mut c, mut levels) = (before, [[0; 8]; 8]);
                forward(&mut c);
                q.quantise(&c, &mut levels);
                assert!(q.restore(&levels, &mut c));
                inverse(&mut c);
                for (a, b) in before.as_flattened().iter().zip(c.as_flattened()) {
                    squares += f64::from(a - b).powi(2) / 3200.0;
                }
            }
            // An error spread evenly over a step has a mean square of a
            // twelfth of it, and rounding to samples adds as much again.
            // Beyond QP 40 most levels are 0, and the error is smaller. The
            // norms are whole numbers, and up to 5 % above the exact step.
            assert!(squares <= step * step / 12.0 * 1.1 + 0.2, "QP {qp}: {squares} with step {step}");
        }
    }
}
