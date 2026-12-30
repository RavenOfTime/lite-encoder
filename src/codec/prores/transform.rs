//! Between coefficients and samples (RDD 36, 7.2 to 7.5): the order of the
//! coefficients, their weights and the cosine transform.
//!
//! The transform works on `f32`, which has more than enough bits and is as fast
//! as integers of 32 bits. Every operation is rounded in the same way
//! everywhere, so all processors get the same samples.

use super::header::Matrix;
use crate::avx2::Kernel;

/// The place of each coefficient in its block, in the order of the stream, for
/// progressive pictures.
const PROGRESSIVE: [u8; 64] = order([
    0, 1, 4, 5, 16, 17, 21, 22, //
    2, 3, 6, 7, 18, 20, 23, 28, //
    8, 9, 12, 13, 19, 24, 27, 29, //
    10, 11, 14, 15, 25, 26, 30, 31, //
    32, 33, 37, 38, 45, 46, 53, 54, //
    34, 36, 39, 44, 47, 52, 55, 60, //
    35, 40, 43, 48, 51, 56, 59, 61, //
    41, 42, 49, 50, 57, 58, 62, 63,
]);

/// The same for fields.
const INTERLACED: [u8; 64] = order([
    0, 2, 8, 10, 32, 34, 35, 41, //
    1, 3, 9, 11, 33, 36, 40, 42, //
    4, 6, 12, 14, 37, 39, 43, 49, //
    5, 7, 13, 15, 38, 44, 48, 50, //
    16, 18, 19, 25, 45, 47, 51, 57, //
    17, 20, 24, 26, 46, 52, 56, 58, //
    21, 23, 27, 30, 53, 55, 59, 62, //
    22, 28, 29, 31, 54, 60, 61, 63,
]);

/// The tables of the standard say when each place comes; this turns them round.
/// Blocks are kept column by column, because the transform begins with the rows
/// and takes all eight of them at a time.
const fn order(when: [u8; 64]) -> [u8; 64] {
    let mut places = [0; 64];
    let mut i = 0;
    while i < 64 {
        places[when[i] as usize] = (i % 8 * 8 + i / 8) as u8;
        i += 1;
    }
    places
}

pub fn scan(is_progressive: bool) -> &'static [u8; 64] {
    if is_progressive { &PROGRESSIVE } else { &INTERLACED }
}

/// Coefficients of one block, column by column.
pub type Block = [i16; 64];

/// What the fast transform leaves to the weights: `cos(k * PI / 16)`, times the
/// root of 2 for all but the first.
pub(super) const LEFT_OVER: [f64; 8] = [
    1.0,
    1.387_039_845_322_147_5,
    1.306_562_964_876_376_5,
    1.175_875_602_419_359,
    1.0,
    0.785_694_958_387_102_2,
    0.541_196_100_146_197,
    0.275_899_379_282_943_1,
];

/// Samples have 16 bits here; what comes out of the decoder is rounded from
/// these. A value of the transform is 128 of them.
const UNIT: f64 = 128.0;

/// What to multiply each coefficient by, column by column.
#[derive(Debug, Clone)]
pub struct Weights([[f32; 8]; 8]);

impl Weights {
    pub fn new(matrix: &Matrix, scale: u32) -> Weights {
        Weights(std::array::from_fn(|u| {
            std::array::from_fn(|v| {
                let step = f64::from(matrix[8 * v + u]) * f64::from(scale) / 8.0;
                (step * LEFT_OVER[u] * LEFT_OVER[v] / 8.0 * UNIT) as f32
            })
        }))
    }
}

type Lanes = [f32; 8];

#[inline(always)]
fn add(a: Lanes, b: Lanes) -> Lanes {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline(always)]
fn sub(a: Lanes, b: Lanes) -> Lanes {
    std::array::from_fn(|i| a[i] - b[i])
}

#[inline(always)]
fn times(a: Lanes, factor: f32) -> Lanes {
    a.map(|a| a * factor)
}

const ROOT_2: f32 = std::f32::consts::SQRT_2;

/// Eight transforms of eight values at once, one in each lane: the fast one of
/// Arai, Agui and Nakajima, turned round, which needs 5 multiplications because
/// [`LEFT_OVER`] is in the weights.
#[inline(always)]
fn inverse(x: [Lanes; 8]) -> [Lanes; 8] {
    // The even frequencies.
    let (sum, difference) = (add(x[0], x[4]), sub(x[0], x[4]));
    let outer = add(x[2], x[6]);
    let inner = sub(times(sub(x[2], x[6]), ROOT_2), outer);
    let even = [add(sum, outer), add(difference, inner), sub(difference, inner), sub(sum, outer)];

    // The odd ones.
    let (a, b) = (add(x[5], x[3]), sub(x[5], x[3]));
    let (c, d) = (add(x[1], x[7]), sub(x[1], x[7]));
    let first = add(c, a);
    let middle = times(sub(c, a), ROOT_2);
    let both = times(add(b, d), 1.847_759_1);
    let second = sub(sub(both, times(b, 2.613_126)), first);
    let third = sub(middle, second);
    let fourth = sub(sub(both, times(d, 1.082_392_2)), third);
    let odd = [first, second, third, fourth];

    [
        add(even[0], odd[0]),
        add(even[1], odd[1]),
        add(even[2], odd[2]),
        add(even[3], odd[3]),
        sub(even[3], odd[3]),
        sub(even[2], odd[2]),
        sub(even[1], odd[1]),
        sub(even[0], odd[0]),
    ]
}

/// Rows to columns, in three steps that each are one instruction a row.
#[inline(always)]
fn turned(x: [Lanes; 8]) -> [Lanes; 8] {
    #[inline(always)]
    fn low(a: Lanes, b: Lanes) -> Lanes {
        [a[0], b[0], a[1], b[1], a[4], b[4], a[5], b[5]]
    }
    #[inline(always)]
    fn high(a: Lanes, b: Lanes) -> Lanes {
        [a[2], b[2], a[3], b[3], a[6], b[6], a[7], b[7]]
    }
    #[inline(always)]
    fn low_pairs(a: Lanes, b: Lanes) -> Lanes {
        [a[0], a[1], b[0], b[1], a[4], a[5], b[4], b[5]]
    }
    #[inline(always)]
    fn high_pairs(a: Lanes, b: Lanes) -> Lanes {
        [a[2], a[3], b[2], b[3], a[6], a[7], b[6], b[7]]
    }
    #[inline(always)]
    fn low_half(a: Lanes, b: Lanes) -> Lanes {
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
    }
    #[inline(always)]
    fn high_half(a: Lanes, b: Lanes) -> Lanes {
        [a[4], a[5], a[6], a[7], b[4], b[5], b[6], b[7]]
    }
    let y = [
        low(x[0], x[1]),
        high(x[0], x[1]),
        low(x[2], x[3]),
        high(x[2], x[3]),
        low(x[4], x[5]),
        high(x[4], x[5]),
        low(x[6], x[7]),
        high(x[6], x[7]),
    ];
    let z = [
        low_pairs(y[0], y[2]),
        high_pairs(y[0], y[2]),
        low_pairs(y[1], y[3]),
        high_pairs(y[1], y[3]),
        low_pairs(y[4], y[6]),
        high_pairs(y[4], y[6]),
        low_pairs(y[5], y[7]),
        high_pairs(y[5], y[7]),
    ];
    [
        low_half(z[0], z[4]),
        low_half(z[1], z[5]),
        low_half(z[2], z[6]),
        low_half(z[3], z[7]),
        high_half(z[0], z[4]),
        high_half(z[1], z[5]),
        high_half(z[2], z[6]),
        high_half(z[3], z[7]),
    ]
}

/// The range of the samples. The 4 lowest and highest levels are left out, which
/// 10-bit video signals keep for their timing. The standard allows this and the
/// whole range; ffmpeg does this, with 12 bits too.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    least: f32,
    most: f32,
}

/// The middle of the 16 bits, where a coefficient of 0 is.
const MIDDLE: f32 = 32768.0;

impl Limits {
    pub fn new(bits: u32) -> Limits {
        let level = |level: i32| (level << (16 - bits)) as f32 - MIDDLE;
        Limits { least: level(4), most: level((1 << bits) - 1 - 4) }
    }
}

/// The blocks of one plane of a slice become samples of 16 bits.
pub struct Inverse<'a> {
    pub blocks: &'a [Block],
    pub weights: &'a Weights,
    /// Beginning with the first sample of the slice.
    pub out: &'a mut [u16],
    pub stride: usize,
    /// Where in `out` each block begins.
    pub starts: &'a [usize],
    pub limits: Limits,
}

impl Kernel for Inverse<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        /// Added to a number in the middle of the range of 16 bits, this leaves it
        /// rounded in the lowest bits of the sum.
        const TO_BITS: f32 = 12_582_912.0;
        let Inverse { blocks, weights, out, stride, starts, limits: Limits { least, most } } = self;
        for (block, &start) in blocks.iter().zip(starts) {
            let columns: [Lanes; 8] = std::array::from_fn(|u| {
                std::array::from_fn(|v| f32::from(block[8 * u + v]) * weights.0[u][v])
            });
            let rows = inverse(turned(inverse(columns)));
            let Some(out) = out.get_mut(start..start + 7 * stride + 8) else { return };
            for (y, row) in rows.iter().enumerate() {
                let out: &mut [u16; 8] = (&mut out[y * stride..][..8]).try_into().expect("eight samples");
                *out = row.map(|value| {
                    let value = if value > least { value } else { least };
                    let value = if value < most { value } else { most };
                    (value + (TO_BITS + MIDDLE)).to_bits() as u16
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::header::FLAT;
    use super::*;
    use crate::avx2;

    fn numbers(seed: &mut u32, range: i32) -> i32 {
        *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        (*seed >> 8) as i32 % (2 * range + 1) - range
    }

    /// The transform as the standard has it, and its samples of 16 bits.
    fn by_definition(block: &Block, matrix: &Matrix, scale: u32) -> [f64; 64] {
        let part = |k: usize, x: usize| {
            let first = if k == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            first * ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos()
        };
        std::array::from_fn(|i| {
            let (y, x) = (i / 8, i % 8);
            let mut sum = 0.0;
            for v in 0..8 {
                for u in 0..8 {
                    let coefficient = f64::from(block[8 * u + v]) * f64::from(matrix[8 * v + u]);
                    sum += part(u, x) * part(v, y) * coefficient * f64::from(scale) / 8.0;
                }
            }
            (128.0 * (sum / 4.0 + 256.0)).clamp(256.0, f64::from(1019 << 6))
        })
    }

    #[test]
    fn each_place_comes_once_and_low_frequencies_first() {
        for (is_progressive, second) in [(true, 8), (false, 1)] {
            let places = scan(is_progressive);
            let mut sorted = *places;
            sorted.sort_unstable();
            assert!((0..64).eq(sorted));
            // To the right first in progressive pictures, down in fields.
            assert_eq!((places[0], places[1], places[63]), (0, second, 63));
        }
    }

    #[test]
    fn samples_are_those_of_the_definition() {
        let mut matrix = FLAT;
        matrix.iter_mut().enumerate().for_each(|(i, weight)| *weight = 4 + (i / 8 + i % 8) as u8 * 3);
        let mut seed = 7;
        for round in 0..300 {
            let range = [3, 40, 300][round % 3];
            let mut block = [0; 64];
            for _ in 0..1 + round % 20 {
                let place = numbers(&mut seed, 1000).unsigned_abs() as usize % 64;
                block[place] = numbers(&mut seed, range) as i16;
            }
            let scale = 1 + round as u32 % 9;
            let weights = Weights::new(&matrix, scale);
            let expected = by_definition(&block, &matrix, scale);
            let mut both = [[0u16; 8 * 11]; 2];
            for (i, out) in both.iter_mut().enumerate() {
                let kernel = Inverse {
                    blocks: &[block],
                    weights: &weights,
                    out: &mut out[2..],
                    stride: 11,
                    starts: &[0],
                    limits: Limits::new(10),
                };
                if i == 0 { kernel.run() } else { avx2::run(kernel) }
            }
            assert_eq!(both[0], both[1]);
            for (i, &expected) in expected.iter().enumerate() {
                let got = f64::from(both[0][2 + i / 8 * 11 + i % 8]);
                assert!((got - expected).abs() < 0.55, "round {round}, {i}: {got} {expected}");
            }
        }
    }

    #[test]
    fn a_flat_block_is_exact() {
        // 8 of these are one step of the transform, 2 of a sample of 10 bits.
        for dc in [-700, -8, 0, 1, 5, 700i16, 1200] {
            let mut block = [0; 64];
            block[0] = dc;
            let mut out = [0; 64];
            let weights = Weights::new(&FLAT, 2);
            let limits = Limits::new(12);
            avx2::run(Inverse { blocks: &[block], weights: &weights, out: &mut out, stride: 8, starts: &[0], limits });
            let expected = (32768 + 16 * i32::from(dc)).min(4091 << 4) as u16;
            assert_eq!(out, [expected; 64], "{dc}");
        }
    }
}
