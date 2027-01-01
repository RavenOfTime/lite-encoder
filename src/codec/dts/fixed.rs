//! The filter bank in integers, bit for bit as other decoders have it. The
//! residuals of lossless sound are added to its output, so every bit counts.
//!
//! The standard gives the filters but not how to round. The structure here is
//! the one of its clause C.3.6, taken some steps further; where it rounds, and
//! the last bits of the factors, were found by comparing with ffmpeg's output.

use std::sync::LazyLock;

use super::channels::clip;
use super::filter_64::SMOOTH_64;
use super::filters::{EXACT_32_FIXED, SMOOTH_32_FIXED};
use super::synthesis::Filter;

const QUARTER: usize = 8;

/// Factors for one step of a transform of the fourth type, in units of 2^-23:
/// `g / (2 * cos((2k + 1)pi / 4n))` for the sums, and for the differences
/// `-g / (2 * sin((2k + 1)pi / 4n))`, where `n` is the size and `g` a gain.
struct Factors<const H: usize> {
    sum: [i64; H],
    difference: [i64; H],
}

/// To 16 numbers, with a gain of 1.
const TO_16: Factors<8> = Factors {
    sum: [4_199_362, 4_240_198, 4_323_885, 4_454_708, 4_639_772, 4_890_013, 5_221_943, 5_660_703],
    difference: [
        -85_479_984, -28_585_092, -17_261_920, -12_450_076, -9_809_974, -8_158_494, -7_040_975,
        -6_245_623,
    ],
};
/// To 32 numbers, with a gain of 1.
const TO_32: Factors<16> = Factors {
    sum: [
        4_195_568, 4_205_700, 4_226_086, 4_256_977, 4_298_755, 4_351_949, 4_417_251, 4_495_537,
        4_587_901, 4_695_690, 4_820_557, 4_964_534, 5_130_115, 5_320_382, 5_539_164, 5_791_261,
    ],
    difference: [
        -170_908_480, -57_015_280, -34_264_200, -24_533_560, -19_143_224, -15_725_922,
        -13_371_208, -11_654_242, -10_350_140, -9_328_732, -8_509_474, -7_839_855, -7_284_203,
        -6_817_439, -6_421_430, -6_082_752,
    ],
};
/// To 32 numbers as the last step, with a gain of 1/4.
const LAST_32: Factors<16> = Factors {
    sum: [
        1_048_892, 1_051_425, 1_056_522, 1_064_244, 1_074_689, 1_087_987, 1_104_313, 1_123_884,
        1_146_975, 1_173_922, 1_205_139, 1_241_133, 1_282_529, 1_330_095, 1_384_791, 1_447_815,
    ],
    difference: [
        -42_727_120, -14_253_820, -8_566_050, -6_133_390, -4_785_806, -3_931_480, -3_342_802,
        -2_913_561, -2_587_535, -2_332_183, -2_127_368, -1_959_964, -1_821_051, -1_704_360,
        -1_605_358, -1_520_688,
    ],
};
/// To 64 numbers as the last step, with a gain of `sqrt(2) / 8`.
const LAST_64: Factors<32> = Factors {
    sum: [
        741_511, 741_958, 742_853, 744_199, 746_001, 748_262, 750_992, 754_197, 757_888, 762_077,
        766_777, 772_003, 777_772, 784_105, 791_021, 798_546, 806_707, 815_532, 825_054, 835_311,
        846_342, 858_193, 870_912, 884_554, 899_181, 914_860, 931_667, 949_686, 969_011, 989_747,
        1_012_012, 1_035_941,
    ],
    difference: [
        -60_420_720, -20_144_284, -12_091_426, -8_641_940, -6_726_913, -5_509_372, -4_667_404,
        -4_050_785, -3_579_983, -3_208_956, -2_909_200, -2_662_128, -2_455_101, -2_279_225,
        -2_128_058, -1_996_824, -1_881_904, -1_780_506, -1_690_442, -1_609_974, -1_537_703,
        -1_472_490, -1_413_400, -1_359_657, -1_310_613, -1_265_719, -1_224_511, -1_186_595,
        -1_151_629, -1_119_320, -1_089_412, -1_061_684,
    ],
};
/// For a transform of the third type to 16 numbers: `1 / (2 * cos((2k + 1)pi / 32))`.
const ODD_16: [i64; 8] = [
    4_214_598, 4_383_036, 4_755_871, 5_425_934, 6_611_520, 8_897_610, 14_448_934, 42_791_536,
];
/// The same to 32 numbers: `1 / (2 * cos((2k + 1)pi / 64))`.
const ODD_32: [i64; 16] = [
    4_199_362, 4_240_198, 4_323_885, 4_454_708, 4_639_772, 4_890_013, 5_221_943, 5_660_703,
    6_245_623, 7_040_975, 8_158_494, 9_809_974, 12_450_076, 17_261_920, 28_585_092, 85_479_984,
];

type Matrix = [[i32; QUARTER]; QUARTER];

/// `cos((2i + 1)(2k + 1)pi / 32)` and `cos(i(2k + 1)pi / 16)`, by `k` and then
/// by `i`, in units of 2^-23.
static COSINES: LazyLock<[Matrix; 2]> = LazyLock::new(|| {
    let matrix = |angle: fn(usize, usize) -> usize| {
        std::array::from_fn(|k| {
            std::array::from_fn(|i| {
                let angle = angle(i, k) as f64 * std::f64::consts::PI / 32.0;
                (angle.cos() * f64::from(1 << 23)).round() as i32
            })
        })
    };
    [matrix(|i, k| (2 * i + 1) * (2 * k + 1)), matrix(|i, k| 2 * i * (2 * k + 1))]
});

/// Divides by 2^`bits` and rounds.
#[inline]
fn round(value: i64, bits: u32) -> i64 {
    (value + (1 << (bits - 1))) >> bits
}

fn direct(matrix: &Matrix, input: [i32; QUARTER]) -> [i64; QUARTER] {
    std::array::from_fn(|k| {
        let products = matrix[k].iter().zip(&input).map(|(&a, &b)| i64::from(a) * i64::from(b));
        round(products.sum(), 23)
    })
}

/// The sums of each pair of numbers, and those of each number at an even place
/// with the one before it.
fn folded<const N: usize, const H: usize>(x: &[i32; N]) -> [[i32; H]; 2] {
    [
        std::array::from_fn(|i| x[2 * i] + x[2 * i + 1]),
        std::array::from_fn(|i| x[2 * i] + if i > 0 { x[2 * i - 1] } else { 0 }),
    ]
}

/// The numbers at even places, and the sums of each one at an odd place with
/// the one at the odd place before.
fn sorted<const N: usize, const H: usize>(x: &[i32; N]) -> [[i32; H]; 2] {
    [
        std::array::from_fn(|i| x[2 * i]),
        std::array::from_fn(|i| x[2 * i + 1] + if i > 0 { x[2 * i - 1] } else { 0 }),
    ]
}

/// A transform of the fourth type from one of the fourth and one of the third
/// type, each of half the size.
fn join_fourth<const H: usize, const N: usize>(
    fourth: &[i64; H],
    third: &[i64; H],
    factors: &Factors<H>,
) -> [i64; N] {
    let mut out = [0; N];
    for k in 0..H {
        out[k] = round(factors.sum[k] * (fourth[k] + third[k]), 23);
        out[N - 1 - k] = round(factors.difference[k] * (fourth[k] - third[k]), 23);
    }
    out
}

/// A transform of the third type from two of its own type of half the size.
fn join_third<const H: usize, const N: usize>(
    even: &[i64; H],
    odd: &[i64; H],
    factors: &[i64; H],
) -> [i64; N] {
    let mut out = [0; N];
    for k in 0..H {
        let odd = round(factors[k] * odd[k], 23);
        out[k] = even[k] + odd;
        out[N - 1 - k] = even[k] - odd;
    }
    out
}

fn fourth_16(x: &[i32; 16]) -> [i64; 16] {
    let [fourth, third] = &*COSINES;
    let [a, b] = folded(x);
    join_fourth(&direct(fourth, a), &direct(third, b), &TO_16)
}

fn third_16(x: &[i32; 16]) -> [i64; 16] {
    let third = &COSINES[1];
    let [even, odd] = sorted(x);
    join_third(&direct(third, even), &direct(third, odd), &ODD_16)
}

fn transform_32(x: &[i32; 32]) -> [i64; 32] {
    let [a, b] = folded(x);
    join_fourth(&fourth_16(&a), &third_16(&b), &LAST_32)
}

fn transform_64(x: &[i32; 64]) -> [i64; 64] {
    let [a, b] = folded(x);
    let [a, b]: [[i32; 32]; 2] = [a, b];
    let [c, d] = folded(&a);
    let fourth: [i64; 32] = join_fourth(&fourth_16(&c), &third_16(&d), &TO_32);
    let [even, odd] = sorted(&b);
    let third = join_third(&third_16(&even), &third_16(&odd), &ODD_32);
    join_fourth(&fourth, &third, &LAST_64)
}

/// What the filter bank of a size is made of.
pub(super) struct Bank<const N: usize> {
    transform: fn(&[i32; N]) -> [i64; N],
    exact: Vec<i32>,
    smooth: Vec<i32>,
    /// The factors of the filters are in units of 2 to the minus this.
    bits: u32,
}

/// The second half of a filter is the first one backwards, with its sign
/// changed.
fn whole(half: &[i32]) -> Vec<i32> {
    half.iter().copied().chain(half.iter().rev().map(|factor| -factor)).collect()
}

pub(super) static FOR_32: LazyLock<Bank<32>> = LazyLock::new(|| Bank {
    transform: transform_32,
    exact: whole(&EXACT_32_FIXED),
    smooth: whole(&SMOOTH_32_FIXED),
    bits: 21,
});
/// There is only one filter for 64 bands. Its factors are in units of 2^-29,
/// and the transform leaves out a gain of 2^9.
pub(super) static FOR_64: LazyLock<Bank<64>> = LazyLock::new(|| {
    let half = SMOOTH_64.map(|factor| (factor * f64::from(1 << 29)).round() as i32);
    Bank { transform: transform_64, exact: whole(&half), smooth: whole(&half), bits: 20 }
});

/// The filter bank of one channel.
pub(super) struct Synthesis<const N: usize> {
    /// What the transform gave for the last 16 times, as a ring: differences
    /// of two of its numbers in the first half, and sums in the second.
    rows: [[i32; N]; 16],
    /// Where in the ring the newest one is.
    newest: usize,
    /// The part of the next output that is known already.
    ahead: [i64; N],
}

impl<const N: usize> Synthesis<N> {
    pub(super) fn new() -> Self {
        Synthesis { rows: [[0; N]; 16], newest: 0, ahead: [0; N] }
    }

    /// Goes on as if all had been silent.
    pub(super) fn forget(&mut self) {
        *self = Synthesis::new();
    }

    /// Turns one sample of each band into `N` samples of sound with 24 bits.
    pub(super) fn run(
        &mut self,
        bank: &Bank<N>,
        bands: &[i32; N],
        filter: Filter,
        out: &mut [i32; N],
    ) {
        // Large input is made smaller, so that sums fit in 32 bits.
        let size: i64 = bands.iter().map(|&band| i64::from(band).abs()).sum();
        let numbers = if size > 1 << 22 {
            (bank.transform)(&bands.map(|band| (band + 2) >> 2)).map(|number| clip(number << 2))
        } else {
            (bank.transform)(bands).map(clip)
        };
        let half = N / 2;
        self.newest = (self.newest + 15) % 16;
        self.rows[self.newest] = std::array::from_fn(|i| match i.checked_sub(half) {
            None => numbers[i] - numbers[N - 1 - i],
            Some(i) => -(numbers[i] + numbers[N - 1 - i]),
        });
        let filter = match filter {
            Filter::Exact => &bank.exact,
            Filter::Smooth => &bank.smooth,
        };
        let mut now = [0i64; N];
        let mut next = [0i64; N];
        for (m, filter) in filter.chunks(2 * N).enumerate() {
            let (first, second) = filter.split_at(N);
            let (differences, sums) = self.rows[(self.newest + 2 * m) % 16].split_at(half);
            for i in 0..half {
                let (difference, sum) = (i64::from(differences[i]), i64::from(sums[i]));
                now[i] += i64::from(first[i]) * difference;
                now[N - 1 - i] -= i64::from(first[N - 1 - i]) * difference;
                next[i] += i64::from(second[i]) * sum;
                next[N - 1 - i] += i64::from(second[N - 1 - i]) * sum;
            }
        }
        for (i, out) in out.iter_mut().enumerate() {
            *out = clip(round(now[i], bank.bits) + self.ahead[i]);
            self.ahead[i] = round(next[i], bank.bits);
        }
    }
}
