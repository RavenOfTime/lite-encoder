//! The inverse transform: ITU-T H.262, 7.5 and Annex A.
//!
//! # Which rounding
//!
//! The recommendation does not say how to compute it, only how far a decoder
//! may be off. So each decoder has its own, encoders as well, and they differ
//! by one here and there. The result here is the integer nearest to the exact
//! transform, unless that is within a ten-thousandth of the middle between two.
//! Whatever an encoder has used, it was made to be close to the exact one too,
//! so this is what keeps the differences small that add up from one predicted
//! picture to the next.
//!
//! Exact halves would need a rule, but hardly any exist: they come from blocks
//! with nothing but a DC. MPEG-2 changes the last coefficient of those that
//! have an even one, and MPEG-1 makes every level odd.
//!
//! It is computed with 32-bit floating point numbers. The input has 12 bits,
//! which leaves 12 for the fractions. Integers with that many would have to be
//! twice as wide for the products. Rust does each operation exactly as written
//! on every machine, so the result is the same everywhere.

use crate::avx2::{self, Kernel};

/// The coefficients of a block. The first eight are those of the left column,
/// from the lowest to the highest vertical frequency: columns are lines here,
/// because that saves turning the block around twice.
pub type Coefficients = [i16; 64];

/// What becomes of the result of a block.
#[derive(Debug, Clone, Copy, Default)]
pub struct Place {
    /// Which of the coefficients.
    pub block: usize,
    pub plane: usize,
    /// Where its first sample is, and how far it is to the next line.
    pub at: usize,
    pub step: usize,
}

/// Which coefficients of a block can be anything but 0. The last one, of the
/// highest frequency each way, always can.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Shape {
    /// Those of the lowest four frequencies each way. That is more than half of
    /// all blocks.
    Small,
    /// Those of the lowest four frequencies across.
    Tall,
    /// Those of the lowest four frequencies down.
    Wide,
    #[default]
    Any,
}

impl Shape {
    /// `places` are those of all coefficients but the last one, one over the
    /// other.
    #[inline(always)]
    pub fn reaching(places: u8) -> Self {
        match (places & 0b100_000 != 0, places & 0b100 != 0) {
            (false, false) => Self::Small,
            (false, true) => Self::Tall,
            (true, false) => Self::Wide,
            (true, true) => Self::Any,
        }
    }
}

/// Where a block goes, with or without its shape.
pub trait Shaped: Copy {
    fn parts(self) -> (Place, Shape);
}

impl Shaped for Place {
    #[inline(always)]
    fn parts(self) -> (Place, Shape) {
        (self, Shape::Any)
    }
}

impl Shaped for (Place, Shape) {
    #[inline(always)]
    fn parts(self) -> (Place, Shape) {
        self
    }
}

/// Transforms blocks and sets them (`IS_INTRA`) or adds them to what is there.
/// Leaves the coefficients all 0.
pub fn put_blocks<const IS_INTRA: bool>(
    coefficients: &mut [Coefficients],
    places: &[impl Shaped],
    planes: &mut [&mut [u8]; 3],
) {
    avx2::run(PutBlocks::<_, IS_INTRA> { coefficients, places, planes });
}

/// Sets a block to one value or adds it, for a transform of which only that is
/// left.
#[inline]
pub fn put_flat(samples: &mut [u8], step: usize, value: i32, is_intra: bool) {
    // Adding or subtracting, whichever of the two is 0, is one instruction for
    // a whole line.
    let more = value.clamp(0, 255) as u8;
    let less = (-value).clamp(0, 255) as u8;
    for y in 0..8 {
        let line = line_of(samples, y, step);
        if is_intra {
            line.fill(more);
        } else {
            for sample in line {
                *sample = sample.saturating_add(more).saturating_sub(less);
            }
        }
    }
}

/// Line `y` of a block of eight by eight.
///
/// Small numbers cannot overflow when they are added as large ones. So there is
/// only one check left to make for a line.
#[inline(always)]
fn line_of(samples: &mut [u8], y: usize, step: usize) -> &mut [u8; 8] {
    let at = (y as u32 * step as u32) as usize;
    samples[at..at + 8].as_mut_array().expect("it was cut to this length")
}

struct PutBlocks<'a, 'b, P, const IS_INTRA: bool> {
    coefficients: &'a mut [Coefficients],
    places: &'a [P],
    planes: &'a mut [&'b mut [u8]; 3],
}

impl<P: Shaped, const IS_INTRA: bool> Kernel for PutBlocks<'_, '_, P, IS_INTRA> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let factors = std::hint::black_box(&FACTORS);
        for place in self.places {
            let (place, shape) = place.parts();
            let block = &mut self.coefficients[place.block];
            let result = match shape {
                Shape::Small => inverse_of_low::<4, 4>(block, factors),
                Shape::Tall => inverse_of_low::<4, 8>(block, factors),
                Shape::Wide => inverse_of_low::<8, 4>(block, factors),
                Shape::Any => inverse(block),
            };
            *block = [0; 64];
            let to = &mut self.planes[place.plane][place.at..];
            for (y, new) in result.as_chunks::<8>().0.iter().enumerate() {
                put_line::<IS_INTRA>(line_of(to, y, place.step), new);
            }
        }
    }
}

#[inline(always)]
fn put_line<const IS_INTRA: bool>(line: &mut [u8; 8], new: &[i16; 8]) {
    for (sample, &new) in line.iter_mut().zip(new) {
        let old = if IS_INTRA { 0 } else { i16::from(*sample) };
        *sample = (old + new).clamp(0, 255) as u8;
    }
}

/// Half the cosine of `n` sixteenths of a half turn, divided by that of four.
/// Dividing all by the same leaves nothing to multiply the DC with. Two
/// passes make a factor of 8 out of it.
const C: [f32; 8] = {
    // cos(n * pi / 16) * sqrt(2).
    [
        std::f32::consts::SQRT_2,
        1.387_039_9,
        1.306_563,
        1.175_875_5,
        1.0,
        0.785_694_96,
        0.541_196_1,
        0.275_899_38,
    ]
};

/// Transforms eight columns of eight.
///
/// Even frequencies are the same above and below the middle, odd ones have the
/// opposite sign. So half of the sums are enough.
#[inline(always)]
fn pass(input: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut out = [[0.0; 8]; 8];
    for i in 0..8 {
        let x: [f32; 8] = [
            input[0][i],
            input[1][i],
            input[2][i],
            input[3][i],
            input[4][i],
            input[5][i],
            input[6][i],
            input[7][i],
        ];
        let (sum, difference) = (x[0] + x[4], x[0] - x[4]);
        let (outer, inner) = (x[2] * C[2] + x[6] * C[6], x[2] * C[6] - x[6] * C[2]);
        let even = [sum + outer, difference + inner, difference - inner, sum - outer];
        let odd = [
            (x[1] * C[1] + x[3] * C[3]) + (x[5] * C[5] + x[7] * C[7]),
            (x[1] * C[3] - x[3] * C[7]) - (x[5] * C[1] + x[7] * C[5]),
            (x[1] * C[5] - x[3] * C[1]) + (x[5] * C[7] + x[7] * C[3]),
            (x[1] * C[7] - x[3] * C[5]) + (x[5] * C[3] - x[7] * C[1]),
        ];
        out[0][i] = even[0] + odd[0];
        out[1][i] = even[1] + odd[1];
        out[2][i] = even[2] + odd[2];
        out[3][i] = even[3] + odd[3];
        out[4][i] = even[3] - odd[3];
        out[5][i] = even[2] - odd[2];
        out[6][i] = even[1] - odd[1];
        out[7][i] = even[0] - odd[0];
    }
    out
}

/// The samples of a block, line by line. They fit 16 bits: the eight factors of
/// one direction add up to less than 3.9, and coefficients have 12 bits.
#[inline(always)]
fn inverse(coefficients: &Coefficients) -> [i16; 64] {
    // All 64 in one loop. The compiler takes a loop over eight apart, and then
    // converts them one by one.
    let mut input = [0.0; 64];
    for (out, &value) in input.iter_mut().zip(coefficients) {
        *out = f32::from(value);
    }
    let input = input.as_chunks::<8>().0.as_array().expect("8 times 8 is 64");
    // The first pass goes across: `input[u]` has all coefficients of the
    // horizontal frequency `u`, one for each vertical frequency.
    rounded(&pass(&turned(&pass(input))))
}

/// What the coefficients of each horizontal frequency are multiplied by for
/// each column.
///
/// This goes to [`inverse_of_low`] through a reference that the compiler can't
/// see through. If it knew the numbers it would save multiplications with
/// equal ones, and spend twice as much on moving the results to their places.
struct Factors([[f32; 8]; 8]);

static FACTORS: Factors = Factors([
    [1.0; 8],
    [C[1], C[3], C[5], C[7], -C[7], -C[5], -C[3], -C[1]],
    [C[2], C[6], -C[6], -C[2], -C[2], -C[6], C[6], C[2]],
    [C[3], -C[7], -C[1], -C[5], C[5], C[1], C[7], -C[3]],
    [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
    [C[5], -C[1], C[7], C[3], -C[3], -C[7], C[1], -C[5]],
    [C[6], -C[2], C[2], -C[6], -C[6], C[2], -C[2], C[6]],
    [C[7], -C[5], C[3], -C[1], C[1], -C[3], C[5], -C[7]],
]);

/// [`inverse`] for coefficients that are all 0 but those of the lowest `ACROSS`
/// and `DOWN` frequencies, each 4 or 8, and maybe the last one. It does the same
/// sums in the same order and only leaves out zeros, so the result is the same
/// to the last bit.
#[inline(always)]
fn inverse_of_low<const ACROSS: usize, const DOWN: usize>(
    coefficients: &Coefficients,
    Factors(factors): &Factors,
) -> [i16; 64] {
    let mut input = [[0.0; DOWN]; ACROSS];
    for (u, input) in input.iter_mut().enumerate() {
        for (v, input) in input.iter_mut().enumerate() {
            *input = f32::from(coefficients[8 * u + v]);
        }
    }
    // From memory each number can go to a whole register at once.
    let input = &*std::hint::black_box(&mut input);
    let last = f32::from(coefficients[63]);
    // Each vertical frequency on its own, for all columns at once. That saves
    // turning the block around.
    let mut lines = [[0.0; 8]; 8];
    for v in 0..DOWN {
        for x in 0..8 {
            let product = |u: usize| input[u][v] * factors[u][x];
            let (mut even, mut odd) = (input[0][v], product(1) + product(3));
            if ACROSS == 8 {
                even = (even + product(4)) + (product(2) + product(6));
                odd += product(5) + product(7);
            } else {
                even += product(2);
            }
            lines[v][x] = even + odd;
        }
    }
    // The last coefficient is the highest frequency each way.
    if ACROSS == 4 || DOWN == 4 {
        for x in 0..8 {
            lines[7][x] = match (ACROSS, DOWN) {
                (4, 8) => {
                    let product = |u: usize| input[u][7] * factors[u][x];
                    let odd = (product(1) + product(3)) + last * factors[7][x];
                    (input[0][7] + product(2)) + odd
                }
                _ => last * factors[7][x],
            };
        }
    }
    rounded(&if DOWN == 8 { pass(&lines) } else { pass_of_low(&lines) })
}

/// [`pass`] for frequencies 0 to 3 and 7 only.
#[inline(always)]
fn pass_of_low(input: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut out = [[0.0; 8]; 8];
    for i in 0..8 {
        let x = [input[0][i], input[1][i], input[2][i], input[3][i]];
        let last = input[7][i];
        let (outer, inner) = (x[2] * C[2], x[2] * C[6]);
        let even = [x[0] + outer, x[0] + inner, x[0] - inner, x[0] - outer];
        let odd = [
            (x[1] * C[1] + x[3] * C[3]) + last * C[7],
            (x[1] * C[3] - x[3] * C[7]) - last * C[5],
            (x[1] * C[5] - x[3] * C[1]) + last * C[3],
            (x[1] * C[7] - x[3] * C[5]) - last * C[1],
        ];
        out[0][i] = even[0] + odd[0];
        out[1][i] = even[1] + odd[1];
        out[2][i] = even[2] + odd[2];
        out[3][i] = even[3] + odd[3];
        out[4][i] = even[3] - odd[3];
        out[5][i] = even[2] - odd[2];
        out[6][i] = even[1] - odd[1];
        out[7][i] = even[0] - odd[0];
    }
    out
}

#[inline(always)]
fn rounded(result: &[[f32; 8]; 8]) -> [i16; 64] {
    let mut samples = [0; 64];
    for (out, &value) in samples.iter_mut().zip(result.as_flattened()) {
        *out = nearest_eighth(value) as i16;
    }
    samples
}

/// The integer nearest to an eighth of `value`, which is between -2^23 and 2^23.
///
/// A 32-bit float as large as this constant has 2^3 as its last binary place, so
/// what is below that is rounded away by the addition.
#[inline(always)]
fn nearest_eighth(value: f32) -> i32 {
    // 2^26 + 2^25.
    const LARGE: f32 = 100_663_296.0;
    (value + LARGE).to_bits() as i32 - LARGE.to_bits() as i32
}

/// Rows and columns exchanged.
#[inline(always)]
fn turned(block: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut out = [[0.0; 8]; 8];
    for i in 0..8 {
        for (j, out) in out.iter_mut().enumerate() {
            out[i] = block[i][j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, clause 7.5, with as many digits as there are.
    fn exact(coefficients: &Coefficients) -> [f64; 64] {
        let cosine = |n: usize, k: usize| {
            let scale = if k == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            scale / 2.0 * ((2 * n + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos()
        };
        let mut across = [0.0; 64];
        for x in 0..8 {
            for v in 0..8 {
                across[8 * v + x] =
                    (0..8).map(|u| f64::from(coefficients[8 * u + v]) * cosine(x, u)).sum();
            }
        }
        std::array::from_fn(|i| (0..8).map(|v| across[8 * v + i % 8] * cosine(i / 8, v)).sum())
    }

    /// The coefficients of a block of samples, rounded.
    fn forward(samples: &[i32; 64]) -> Coefficients {
        let cosine = |n: usize, k: usize| {
            let scale = if k == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            scale / 2.0 * ((2 * n + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos()
        };
        std::array::from_fn(|i| {
            let (u, v) = (i / 8, i % 8);
            let sum: f64 = (0..64)
                .map(|n| f64::from(samples[n]) * cosine(n % 8, u) * cosine(n / 8, v))
                .sum();
            sum.round().clamp(-2048.0, 2047.0) as i16
        })
    }

    /// The random numbers of IEEE 1180, evenly from `-low` to `high`.
    struct Random(u32);

    impl Random {
        fn next(&mut self, low: i32, high: i32) -> i32 {
            self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let x = f64::from(self.0 & 0x7fff_fffe) / f64::from(0x7fff_ffffu32);
            (x * f64::from(low + high + 1)) as i32 - low
        }
    }

    /// The test of IEEE 1180 and ISO/IEC 23002-1, which Annex A asks for. It
    /// allows a mean square error of 0.06 a sample and 0.02 altogether, a mean
    /// error of 0.015 and 0.0015, and no error above 1.
    #[test]
    fn as_exact_as_annex_a_wants_and_more() {
        const BLOCKS: usize = 500;
        for (low, high) in [(256, 255), (5, 5), (300, 300), (384, 383), (512, 511)] {
            for sign in [1, -1] {
                let mut random = Random(1);
                let mut different = 0;
                for _ in 0..BLOCKS {
                    let samples = std::array::from_fn(|_| sign * random.next(low, high));
                    let coefficients = forward(&samples);
                    let expected = exact(&coefficients);
                    for (got, exact) in inverse(&coefficients).into_iter().zip(expected) {
                        assert!((f64::from(got) - exact).abs() < 0.5001, "{got} for {exact}");
                        different += usize::from(f64::from(got) != exact.round());
                    }
                }
                // One sample in 10,000.
                assert!(different <= BLOCKS * 64 / 10_000, "{different}");
            }
        }
        assert_eq!(inverse(&[0; 64]), [0; 64]);
    }

    /// The short ways give the same, whatever the last coefficient is.
    #[test]
    fn blocks_of_low_frequencies_take_a_short_way() {
        let mut random = Random(3);
        for number in 0..3000 {
            let size = [2, 30, 2047][number % 3];
            let (across, down) = [(4, 4), (4, 8), (8, 4)][number / 3 % 3];
            let mut block = [0; 64];
            let mut places = 0;
            for i in (0..63).filter(|i| i / 8 < across && i % 8 < down) {
                block[i] = random.next(size, size) as i16;
                places |= i as u8;
            }
            block[63] = (number / 9 % 2) as i16;
            let (shape, result) = match (across, down) {
                (4, 4) => (Shape::Small, inverse_of_low::<4, 4>(&block, &FACTORS)),
                (4, _) => (Shape::Tall, inverse_of_low::<4, 8>(&block, &FACTORS)),
                _ => (Shape::Wide, inverse_of_low::<8, 4>(&block, &FACTORS)),
            };
            assert_eq!(result, inverse(&block), "{block:?}");
            assert_eq!(Shape::reaching(places), shape);
        }
        assert_eq!(Shape::reaching(0b111_111), Shape::Any);
    }

    #[test]
    fn results_are_set_or_added_and_the_coefficients_are_used_up() {
        let mut random = Random(7);
        for _ in 0..50 {
            let block: Coefficients =
                std::array::from_fn(|i| if i % 5 == 0 { random.next(300, 300) as i16 } else { 0 });
            let new = inverse(&block);
            let before: Vec<u8> = (0..400).map(|_| random.next(0, 255) as u8).collect();
            let places = [Place { block: 1, plane: 2, at: 21, step: 40 }];
            for is_intra in [true, false] {
                let mut samples = before.clone();
                let mut coefficients = [[0; 64], block];
                let mut planes = [&mut [][..], &mut [][..], &mut samples[..]];
                if is_intra {
                    put_blocks::<true>(&mut coefficients, &places, &mut planes);
                } else {
                    put_blocks::<false>(&mut coefficients, &places, &mut planes);
                }
                assert_eq!(coefficients, [[0; 64]; 2]);
                for (i, &old) in before.iter().enumerate() {
                    let (x, y) = ((i + 19) % 40, (i + 19) / 40);
                    let expected = if i >= 21 && x < 8 && y - 1 < 8 {
                        let old = if is_intra { 0 } else { i16::from(old) };
                        (old + new[8 * (y - 1) + x]).clamp(0, 255) as u8
                    } else {
                        old
                    };
                    assert_eq!(samples[i], expected, "{i}");
                }
            }
        }
    }
}
