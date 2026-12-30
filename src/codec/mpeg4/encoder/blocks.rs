//! From samples to levels and back: the transform, and which levels to send.

use super::codes::{Event, Lengths};
use super::search::difference;
use crate::avx2::{self, Kernel};
use crate::codec::mpeg2::dct::Coefficients;
use crate::codec::mpeg4::tables::SCANS;

/// The samples of a macroblock: 16 lines of 16 of luma, then 8 of 8 of Cb, and
/// as many of Cr.
pub type Samples = [u8; 384];

/// Where each of the six blocks begins in [`Samples`], and how far it is from
/// one of its lines to the next.
pub const BLOCKS: [(usize, usize); 6] = [(0, 16), (8, 16), (128, 16), (136, 16), (256, 8), (320, 8)];

/// Coefficients, 8 times too large, in the order of [`Coefficients`].
pub type Parts = [[f32; 8]; 8];

/// Transforms the differences between two macroblocks. Blocks where the sum of
/// those is less than `least` are left out. Returns for each block which
/// coefficients are at least as large as a level. The one in line `y` and column
/// `x` has bit `8 * x + y`.
pub fn transform(
    source: &Samples,
    predicted: &Samples,
    least: u32,
    scale: i32,
    out: &mut [Parts; 6],
) -> [u64; 6] {
    // Coefficients below the size of a level never pay: the lowest one stands for
    // one and a half.
    let smallest = (16 * scale) as f32;
    avx2::run(Transform { source, predicted, least, smallest, out }).map(u64::from_le_bytes)
}

struct Transform<'a> {
    source: &'a Samples,
    predicted: &'a Samples,
    least: u32,
    smallest: f32,
    out: &'a mut [Parts; 6],
}

impl Kernel for Transform<'_> {
    type Output = [[u8; 8]; 6];

    #[inline(always)]
    fn run(self) -> [[u8; 8]; 6] {
        let mut large = [[0; 8]; 6];
        for (block, (out, large)) in self.out.iter_mut().zip(&mut large).enumerate() {
            let source = collected(self.source, block);
            let predicted = collected(self.predicted, block);
            let mut sum = 0;
            for (a, b) in source.as_chunks::<32>().0.iter().zip(predicted.as_chunks().0) {
                sum += difference(a, b);
                // Otherwise the compiler adds up column by column.
                std::hint::black_box(());
            }
            if sum < self.least {
                continue;
            }
            let mut samples = [[0.0; 8]; 8];
            for (y, samples) in samples.iter_mut().enumerate() {
                subtract(&source.as_chunks().0[y], &predicted.as_chunks().0[y], samples);
            }
            *out = pass(&turned(&pass(&samples)));
            let mut bits = [0; 8];
            for (y, line) in out.iter().enumerate() {
                add_large(line, self.smallest, 1 << y, &mut bits);
            }
            narrow(&bits, large);
        }
        large
    }
}

/// The samples of a block one line after the other.
#[inline(always)]
fn collected(samples: &Samples, block: usize) -> [u8; 64] {
    let samples = &samples[BLOCKS[block].0..];
    if block < 4 { lines::<16>(samples) } else { lines::<8>(samples) }
}

#[inline(always)]
fn lines<const STEP: usize>(samples: &[u8]) -> [u8; 64] {
    // Saves a check for each line.
    let samples = &samples[..7 * STEP + 8];
    let mut out = [0; 64];
    for (y, line) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        line.copy_from_slice(&samples[y * STEP..][..8]);
    }
    out
}

#[inline(always)]
fn subtract(a: &[u8; 8], b: &[u8; 8], out: &mut [f32; 8]) {
    for x in 0..8 {
        out[x] = f32::from(i16::from(a[x]) - i16::from(b[x]));
    }
}

/// Sets `bit` wherever a coefficient is not below `smallest`.
#[inline(always)]
fn add_large(line: &[f32; 8], smallest: f32, bit: i32, bits: &mut [i32; 8]) {
    for x in 0..8 {
        bits[x] |= if line[x].abs() >= smallest { bit } else { 0 };
    }
}

#[inline(always)]
fn narrow(bits: &[i32; 8], out: &mut [u8; 8]) {
    for x in 0..8 {
        out[x] = bits[x] as u8;
    }
}

/// The cosine of `n` sixteenths of a half turn times the root of two, as the
/// inverse transform has them.
const C: [f32; 8] = [
    std::f32::consts::SQRT_2,
    1.387_039_9,
    1.306_563,
    1.175_875_5,
    1.0,
    0.785_694_96,
    0.541_196_1,
    0.275_899_38,
];

/// Transforms eight columns of eight. Samples as far above the middle as others
/// are below it have the same factors but for the sign.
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
        let sums = [x[0] + x[7], x[1] + x[6], x[2] + x[5], x[3] + x[4]];
        let [a, b, c, d] = [x[0] - x[7], x[1] - x[6], x[2] - x[5], x[3] - x[4]];
        let (outer, inner) = (sums[0] + sums[3], sums[1] + sums[2]);
        let (outer_less, inner_less) = (sums[0] - sums[3], sums[1] - sums[2]);
        out[0][i] = outer + inner;
        out[1][i] = (a * C[1] + b * C[3]) + (c * C[5] + d * C[7]);
        out[2][i] = outer_less * C[2] + inner_less * C[6];
        out[3][i] = (a * C[3] - b * C[7]) - (c * C[1] + d * C[5]);
        out[4][i] = outer - inner;
        out[5][i] = (a * C[5] - b * C[1]) + (c * C[7] + d * C[3]);
        out[6][i] = outer_less * C[6] - inner_less * C[2];
        out[7][i] = (a * C[7] - b * C[5]) + (c * C[3] - d * C[1]);
    }
    out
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

/// The number in zigzag order of each coefficient, by its bit from [`transform`].
static NUMBERS: [u8; 64] = {
    let mut numbers = [0; 64];
    let mut i = 0;
    while i < 64 {
        let place = SCANS.zigzag[i] as usize;
        numbers[8 * (place % 8) + place / 8] = i as u8;
        i += 1;
    }
    numbers
};

/// Chooses levels: those with the least sum of the error and what they cost.
///
/// Rounding to the nearest level wastes bits. A level one smaller often has a
/// much shorter code, and a small one behind many zeros costs more than it
/// brings. What a code costs depends on the zeros before it, so each large
/// coefficient is tried as the next one after either of the two before it. More
/// of them make no difference to the size of a stream.
pub struct Chooser {
    lengths: &'static Lengths,
    /// The first coefficient that has a code here: 1 in intra blocks.
    first: usize,
    /// What a bit costs, in squared levels times [`ONE`] twice.
    price: i64,
    /// What a level stands for is this much larger, times [`ONE`].
    more: i32,
    /// A coefficient of [`Parts`] times this is in levels, times [`ONE`].
    factor: f32,
}

/// Levels are counted in parts of this size, so that everything is a whole
/// number.
const ONE: i32 = 256;

/// More than anything costs, but far from the end of the numbers.
const NEVER: i64 = 1 << 56;

/// The cheapest way to each large coefficient if more follow. The second entry is
/// the start of the block, and the first one is there so that each has two before
/// it. What was in it before does not matter.
pub struct Ways {
    costs: [i64; 66],
    /// The number of the coefficient.
    places: [i32; 66],
    /// Its size in levels.
    sizes: [i32; 66],
    /// Whether the last but one is before it and not the last one, times 2, and
    /// whether its level is one smaller.
    steps: [u8; 66],
}

impl Default for Ways {
    fn default() -> Self {
        Self { costs: [0; 66], places: [0; 66], sizes: [0; 66], steps: [0; 66] }
    }
}

impl Chooser {
    pub fn new(lengths: &'static Lengths, first: usize, scale: i32, price: f32) -> Self {
        let lost = if scale % 2 == 0 { 0.5 / scale as f32 } else { 0.0 };
        let one = ONE as f32;
        Self {
            lengths,
            first,
            price: (price * one * one) as i64,
            more: ((0.5 - lost) * one).round() as i32,
            factor: one / (16 * scale) as f32,
        }
    }

    /// Adds the levels of a block to `events`. Returns whether there are any.
    pub fn choose(
        &self,
        parts: &Parts,
        mut large: u64,
        ways: &mut Ways,
        events: &mut Vec<Event>,
    ) -> bool {
        // The large ones in zigzag order.
        let mut numbers = 0u64;
        while large != 0 {
            numbers |= 1 << NUMBERS[large.trailing_zeros() as usize];
            large &= large - 1;
        }
        numbers &= !0 << self.first;
        if numbers == 0 {
            return false;
        }
        let parts = parts.as_flattened().as_array::<64>().expect("eight times eight");
        let coefficient = |number: usize| parts[usize::from(SCANS.zigzag[number & 63] & 63)];
        let Ways { costs, places, steps, sizes } = ways;
        let start = self.first as i32 - 1;
        (costs[0], costs[1]) = (NEVER, 0);
        (places[0], places[1]) = (start, start);
        // The cost with the step in the lowest two bits, so that the least number
        // says both.
        let (mut end, mut end_at) = (0, 1);
        let mut at = 1;
        while numbers != 0 && at < 65 {
            at += 1;
            let number = numbers.trailing_zeros() as i32;
            numbers &= numbers - 1;
            let value = (coefficient(number as usize).abs() * self.factor) as i32;
            let size = value / ONE;
            // How much less the square of the error is than without the level.
            let gain = |stands_for: i32| i64::from(stands_for) * i64::from(2 * value - stands_for);
            let stands_for = size * ONE + self.more;
            let gains = [gain(stands_for), if size > 1 { gain(stands_for - ONE) } else { -NEVER }];
            let (mut best, mut last) = (i64::MAX, i64::MAX);
            for back in 0..2 {
                let before = at - 1 - back;
                let run = number - places[before] - 1;
                let lengths = &self.lengths[run as usize & 63];
                for less in 0..2 {
                    let [more, end] = lengths[(size - less as i32).clamp(0, 63) as usize];
                    let cost = costs[before] - gains[less];
                    let step = (2 * back + less) as i64;
                    best = best.min((cost + self.price * i64::from(more)) << 2 | step);
                    last = last.min((cost + self.price * i64::from(end)) << 2 | step);
                }
            }
            (costs[at], places[at], sizes[at]) = (best >> 2, number, size);
            steps[at] = (best & 3) as u8;
            (end, end_at) = if last < end { (last, at) } else { (end, end_at) };
        }
        if end_at == 1 {
            return false;
        }
        let mut found = [Event::default(); 64];
        let mut from = found.len();
        let (mut at, mut step) = (end_at, (end & 3) as u8);
        while at > 1 && from > 0 {
            let before = at - 1 - usize::from(step >> 1);
            let size = sizes[at] - i32::from(step & 1);
            let level = if coefficient(places[at] as usize) < 0.0 { -size } else { size };
            let run = (places[at] - places[before] - 1) as usize;
            from -= 1;
            found[from] = Event::new(from == 63, run, level);
            (at, step) = (before, steps[before]);
        }
        events.extend_from_slice(&found[from..]);
        true
    }
}

/// Multiplies the levels of a block, 7.3.4.2. Returns whether there is nothing
/// but the first coefficient.
pub fn multiply(events: &[Event], first: usize, scale: i32, out: &mut Coefficients) -> bool {
    let mut number = first;
    for event in events {
        number += event.run();
        let level = event.level();
        let size = (2 * level.abs() + 1) * scale - i32::from(scale % 2 == 0);
        let value = size * level.signum();
        out[usize::from(SCANS.zigzag[number & 63])] = value.clamp(-2048, 2047) as i16;
        number += 1;
    }
    number <= 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mpeg2::dct::{put_blocks, Place};
    use crate::codec::mpeg4::encoder::codes::{length, OTHER_EVENTS, OTHER_LENGTHS};

    fn noise(mut state: u32, range: u32) -> Samples {
        std::array::from_fn(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (128 - range / 2 + (state >> 8) % range) as u8
        })
    }

    #[test]
    fn transformed_there_and_back_gives_the_same() {
        let (source, predicted) = (noise(1, 200), noise(2, 200));
        let mut parts = [[[0.0; 8]; 8]; 6];
        let large = transform(&source, &predicted, 0, 1, &mut parts);
        let mut coefficients = [[0; 64]; 6];
        for (i, (block, large)) in coefficients.iter_mut().zip(large).enumerate() {
            for (place, out) in block.iter_mut().enumerate() {
                let (x, y) = (place % 8, place / 8);
                let value = parts[i][y][x];
                assert_eq!(large >> (8 * x + y) & 1 != 0, value.abs() >= 16.0);
                *out = (value / 8.0).round() as i16;
            }
        }
        let mut result = predicted;
        let places: [Place; 6] = std::array::from_fn(|block| {
            let (at, step) = BLOCKS[block];
            Place { block, plane: 0, at, step }
        });
        put_blocks::<false>(&mut coefficients, &places, &mut [&mut result, &mut [], &mut []]);
        for (got, expected) in result.iter().zip(&source) {
            assert!(got.abs_diff(*expected) <= 1);
        }
    }

    #[test]
    fn blocks_with_small_differences_are_left_out() {
        let mut source = [100; 384];
        // 64 differences of one are not enough here, but 65 are.
        for (at, step) in BLOCKS {
            (0..8).for_each(|y| source[at + y * step..][..8].fill(101));
        }
        for block in [1, 5] {
            source[BLOCKS[block].0] += 1;
        }
        let mut parts = [[[0.0; 8]; 8]; 6];
        let large = transform(&source, &[100; 384], 65, 1, &mut parts);
        for (block, large) in large.into_iter().enumerate() {
            assert_eq!(large != 0, block == 1 || block == 5);
        }
    }

    /// Against all ways there are of choosing the levels of a few coefficients.
    #[test]
    fn the_cheapest_levels_are_chosen() {
        const LEVEL: f32 = 16.0 * 5.0;
        let chooser = Chooser::new(&OTHER_LENGTHS, 0, 5, 0.2);
        let mut state = 5u32;
        let mut random = move |below: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % below
        };
        for _ in 0..300 {
            let mut parts = [[0.0; 8]; 8];
            let mut large = 0;
            let mut places = Vec::new();
            for _ in 0..1 + random(5) {
                let number = random(20) as usize;
                let place = usize::from(SCANS.zigzag[number]);
                let sign = if random(2) == 0 { -1.0 } else { 1.0 };
                parts[place / 8][place % 8] = sign * LEVEL * (1.0 + random(300) as f32 / 100.0);
                large |= 1 << (8 * (place % 8) + place / 8);
                places.push(number);
            }
            places.sort_unstable();
            places.dedup();
            let price = |levels: &[i32]| -> f32 {
                let coded: Vec<_> = (0..levels.len()).filter(|&i| levels[i] > 0).collect();
                let (mut sum, mut next) = (0.0, 0);
                for (i, &level) in levels.iter().enumerate() {
                    let place = usize::from(SCANS.zigzag[places[i]]);
                    let value = parts[place / 8][place % 8].abs() / LEVEL;
                    if level == 0 {
                        sum += value * value;
                        continue;
                    }
                    let error = value - level as f32 - 0.5;
                    let codes = OTHER_EVENTS.after(Some(&i) == coded.last(), places[i] - next);
                    sum += error * error + 0.2 * length(codes, level) as f32;
                    next = places[i] + 1;
                }
                sum
            };
            let mut least = f32::MAX;
            for ways in 0..5usize.pow(places.len() as u32) {
                let levels: Vec<i32> =
                    (0..places.len()).map(|i| (ways / 5usize.pow(i as u32) % 5) as i32).collect();
                // At the end any number of them can be left out.
                let end = levels.iter().rposition(|&level| level != 0).map_or(0, |last| last + 1);
                let is_near = |levels: &[i32]| levels.iter().any(|&level| level != 0);
                if levels[..end].windows(2).all(is_near) {
                    least = least.min(price(&levels));
                }
            }
            let mut events = Vec::new();
            chooser.choose(&parts, large, &mut Ways::default(), &mut events);
            let (mut levels, mut number) = (vec![0; places.len()], 0);
            for event in &events {
                number += event.run();
                levels[places.iter().position(|&place| place == number).unwrap()] = event.level().abs();
                number += 1;
            }
            // Whole numbers are not quite as exact.
            assert!(price(&levels) <= least + 0.05, "{} for {least}", price(&levels));
            assert_eq!(events.iter().filter(|event| event.is_last()).count(), usize::from(!events.is_empty()));
        }
    }
}
