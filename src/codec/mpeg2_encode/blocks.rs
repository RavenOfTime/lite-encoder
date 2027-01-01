//! From samples to levels and back: the transform, and which levels to send.

use super::codes::{Event, LevelCodes, Lengths};
use super::search::difference;
use crate::avx2::{self, Kernel};
use crate::codec::mpeg2::dct::Coefficients;
use crate::codec::mpeg2::tables;

/// The samples of a macroblock: 16 lines of luma, then 8 lines with Cb in the
/// left half and Cr in the right one, or 16 of them with 4:2:2. So all blocks
/// are alike.
pub type Samples = [[u8; 16]; 32];

/// The line and the column where each block begins, in the order of the stream.
pub const BLOCKS: [(usize, usize); 8] =
    [(0, 0), (0, 8), (8, 0), (8, 8), (16, 0), (16, 8), (24, 0), (24, 8)];

/// The lines of a macroblock with those of the upper field first, or back again.
/// With 4:2:0, `blocks` is 6, and chroma stays as it is, 6.1.3.
pub fn sort_lines(samples: &Samples, blocks: usize, is_back: bool, out: &mut Samples) {
    let ends = if blocks == 8 { 2 } else { 1 };
    for part in 0..ends {
        for line in 0..16 {
            let (sorted, whole) = (16 * part + line / 2 + 8 * (line % 2), 16 * part + line);
            let (to, from) = if is_back { (whole, sorted) } else { (sorted, whole) };
            out[to] = samples[from];
        }
    }
    if ends == 1 {
        out[16..].copy_from_slice(&samples[16..]);
    }
}

/// Whether neighbouring lines of what remains of luma are further apart than those of
/// the same field, so that the fields should be transformed apart.
pub fn has_fields_apart(source: &Samples, predicted: &Samples) -> bool {
    let [all, apart] = avx2::run(LineErrors { source, predicted });
    // There are 15 pairs of the ones and 14 of the others.
    14 * all > 15 * apart
}

struct LineErrors<'a> {
    source: &'a Samples,
    predicted: &'a Samples,
}

impl Kernel for LineErrors<'_> {
    type Output = [u32; 2];

    #[inline(always)]
    fn run(self) -> [u32; 2] {
        let mut rest = [[0i16; 16]; 16];
        for (y, rest) in rest.iter_mut().enumerate() {
            for (rest, (a, b)) in rest.iter_mut().zip(self.source[y].iter().zip(&self.predicted[y])) {
                *rest = i16::from(*a) - i16::from(*b);
            }
        }
        let mut sums = [0; 2];
        for (step, sum) in sums.iter_mut().enumerate() {
            for y in 0..15 - step {
                let (a, b) = (&rest[y], &rest[y + step + 1]);
                let mut all = 0;
                for x in 0..16 {
                    all += u32::from(a[x].abs_diff(b[x]));
                }
                *sum += all;
            }
        }
        sums
    }
}

/// Coefficients, 8 times too large, in the order of [`Coefficients`]: a line has
/// one horizontal frequency.
pub type Parts = [[f32; 8]; 8];

/// Transforms the differences between two macroblocks, `count` blocks. Blocks
/// where the sum of those is less than `least` are left out. Returns for each
/// block which coefficients are not below `smallest`. The one in line `y` and
/// column `x` has bit `8 * x + y`.
pub fn transform(
    source: &Samples,
    predicted: &Samples,
    count: usize,
    least: u32,
    smallest: &Parts,
    out: &mut [Parts; 8],
) -> [u64; 8] {
    avx2::run(Transform { source, predicted, count, least, smallest, out }).map(u64::from_le_bytes)
}

struct Transform<'a> {
    source: &'a Samples,
    predicted: &'a Samples,
    count: usize,
    least: u32,
    smallest: &'a Parts,
    out: &'a mut [Parts; 8],
}

impl Kernel for Transform<'_> {
    type Output = [[u8; 8]; 8];

    #[inline(always)]
    fn run(self) -> [[u8; 8]; 8] {
        let mut large = [[0; 8]; 8];
        let blocks = self.out.iter_mut().zip(&mut large).zip(BLOCKS);
        for ((out, large), at) in blocks.take(self.count) {
            let source = collected(self.source, at);
            let predicted = collected(self.predicted, at);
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
                add_large(line, &self.smallest[y], 1 << y, &mut bits);
            }
            narrow(&bits, large);
        }
        large
    }
}

/// The samples of a block one line after the other.
#[inline(always)]
fn collected(samples: &Samples, (line, column): (usize, usize)) -> [u8; 64] {
    let lines = samples[line & 24..].first_chunk::<8>().expect("eight lines from the last block on");
    if column == 0 { columns::<0>(lines) } else { columns::<8>(lines) }
}

#[inline(always)]
fn columns<const FROM: usize>(lines: &[[u8; 16]; 8]) -> [u8; 64] {
    let mut out = [0; 64];
    for (y, line) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        line.copy_from_slice(&lines[y][FROM..FROM + 8]);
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
fn add_large(line: &[f32; 8], smallest: &[f32; 8], bit: i32, bits: &mut [i32; 8]) {
    for x in 0..8 {
        bits[x] |= if line[x].abs() >= smallest[x] { bit } else { 0 };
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

/// The order that the levels of a block are sent in.
pub struct Scan {
    /// The place of each number in [`Coefficients`].
    places: [u8; 64],
    /// The number of each coefficient by its bit from [`transform`].
    numbers: [u8; 64],
}

pub static ZIGZAG: Scan = Scan::new(&tables::ZIGZAG);
pub static ALTERNATE: Scan = Scan::new(&tables::ALTERNATE);

impl Scan {
    const fn new(scan: &[u8; 64]) -> Self {
        let (mut places, mut numbers) = ([0; 64], [0; 64]);
        let mut i = 0;
        while i < 64 {
            let (row, column) = (scan[i] / 8, scan[i] % 8);
            places[i] = column * 8 + row;
            numbers[(row * 8 + column) as usize] = i as u8;
            i += 1;
        }
        Self { places, numbers }
    }
}

/// Which kind of blocks levels are for.
#[derive(Debug, Clone, Copy)]
pub struct Way {
    pub is_intra: bool,
    pub is_mpeg1: bool,
    /// What a level is multiplied by: twice the scale of MPEG-1.
    pub scale: i32,
    /// What a bit costs, in squares of the scale. Larger numbers make smaller
    /// files of less quality.
    pub price: f32,
}

/// Chooses levels: those with the least sum of the error and what they cost.
///
/// Rounding to the nearest level wastes bits. A level one smaller often has a
/// much shorter code, and a small one behind many zeros costs more than it
/// brings. What a code costs depends on the zeros before it, so each large
/// coefficient is tried as the next one after either of the two before it. More
/// of them make no difference to the size of a stream.
pub struct Chooser {
    pub codes: &'static LevelCodes,
    scan: &'static Scan,
    way: Way,
    /// The first coefficient that has a code here: 1 in intra blocks.
    first: usize,
    /// What a bit costs, in the measure of `squares`.
    price: i64,
    /// What a level stands for is this much larger, times [`ONE`].
    more: i32,
    /// What is added before the fractions of a level are cut off.
    rounding: i32,
    /// The largest level there is.
    most: i32,
    /// Coefficients of [`Parts`] that never pay if they are smaller.
    pub smallest: Parts,
    /// By the number of a coefficient: times this it is in levels, times
    /// [`ONE`].
    factors: [f32; 64],
    /// What an error of a level counts.
    squares: [i64; 64],
    /// What a level is multiplied by before 32 divides it.
    weights: [i32; 64],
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
    /// `matrix` has a weight for each coefficient, by row.
    pub fn new(way: Way, codes: &'static LevelCodes, scan: &'static Scan, matrix: &[u8; 64]) -> Self {
        let Way { is_intra, is_mpeg1, scale, price } = way;
        // By number of the coefficient.
        let weights: [i32; 64] = scan.places.map(|place| {
            let (row, column) = (place % 8, place / 8);
            i32::from(matrix[usize::from(row * 8 + column)])
        });
        // A level that is not intra stands for a half more than it says, so less
        // than that has no use. The others are rounded to the nearest, but those
        // little above a half cost more than they bring.
        let least = if is_intra { 0.55 } else { 0.85 };
        let mut smallest = [[0.0; 8]; 8];
        for (&place, weight) in scan.places.iter().zip(weights) {
            let place = usize::from(place);
            smallest[place / 8][place % 8] = least * (weight * scale) as f32 / 2.0;
        }
        let one = ONE as f32;
        Self {
            codes,
            scan,
            way,
            first: usize::from(is_intra),
            // An error of one level is `weight * scale / 16` large.
            price: (price * 256.0 * one * one) as i64,
            more: if is_intra { 0 } else { ONE / 2 },
            rounding: if is_intra { ONE / 2 } else { 0 },
            most: if is_mpeg1 { 255 } else { 2047 },
            smallest,
            factors: weights.map(|weight| 2.0 * one / (weight * scale) as f32),
            squares: weights.map(|weight| i64::from(weight * weight)),
            weights: weights.map(|weight| weight * scale),
        }
    }

    #[inline(always)]
    fn lengths(&self) -> &'static Lengths {
        &self.codes.lengths
    }

    /// Adds the levels of a block to `events`. Returns how many bits they take
    /// with the end of the block, or 0 if there are none.
    pub fn choose(&self, parts: &Parts, mut large: u64, ways: &mut Ways, events: &mut Vec<Event>) -> u32 {
        // The large ones in the order of the stream.
        let mut numbers = 0u64;
        while large != 0 {
            numbers |= 1 << self.scan.numbers[large.trailing_zeros() as usize];
            large &= large - 1;
        }
        numbers &= !0 << self.first;
        if numbers == 0 {
            return 0;
        }
        let parts = parts.as_flattened().as_array::<64>().expect("eight times eight");
        let coefficient = |number: usize| parts[usize::from(self.scan.places[number & 63] & 63)];
        let all_lengths = self.lengths();
        let Ways { costs, places, steps, sizes } = ways;
        let start = self.first as i32 - 1;
        (costs[0], costs[1]) = (NEVER, 0);
        (places[0], places[1]) = (start, start);
        // The first level of all can have a shorter code.
        let first_line = if self.first == 0 && numbers & 1 != 0 { 64 } else { 0 };
        let (mut end, mut end_at) = (0, 1);
        let mut at = 1;
        while numbers != 0 && at < 65 {
            at += 1;
            let number = numbers.trailing_zeros() as usize;
            numbers &= numbers - 1;
            let value = (coefficient(number).abs() * self.factors[number & 63]) as i32;
            let size = ((value + self.rounding) / ONE).clamp(1, self.most);
            // How much less the square of the error is than without the level.
            let square = self.squares[number & 63];
            let gain = |stands_for: i32| square * i64::from(stands_for) * i64::from(2 * value - stands_for);
            let stands_for = size * ONE + self.more;
            let gains = [gain(stands_for), if size > 1 { gain(stands_for - ONE) } else { -NEVER }];
            // The cost with the step in the lowest two bits, so that the least
            // number says both.
            let mut best = i64::MAX;
            for back in 0..2 {
                let before = at - 1 - back;
                let run = (number as i32 - places[before] - 1) as usize;
                let line = if number == 0 { first_line } else { run };
                let lengths = &all_lengths[line.min(64)];
                for less in 0..2 {
                    let length = lengths[(size - less as i32).clamp(0, 63) as usize];
                    let cost = costs[before] - gains[less] + self.price * i64::from(length);
                    best = best.min(cost << 2 | (2 * back + less) as i64);
                }
            }
            (costs[at], places[at], sizes[at]) = (best >> 2, number as i32, size);
            steps[at] = (best & 3) as u8;
            (end, end_at) = if best >> 2 < end { (best >> 2, at) } else { (end, end_at) };
        }
        // Other blocks can do without the end, if they have nothing.
        if end_at == 1 || self.first == 0 && end + self.price * i64::from(self.codes.end.length()) >= 0 {
            return 0;
        }
        let mut found = [Event::default(); 64];
        let mut from = found.len();
        let mut bits = self.codes.end.length();
        let mut at = end_at;
        while at > 1 && from > 0 {
            let step = steps[at];
            let before = at - 1 - usize::from(step >> 1);
            let size = sizes[at] - i32::from(step & 1);
            let level = if coefficient(places[at] as usize) < 0.0 { -size } else { size };
            let run = (places[at] - places[before] - 1) as usize;
            let line = if places[at] == 0 { first_line } else { run };
            bits += u32::from(all_lengths[line.min(64)][size.clamp(0, 63) as usize]);
            from -= 1;
            found[from] = Event::new(run, level);
            at = before;
        }
        events.extend_from_slice(&found[from..]);
        bits
    }

    /// Multiplies the levels of a block as a decoder does it, 7.4. Intra blocks
    /// have their DC in `out` already. Returns whether all samples of the result
    /// are the same.
    pub fn multiply(&self, events: &[Event], out: &mut Coefficients) -> bool {
        let is_other = i32::from(!self.way.is_intra);
        // One less than the number of the next one.
        let mut last = self.first as i32 - 1;
        let mut parity = i32::from(out[0]);
        for event in events {
            last += event.run() as i32 + 1;
            let level = event.level();
            let number = last as usize & 63;
            let mut value = ((2 * level.abs() + is_other) * self.weights[number]) >> 5;
            if self.way.is_mpeg1 && value > 0 {
                value = (value - 1) | 1;
            }
            let value = if level < 0 { -value.min(2048) } else { value.min(2047) };
            parity ^= value;
            out[usize::from(self.scan.places[number])] = value as i16;
        }
        if self.way.is_mpeg1 {
            return last <= 0;
        }
        if parity & 1 != 0 {
            return last <= 0;
        }
        // The last coefficient changes no sample by more than a quarter.
        if last <= 0 && out[0] & 7 == 0 {
            return true;
        }
        out[63] ^= 1;
        false
    }
}
