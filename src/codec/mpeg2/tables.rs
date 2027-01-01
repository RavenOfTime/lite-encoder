//! The code tables of ITU-T H.262, Annex B, and the numbers of clause 7.
//!
//! Codes are written as the recommendation prints them, so that they can be
//! compared with it. [`Codes`] and [`CoefficientCodes`] make look-up tables of
//! them when the crate is compiled.

/// A table that gives the value and the length of the code that some bits
/// begin with. `BITS` is the length of the longest code, `SIZE` 2 to its power.
pub struct Codes<const SIZE: usize> {
    /// The value, and the length in the low four bits. 0 if there is no code.
    entries: [u16; SIZE],
}

impl<const SIZE: usize> Codes<SIZE> {
    /// How many bits [`Self::find`] looks at.
    pub const BITS: u32 = SIZE.trailing_zeros();

    /// The codes as zeros and ones, 15 at most, with their values.
    pub const fn new(codes: &[(&str, u8)]) -> Self {
        let mut entries = [0; SIZE];
        let mut i = 0;
        while i < codes.len() {
            let (code, value) = codes[i];
            let free = Self::BITS - code.len() as u32;
            let first = number(code) << free;
            let mut rest = 0;
            while rest < 1 << free {
                assert!(entries[first + rest] == 0, "two codes begin alike");
                entries[first + rest] = (value as u16) << 4 | code.len() as u16;
                rest += 1;
            }
            i += 1;
        }
        Self { entries }
    }

    /// The value and the length of the code at the front of `bits`, which has
    /// [`Self::BITS`] bits. `None` if no code begins like that.
    #[inline(always)]
    pub const fn find(&self, bits: u32) -> Option<(u8, u32)> {
        let entry = self.entries[bits as usize & (SIZE - 1)];
        if entry == 0 { None } else { Some(((entry >> 4) as u8, (entry & 15) as u32)) }
    }
}

/// The value of a code written in zeros and ones.
pub const fn number(code: &str) -> usize {
    let digits = code.as_bytes();
    let mut value = 0;
    let mut i = 0;
    while i < digits.len() {
        value = value << 1 | (digits[i] == b'1') as usize;
        i += 1;
    }
    value
}

/// One entry of [`CoefficientCodes`]: how far to move on in the block, the level
/// there, and the length of the code with its sign.
#[derive(Clone, Copy)]
pub struct Step(u32);

impl Step {
    /// Moves out of any block, as [`Self::ESCAPE_ADVANCE`] and
    /// [`Self::INVALID_ADVANCE`] do. So one comparison finds all three.
    pub const END_ADVANCE: u32 = 64;
    pub const ESCAPE_ADVANCE: u32 = 128;
    pub const INVALID_ADVANCE: u32 = 192;
    const INVALID: Self = Self::new(Self::INVALID_ADVANCE, 0, 1);

    const fn new(advance: u32, doubled_level: i32, length: usize) -> Self {
        Self((doubled_level as u32) << 16 | advance << 8 | length as u32)
    }

    /// One more than the number of zeros before the level.
    #[inline(always)]
    pub fn advance(self) -> u32 {
        self.0 >> 8 & 0xff
    }

    /// Twice the level, for a table of [`Rounding::Up`] one more away from zero.
    #[inline(always)]
    pub fn doubled_level(self) -> i32 {
        self.0 as i32 >> 16
    }

    #[inline(always)]
    pub fn length(self) -> u32 {
        self.0 & 0xff
    }
}

/// What a level stands for, 7.4.2.3.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// The level itself, in intra blocks.
    None,
    /// The middle between it and the next one, in all others.
    Up,
}

/// The codes with 16 bits or fewer for a run of zeros and the level after it,
/// each with the sign that follows it.
pub struct CoefficientCodes {
    /// By the first eight bits, for the codes that have no more. Those are
    /// nearly all in a stream, and the table takes little of the cache. 0 if the
    /// code is longer.
    short: [u32; 256],
    /// Every code with more than ten bits, or eleven with the sign, begins with
    /// seven zeros. So the first 2048 entries go by the first eleven bits, and
    /// the 1024 after them by all 17 of a code that begins with seven zeros.
    long: [Step; 2048 + 1024],
}

impl CoefficientCodes {
    const fn new(end: &str, codes: &[(&str, u8, u8)], rounding: Rounding) -> Self {
        let mut table = Self { short: [0; 256], long: [Step::INVALID; 3072] };
        table.put(number(end), end.len(), Step::new(Step::END_ADVANCE, 0, end.len()));
        table.put(number("000001"), 6, Step::new(Step::ESCAPE_ADVANCE, 0, 6));
        let mut i = 0;
        while i < codes.len() {
            let (code, run, level) = codes[i];
            let doubled = 2 * level as i32 + matches!(rounding, Rounding::Up) as i32;
            let (value, length) = (2 * number(code), code.len() + 1);
            table.put(value, length, Step::new(run as u32 + 1, doubled, length));
            table.put(value + 1, length, Step::new(run as u32 + 1, -doubled, length));
            i += 1;
        }
        table
    }

    const fn put(&mut self, value: usize, length: usize, step: Step) {
        if length <= 8 {
            let mut i = value << (8 - length);
            while i < (value + 1) << (8 - length) {
                self.short[i] = step.0;
                i += 1;
            }
        }
        let (first, count) = if length <= 11 {
            (value << (11 - length), 1 << (11 - length))
        } else {
            let first = value << (17 - length);
            assert!(first < 1024);
            (2048 + first, 1 << (17 - length))
        };
        let mut i = 0;
        while i < count {
            assert!(self.long[first + i].0 == Step::INVALID.0, "two codes begin alike");
            self.long[first + i] = step;
            i += 1;
        }
    }

    /// The step for the code at the front of `bits`, whose top bit comes first.
    #[inline(always)]
    pub fn find(&self, bits: u64) -> Step {
        match self.short[(bits >> 56) as usize] {
            0 => self.find_long(bits),
            step => Step(step),
        }
    }

    #[inline(always)]
    fn find_long(&self, bits: u64) -> Step {
        let front = (bits >> 47) as usize;
        self.long[if front >= 1024 { front >> 6 } else { 2048 + front }]
    }
}

/// Table B-14, for all but the first coefficient of a block that is not intra.
pub static ZERO: CoefficientCodes =
    CoefficientCodes::new("10", &COEFFICIENTS_ZERO, Rounding::Up);
/// Table B-14 for intra blocks.
pub static ZERO_INTRA: CoefficientCodes =
    CoefficientCodes::new("10", &COEFFICIENTS_ZERO, Rounding::None);
/// Table B-15, for intra blocks where `intra_vlc_format` is set.
pub static ONE_INTRA: CoefficientCodes =
    CoefficientCodes::new("0110", &COEFFICIENTS_ONE, Rounding::None);

/// Table B-1. Longer steps begin with [`ESCAPE`]s.
pub static ADDRESS_INCREMENT: Codes<2048> = Codes::new(&[
    ("1", 1), ("011", 2), ("010", 3), ("0011", 4), ("0010", 5), ("00011", 6), ("00010", 7),
    ("0000111", 8), ("0000110", 9), ("00001011", 10), ("00001010", 11), ("00001001", 12),
    ("00001000", 13), ("00000111", 14), ("00000110", 15), ("0000010111", 16), ("0000010110", 17),
    ("0000010101", 18), ("0000010100", 19), ("0000010011", 20), ("0000010010", 21),
    ("00000100011", 22), ("00000100010", 23), ("00000100001", 24), ("00000100000", 25),
    ("00000011111", 26), ("00000011110", 27), ("00000011101", 28), ("00000011100", 29),
    ("00000011011", 30), ("00000011010", 31), ("00000011001", 32), ("00000011000", 33),
    ("00000001000", ESCAPE), ("00000001111", STUFFING),
]);
/// Adds 33 to the increment that follows.
pub const ESCAPE: u8 = 34;
/// Means nothing. Only MPEG-1 has it.
pub const STUFFING: u8 = 35;

/// What `macroblock_type` says, as a set of bits.
pub mod kind {
    pub const QUANT: u8 = 1;
    pub const FORWARD: u8 = 2;
    pub const BACKWARD: u8 = 4;
    pub const PATTERN: u8 = 8;
    pub const INTRA: u8 = 16;
}
use kind::{BACKWARD, FORWARD, INTRA, PATTERN, QUANT};

/// Table B-2.
pub static TYPE_I: Codes<64> = Codes::new(&[("1", INTRA), ("01", INTRA | QUANT)]);
/// Table B-3.
pub static TYPE_P: Codes<64> = Codes::new(&[
    ("1", FORWARD | PATTERN),
    ("01", PATTERN),
    ("001", FORWARD),
    ("00011", INTRA),
    ("00010", FORWARD | PATTERN | QUANT),
    ("00001", PATTERN | QUANT),
    ("000001", INTRA | QUANT),
]);
/// Table B-4.
pub static TYPE_B: Codes<64> = Codes::new(&[
    ("10", FORWARD | BACKWARD),
    ("11", FORWARD | BACKWARD | PATTERN),
    ("010", BACKWARD),
    ("011", BACKWARD | PATTERN),
    ("0010", FORWARD),
    ("0011", FORWARD | PATTERN),
    ("00011", INTRA),
    ("00010", FORWARD | BACKWARD | PATTERN | QUANT),
    ("000011", FORWARD | PATTERN | QUANT),
    ("000010", BACKWARD | PATTERN | QUANT),
    ("000001", INTRA | QUANT),
]);

/// Table B-9. The first block is the highest of six bits.
pub static BLOCK_PATTERN: Codes<512> = Codes::new(&[
    ("111", 60), ("00011100", 35), ("1101", 4), ("00011011", 13), ("1100", 8), ("00011010", 49),
    ("1011", 16), ("00011001", 21), ("1010", 32), ("00011000", 41), ("10011", 12), ("00010111", 14),
    ("10010", 48), ("00010110", 50), ("10001", 20), ("00010101", 22), ("10000", 40),
    ("00010100", 42), ("01111", 28), ("00010011", 15), ("01110", 44), ("00010010", 51),
    ("01101", 52), ("00010001", 23), ("01100", 56), ("00010000", 43), ("01011", 1),
    ("00001111", 25), ("01010", 61), ("00001110", 37), ("01001", 2), ("00001101", 26),
    ("01000", 62), ("00001100", 38), ("001111", 24), ("00001011", 29), ("001110", 36),
    ("00001010", 45), ("001101", 3), ("00001001", 53), ("001100", 63), ("00001000", 57),
    ("0010111", 5), ("00000111", 30), ("0010110", 9), ("00000110", 46), ("0010101", 17),
    ("00000101", 54), ("0010100", 33), ("00000100", 58), ("0010011", 6), ("000000111", 31),
    ("0010010", 10), ("000000110", 47), ("0010001", 18), ("000000101", 55), ("0010000", 34),
    ("000000100", 59), ("00011111", 7), ("000000011", 27), ("00011110", 11), ("000000010", 39),
    ("00011101", 19), ("000000001", 0),
]);

/// Table B-10, without the sign that follows every code but the first.
pub static MOTION: Codes<1024> = Codes::new(&[
    ("1", 0), ("01", 1), ("001", 2), ("0001", 3), ("000011", 4), ("0000101", 5), ("0000100", 6),
    ("0000011", 7), ("000001011", 8), ("000001010", 9), ("000001001", 10), ("0000010001", 11),
    ("0000010000", 12), ("0000001111", 13), ("0000001110", 14), ("0000001101", 15),
    ("0000001100", 16),
]);

/// Table B-12: how many bits the difference of a luma DC has.
pub static DC_SIZE_LUMA: Codes<512> = Codes::new(&[
    ("100", 0), ("00", 1), ("01", 2), ("101", 3), ("110", 4), ("1110", 5), ("11110", 6),
    ("111110", 7), ("1111110", 8), ("11111110", 9), ("111111110", 10), ("111111111", 11),
]);
/// Table B-13: the same for chroma.
pub static DC_SIZE_CHROMA: Codes<1024> = Codes::new(&[
    ("00", 0), ("01", 1), ("10", 2), ("110", 3), ("1110", 4), ("11110", 5), ("111110", 6),
    ("1111110", 7), ("11111110", 8), ("111111110", 9), ("1111111110", 10), ("1111111111", 11),
]);

/// Figure 7-1, for each coefficient of the stream its row times eight plus its
/// column.
pub const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52,
    45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Figure 7-2 as it is printed: for each place in the block the number of its
/// coefficient in the stream.
const ALTERNATE_NUMBERS: [[u8; 8]; 8] = [
    [0, 4, 6, 20, 22, 36, 38, 52],
    [1, 5, 7, 21, 23, 37, 39, 53],
    [2, 8, 19, 24, 34, 40, 50, 54],
    [3, 9, 18, 25, 35, 41, 51, 55],
    [10, 17, 26, 30, 42, 46, 56, 60],
    [11, 16, 27, 31, 43, 47, 57, 61],
    [12, 15, 28, 32, 44, 48, 58, 62],
    [13, 14, 29, 33, 45, 49, 59, 63],
];

/// Figure 7-2 in the order of [`ZIGZAG`].
pub const ALTERNATE: [u8; 64] = {
    let mut scan = [0; 64];
    let mut place = 0;
    while place < 64 {
        scan[ALTERNATE_NUMBERS[place / 8][place % 8] as usize] = place as u8;
        place += 1;
    }
    scan
};

/// The matrix for intra blocks until the stream sends another, by row.
pub const INTRA_MATRIX: [u8; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, //
    16, 16, 22, 24, 27, 29, 34, 37, //
    19, 22, 26, 27, 29, 34, 34, 38, //
    22, 22, 26, 27, 29, 34, 37, 40, //
    22, 26, 27, 29, 32, 35, 40, 48, //
    26, 27, 29, 32, 35, 40, 48, 58, //
    26, 27, 29, 34, 38, 46, 56, 69, //
    27, 29, 35, 38, 46, 56, 69, 83,
];
/// The same for all other blocks.
pub const OTHER_MATRIX: [u8; 64] = [16; 64];

/// Table 7-6 for `q_scale_type` 1. With 0 it is twice the code.
pub const NON_LINEAR_SCALE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72,
    80, 88, 96, 104, 112,
];

/// Table B-14 without its end of block and escape codes: code, run and level.
pub const COEFFICIENTS_ZERO: [(&str, u8, u8); 111] = [
    ("11", 0, 1), ("011", 1, 1), ("0100", 0, 2), ("0101", 2, 1), ("00101", 0, 3), ("00111", 3, 1),
    ("00110", 4, 1), ("000110", 1, 2), ("000111", 5, 1), ("000101", 6, 1), ("000100", 7, 1),
    ("0000110", 0, 4), ("0000100", 2, 2), ("0000111", 8, 1), ("0000101", 9, 1), ("00100110", 0, 5),
    ("00100001", 0, 6), ("00100101", 1, 3), ("00100100", 3, 2), ("00100111", 10, 1),
    ("00100011", 11, 1), ("00100010", 12, 1), ("00100000", 13, 1), ("0000001010", 0, 7),
    ("0000001100", 1, 4), ("0000001011", 2, 3), ("0000001111", 4, 2), ("0000001001", 5, 2),
    ("0000001110", 14, 1), ("0000001101", 15, 1), ("0000001000", 16, 1), ("000000011101", 0, 8),
    ("000000011000", 0, 9), ("000000010011", 0, 10), ("000000010000", 0, 11),
    ("000000011011", 1, 5), ("000000010100", 2, 4), ("000000011100", 3, 3), ("000000010010", 4, 3),
    ("000000011110", 6, 2), ("000000010101", 7, 2), ("000000010001", 8, 2), ("000000011111", 17, 1),
    ("000000011010", 18, 1), ("000000011001", 19, 1), ("000000010111", 20, 1),
    ("000000010110", 21, 1), ("0000000011010", 0, 12), ("0000000011001", 0, 13),
    ("0000000011000", 0, 14), ("0000000010111", 0, 15), ("0000000010110", 1, 6),
    ("0000000010101", 1, 7), ("0000000010100", 2, 5), ("0000000010011", 3, 4),
    ("0000000010010", 5, 3), ("0000000010001", 9, 2), ("0000000010000", 10, 2),
    ("0000000011111", 22, 1), ("0000000011110", 23, 1), ("0000000011101", 24, 1),
    ("0000000011100", 25, 1), ("0000000011011", 26, 1), ("00000000011111", 0, 16),
    ("00000000011110", 0, 17), ("00000000011101", 0, 18), ("00000000011100", 0, 19),
    ("00000000011011", 0, 20), ("00000000011010", 0, 21), ("00000000011001", 0, 22),
    ("00000000011000", 0, 23), ("00000000010111", 0, 24), ("00000000010110", 0, 25),
    ("00000000010101", 0, 26), ("00000000010100", 0, 27), ("00000000010011", 0, 28),
    ("00000000010010", 0, 29), ("00000000010001", 0, 30), ("00000000010000", 0, 31),
    ("000000000011000", 0, 32), ("000000000010111", 0, 33), ("000000000010110", 0, 34),
    ("000000000010101", 0, 35), ("000000000010100", 0, 36), ("000000000010011", 0, 37),
    ("000000000010010", 0, 38), ("000000000010001", 0, 39), ("000000000010000", 0, 40),
    ("000000000011111", 1, 8), ("000000000011110", 1, 9), ("000000000011101", 1, 10),
    ("000000000011100", 1, 11), ("000000000011011", 1, 12), ("000000000011010", 1, 13),
    ("000000000011001", 1, 14), ("0000000000010011", 1, 15), ("0000000000010010", 1, 16),
    ("0000000000010001", 1, 17), ("0000000000010000", 1, 18), ("0000000000010100", 6, 3),
    ("0000000000011010", 11, 2), ("0000000000011001", 12, 2), ("0000000000011000", 13, 2),
    ("0000000000010111", 14, 2), ("0000000000010110", 15, 2), ("0000000000010101", 16, 2),
    ("0000000000011111", 27, 1), ("0000000000011110", 28, 1), ("0000000000011101", 29, 1),
    ("0000000000011100", 30, 1), ("0000000000011011", 31, 1),
];

/// Table B-15, in the same way.
pub const COEFFICIENTS_ONE: [(&str, u8, u8); 111] = [
    ("10", 0, 1), ("010", 1, 1), ("110", 0, 2), ("00101", 2, 1), ("0111", 0, 3), ("00111", 3, 1),
    ("000110", 4, 1), ("00110", 1, 2), ("000111", 5, 1), ("0000110", 6, 1), ("0000100", 7, 1),
    ("11100", 0, 4), ("0000111", 2, 2), ("0000101", 8, 1), ("1111000", 9, 1), ("11101", 0, 5),
    ("000101", 0, 6), ("1111001", 1, 3), ("00100110", 3, 2), ("1111010", 10, 1),
    ("00100001", 11, 1), ("00100101", 12, 1), ("00100100", 13, 1), ("000100", 0, 7),
    ("00100111", 1, 4), ("11111100", 2, 3), ("11111101", 4, 2), ("000000100", 5, 2),
    ("000000101", 14, 1), ("000000111", 15, 1), ("0000001101", 16, 1), ("1111011", 0, 8),
    ("1111100", 0, 9), ("00100011", 0, 10), ("00100010", 0, 11), ("00100000", 1, 5),
    ("0000001100", 2, 4), ("000000011100", 3, 3), ("000000010010", 4, 3), ("000000011110", 6, 2),
    ("000000010101", 7, 2), ("000000010001", 8, 2), ("000000011111", 17, 1),
    ("000000011010", 18, 1), ("000000011001", 19, 1), ("000000010111", 20, 1),
    ("000000010110", 21, 1), ("11111010", 0, 12), ("11111011", 0, 13), ("11111110", 0, 14),
    ("11111111", 0, 15), ("0000000010110", 1, 6), ("0000000010101", 1, 7), ("0000000010100", 2, 5),
    ("0000000010011", 3, 4), ("0000000010010", 5, 3), ("0000000010001", 9, 2),
    ("0000000010000", 10, 2), ("0000000011111", 22, 1), ("0000000011110", 23, 1),
    ("0000000011101", 24, 1), ("0000000011100", 25, 1), ("0000000011011", 26, 1),
    ("00000000011111", 0, 16), ("00000000011110", 0, 17), ("00000000011101", 0, 18),
    ("00000000011100", 0, 19), ("00000000011011", 0, 20), ("00000000011010", 0, 21),
    ("00000000011001", 0, 22), ("00000000011000", 0, 23), ("00000000010111", 0, 24),
    ("00000000010110", 0, 25), ("00000000010101", 0, 26), ("00000000010100", 0, 27),
    ("00000000010011", 0, 28), ("00000000010010", 0, 29), ("00000000010001", 0, 30),
    ("00000000010000", 0, 31), ("000000000011000", 0, 32), ("000000000010111", 0, 33),
    ("000000000010110", 0, 34), ("000000000010101", 0, 35), ("000000000010100", 0, 36),
    ("000000000010011", 0, 37), ("000000000010010", 0, 38), ("000000000010001", 0, 39),
    ("000000000010000", 0, 40), ("000000000011111", 1, 8), ("000000000011110", 1, 9),
    ("000000000011101", 1, 10), ("000000000011100", 1, 11), ("000000000011011", 1, 12),
    ("000000000011010", 1, 13), ("000000000011001", 1, 14), ("0000000000010011", 1, 15),
    ("0000000000010010", 1, 16), ("0000000000010001", 1, 17), ("0000000000010000", 1, 18),
    ("0000000000010100", 6, 3), ("0000000000011010", 11, 2), ("0000000000011001", 12, 2),
    ("0000000000011000", 13, 2), ("0000000000010111", 14, 2), ("0000000000010110", 15, 2),
    ("0000000000010101", 16, 2), ("0000000000011111", 27, 1), ("0000000000011110", 28, 1),
    ("0000000000011101", 29, 1), ("0000000000011100", 30, 1), ("0000000000011011", 31, 1),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_coefficient_code_is_found_whatever_follows_it() {
        let tables = [
            (&ZERO, &COEFFICIENTS_ZERO, 1),
            (&ZERO_INTRA, &COEFFICIENTS_ZERO, 0),
            (&ONE_INTRA, &COEFFICIENTS_ONE, 0),
        ];
        for (table, codes, more) in tables {
            for &(code, run, level) in codes {
                for (sign, rest) in [(0, 0), (0, u64::MAX), (1, 0), (1, u64::MAX)] {
                    let length = code.len() + 1;
                    let number = 2 * number(code) as u64 + sign;
                    let step = table.find(number << (64 - length) | rest >> length);
                    let doubled = (2 * i32::from(level) + more) * if sign == 0 { 1 } else { -1 };
                    assert_eq!(step.advance(), u32::from(run) + 1, "{code}");
                    assert_eq!((step.doubled_level(), step.length()), (doubled, length as u32));
                }
            }
            assert_eq!(table.find(1 << 58).advance(), Step::ESCAPE_ADVANCE);
            assert_eq!(table.find(0).advance(), Step::INVALID_ADVANCE);
        }
        for table in [&ZERO, &ZERO_INTRA] {
            assert_eq!(table.find(0b10 << 62).advance(), Step::END_ADVANCE);
        }
        assert_eq!(ONE_INTRA.find(0b0110 << 60).advance(), Step::END_ADVANCE);
    }

    #[test]
    fn both_scans_visit_every_place_once() {
        for scan in [ZIGZAG, ALTERNATE] {
            let mut places = scan;
            places.sort_unstable();
            assert!(places.iter().enumerate().all(|(i, &place)| i == usize::from(place)));
        }
        assert_eq!(ALTERNATE[..6], [0, 8, 16, 24, 1, 9]);
    }
}
