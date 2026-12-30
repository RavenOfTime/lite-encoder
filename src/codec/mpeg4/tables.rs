//! The code tables of ISO/IEC 14496-2, Annex B, and the numbers of its clauses
//! 6 and 7. Those for macroblocks, motion and coefficients are the ones of
//! ITU-T H.263 as well.
//!
//! Codes are written as the standard prints them, so that they can be compared
//! with it.

use std::sync::LazyLock;

pub use crate::codec::mpeg2::tables::{Codes, ZIGZAG};
pub(crate) use crate::codec::mpeg2::tables::number;
use crate::codec::mpeg2::tables::ALTERNATE;

/// Added in front of a macroblock to fill up a stream, and skipped.
pub const STUFFING: u8 = 63;

/// The types of macroblocks in I and P pictures, as [`TYPE_I`] and [`TYPE_P`]
/// have them above the two bits for chroma.
pub mod kind {
    pub const INTER: u8 = 0;
    pub const INTER_QUANT: u8 = 1;
    pub const INTER_FOUR: u8 = 2;
    pub const INTRA: u8 = 3;
    pub const INTRA_QUANT: u8 = 4;
}

/// Type and chroma pattern of a macroblock in an I picture, four times the type
/// and two bits for Cb and Cr.
pub static TYPE_I: Codes<512> = Codes::new(&[
    ("1", 12), ("001", 13), ("010", 14), ("011", 15), ("0001", 16), ("000001", 17), ("000010", 18),
    ("000011", 19), ("000000001", STUFFING),
]);

/// The same for P pictures.
pub static TYPE_P: Codes<512> = Codes::new(&[
    ("1", 0), ("0011", 1), ("0010", 2), ("000101", 3), ("011", 4), ("0000111", 5), ("0000110", 6),
    ("000000101", 7), ("010", 8), ("0000101", 9), ("0000100", 10), ("00000101", 11), ("00011", 12),
    ("00000100", 13), ("00000011", 14), ("0000011", 15), ("000100", 16), ("000000100", 17),
    ("000000011", 18), ("000000010", 19), ("000000001", STUFFING),
]);

/// Which luma blocks of an intra macroblock are coded, the first one highest.
/// For others all four bits are the opposite.
pub static LUMA_PATTERN: Codes<64> = Codes::new(&[
    ("0011", 0), ("00101", 1), ("00100", 2), ("1001", 3), ("00011", 4), ("0111", 5), ("000010", 6),
    ("1011", 7), ("00010", 8), ("000011", 9), ("0101", 10), ("1010", 11), ("0100", 12), ("1000", 13),
    ("0110", 14), ("11", 15),
]);

/// How large a difference of vectors is, in the smallest steps there are. The
/// sign follows, except after 0.
pub static MOTION: Codes<4096> = Codes::new(&[
    ("1", 0), ("01", 1), ("001", 2), ("0001", 3), ("000011", 4), ("0000101", 5), ("0000100", 6),
    ("0000011", 7), ("000001011", 8), ("000001010", 9), ("000001001", 10), ("0000010001", 11),
    ("0000010000", 12), ("0000001111", 13), ("0000001110", 14), ("0000001101", 15),
    ("0000001100", 16), ("0000001011", 17), ("0000001010", 18), ("0000001001", 19),
    ("0000001000", 20), ("0000000111", 21), ("0000000110", 22), ("0000000101", 23),
    ("0000000100", 24), ("00000000111", 25), ("00000000110", 26), ("00000000101", 27),
    ("00000000100", 28), ("00000000011", 29), ("00000000010", 30), ("000000000011", 31),
    ("000000000010", 32),
]);

/// How many bits the difference of a luma DC has.
pub static DC_SIZE_LUMA: Codes<2048> = Codes::new(&[
    ("011", 0), ("11", 1), ("10", 2), ("010", 3), ("001", 4), ("0001", 5), ("00001", 6),
    ("000001", 7), ("0000001", 8), ("00000001", 9), ("000000001", 10), ("0000000001", 11),
    ("00000000001", 12),
]);
/// The same for chroma.
pub static DC_SIZE_CHROMA: Codes<4096> = Codes::new(&[
    ("11", 0), ("10", 1), ("01", 2), ("001", 3), ("0001", 4), ("00001", 5), ("000001", 6),
    ("0000001", 7), ("00000001", 8), ("000000001", 9), ("0000000001", 10), ("00000000001", 11),
    ("000000000001", 12),
]);

/// How many bits a point of a warped picture has.
pub static SPRITE_SIZE: Codes<4096> = Codes::new(&[
    ("00", 0), ("010", 1), ("011", 2), ("100", 3), ("101", 4), ("110", 5), ("1110", 6), ("11110", 7),
    ("111110", 8), ("1111110", 9), ("11111110", 10), ("111111110", 11), ("1111111110", 12),
    ("11111111110", 13), ("111111111110", 14),
]);

/// `intra_dc_vlc_thr`: from which scale on the DC of an intra block has no codes
/// of its own.
pub const DC_THRESHOLDS: [i32; 8] = [32, 13, 15, 17, 19, 21, 23, 0];

/// What the DC of a luma and of a chroma block is multiplied by, 7.3.4.3.
pub const fn dc_scale(scale: i32) -> [i32; 2] {
    match scale {
        ..=4 => [8, 8],
        5..=8 => [2 * scale, (scale + 13) / 2],
        9..=24 => [scale + 8, (scale + 13) / 2],
        _ => [2 * scale - 16, scale - 6],
    }
}

/// The matrix for intra blocks until the stream sends another, by row.
pub const INTRA_MATRIX: [u8; 64] = [
    8, 17, 18, 19, 21, 23, 25, 27, //
    17, 18, 19, 21, 23, 25, 27, 28, //
    20, 21, 22, 23, 24, 26, 28, 30, //
    21, 22, 23, 24, 26, 28, 30, 32, //
    22, 23, 24, 26, 28, 30, 32, 35, //
    23, 24, 26, 28, 30, 32, 35, 38, //
    25, 26, 28, 30, 32, 35, 38, 41, //
    27, 28, 30, 32, 35, 38, 41, 45,
];
/// The same for all other blocks.
pub const OTHER_MATRIX: [u8; 64] = [
    16, 17, 18, 19, 20, 21, 22, 23, //
    17, 18, 19, 20, 21, 22, 23, 24, //
    18, 19, 20, 21, 22, 23, 24, 25, //
    19, 20, 21, 22, 23, 24, 26, 27, //
    20, 21, 22, 23, 25, 26, 27, 28, //
    21, 22, 23, 24, 26, 27, 28, 30, //
    22, 23, 24, 26, 27, 28, 30, 31, //
    23, 24, 25, 27, 28, 30, 31, 33,
];

/// Figure 7-4 (a) as it is printed: for each place in the block the number of
/// its coefficient in the stream.
const HORIZONTAL_NUMBERS: [[u8; 8]; 8] = [
    [0, 1, 2, 3, 10, 11, 12, 13],
    [4, 5, 8, 9, 17, 16, 15, 14],
    [6, 7, 19, 18, 26, 27, 28, 29],
    [20, 21, 24, 25, 30, 31, 32, 33],
    [22, 23, 34, 35, 42, 43, 44, 45],
    [36, 37, 40, 41, 46, 47, 48, 49],
    [38, 39, 50, 51, 56, 57, 58, 59],
    [52, 53, 54, 55, 60, 61, 62, 63],
];

/// Where each coefficient of the stream goes: eight times its horizontal
/// frequency plus the vertical one, as the transform wants them.
#[derive(Debug, Clone, Copy)]
pub struct Scans {
    pub zigzag: [u8; 64],
    pub horizontal: [u8; 64],
    pub vertical: [u8; 64],
}

pub static SCANS: Scans = {
    let mut horizontal = [0; 64];
    let mut place = 0;
    while place < 64 {
        horizontal[HORIZONTAL_NUMBERS[place / 8][place % 8] as usize] = place as u8;
        place += 1;
    }
    Scans { zigzag: turned(ZIGZAG), horizontal: turned(horizontal), vertical: turned(ALTERNATE) }
};

const fn turned(mut scan: [u8; 64]) -> [u8; 64] {
    let mut i = 0;
    while i < 64 {
        scan[i] = scan[i] % 8 * 8 + scan[i] / 8;
        i += 1;
    }
    scan
}

/// What a code for coefficients stands for: whether it is the last one of its
/// block, how many zeros are before it, and its level without the sign.
pub type Event = (u8, u8, u8);

/// One entry of a [`CoefficientCodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step(u32);

impl Step {
    const LAST: u32 = 1 << 24;
    /// There is no such code, or it is the escape code.
    const SPECIAL: u32 = 1 << 25;
    const INVALID: Self = Self(Self::SPECIAL);
    const ESCAPE: Self = Self(Self::SPECIAL | 1);

    const fn new((last, run, level): Event, length: usize) -> Self {
        Self((last as u32) << 24 | (run as u32) << 16 | (level as u32) << 8 | length as u32)
    }

    #[inline(always)]
    pub fn is_special(self) -> bool {
        self.0 & Self::SPECIAL != 0
    }

    #[inline(always)]
    pub fn is_escape(self) -> bool {
        self == Self::ESCAPE
    }

    #[inline(always)]
    pub fn is_last(self) -> bool {
        self.0 & Self::LAST != 0
    }

    #[inline(always)]
    pub fn run(self) -> usize {
        (self.0 >> 16 & 0xff) as usize
    }

    #[inline(always)]
    pub fn level(self) -> i32 {
        (self.0 >> 8 & 0xff) as i32
    }

    /// The length of the code without its sign.
    #[inline(always)]
    pub fn length(self) -> u32 {
        self.0 & 0xff
    }
}

/// The codes for runs of zeros and the level after them.
///
/// Every code of more than seven bits begins with three zeros. So the first 128
/// entries go by the first seven bits, and the 512 after them by all twelve of a
/// code that begins with three zeros.
pub struct CoefficientCodes {
    steps: [Step; 128 + 512],
    /// The largest level that has a code, for each run without and with "last".
    largest_level: [[u8; 64]; 2],
    /// The longest run that has a code, for each level.
    longest_run: [[u8; 32]; 2],
}

/// The code before a run and a level that have none.
const ESCAPE: &str = "0000011";

impl CoefficientCodes {
    const fn new(is_intra: bool) -> Self {
        let mut table = Self {
            steps: [Step::INVALID; 640],
            largest_level: [[0; 64]; 2],
            longest_run: [[0; 32]; 2],
        };
        table.put(ESCAPE, Step::ESCAPE);
        let mut i = 0;
        while i < COEFFICIENTS.len() {
            let (code, intra, other) = COEFFICIENTS[i];
            let event = if is_intra { intra } else { other };
            table.put(code, Step::new(event, code.len()));
            let (last, run, level) = (event.0 as usize, event.1 as usize, event.2 as usize);
            if table.largest_level[last][run] < event.2 {
                table.largest_level[last][run] = event.2;
            }
            if table.longest_run[last][level] < event.1 {
                table.longest_run[last][level] = event.1;
            }
            i += 1;
        }
        table
    }

    const fn put(&mut self, code: &str, step: Step) {
        let value = number(code);
        let (first, count) = if value >> (if code.len() > 3 { code.len() - 3 } else { 0 }) != 0 {
            (value << (7 - code.len()), 1 << (7 - code.len()))
        } else {
            let first = value << (12 - code.len());
            (128 + first, 1 << (12 - code.len()))
        };
        let mut i = 0;
        while i < count {
            assert!(self.steps[first + i].0 == Step::INVALID.0, "two codes begin alike");
            self.steps[first + i] = step;
            i += 1;
        }
    }

    /// The step for the code at the front of `bits`, whose top bit comes first.
    #[inline(always)]
    pub fn find(&self, bits: u64) -> Step {
        let front = (bits >> 52) as usize;
        self.steps[if front >= 512 { front >> 5 } else { 128 + front }]
    }

    /// What an escape of the first kind adds to the level.
    pub fn more_level(&self, step: Step) -> i32 {
        i32::from(self.largest_level[usize::from(step.is_last())][step.run() & 63])
    }

    /// What an escape of the second kind adds to the run.
    pub fn more_run(&self, step: Step) -> usize {
        usize::from(self.longest_run[usize::from(step.is_last())][step.level() as usize & 31]) + 1
    }
}

pub static INTRA: CoefficientCodes = CoefficientCodes::new(true);
pub static OTHER: CoefficientCodes = CoefficientCodes::new(false);

/// The codes that can also be read from their end, by the 15 bits they can
/// have without their sign. They are rare, so the table is only made when it is
/// needed.
pub struct ReversibleCodes {
    steps: Vec<Step>,
}

/// The code around a run and a level that have none.
const REVERSIBLE_ESCAPE: &str = "00001";

impl ReversibleCodes {
    fn new(is_intra: bool) -> Self {
        let mut steps = vec![Step::INVALID; 1 << 15];
        let mut put = |code: &str, step: Step| {
            let first = number(code) << (15 - code.len());
            steps[first..first + (1 << (15 - code.len()))].fill(step);
        };
        put(REVERSIBLE_ESCAPE, Step::ESCAPE);
        for (code, intra, other) in &REVERSIBLE {
            put(code, Step::new(if is_intra { *intra } else { *other }, code.len()));
        }
        Self { steps }
    }

    /// The step for the code at the front of `bits`, whose top bit comes first.
    pub fn find(&self, bits: u64) -> Step {
        self.steps[(bits >> 49) as usize]
    }
}

pub static REVERSIBLE_INTRA: LazyLock<ReversibleCodes> =
    LazyLock::new(|| ReversibleCodes::new(true));
pub static REVERSIBLE_OTHER: LazyLock<ReversibleCodes> =
    LazyLock::new(|| ReversibleCodes::new(false));

/// Tables B-16 and B-17 (11-15 and 11-16 in the draft): a code, what it means
/// in an intra block, and what in any other. The sign follows.
pub const COEFFICIENTS: [(&str, Event, Event); 102] = [
    ("10", (0, 0, 1), (0, 0, 1)), ("1111", (0, 0, 3), (0, 0, 2)), ("010101", (0, 0, 6), (0, 0, 3)),
    ("0010111", (0, 0, 9), (0, 0, 4)), ("00011111", (0, 0, 10), (0, 0, 5)),
    ("000100101", (0, 0, 13), (0, 0, 6)), ("000100100", (0, 0, 14), (0, 0, 7)),
    ("0000100001", (0, 0, 17), (0, 0, 8)), ("0000100000", (0, 0, 18), (0, 0, 9)),
    ("00000000111", (0, 0, 21), (0, 0, 10)), ("00000000110", (0, 0, 22), (0, 0, 11)),
    ("00000100000", (0, 0, 23), (0, 0, 12)), ("110", (0, 0, 2), (0, 1, 1)),
    ("010100", (0, 1, 2), (0, 1, 2)), ("00011110", (0, 0, 11), (0, 1, 3)),
    ("0000001111", (0, 0, 19), (0, 1, 4)), ("00000100001", (0, 0, 24), (0, 1, 5)),
    ("000001010000", (0, 0, 25), (0, 1, 6)), ("1110", (0, 1, 1), (0, 2, 1)),
    ("00011101", (0, 0, 12), (0, 2, 2)), ("0000001110", (0, 0, 20), (0, 2, 3)),
    ("000001010001", (0, 0, 26), (0, 2, 4)), ("01101", (0, 0, 4), (0, 3, 1)),
    ("000100011", (0, 0, 15), (0, 3, 2)), ("0000001101", (0, 1, 7), (0, 3, 3)),
    ("01100", (0, 0, 5), (0, 4, 1)), ("000100010", (0, 4, 2), (0, 4, 2)),
    ("000001010010", (0, 0, 27), (0, 4, 3)), ("01011", (0, 2, 1), (0, 5, 1)),
    ("0000001100", (0, 2, 4), (0, 5, 2)), ("000001010011", (0, 1, 9), (0, 5, 3)),
    ("010011", (0, 0, 7), (0, 6, 1)), ("0000001011", (0, 3, 4), (0, 6, 2)),
    ("000001010100", (0, 6, 3), (0, 6, 3)), ("010010", (0, 0, 8), (0, 7, 1)),
    ("0000001010", (0, 4, 3), (0, 7, 2)), ("010001", (0, 3, 1), (0, 8, 1)),
    ("0000001001", (0, 8, 2), (0, 8, 2)), ("010000", (0, 4, 1), (0, 9, 1)),
    ("0000001000", (0, 5, 3), (0, 9, 2)), ("0010110", (0, 1, 3), (0, 10, 1)),
    ("000001010101", (0, 1, 10), (0, 10, 2)), ("0010101", (0, 2, 2), (0, 11, 1)),
    ("0010100", (0, 7, 1), (0, 12, 1)), ("00011100", (0, 1, 4), (0, 13, 1)),
    ("00011011", (0, 3, 2), (0, 14, 1)), ("000100001", (0, 0, 16), (0, 15, 1)),
    ("000100000", (0, 1, 5), (0, 16, 1)), ("000011111", (0, 1, 6), (0, 17, 1)),
    ("000011110", (0, 2, 3), (0, 18, 1)), ("000011101", (0, 3, 3), (0, 19, 1)),
    ("000011100", (0, 5, 2), (0, 20, 1)), ("000011011", (0, 6, 2), (0, 21, 1)),
    ("000011010", (0, 7, 2), (0, 22, 1)), ("00000100010", (0, 1, 8), (0, 23, 1)),
    ("00000100011", (0, 9, 2), (0, 24, 1)), ("000001010110", (0, 2, 5), (0, 25, 1)),
    ("000001010111", (0, 7, 3), (0, 26, 1)), ("0111", (1, 0, 1), (1, 0, 1)),
    ("000011001", (0, 11, 1), (1, 0, 2)), ("00000000101", (1, 0, 6), (1, 0, 3)),
    ("001111", (1, 1, 1), (1, 1, 1)), ("00000000100", (1, 0, 7), (1, 1, 2)),
    ("001110", (1, 2, 1), (1, 2, 1)), ("001101", (0, 5, 1), (1, 3, 1)),
    ("001100", (1, 0, 2), (1, 4, 1)), ("0010011", (1, 5, 1), (1, 5, 1)),
    ("0010010", (0, 6, 1), (1, 6, 1)), ("0010001", (1, 3, 1), (1, 7, 1)),
    ("0010000", (1, 4, 1), (1, 8, 1)), ("00011010", (1, 9, 1), (1, 9, 1)),
    ("00011001", (0, 8, 1), (1, 10, 1)), ("00011000", (0, 9, 1), (1, 11, 1)),
    ("00010111", (0, 10, 1), (1, 12, 1)), ("00010110", (1, 0, 3), (1, 13, 1)),
    ("00010101", (1, 6, 1), (1, 14, 1)), ("00010100", (1, 7, 1), (1, 15, 1)),
    ("00010011", (1, 8, 1), (1, 16, 1)), ("000011000", (0, 12, 1), (1, 17, 1)),
    ("000010111", (1, 0, 4), (1, 18, 1)), ("000010110", (1, 1, 2), (1, 19, 1)),
    ("000010101", (1, 10, 1), (1, 20, 1)), ("000010100", (1, 11, 1), (1, 21, 1)),
    ("000010011", (1, 12, 1), (1, 22, 1)), ("000010010", (1, 13, 1), (1, 23, 1)),
    ("000010001", (1, 14, 1), (1, 24, 1)), ("0000000111", (0, 13, 1), (1, 25, 1)),
    ("0000000110", (1, 0, 5), (1, 26, 1)), ("0000000101", (1, 1, 3), (1, 27, 1)),
    ("0000000100", (1, 2, 2), (1, 28, 1)), ("00000100100", (1, 3, 2), (1, 29, 1)),
    ("00000100101", (1, 4, 2), (1, 30, 1)), ("00000100110", (1, 15, 1), (1, 31, 1)),
    ("00000100111", (1, 16, 1), (1, 32, 1)), ("000001011000", (0, 14, 1), (1, 33, 1)),
    ("000001011001", (1, 0, 8), (1, 34, 1)), ("000001011010", (1, 5, 2), (1, 35, 1)),
    ("000001011011", (1, 6, 2), (1, 36, 1)), ("000001011100", (1, 17, 1), (1, 37, 1)),
    ("000001011101", (1, 18, 1), (1, 38, 1)), ("000001011110", (1, 19, 1), (1, 39, 1)),
    ("000001011111", (1, 20, 1), (1, 40, 1)),
];

/// Table B-23 (11-22 in the draft), in the same way.
pub const REVERSIBLE: [(&str, Event, Event); 169] = [
    ("110", (0, 0, 1), (0, 0, 1)), ("111", (0, 0, 2), (0, 1, 1)), ("0001", (0, 1, 1), (0, 0, 2)),
    ("1010", (0, 0, 3), (0, 2, 1)), ("1011", (1, 0, 1), (1, 0, 1)), ("00100", (0, 2, 1), (0, 0, 3)),
    ("00101", (0, 3, 1), (0, 3, 1)), ("01000", (0, 1, 2), (0, 4, 1)),
    ("01001", (0, 0, 4), (0, 5, 1)), ("10010", (1, 1, 1), (1, 1, 1)),
    ("10011", (1, 2, 1), (1, 2, 1)), ("001100", (0, 4, 1), (0, 1, 2)),
    ("001101", (0, 5, 1), (0, 6, 1)), ("010100", (0, 0, 5), (0, 7, 1)),
    ("010101", (0, 0, 6), (0, 8, 1)), ("011000", (1, 3, 1), (1, 3, 1)),
    ("011001", (1, 4, 1), (1, 4, 1)), ("100010", (1, 5, 1), (1, 5, 1)),
    ("100011", (1, 6, 1), (1, 6, 1)), ("0011100", (0, 6, 1), (0, 0, 4)),
    ("0011101", (0, 7, 1), (0, 2, 2)), ("0101100", (0, 2, 2), (0, 9, 1)),
    ("0101101", (0, 1, 3), (0, 10, 1)), ("0110100", (0, 0, 7), (0, 11, 1)),
    ("0110101", (1, 7, 1), (1, 7, 1)), ("0111000", (1, 8, 1), (1, 8, 1)),
    ("0111001", (1, 9, 1), (1, 9, 1)), ("1000010", (1, 10, 1), (1, 10, 1)),
    ("1000011", (1, 11, 1), (1, 11, 1)), ("00111100", (0, 8, 1), (0, 0, 5)),
    ("00111101", (0, 9, 1), (0, 0, 6)), ("01011100", (0, 3, 2), (0, 1, 3)),
    ("01011101", (0, 4, 2), (0, 3, 2)), ("01101100", (0, 1, 4), (0, 4, 2)),
    ("01101101", (0, 1, 5), (0, 12, 1)), ("01110100", (0, 0, 8), (0, 13, 1)),
    ("01110101", (0, 0, 9), (0, 14, 1)), ("01111000", (1, 0, 2), (1, 0, 2)),
    ("01111001", (1, 12, 1), (1, 12, 1)), ("10000010", (1, 13, 1), (1, 13, 1)),
    ("10000011", (1, 14, 1), (1, 14, 1)), ("001111100", (0, 10, 1), (0, 0, 7)),
    ("001111101", (0, 5, 2), (0, 1, 4)), ("010111100", (0, 2, 3), (0, 2, 3)),
    ("010111101", (0, 3, 3), (0, 5, 2)), ("011011100", (0, 1, 6), (0, 15, 1)),
    ("011011101", (0, 0, 10), (0, 16, 1)), ("011101100", (0, 0, 11), (0, 17, 1)),
    ("011101101", (1, 1, 2), (1, 1, 2)), ("011110100", (1, 15, 1), (1, 15, 1)),
    ("011110101", (1, 16, 1), (1, 16, 1)), ("011111000", (1, 17, 1), (1, 17, 1)),
    ("011111001", (1, 18, 1), (1, 18, 1)), ("100000010", (1, 19, 1), (1, 19, 1)),
    ("100000011", (1, 20, 1), (1, 20, 1)), ("0011111100", (0, 11, 1), (0, 0, 8)),
    ("0011111101", (0, 12, 1), (0, 0, 9)), ("0101111100", (0, 6, 2), (0, 1, 5)),
    ("0101111101", (0, 7, 2), (0, 3, 3)), ("0110111100", (0, 8, 2), (0, 6, 2)),
    ("0110111101", (0, 4, 3), (0, 7, 2)), ("0111011100", (0, 2, 4), (0, 8, 2)),
    ("0111011101", (0, 1, 7), (0, 9, 2)), ("0111101100", (0, 0, 12), (0, 18, 1)),
    ("0111101101", (0, 0, 13), (0, 19, 1)), ("0111110100", (0, 0, 14), (0, 20, 1)),
    ("0111110101", (1, 21, 1), (1, 21, 1)), ("0111111000", (1, 22, 1), (1, 22, 1)),
    ("0111111001", (1, 23, 1), (1, 23, 1)), ("1000000010", (1, 24, 1), (1, 24, 1)),
    ("1000000011", (1, 25, 1), (1, 25, 1)), ("00111111100", (0, 13, 1), (0, 0, 10)),
    ("00111111101", (0, 9, 2), (0, 0, 11)), ("01011111100", (0, 5, 3), (0, 1, 6)),
    ("01011111101", (0, 6, 3), (0, 2, 4)), ("01101111100", (0, 7, 3), (0, 4, 3)),
    ("01101111101", (0, 3, 4), (0, 5, 3)), ("01110111100", (0, 2, 5), (0, 10, 2)),
    ("01110111101", (0, 2, 6), (0, 21, 1)), ("01111011100", (0, 1, 8), (0, 22, 1)),
    ("01111011101", (0, 1, 9), (0, 23, 1)), ("01111101100", (0, 0, 15), (0, 24, 1)),
    ("01111101101", (0, 0, 16), (0, 25, 1)), ("01111110100", (0, 0, 17), (0, 26, 1)),
    ("01111110101", (1, 0, 3), (1, 0, 3)), ("01111111000", (1, 2, 2), (1, 2, 2)),
    ("01111111001", (1, 26, 1), (1, 26, 1)), ("10000000010", (1, 27, 1), (1, 27, 1)),
    ("10000000011", (1, 28, 1), (1, 28, 1)), ("001111111100", (0, 10, 2), (0, 0, 12)),
    ("001111111101", (0, 4, 4), (0, 1, 7)), ("010111111100", (0, 5, 4), (0, 2, 5)),
    ("010111111101", (0, 6, 4), (0, 3, 4)), ("011011111100", (0, 3, 5), (0, 6, 3)),
    ("011011111101", (0, 4, 5), (0, 7, 3)), ("011101111100", (0, 1, 10), (0, 11, 2)),
    ("011101111101", (0, 0, 18), (0, 27, 1)), ("011110111100", (0, 0, 19), (0, 28, 1)),
    ("011110111101", (0, 0, 22), (0, 29, 1)), ("011111011100", (1, 1, 3), (1, 1, 3)),
    ("011111011101", (1, 3, 2), (1, 3, 2)), ("011111101100", (1, 4, 2), (1, 4, 2)),
    ("011111101101", (1, 29, 1), (1, 29, 1)), ("011111110100", (1, 30, 1), (1, 30, 1)),
    ("011111110101", (1, 31, 1), (1, 31, 1)), ("011111111000", (1, 32, 1), (1, 32, 1)),
    ("011111111001", (1, 33, 1), (1, 33, 1)), ("100000000010", (1, 34, 1), (1, 34, 1)),
    ("100000000011", (1, 35, 1), (1, 35, 1)), ("0011111111100", (0, 14, 1), (0, 0, 13)),
    ("0011111111101", (0, 15, 1), (0, 0, 14)), ("0101111111100", (0, 11, 2), (0, 0, 15)),
    ("0101111111101", (0, 8, 3), (0, 0, 16)), ("0110111111100", (0, 9, 3), (0, 1, 8)),
    ("0110111111101", (0, 7, 4), (0, 3, 5)), ("0111011111100", (0, 3, 6), (0, 4, 4)),
    ("0111011111101", (0, 2, 7), (0, 5, 4)), ("0111101111100", (0, 2, 8), (0, 8, 3)),
    ("0111101111101", (0, 2, 9), (0, 12, 2)), ("0111110111100", (0, 1, 11), (0, 30, 1)),
    ("0111110111101", (0, 0, 20), (0, 31, 1)), ("0111111011100", (0, 0, 21), (0, 32, 1)),
    ("0111111011101", (0, 0, 23), (0, 33, 1)), ("0111111101100", (1, 0, 4), (1, 0, 4)),
    ("0111111101101", (1, 5, 2), (1, 5, 2)), ("0111111110100", (1, 6, 2), (1, 6, 2)),
    ("0111111110101", (1, 7, 2), (1, 7, 2)), ("0111111111000", (1, 8, 2), (1, 8, 2)),
    ("0111111111001", (1, 9, 2), (1, 9, 2)), ("1000000000010", (1, 36, 1), (1, 36, 1)),
    ("1000000000011", (1, 37, 1), (1, 37, 1)), ("00111111111100", (0, 16, 1), (0, 0, 17)),
    ("00111111111101", (0, 17, 1), (0, 0, 18)), ("01011111111100", (0, 18, 1), (0, 1, 9)),
    ("01011111111101", (0, 8, 4), (0, 1, 10)), ("01101111111100", (0, 5, 5), (0, 2, 6)),
    ("01101111111101", (0, 4, 6), (0, 2, 7)), ("01110111111100", (0, 5, 6), (0, 3, 6)),
    ("01110111111101", (0, 3, 7), (0, 6, 4)), ("01111011111100", (0, 3, 8), (0, 9, 3)),
    ("01111011111101", (0, 2, 10), (0, 13, 2)), ("01111101111100", (0, 2, 11), (0, 14, 2)),
    ("01111101111101", (0, 1, 12), (0, 15, 2)), ("01111110111100", (0, 1, 13), (0, 16, 2)),
    ("01111110111101", (0, 0, 24), (0, 34, 1)), ("01111111011100", (0, 0, 25), (0, 35, 1)),
    ("01111111011101", (0, 0, 26), (0, 36, 1)), ("01111111101100", (1, 0, 5), (1, 0, 5)),
    ("01111111101101", (1, 1, 4), (1, 1, 4)), ("01111111110100", (1, 10, 2), (1, 10, 2)),
    ("01111111110101", (1, 11, 2), (1, 11, 2)), ("01111111111000", (1, 12, 2), (1, 12, 2)),
    ("01111111111001", (1, 38, 1), (1, 38, 1)), ("10000000000010", (1, 39, 1), (1, 39, 1)),
    ("10000000000011", (1, 40, 1), (1, 40, 1)), ("001111111111100", (0, 0, 27), (0, 0, 19)),
    ("001111111111101", (0, 3, 9), (0, 3, 7)), ("010111111111100", (0, 6, 5), (0, 4, 5)),
    ("010111111111101", (0, 7, 5), (0, 7, 4)), ("011011111111100", (0, 9, 4), (0, 17, 2)),
    ("011011111111101", (0, 12, 2), (0, 37, 1)), ("011101111111100", (0, 19, 1), (0, 38, 1)),
    ("011101111111101", (1, 1, 5), (1, 1, 5)), ("011110111111100", (1, 2, 3), (1, 2, 3)),
    ("011110111111101", (1, 13, 2), (1, 13, 2)), ("011111011111100", (1, 41, 1), (1, 41, 1)),
    ("011111011111101", (1, 42, 1), (1, 42, 1)), ("011111101111100", (1, 43, 1), (1, 43, 1)),
    ("011111101111101", (1, 44, 1), (1, 44, 1)),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_reach_as_far_as_the_standard_says() {
        // Tables B-19 to B-22: last, the first and last run or level, and what
        // is added.
        let levels = |codes: &CoefficientCodes, rows: &[(usize, usize, usize, u8)]| {
            let mut expected = [[0; 64]; 2];
            for &(last, from, to, most) in rows {
                expected[last][from..=to].fill(most);
            }
            assert_eq!(codes.largest_level, expected);
        };
        levels(
            &INTRA,
            &[
                (0, 0, 0, 27), (0, 1, 1, 10), (0, 2, 2, 5), (0, 3, 3, 4), (0, 4, 7, 3), (0, 8, 9, 2),
                (0, 10, 14, 1), (1, 0, 0, 8), (1, 1, 1, 3), (1, 2, 6, 2), (1, 7, 20, 1),
            ],
        );
        levels(
            &OTHER,
            &[
                (0, 0, 0, 12), (0, 1, 1, 6), (0, 2, 2, 4), (0, 3, 6, 3), (0, 7, 10, 2),
                (0, 11, 26, 1), (1, 0, 0, 3), (1, 1, 1, 2), (1, 2, 40, 1),
            ],
        );
        let runs = |codes: &CoefficientCodes, rows: &[(usize, usize, usize, u8)]| {
            let mut expected = [[0; 32]; 2];
            for &(last, from, to, most) in rows {
                expected[last][from..=to].fill(most);
            }
            assert_eq!(codes.longest_run, expected);
        };
        runs(
            &INTRA,
            &[
                (0, 1, 1, 14), (0, 2, 2, 9), (0, 3, 3, 7), (0, 4, 4, 3), (0, 5, 5, 2), (0, 6, 10, 1),
                (1, 1, 1, 20), (1, 2, 2, 6), (1, 3, 3, 1),
            ],
        );
        runs(
            &OTHER,
            &[
                (0, 1, 1, 26), (0, 2, 2, 10), (0, 3, 3, 6), (0, 4, 4, 2), (0, 5, 6, 1), (1, 1, 1, 40),
                (1, 2, 2, 1),
            ],
        );
    }

    #[test]
    fn every_code_is_found_with_anything_behind_it() {
        for behind in [0, u64::MAX] {
            let front = |code: &str| {
                let free = 64 - code.len();
                (number(code) as u64) << free | behind >> code.len()
            };
            for (code, intra, other) in COEFFICIENTS {
                assert_eq!(INTRA.find(front(code)), Step::new(intra, code.len()));
                assert_eq!(OTHER.find(front(code)), Step::new(other, code.len()));
            }
            assert!(INTRA.find(front(ESCAPE)).is_escape());
            for (code, intra, other) in &REVERSIBLE {
                assert_eq!(REVERSIBLE_INTRA.find(front(code)), Step::new(*intra, code.len()));
                assert_eq!(REVERSIBLE_OTHER.find(front(code)), Step::new(*other, code.len()));
            }
            assert!(REVERSIBLE_OTHER.find(front(REVERSIBLE_ESCAPE)).is_escape());
        }
        assert!(INTRA.find(0).is_special() && !INTRA.find(0).is_escape());
    }

    #[test]
    fn scans_visit_every_place_once() {
        for scan in [SCANS.zigzag, SCANS.horizontal, SCANS.vertical] {
            let mut sorted = scan;
            sorted.sort_unstable();
            assert_eq!(sorted, std::array::from_fn(|i| i as u8));
        }
        // The second coefficient lies to the right, except where columns go
        // first.
        assert_eq!([SCANS.zigzag[1], SCANS.horizontal[1], SCANS.vertical[1]], [8, 8, 1]);
    }
}
