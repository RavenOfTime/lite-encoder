//! Writing codes: the tables of the decoder the other way round.

use crate::codec::mpeg2::tables::{
    self, Codes, ADDRESS_INCREMENT, BLOCK_PATTERN, COEFFICIENTS_ONE, COEFFICIENTS_ZERO,
    DC_SIZE_CHROMA, DC_SIZE_LUMA, MOTION, TYPE_B, TYPE_I, TYPE_P,
};

/// Collects bits, the highest one first.
#[derive(Debug, Clone, Default)]
pub struct Writer {
    bytes: Vec<u8>,
    /// Those not yet in `bytes`, from the top on, 31 at most.
    window: u64,
    count: u32,
}

impl Writer {
    /// Goes on behind `bytes`, whose memory it uses.
    pub fn after(bytes: Vec<u8>) -> Self {
        Self { bytes, window: 0, count: 0 }
    }

    /// Adds the lowest `count` bits of `value`, 32 at most. The others are 0.
    #[inline(always)]
    pub fn put(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32 && u64::from(value) >> count == 0);
        self.count += count;
        // Nothing added to nothing would be shifted by 64, which does not matter.
        self.window |= u64::from(value) << ((64 - self.count) & 63);
        if self.count >= 32 {
            self.bytes.extend_from_slice(&((self.window >> 32) as u32).to_be_bytes());
            self.window <<= 32;
            self.count -= 32;
        }
    }

    #[inline(always)]
    pub fn flag(&mut self, value: bool) {
        self.put(value.into(), 1);
    }

    #[inline(always)]
    pub fn code(&mut self, code: Code) {
        self.put(code.bits(), code.length());
    }

    /// Fills the last byte with zeros.
    pub fn align(&mut self) {
        self.put(0, (8 - self.count % 8) % 8);
    }

    /// Fills the last byte and begins a new part of the stream.
    pub fn start(&mut self, code: u8) {
        self.align();
        self.put(0x100 | u32::from(code), 32);
    }

    /// The bytes. What is missing in the last one is filled with zeros.
    pub fn finish(mut self) -> Vec<u8> {
        self.align();
        let rest = self.window.to_be_bytes();
        self.bytes.extend_from_slice(&rest[..self.count as usize / 8]);
        self.bytes
    }

    /// How far it is to the next macroblock, if so many before it are skipped,
    /// 6.3.16.
    #[inline(always)]
    pub fn increment(&mut self, mut skipped: usize) {
        while skipped >= 33 {
            self.code(INCREMENTS[usize::from(tables::ESCAPE)]);
            skipped -= 33;
        }
        self.code(INCREMENTS[skipped + 1]);
    }

    /// One part of a vector by how far it is from the predicted one, 7.6.3.1.
    #[inline(always)]
    pub fn motion(&mut self, difference: i32, f_code: u32) {
        let more_bits = f_code - 1;
        let difference = around(difference, f_code);
        if difference == 0 {
            return self.code(MOTIONS[0]);
        }
        let size = difference.unsigned_abs() - 1;
        self.code(MOTIONS[(size >> more_bits) as usize + 1]);
        self.flag(difference < 0);
        self.put(size & ((1 << more_bits) - 1), more_bits);
    }

    /// How far a DC is from the one before, 7.2.1.
    #[inline(always)]
    pub fn dc(&mut self, difference: i32, is_chroma: bool) {
        let size = 32 - difference.unsigned_abs().leading_zeros();
        self.code(DC_SIZES[usize::from(is_chroma)][size as usize]);
        // The lower half of the values stands for negative ones.
        let value = if difference < 0 { difference + (1 << size) - 1 } else { difference };
        self.put(value as u32, size);
    }

    /// A level and the zeros before it.
    #[inline(always)]
    pub fn event(&mut self, codes: &LevelCodes, event: Event, is_mpeg1: bool) {
        let (run, level) = (event.run(), event.level());
        let size = level.unsigned_abs() as usize;
        if run < RUNS && size < SIZES {
            let code = codes.codes[run][size];
            if !code.is_none() {
                return self.put(code.bits() << 1 | u32::from(level < 0), code.length() + 1);
            }
        }
        self.escape(run as u32, level, is_mpeg1);
    }

    /// The first level of a block that is not intra. No block ends before it, so
    /// the smallest level has a shorter code.
    #[inline(always)]
    pub fn first_event(&mut self, codes: &LevelCodes, event: Event, is_mpeg1: bool) {
        if event.run() == 0 && event.level().abs() == 1 {
            return self.put(2 | u32::from(event.level() < 0), 2);
        }
        self.event(codes, event, is_mpeg1);
    }

    /// 7.2.2.3, and ISO/IEC 11172-2 with levels of 8 bits, or of 8 more.
    #[cold]
    fn escape(&mut self, run: u32, level: i32, is_mpeg1: bool) {
        self.put(1 << 6 | run, 12);
        if !is_mpeg1 {
            return self.put(level as u32 & 0xfff, 12);
        }
        if level.abs() >= 128 {
            self.put(if level < 0 { 128 } else { 0 }, 8);
        }
        self.put(level as u32 & 0xff, 8);
    }
}

/// The difference of the two that mean the same which has a code: vectors go
/// around in a circle.
#[inline(always)]
fn around(difference: i32, f_code: u32) -> i32 {
    let unused = 32 - 5 - (f_code - 1);
    difference << unused >> unused
}

/// How many bits [`Writer::motion`] takes.
pub fn motion_length(difference: i32, f_code: u32) -> u32 {
    let difference = around(difference, f_code);
    if difference == 0 {
        return MOTIONS[0].length();
    }
    let size = difference.unsigned_abs() - 1;
    MOTIONS[(size >> (f_code - 1)) as usize + 1].length() + f_code
}

/// How many bits [`Writer::dc`] takes.
#[inline(always)]
pub fn dc_length(difference: i32, is_chroma: bool) -> u32 {
    let size = 32 - difference.unsigned_abs().leading_zeros();
    DC_SIZES[usize::from(is_chroma)][size as usize].length() + size
}

/// A code, and in the lowest five bits how long it is. 0 if there is none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Code(u32);

impl Code {
    const NONE: Self = Self(0);

    const fn new(bits: u32, length: u32) -> Self {
        Self(bits << 5 | length)
    }

    #[inline(always)]
    pub const fn length(self) -> u32 {
        self.0 & 31
    }

    #[inline(always)]
    const fn bits(self) -> u32 {
        self.0 >> 5
    }

    #[inline(always)]
    const fn is_none(self) -> bool {
        self.0 == 0
    }
}

/// The codes of a table by their values.
const fn turned<const SIZE: usize, const COUNT: usize>(codes: &Codes<SIZE>) -> [Code; COUNT] {
    let mut out = [Code::NONE; COUNT];
    // All entries with the same code are in a row. The first one has only zeros
    // behind it.
    let mut i = SIZE;
    while i > 0 {
        i -= 1;
        if let Some((value, length)) = codes.find(i as u32) {
            if (value as usize) < COUNT {
                out[value as usize] = Code::new(i as u32 >> (Codes::<SIZE>::BITS - length), length);
            }
        }
    }
    out
}

static INCREMENTS: [Code; 35] = turned(&ADDRESS_INCREMENT);
/// By what `tables::kind` has for a macroblock: in I, P and B pictures.
pub static TYPES: [[Code; 32]; 3] = [turned(&TYPE_I), turned(&TYPE_P), turned(&TYPE_B)];
/// By which blocks have levels, the first one highest.
pub static PATTERNS: [Code; 64] = turned(&BLOCK_PATTERN);
static MOTIONS: [Code; 17] = turned(&MOTION);
static DC_SIZES: [[Code; 12]; 2] = [turned(&DC_SIZE_LUMA), turned(&DC_SIZE_CHROMA)];

/// A level that is not 0, and how many zeros are before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Event(u32);

impl Event {
    #[inline(always)]
    pub fn new(run: usize, level: i32) -> Self {
        Self((run as u32) << 16 | u32::from(level as u16))
    }

    #[inline(always)]
    pub fn run(self) -> usize {
        (self.0 >> 16 & 63) as usize
    }

    #[inline(always)]
    pub fn level(self) -> i32 {
        i32::from(self.0 as u16 as i16)
    }
}

/// The codes for levels by the zeros before them and their size, without signs.
pub struct LevelCodes {
    codes: [[Code; SIZES]; RUNS],
    /// The end of a block.
    pub end: Code,
    pub lengths: Lengths,
}

const RUNS: usize = 32;
const SIZES: usize = 41;

/// How long the codes are with their signs: by the zeros before a level and its
/// size. The last size stands for all larger ones. The last line is for the first
/// level of a block that is not intra.
pub type Lengths = [[u8; 64]; 65];

/// How long an escape is. In MPEG-1 it can be shorter or longer by four.
const ESCAPE: u8 = 24;

/// Table B-14.
pub static ZERO: LevelCodes = LevelCodes::new("10", &COEFFICIENTS_ZERO);
/// Table B-15.
pub static ONE: LevelCodes = LevelCodes::new("0110", &COEFFICIENTS_ONE);

impl LevelCodes {
    const fn new(end: &str, all: &[(&str, u8, u8)]) -> Self {
        let mut codes = [[Code::NONE; SIZES]; RUNS];
        let mut lengths = [[ESCAPE; 64]; 65];
        let mut i = 0;
        while i < all.len() {
            let (code, run, level) = all[i];
            let length = code.len() as u32;
            codes[run as usize][level as usize] = Code::new(tables::number(code) as u32, length);
            lengths[run as usize][level as usize] = length as u8 + 1;
            i += 1;
        }
        lengths[64] = lengths[0];
        lengths[64][1] = 2;
        Self { codes, end: Code::new(tables::number(end) as u32, end.len() as u32), lengths }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn length(write: impl Fn(&mut Writer)) -> u32 {
        let mut writer = Writer::default();
        write(&mut writer);
        8 * writer.bytes.len() as u32 + writer.count
    }

    #[test]
    fn lengths_are_those_of_what_is_written() {
        for f_code in [1, 2, 5, 9] {
            for difference in (-600..600).step_by(7).chain([-16, 15, 16, -1, 1]) {
                let written = length(|writer| writer.motion(difference, f_code));
                assert_eq!(motion_length(difference, f_code), written, "{difference} {f_code}");
            }
        }
        for difference in -2047..=2047 {
            for is_chroma in [false, true] {
                let written = length(|writer| writer.dc(difference, is_chroma));
                assert_eq!(dc_length(difference, is_chroma), written);
            }
        }
        for codes in [&ZERO, &ONE] {
            for run in 0..64 {
                for level in 1..64 {
                    let event = Event::new(run, -level);
                    let written = length(|writer| writer.event(codes, event, false));
                    assert_eq!(u32::from(codes.lengths[run][level as usize]), written);
                }
            }
        }
        let first = |level| length(|writer| writer.first_event(&ZERO, Event::new(0, level), false));
        assert_eq!([first(1), first(-2)], [2, 5]);
        assert_eq!(ZERO.lengths[64][1..3], [2, 5]);
    }

    #[test]
    fn long_runs_of_macroblocks_take_escapes() {
        assert_eq!(length(|writer| writer.increment(0)), 1);
        assert_eq!(length(|writer| writer.increment(32)), 11);
        assert_eq!(length(|writer| writer.increment(33)), 11 + 1);
        assert_eq!(length(|writer| writer.increment(67)), 11 + 11 + 3);
    }
}
