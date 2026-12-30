//! Writing codes: the tables of the decoder the other way round.

use crate::codec::mpeg4::tables::{
    self, Codes, COEFFICIENTS, DC_SIZE_CHROMA, DC_SIZE_LUMA, LUMA_PATTERN, MOTION, TYPE_I, TYPE_P,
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
    /// Adds the lowest `count` bits of `value`, 32 at most. The others are 0.
    #[inline(always)]
    pub fn put(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32 && u64::from(value) >> count == 0);
        self.count += count;
        self.window |= u64::from(value) << (64 - self.count);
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
        self.put(code.0 >> 5, code.length());
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        8 * self.bytes.len() + self.count as usize
    }

    /// Adds all bits of another one.
    pub fn append(&mut self, other: &Writer) {
        for &word in other.bytes.as_chunks::<4>().0 {
            self.put(u32::from_be_bytes(word), 32);
        }
        if other.count > 0 {
            self.put((other.window >> (64 - other.count)) as u32, other.count);
        }
    }

    /// Fills the last byte with a zero and then ones, 5.2.4: a whole byte if
    /// there is nothing to fill.
    pub fn fill(&mut self) {
        let count = 8 - self.count % 8;
        self.put((1 << (count - 1)) - 1, count);
    }

    /// The bytes. The last one has to be full.
    pub fn finish(mut self) -> Vec<u8> {
        debug_assert!(self.count.is_multiple_of(8));
        let rest = self.window.to_be_bytes();
        self.bytes.extend_from_slice(&rest[..self.count as usize / 8]);
        self.bytes
    }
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

    const fn is_none(self) -> bool {
        self.0 == 0
    }

    /// This one behind `prefix`.
    const fn after(self, prefix: Code) -> Self {
        Self::new(prefix.0 >> 5 << self.length() | self.0 >> 5, prefix.length() + self.length())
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

/// [`TYPE_I`] without its first twelve entries, which are not in I pictures.
pub static TYPES_I: [Code; 20] = turned(&TYPE_I);
pub static TYPES_P: [Code; 20] = turned(&TYPE_P);
pub static LUMA_PATTERNS: [Code; 16] = turned(&LUMA_PATTERN);
static MOTIONS: [Code; 33] = turned(&MOTION);
static DC_SIZES: [[Code; 13]; 2] = [turned(&DC_SIZE_LUMA), turned(&DC_SIZE_CHROMA)];

/// A coefficient that is not 0, and how many zeros are before it: the level in
/// the lower half, then the run, and in the highest bit whether it is the last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Event(u32);

impl Event {
    #[inline(always)]
    pub fn new(is_last: bool, run: usize, level: i32) -> Self {
        Self(u32::from(is_last) << 31 | (run as u32) << 16 | u32::from(level as u16))
    }

    #[inline(always)]
    pub fn is_last(self) -> bool {
        self.0 >> 31 != 0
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

/// The codes of coefficients by whether they are the last, the run and the
/// level. The last bit is the sign and 0 here. Where there is none only the
/// longest escape is left.
pub struct EventCodes([[[Code; LEVELS]; 64]; 2]);

/// Larger levels always take the longest escape.
const LEVELS: usize = 64;

/// The length of an escape with the run and the level as they are.
const LONGEST: u32 = 30;

pub static INTRA_EVENTS: EventCodes = EventCodes::new(true);
pub static OTHER_EVENTS: EventCodes = EventCodes::new(false);

impl EventCodes {
    const fn new(is_intra: bool) -> Self {
        let escape = Code::new(tables::number("0000011") as u32, 7);
        let (one, zero) = (Code::new(1, 1), Code::new(0, 1));
        let mut all = [[[Code::NONE; LEVELS]; 64]; 2];
        let mut largest_level = [[0; 64]; 2];
        let mut longest_run = [[0; LEVELS]; 2];
        let mut i = 0;
        while i < COEFFICIENTS.len() {
            let (code, intra, other) = COEFFICIENTS[i];
            let (last, run, level) = if is_intra { intra } else { other };
            let (last, run, level) = (last as usize, run as usize, level as usize);
            let code = Code::new(tables::number(code) as u32, code.len() as u32);
            all[last][run][level] = zero.after(code);
            if level > largest_level[last][run] {
                largest_level[last][run] = level;
            }
            if run > longest_run[last][level] {
                longest_run[last][level] = run;
            }
            i += 1;
        }
        let short = all;
        let mut last = 0;
        while last < 2 {
            let mut run = 0;
            while run < 64 {
                let mut level = 1;
                while level < LEVELS {
                    let entry = &mut all[last][run][level];
                    let largest = largest_level[last][run];
                    // The first kind of escape takes something off the level, the
                    // second off the run.
                    if entry.is_none() && largest > 0 && level <= 2 * largest {
                        *entry = short[last][run][level - largest].after(zero).after(escape);
                    }
                    if entry.is_none() && !short[last][0][level].is_none() {
                        let further = longest_run[last][level] + 1;
                        if run >= further && run < 2 * further {
                            let rest = short[last][run - further][level];
                            if !rest.is_none() {
                                *entry = rest.after(zero).after(one).after(escape);
                            }
                        }
                    }
                    level += 1;
                }
                run += 1;
            }
            last += 1;
        }
        Self(all)
    }

    const fn lengths(&self) -> Lengths {
        let mut out = [[[LONGEST as u8; 2]; LEVELS]; 64];
        let mut i = 0;
        while i < 2 * 64 * LEVELS {
            let (last, run, level) = (i % 2, i / 2 % 64, i / 128);
            let code = self.0[last][run][level];
            if !code.is_none() {
                out[run][level][last] = code.length() as u8;
            }
            i += 1;
        }
        out
    }

    /// The codes for all levels behind so many zeros.
    #[inline(always)]
    pub fn after(&self, is_last: bool, run: usize) -> &[Code; LEVELS] {
        &self.0[usize::from(is_last)][run & 63]
    }
}

/// How long the codes are with their signs: by the zeros before a level and its
/// size, if more follow and if not. The last size stands for all larger ones.
pub type Lengths = [[[u8; 2]; LEVELS]; 64];

pub static INTRA_LENGTHS: Lengths = INTRA_EVENTS.lengths();
pub static OTHER_LENGTHS: Lengths = OTHER_EVENTS.lengths();

/// How long the code of a level of this size is, with its sign.
#[cfg(test)]
pub fn length(codes: &[Code; LEVELS], size: i32) -> u32 {
    match codes.get(size as usize) {
        Some(code) if !code.is_none() => code.length(),
        _ => LONGEST,
    }
}

impl Writer {
    #[inline(always)]
    pub fn event(&mut self, codes: &EventCodes, event: Event) {
        let level = event.level();
        let is_negative = u32::from(level < 0);
        match codes.after(event.is_last(), event.run()).get(level.unsigned_abs() as usize) {
            Some(code) if !code.is_none() => self.put(code.0 >> 5 | is_negative, code.length()),
            _ => {
                let run = u32::from(event.is_last()) << 6 | event.run() as u32;
                self.put(0b0_0000_1111 << 7 | run, 16);
                self.put(1 << 13 | (level as u32 & 0xfff) << 1 | 1, 14);
            }
        }
    }

    /// The difference of the DC of a block to what it is predicted to be.
    pub fn dc(&mut self, difference: i32, is_chroma: bool) {
        let size = 32 - difference.unsigned_abs().leading_zeros();
        self.code(DC_SIZES[usize::from(is_chroma)][size as usize]);
        if size > 0 {
            // Negative ones are the opposite of the positive ones.
            let bits = if difference < 0 { difference - 1 } else { difference };
            self.put(bits as u32 & ((1 << size) - 1), size);
            if size > 8 {
                self.flag(true);
            }
        }
    }

    /// A part of a vector that is `difference` away from the predicted one.
    pub fn motion(&mut self, difference: i32, f_code: u32) {
        let (index, rest) = motion_index(difference, f_code);
        self.code(MOTIONS[index]);
        if index > 0 {
            self.flag(wrapped(difference, f_code) < 0);
            if f_code > 1 {
                self.put(rest, f_code - 1);
            }
        }
    }
}

/// The same place on the ring that vectors are on, 7.5.3: with f_code 1 there
/// are 64 steps, and twice as many with every one more.
fn wrapped(difference: i32, f_code: u32) -> i32 {
    let half = 16 << f_code;
    (difference + half).rem_euclid(2 * half) - half
}

/// The place in [`MOTION`] of a difference, and what remains.
fn motion_index(difference: i32, f_code: u32) -> (usize, u32) {
    let size = wrapped(difference, f_code).unsigned_abs();
    if size == 0 {
        return (0, 0);
    }
    let shift = f_code - 1;
    (((size - 1) >> shift) as usize + 1, (size - 1) & ((1 << shift) - 1))
}

/// How many bits [`Writer::motion`] writes.
pub fn motion_length(difference: i32, f_code: u32) -> u32 {
    let (index, _) = motion_index(difference, f_code);
    MOTIONS[index].length() + if index > 0 { f_code } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mpeg2::bits::Bits;
    use crate::codec::mpeg4::texture::read_levels;

    #[test]
    fn every_level_is_read_back() {
        for (codes, reader) in [(&INTRA_EVENTS, &tables::INTRA), (&OTHER_EVENTS, &tables::OTHER)] {
            let mut writer = Writer::default();
            let mut events = Vec::new();
            for run in 0..63 {
                for size in (1..80).chain([127, 128, 2047]) {
                    for level in [size, -size] {
                        let before = writer.len();
                        let first = Event::new(false, run, level);
                        let second = Event::new(true, 62 - run, -level);
                        writer.event(codes, first);
                        let expected = length(codes.after(false, run), size);
                        assert_eq!(writer.len() - before, expected as usize);
                        writer.event(codes, second);
                        events.push([first, second]);
                    }
                }
            }
            writer.fill();
            let bytes = writer.finish();
            let mut bits = Bits::new(&bytes);
            for [first, second] in events {
                let mut read = Vec::new();
                read_levels(&mut bits, reader, 0, |number, size, sign| {
                    read.push((number, (size ^ sign) - sign));
                })
                .unwrap();
                assert_eq!(read, [(first.run(), first.level()), (63, second.level())]);
            }
        }
    }

    #[test]
    fn differences_of_vectors_go_around() {
        for f_code in 1..=7 {
            let half = 16 << f_code;
            for difference in -2 * half..2 * half {
                let mut writer = Writer::default();
                writer.motion(difference, f_code);
                assert_eq!(writer.len(), motion_length(difference, f_code) as usize);
            }
            assert_eq!(motion_length(half, f_code), motion_length(-half, f_code));
            assert_eq!(motion_length(2 * half - 1, f_code), motion_length(-1, f_code));
        }
    }

    #[test]
    fn parts_become_one() {
        let mut whole = Writer::default();
        let mut parts = Writer::default();
        for i in 0..100u32 {
            let mut part = Writer::default();
            for j in 0..i % 7 {
                let count = (i * 5 + j * 3) % 32 + 1;
                let value = i.wrapping_mul(0x9e37_79b9) >> (32 - count);
                whole.put(value, count);
                part.put(value, count);
            }
            parts.append(&part);
        }
        assert_eq!(whole.len(), parts.len());
        whole.fill();
        parts.fill();
        assert_eq!(whole.finish(), parts.finish());
    }
}
