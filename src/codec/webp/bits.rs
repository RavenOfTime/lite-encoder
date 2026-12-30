//! Reading and writing the bits of a lossless picture, the lowest of a byte
//! first, and its prefix codes (section 3.7.2.1).

use crate::{Error, Result};

/// No code is longer than this.
pub const MOST_BITS: usize = 15;

/// The order in which the lengths of the codes for lengths come.
pub const LENGTH_ORDER: [usize; 19] =
    [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Reads bits. Behind the end are zeros, and [`Bits::check`] says so.
pub struct Bits<'a> {
    data: &'a [u8],
    /// Where the next byte is, which can be behind the end.
    at: usize,
    held: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Bits { data, at: 0, held: 0, count: 0 }
    }

    /// Have at least 56 bits in `held`.
    #[inline(always)]
    pub fn fill(&mut self) {
        let next = match self.data.get(self.at..).and_then(|rest| rest.first_chunk()) {
            Some(&next) => u64::from_le_bytes(next),
            None => self.last_bytes(),
        };
        self.held |= next << self.count;
        self.at += (63 - self.count as usize) >> 3;
        self.count |= 56;
    }

    #[cold]
    fn last_bytes(&self) -> u64 {
        let rest = self.data.get(self.at..).unwrap_or(&[]);
        rest.iter().rev().fold(0, |all, &byte| all << 8 | u64::from(byte))
    }

    /// Up to 32 bits.
    pub fn read(&mut self, count: u32) -> u32 {
        self.fill();
        self.take(count)
    }

    /// The same where [`Self::fill`] was called before.
    #[inline(always)]
    pub fn take(&mut self, count: u32) -> u32 {
        let value = self.held & ((1 << count) - 1);
        self.held >>= count;
        self.count -= count;
        value as u32
    }

    /// An error if more was read than there is.
    pub fn check(&self) -> Result<()> {
        if self.at * 8 - self.count as usize > self.data.len() * 8 {
            return Err(Error::Decode("a WebP picture that is cut short".into()));
        }
        Ok(())
    }
}

/// A code with at most this many bits is found in one step.
const ROOT_BITS: u32 = 8;

/// The tables of all prefix codes of a picture.
///
/// An entry has a symbol above the 8 bits that say how long its code is. A
/// length above [`ROOT_BITS`] stands for a second table: the entry then has its
/// place, and how many bits more choose from it.
#[derive(Default)]
pub struct Codes {
    entries: Vec<u32>,
}

/// One of them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Code {
    start: u32,
    mask: u32,
}

impl Codes {
    /// The next symbol. At least 15 bits have to be there.
    #[inline(always)]
    pub fn symbol(&self, code: Code, bits: &mut Bits) -> u32 {
        let entry = self.entries[code.start as usize + (bits.held as u32 & code.mask) as usize];
        let length = entry & 0xff;
        if length <= ROOT_BITS {
            bits.take(length);
            return entry >> 8;
        }
        bits.take(ROOT_BITS);
        let place = bits.held as u32 & ((1 << (length - ROOT_BITS)) - 1);
        let entry = self.entries[((entry >> 8) + place) as usize];
        bits.take(entry & 0xff);
        entry >> 8
    }

    /// The symbol of a code that has only one.
    pub fn only_symbol(&self, code: Code) -> Option<u32> {
        let entry = self.entries[code.start as usize];
        (entry & 0xff == 0).then_some(entry >> 8)
    }

    /// Make the tables for a code by the length that each symbol has in it, 0
    /// for one that isn't used.
    pub fn add(&mut self, lengths: &[u8]) -> Result<Code> {
        let start = self.entries.len() as u32;
        let mut counts = [0u32; MOST_BITS + 1];
        for &length in lengths {
            counts[usize::from(length)] += 1;
        }
        let used = lengths.len() as u32 - counts[0];
        if used <= 1 {
            // Takes no bits, whatever its length says.
            let only = lengths.iter().position(|&length| length > 0).unwrap_or(0);
            self.entries.push((only as u32) << 8);
            return Ok(Code { start, mask: 0 });
        }
        counts[0] = 0;
        let mut next = [0u32; MOST_BITS + 2];
        for length in 1..=MOST_BITS {
            next[length + 1] = (next[length] + counts[length]) << 1;
        }
        if next[MOST_BITS + 1] != 2 << MOST_BITS {
            return Err(Error::Decode("a prefix code with holes in a WebP picture".into()));
        }
        let longest = counts.iter().rposition(|&count| count > 0).unwrap_or(1) as u32;
        let root = longest.min(ROOT_BITS);
        self.entries.resize(start as usize + (1 << root), 0);
        // The codes in order, with the first bit that is read as the lowest.
        let mut codes = [0u16; 256 + 24 + (1 << 11)];
        // How many bits come behind each start of 8 bits.
        let mut more = [0u8; 1 << ROOT_BITS];
        for (code, &length) in codes.iter_mut().zip(lengths) {
            if length > 0 {
                let place = &mut next[usize::from(length)];
                *code = (*place as u16).reverse_bits() >> (16 - length);
                *place += 1;
                if u32::from(length) > ROOT_BITS {
                    let more = &mut more[usize::from(*code & 0xff)];
                    *more = (*more).max(length - ROOT_BITS as u8);
                }
            }
        }
        for (place, &more) in more.iter().enumerate().filter(|(_, more)| **more > 0) {
            let table = self.entries.len();
            self.entries[start as usize + place] = (table as u32) << 8 | (ROOT_BITS + u32::from(more));
            self.entries.resize(table + (1 << more), 0);
        }
        for (symbol, (&code, &length)) in codes.iter().zip(lengths).enumerate() {
            let (code, length) = (usize::from(code), u32::from(length));
            if length == 0 {
                continue;
            }
            let (table, size, code, length) = if length <= ROOT_BITS {
                (start as usize, root, code, length)
            } else {
                let link = self.entries[start as usize + (code & 0xff)];
                ((link >> 8) as usize, (link & 0xff) - ROOT_BITS, code >> ROOT_BITS, length - ROOT_BITS)
            };
            for entry in self.entries[table..table + (1 << size)][code..].iter_mut().step_by(1 << length) {
                *entry = (symbol as u32) << 8 | length;
            }
        }
        Ok(Code { start, mask: (1 << root) - 1 })
    }

    /// Read the lengths of a code for `size` symbols, and make its tables.
    pub fn read(&mut self, bits: &mut Bits, size: usize, lengths: &mut Vec<u8>) -> Result<Code> {
        let wrong = |what: &str| Err(Error::Decode(format!("{what} in a prefix code of a WebP picture")));
        lengths.clear();
        lengths.resize(size, 0);
        if bits.read(1) == 1 {
            let count = bits.read(1) + 1;
            let width = if bits.read(1) == 1 { 8 } else { 1 };
            for width in [width, 8].into_iter().take(count as usize) {
                match lengths.get_mut(bits.read(width) as usize) {
                    Some(length) => *length = 1,
                    None => return wrong("an unknown symbol"),
                }
            }
            return self.add(lengths);
        }
        let mut first = [0u8; 19];
        let count = 4 + bits.read(4) as usize;
        for &symbol in &LENGTH_ORDER[..count] {
            first[symbol] = bits.read(3) as u8;
        }
        let mut left = size;
        if bits.read(1) == 1 {
            let width = 2 + 2 * bits.read(3);
            left = 2 + bits.read(width) as usize;
            if left > size {
                return wrong("too many symbols");
            }
        }
        // It is only needed here.
        let end = self.entries.len();
        let code = self.add(&first)?;
        let (mut at, mut last) = (0, 8);
        while at < size && left > 0 {
            left -= 1;
            bits.fill();
            let (length, times) = match self.symbol(code, bits) {
                16 => (last, 3 + bits.take(2)),
                17 => (0, 3 + bits.take(3)),
                18 => (0, 11 + bits.take(7)),
                length => {
                    if length > 0 {
                        last = length as u8;
                    }
                    (length as u8, 1)
                }
            };
            match lengths.get_mut(at..at + times as usize) {
                Some(places) => places.fill(length),
                None => return wrong("too many lengths"),
            }
            at += times as usize;
        }
        self.entries.truncate(end);
        bits.check()?;
        self.add(lengths)
    }
}

/// Writes bits, the first into the lowest place.
#[derive(Default)]
pub struct Writer {
    bytes: Vec<u8>,
    held: u64,
    count: u32,
}

impl Writer {
    /// Up to 32 bits.
    #[inline(always)]
    pub fn put(&mut self, value: u32, count: u32) {
        self.held |= u64::from(value) << self.count;
        self.count += count;
        if self.count >= 32 {
            self.bytes.extend_from_slice(&(self.held as u32).to_le_bytes());
            self.held >>= 32;
            self.count -= 32;
        }
    }

    /// How many bits there are.
    pub fn len(&self) -> usize {
        self.bytes.len() * 8 + self.count as usize
    }

    pub fn finish(mut self) -> Vec<u8> {
        let rest = self.held.to_le_bytes();
        self.bytes.extend_from_slice(&rest[..self.count.div_ceil(8) as usize]);
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_come_from_the_lowest_on() {
        let data: Vec<u8> = (1..=20).collect();
        let mut bits = Bits::new(&data);
        assert_eq!(bits.read(4), 1);
        assert_eq!(bits.read(12), 0x020);
        assert_eq!(bits.read(32), 0x0605_0403);
        for byte in 7..=20 {
            assert_eq!(bits.read(8), byte);
            bits.check().unwrap();
        }
        assert_eq!(bits.read(1), 0);
        assert!(bits.check().is_err());
    }

    #[test]
    fn codes_of_every_length_are_found() {
        // 1, 2, 3 up to 15 bits, and one more of 15.
        let lengths: Vec<u8> = (1..=15).chain([15]).collect();
        let mut codes = Codes::default();
        let code = codes.add(&lengths).unwrap();
        for (symbol, &length) in lengths.iter().enumerate() {
            // As many ones as it is long, but a zero at the end of all but the last.
            let ones = if symbol == 15 { 15 } else { u32::from(length) - 1 };
            let data = ((1u32 << ones) - 1).to_le_bytes();
            let mut bits = Bits::new(&data);
            bits.fill();
            let before = bits.count;
            assert_eq!(codes.symbol(code, &mut bits), symbol as u32);
            assert_eq!(before - bits.count, u32::from(length));
        }
    }

    #[test]
    fn codes_with_holes_are_refused() {
        let mut codes = Codes::default();
        for lengths in [&[1u8, 2][..], &[1, 1, 1], &[2, 2, 2], &[15, 15]] {
            assert!(codes.add(lengths).is_err(), "{lengths:?}");
        }
        // One symbol alone takes no bits.
        let code = codes.add(&[0, 0, 7]).unwrap();
        assert_eq!(codes.only_symbol(code), Some(2));
        let code = codes.add(&[1, 0, 1]).unwrap();
        assert_eq!(codes.only_symbol(code), None);
    }
}
