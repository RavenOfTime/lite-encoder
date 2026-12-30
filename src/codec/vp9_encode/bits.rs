//! Writing the two kinds of bits a VP9 frame has: plain ones in the
//! uncompressed header, and those of the boolean coder everywhere else.

use super::places::Row;

/// Fields of a fixed length, most significant bit first (spec 9.1).
#[derive(Debug, Default)]
pub(super) struct BitWriter {
    bytes: Vec<u8>,
    /// How many bits the last byte is still short of.
    room: u32,
}

impl BitWriter {
    /// The low `count` bits of `value`.
    pub(super) fn put(&mut self, value: u32, count: u32) {
        for at in (0..count).rev() {
            if self.room == 0 {
                self.bytes.push(0);
                self.room = 8;
            }
            self.room -= 1;
            if let Some(last) = self.bytes.last_mut() {
                *last |= ((value >> at & 1) as u8) << self.room;
            }
        }
    }

    pub(super) fn flag(&mut self, value: bool) {
        self.put(value.into(), 1);
    }

    /// s( n ): `count` bits of size and one of sign.
    pub(super) fn signed(&mut self, value: i32, count: u32) {
        self.put(value.unsigned_abs(), count);
        self.flag(value < 0);
    }

    /// Everything so far, filled up with zeros to a whole byte.
    pub(super) fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// The boolean encoder: spec 9.2 the other way round.
///
/// The decoder holds a number of which the top 8 bits lie between 0 and
/// `range`. `low` is the least number that leads it through all decisions so
/// far, with the 8 bits that are still open at its lower end. Above them come
/// `held` bits that only a carry can still change, and they are given away 32
/// at a time.
#[derive(Debug, Clone)]
pub(super) struct BoolWriter {
    low: u64,
    range: u32,
    held: u32,
    bytes: Vec<u8>,
}

impl BoolWriter {
    pub(super) fn new() -> Self {
        let mut writer = BoolWriter { low: 0, range: 255, held: 0, bytes: Vec::new() };
        // The marker bit (9.2.1).
        writer.put(false, 128);
        writer
    }

    /// One decision; `probability` is that of `false`, in parts of 256.
    #[inline(always)]
    pub(super) fn put(&mut self, value: bool, probability: u8) {
        let split = 1 + (((self.range - 1) * u32::from(probability)) >> 8);
        let (low, range) =
            if value { (self.low + u64::from(split), self.range - split) } else { (self.low, split) };
        let shift = range.leading_zeros() - 24;
        self.range = range << shift;
        self.low = low << shift;
        self.held += shift;
        if self.held >= 40 {
            self.give();
        }
    }

    /// Symbols that were put down before: twice the place of the probability,
    /// and the bit.
    pub(super) fn replay(&mut self, tape: &[u16], probabilities: &Row) {
        for &symbol in tape {
            self.put(symbol & 1 == 1, probabilities.get(usize::from(symbol >> 1)));
        }
    }

    /// The low `count` bits of `value`, the most significant one first.
    pub(super) fn literal(&mut self, value: u32, count: u32) {
        for at in (0..count).rev() {
            self.put(value >> at & 1 == 1, 128);
        }
    }

    /// Moves the uppermost 32 of the held bits into `bytes`.
    #[inline(never)]
    fn give(&mut self) {
        self.held -= 32;
        let below = 8 + self.held;
        let word = self.low >> below;
        self.low &= (1 << below) - 1;
        if word >> 32 == 1 {
            self.carry();
        }
        self.bytes.extend_from_slice(&(word as u32).to_be_bytes());
    }

    /// Adds one to the number that `bytes` are. It never leaves their top: the
    /// first bit is always 0.
    fn carry(&mut self) {
        for byte in self.bytes.iter_mut().rev() {
            *byte = byte.wrapping_add(1);
            if *byte != 0 {
                return;
            }
        }
    }

    /// The end: all that the decoder reads, and nothing after it.
    pub(super) fn finish(mut self) -> Vec<u8> {
        if self.held >= 32 {
            self.give();
        }
        // The held bits and the 8 open ones, filled up with zeros.
        let count = self.held + 8;
        if self.low >> count == 1 {
            self.carry();
        }
        let rest = (self.low & ((1 << count) - 1)) << (64 - count);
        self.bytes.extend_from_slice(&rest.to_be_bytes()[..count.div_ceil(8) as usize]);
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vp9::bits::{BitReader, BoolDecoder};

    #[test]
    fn the_decoder_reads_what_was_written() {
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 16
        };
        for length in (0..80).chain([1000, 20_000]) {
            // Likely and unlikely ones, and runs that make the carry go far.
            let symbols: Vec<(bool, u8)> = (0..length)
                .map(|_| {
                    let probability = [1, 255, 128, (next() % 255 + 1) as u8][(next() % 4) as usize];
                    (next() % 256 >= u32::from(probability), probability)
                })
                .collect();
            let mut writer = BoolWriter::new();
            symbols.iter().for_each(|&(value, probability)| writer.put(value, probability));
            let bytes = writer.finish();
            let mut decoder = BoolDecoder::new(&bytes).expect("the marker bit is there");
            for (i, &(value, probability)) in symbols.iter().enumerate() {
                assert_eq!(decoder.read_bool(probability), value, "{i} of {length}");
            }
            assert!(decoder.exit().is_ok(), "{length}: the data ends too early");
        }
    }

    #[test]
    fn plain_fields_come_back() {
        let mut writer = BitWriter::default();
        writer.put(2, 2);
        writer.flag(true);
        writer.put(0x49_8342, 24);
        writer.signed(-5, 4);
        let bytes = writer.finish();
        assert_eq!(bytes.len(), 4);
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.f(2).ok(), Some(2));
        assert_eq!(reader.bit().ok(), Some(true));
        assert_eq!(reader.f(24).ok(), Some(0x49_8342));
        assert_eq!(reader.s(4).ok(), Some(-5));
    }
}
