//! Reading the bits of a packet: the lowest bit of the first byte comes first
//! (section 2 of the specification).

use super::damaged;
use crate::Error;

/// A reader over one packet.
///
/// The end of a packet means different things in different places, so
/// [`Self::take`] only says that it was reached, and [`Self::read`], for the
/// headers, makes it an error.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// The next byte that is not in `buffer` yet.
    next: usize,
    /// The next bits, from the lowest one on. Above the `count` that are good
    /// there can be more, which come from `data[next]`.
    buffer: u64,
    count: u32,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        BitReader { data, next: 0, buffer: 0, count: 0 }
    }

    /// Fill the buffer to 56 bits or more, or with all that are left.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(bytes) = self.data.get(self.next..).and_then(|rest| rest.first_chunk()) {
            self.buffer |= u64::from_le_bytes(*bytes) << self.count;
            let whole = (63 - self.count) / 8;
            self.next += whole as usize;
            self.count += 8 * whole;
        } else {
            self.refill_at_the_end();
        }
    }

    #[cold]
    fn refill_at_the_end(&mut self) {
        while self.count < 56 {
            let Some(&byte) = self.data.get(self.next) else {
                break;
            };
            self.buffer |= u64::from(byte) << self.count;
            self.next += 1;
            self.count += 8;
        }
    }

    /// The next bits and how many of them there are: at least 32, or all that
    /// are left. The bits behind them are of no use.
    #[inline(always)]
    pub(crate) fn peek(&mut self) -> (u64, u32) {
        if self.count < 32 {
            self.refill();
        }
        (self.buffer, self.count)
    }

    /// Leave out `count` bits, at most as many as [`Self::peek`] gave.
    #[inline(always)]
    pub(crate) fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.count);
        self.buffer >>= count;
        self.count -= count;
    }

    /// The next `count` bits, at most 32, as a number, or `None` when the
    /// packet ends before that. Then nothing can be read any more.
    #[inline(always)]
    pub(crate) fn take(&mut self, count: u32) -> Option<u32> {
        debug_assert!(count <= 32);
        let (bits, available) = self.peek();
        if count > available {
            self.finish();
            return None;
        }
        self.skip(count);
        Some((bits & ((1 << count) - 1)) as u32)
    }

    /// Go to the end of the packet.
    pub(crate) fn finish(&mut self) {
        (self.next, self.buffer, self.count) = (self.data.len(), 0, 0);
    }

    /// As [`Self::take`], for a header, which must not end early.
    pub(crate) fn read(&mut self, count: u32) -> Result<u32, Error> {
        self.take(count).ok_or_else(|| damaged("header is cut short"))
    }

    pub(crate) fn read_flag(&mut self) -> Result<bool, Error> {
        Ok(self.read(1)? == 1)
    }

    /// How many bits are left.
    pub(crate) fn left(&self) -> u64 {
        (self.data.len() - self.next) as u64 * 8 + u64::from(self.count)
    }
}

/// The number of the highest bit that is set, counted from 1, and 0 for 0: the
/// specification's `ilog`.
pub(crate) fn bit_length(value: u32) -> u32 {
    u32::BITS - value.leading_zeros()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_specifications_example_is_read_back() {
        // Section 2.1.6 writes 12 in 4 bits, -1 in 3, 17 in 7 and 6969 in 13.
        let mut reader = BitReader::new(&[0b1111_1100, 0b0100_1000, 0b1100_1110, 0b0000_0110]);
        let read = [4, 3, 7, 13].map(|count| reader.take(count).unwrap());
        assert_eq!(read, [12, 7, 17, 6969]);
        assert_eq!(reader.left(), 5);
        assert_eq!(reader.take(6), None);
        assert_eq!((reader.left(), reader.take(0), reader.take(1)), (0, Some(0), None));
    }

    #[test]
    fn any_mix_of_widths_gives_the_same_bits() {
        let data: Vec<u8> = (0..200u32).map(|i| (i * 73 % 251) as u8).collect();
        let bit = |n: usize| u64::from(data[n / 8] >> (n % 8) & 1);
        for step in 1..=11 {
            let mut reader = BitReader::new(&data);
            let mut at = 0;
            let mut width = 1;
            while at + width <= 1600 {
                let expected = (0..width).fold(0, |value, n| value | bit(at + n) << n);
                assert_eq!(reader.take(width as u32), Some(expected as u32), "bit {at}");
                at += width;
                assert_eq!(reader.left(), 1600 - at as u64);
                width = (width + step) % 33;
            }
            assert!(reader.take(width as u32).is_none());
        }
    }

    #[test]
    fn bit_lengths_are_those_of_the_specification() {
        let lengths = [0, 1, 2, 3, 4, 7, u32::MAX].map(bit_length);
        assert_eq!(lengths, [0, 1, 2, 2, 3, 3, 32]);
    }
}
