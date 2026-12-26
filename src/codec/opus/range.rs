//! The range decoder (RFC 6716, section 4.1).
//!
//! An Opus frame is written from both ends: range-coded symbols from the front,
//! raw bits from the back. Reading past the data gives zeros, as section 4.1.2.1
//! asks, so nothing here can fail: a caller that needs to know compares
//! [`RangeDecoder::tell`] with the size of its frame.

/// `tell_frac` and the bit allocation count in 1/8 bit: `1 << FRAC_BITS` is one.
pub(crate) const FRAC_BITS: u32 = 3;

/// The number of bits needed to write `x`: 0 for 0, 1 for 1, 3 for 4 to 7.
pub(crate) fn bit_length(x: u32) -> u32 {
    32 - x.leading_zeros()
}

/// `rng` never falls below this (exclusive) between two symbols.
const RANGE_BOTTOM: u32 = 1 << 23;
/// Integers above this many bits send their low bits raw.
const MAX_CODED_BITS: u32 = 8;

pub(crate) struct RangeDecoder<'a> {
    data: &'a [u8],
    /// Bytes taken from the front, and from the back.
    front: usize,
    back: usize,
    /// The size of the current range, and how far the code value is below its
    /// top.
    range: u32,
    value: u32,
    /// The last byte taken from the front, one bit of which is still unused.
    last_byte: u32,
    /// Raw bits taken from the back but not yet handed out.
    raw: u32,
    raw_bits: u32,
    /// Bits used so far, before the correction for what is left of `range`.
    bits_used: u32,
    /// The size of one step of the total frequency given to `cumulative`.
    step: u32,
}

impl<'a> RangeDecoder<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let mut decoder = RangeDecoder {
            data,
            front: 0,
            back: 0,
            range: 1 << 7,
            value: 0,
            last_byte: 0,
            raw: 0,
            raw_bits: 0,
            // One more than the bits the first `normalise` leaves unread, so
            // that `tell` starts at 1.
            bits_used: 9,
            step: 0,
        };
        decoder.last_byte = decoder.front_byte();
        decoder.value = 127 - (decoder.last_byte >> 1);
        decoder.normalise();
        decoder
    }

    /// The frame's size in bytes, without what `drop_end` took away.
    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }

    /// Takes `bytes` off the end: they hold a redundant CELT frame. Must come
    /// before any raw bits are read.
    pub(crate) fn drop_end(&mut self, bytes: usize) {
        self.data = &self.data[..self.data.len().saturating_sub(bytes)];
    }

    fn front_byte(&mut self) -> u32 {
        match self.data.get(self.front) {
            Some(&byte) => {
                self.front += 1;
                u32::from(byte)
            }
            None => 0,
        }
    }

    fn back_byte(&mut self) -> u32 {
        if self.back < self.data.len() {
            self.back += 1;
            u32::from(self.data[self.data.len() - self.back])
        } else {
            0
        }
    }

    /// Section 4.1.2.1: scale the range up again and take in more of the code.
    fn normalise(&mut self) {
        while self.range <= RANGE_BOTTOM {
            self.bits_used += 8;
            self.range <<= 8;
            // Eight bits: the lowest of the last byte, then the top seven of
            // the next.
            let next = self.front_byte();
            let symbol = ((self.last_byte << 8 | next) >> 1) & 0xff;
            self.last_byte = next;
            self.value = ((self.value << 8) + (255 - symbol)) & 0x7fff_ffff;
        }
    }

    /// First half of reading a symbol: where in `0..total` the code falls.
    /// `update` must follow with the symbol's place in the same `total`.
    pub(crate) fn cumulative(&mut self, total: u32) -> u32 {
        self.step = self.range / total;
        total - (self.value / self.step + 1).min(total)
    }

    /// `cumulative` for a total of `1 << bits`.
    pub(crate) fn cumulative_bits(&mut self, bits: u32) -> u32 {
        self.step = self.range >> bits;
        (1 << bits) - (self.value / self.step + 1).min(1 << bits)
    }

    /// Second half: the symbol was the one that covers `low..high` of `total`.
    pub(crate) fn update(&mut self, low: u32, high: u32, total: u32) {
        let above = self.step * (total - high);
        self.value -= above;
        self.range = if low > 0 {
            self.step * (high - low)
        } else {
            self.range - above
        };
        self.normalise();
    }

    /// One bit that is set with a chance of 1 in `1 << log`.
    pub(crate) fn bit(&mut self, log: u32) -> bool {
        let part = self.range >> log;
        let set = self.value < part;
        if set {
            self.range = part;
        } else {
            self.value -= part;
            self.range -= part;
        }
        self.normalise();
        set
    }

    /// A symbol from a table of `256 >> (8 - bits)` minus the cumulative
    /// frequency after each symbol. The table's last entry is 0.
    pub(crate) fn symbol(&mut self, table: &[u8], bits: u32) -> usize {
        let step = self.range >> bits;
        let mut above = self.range;
        let mut index = 0;
        loop {
            let top = above;
            above = step * u32::from(table[index]);
            if self.value >= above || index + 1 == table.len() {
                self.value -= above;
                self.range = top - above;
                self.normalise();
                return index;
            }
            index += 1;
        }
    }

    /// A number in `0..count`, all equally likely (section 4.1.5). `count` is at
    /// least 2. A damaged frame can hold one that is too large: that gives the
    /// largest.
    pub(crate) fn uniform(&mut self, count: u32) -> u32 {
        let largest = count - 1;
        let bits = bit_length(largest);
        if bits <= MAX_CODED_BITS {
            let value = self.cumulative(count);
            self.update(value, value + 1, count);
            return value;
        }
        let low_bits = bits - MAX_CODED_BITS;
        let total = (largest >> low_bits) + 1;
        let high = self.cumulative(total);
        self.update(high, high + 1, total);
        (high << low_bits | self.raw_bits(low_bits)).min(largest)
    }

    /// `count` raw bits (at most 25) from the end of the frame (section 4.1.4).
    pub(crate) fn raw_bits(&mut self, count: u32) -> u32 {
        while self.raw_bits < count {
            self.raw |= self.back_byte() << self.raw_bits;
            self.raw_bits += 8;
        }
        let value = self.raw & ((1 << count) - 1);
        self.raw >>= count;
        self.raw_bits -= count;
        self.bits_used += count;
        value
    }

    /// Bits used so far, rounded up (section 4.1.6.1).
    pub(crate) fn tell(&self) -> u32 {
        self.bits_used - bit_length(self.range)
    }

    /// Bits used so far in 1/8 bit, rounded up (section 4.1.6.2): the logarithm
    /// of the range, one binary digit at a time.
    pub(crate) fn tell_frac(&self) -> u32 {
        let mut length = bit_length(self.range);
        let mut mantissa = self.range >> (length - 16);
        for _ in 0..FRAC_BITS {
            mantissa = (mantissa * mantissa) >> 15;
            let carry = mantissa >> 16;
            length = length << 1 | carry;
            mantissa >>= carry;
        }
        (self.bits_used << FRAC_BITS) - length
    }

    /// Counts the whole frame as used, so that everything after is left out: a
    /// silent CELT frame ends after its first bit.
    pub(crate) fn use_all(&mut self) {
        let size = self.data.len() as u32 * 8;
        self.bits_used += size.saturating_sub(self.tell());
    }

    /// The state both ends of the link must agree on, as test vectors store it.
    pub(crate) fn final_range(&self) -> u32 {
        self.range
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_chances_read_the_bits_of_the_data() {
        // At the start the range is 2^31, and the value is 2^31 - 1 less the first
        // 31 bits: 0x5a800000 for these bytes, so 0x257fffff.
        let mut range = RangeDecoder::new(&[0b1011_0101, 0, 0, 0, 0]);
        assert_eq!((range.range, range.value), (1 << 31, 0x257f_ffff));
        assert_eq!(range.tell(), 1);
        // Below half of the range means a set bit; otherwise that half comes off.
        assert!(range.bit(1));
        assert_eq!((range.range, range.value), (1 << 30, 0x257f_ffff));
        assert!(!range.bit(1));
        assert_eq!((range.range, range.value), (1 << 29, 0x057f_ffff));
        // Four symbols of a quarter each: the next two bits, 11.
        assert_eq!(range.symbol(&[192, 128, 64, 0], 8), 3);
        assert_eq!((range.range, range.value), (1 << 27, 0x057f_ffff));
        assert_eq!(range.tell(), 5);
        // One of eight: the next three bits, 010.
        assert_eq!(range.uniform(8), 0b010);
        assert_eq!(range.tell(), 8);
        // The range is 2^24 now. One more bit leaves 2^23, which is too small, so
        // eight more bits come in.
        assert_eq!(range.range, 1 << 24);
        range.bit(1);
        assert_eq!(range.range, 1 << 31);
        assert_eq!(range.tell(), 9);
    }

    #[test]
    fn raw_bits_come_from_the_end_lowest_first() {
        let mut range = RangeDecoder::new(&[0, 0, 0, 0, 0, 0b1010_0101, 0b1100_0011]);
        assert_eq!(range.raw_bits(3), 0b011);
        // Five bits are left of the last byte; two more come from the one before.
        assert_eq!(range.raw_bits(7), 0b01_11000);
        assert_eq!(range.raw_bits(6), 0b101001);
        assert_eq!(range.raw_bits(0), 0);
        assert_eq!(range.tell(), 1 + 16);
        // Past the front of the data there are only zeros.
        let mut range = RangeDecoder::new(&[0xff]);
        assert_eq!(range.raw_bits(12), 0xff);
        assert_eq!(range.raw_bits(25), 0);
    }

    #[test]
    fn reads_what_the_reference_wrote() {
        // Written with the RFC's `entenc.c`, which also gave the bit counts in 1/8
        // and the ranges after each step.
        let mut data = [0; 24];
        data[..3].copy_from_slice(&[0xf8, 0x6d, 0x38]);
        data[21..].copy_from_slice(&[0x5a, 0x1e, 0xa5]);
        let mut range = RangeDecoder::new(&data);
        let mut used = vec![range.tell_frac()];
        let mut ranges = vec![range.final_range()];
        let mut step = |range: &mut RangeDecoder, read: u32, wrote: u32| {
            assert_eq!(read, wrote);
            used.push(range.tell_frac());
            ranges.push(range.final_range());
        };
        let bit = range.bit(15);
        step(&mut range, bit.into(), 0);
        let bit = range.bit(3);
        step(&mut range, bit.into(), 1);
        let symbol = range.symbol(&[25, 23, 2, 0], 5);
        step(&mut range, symbol as u32, 2);
        let number = range.uniform(6);
        step(&mut range, number, 4);
        let raw = range.raw_bits(10);
        step(&mut range, raw, 0x2a5);
        let number = range.uniform(3_000_000);
        step(&mut range, number, 1_234_567);
        let place = range.cumulative(60);
        range.update(20, 25, 60);
        step(&mut range, u32::from((20..25).contains(&place)), 1);
        let place = range.cumulative_bits(7);
        range.update(100, 103, 128);
        step(&mut range, u32::from((100..103).contains(&place)), 1);
        assert_eq!(used, [8, 9, 33, 37, 58, 138, 310, 339, 382]);
        assert_eq!(
            ranges,
            [
                2_147_483_648,
                2_147_418_112,
                268_427_264,
                176_155_392,
                29_359_232,
                29_359_232,
                40_847_616,
                871_415_040,
                20_423_790
            ]
        );
    }

    #[test]
    fn numbers_past_the_end_give_the_largest() {
        // 257 values take 129 coded ones and a raw bit, which could mean 257.
        let mut range = RangeDecoder::new(&[0xff; 8]);
        assert_eq!(range.uniform(257), 256);
    }

    #[test]
    fn bytes_can_be_taken_off_the_end() {
        let mut range = RangeDecoder::new(&[0, 0, 0, 0, 0, 0x12, 0x34]);
        range.drop_end(1);
        assert_eq!(range.len(), 6);
        assert_eq!(range.raw_bits(8), 0x12);
        range.drop_end(100);
        assert_eq!(range.len(), 0);
    }

    #[test]
    fn a_silent_frame_counts_as_used_up() {
        let mut range = RangeDecoder::new(&[0xff; 5]);
        range.use_all();
        assert_eq!(range.tell(), 40);
        range.use_all();
        assert_eq!(range.tell(), 40);
    }
}
