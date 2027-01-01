//! Reading the bits of a packet, the highest of each byte first (section 5.2).

/// Behind the last byte there are zeros, and [`Self::missing`] tells how many of
/// them were read.
#[derive(Clone)]
pub struct Bits<'a> {
    data: &'a [u8],
    /// The next byte that is not in `window` as a whole.
    at: usize,
    /// The next bits, the first of them on top. `left` of them count. Those below
    /// are either zeros or the right ones too.
    window: u64,
    left: u32,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Bits { data, at: 0, window: 0, left: 0 }
    }

    /// Makes sure that at least 56 bits can be looked at.
    #[inline(always)]
    pub fn fill(&mut self) {
        if let Some(bytes) = self.data.get(self.at..).and_then(|rest| rest.first_chunk::<8>()) {
            self.window |= u64::from_be_bytes(*bytes) >> self.left;
            self.at += ((63 - self.left) >> 3) as usize;
            self.left |= 56;
        } else {
            self.fill_near_end();
        }
    }

    #[cold]
    fn fill_near_end(&mut self) {
        while self.left < 56 {
            let byte = self.data.get(self.at).copied().unwrap_or(0);
            self.window |= u64::from(byte) << (56 - self.left);
            self.at += 1;
            self.left += 8;
        }
    }

    /// The next `count` bits, 1 to 32 of them. [`Self::fill`] comes before it.
    #[inline(always)]
    pub fn peek(&self, count: u32) -> u32 {
        (self.window >> (64 - count)) as u32
    }

    /// Goes on by `count` bits that were looked at.
    #[inline(always)]
    pub fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.left);
        self.window <<= count;
        self.left -= count;
    }

    /// The next `count` bits, up to 32 of them.
    #[inline]
    pub fn read(&mut self, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        if self.left < count {
            self.fill();
        }
        let value = self.peek(count);
        self.skip(count);
        value
    }

    #[inline]
    pub fn flag(&mut self) -> bool {
        self.read(1) == 1
    }

    /// How many ones follow, up to `most`. The zero that ends them is read, too.
    #[inline]
    pub fn ones(&mut self, most: u32) -> u32 {
        if self.left < 32 {
            self.fill();
        }
        let ones = self.window.leading_ones().min(most);
        self.skip(ones + u32::from(ones < most));
        ones
    }

    /// How many bits were read that the packet does not have.
    pub fn missing(&self) -> usize {
        (8 * self.at - self.left as usize).saturating_sub(8 * self.data.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every number of bits from every place, against a plain reading.
    #[test]
    fn bits_come_in_the_order_of_the_specification() {
        let data: Vec<u8> = (0..40u32).map(|i| (i * i * 37 + 11) as u8).collect();
        let plain = |at: usize| data.get(at / 8).is_some_and(|byte| byte >> (7 - at % 8) & 1 == 1);
        for first in 0..70 {
            let mut bits = Bits::new(&data);
            let mut at = 0;
            let mut count = first % 33;
            while at < 8 * data.len() + 100 {
                let expected = (at..at + count).fold(0, |value, at| value << 1 | u32::from(plain(at)));
                assert_eq!(bits.read(count as u32), expected, "{count} bits at {at}");
                at += count;
                assert_eq!(bits.missing(), at.saturating_sub(8 * data.len()));
                count = (count * 7 + first + 1) % 33;
            }
        }
    }

    #[test]
    fn ones_are_counted_up_to_a_limit() {
        let mut bits = Bits::new(&[0b1110_1111, 0b1111_0101, 0xff, 0xff]);
        assert_eq!([(); 4].map(|()| bits.ones(6)), [3, 6, 2, 1]);
        assert_eq!(bits.ones(6), 6);
        assert_eq!(bits.ones(6), 6);
        assert_eq!((bits.ones(6), bits.missing()), (5, 1));
        assert_eq!((bits.ones(6), bits.missing()), (0, 2));
    }
}
