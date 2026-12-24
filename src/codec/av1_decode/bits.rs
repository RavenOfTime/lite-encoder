//! The bit reader for AV1 headers: the parsing process for f(n) (8.1) and
//! the descriptors built on it, su(n), ns(n), le(n), leb128() and uvlc()
//! (4.10).

use crate::Error;

/// Reads a run of bytes from the most significant bit of each byte down.
#[derive(Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Position in bits from the start of `data`.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    /// `get_position()`: how many bits have been read.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// The bits not read yet.
    pub fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.pos
    }

    pub fn bit(&mut self) -> Result<bool, Error> {
        let Some(&byte) = self.data.get(self.pos >> 3) else {
            return Err(Error::Decode("AV1 header ends too early".into()));
        };
        let bit = byte >> (7 - (self.pos & 7)) & 1;
        self.pos += 1;
        Ok(bit != 0)
    }

    /// f(n) for n up to 32.
    pub fn f(&mut self, n: u32) -> Result<u32, Error> {
        debug_assert!(n <= 32);
        let mut value = 0u32;
        for _ in 0..n {
            value = value << 1 | u32::from(self.bit()?);
        }
        Ok(value)
    }

    /// su(n): an n-bit two's complement number, for n from 1 to 31.
    pub fn su(&mut self, n: u32) -> Result<i32, Error> {
        let value = self.f(n)? as i32;
        let sign = 1 << (n - 1);
        Ok(if value & sign != 0 { value - 2 * sign } else { value })
    }

    /// ns(n): one of n values, the first of which take a bit less than the
    /// others when n is not a power of two. n is at least 1.
    pub fn ns(&mut self, n: u32) -> Result<u32, Error> {
        debug_assert!(n >= 1);
        let w = 32 - n.leading_zeros();
        let m = ((1u64 << w) - u64::from(n)) as u32;
        let v = self.f(w - 1)?;
        if v < m {
            return Ok(v);
        }
        let extra = u32::from(self.bit()?);
        Ok(((u64::from(v) << 1) - u64::from(m)) as u32 + extra)
    }

    /// le(n): an n-byte number, lowest byte first, from a byte boundary.
    pub fn le(&mut self, n: u32) -> Result<u32, Error> {
        let mut value = 0;
        for i in 0..n {
            value |= self.f(8)? << (8 * i);
        }
        Ok(value)
    }

    /// leb128(): seven bits per byte, lowest first, at most eight bytes, and
    /// a value of at most 2^32 - 1.
    pub fn leb128(&mut self) -> Result<u32, Error> {
        let mut value = 0u64;
        for i in 0..8 {
            let byte = self.f(8)?;
            value |= u64::from(byte & 0x7f) << (i * 7);
            if byte & 0x80 == 0 {
                return u32::try_from(value).map_err(|_| {
                    Error::Decode(format!("AV1 leb128 number {value} does not fit 32 bits"))
                });
            }
        }
        Err(Error::Decode("AV1 leb128 number is longer than 8 bytes".into()))
    }

    /// uvlc(): a count of zero bits, a one, and as many bits more.
    pub fn uvlc(&mut self) -> Result<u32, Error> {
        let mut zeros = 0;
        while !self.bit()? {
            zeros += 1;
            if zeros == 32 {
                // The specification's value for 32 or more zeros. The one
                // that ends them must still follow.
                while !self.bit()? {}
                return Ok(u32::MAX);
            }
        }
        Ok((self.f(zeros)?).wrapping_add(((1u64 << zeros) - 1) as u32))
    }

    /// byte_alignment(): skips to the next byte. The skipped bits must be 0.
    pub fn byte_align(&mut self) -> Result<(), Error> {
        while self.pos & 7 != 0 {
            if self.bit()? {
                return Err(Error::Decode("AV1 alignment bit is not zero".into()));
            }
        }
        Ok(())
    }

    /// The bytes from the current position, which must be a byte boundary.
    pub fn rest(&self) -> &'a [u8] {
        debug_assert!(self.pos & 7 == 0);
        &self.data[(self.pos >> 3).min(self.data.len())..]
    }

    /// trailing_bits(): a one, then zeros up to the end of the data.
    pub fn trailing_bits(&mut self) -> Result<(), Error> {
        let wrong = || Error::Decode("AV1 header does not end with its trailing bits".into());
        if !self.bit().map_err(|_| wrong())? {
            return Err(wrong());
        }
        while self.pos & 7 != 0 {
            if self.bit()? {
                return Err(wrong());
            }
        }
        if self.rest().iter().any(|&b| b != 0) {
            return Err(wrong());
        }
        self.pos = self.data.len() * 8;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_reads_low_bits_first_and_keeps_its_limits() {
        assert_eq!(BitReader::new(&[0x05]).leb128().unwrap(), 5);
        // 0xe5 0x8e 0x26 is 0x65 + (0x0e << 7) + (0x26 << 14) = 624485.
        assert_eq!(BitReader::new(&[0xe5, 0x8e, 0x26]).leb128().unwrap(), 624_485);
        // The same value padded with empty groups, up to eight bytes.
        let padded = [0xe5, 0x8e, 0xa6, 0x80, 0x80, 0x80, 0x80, 0x00];
        assert_eq!(BitReader::new(&padded).leb128().unwrap(), 624_485);
        // Nine bytes are one too many, even when they add nothing.
        let long = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00];
        assert!(BitReader::new(&long).leb128().is_err());
        // 2^32 - 1 fits, 2^32 does not.
        assert_eq!(BitReader::new(&[0xff, 0xff, 0xff, 0xff, 0x0f]).leb128().unwrap(), u32::MAX);
        assert!(BitReader::new(&[0x80, 0x80, 0x80, 0x80, 0x10]).leb128().is_err());
        // The data ends inside the number.
        assert!(BitReader::new(&[0x80]).leb128().is_err());
    }

    #[test]
    fn ns_gives_the_first_values_the_short_codes() {
        // ns(5): w = 3, m = 3. 00, 01, 10 are 0, 1, 2; 110 and 111 are 3, 4.
        let read = |bits: u8| {
            let data = [bits];
            let mut r = BitReader::new(&data);
            (r.ns(5).unwrap(), r.position())
        };
        assert_eq!(read(0b0000_0000), (0, 2));
        assert_eq!(read(0b0100_0000), (1, 2));
        assert_eq!(read(0b1000_0000), (2, 2));
        assert_eq!(read(0b1100_0000), (3, 3));
        assert_eq!(read(0b1110_0000), (4, 3));
        // One possible value takes no bits.
        assert_eq!(BitReader::new(&[]).ns(1).unwrap(), 0);
        // A power of two is plain binary: ns(4) reads two bits.
        assert_eq!(BitReader::new(&[0b1100_0000]).ns(4).unwrap(), 3);
    }

    #[test]
    fn su_is_twos_complement() {
        let su4 = |v: u8| BitReader::new(&[v << 4]).su(4).unwrap();
        assert_eq!(su4(0b0111), 7);
        assert_eq!(su4(0b1000), -8);
        assert_eq!(su4(0b1111), -1);
        assert_eq!(su4(0), 0);
    }

    #[test]
    fn le_takes_the_lowest_byte_first() {
        assert_eq!(BitReader::new(&[0x34, 0x12, 0x56]).le(2).unwrap(), 0x1234);
        assert_eq!(BitReader::new(&[1, 2, 3, 4]).le(4).unwrap(), 0x0403_0201);
        assert!(BitReader::new(&[1]).le(2).is_err());
    }

    #[test]
    fn uvlc_counts_its_zeros() {
        // 1 -> 0; 010 -> 1; 011 -> 2; 00101 -> 4.
        assert_eq!(BitReader::new(&[0b1000_0000]).uvlc().unwrap(), 0);
        assert_eq!(BitReader::new(&[0b0100_0000]).uvlc().unwrap(), 1);
        assert_eq!(BitReader::new(&[0b0110_0000]).uvlc().unwrap(), 2);
        assert_eq!(BitReader::new(&[0b0010_1000]).uvlc().unwrap(), 4);
        // 32 zeros and a one: the largest value, nothing more is read.
        assert_eq!(BitReader::new(&[0, 0, 0, 0, 0x80]).uvlc().unwrap(), u32::MAX);
        assert!(BitReader::new(&[0; 8]).uvlc().is_err());
    }

    #[test]
    fn trailing_bits_are_a_one_and_zeros() {
        let mut r = BitReader::new(&[0b1010_0000, 0]);
        r.f(2).unwrap();
        r.trailing_bits().unwrap();
        assert_eq!(r.bits_left(), 0);
        assert!(BitReader::new(&[0b0100_0000]).trailing_bits().is_err());
        assert!(BitReader::new(&[0b1000_0001]).trailing_bits().is_err());
        assert!(BitReader::new(&[0x80, 0x01]).trailing_bits().is_err());
        assert!(BitReader::new(&[]).trailing_bits().is_err());
    }
}
