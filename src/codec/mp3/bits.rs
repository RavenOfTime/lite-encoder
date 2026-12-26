//! Reading the bit fields of ISO/IEC 11172-3 section 2.4.1: unsigned
//! numbers, most significant bit first. Also the CRC of section 2.4.3.1,
//! which covers a number of bits rather than whole bytes.

use crate::Error;

/// A reader over one block of bytes.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// Position in bits from the start of `data`.
    position: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        BitReader { data, position: 0 }
    }

    /// Bits read so far.
    pub(crate) fn position(&self) -> usize {
        self.position
    }

    /// Move to `position`, which may be past the end: then nothing is left.
    pub(crate) fn seek(&mut self, position: usize) {
        self.position = position;
    }

    /// Bits not yet read.
    pub(crate) fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.position)
    }

    /// The next bits, starting at the top of the word. At least 57 of them
    /// are valid; bits past the end of the data are 0.
    #[inline]
    pub(crate) fn window(&self) -> u64 {
        let rest = self.data.get(self.position / 8..).unwrap_or(&[]);
        let word = match rest.first_chunk::<8>() {
            Some(bytes) => u64::from_be_bytes(*bytes),
            None => {
                let mut bytes = [0u8; 8];
                bytes[..rest.len()].copy_from_slice(rest);
                u64::from_be_bytes(bytes)
            }
        };
        word << (self.position % 8)
    }

    /// Read `count` bits, at most 32, as an unsigned number.
    #[inline]
    pub(crate) fn read(&mut self, count: u32) -> Result<u32, Error> {
        debug_assert!(count <= 32);
        if count == 0 {
            return Ok(0);
        }
        if (count as usize) > self.bits_left() {
            return Err(Error::Decode("MPEG audio data ends in the middle of a field".into()));
        }
        let value = (self.window() >> (64 - count)) as u32;
        self.position += count as usize;
        Ok(value)
    }

    pub(crate) fn read_bit(&mut self) -> Result<bool, Error> {
        Ok(self.read(1)? == 1)
    }
}

/// Continue a CRC with the first `count` bits of `data` (generator
/// x^16 + x^15 + x^2 + 1, most significant bit first). A frame's CRC starts
/// from 0xffff.
pub(crate) fn crc16(mut crc: u16, data: &[u8], count: usize) -> u16 {
    for i in 0..count.min(data.len() * 8) {
        let bit = (data[i / 8] >> (7 - i % 8)) & 1;
        let feedback = (crc >> 15) as u8 ^ bit;
        crc <<= 1;
        if feedback == 1 {
            crc ^= 0x8005;
        }
    }
    crc
}

/// Pack `(value, bit count)` fields into bytes, most significant bit first.
#[cfg(test)]
pub(crate) fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
    let mut bits = Vec::new();
    for &(value, count) in fields {
        for i in (0..count).rev() {
            bits.push((value.checked_shr(i).unwrap_or(0) & 1) as u8);
        }
    }
    bits.chunks(8)
        .map(|c| c.iter().enumerate().fold(0u8, |b, (i, &bit)| b | bit << (7 - i)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_fields_across_bytes() {
        let mut r = BitReader::new(&[0b1010_1100, 0b0101_0011, 0xff]);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert!(!r.read_bit().unwrap());
        assert_eq!(r.read(8).unwrap(), 0b1100_0101);
        assert_eq!(r.position(), 12);
        assert_eq!(r.window() >> 48, 0b0011_1111_1111_0000);
        assert_eq!(r.read(12).unwrap(), 0x3ff);
        assert!(r.read(1).is_err());
        assert_eq!(r.window(), 0);
    }

    #[test]
    fn reads_thirty_two_bits_and_seeks() {
        let data = [0x80, 0x12, 0x34, 0x56, 0x78, 0, 0, 0, 0, 1];
        let mut r = BitReader::new(&data);
        r.seek(4);
        assert_eq!(r.read(32).unwrap(), 0x0123_4567);
        r.seek(79);
        assert_eq!(r.bits_left(), 1);
        assert!(r.read_bit().unwrap());
        r.seek(1000);
        assert_eq!(r.bits_left(), 0);
        assert!(r.read_bit().is_err());
        assert_eq!(r.window(), 0);
    }

    #[test]
    fn crc_of_a_known_string_and_of_part_of_a_byte() {
        // CRC-16/CMS, the same generator and start value: the check value of
        // the digits 1 to 9 is 0xaee7.
        assert_eq!(crc16(0xffff, b"123456789", 72), 0xaee7);
        // Bits past the count do not matter, bits inside it do.
        assert_eq!(crc16(0xffff, &[0b1011_0000], 4), crc16(0xffff, &[0b1011_1111], 4));
        assert_ne!(crc16(0xffff, &[0b1011_0000], 5), crc16(0xffff, &[0b1011_1111], 5));
    }
}
