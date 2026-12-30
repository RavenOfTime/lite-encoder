//! Reading the bit fields of ISO/IEC 14496-3, subpart 1 (`AudioSpecificConfig`)
//! and subpart 4 (`raw_data_block`): unsigned fields, most significant bit
//! first, with `byte_alignment()` measured from the start of the block.

use crate::Error;

/// A reader over one block of bytes. Every read past the end is an error, so
/// a damaged length can never read memory it does not own.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// Position in bits from the start of `data`.
    position: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        BitReader { data, position: 0 }
    }

    /// Bits not yet read.
    pub(crate) fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.position)
    }

    /// Bits read so far.
    #[cfg(test)]
    pub(crate) fn position(&self) -> usize {
        self.position
    }

    /// Read `count` bits, at most 32, as an unsigned number.
    pub(crate) fn read(&mut self, count: u32) -> Result<u32, Error> {
        debug_assert!(count <= 32);
        if count == 0 {
            return Ok(0);
        }
        if (count as usize) > self.bits_left() {
            return Err(Error::Decode("AAC data ends in the middle of a field".into()));
        }
        let value = self.window() >> (64 - count);
        self.position += count as usize;
        Ok(value as u32)
    }

    /// The next bits, from the top: 57 at least, or up to the end of the data
    /// and zeros behind it.
    #[inline(always)]
    pub(crate) fn window(&self) -> u64 {
        let rest = self.data.get(self.position / 8..).unwrap_or(&[]);
        let bytes = match rest.first_chunk() {
            Some(bytes) => *bytes,
            None => {
                let mut bytes = [0; 8];
                bytes[..rest.len()].copy_from_slice(rest);
                bytes
            }
        };
        u64::from_be_bytes(bytes) << (self.position % 8)
    }

    pub(crate) fn read_bit(&mut self) -> Result<bool, Error> {
        let Some(&byte) = self.data.get(self.position / 8) else {
            return Err(Error::Decode("AAC data ends in the middle of a field".into()));
        };
        let bit = (byte >> (7 - self.position % 8)) & 1;
        self.position += 1;
        Ok(bit == 1)
    }

    /// Skip `count` bits.
    #[inline(always)]
    pub(crate) fn skip(&mut self, count: usize) -> Result<(), Error> {
        if count > self.bits_left() {
            return Err(Error::Decode("AAC data ends in the middle of a field".into()));
        }
        self.position += count;
        Ok(())
    }

    /// `byte_alignment()`: move to the next whole byte of the block.
    pub(crate) fn byte_align(&mut self) -> Result<(), Error> {
        let rest = (8 - self.position % 8) % 8;
        self.skip(rest)
    }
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
        r.byte_align().unwrap();
        assert_eq!(r.position(), 16);
        assert_eq!(r.read(8).unwrap(), 0xff);
        assert!(r.read(1).is_err());
        assert!(r.read_bit().is_err());
    }

    #[test]
    fn reads_thirty_two_bits() {
        let mut r = BitReader::new(&[0x80, 0x12, 0x34, 0x56, 0x78]);
        r.skip(4).unwrap();
        assert_eq!(r.read(32).unwrap(), 0x0123_4567);
        assert_eq!(r.bits_left(), 4);
        assert!(r.skip(5).is_err());
    }
}
