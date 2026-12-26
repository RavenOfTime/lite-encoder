//! Reading bit fields, most significant bit first, and the checksum of
//! clause 6.10.1.

/// A reader over the bytes of one frame.
///
/// Past the end it gives zeros and goes on counting, so the many small reads
/// need no check of their own: [`BitReader::overrun`] tells afterwards.
#[derive(Clone)]
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    /// In bits, from the start of `data`.
    position: usize,
}

impl<'a> BitReader<'a> {
    #[cfg(test)]
    pub(super) fn new(data: &'a [u8]) -> Self {
        BitReader { data, position: 0 }
    }

    /// A reader that starts at a bit.
    pub(super) fn at(data: &'a [u8], position: usize) -> Self {
        BitReader { data, position }
    }

    /// Bits read so far.
    pub(super) fn position(&self) -> usize {
        self.position
    }

    /// The next bits, starting at the top of the word. At least 57 of them
    /// are valid.
    #[inline]
    fn window(&self) -> u64 {
        let byte = self.position / 8;
        let word = match self.data.get(byte..byte + 8) {
            Some(bytes) => u64::from_be_bytes(bytes.try_into().unwrap_or_default()),
            None => {
                let mut bytes = [0u8; 8];
                let rest = self.data.get(byte..).unwrap_or(&[]);
                bytes[..rest.len()].copy_from_slice(rest);
                u64::from_be_bytes(bytes)
            }
        };
        word << (self.position % 8)
    }

    /// The next 1 to 32 bits as an unsigned number.
    #[inline]
    pub(super) fn read(&mut self, count: u32) -> u32 {
        debug_assert!((1..=32).contains(&count));
        let value = (self.window() >> (64 - count)) as u32;
        self.position += count as usize;
        value
    }

    /// The next 1 to 32 bits as a signed number.
    #[inline]
    pub(super) fn read_signed(&mut self, count: u32) -> i32 {
        debug_assert!((1..=32).contains(&count));
        let value = ((self.window() as i64) >> (64 - count)) as i32;
        self.position += count as usize;
        value
    }

    #[inline]
    pub(super) fn flag(&mut self) -> bool {
        self.read(1) == 1
    }

    /// A field that is only there if the flag before it is set.
    pub(super) fn optional(&mut self, count: u32) -> Option<u32> {
        self.flag().then(|| self.read(count))
    }

    pub(super) fn skip(&mut self, count: usize) {
        self.position += count;
    }

    /// Whether more was read than there is.
    pub(super) fn overrun(&self) -> bool {
        self.position > self.data.len() * 8
    }
}

/// The generator x^16 + x^15 + x^2 + 1, a byte at a time.
const CRC_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// The checksum of `data`, starting from zero. It is zero over data that ends
/// in its own checksum.
pub(super) fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0, |crc, &byte| {
        (crc << 8) ^ CRC_TABLE[usize::from((crc >> 8) as u8 ^ byte)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_are_read_from_the_top_and_zeros_follow_the_end() {
        let mut r = BitReader::new(&[0b1010_0110, 0xff, 0x01]);
        assert_eq!((r.read(1), r.read(3), r.read_signed(4)), (1, 0b010, 0b0110));
        assert_eq!(r.read_signed(3), -1);
        assert_eq!(r.optional(5), Some(0b1111 << 1));
        assert_eq!(r.position(), 17);
        assert_eq!(r.read(7), 1);
        assert!(!r.overrun());
        assert_eq!(r.read(32), 0);
        assert!(r.overrun());
        r.skip(1 << 40);
        assert_eq!(r.read(9), 0);
    }

    #[test]
    fn a_checksum_at_the_end_brings_the_sum_to_zero() {
        // The usual check value of this generator (CRC-16/BUYPASS).
        assert_eq!(crc16(b"123456789"), 0xfee8);
        assert_eq!(crc16(b"123456789\xfe\xe8"), 0);
    }
}
