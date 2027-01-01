//! Reading bit fields, most significant bit first, and the checksum of
//! annex B.

/// A reader over the bytes of one frame, or of one part of it.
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
    pub(super) fn new(data: &'a [u8]) -> Self {
        BitReader { data, position: 0 }
    }

    /// Bits read so far.
    pub(super) fn position(&self) -> usize {
        self.position
    }

    /// Goes to a bit, counted from the start of the data.
    pub(super) fn seek(&mut self, position: usize) {
        self.position = position;
    }

    /// The next bits, starting at the top of the word. At least 57 of them
    /// are valid.
    #[inline]
    pub(super) fn window(&self) -> u64 {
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

    #[inline]
    pub(super) fn skip(&mut self, count: usize) {
        self.position += count;
    }

    /// Whether more was read than there is.
    pub(super) fn overrun(&self) -> bool {
        self.position > 8 * self.data.len()
    }
}

/// The checksum of annex B. It is 0 over data that ends in its own checksum.
pub(super) fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0xffff, |crc, &byte| {
        (0..8).fold(crc ^ u16::from(byte) << 8, |crc, _| {
            crc << 1 ^ if crc & 0x8000 != 0 { 0x1021 } else { 0 }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_can_lie_anywhere() {
        let data = [0x12, 0x34, 0x56, 0x78, 0x9a];
        let mut r = BitReader::new(&data);
        assert_eq!((r.read(4), r.read(12), r.read(1)), (1, 0x234, 0));
        assert_eq!(r.read_signed(3), -3);
        assert!(!r.flag());
        r.seek(24);
        assert_eq!((r.read(16), r.overrun()), (0x789a, false));
        assert_eq!((r.read(32), r.overrun(), r.position()), (0, true, 72));
    }

    #[test]
    fn checksum() {
        assert_eq!(crc16(b"123456789"), 0x29b1);
        assert_eq!(crc16(b"123456789\x29\xb1"), 0);
    }
}
