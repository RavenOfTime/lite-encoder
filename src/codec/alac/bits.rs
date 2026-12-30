//! Writing bits, most significant first, with as little work as there can be for each number.

/// Bits that grow into bytes.
#[derive(Debug)]
pub(super) struct BitWriter {
    /// There are always eight bytes behind `at`.
    bytes: Vec<u8>,
    /// The byte that the next bit goes into.
    at: usize,
    /// The bits of that byte, at the top, and how many there are: up to 7.
    held: u64,
    count: u32,
}

impl BitWriter {
    /// With room for so many bytes before it has to grow.
    pub(super) fn with_capacity(bytes: usize) -> Self {
        BitWriter { bytes: vec![0; bytes + 8], at: 0, held: 0, count: 0 }
    }

    pub(super) fn bit_len(&self) -> usize {
        self.at * 8 + self.count as usize
    }

    /// The lowest `count` bits of `value`, up to 32 of them.
    #[inline(always)]
    pub(super) fn write(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32);
        // All that is held is stored every time. That is more bytes, but no branch.
        let value = u64::from(value) & ((1 << count) - 1);
        // No bits at the start of a byte would be a shift by 64, of nothing.
        let held = self.held | value.wrapping_shl(64 - self.count - count);
        let count = self.count + count;
        if self.at + 8 > self.bytes.len() {
            self.bytes.resize(self.bytes.len() * 2, 0);
        }
        if let Some(to) = self.bytes[self.at..].first_chunk_mut() {
            *to = held.to_be_bytes();
        }
        self.at += count as usize / 8;
        self.held = held << (count & !7);
        self.count = count % 8;
    }

    #[inline(always)]
    pub(super) fn write_signed(&mut self, value: i32, count: u32) {
        self.write(value as u32, count);
    }

    /// The bytes, the last one filled up with zeros.
    pub(super) fn into_bytes(mut self) -> Vec<u8> {
        self.bytes.truncate(self.bit_len().div_ceil(8));
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::flac::bits::BitReader;

    #[test]
    fn bits_are_where_they_belong() {
        let mut out = BitWriter::with_capacity(0);
        let numbers: Vec<(u32, u32)> = (0..500_u32).map(|at| (at.wrapping_mul(0x9e37_79b9), at * 7 % 33)).collect();
        let mut length = 0;
        for &(value, count) in &numbers {
            out.write(value, count);
            length += count as usize;
            assert_eq!(out.bit_len(), length);
        }
        out.write_signed(-3, 5);
        let bytes = out.into_bytes();
        assert_eq!(bytes.len(), (length + 5).div_ceil(8));
        let mut bits = BitReader::new(&bytes);
        for (value, count) in numbers {
            let mask = ((1_u64 << count) - 1) as u32;
            assert_eq!(bits.read(count).unwrap(), value & mask);
        }
        assert_eq!(bits.read_signed(5).unwrap(), -3);
        assert_eq!(BitWriter::with_capacity(9).into_bytes(), []);
    }
}
