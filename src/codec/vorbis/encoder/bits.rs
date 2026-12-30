//! Writing the bits of a packet: the first one is the lowest of the first byte
//! (section 2 of the specification).

/// Collects bit fields into bytes.
#[derive(Default)]
pub(super) struct BitWriter {
    bytes: Vec<u8>,
    /// Bits not yet in `bytes`, from the lowest one on.
    pending: u64,
    count: u32,
}

impl BitWriter {
    /// Append the low `count` bits of `value`, at most 32.
    #[inline(always)]
    pub(super) fn put(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32 && (count == 32 || value >> count == 0));
        self.pending |= u64::from(value) << self.count;
        self.count += count;
        if self.count >= 32 {
            self.bytes.extend_from_slice(&(self.pending as u32).to_le_bytes());
            self.pending >>= 32;
            self.count -= 32;
        }
    }

    pub(super) fn flag(&mut self, value: bool) {
        self.put(value.into(), 1);
    }

    pub(super) fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.put(byte.into(), 8);
        }
    }

    /// Bits written so far.
    #[cfg(test)]
    pub(super) fn bit_length(&self) -> usize {
        8 * self.bytes.len() + self.count as usize
    }

    /// Fill the last byte with zeros and give all bytes.
    pub(super) fn finish(mut self) -> Vec<u8> {
        let rest = self.pending.to_le_bytes();
        self.bytes.extend_from_slice(&rest[..self.count.div_ceil(8) as usize]);
        self.bytes
    }
}
