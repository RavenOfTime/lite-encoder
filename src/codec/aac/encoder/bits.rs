//! Writing bit fields, most significant bit first.

/// Collects bit fields into bytes.
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    /// Bits not yet in `bytes`, in the low end of the word.
    pending: u64,
    pending_bits: u32,
}

impl BitWriter {
    pub(crate) fn new() -> BitWriter {
        BitWriter {
            bytes: Vec::new(),
            pending: 0,
            pending_bits: 0,
        }
    }

    /// Append the low `count` bits of `value`, at most 32.
    pub(crate) fn put(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32 && (count == 32 || value >> count == 0));
        self.pending = (self.pending << count) | u64::from(value);
        self.pending_bits += count;
        if self.pending_bits >= 32 {
            self.pending_bits -= 32;
            let whole = (self.pending >> self.pending_bits) as u32;
            self.bytes.extend_from_slice(&whole.to_be_bytes());
        }
    }

    /// Bits written so far.
    pub(crate) fn bit_length(&self) -> usize {
        self.bytes.len() * 8 + self.pending_bits as usize
    }

    /// Fill the last byte with zeros and give all bytes.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.pending_bits > 0 {
            let rest = self.pending << (64 - self.pending_bits);
            self.bytes.extend_from_slice(&rest.to_be_bytes()[..self.pending_bits.div_ceil(8) as usize]);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_fields_and_pads_the_last_byte() {
        let mut w = BitWriter::new();
        w.put(0b101, 3);
        w.put(0xffff_ffff, 32);
        w.put(0, 0);
        w.put(1, 6);
        assert_eq!(w.bit_length(), 41);
        assert_eq!(w.finish(), [0xbf, 0xff, 0xff, 0xff, 0xe0, 0x80]);
        assert!(BitWriter::new().finish().is_empty());
    }
}
