//! Writes bit strings for the tests of the header parsers.

/// Bits in the order they are written, most significant first.
#[derive(Default)]
pub struct BitWriter {
    bits: Vec<bool>,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// `u(width)`.
    pub fn u(&mut self, width: usize, value: u32) -> &mut Self {
        self.bits.extend((0..width).rev().map(|i| value >> i & 1 != 0));
        self
    }

    pub fn bit(&mut self, value: u32) -> &mut Self {
        self.u(1, value)
    }

    /// `ue(v)` (9.2): as many zeros as the value plus one has bits after
    /// its first one, then the value plus one.
    pub fn ue(&mut self, value: u32) -> &mut Self {
        let code = value + 1;
        let len = code.ilog2() as usize;
        self.u(len, 0).u(len + 1, code)
    }

    /// `se(v)` (table 9-3): 0, 1, -1, 2, -2 ...
    pub fn se(&mut self, value: i32) -> &mut Self {
        let magnitude = value.unsigned_abs();
        self.ue(if value > 0 { 2 * magnitude - 1 } else { 2 * magnitude })
    }

    pub fn trailing(&mut self) -> &mut Self {
        self.bit(1);
        while !self.bits.len().is_multiple_of(8) {
            self.bit(0);
        }
        self
    }

    /// The bits as bytes, filled up with zeros.
    pub fn finish(&self) -> Vec<u8> {
        self.bits
            .chunks(8)
            .map(|byte| (0..8).fold(0, |b, i| b << 1 | u8::from(byte.get(i) == Some(&true))))
            .collect()
    }

    /// The bits as a NAL unit of layer 0, with emulation prevention bytes.
    pub fn nal(&self, nal_unit_type: u8) -> Vec<u8> {
        let mut out = vec![nal_unit_type << 1, 1];
        for byte in self.finish() {
            if byte <= 3 && out.ends_with(&[0, 0]) {
                out.push(3);
            }
            out.push(byte);
        }
        out
    }
}
