//! VP9 bit readers: the plain MSB-first reader for the uncompressed header
//! (spec 9.1, descriptors f(n) and s(n) of 4.9) and the boolean decoder for
//! everything after it (9.2), with `read_literal` (9.2.4) and tree decoding
//! (9.3.3).

use crate::Error;

/// Reads fixed-width fields, most significant bit first (spec 9.1).
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Position of the next bit, counted from the start of `data`.
    position: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, position: 0 }
    }

    /// The bit position (spec `get_position`).
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn bit(&mut self) -> Result<bool, Error> {
        let byte = self
            .data
            .get(self.position >> 3)
            .ok_or_else(|| Error::Decode("VP9 uncompressed header is cut short".into()))?;
        let bit = (byte >> (7 - (self.position & 7))) & 1;
        self.position += 1;
        Ok(bit == 1)
    }

    /// f(n): an unsigned `n`-bit number, `n` at most 32.
    pub fn f(&mut self, n: u32) -> Result<u32, Error> {
        let mut value = 0u32;
        for _ in 0..n {
            value = (value << 1) | u32::from(self.bit()?);
        }
        Ok(value)
    }

    /// s(n): `n` bits of magnitude, then a sign bit (spec 4.9.2).
    pub fn s(&mut self, n: u32) -> Result<i32, Error> {
        let value = self.f(n)? as i32;
        Ok(if self.bit()? { -value } else { value })
    }

    /// Skip to the next byte boundary (spec `trailing_bits`).
    pub fn byte_align(&mut self) {
        self.position = (self.position + 7) & !7;
    }
}

/// The boolean (arithmetic) decoder of spec 9.2.
///
/// `bits` is the spec's `BoolValue` with the next `ahead` bits of the data
/// behind it, all read in one go. Doubling `BoolRange` then only moves the
/// line between the two: `BoolValue` is `bits >> ahead`, and nothing is
/// shifted. Past the end of its `sz` bytes the decoder reads zero bits, as
/// 9.2.2 says.
///
/// Small enough to copy: a loop that reads much works on a copy of its own,
/// which the compiler then keeps in registers.
#[derive(Clone, Copy)]
pub struct BoolDecoder<'a> {
    data: &'a [u8],
    /// Bytes taken into `bits` so far. It runs on past the end of `data`,
    /// counting the zero bytes read there.
    next: usize,
    bits: u64,
    ahead: u32,
    /// `BoolRange`.
    range: u32,
}

impl<'a> BoolDecoder<'a> {
    /// `init_bool( sz )` over `data`, which holds exactly `sz` bytes (9.2.1).
    pub fn new(data: &'a [u8]) -> Result<Self, Error> {
        let Some(&first) = data.first() else {
            return Err(Error::Decode("VP9 boolean decoder given no bytes".into()));
        };
        let mut decoder = BoolDecoder {
            data,
            next: 1,
            bits: u64::from(first),
            ahead: 0,
            range: 255,
        };
        if decoder.read_bool(128) {
            return Err(Error::Decode("VP9 boolean decoder marker bit is 1".into()));
        }
        Ok(decoder)
    }

    /// The four bytes at `next`. Not a method, so that a call does not force a
    /// decoder out of its registers.
    #[inline(never)]
    fn four_bytes(data: &[u8], next: usize) -> u32 {
        let mut word = [0; 4];
        match data.get(next..next + 4) {
            Some(bytes) => word.copy_from_slice(bytes),
            None => {
                // Near or past the end: the missing bytes are zero.
                let left = data.get(next..).unwrap_or(&[]);
                word[..left.len()].copy_from_slice(left);
            }
        }
        u32::from_be_bytes(word)
    }

    /// read_bool( p ), spec 9.2.2.
    #[inline(always)]
    pub fn read_bool(&mut self, probability: u8) -> bool {
        // One call doubles the range seven times at most. `BoolValue` is
        // below 256, so `bits` never needs more than 8 + 6 + 32 bits.
        if self.ahead < 7 {
            self.bits = self.bits << 32 | u64::from(Self::four_bytes(self.data, self.next));
            self.ahead += 32;
            self.next += 4;
        }
        let split = 1 + (((self.range - 1) * u32::from(probability)) >> 8);
        let split_bits = u64::from(split) << self.ahead;
        let bit = self.bits >= split_bits;
        if bit {
            self.range -= split;
            self.bits -= split_bits;
        } else {
            self.range = split;
        }
        // The range is 1 to 255 here. Double it until it is 128 or more.
        let doublings = self.range.leading_zeros() - 24;
        self.range <<= doublings;
        self.ahead -= doublings;
        bit
    }

    /// Whether more bits were used than the `sz` bytes hold. The spec calls
    /// that "a requirement of bitstream conformance that this never happens"
    /// (9.2.2).
    pub fn overrun(&self) -> bool {
        self.next * 8 - self.ahead as usize > self.data.len() * 8
    }

    /// exit_bool( ) (9.2.3). Data that ran out is an error. Bits still
    /// unread are the padding, which is not checked.
    pub fn exit(&self) -> Result<(), Error> {
        if self.overrun() {
            return Err(Error::Decode("VP9 boolean-coded data is cut short".into()));
        }
        Ok(())
    }

    /// read_literal( n ), spec 9.2.4.
    pub fn read_literal(&mut self, n: u32) -> u32 {
        let mut value = 0;
        for _ in 0..n {
            value = (value << 1) | u32::from(self.read_bool(128));
        }
        value
    }

    /// Tree decoding (spec 9.3.3): `probability(node)` gives the probability
    /// for node `node` (the tree index halved).
    #[inline(always)]
    pub fn read_tree(&mut self, tree: &[i8], mut probability: impl FnMut(usize) -> u8) -> u8 {
        let mut n = 0usize;
        loop {
            let bit = self.read_bool(probability(n >> 1));
            let next = tree[n + usize::from(bit)];
            if next <= 0 {
                return (-next) as u8;
            }
            n = next as usize;
        }
    }
}

/// Boolean-codes `symbols` (bit, probability) after the marker bit, so tests
/// can feed known symbols to the decoder.
///
/// It is 9.2.2 the other way round. `low` stands where the decoder's
/// `BoolValue` does: the decoder must see a number from `low` up, less than
/// `low + range`. Each doubling settles the top bit of `low`, unless a carry
/// from below still changes it.
#[cfg(test)]
pub(crate) fn encode_bools(symbols: &[(bool, u8)]) -> Vec<u8> {
    let mut settled: Vec<bool> = Vec::new();
    let (mut low, mut range) = (0u32, 255u32);
    for (bit, probability) in std::iter::once((false, 128)).chain(symbols.iter().copied()) {
        let split = 1 + (((range - 1) * u32::from(probability)) >> 8);
        if bit {
            low += split;
            range -= split;
        } else {
            range = split;
        }
        if low > 0xff {
            low -= 0x100;
            for earlier in settled.iter_mut().rev() {
                *earlier = !*earlier;
                if *earlier {
                    break;
                }
            }
        }
        while range < 128 {
            settled.push(low & 0x80 != 0);
            low = low << 1 & 0xff;
            range *= 2;
        }
    }
    settled.extend((0..8).rev().map(|k| low >> k & 1 == 1));
    let mut out: Vec<u8> = settled
        .chunks(8)
        .map(|byte| byte.iter().enumerate().map(|(k, &bit)| u8::from(bit) << (7 - k)).sum())
        .collect();
    // Padding, which has to be zero.
    out.extend_from_slice(&[0; 8]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spec's process, one bit at a time, to compare against.
    struct SpecBool<'a> {
        bits: BitReader<'a>,
        value: u32,
        range: u32,
        max_bits: i64,
    }

    impl<'a> SpecBool<'a> {
        fn new(data: &'a [u8]) -> Self {
            let mut bits = BitReader::new(data);
            let value = bits.f(8).unwrap();
            let mut decoder = SpecBool {
                bits,
                value,
                range: 255,
                max_bits: 8 * data.len() as i64 - 8,
            };
            assert!(!decoder.read(128));
            decoder
        }

        fn read(&mut self, p: u32) -> bool {
            let split = 1 + (((self.range - 1) * p) >> 8);
            let bit = if self.value < split {
                self.range = split;
                false
            } else {
                self.range -= split;
                self.value -= split;
                true
            };
            while self.range < 128 {
                let new_bit = if self.max_bits > 0 {
                    self.max_bits -= 1;
                    u32::from(self.bits.bit().unwrap())
                } else {
                    0
                };
                self.range *= 2;
                self.value = (self.value << 1) + new_bit;
            }
            bit
        }
    }

    #[test]
    fn first_values_of_a_known_buffer() {
        // 0x00 first byte keeps the marker bit 0.
        let data = [0x00, 0x5a, 0xc3, 0x96, 0xff, 0x01, 0x80, 0x7e];
        let mut decoder = BoolDecoder::new(&data).unwrap();
        let bits: Vec<bool> = (0..12).map(|_| decoder.read_bool(128)).collect();
        // With p = 128 each split halves the range, so after the marker bit
        // the literal bits are the buffer's own bits from bit 1 onwards.
        let expected: Vec<bool> = [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1]
            .iter()
            .map(|&b| b == 1)
            .collect();
        assert_eq!(bits, expected);
        let mut decoder = BoolDecoder::new(&data).unwrap();
        assert_eq!(decoder.read_literal(4), 0);
        assert_eq!(decoder.read_literal(8), 0b0000_1011);
    }

    #[test]
    fn matches_the_spec_process_bit_for_bit() {
        let data: Vec<u8> = (0..64u32).map(|i| (i * 97 + 13) as u8 & 0x7f).collect();
        let mut fast = BoolDecoder::new(&data).unwrap();
        let mut spec = SpecBool::new(&data);
        // Run well past the end of the data to cover the zero fill.
        for i in 0..2000u32 {
            let p = (i * 37 % 255 + 1) as u8;
            assert_eq!(fast.read_bool(p), spec.read(u32::from(p)), "bool {i}");
        }
    }

    #[test]
    fn marker_bit_set_is_an_error() {
        assert!(BoolDecoder::new(&[0xff, 0xff]).is_err());
        assert!(BoolDecoder::new(&[]).is_err());
    }

    #[test]
    fn reading_past_the_end_is_caught_at_exit() {
        let symbols: Vec<(bool, u8)> = (0..40).map(|i| (i % 3 == 0, 128)).collect();
        let data = encode_bools(&symbols);
        let mut decoder = BoolDecoder::new(&data).unwrap();
        for &(bit, probability) in &symbols {
            assert_eq!(decoder.read_bool(probability), bit);
        }
        decoder.exit().unwrap();

        // The same symbols from the first two bytes only.
        let mut decoder = BoolDecoder::new(&data[..2]).unwrap();
        for &(_, probability) in &symbols {
            decoder.read_bool(probability);
        }
        assert!(decoder.exit().is_err());
    }

    #[test]
    fn bit_reader_reads_msb_first() {
        let data = [0b1010_0111, 0b1100_0000];
        let mut reader = BitReader::new(&data);
        assert_eq!(reader.f(3).unwrap(), 0b101);
        // Magnitude 0b0011, then sign bit 1.
        assert_eq!(reader.s(4).unwrap(), -3);
        reader.byte_align();
        assert_eq!(reader.position(), 8);
        assert_eq!(reader.f(2).unwrap(), 3);
        assert!(reader.f(7).is_err());
    }
}

