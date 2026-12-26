//! Bit-level reading and writing for FLAC: fields are big-endian and most
//! significant bit first, residuals are unary-prefixed Rice codes.

use crate::Error;

fn out_of_data() -> Error {
    Error::Decode("FLAC frame runs past the end of the data".into())
}

fn residual_too_big() -> Error {
    Error::Decode("FLAC residual does not fit in 32 bits".into())
}

/// Reads fields from a byte slice, most significant bit first.
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Bit position from the start of `data`.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    /// Bits read so far.
    pub fn bit_position(&self) -> usize {
        self.pos
    }

    /// Bytes read so far, counting a partly read byte as read.
    pub fn byte_position(&self) -> usize {
        self.pos.div_ceil(8)
    }

    pub fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.pos
    }

    /// The next 64 bits from the start of the current byte, shifted so the
    /// current bit is the top bit. Bytes past the end read as zero; at least
    /// 57 of the returned bits are real data when that much remains.
    fn window(&self) -> u64 {
        let index = self.pos >> 3;
        let mut buf = [0u8; 8];
        if let Some(bytes) = self.data.get(index..index + 8) {
            buf.copy_from_slice(bytes);
        } else if let Some(rest) = self.data.get(index..) {
            buf[..rest.len()].copy_from_slice(rest);
        }
        u64::from_be_bytes(buf) << (self.pos & 7)
    }

    /// Skips `count` bits.
    pub fn skip(&mut self, count: usize) -> Result<(), Error> {
        if count > self.bits_left() {
            return Err(out_of_data());
        }
        self.pos += count;
        Ok(())
    }

    /// An unsigned field of `count` bits, `count` at most 32.
    pub fn read(&mut self, count: u32) -> Result<u32, Error> {
        debug_assert!(count <= 32);
        if count == 0 {
            return Ok(0);
        }
        if count as usize > self.bits_left() {
            return Err(out_of_data());
        }
        let value = (self.window() >> (64 - count)) as u32;
        self.pos += count as usize;
        Ok(value)
    }

    /// A two's complement field of `count` bits, `count` at most 32. Zero
    /// bits read as 0.
    pub fn read_signed(&mut self, count: u32) -> Result<i32, Error> {
        if count == 0 {
            return Ok(0);
        }
        let value = self.read(count)?;
        let shift = 32 - count;
        Ok(((value << shift) as i32) >> shift)
    }

    /// A unary code: the number of 0 bits before the next 1 bit.
    pub fn read_unary(&mut self) -> Result<u32, Error> {
        let mut zeros: u64 = 0;
        loop {
            let left = self.bits_left();
            if left == 0 {
                return Err(out_of_data());
            }
            let real = left.min(57);
            let leading = self.window().leading_zeros() as usize;
            if leading < real {
                self.pos += leading + 1;
                zeros += leading as u64;
                break;
            }
            self.pos += real;
            zeros += real as u64;
        }
        u32::try_from(zeros).map_err(|_| Error::Decode("FLAC unary code is too long".into()))
    }

    /// A Rice code with parameter `param`, mapped back from its zigzag form
    /// (0, -1, 1, -2, ...) to a signed value.
    pub fn read_rice(&mut self, param: u32) -> Result<i32, Error> {
        let quotient = u64::from(self.read_unary()?);
        let low = u64::from(self.read(param)?);
        let folded = (quotient << param) | low;
        let folded = u32::try_from(folded)
            .map_err(|_| residual_too_big())?;
        Ok(((folded >> 1) as i32) ^ -((folded & 1) as i32))
    }

    /// Fills `out` with Rice codes of parameter `param`.
    pub fn read_rices(&mut self, param: u32, out: &mut [i32]) -> Result<(), Error> {
        let mut out = out.iter_mut();
        let mut too_big = 0;
        'window: while !out.as_slice().is_empty() {
            // Take codes from one window for as long as whole ones are left
            // in it. The bits behind its last one are 0, so a code that the
            // window cuts off comes out longer than what is left.
            let mut window = if self.bits_left() >= 64 + 8 { self.window() } else { 0 };
            let mut left = 64 - (self.pos & 7) as u32;
            loop {
                let quotient = window.leading_zeros();
                let length = quotient + 1 + param;
                if length > left {
                    break;
                }
                let Some(value) = out.next() else {
                    break 'window;
                };
                // The top `length` bits: a 1 and `param` bits behind it.
                let code = window >> (64 - length);
                let folded = code + (u64::from(quotient) << param) - (1 << param);
                too_big |= folded >> 32;
                *value = ((folded >> 1) as i32) ^ -((folded & 1) as i32);
                window = (window << (length - 1)) << 1;
                left -= length;
                self.pos += length as usize;
            }
            // The code at the end of the window, one that is longer than a
            // window, or one near the end of the data.
            if let Some(value) = out.next() {
                *value = self.read_rice(param)?;
            }
        }
        if too_big != 0 {
            return Err(residual_too_big());
        }
        Ok(())
    }

    /// Moves to the next byte boundary.
    pub fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }
}

/// Writes fields into a growing byte vector, most significant bit first.
#[derive(Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    /// Bits not yet in `bytes`; only the low `pending` bits are meaningful.
    /// They move over 32 at a time, so `pending` stays below 32.
    acc: u64,
    pending: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// A writer with room for `bytes` bytes before it has to grow.
    pub fn with_capacity(bytes: usize) -> Self {
        BitWriter {
            bytes: Vec::with_capacity(bytes),
            ..Self::default()
        }
    }

    /// Bits written so far.
    pub fn bit_len(&self) -> u64 {
        self.bytes.len() as u64 * 8 + u64::from(self.pending)
    }

    /// The low `count` bits of `value`, `count` at most 32.
    pub fn write(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32);
        if count == 0 {
            return;
        }
        let mask = if count == 32 { u32::MAX } else { (1u32 << count) - 1 };
        self.acc = (self.acc << count) | u64::from(value & mask);
        self.pending += count;
        if self.pending >= 32 {
            self.pending -= 32;
            let word = (self.acc >> self.pending) as u32;
            self.bytes.extend_from_slice(&word.to_be_bytes());
        }
    }

    /// `value` in `count`-bit two's complement.
    pub fn write_signed(&mut self, value: i32, count: u32) {
        self.write(value as u32, count);
    }

    /// `zeros` 0 bits followed by a 1 bit.
    pub fn write_unary(&mut self, zeros: u32) {
        let mut left = zeros;
        while left >= 32 {
            self.write(0, 32);
            left -= 32;
        }
        self.write(1, left + 1);
    }

    /// `value` as a Rice code with parameter `param`.
    pub fn write_rice(&mut self, value: i32, param: u32) {
        let folded = ((value << 1) ^ (value >> 31)) as u32;
        let zeros = folded >> param;
        if zeros + param < 32 {
            // The zeros, the 1 and the low part in one go.
            let low = folded & ((1 << param) - 1);
            self.write((1 << param) | low, zeros + 1 + param);
        } else {
            self.write_unary(zeros);
            self.write(folded, param);
        }
    }

    /// Pads with 0 bits to the next byte boundary.
    pub fn align(&mut self) {
        self.write(0, self.pending.wrapping_neg() % 8);
    }

    /// The bytes, after padding to a byte boundary.
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.align();
        while self.pending > 0 {
            self.pending -= 8;
            self.bytes.push((self.acc >> self.pending) as u8);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_round_trip() {
        let mut w = BitWriter::new();
        w.write(5, 3);
        w.write_signed(-2, 4);
        w.write(0xDEAD_BEEF, 32);
        w.write_unary(70);
        w.write_rice(-9, 2);
        w.write_rice(1_000_000, 13);
        w.write_signed(0, 0);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read(3).unwrap(), 5);
        assert_eq!(r.read_signed(4).unwrap(), -2);
        assert_eq!(r.read(32).unwrap(), 0xDEAD_BEEF);
        assert_eq!(r.read_unary().unwrap(), 70);
        assert_eq!(r.read_rice(2).unwrap(), -9);
        assert_eq!(r.read_rice(13).unwrap(), 1_000_000);
        assert_eq!(r.read_signed(0).unwrap(), 0);
    }

    #[test]
    fn reading_past_the_end_is_an_error() {
        let mut r = BitReader::new(&[0x00, 0x00]);
        assert!(r.read_unary().is_err());
        let mut r = BitReader::new(&[0xFF]);
        assert!(r.read(9).is_err());
    }

    #[test]
    fn oversized_rice_value_is_an_error() {
        // A quotient of 40 with parameter 30 does not fit in 32 bits.
        let mut w = BitWriter::new();
        w.write_unary(40);
        w.write(0, 30);
        let bytes = w.into_bytes();
        assert!(BitReader::new(&bytes).read_rice(30).is_err());
    }

    /// Many codes at once come out as one at a time, with quotients longer
    /// than a window, up to the last bit of the data, and from any bit.
    #[test]
    fn many_rice_codes_are_read_like_single_ones() {
        let mut state = 7u32;
        let mut random = |below: u32| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 8) % below
        };
        for param in 0..=30 {
            for start in 0..8 {
                let mut w = BitWriter::new();
                w.write(0, start);
                let values: Vec<i32> = (0..200)
                    .map(|n| {
                        let quotient = if n % 50 == 3 { random(200) } else { random(6) };
                        let quotient = quotient.min(u32::MAX >> param);
                        let folded = quotient << param | random(1 << param);
                        (folded >> 1) as i32 ^ -((folded & 1) as i32)
                    })
                    .collect();
                for &value in &values {
                    w.write_rice(value, param);
                }
                let bits = w.bit_len() as usize;
                let bytes = w.into_bytes();
                let mut r = BitReader::new(&bytes);
                r.skip(start as usize).unwrap();
                let mut out = vec![0; values.len()];
                r.read_rices(param, &mut out).unwrap();
                assert_eq!(out, values, "parameter {param} from bit {start}");
                assert_eq!(r.bit_position(), bits);
                // One more code than there is.
                r = BitReader::new(&bytes[..bits / 8]);
                r.skip(start as usize).unwrap();
                out.push(0);
                assert!(r.read_rices(param, &mut out).is_err());
            }
        }
    }

    #[test]
    fn an_oversized_value_among_many_is_an_error() {
        let mut w = BitWriter::new();
        w.write_rice(5, 28);
        w.write_unary(16);
        w.write(0, 28);
        w.write_rice(-5, 28);
        w.write(0, 32);
        w.write(0, 32);
        w.write(0, 32);
        let bytes = w.into_bytes();
        let mut out = [0; 3];
        let error = BitReader::new(&bytes).read_rices(28, &mut out).unwrap_err();
        assert!(error.to_string().contains("32 bits"), "{error}");
    }
}
