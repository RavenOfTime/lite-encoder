//! The range encoder (RFC 6716, section 5.1), the counterpart of
//! [`RangeDecoder`](crate::codec::opus::range::RangeDecoder).
//!
//! The arithmetic of [`RangeEncoder::normalise`], [`RangeEncoder::carry_out`],
//! [`RangeEncoder::encode`] and [`RangeEncoder::finish`] follows the RFC's
//! `celt/entenc.c`: the bytes are fixed by the format.

use crate::codec::opus::range::{bit_length, FRAC_BITS};

/// The largest frame.
pub(super) const MAX_BYTES: usize = 1275;

/// The code is kept in 31 bits, of which the top eight go out at a time.
const TOP: u32 = 1 << 31;
const BOTTOM: u32 = 1 << 23;
const SHIFT: u32 = 23;
/// Integers above this many bits send their low bits raw.
const MAX_CODED_BITS: u32 = 8;

/// What takes the choices of the allocation: an encoder, or something that only
/// counts what one would need for them.
pub(super) trait Choices {
    /// The frame's size in bits.
    fn total_bits(&self) -> i32;
    /// Bits used so far in 1/8 bit, rounded up.
    fn tell_frac(&self) -> i32;
    /// Whole bits used so far, rounded up, so never less than `tell_frac` says.
    fn tell(&self) -> i32;
    /// One bit that is set with a chance of 1 in `1 << log`.
    fn bit(&mut self, set: bool, log: u32);
    /// A number in `0..count`, at most 256, all equally likely.
    fn uniform(&mut self, value: u32, count: u32);
}

/// Counts the bits that a [`RangeEncoder`] uses, which depends on the size of its
/// range alone, and keeps none of them.
#[derive(Clone)]
pub(super) struct Counter {
    total_bits: i32,
    range: u32,
    bits_used: u32,
}

impl Counter {
    /// Goes on from where `encoder` is.
    pub(super) fn new(encoder: &RangeEncoder) -> Self {
        Counter {
            total_bits: encoder.total_bits(),
            range: encoder.range,
            bits_used: encoder.bits_used,
        }
    }

    /// As many bytes as `normalise` would write.
    #[inline(always)]
    fn normalise(&mut self) {
        while self.range <= BOTTOM {
            self.range <<= 8;
            self.bits_used += 8;
        }
    }
}

impl Choices for Counter {
    fn total_bits(&self) -> i32 {
        self.total_bits
    }

    #[inline(always)]
    fn tell_frac(&self) -> i32 {
        tell_frac(self.bits_used, self.range)
    }

    #[inline(always)]
    fn tell(&self) -> i32 {
        self.bits_used as i32 - bit_length(self.range) as i32
    }

    #[inline(always)]
    fn bit(&mut self, set: bool, log: u32) {
        let part = self.range >> log;
        self.range = if set { part } else { self.range - part };
        self.normalise();
    }

    fn uniform(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 1 << MAX_CODED_BITS);
        let step = self.range / count;
        // The first one also gets what the division leaves.
        self.range = if value > 0 { step } else { self.range - step * (count - 1) };
        self.normalise();
    }
}

impl Choices for RangeEncoder {
    fn total_bits(&self) -> i32 {
        self.total_bits()
    }

    fn tell_frac(&self) -> i32 {
        self.tell_frac()
    }

    fn tell(&self) -> i32 {
        self.tell()
    }

    fn bit(&mut self, set: bool, log: u32) {
        self.bit(set, log);
    }

    fn uniform(&mut self, value: u32, count: u32) {
        self.uniform(value, count);
    }
}

#[inline(always)]
fn tell_frac(bits_used: u32, range: u32) -> i32 {
    let mut length = bit_length(range);
    let mut mantissa = range >> (length - 16);
    for _ in 0..FRAC_BITS {
        mantissa = (mantissa * mantissa) >> 15;
        let carry = mantissa >> 16;
        length = length << 1 | carry;
        mantissa >>= carry;
    }
    ((bits_used << FRAC_BITS) - length) as i32
}

/// Writes one frame: symbols from the front, raw bits from the back.
#[derive(Clone)]
pub(super) struct RangeEncoder {
    bytes: [u8; MAX_BYTES],
    /// The frame's size.
    size: usize,
    /// Bytes written at the front, and at the back.
    front: usize,
    back: usize,
    range: u32,
    /// The low end of the range.
    low: u32,
    /// The last byte, which a carry may still change, and how many bytes of 255
    /// follow it, which a carry would run through.
    held: Option<u8>,
    full_bytes: u32,
    raw: u64,
    raw_bits: u32,
    /// Bits used so far, before the correction for what is left of `range`.
    bits_used: u32,
    overflow: bool,
}

impl RangeEncoder {
    /// For a frame of `size` bytes, at most `MAX_BYTES`.
    pub(super) fn new(size: usize) -> Self {
        RangeEncoder {
            bytes: [0; MAX_BYTES],
            size: size.min(MAX_BYTES),
            front: 0,
            back: 0,
            range: TOP,
            low: 0,
            held: None,
            full_bytes: 0,
            raw: 0,
            raw_bits: 0,
            bits_used: 33,
            overflow: false,
        }
    }

    /// The frame's size in bits.
    pub(super) fn total_bits(&self) -> i32 {
        self.size as i32 * 8
    }

    fn put(&mut self, byte: u8) {
        if self.front + self.back < self.size {
            self.bytes[self.front] = byte;
            self.front += 1;
        } else {
            self.overflow = true;
        }
    }

    /// Takes the next eight bits of the code, with a carry in the ninth.
    fn carry_out(&mut self, bits: u32) {
        if bits == 255 {
            self.full_bytes += 1;
            return;
        }
        let carry = (bits >> 8) as u8;
        if let Some(held) = self.held {
            self.put(held + carry);
        }
        for _ in 0..std::mem::take(&mut self.full_bytes) {
            self.put(255u8.wrapping_add(carry));
        }
        self.held = Some(bits as u8);
    }

    fn normalise(&mut self) {
        while self.range <= BOTTOM {
            self.carry_out(self.low >> SHIFT);
            self.low = (self.low << 8) & (TOP - 1);
            self.range <<= 8;
            self.bits_used += 8;
        }
    }

    /// The symbol that covers `from..to` of `total`.
    pub(super) fn encode(&mut self, from: u32, to: u32, total: u32) {
        self.encode_steps(self.range / total, from, to, total);
    }

    /// `encode` for a total of `1 << bits`.
    pub(super) fn encode_bits(&mut self, from: u32, to: u32, bits: u32) {
        self.encode_steps(self.range >> bits, from, to, 1 << bits);
    }

    fn encode_steps(&mut self, step: u32, from: u32, to: u32, total: u32) {
        let above = step * (total - to);
        if from > 0 {
            self.low += self.range - step * (total - from);
            self.range = step * (to - from);
        } else {
            self.range -= above;
        }
        self.normalise();
    }

    /// One bit that is set with a chance of 1 in `1 << log`.
    pub(super) fn bit(&mut self, set: bool, log: u32) {
        let part = self.range >> log;
        if set {
            self.low += self.range - part;
            self.range = part;
        } else {
            self.range -= part;
        }
        self.normalise();
    }

    /// A symbol from a table as `RangeDecoder::symbol` takes it.
    pub(super) fn symbol(&mut self, index: usize, table: &[u8], bits: u32) {
        let step = self.range >> bits;
        let above = step * u32::from(table[index]);
        if index > 0 {
            let top = step * u32::from(table[index - 1]);
            self.low += self.range - top;
            self.range = top - above;
        } else {
            self.range -= above;
        }
        self.normalise();
    }

    /// A number in `0..count`, all equally likely.
    pub(super) fn uniform(&mut self, value: u32, count: u32) {
        let largest = count - 1;
        let bits = bit_length(largest);
        if bits <= MAX_CODED_BITS {
            self.encode(value, value + 1, count);
            return;
        }
        let low_bits = bits - MAX_CODED_BITS;
        let high = value >> low_bits;
        self.encode(high, high + 1, (largest >> low_bits) + 1);
        self.raw_bits(value & ((1 << low_bits) - 1), low_bits);
    }

    /// `count` raw bits, at most 25.
    pub(super) fn raw_bits(&mut self, value: u32, count: u32) {
        self.raw |= u64::from(value) << self.raw_bits;
        self.raw_bits += count;
        self.bits_used += count;
        while self.raw_bits >= 8 {
            if self.front + self.back < self.size {
                self.back += 1;
                self.bytes[self.size - self.back] = self.raw as u8;
            } else {
                self.overflow = true;
            }
            self.raw >>= 8;
            self.raw_bits -= 8;
        }
    }

    /// Bits used so far, rounded up. The same as the decoder's at this place.
    pub(super) fn tell(&self) -> i32 {
        (self.bits_used - bit_length(self.range)) as i32
    }

    /// Bits used so far in 1/8 bit, rounded up.
    pub(super) fn tell_frac(&self) -> i32 {
        tell_frac(self.bits_used, self.range)
    }

    pub(super) fn final_range(&self) -> u32 {
        self.range
    }

    /// The frame's bytes. `None` if it did not have room for everything, which
    /// the callers' own counting rules out.
    pub(super) fn finish(mut self) -> Option<Vec<u8>> {
        // The number inside the range with the fewest digits.
        let mut digits = 32 - bit_length(self.range) as i32;
        let mut mask = (TOP - 1) >> digits;
        let mut end = (self.low + mask) & !mask;
        if end | mask >= self.low + self.range {
            digits += 1;
            mask >>= 1;
            end = (self.low + mask) & !mask;
        }
        while digits > 0 {
            self.carry_out(end >> SHIFT);
            end = (end << 8) & (TOP - 1);
            digits -= 8;
        }
        if self.held.is_some() || self.full_bytes > 0 {
            self.carry_out(0);
        }
        if self.raw_bits > 0 {
            // The last raw bits may share a byte with the end of the code, of
            // which `-digits` bits are not needed.
            if self.back >= self.size {
                return None;
            }
            let spare = -digits;
            if self.front + self.back >= self.size && spare < self.raw_bits as i32 {
                self.overflow = true;
            }
            self.bytes[self.size - self.back - 1] |= self.raw as u8;
        }
        (!self.overflow).then(|| self.bytes[..self.size].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::range::RangeDecoder;

    #[test]
    fn writes_what_the_reference_wrote() {
        // The same symbols as in the decoder's test, whose bytes come from the
        // RFC's `entenc.c`.
        let mut range = RangeEncoder::new(24);
        range.bit(false, 15);
        range.bit(true, 3);
        range.symbol(2, &[25, 23, 2, 0], 5);
        range.uniform(4, 6);
        range.raw_bits(0x2a5, 10);
        range.uniform(1_234_567, 3_000_000);
        range.encode(20, 25, 60);
        range.encode_bits(100, 103, 7);
        assert_eq!((range.tell_frac(), range.final_range()), (382, 20_423_790));
        let mut expected = [0; 24];
        expected[..3].copy_from_slice(&[0xf8, 0x6d, 0x38]);
        expected[21..].copy_from_slice(&[0x5a, 0x1e, 0xa5]);
        assert_eq!(range.finish().unwrap(), expected);
    }

    /// Fills frames of all sizes to the last bit with symbols of all kinds.
    #[test]
    fn full_frames_read_back() {
        let mut seed = 1u32;
        let mut random = move |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        };
        for size in (2..200).chain([1275]) {
            let mut encoder = RangeEncoder::new(size);
            let mut written = Vec::new();
            loop {
                let kind = random(5);
                // What each kind can take at most.
                let most = [16, 6, 6, 27, 9][kind as usize];
                if encoder.tell() + most > encoder.total_bits() {
                    break;
                }
                let value = match kind {
                    0 => random(2) * random(2),
                    1 => random(4),
                    2 => random(11),
                    3 => random(70_000_000),
                    _ => random(512),
                };
                match kind {
                    0 => encoder.bit(value == 1, 15),
                    1 => encoder.symbol(value as usize, &[25, 23, 2, 0], 5),
                    2 => encoder.encode(3 * value, 3 * value + 3, 33),
                    3 => encoder.uniform(value, 70_000_000),
                    _ => encoder.raw_bits(value, 9),
                }
                written.push((kind, value, encoder.tell(), encoder.tell_frac()));
            }
            // To the last bit.
            while encoder.tell() < encoder.total_bits() {
                encoder.raw_bits(1, 1);
                written.push((5, 1, encoder.tell(), encoder.tell_frac()));
            }
            let state = encoder.final_range();
            let bytes = encoder.finish().expect("it was not overfilled");
            let mut decoder = RangeDecoder::new(&bytes);
            for (kind, value, tell, tell_frac) in written {
                let read = match kind {
                    0 => u32::from(decoder.bit(15)),
                    1 => decoder.symbol(&[25, 23, 2, 0], 5) as u32,
                    2 => {
                        let third = decoder.cumulative(33) / 3;
                        decoder.update(3 * third, 3 * third + 3, 33);
                        third
                    }
                    3 => decoder.uniform(70_000_000),
                    4 => decoder.raw_bits(9),
                    _ => decoder.raw_bits(1),
                };
                assert_eq!((kind, read), (kind, value), "size {size}");
                assert_eq!(decoder.tell() as i32, tell);
                assert_eq!(decoder.tell_frac() as i32, tell_frac);
            }
            assert_eq!(decoder.final_range(), state);
        }
    }

    #[test]
    fn a_counter_counts_like_an_encoder() {
        let mut encoder = RangeEncoder::new(1275);
        encoder.symbol(2, &[25, 23, 2, 0], 5);
        let mut counter = Counter::new(&encoder);
        assert_eq!(counter.total_bits(), encoder.total_bits());
        let mut seed = 1u32;
        for _ in 0..3000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let (log, count) = (1 + (seed >> 8) % 7, 1 + (seed >> 12) % 22);
            let (set, value) = (seed >> 31 == 1, (seed >> 20) % count);
            Choices::bit(&mut encoder, set, log);
            counter.bit(set, log);
            assert_eq!(counter.tell_frac(), encoder.tell_frac());
            assert_eq!(counter.tell(), encoder.tell());
            assert!(counter.tell_frac() <= 8 * counter.tell());
            Choices::uniform(&mut encoder, value, count);
            counter.uniform(value, count);
            assert_eq!(counter.tell_frac(), encoder.tell_frac());
        }
    }

    #[test]
    fn too_much_is_noticed() {
        let mut range = RangeEncoder::new(2);
        range.raw_bits(0x1ff_ffff, 25);
        assert!(range.finish().is_none());
        let mut range = RangeEncoder::new(3);
        for _ in 0..30 {
            range.bit(true, 1);
        }
        assert!(range.finish().is_none());
    }
}
