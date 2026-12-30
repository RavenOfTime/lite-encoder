//! The boolean encoder (RFC 6386, section 7.3).

/// Writes decisions so that the likely ones take less than a bit.
///
/// What is written is one long binary number. `low` holds its lower end: `held`
/// bits that only a carry can still change, then the eight that are open. They
/// are given away 32 at a time.
#[derive(Debug, Clone)]
pub struct BoolWriter {
    low: u64,
    range: u32,
    held: u32,
    bytes: Vec<u8>,
}

impl BoolWriter {
    pub fn new() -> Self {
        BoolWriter { low: 0, range: 255, held: 0, bytes: Vec::new() }
    }

    /// One decision; `probability` is that of `false`, in parts of 256.
    #[inline(always)]
    pub fn put(&mut self, value: bool, probability: u8) {
        let split = 1 + (((self.range - 1) * u32::from(probability)) >> 8);
        let (low, range) =
            if value { (self.low + u64::from(split), self.range - split) } else { (self.low, split) };
        let shift = range.leading_zeros() - 24;
        self.range = range << shift;
        self.low = low << shift;
        self.held += shift;
        if self.held >= 40 {
            self.give();
        }
    }

    pub fn flag(&mut self, value: bool) {
        self.put(value, 128);
    }

    /// The low `count` bits of `value`, the most significant one first.
    pub fn literal(&mut self, value: u32, count: u32) {
        for at in (0..count).rev() {
            self.put(value >> at & 1 == 1, 128);
        }
    }

    /// A flag that is off for 0, or else the size in `count` bits and a sign.
    pub fn optional_signed(&mut self, value: i32, count: u32) {
        self.flag(value != 0);
        if value != 0 {
            self.literal(value.unsigned_abs(), count);
            self.flag(value < 0);
        }
    }

    /// Moves the uppermost 32 of the held bits into `bytes`.
    #[inline(never)]
    fn give(&mut self) {
        self.held -= 32;
        let below = 8 + self.held;
        let word = self.low >> below;
        self.low &= (1 << below) - 1;
        if word >> 32 == 1 {
            self.carry();
        }
        self.bytes.extend_from_slice(&(word as u32).to_be_bytes());
    }

    /// Adds one to the number that `bytes` are. It never leaves their top, since
    /// all of it stays below 1.
    fn carry(&mut self) {
        for byte in self.bytes.iter_mut().rev() {
            *byte = byte.wrapping_add(1);
            if *byte != 0 {
                return;
            }
        }
    }

    /// The end: all that a decoder reads, and nothing after it.
    pub fn finish(mut self) -> Vec<u8> {
        if self.held >= 32 {
            self.give();
        }
        // The held bits and the 8 open ones, filled up with zeros.
        let count = self.held + 8;
        if self.low >> count == 1 {
            self.carry();
        }
        let rest = (self.low & ((1 << count) - 1)) << (64 - count);
        self.bytes.extend_from_slice(&rest.to_be_bytes()[..count.div_ceil(8) as usize]);
        self.bytes
    }
}
