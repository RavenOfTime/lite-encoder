//! The arithmetic encoder behind CABAC, which H.264 (spec 9.3.4) and H.265
//! (spec 9.3.5) share: how likely each decision is, what it costs, and the bits
//! it becomes.
//!
//! The standards describe the encoder with a ten-bit register that gives away
//! one bit at a time, and holds bits back while a carry could still change
//! them. Here the register is 64 bits wide and gives away 32 bits at a time.
//! A carry then only has to be remembered across words that are all ones.
//!
//! Each context is one byte: twice the `pStateIdx`, plus the more probable
//! value. Exclusive or with a decision then gives an odd number when it is
//! the less probable one, and prices and next states come out of one table.

use crate::codec::h264::cabac_tables::{RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};

/// Prices count in this many parts of a bit.
pub(crate) const BIT: u32 = 256;

/// The byte of a context that starts at this `preCtxState`, before that is
/// clipped to the range it may have.
pub(crate) fn start_state(value: i32) -> u8 {
    let value = value.clamp(1, 126);
    let (state, likely) = if value <= 63 { (63 - value, 0) } else { (value - 64, 1) };
    (state * 2 + likely) as u8
}

/// The next byte of a context, by its byte now and the decision. The state
/// that never changes, 63, is not used by any context.
pub(crate) const NEXT: [[u8; 2]; 128] = {
    let mut next = [[0; 2]; 128];
    let mut now = 0;
    while now < 128 {
        let (state, likely) = (now / 2, (now % 2) as u8);
        next[now][likely as usize] = TRANS_IDX_MPS[state] * 2 + likely;
        // At state 0 both values are equally likely, and the one that just
        // came becomes the more probable one.
        let after = if state == 0 { 1 - likely } else { likely };
        next[now][1 - likely as usize] = TRANS_IDX_LPS[state] * 2 + after;
        now += 1;
    }
    next
};

/// What a decision costs, by the context's byte with the decision mixed in by
/// exclusive or: the negative logarithm of its probability.
pub(crate) fn prices() -> &'static [u16; 128] {
    static PRICES: std::sync::LazyLock<[u16; 128]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| {
            let less = probability((i / 2) as u8);
            let probability = if i % 2 == 1 { less } else { 1.0 - less };
            (-probability.log2() * f64::from(BIT)).round() as u16
        })
    });
    &PRICES
}

/// The probability of the less probable value in a state: `a^state / 2`,
/// where `a` is chosen so that state 63 has 0.01875 (Marpe, Schwarz and
/// Wiegand, 2003).
fn probability(state: u8) -> f64 {
    0.5 * (0.01875f64 / 0.5).powf(f64::from(state) / 63.0)
}

/// The arithmetic encoder: its registers, what it cannot give away yet, and
/// the bytes it has.
#[derive(Debug, Clone)]
pub(crate) struct Coder {
    /// The lower end of the interval in the ten bits above `held` further ones,
    /// and one bit more for a carry.
    low: u64,
    /// The width of the interval, 256 to 510 between decisions.
    range: u32,
    /// How many finished bits are still in `low`. Starts at -1 because the
    /// first bit is always 0 and is not written.
    held: i32,
    /// The last word of 32 bits before those in `low`. A carry can still
    /// change it.
    word: Option<u32>,
    /// How many words of nothing but ones came after `word`. A carry turns
    /// them into zeros and goes on to `word`.
    ones: usize,
    bytes: Vec<u8>,
}

impl Coder {
    /// Goes on after these bytes.
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        Coder { low: 0, range: 510, held: -1, word: None, ones: 0, bytes }
    }

    /// Bits written so far, with those that are not in `bytes` yet.
    pub(crate) fn length(&self) -> usize {
        let words = usize::from(self.word.is_some()) + self.ones;
        (self.bytes.len() + 4 * words) * 8 + self.held.max(0) as usize
    }

    /// Moves the interval's lower end and width up by `shift` bits, which
    /// finishes as many bits.
    #[inline(always)]
    fn advance(&mut self, low: u64, shift: u32) {
        self.low = low << shift;
        self.held += shift as i32;
        if self.held >= 32 {
            self.give();
        }
    }

    /// Takes the uppermost 32 finished bits out of `low`.
    #[inline(never)]
    fn give(&mut self) {
        self.held -= 32;
        let below = self.held + 10;
        let word = self.low >> below;
        self.low &= (1 << below) - 1;
        if word == u64::from(u32::MAX) && self.word.is_some() {
            self.ones += 1;
            return;
        }
        self.settle((word >> 32) as u32);
        self.word = Some(word as u32);
    }

    /// Writes the words that were held back, now that it is known whether a
    /// carry reaches them.
    fn settle(&mut self, carry: u32) {
        if let Some(word) = self.word.take() {
            // The very first word cannot overflow: the interval starts below
            // half of the register.
            self.bytes.extend_from_slice(&(word + carry).to_be_bytes());
        }
        let filled = if carry == 1 { 0 } else { 0xff };
        self.bytes.resize(self.bytes.len() + 4 * std::mem::take(&mut self.ones), filled);
    }

    /// The flushing at the end. The last bit it writes is a 1, which is the
    /// stop bit of a slice. Zeros fill the last byte.
    fn flush(&mut self) {
        self.range = 2;
        self.advance(self.low, 7);
        // What counts are the finished bits, three more, and a carry.
        let (rest, count) = (self.low >> 7 | 1, self.held + 3);
        self.settle((rest >> count) as u32 & 1);
        let mut left = count;
        while left > 0 {
            left -= 8;
            let byte = if left >= 0 { rest >> left } else { rest << -left };
            self.bytes.push(byte as u8);
        }
        (self.low, self.range, self.held) = (0, 510, -1);
    }

    /// Bytes as they are, after an end.
    pub(crate) fn raw(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    /// All bytes, once the last decision was an end.
    pub(crate) fn finish(self) -> Vec<u8> {
        self.bytes
    }

    /// One decision, 0 or 1, with the context that knows about it. The context
    /// learns from it.
    #[inline(always)]
    pub(crate) fn bin(&mut self, slot: &mut u8, value: u32) {
        let now = usize::from(*slot & 127);
        *slot = NEXT[now][(value & 1) as usize];
        let (low, range) = (self.low, self.range);
        let less = u32::from(RANGE_TAB_LPS[now / 2][(range >> 6 & 3) as usize]);
        let more = range - less;
        let unlikely = (now as u32 ^ value) & 1 == 1;
        let (low, range) = if unlikely { (low + u64::from(more), less) } else { (low, more) };
        let shift = range.leading_zeros() - 23;
        self.range = range << shift;
        self.advance(low, shift);
    }

    /// The low `count` bits of `value`, at most 16, which are as likely one
    /// way as the other. Each doubles the scale and a 1 adds the range, so
    /// together they add a multiple of it.
    #[inline(always)]
    pub(crate) fn even(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 16 && value >> count == 0);
        let sum = u64::from(self.range) * u64::from(value);
        self.low = (self.low << count) + sum;
        self.held += count as i32;
        if self.held >= 32 {
            self.give();
        }
    }

    /// Whether something ends here. After a 1 only [`Self::raw`] or
    /// [`Self::finish`] may follow, or a new start.
    #[inline]
    pub(crate) fn end(&mut self, value: u32) {
        self.range -= 2;
        if value == 1 {
            self.low += u64::from(self.range);
            self.flush();
            return;
        }
        let shift = self.range.leading_zeros() - 23;
        self.range <<= shift;
        self.advance(self.low, shift);
    }
}
