//! The arithmetic encoder behind CABAC, spec 9.3.4: how likely each decision
//! is, what it costs, and the bits it becomes.
//!
//! The standard describes the encoder with a ten-bit register that gives away
//! one bit at a time, and holds bits back while a carry could still change
//! them. Here the register is 64 bits wide and gives away 32 bits at a time.
//! A carry then only has to be remembered across words that are all ones.

use super::bits::BitWriter;
use crate::codec::h264::cabac_tables::{
    CONTEXT_INIT, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS,
};

/// Prices count in this many parts of a bit.
pub(super) const BIT: u32 = 256;

/// How many contexts pictures of 4:2:0 frames use.
const CONTEXTS: usize = CONTEXT_INIT.len();

/// Which start values the contexts of a slice get, spec 9.3.1.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Start {
    Intra,
    /// With its `cabac_init_idc`, 0 to 2.
    Inter(u8),
}

/// How likely every kind of decision is at the moment.
///
/// Each context is one byte: twice the `pStateIdx`, plus the more probable
/// value. Exclusive or with a decision then gives an odd number when it is
/// the less probable one, and prices and next states come out of one table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Contexts {
    states: [u8; CONTEXTS],
}

/// The next byte of a context, by its byte now and the decision. The state
/// that never changes, 63, is not used by any context.
const NEXT: [[u8; 2]; 128] = {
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
fn prices() -> &'static [u16; 128] {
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

impl Contexts {
    /// Whether one of the `count` contexts from this one on, at most 16, is
    /// not as in another set.
    #[inline(always)]
    pub(super) fn differ(&self, other: &Contexts, first: usize, count: usize) -> bool {
        let states = |of: &Contexts| {
            u128::from_le_bytes(*of.states[first..].first_chunk().expect("no block uses the last contexts"))
        };
        (states(self) ^ states(other)) << (8 * (16 - count)) != 0
    }

    /// The start values for a slice at this quantizer.
    pub(super) fn new(start: Start, qp: u8) -> Self {
        let column = match start {
            Start::Intra => 0,
            Start::Inter(idc) => 1 + usize::from(idc),
        };
        let states = std::array::from_fn(|i| {
            let (m, n) = CONTEXT_INIT[i][column];
            // Spec equations 9-5 to 9-7.
            let value = (((i32::from(m) * i32::from(qp)) >> 4) + i32::from(n)).clamp(1, 126);
            let (state, likely) = if value <= 63 { (63 - value, 0) } else { (value - 64, 1) };
            (state * 2 + likely) as u8
        });
        Contexts { states }
    }

    /// Moves a context on after a decision, spec 9.3.4.2.
    #[inline(always)]
    pub(super) fn learn(&mut self, context: usize, value: u32) {
        let slot = &mut self.states[context];
        *slot = NEXT[usize::from(*slot & 127)][(value & 1) as usize];
    }

    /// The price of a decision as the context stands.
    #[inline(always)]
    pub(super) fn price(&self, prices: &[u16; 128], context: usize, value: u32) -> u32 {
        u32::from(prices[usize::from(self.states[context] ^ value as u8) & 127])
    }
}

/// Where the decisions of a macroblock go: into the stream, or into a sum of
/// their prices. Writing and pricing share the code that makes them.
pub(super) trait Bins {
    /// One decision, 0 or 1, with the context that knows about it.
    fn bin(&mut self, context: usize, value: u32);
    /// The low `count` bits of `value`, which are as likely one way as the
    /// other. At most 16.
    fn even(&mut self, value: u32, count: u32);
    /// Whether something ends here, spec 9.3.4.5. After a 1 only
    /// [`ArithmeticWriter::raw`] or [`ArithmeticWriter::finish`] may follow.
    fn end(&mut self, value: u32);

    /// `mb_qp_delta`. `increment` is 1 when the macroblock before changed the
    /// quantizer too.
    fn quantizer(&mut self, increment: usize, delta: i32) {
        super::cabac::for_quantizer(increment, delta, |context, value| self.bin(context, value));
    }
}

/// Adds up prices without changing any context.
#[derive(Debug, Clone, Copy)]
pub(super) struct Tally<'a> {
    contexts: &'a Contexts,
    prices: &'static [u16; 128],
    /// In parts of [`BIT`].
    pub(super) price: u32,
}

impl<'a> Tally<'a> {
    pub(super) fn new(contexts: &'a Contexts) -> Self {
        Tally { contexts, prices: prices(), price: 0 }
    }

    /// The price of one decision, not added to the sum.
    #[inline(always)]
    pub(super) fn of(&self, context: usize, value: u32) -> u32 {
        self.contexts.price(self.prices, context, value)
    }
}

impl Bins for Tally<'_> {
    #[inline(always)]
    fn bin(&mut self, context: usize, value: u32) {
        self.price += self.of(context, value);
    }

    #[inline(always)]
    fn even(&mut self, _value: u32, count: u32) {
        self.price += count * BIT;
    }

    /// Hardly anything: 2 parts of at least 256 for a yes.
    #[inline(always)]
    fn end(&mut self, value: u32) {
        self.price += if value == 1 { 7 * BIT } else { 1 };
    }
}

/// The arithmetic encoder's registers, spec 9.3.4.1, and what it cannot give
/// away yet.
#[derive(Debug, Clone, Copy)]
struct Engine {
    /// `codILow` in the ten bits above `held` further ones, and one bit more
    /// for a carry.
    low: u64,
    /// `codIRange`, 256 to 510 between decisions.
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
}

impl Engine {
    const START: Engine = Engine { low: 0, range: 510, held: -1, word: None, ones: 0 };
}

/// Writes the slice data of one CABAC slice.
#[derive(Debug, Clone)]
pub(super) struct ArithmeticWriter {
    pub(super) contexts: Contexts,
    engine: Engine,
    bytes: Vec<u8>,
    /// Decisions so far, which spec 7.4.2.10 limits.
    bins: u64,
}

impl ArithmeticWriter {
    /// Goes on after the slice header, spec 7.3.4: ones up to a byte boundary,
    /// and then the decisions.
    pub(super) fn new(header: BitWriter, contexts: Contexts) -> Self {
        let bytes = header.finish_with_ones();
        ArithmeticWriter { contexts, engine: Engine::START, bytes, bins: 0 }
    }

    /// Bits written so far, with those that are not in `bytes` yet.
    pub(super) fn length(&self) -> usize {
        let Engine { held, word, ones, .. } = self.engine;
        let words = usize::from(word.is_some()) + ones;
        (self.bytes.len() + 4 * words) * 8 + held.max(0) as usize
    }

    pub(super) fn bins(&self) -> u64 {
        self.bins
    }

    /// Moves the interval's lower end and width up by `shift` bits, which
    /// finishes as many bits.
    #[inline(always)]
    fn advance(&mut self, low: u64, shift: u32) {
        let engine = &mut self.engine;
        engine.low = low << shift;
        engine.held += shift as i32;
        if engine.held >= 32 {
            self.give();
        }
    }

    /// Takes the uppermost 32 finished bits out of `low`.
    #[inline(never)]
    fn give(&mut self) {
        let engine = &mut self.engine;
        engine.held -= 32;
        let below = engine.held + 10;
        let word = engine.low >> below;
        engine.low &= (1 << below) - 1;
        if word == u64::from(u32::MAX) && engine.word.is_some() {
            engine.ones += 1;
            return;
        }
        let carry = (word >> 32) as u32;
        self.settle(carry);
        self.engine.word = Some(word as u32);
    }

    /// Writes the words that were held back, now that it is known whether a
    /// carry reaches them.
    fn settle(&mut self, carry: u32) {
        let Engine { word, ones, .. } = &mut self.engine;
        if let Some(word) = word.take() {
            // The very first word cannot overflow: the interval starts below
            // half of the register.
            self.bytes.extend_from_slice(&(word + carry).to_be_bytes());
        }
        let filled = if carry == 1 { 0 } else { 0xff };
        self.bytes.resize(self.bytes.len() + 4 * std::mem::take(ones), filled);
    }

    /// The flushing of spec figure 9-12. The last bit it writes is a 1, which
    /// is the stop bit at the end of a slice. Zeros fill the last byte.
    fn flush(&mut self) {
        self.engine.range = 2;
        self.advance(self.engine.low, 7);
        // What counts are the finished bits, three more, and a carry.
        let Engine { low, held, .. } = self.engine;
        let (rest, count) = (low >> 7 | 1, held + 3);
        self.settle((rest >> count) as u32 & 1);
        let mut left = count;
        while left > 0 {
            left -= 8;
            let byte = if left >= 0 { rest >> left } else { rest << -left };
            self.bytes.push(byte as u8);
        }
        self.engine = Engine::START;
    }

    /// Raw bytes after a macroblock type that ends the arithmetic code, spec
    /// 7.3.5. The encoder starts anew behind them; the contexts stay.
    pub(super) fn raw(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    /// The payload of the NAL unit, once the last decision was an end.
    pub(super) fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

impl Bins for ArithmeticWriter {
    /// Spec 9.3.4.2.
    #[inline(always)]
    fn bin(&mut self, context: usize, value: u32) {
        self.bins += 1;
        let slot = &mut self.contexts.states[context];
        let now = usize::from(*slot & 127);
        *slot = NEXT[now][(value & 1) as usize];
        let Engine { low, range, .. } = self.engine;
        let less = u32::from(RANGE_TAB_LPS[now / 2][(range >> 6 & 3) as usize]);
        let more = range - less;
        let unlikely = (now as u32 ^ value) & 1 == 1;
        let (low, range) = if unlikely { (low + u64::from(more), less) } else { (low, more) };
        let shift = range.leading_zeros() - 23;
        self.engine.range = range << shift;
        self.advance(low, shift);
    }

    /// Spec 9.3.4.4, for several decisions at once: each doubles the scale and
    /// a 1 adds the range, so together they add a multiple of it.
    #[inline(always)]
    fn even(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 16 && value >> count == 0);
        self.bins += u64::from(count);
        let sum = u64::from(self.engine.range) * u64::from(value);
        self.engine.low = (self.engine.low << count) + sum;
        self.engine.held += count as i32;
        if self.engine.held >= 32 {
            self.give();
        }
    }

    /// Spec 9.3.4.5.
    #[inline]
    fn end(&mut self, value: u32) {
        self.bins += 1;
        self.engine.range -= 2;
        if value == 1 {
            self.engine.low += u64::from(self.engine.range);
            self.flush();
            return;
        }
        let shift = self.engine.range.leading_zeros() - 23;
        self.engine.range <<= shift;
        self.advance(self.engine.low, shift);
    }
}

/// How many `cabac_zero_word`s a picture needs behind its slice, spec 7.4.2.10
/// and 9.3.4.6: decoders are only prepared for so many decisions per byte.
/// `bytes` is the size of the NAL unit, `macroblocks` that of the picture.
pub(super) fn zero_words(bins: u64, bytes: usize, macroblocks: usize) -> usize {
    /// `RawMbBits` of 8-bit 4:2:0.
    const RAW: i64 = 384 * 8;
    let above = 32 * bins as i64 - RAW * macroblocks as i64;
    let least = (3 * above).div_euclid(1024) + i64::from((3 * above).rem_euclid(1024) != 0);
    let missing = least - bytes as i64;
    if missing > 0 { (missing as usize).div_ceil(3) } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::cabac::{ArithDecoder, ContextState, ContextVariant};

    struct Random(u32);
    impl Random {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum Step {
        Bin(usize, u32),
        Even(u32, u32),
        Go,
        /// An end, raw bytes, and a new start.
        Raw(u8),
    }

    /// Writes the steps, reads them back with the decoder's engine, and
    /// returns the length in bits and the price the contexts gave.
    fn round_trip(steps: &[Step], qp: u8) -> (usize, u32) {
        let mut w = ArithmeticWriter::new(BitWriter::default(), Contexts::new(Start::Inter(1), qp));
        let mut price = 0;
        for &step in steps {
            let before = w.contexts.clone();
            let mut tally = Tally::new(&before);
            match step {
                Step::Bin(context, value) => {
                    w.bin(context, value);
                    tally.bin(context, value);
                }
                Step::Even(value, count) => {
                    w.even(value, count);
                    tally.even(value, count);
                }
                Step::Go => {
                    w.end(0);
                    tally.end(0);
                }
                Step::Raw(byte) => {
                    w.end(1);
                    w.raw(&[byte; 384]);
                    tally.price += 384 * 8 * BIT;
                }
            }
            price += tally.price;
        }
        let length = w.length();
        w.end(1);
        let bytes = w.finish();
        assert!(bytes.len() * 8 >= length && bytes.len() * 8 < length + 24);

        let mut contexts = ContextState::new(ContextVariant::Inter { cabac_init_idc: 1 }, qp.into());
        let mut decoder = ArithDecoder::new(&bytes).expect("at least two bytes");
        for (i, &step) in steps.iter().enumerate() {
            match step {
                Step::Bin(context, value) => {
                    let read = decoder.decode_decision(&mut contexts[context]);
                    assert_eq!(u32::from(read), value, "step {i}");
                }
                Step::Even(value, count) => {
                    assert_eq!(decoder.decode_fixed_bypass(count as usize), value, "step {i}");
                }
                Step::Go => assert_eq!(decoder.decode_terminate(), 0, "step {i}"),
                Step::Raw(byte) => {
                    assert_eq!(decoder.decode_terminate(), 1, "step {i}");
                    let (raw, next) = decoder.raw_block().expect("384 bytes");
                    assert_eq!(raw, [byte; 384]);
                    decoder = next;
                }
            }
        }
        assert_eq!(decoder.decode_terminate(), 1);
        assert!(!decoder.overran());
        (length, price)
    }

    #[test]
    fn the_decoder_reads_back_every_decision() {
        let mut random = Random(3);
        for round in 0..60u32 {
            // From decisions that are nearly always the same to coin flips.
            let skew = [1, 2, 8, 50, 400][round as usize % 5];
            let steps: Vec<Step> = (0..3000)
                .map(|_| match random.below(100) {
                    0..80 => Step::Bin(random.below(CONTEXTS as u32) as usize, u32::from(random.below(skew + 1) == 0)),
                    80..95 => {
                        let count = random.below(17);
                        Step::Even(random.below(1 << count), count)
                    }
                    95..99 => Step::Go,
                    _ if random.below(4) == 0 => Step::Raw(random.below(256) as u8),
                    _ => Step::Go,
                })
                .collect();
            round_trip(&steps, (round % 52) as u8);
        }
    }

    /// The bits come to within a percent of the sum of the prices.
    #[test]
    fn prices_add_up_to_the_real_length() {
        let mut random = Random(9);
        for skew in [1, 3, 20] {
            let steps: Vec<Step> = (0..200_000)
                .map(|_| Step::Bin(random.below(40) as usize, u32::from(random.below(skew + 1) == 0)))
                .collect();
            let (length, price) = round_trip(&steps, 30);
            let bits = f64::from(price) / f64::from(BIT);
            assert!((length as f64 / bits - 1.0).abs() < 0.01, "{length} bits, priced at {bits:.0}");
        }
    }

    /// The least probable decision always goes to the upper end of the
    /// interval, and the more probable ones leave the lower end alone. Taken
    /// in turn they pile up ones that are not final, until one more step
    /// carries over all of them.
    #[test]
    fn a_carry_goes_through_any_number_of_ones() {
        let mut carried = 0;
        for lead in 1..40 {
            for words in [0, 1, 2, 5] {
                let mut w = ArithmeticWriter::new(BitWriter::default(), Contexts::new(Start::Intra, 26));
                let mut plain = Plain::new();
                let mut steps = Vec::new();
                for i in 0..lead {
                    steps.push((i * 7 % 3 == 1) as u32);
                }
                for &bit in &steps {
                    w.even(bit, 1);
                    plain.even(bit);
                }
                // Keep the interval across the middle for as long as asked.
                let target = steps.len() + 32 * words + 40;
                while steps.len() < target {
                    let bit = plain.towards_the_middle();
                    w.even(bit, 1);
                    plain.even(bit);
                    steps.push(bit);
                }
                assert!(plain.outstanding >= 32 * words, "{} outstanding", plain.outstanding);
                for last in [0, 1] {
                    let mut w = w.clone();
                    let mut plain = plain.clone();
                    for _ in 0..12 {
                        w.even(last, 1);
                        plain.even(last);
                    }
                    carried += usize::from(last == 1);
                    let mut all = steps.clone();
                    all.extend([last; 12]);
                    w.end(1);
                    let bytes = w.bytes.clone();
                    let mut decoder = ArithDecoder::new(&bytes).expect("bytes");
                    for (i, &bit) in all.iter().enumerate() {
                        assert_eq!(u32::from(decoder.decode_bypass()), bit, "bit {i} of {}", all.len());
                    }
                    assert_eq!(decoder.decode_terminate(), 1);
                    assert_eq!(plain.finish(), bytes, "the standard's own encoder");
                }
            }
        }
        assert!(carried > 100);
    }

    /// The bypass part of the encoder the way spec 9.3.4 draws it, one bit at
    /// a time.
    #[derive(Clone)]
    struct Plain {
        low: u32,
        range: u32,
        first: bool,
        outstanding: usize,
        bits: Vec<u8>,
    }

    impl Plain {
        fn new() -> Self {
            Plain { low: 0, range: 510, first: true, outstanding: 0, bits: Vec::new() }
        }

        fn put(&mut self, bit: u8) {
            if self.first {
                self.first = false;
            } else {
                self.bits.push(bit);
            }
            let held = std::mem::take(&mut self.outstanding);
            self.bits.extend(std::iter::repeat_n(1 - bit, held));
        }

        fn even(&mut self, bit: u32) {
            self.low = self.low * 2 + bit * self.range;
            if self.low >= 1024 {
                self.put(1);
                self.low -= 1024;
            } else if self.low < 512 {
                self.put(0);
            } else {
                self.low -= 512;
                self.outstanding += 1;
            }
        }

        /// The next bit that leaves the one after it undecided, if any does. A
        /// 1 is tried first, because a 0 can lead to where neither does.
        fn towards_the_middle(&self) -> u32 {
            [1, 0]
                .into_iter()
                .find(|bit| (512..1024).contains(&(self.low * 2 + bit * self.range)))
                .unwrap_or(u32::from(self.low * 2 + self.range < 1024))
        }

        /// Figure 9-12, after a terminating decision.
        fn finish(mut self) -> Vec<u8> {
            self.range -= 2;
            self.low += self.range;
            self.range = 2;
            while self.range < 256 {
                if self.low < 256 {
                    self.put(0);
                } else if self.low >= 512 {
                    self.low -= 512;
                    self.put(1);
                } else {
                    self.low -= 256;
                    self.outstanding += 1;
                }
                self.range *= 2;
                self.low *= 2;
            }
            self.put((self.low >> 9 & 1) as u8);
            self.bits.push((self.low >> 8 & 1) as u8);
            self.bits.push(1);
            while !self.bits.len().is_multiple_of(8) {
                self.bits.push(0);
            }
            let byte = |bits: &[u8]| bits.iter().fold(0, |byte, bit| byte << 1 | bit);
            self.bits.chunks(8).map(byte).collect()
        }
    }

    #[test]
    fn contexts_start_and_move_like_the_decoders() {
        for qp in [0, 17, 26, 40, 51] {
            for idc in 0..3 {
                let ours = Contexts::new(Start::Inter(idc), qp);
                let theirs = ContextState::new(ContextVariant::Inter { cabac_init_idc: idc }, qp.into());
                for (i, &state) in ours.states.iter().enumerate() {
                    assert_eq!((state / 2, state % 2), (theirs.get(i).state, theirs.get(i).mps));
                }
            }
            let ours = Contexts::new(Start::Intra, qp);
            let theirs = ContextState::new(ContextVariant::Intra, qp.into());
            assert_eq!(ours.states[60] / 2, theirs.get(60).state);
        }
    }

    #[test]
    fn zero_words_fill_up_to_the_limit() {
        // 99 macroblocks bring 99 * 96 decisions, and each byte 32 / 3.
        let free = 99 * 96;
        assert_eq!(zero_words(free, 0, 99), 0);
        assert_eq!(zero_words(free + 1, 0, 99), 1);
        assert_eq!(zero_words(free + 32, 3, 99), 0);
        assert_eq!(zero_words(free + 33, 3, 99), 1);
        assert_eq!(zero_words(0, 10, 99), 0);
        for bins in [10_000u64, 50_000, 123_457] {
            for bytes in [100, 1000, 9000] {
                let words = zero_words(bins, bytes, 99);
                let fits = |words: usize| 3 * bins <= 32 * (bytes + 3 * words) as u64 + 3 * free;
                assert!(fits(words) && (words == 0 || !fits(words - 1)), "{bins} in {bytes}");
            }
        }
    }
}
