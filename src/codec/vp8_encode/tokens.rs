//! Coefficients as decisions of the boolean encoder (RFC 6386, section 13), what
//! they cost, and the probabilities that suit them.

use std::sync::LazyLock;

use super::bits::BoolWriter;
use crate::codec::vp8::tables::{TOKENS, TOKEN_UPDATES};
use crate::codec::vp8::tokens::{BANDS, EXTRA_3, EXTRA_4, EXTRA_5, EXTRA_6};

/// How many probabilities a frame has for its coefficients.
const COUNT: usize = 4 * 8 * 3 * 11;

/// A decision that was made, to be written later: twice the number of its
/// probability, and the bit. Numbers from [`COUNT`] on stand for the fixed
/// probability `number - COUNT`.
pub type Decision = u16;

/// The largest size of a coefficient.
pub const MOST: usize = 2047;

/// How often each decision was made, by the number it has as a [`Decision`].
#[derive(Clone)]
pub struct Counts(pub Box<[u32; 2 * COUNT]>);

impl Default for Counts {
    fn default() -> Self {
        Counts(Box::new([0; 2 * COUNT]))
    }
}

impl Counts {
    pub fn add(&mut self, other: &Counts) {
        self.0.iter_mut().zip(other.0.iter()).for_each(|(sum, count)| *sum += count);
    }

    pub fn see(&mut self, tape: &[Decision]) {
        for &decision in tape {
            if let Some(count) = self.0.get_mut(usize::from(decision)) {
                *count += 1;
            }
        }
    }
}

/// What a decision costs, in 256ths of a bit, by the probability of what is
/// decided in 256.
static PRICES: LazyLock<[u16; 257]> = LazyLock::new(|| {
    std::array::from_fn(|p| (-(p.max(1) as f64 / 256.0).log2() * 256.0).round() as u16)
});

#[inline(always)]
pub fn price(value: bool, probability: u8) -> u32 {
    let p = usize::from(probability);
    PRICES[if value { 256 - p } else { p }].into()
}

/// The token probabilities of a frame.
#[derive(Clone)]
pub struct Probabilities(Box<[u8; COUNT]>);

fn flat(table: &[[[[u8; 11]; 3]; 8]; 4]) -> Box<[u8; COUNT]> {
    let mut flat = Box::new([0; COUNT]);
    flat.copy_from_slice(table.as_flattened().as_flattened().as_flattened());
    flat
}

impl Default for Probabilities {
    /// Those a key frame starts from.
    fn default() -> Self {
        Probabilities(flat(&TOKENS))
    }
}

impl Probabilities {
    /// Those that suit `counts`, where it pays to say so.
    pub fn fitting(&self, counts: &Counts) -> Self {
        let mut fitting = self.clone();
        let updates = flat(&TOKEN_UPDATES);
        for ((old, &update), count) in fitting.0.iter_mut().zip(updates.iter()).zip(counts.0.as_chunks::<2>().0) {
            let [no, yes] = count.map(u64::from);
            if no + yes == 0 {
                continue;
            }
            let new = ((no * 256 + (no + yes) / 2) / (no + yes)).clamp(1, 255) as u8;
            let cost = |p: u8| no * u64::from(price(false, p)) + yes * u64::from(price(true, p));
            let extra = u64::from(price(true, update) + 8 * 256 - price(false, update));
            if cost(new) + extra < cost(*old) {
                *old = new;
            }
        }
        fitting
    }

    /// Writes what differs from `old` (13.4).
    pub fn write(&self, old: &Probabilities, bits: &mut BoolWriter) {
        let updates = flat(&TOKEN_UPDATES);
        for ((&new, old), &update) in self.0.iter().zip(old.0.iter()).zip(updates.iter()) {
            bits.put(new != *old, update);
            if new != *old {
                bits.literal(new.into(), 8);
            }
        }
    }

    pub fn write_tape(&self, tape: &[Decision], bits: &mut BoolWriter) {
        for &decision in tape {
            let number = usize::from(decision >> 1);
            let probability = self.0.get(number).copied().unwrap_or(number.wrapping_sub(COUNT) as u8);
            bits.put(decision & 1 == 1, probability);
        }
    }

    /// The eleven for coefficient `place` after one of the class `context`.
    fn of(&self, kind: usize, place: usize, context: usize) -> &[u8; 11] {
        self.0[number(kind, place, context)..].first_chunk().expect("eleven of them")
    }
}

/// The number of the first of eleven probabilities.
#[inline(always)]
fn number(kind: usize, place: usize, context: usize) -> usize {
    ((kind * 8 + BANDS[place]) * 3 + context) * 11
}

/// The decisions for each class of sizes behind "not the end" and "not 0" (13.2).
const PATHS: [&[(u8, bool)]; 11] = [
    &[],
    &[(2, false)],
    &[(2, true), (3, false), (4, false)],
    &[(2, true), (3, false), (4, true), (5, false)],
    &[(2, true), (3, false), (4, true), (5, true)],
    &[(2, true), (3, true), (6, false), (7, false)],
    &[(2, true), (3, true), (6, false), (7, true)],
    &[(2, true), (3, true), (6, true), (8, false), (9, false)],
    &[(2, true), (3, true), (6, true), (8, false), (9, true)],
    &[(2, true), (3, true), (6, true), (8, true), (10, false)],
    &[(2, true), (3, true), (6, true), (8, true), (10, true)],
];

/// The smallest size of each class from 5 on, and the probabilities of the bits
/// that say what to add to it.
const LARGE: [(usize, &[u8]); 6] =
    [(5, &[159]), (7, &[165, 145]), (11, &EXTRA_3), (19, &EXTRA_4), (35, &EXTRA_5), (67, &EXTRA_6)];

/// What there is to know about a size.
#[derive(Clone, Copy, Default)]
pub struct Size {
    pub class: u8,
    /// What the bits below the class cost, and the sign.
    pub extra: u16,
}

/// By size.
fn sizes() -> Box<[Size; MOST + 1]> {
    let mut sizes = Box::new([Size::default(); MOST + 1]);
    for (size, entry) in sizes.iter_mut().enumerate().skip(1) {
        let large = LARGE.iter().rposition(|&(from, _)| size >= from);
        let extra: u32 = large.map_or(0, |class| {
            let (from, bits) = LARGE[class];
            extra_bits(size - from, bits).map(|(bit, probability)| price(bit, probability)).sum()
        });
        *entry = Size { class: class_of(size) as u8, extra: 256 + extra as u16 };
    }
    sizes
}

fn class_of(size: usize) -> usize {
    LARGE.iter().rposition(|&(from, _)| size >= from).map_or(size, |class| class + 5)
}

fn extra_bits(value: usize, bits: &[u8]) -> impl Iterator<Item = (bool, u8)> + '_ {
    let count = bits.len();
    bits.iter().enumerate().map(move |(i, &probability)| (value >> (count - 1 - i) & 1 == 1, probability))
}

/// What a coefficient follows. The first three are the contexts of the RFC, where
/// 0 is after a zero: the block cannot end there.
pub const AFTER_ZERO: usize = 0;
/// At the start of a block whose neighbours have no coefficients. The
/// probabilities are those of context 0, but the block can end.
pub const AT_START: usize = 3;

/// What comes after a coefficient of this size.
#[inline(always)]
pub fn state_after(size: usize) -> usize {
    size.min(2)
}

/// What tokens cost: by the kind of block, the place of the coefficient and what
/// is before it.
pub struct TokenPrices {
    /// By class, with all the decisions up to it.
    pub classes: [[[[u16; 16]; 4]; 17]; 4],
    /// If the block ends here instead.
    pub ends: [[[u16; 4]; 17]; 4],
    /// What a block costs at least that is not empty, by its kind, its first
    /// coefficient (0 or 1) and what is before that.
    pub least: [[[u16; 4]; 2]; 4],
    /// The least of those, whatever is before it.
    pub least_of: [[u16; 2]; 4],
    pub sizes: Box<[Size; MOST + 1]>,
}

impl TokenPrices {
    pub fn new(probabilities: &Probabilities) -> Box<Self> {
        let (classes, ends) = ([[[[0; 16]; 4]; 17]; 4], [[[0; 4]; 17]; 4]);
        let mut prices = Box::new(TokenPrices { classes, ends, least: [[[0; 4]; 2]; 4], least_of: [[0; 2]; 4], sizes: sizes() });
        for kind in 0..4 {
            for place in 0..16 {
                for state in 0..4 {
                    let p = probabilities.of(kind, place, state % 3);
                    let start = if state == AFTER_ZERO { 0 } else { price(true, p[0]) };
                    prices.ends[kind][place][state] = price(false, p[0]) as u16;
                    let classes = &mut prices.classes[kind][place][state];
                    classes[0] = (start + price(false, p[1])) as u16;
                    for (class, path) in PATHS.iter().enumerate().skip(1) {
                        let path: u32 = path.iter().map(|&(node, bit)| price(bit, p[usize::from(node)])).sum();
                        classes[class] = (start + price(true, p[1]) + path) as u16;
                    }
                }
            }
            // From the last coefficient on: up to the first one that is not 0, and
            // the end after that, or at least that there is no end.
            let mut least = [u16::MAX; 4];
            for place in (0..16).rev() {
                let (classes, ends) = (&prices.classes[kind][place], &prices.ends[kind][place + 1]);
                let more = |state: usize| match place {
                    15 => 0,
                    _ => ends[state].min(price(true, probabilities.of(kind, place + 1, state)[0]) as u16),
                };
                let after = more(1).min(more(2));
                least = std::array::from_fn(|state| {
                    let filled = classes[state][1..11].iter().fold(u16::MAX, |least, &price| least.min(price));
                    let sign = 256;
                    (filled + sign + after).min(classes[state][0].saturating_add(least[AFTER_ZERO]))
                });
                if let Some(entry) = prices.least[kind].get_mut(place) {
                    *entry = least;
                    prices.least_of[kind][place] = least.into_iter().fold(u16::MAX, u16::min);
                }
            }
        }
        prices
    }
}

/// Puts the coefficients of a block on the tape, in the order they are coded in.
/// `context` is how many of the blocks above and to the left have any. Returns
/// whether this one does.
pub fn put_block(tape: &mut Vec<Decision>, values: &[i16; 16], first: usize, kind: usize, context: u8) -> bool {
    let end = values.iter().rposition(|&value| value != 0).map_or(0, |last| last + 1);
    let mut put = |number: usize, bit: bool| tape.push((number as u16) << 1 | u16::from(bit));
    let mut context = usize::from(context);
    let mut can_end = true;
    for (place, &value) in values.iter().enumerate().take(end).skip(first) {
        let numbers = number(kind, place, context);
        if can_end {
            put(numbers, true);
        }
        let size = usize::from(value.unsigned_abs());
        put(numbers + 1, size != 0);
        can_end = size != 0;
        context = state_after(size);
        if size == 0 {
            continue;
        }
        let class = class_of(size);
        for &(node, bit) in PATHS[class] {
            put(numbers + usize::from(node), bit);
        }
        if let Some((from, bits)) = class.checked_sub(5).map(|class| LARGE[class]) {
            for (bit, probability) in extra_bits(size - from, bits) {
                put(COUNT + usize::from(probability), bit);
            }
        }
        put(COUNT + 128, value < 0);
    }
    let end = end.max(first);
    if end < 16 {
        put(number(kind, end, context), false);
    }
    end > first
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocks that cannot gain as much as the least they cost are left empty without a
    /// closer look, so it must not be too high.
    #[test]
    fn no_block_costs_less_than_the_least() {
        let probabilities = Probabilities::default();
        let prices = TokenPrices::new(&probabilities);
        let bits = |tape: &[Decision]| -> u32 {
            let price = |&decision: &Decision| {
                let number = usize::from(decision >> 1);
                let own = probabilities.0.get(number).copied();
                price(decision & 1 == 1, own.unwrap_or(number.wrapping_sub(COUNT) as u8))
            };
            tape.iter().map(price).sum()
        };
        for (kind, first, context) in (0..4).flat_map(|kind| [0, 1].map(|first| (kind, first))).flat_map(|(kind, first)| {
            [0u8, 1, 2].map(|context| (kind, first, context))
        }) {
            let state = if context == 0 { AT_START } else { usize::from(context) };
            let least = u32::from(prices.least[kind][first][state]);
            assert!(prices.least_of[kind][first] <= prices.least[kind][first][state]);
            let mut cheapest = u32::MAX;
            for (place, value) in (first..16).flat_map(|place| [1, -1, 2, 7, 90].map(|value| (place, value))) {
                let (mut values, mut tape) = ([0; 16], Vec::new());
                values[place] = value;
                put_block(&mut tape, &values, first, kind, context);
                cheapest = cheapest.min(bits(&tape));
            }
            assert!(least <= cheapest, "{kind} {first} {context}: {least} {cheapest}");
        }
    }
}
