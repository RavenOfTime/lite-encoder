//! Which levels of a block are worth their bits, under CABAC.
//!
//! What a level costs depends on how many levels of 1 and how many larger
//! ones came before it, in eight different ways, see [`Seen`]. So the choice
//! of each level changes the price of the ones after it. Going through the
//! coefficients once and keeping the best way into each of the eight states
//! finds the cheapest combination: Viterbi's algorithm, as Karczewicz, Ye and
//! Chong proposed for the encoder (VCEG-AH21, "Rate distortion optimized
//! quantization", 2008).

use super::cabac::{BlockPrices, Seen};
use super::transform::ONE;

/// A block's coefficients about to be coded, in scan order.
#[derive(Clone, Copy)]
pub(super) struct Pending<const N: usize> {
    pub(super) levels: [i16; N],
    /// The unrounded sizes of the levels that are not 0, in units of [`ONE`].
    pub(super) exact: [i32; N],
    /// One bit for each level that is not 0.
    pub(super) mask: u64,
}

impl<const N: usize> Pending<N> {
    pub(super) const EMPTY: Self = Pending { levels: [0; N], exact: [0; N], mask: 0 };

    pub(super) fn count(&self) -> u8 {
        self.mask.count_ones() as u8
    }

    /// The squared error that the levels save against coding nothing, in
    /// units of `ONE * ONE`.
    #[inline]
    pub(super) fn saved(&self) -> i64 {
        let mut rest = self.mask;
        let mut saved = 0;
        while rest != 0 {
            let at = rest.trailing_zeros() as usize % N;
            rest &= rest - 1;
            saved += gain(self.exact[at], self.levels[at].unsigned_abs());
        }
        saved
    }
}

/// How much smaller the squared error is with a level than without.
#[inline(always)]
pub(super) fn gain(exact: i32, size: u16) -> i64 {
    let size = i64::from(size) * i64::from(ONE);
    size * (2 * i64::from(exact) - size)
}

/// No way into a state.
const NEVER: i64 = i64::MAX / 4;

/// How a state was reached: the state before in the low bits, or [`FIRST`],
/// and what was taken off the level above them.
type Step = u8;
const FIRST: Step = 8;
const LESS: Step = 16;
const NOTHING: Step = 32;

/// A level above this is never dropped: that would cost far more error than
/// any bits are worth.
const MOST_DROPPED: u16 = 2;

/// Picks for each level whether it stays, becomes 1 less or goes away, so that
/// the error and `price` per bit of the bits are least together. `price` is in
/// units of `ONE * ONE`.
///
/// Returns the bits of the block without its flag, in parts of a bit. At least
/// one level stays; whether that is better than an empty block is left to the
/// caller, who knows the flag.
#[inline]
pub(super) fn optimise<const N: usize>(
    prices: &BlockPrices<N>,
    block: &mut Pending<N>,
    price: i64,
) -> u32 {
    // Costs are `price * bits - saved error`, in 256ths because bits are.
    let mut costs = [NEVER; Seen::ALL];
    // The states that have been reached, one bit each.
    let mut reached = 0u32;
    let mut trail = [[0 as Step; Seen::ALL]; N];
    let mut order = [0u8; N];
    let mut steps = 0;
    // Whether everything so far can still be dropped.
    let mut open = true;

    let mut rest = block.mask;
    while rest != 0 {
        let at = 63 - rest.leading_zeros() as usize;
        rest ^= 1 << at;
        let at = at % N;
        order[steps] = at as u8;
        let (exact, size) = (block.exact[at], block.levels[at].unsigned_abs());
        let droppable = size <= MOST_DROPPED;
        let step = &mut trail[steps];
        steps += 1;

        // Leaving the coefficient out changes nothing, not even the price.
        let before = costs;
        let was_reached = reached;
        if droppable {
            for (state, step) in step.iter_mut().enumerate() {
                *step = NOTHING | state as Step;
            }
        } else {
            costs = [NEVER; Seen::ALL];
            reached = 0;
        }
        for (less, size) in [(0, size), (LESS, size - 1)] {
            if size == 0 {
                break;
            }
            let gained = gain(exact, size) * 256;
            let mut reach = |seen: Seen, bits: i64, from: Step| {
                let cost = bits - gained;
                let next = seen.then(size.into()).index();
                if cost < costs[next] {
                    costs[next] = cost;
                    step[next] = from | less;
                    reached |= 1 << next;
                }
            };
            if open {
                let start = Seen::default();
                let bits = prices.last[at] + prices.level(start, size.into());
                reach(start, price * i64::from(bits), FIRST);
            }
            let mut states = was_reached;
            while states != 0 {
                let state = states.trailing_zeros() as usize;
                states &= states - 1;
                let seen = Seen::from_index(state);
                let bits = prices.more[at] + prices.level(seen, size.into()) as i32;
                reach(seen, before[state % Seen::ALL] + price * i64::from(bits), state as Step);
            }
        }
        open &= droppable;
    }

    let (mut state, _) =
        costs.iter().enumerate().min_by_key(|&(_, cost)| cost).expect("eight states");
    // Backwards: from the lowest coefficient to the first that was coded.
    let mut kept = 0u64;
    let mut done = steps == 0;
    for (&at, step) in order[..steps].iter().zip(&trail[..steps]).rev() {
        let at = usize::from(at) % N;
        let step = if done { NOTHING } else { step[state % Seen::ALL] };
        if step & NOTHING != 0 {
            block.levels[at] = 0;
            continue;
        }
        if step & LESS != 0 {
            block.levels[at] -= block.levels[at].signum();
        }
        kept |= 1 << at;
        done = step & FIRST != 0;
        state = usize::from(step & 7);
    }
    block.mask = kept;
    if kept == 0 { 0 } else { prices.count(&block.levels, kept) }
}

#[cfg(test)]
mod tests {
    use super::super::arith::{Contexts, Start, BIT};
    use super::super::cabac::Prices;
    use super::*;

    struct Random(u32);
    impl Random {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }
    }

    /// The cheapest combination, by trying them all.
    fn by_force(prices: &BlockPrices<16>, block: &Pending<16>, price: i64) -> i64 {
        let places: Vec<usize> = (0..16).filter(|i| block.mask >> i & 1 == 1).collect();
        let mut best = 0;
        for mut number in 0..3usize.pow(places.len() as u32) {
            let mut trial = *block;
            let mut allowed = true;
            for &at in &places {
                let size = trial.levels[at].unsigned_abs();
                let size = match number % 3 {
                    0 => size,
                    1 => size - 1,
                    _ => {
                        allowed &= size <= MOST_DROPPED;
                        0
                    }
                };
                number /= 3;
                trial.levels[at] = size as i16 * trial.levels[at].signum();
                trial.mask &= !(u64::from(size == 0) << at);
            }
            if allowed && trial.mask != 0 {
                let bits = i64::from(prices.count(&trial.levels, trial.mask));
                best = best.min(price * bits - trial.saved() * 256);
            }
        }
        best
    }

    #[test]
    fn no_other_combination_is_cheaper() {
        let mut random = Random(17);
        let (mut dropped, mut kept) = (0, 0);
        for round in 0..1500 {
            let contexts = Contexts::new(Start::Inter((round % 3) as u8), (round % 52) as u8);
            let prices = Prices::new(&contexts);
            let mut block = Pending::<16>::EMPTY;
            for _ in 0..1 + random.below(6) {
                let at = random.below(16) as usize;
                let size = [1, 1, 1, 2, 3, 4 + random.below(20)][random.below(6) as usize] as i32;
                let exact = size * ONE + random.below(ONE as u32 * 7 / 8) as i32 - ONE * 7 / 16;
                block.exact[at] = exact;
                block.levels[at] = size as i16 * (1 - 2 * random.below(2) as i16);
                block.mask |= 1 << at;
            }
            let price = [2000, 9000, 40_000][round % 3];
            let forced = block.levels.iter().any(|level| level.unsigned_abs() > MOST_DROPPED);
            let least = by_force(&prices.luma, &block, price);
            let before = block.mask.count_ones();
            let bits = optimise(&prices.luma, &mut block, price);
            let cost = price * i64::from(bits) - block.saved() * 256;
            // A block that cannot be emptied may cost more than nothing.
            assert_eq!(cost.min(0), least, "round {round}");
            assert!(!forced || block.mask != 0);
            for (i, level) in block.levels.iter().enumerate() {
                assert_eq!(*level != 0, block.mask >> i & 1 == 1);
            }
            dropped += before - block.mask.count_ones();
            kept += block.mask.count_ones();
        }
        assert!(dropped > 300 && kept > 300, "{dropped} dropped, {kept} kept");
    }

    #[test]
    fn free_bits_keep_every_level() {
        let prices = Prices::new(&Contexts::new(Start::Intra, 30));
        let mut block = Pending::<16>::EMPTY;
        for (at, size) in [(0, 9), (3, 1), (15, 2)] {
            block.levels[at] = size;
            block.exact[at] = i32::from(size) * ONE + 20;
            block.mask |= 1 << at;
        }
        let levels = block.levels;
        assert!(optimise(&prices.luma, &mut block, 0) > 5 * BIT);
        assert_eq!((block.levels, block.mask), (levels, 0x8009));
        // At a price no error is worth, a single 1 is left of the small ones.
        block.levels[0] = 0;
        block.mask = 0x8008;
        assert!(optimise(&prices.luma, &mut block, 1 << 40) < 20 * BIT);
        assert_eq!(block.mask.count_ones(), 1);
        assert_eq!(block.levels.iter().map(|level| level.abs()).sum::<i16>(), 1);
    }
}
