//! The filter that predicts a sample from those before it.
//!
//! It works on differences from an older sample, one behind the last that it uses. After
//! every sample its factors move one step in the direction that would have made the
//! prediction better, so a packet only says where they start.

use crate::avx2::{self, Kernel};

/// The most factors that a filter can have.
pub(super) const MAX_ORDER: usize = 30;

/// This order stands for plain differences between neighbours.
pub(super) const DIFFERENCES: usize = 31;

/// Cut a sum to samples of 32 - `spare` bits, as they wrap round in the format.
#[inline(always)]
fn wrap(value: i32, spare: u32) -> i32 {
    (value << spare) >> spare
}

/// The factors, the newest sample's first, and what they do with the samples before one:
/// `before` has one more than there are factors, and the oldest is only what the others
/// are compared with.
struct Filter<'a> {
    factors: &'a mut [i32],
    shift: u32,
}

impl Filter<'_> {
    #[inline(always)]
    fn predict(&self, before: &[i32]) -> i32 {
        let Some((&oldest, before)) = before.split_first() else { return 0 };
        let mut sum = 0_i32;
        for (&factor, &sample) in self.factors.iter().zip(before.iter().rev()) {
            sum = sum.wrapping_add(factor.wrapping_mul(sample.wrapping_sub(oldest)));
        }
        oldest.wrapping_add(sum.wrapping_add((1 << self.shift) >> 1) >> self.shift)
    }

    /// Learn from what was `left` of the sample behind `before`: from the oldest sample to
    /// the newest, until the rest is explained.
    #[inline(always)]
    fn learn(&mut self, before: &[i32], left: i32) {
        let Some((&oldest, before)) = before.split_first() else { return };
        let sign = left.signum();
        let mut left = left.wrapping_mul(sign);
        for ((factor, &sample), weight) in self.factors.iter_mut().rev().zip(before).zip(1..) {
            if left <= 0 {
                break;
            }
            let difference = oldest.wrapping_sub(sample);
            let direction = difference.signum().wrapping_mul(sign);
            *factor = i32::from((*factor - direction) as i16);
            // Rounded down before the sign is taken off, so not alike for both signs.
            let step = (difference.wrapping_mul(direction) >> self.shift).wrapping_mul(sign);
            left = left.wrapping_sub(step.wrapping_mul(weight));
        }
    }
}

/// The same for 4, 8, 12 or 16 factors and samples of up to [`CALM_BITS`] bits, without a branch:
/// where the search for an explanation ends can't be foreseen, and processors lose much
/// time with that.
struct Calm<const N: usize> {
    /// The oldest sample's first.
    factors: [i32; N],
    shift: u32,
}

const CALM_ORDER: usize = 16;

/// For these the steps of 16 factors can't overflow, from [`CALM_SHIFT`] on.
const CALM_BITS: u32 = 26;
const CALM_SHIFT: u32 = 4;

impl<const N: usize> Calm<N> {
    #[inline(always)]
    fn new(filter: &Filter) -> Self {
        Calm { factors: std::array::from_fn(|at| filter.factors[N - 1 - at]), shift: filter.shift }
    }

    #[inline(always)]
    fn predict(&self, oldest: i32, before: &[i32; N]) -> i32 {
        let products = self.factors.iter().zip(before);
        let sum = products.fold(0_i32, |sum, (factor, sample)| {
            sum.wrapping_add(factor.wrapping_mul(sample - oldest))
        });
        oldest + (sum.wrapping_add((1 << self.shift) >> 1) >> self.shift)
    }

    #[inline(always)]
    fn learn(&mut self, oldest: i32, before: &[i32; N], left: i32) {
        // -1 for negative ones, which turns signs round.
        let turn = left >> 31;
        let left = (left ^ turn) - turn;
        // What was below 0 was rounded away from it.
        let round = turn & ((1 << self.shift) - 1);
        let mut steps = [0; N];
        let mut directions = [0; N];
        for (at, sample) in before.iter().enumerate() {
            let difference = oldest - sample;
            steps[at] = ((difference.abs() + round) >> self.shift) * (at as i32 + 1);
            directions[at] = (difference.signum() ^ turn) - turn;
        }
        // What is left before each of them: four at a time, sums of two and then of four.
        let mut left = left;
        let groups = self.factors.as_chunks_mut::<4>().0.iter_mut();
        for ((factors, steps), directions) in groups.zip(steps.as_chunks::<4>().0).zip(directions.as_chunks::<4>().0) {
            let [a, b, c, d] = *steps;
            let sums = add([0, a, b, c], [0, 0, a, b]);
            let sums = add(sums, [0, 0, 0, a]);
            for at in 0..4 {
                let is_open = -i32::from(sums[at] < left);
                factors[at] = i32::from((factors[at] - (directions[at] & is_open)) as i16);
            }
            left -= a + b + c + d;
        }
    }
}

#[inline(always)]
fn add(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    std::array::from_fn(|at| a[at] + b[at])
}

/// Whether [`Calm`] can take the place of [`Filter`].
#[inline(always)]
fn is_calm(order: usize, shift: u32, spare: u32) -> bool {
    order <= CALM_ORDER && order.is_multiple_of(4) && shift >= CALM_SHIFT && spare >= 32 - CALM_BITS
}

/// Turn what is left of samples into the samples, in the same place.
struct Restore<'a, const N: usize> {
    values: &'a mut [i32],
    filter: Filter<'a>,
    spare: u32,
}

impl<const N: usize> Kernel for Restore<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Restore { values, filter: Filter { factors, shift }, spare } = self;
        let Some(factors) = factors.first_chunk_mut::<N>() else { return };
        let mut filter = Filter { factors, shift };
        if is_calm(N, shift, spare) {
            let mut filter = Calm::<N>::new(&filter);
            for at in N + 1..values.len() {
                let (before, rest) = values[at - N - 1..].split_at_mut(N + 1);
                let Some((&oldest, before)) = before.split_first() else { return };
                let Some(before) = before.first_chunk::<N>() else { return };
                let left = rest[0];
                rest[0] = wrap(filter.predict(oldest, before) + left, spare);
                filter.learn(oldest, before, left);
            }
            return;
        }
        for at in N + 1..values.len() {
            let (before, rest) = values[at - N - 1..].split_at_mut(N + 1);
            let left = rest[0];
            rest[0] = wrap(filter.predict(before).wrapping_add(left), spare);
            filter.learn(before, left);
        }
    }
}

/// Turn samples into what is left of them.
struct Predict<'a, const N: usize> {
    samples: &'a [i32],
    left: &'a mut [i32],
    filter: Filter<'a>,
    spare: u32,
}

impl<const N: usize> Kernel for Predict<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Predict { samples, left, filter: Filter { factors, shift }, spare } = self;
        let Some(factors) = factors.first_chunk_mut::<N>() else { return };
        let mut filter = Filter { factors, shift };
        if is_calm(N, shift, spare) {
            let mut filter = Calm::<N>::new(&filter);
            for (window, left) in samples.windows(N + 2).zip(&mut left[N + 1..]) {
                let (oldest, before, sample) = (window[0], &window[1..], window[N + 1]);
                let Some(before) = before.first_chunk::<N>() else { return };
                *left = wrap(sample - filter.predict(oldest, before), spare);
                filter.learn(oldest, before, *left);
            }
            return;
        }
        for (window, left) in samples.windows(N + 2).zip(&mut left[N + 1..]) {
            let (before, sample) = window.split_at(N + 1);
            *left = wrap(sample[0].wrapping_sub(filter.predict(before)), spare);
            filter.learn(before, *left);
        }
    }
}

/// Call a function with the number of factors as a constant.
macro_rules! with_order {
    ($order:expr, $run:ident!($($argument:tt)*)) => {
        with_order!(@ $order, $run, ($($argument)*),
            1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30)
    };
    (@ $order:expr, $run:ident, $arguments:tt, $($n:literal)*) => {
        match $order {
            $($n => with_order!(@@ $n, $run, $arguments),)*
            _ => {}
        }
    };
    (@@ $n:literal, $run:ident, ($($argument:tt)*)) => { avx2::run($run::<$n> { $($argument)* }) };
}

/// The samples of `bits` bits that `values` are the rest of. `factors` start the filter; with
/// none of them the values are the samples.
pub(super) fn restore(values: &mut [i32], factors: &mut [i32], shift: u32, bits: u32) {
    let spare = 32 - bits;
    // There is not enough before the first ones for the filter.
    sum_up(&mut values[..], factors.len() + 1, spare);
    let order = factors.len();
    let filter = Filter { factors, shift };
    with_order!(order, Restore!(values, filter, spare));
}

/// Undo [`DIFFERENCES`].
pub(super) fn restore_differences(values: &mut [i32], bits: u32) {
    sum_up(values, usize::MAX, 32 - bits);
}

fn sum_up(values: &mut [i32], count: usize, spare: u32) {
    let mut sum = 0;
    for value in values.iter_mut().take(count) {
        sum = wrap(value.wrapping_add(sum), spare);
        *value = sum;
    }
}

/// The other way round: what is `left` of `samples`. It fits in `bits` bits.
pub(super) fn predict(samples: &[i32], left: &mut [i32], factors: &mut [i32], shift: u32, bits: u32) {
    let spare = 32 - bits;
    let order = factors.len();
    let mut last = 0;
    for (left, &sample) in left.iter_mut().zip(samples).take(order + 1) {
        *left = wrap(sample.wrapping_sub(last), spare);
        last = sample;
    }
    if samples.len() > order + 1 {
        let filter = Filter { factors, shift };
        with_order!(order, Predict!(samples, left, filter, spare));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(bits: u32) -> Vec<i32> {
        let top = f64::from(1_u32 << (bits - 1)) - 1.0;
        let mut state = 1_u32;
        (0..4096)
            .map(|at| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = f64::from(state >> 16) / 65_536.0 - 0.5;
                let at = f64::from(at);
                // Loud enough to be cut off in places.
                let wave = 0.7 * (at * 0.03).sin() + 0.4 * (at * 0.31).sin() + 0.02 * noise;
                (wave.clamp(-1.0, 1.0) * top) as i32
            })
            .collect()
    }

    #[test]
    fn samples_come_back() {
        for bits in [16, 17, 24, 25, 32] {
            let samples = wave(bits.min(24));
            for order in [1, 2, 4, 5, 8, 16, 30] {
                for length in [0, 1, order, order + 1, order + 2, 4096] {
                    let start: Vec<i32> = (0..order as i32).map(|at| [900, -400, 30, 5][at as usize % 4]).collect();
                    let mut left = vec![0; length];
                    let mut ends = [start.clone(), start.clone()];
                    predict(&samples[..length], &mut left, &mut ends[0], 9, bits);
                    restore(&mut left, &mut ends[1], 9, bits);
                    assert!(left == samples[..length], "{bits} bits, {order} factors, {length} samples");
                }
            }
        }
    }

    #[test]
    fn both_filters_do_the_same() {
        let samples = wave(CALM_BITS);
        let start = [900, -400, 32_767, 5, -32_768, 77, 0, -1].repeat(2);
        for (at, window) in samples.windows(CALM_ORDER + 1).enumerate() {
            let left = (samples[at / 2] >> (at % 27)) - (at % 3) as i32;
            let mut factors = start.clone();
            let mut filter = Filter { factors: &mut factors, shift: CALM_SHIFT + at as u32 % 12 };
            let mut calm = Calm::<CALM_ORDER>::new(&filter);
            let before = window[1..].first_chunk().unwrap();
            assert_eq!(calm.predict(window[0], before), filter.predict(window));
            filter.learn(window, left);
            calm.learn(window[0], before, left);
            factors.reverse();
            assert_eq!(factors, calm.factors);
        }
    }

    #[test]
    fn it_learns() {
        let samples = wave(16);
        let mut left = vec![0; 4096];
        // Nothing but the oldest sample to start with.
        predict(&samples, &mut left, &mut [0; 8], 9, 16);
        let size = |left: &[i32]| left.iter().map(|&value| f64::from(value).abs()).sum::<f64>();
        assert!(size(&left[3096..]) * 4.0 < size(&left[8..1008]));
    }

    #[test]
    fn differences_are_summed_up() {
        let mut values = [3, -1, 0, 32_767];
        restore_differences(&mut values, 16);
        // The last one wraps round.
        assert_eq!(values, [3, 2, 2, -32_767]);
    }

    #[test]
    fn the_filter_does_what_apple_describes() {
        // By hand: two factors with a shift of 1. The first three samples are 10, 13, 17, and
        // the next is 10 + ((2 * (17 - 10) + 1 * (13 - 10) + 1) >> 1) + 5 = 24.
        let mut values = [10, 3, 4, 5, -9];
        let mut factors = [2, 1];
        restore(&mut values[..4], &mut factors, 1, 16);
        assert_eq!(values[..4], [10, 13, 17, 24]);
        // The older sample first: 10 - 13 explains 1 of the 5, so the other one learns too.
        assert_eq!(factors, [3, 2]);
    }
}
