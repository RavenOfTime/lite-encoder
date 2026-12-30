//! The filter that predicts a sample from those before it.
//!
//! It works on differences from an older sample, one behind the last that it uses. After
//! every sample its factors move one step in the direction that would have made the
//! prediction better, so a packet only says where they start.

use std::hint::black_box;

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

/// A channel to predict.
pub(super) struct Channel<'a> {
    pub(super) samples: &'a [i32],
    /// Takes what the filter leaves of them, and is as long.
    pub(super) left: &'a mut [i32],
    /// These start the filter.
    pub(super) factors: &'a mut [i32],
    pub(super) shift: u32,
}

/// [`Predict`] for one channel, or two at once, with 4, 8, 12 or 16 factors, from
/// [`SMALL_SHIFT`] on, and samples that fit in 16 bits. Everything about the factors then
/// fits in one row of 16 numbers.
///
/// How the factors change depends on what is left of a sample, and that on how they
/// changed before, so one sample has to wait for the other. While it does, the processor can
/// go on with the other channel. And all that depends on the samples alone is worked out ahead
/// for a block of them, for what is left above and below 0.
struct PredictSmall<'a, const CHANNELS: usize> {
    channels: [Channel<'a>; CHANNELS],
    /// The samples with [`BLOCK`] and twice [`WIDTH`] more behind the end.
    small: [&'a [i16]; CHANNELS],
    spare: u32,
}

const WIDTH: usize = 16;
const BLOCK: usize = 16;

/// From here on 16 steps of the largest distance, times 16, fit in 16 bits.
const SMALL_SHIFT: u32 = 5;

/// Numbers of one sample for each factor, the one for the oldest sample first.
type Row<T> = [T; WIDTH];

/// What is known ahead of a block of samples.
struct Ahead {
    /// How far each sample behind the oldest one is from it.
    differences: [Row<i16>; BLOCK],
    /// The way to go for each factor.
    directions: [Row<i16>; BLOCK],
    /// The steps in front of each one added up, behind as many zeros: rounded down, as it is
    /// for what is left above 0, and up. The second half is for work in between.
    sums: [[[[u16; 2 * WIDTH]; 2]; BLOCK]; 2],
    /// Whether all differences fit in 16 bits.
    is_near: bool,
}

impl Ahead {
    const EMPTY: Ahead = Ahead {
        differences: [[0; WIDTH]; BLOCK],
        directions: [[0; WIDTH]; BLOCK],
        sums: [[[[0; 2 * WIDTH]; 2]; BLOCK]; 2],
        is_near: true,
    };

    /// `samples` begin with the oldest that the first of the block needs.
    #[inline(always)]
    fn look(&mut self, samples: &[i16; BLOCK + WIDTH], order: usize, shift: u32) {
        let is_used: Row<i16> = std::array::from_fn(|i| if i < order { -1 } else { 0 });
        let [sums, other] = &mut self.sums;
        let mut most = [0; WIDTH];
        let rows = sums.iter_mut().zip(&mut self.differences).zip(&mut self.directions);
        for (window, ((sums, differences), directions)) in samples.array_windows::<{ WIDTH + 1 }>().zip(rows) {
            let oldest = window[0];
            let Some(&before) = window.last_chunk::<WIDTH>() else { return };
            let (mut down, mut up) = ([0; WIDTH], [0; WIDTH]);
            let (mut difference, mut direction) = ([0; WIDTH], [0; WIDTH]);
            for i in 0..WIDTH {
                let distance = before[i].abs_diff(oldest);
                let one = distance.min(1);
                most[i] |= distance & is_used[i] as u16;
                down[i] = (distance >> shift) * (i as u16 + 1);
                up[i] = (((distance - one) >> shift) + one) * (i as u16 + 1);
                difference[i] = before[i].wrapping_sub(oldest);
                direction[i] = (i16::from(oldest > before[i]) - i16::from(oldest < before[i])) & is_used[i];
            }
            sums[0][WIDTH..].copy_from_slice(&down);
            sums[1][WIDTH..].copy_from_slice(&up);
            *differences = difference;
            *directions = direction;
        }
        self.is_near = most.iter().fold(0, |all, distance| all | distance) < 0x8000;
        // Sums of two, of four, of eight and of all.
        add_up(sums, other, 1, 1);
        add_up(other, sums, 2, 0);
        add_up(sums, other, 4, 0);
        add_up(other, sums, 8, 0);
    }
}

/// Each number and the one `back` before it are added up, or the largest number is taken.
#[inline(always)]
fn add_up(from: &[[[u16; 2 * WIDTH]; 2]; BLOCK], to: &mut [[[u16; 2 * WIDTH]; 2]; BLOCK], back: usize, skip: usize) {
    for (from, to) in from.as_flattened().iter().zip(to.as_flattened_mut()) {
        black_box(());
        for i in WIDTH..2 * WIDTH {
            to[i] = from[i - skip].saturating_add(from[i - skip - back]);
        }
    }
}

/// The sum of the products.
#[inline(always)]
fn dot(a: &Row<i16>, b: &Row<i16>) -> i32 {
    // Read as rows, not one by one.
    let (a, b) = (black_box(a), black_box(b));
    let mut sum = 0_i32;
    for i in 0..WIDTH {
        sum = sum.wrapping_add(i32::from(a[i]) * i32::from(b[i]));
    }
    sum
}

/// Take steps in these `directions`, turned round if `turn` is -1, as long as the `sums` in
/// front of them are less than `size`.
#[inline(always)]
fn learn(row: &mut Row<i16>, directions: &Row<i16>, sums: &Row<u16>, turn: i16, size: u16) {
    let (now, directions, sums) = (*row, *directions, *sums);
    let mut next = [0; WIDTH];
    for i in 0..WIDTH {
        let step = (directions[i] ^ turn) - turn;
        next[i] = now[i].wrapping_sub(if sums[i] < size { step } else { 0 });
    }
    *row = next;
}

/// [`learn`] from what is left when that is one more than fits: -65,536.
#[cold]
fn learn_slowly(row: &mut Row<i16>, before: &[i16], shift: u32, left: i32) {
    let order = before.len() - 1;
    let mut factors: Vec<i32> = row[..order].iter().rev().map(|&factor| factor.into()).collect();
    let before: Vec<i32> = before.iter().map(|&sample| sample.into()).collect();
    Filter { factors: &mut factors, shift }.learn(&before, left);
    for (to, factor) in row.iter_mut().zip(factors.iter().rev()) {
        *to = *factor as i16;
    }
}

impl<const CHANNELS: usize> Kernel for PredictSmall<'_, CHANNELS> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let PredictSmall { mut channels, small, spare } = self;
        // In memory, or the compiler would keep each number on its own.
        let mut memory = [const { Ahead::EMPTY }; CHANNELS];
        let ahead = black_box(&mut memory);
        let mut memory = [[0_i16; WIDTH]; CHANNELS];
        let rows = black_box(&mut memory);
        for (row, channel) in rows.iter_mut().zip(&channels) {
            for (to, &factor) in row.iter_mut().zip(channel.factors.iter().rev()) {
                *to = factor as i16;
            }
        }
        // The one with fewer factors begins earlier and ends later.
        let length = channels.iter().map(|channel| channel.samples.len() - channel.factors.len() - 1).max();
        for start in (0..length.unwrap_or(0)).step_by(BLOCK) {
            let mut blocks = [&[0_i16; BLOCK + 2 * WIDTH]; CHANNELS];
            for ((block, small), (ahead, channel)) in blocks.iter_mut().zip(small).zip(ahead.iter_mut().zip(&channels)) {
                let Some(samples) = small[start..].first_chunk() else { return };
                *block = samples;
                let Some(samples) = samples.first_chunk() else { return };
                ahead.look(samples, channel.factors.len(), channel.shift);
            }
            let mut left = [[0; BLOCK]; CHANNELS];
            for at in 0..BLOCK {
                for channel in 0..CHANNELS {
                    let (samples, ahead, row) = (blocks[channel], &ahead[channel], &mut rows[channel]);
                    let Channel { factors, shift, .. } = &channels[channel];
                    let oldest = i32::from(samples[at]);
                    let sum = if ahead.is_near {
                        dot(row, &ahead.differences[at])
                    } else {
                        let before = row.iter().zip(&samples[at + 1..]);
                        before.fold(0_i32, |sum, (&factor, &sample)| {
                            sum.wrapping_add(i32::from(factor).wrapping_mul(i32::from(sample) - oldest))
                        })
                    };
                    let predicted = oldest + (sum.wrapping_add((1 << shift) >> 1) >> shift);
                    let sample = i32::from(samples[(at + factors.len() + 1).min(BLOCK + 2 * WIDTH - 1)]);
                    let rest = wrap(sample - predicted, spare);
                    left[channel][at] = rest;

                    let Ok(size) = u16::try_from(rest.unsigned_abs()) else {
                        learn_slowly(row, &samples[at..][..=factors.len()], *shift, rest);
                        continue;
                    };
                    let sums = &ahead.sums[0][at][usize::from(rest < 0)];
                    let Some(sums) = sums.last_chunk::<WIDTH>() else { return };
                    learn(row, &ahead.directions[at], sums, (rest >> 31) as i16, size);
                }
            }
            for (left, channel) in left.iter().zip(&mut channels) {
                let to = &mut channel.left[(channel.factors.len() + 1 + start).min(channel.samples.len())..];
                let count = to.len().min(BLOCK);
                to[..count].copy_from_slice(&left[..count]);
            }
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

/// The other way round: what is left of the samples of one channel or two, which are equally
/// long. It fits in `bits` bits.
pub(super) fn predict<const CHANNELS: usize>(mut channels: [Channel; CHANNELS], bits: u32) {
    let spare = 32 - bits;
    for Channel { samples, left, factors, .. } in &mut channels {
        let mut last = 0;
        for (left, &sample) in left.iter_mut().zip(*samples).take(factors.len() + 1) {
            *left = wrap(sample.wrapping_sub(last), spare);
            last = sample;
        }
    }
    if channels.iter().all(is_small) {
        let small = channels.each_ref().map(|channel| {
            let mut small = Vec::with_capacity(channel.samples.len() + BLOCK + 2 * WIDTH);
            small.extend(channel.samples.iter().map(|&sample| sample as i16));
            small.resize(channel.samples.len() + BLOCK + 2 * WIDTH, 0);
            small
        });
        let small = small.each_ref().map(|small| &small[..]);
        return avx2::run(PredictSmall { channels, small, spare });
    }
    channels.into_iter().for_each(|channel| predict_any(channel, spare));
}

/// The part with the filter, for one channel of any kind.
fn predict_any(channel: Channel, spare: u32) {
    let Channel { samples, left, factors, shift } = channel;
    let order = factors.len();
    if samples.len() > order + 1 {
        let filter = Filter { factors, shift };
        with_order!(order, Predict!(samples, left, filter, spare));
    }
}

/// Whether [`PredictSmall`] can do it.
fn is_small(channel: &Channel) -> bool {
    matches!(channel.factors.len(), 4 | 8 | 12 | 16)
        && channel.samples.len() > channel.factors.len() + 1
        && channel.shift >= SMALL_SHIFT
        && channel.samples.iter().fold(true, |fits, &sample| fits & (i32::from(sample as i16) == sample))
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
                    let (samples, factors) = (&samples[..length], &mut ends[0][..]);
                    predict([Channel { samples, left: &mut left, factors, shift: 9 }], bits);
                    restore(&mut left, &mut ends[1], 9, bits);
                    assert!(left == samples, "{bits} bits, {order} factors, {length} samples");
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

    /// Two channels at a time, with rows of 16-bit numbers, against one at a time without.
    #[test]
    fn small_samples_are_predicted_alike() {
        let mut state = 1_u32;
        let mut random = || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) as i32
        };
        let kinds: [Vec<i32>; 5] = [
            wave(16),
            (0..4096).map(|_| random() - 32_768).collect(),
            // As far from each other as can be.
            (0..4096).map(|_| if random() % 3 == 0 { -32_768 } else { 32_767 }).collect(),
            (0..4096).map(|at| if at % 300 < 250 { 0 } else { random() % 5 - 2 }).collect(),
            wave(16).iter().map(|sample| sample / 3).collect(),
        ];
        let starts: Vec<i32> = (0..16).map(|at| [9000, -4000, 32_767, 5, -32_768, 77, 0, -1][at % 8]).collect();
        // What is left at its largest, which takes a way of its own.
        let mut largest = 0;
        for round in 0..200 {
            let orders = [round % 4, round / 4 % 4].map(|at| 4 * at + 4);
            let shifts = [SMALL_SHIFT + round as u32 % 11, SMALL_SHIFT + round as u32 / 7 % 11];
            let length = [4096, 4096, 18, 19, 40, 100, 1001][round % 7];
            let samples = [&kinds[round % 5][..length], &kinds[round / 5 % 5][4096 - length..]];
            let bits = 16 + round as u32 / 3 % 2;
            let (mut left, mut expected) = ([0, 1].map(|_| vec![0; length]), [0, 1].map(|_| vec![0; length]));
            for (at, left) in expected.iter_mut().enumerate() {
                let (samples, mut factors) = (samples[at], starts[..orders[at]].to_vec());
                left[0] = samples[0];
                for (left, pair) in left[1..=orders[at]].iter_mut().zip(samples.windows(2)) {
                    *left = wrap(pair[1] - pair[0], 32 - bits);
                }
                predict_any(Channel { samples, left, factors: &mut factors, shift: shifts[at] }, 32 - bits);
                largest += left.iter().filter(|&&left| left == -65_536).count();
            }
            let mut factors = orders.map(|order| starts[..order].to_vec());
            let [first, second] = &mut left;
            let [one, other] = &mut factors;
            let first = Channel { samples: samples[0], left: first, factors: one, shift: shifts[0] };
            let second = Channel { samples: samples[1], left: second, factors: other, shift: shifts[1] };
            assert!(is_small(&first) && is_small(&second));
            if round % 5 == 4 {
                predict([first], bits);
                predict([second], bits);
            } else {
                predict([first, second], bits);
            }
            assert!(left == expected, "{round}: {orders:?} factors, shifts {shifts:?}, {length} samples");
        }
        assert!(largest > 0);
    }

    #[test]
    fn it_learns() {
        let samples = wave(16);
        let mut left = vec![0; 4096];
        // Nothing but the oldest sample to start with.
        predict([Channel { samples: &samples, left: &mut left, factors: &mut [0; 8], shift: 9 }], 16);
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
