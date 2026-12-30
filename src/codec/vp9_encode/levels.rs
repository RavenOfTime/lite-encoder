//! From coefficients to the levels that are coded, and back.
//!
//! Rounding every coefficient to the nearest level is not the best one can do:
//! a level less costs fewer bits, and often the error grows by less than those
//! bits are worth. So for each coefficient the level nearest to it, the one
//! below and none at all are weighed against each other, with what their tokens
//! really cost at that place, and the block ends where that is best for the
//! whole of it.

use std::sync::LazyLock;

use super::places::coef_context;
use super::prices::{rest_of, token, Prices, Tokens, TABLED};
use super::transform::Coefs;
use crate::avx2::{self, Kernel};
use crate::codec::vp9::tables::*;
use crate::codec::vp9::transform::{coefficient_index, Residual};

/// One position of a scan. Places are those of the decoder's
/// `coefficient_index`.
#[derive(Clone, Copy)]
pub(super) struct Step {
    pub(super) place: u16,
    /// The two coefficients whose size gives the context (spec 9.3.2).
    pub(super) around: [u16; 2],
    pub(super) band: u8,
}

/// The order of the coefficients of a transform block.
pub(super) struct Scan {
    pub(super) steps: Vec<Step>,
    /// For each place how many coefficients there are up to it.
    counts: Vec<i16>,
    /// For each place its own position in the scan, and those of the places
    /// below it and to its right, whose contexts it has a part in.
    touched: Vec<[u16; 3]>,
}

/// By size and type of the transform (6.4.25).
pub(super) fn scan(tx_size: u8, tx_type: u8) -> &'static Scan {
    static SCANS: LazyLock<Vec<Scan>> = LazyLock::new(|| {
        (0..16).map(|i| make_scan(i / 4, (i % 4) as u8)).collect()
    });
    &SCANS[usize::from(tx_size) * 4 + usize::from(tx_type)]
}

fn make_scan(tx_size: usize, tx_type: u8) -> Scan {
    let order: &[u16] = match (tx_size, tx_type) {
        (0, ADST_DCT) => &ROW_SCAN_4X4,
        (0, DCT_ADST) => &COL_SCAN_4X4,
        (0, _) => &DEFAULT_SCAN_4X4,
        (1, ADST_DCT) => &ROW_SCAN_8X8,
        (1, DCT_ADST) => &COL_SCAN_8X8,
        (1, _) => &DEFAULT_SCAN_8X8,
        (2, ADST_DCT) => &ROW_SCAN_16X16,
        (2, DCT_ADST) => &COL_SCAN_16X16,
        (2, _) => &DEFAULT_SCAN_16X16,
        _ => &DEFAULT_SCAN_32X32,
    };
    let n = 4usize << tx_size;
    let place = |(row, col): (usize, usize)| coefficient_index(tx_size, row, col) as u16;
    let bands: &[u8] = if tx_size == 0 { &COEFBAND_4X4 } else { &COEFBAND_8X8PLUS };
    let mut counts = vec![0; n * n];
    let mut steps = Vec::with_capacity(n * n);
    for (i, (&at, &band)) in order.iter().zip(bands).enumerate() {
        let (row, col) = (usize::from(at) / n, usize::from(at) % n);
        let above = (row.saturating_sub(1), col);
        let left = (row, col.saturating_sub(1));
        let around = match (row, col, tx_type) {
            (0, 0, _) => [(0, 0); 2],
            (_, 0, _) => [above; 2],
            (0, ..) => [left; 2],
            (.., DCT_ADST) => [above; 2],
            (.., ADST_DCT) => [left; 2],
            _ => [above, left],
        };
        let here = place((row, col));
        counts[usize::from(here)] = i as i16 + 1;
        steps.push(Step { place: here, around: around.map(place), band });
    }
    let position = |row: usize, col: usize| counts[usize::from(place((row, col)))] as u16 - 1;
    let mut touched = vec![[0; 3]; n * n];
    for (row, col) in (0..n * n).map(|i| (i / n, i % n)) {
        touched[usize::from(place((row, col)))] =
            [position(row, col), position((row + 1).min(n - 1), col), position(row, (col + 1).min(n - 1))];
    }
    Scan { steps, counts, touched }
}

/// A transform block that is to be coded.
#[derive(Clone, Copy)]
pub(super) struct Kind {
    pub(super) tx_size: u8,
    pub(super) tx_type: u8,
    pub(super) chroma: bool,
    pub(super) inter: bool,
    /// How many of the blocks above and to the left have coefficients.
    pub(super) context: usize,
    /// The quantizer's steps for the first coefficient and for the others.
    pub(super) steps: [i32; 2],
}

/// How hard to look for the best levels, and what a bit is worth.
#[derive(Clone, Copy)]
pub(super) struct Effort {
    /// What a part of a bit is worth, as squared error of samples.
    pub(super) lambda: f32,
    /// Weigh several levels for each coefficient.
    pub(super) weigh: bool,
}

/// What came of it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Outcome {
    /// How many levels are coded.
    pub(super) end: usize,
    pub(super) bits: u32,
    /// The squared error in the samples, and what it is with no coefficient.
    pub(super) error: f32,
    pub(super) energy: f32,
}

/// Room to work in.
pub(super) struct Room {
    levels: Box<Levels>,
    /// Which eights of them have any that is not 0.
    some: [i16; 128],
    /// How large the levels are that were chosen so far, as contexts see it.
    /// All 0 between two blocks.
    sizes: Box<[u8; 1024]>,
}

impl Default for Room {
    fn default() -> Self {
        Room { levels: Box::new(Levels([0; 1024])), some: [0; 128], sizes: Box::new([0; 1024]) }
    }
}

#[repr(align(32))]
struct Levels([i16; 1024]);

/// Rounds all coefficients. The output is the number of levels up to the last
/// one that is not 0, and the sum of the squares.
struct Rounding<'a> {
    coefs: &'a [f32],
    /// 1 divided by the step.
    inverse: f32,
    /// What is added before the fraction is dropped.
    bias: f32,
    counts: &'a [i16],
    levels: &'a mut Levels,
    some: &'a mut [i16; 128],
}

impl Kernel for Rounding<'_> {
    type Output = (usize, f32);

    #[inline(always)]
    fn run(self) -> (usize, f32) {
        // Numbers of this size have no room for a fraction, so adding it rounds
        // to the nearest whole number, which is then in the lowest bits.
        const WHOLE: f32 = 12_582_912.0;
        let bias = self.bias - 0.5;
        let mut last = [0i32; 8];
        let mut energy = [0.0f32; 8];
        let blocks = self.coefs.as_chunks::<8>().0.iter().zip(self.counts.as_chunks::<8>().0);
        for (((coefs, counts), levels), some) in blocks.zip(self.levels.0.as_chunks_mut::<8>().0).zip(self.some) {
            let mut wide = [0i32; 8];
            for i in 0..8 {
                energy[i] += coefs[i] * coefs[i];
                wide[i] = (coefs[i].abs() * self.inverse + bias + WHOLE).to_bits() as i32 - WHOLE.to_bits() as i32;
            }
            for i in 0..8 {
                last[i] = last[i].max(if wide[i] > 0 { i32::from(counts[i]) } else { 0 });
            }
            for i in 0..8 {
                levels[i] = wide[i] as i16;
            }
            *some = levels.iter().fold(0, |some, &level| some | level);
        }
        let last = last.iter().fold(0, |most, &last| most.max(last));
        (last as usize, energy.iter().sum())
    }
}

/// What the decoder makes of a level.
#[inline(always)]
pub(super) fn dequantised(level: i32, step: i32, tx_size: u8) -> i32 {
    (level * step) >> u32::from(tx_size == 3)
}

/// How large a level is in the eyes of the contexts.
#[inline(always)]
fn size_class(level: u32) -> u8 {
    ENERGY_CLASS[token(level)]
}

/// A block without levels, whose differences have this sum of squares.
pub(super) fn empty(kind: Kind, prices: &Prices, squares: f32) -> Outcome {
    let group = coef_context(kind.tx_size.into(), kind.chroma.into(), kind.inter.into(), 0, 0);
    let bits = prices.coefs[(group + kind.context) % prices.coefs.len()].end;
    Outcome { end: 0, bits: bits.into(), error: squares, energy: squares }
}

/// Chooses levels for a block of coefficients and appends them to `levels`, in
/// the order of the scan and with their signs.
pub(super) fn choose(
    coefs: &Coefs,
    kind: Kind,
    effort: Effort,
    prices: &Prices,
    room: &mut Room,
    levels: &mut Vec<i16>,
) -> Outcome {
    let Kind { tx_size, steps: [dc, ac], .. } = kind;
    let count = 16usize << (2 * tx_size);
    let scan = scan(tx_size, kind.tx_type);
    // The larger blocks have half the steps, and a square in the samples is 16
    // times one of theirs instead of 64 times.
    let (half, squares) = if tx_size == 3 { (0.5, 16.0) } else { (1.0, 64.0) };
    let bias = if effort.weigh { 0.5 } else if kind.inter { 0.25 } else { 0.35 };
    let (mut last, energy) = avx2::run(Rounding {
        coefs: &coefs.0[..count],
        inverse: 1.0 / (ac as f32 * half),
        bias,
        counts: &scan.counts,
        levels: &mut room.levels,
        some: &mut room.some,
    });
    let first = (coefs.0[0].abs() / (dc as f32 * half) + bias) as i16;
    room.levels.0[0] = first;
    if last <= 1 {
        last = usize::from(first > 0);
    }
    let group = coef_context(tx_size.into(), kind.chroma.into(), kind.inter.into(), 0, 0);
    let own: &[Tokens; 36] = prices.coefs[group..].first_chunk().expect("six contexts in six bands");
    let prices_of = |band: u8, context: usize| &own[(usize::from(band) * 6 + context).min(35)];
    let nothing = prices_of(0, kind.context).end;
    let energy_of_samples = energy / squares;
    let nothing = Outcome { end: 0, bits: nothing.into(), error: energy_of_samples, energy: energy_of_samples };
    if last == 0 {
        return nothing;
    }

    // Most levels are 0, and most of those have no other one near them. So only
    // the positions of the others are looked at, and the ones whose context
    // they change; between those lie zeros which all have context 0.
    let mut marks = [0u64; 16];
    room.some[0] |= first;
    for (eight, _) in room.some[..count / 8].iter().enumerate().filter(|(_, &some)| some != 0) {
        let places = 8 * eight..8 * eight + 8;
        for (_, touched) in room.levels.0[places.clone()].iter().zip(&scan.touched[places]).filter(|(&level, _)| level != 0) {
            for at in touched {
                marks[(usize::from(*at) / 64) & 15] |= 1 << (at % 64);
            }
        }
    }
    marks[0] |= 1;

    let begin = levels.len();
    levels.resize(begin + last, 0);
    let coded = &mut levels[begin..];
    let lambda = effort.lambda * squares;
    // Everything is measured against a block without coefficients: how much
    // less error there is, and how many bits so far.
    let (mut gain, mut bits) = (0.0f32, 0u32);
    let mut best = (0, 0.0f32, u32::from(prices_of(0, kind.context).end));
    let mut best_sum = lambda * best.2 as f32;
    let sizes = &mut *room.sizes;
    let mut after_zero = false;
    let context_at = |sizes: &[u8; 1024], step: &Step| {
        let [a, b] = step.around.map(|place| usize::from(sizes[usize::from(place) & 1023]));
        (1 + a + b) >> 1
    };
    // The first position that has not been paid for.
    let mut open = 0;
    'all: for (word, &mark) in marks.iter().enumerate() {
        let mut mark = mark;
        while mark != 0 {
            let i = word * 64 + mark.trailing_zeros() as usize;
            mark &= mark - 1;
            if i >= last {
                break 'all;
            }
            if open < i {
                if !after_zero {
                    bits += u32::from(prices_of(scan.steps[open].band, 0).more);
                }
                bits += zeros(scan, own, open, i);
                after_zero = true;
            }
            open = i + 1;
            let step = &scan.steps[i];
            let place = usize::from(step.place) & 1023;
            let context = if i == 0 { kind.context } else { context_at(sizes, step) };
            let costs = prices_of(step.band, context);
            let before = if after_zero { 0 } else { u32::from(costs.more) };
            let level = room.levels.0[place] as i32;
            let zero = before + u32::from(costs.token[0]);
            if level == 0 {
                bits += zero;
                after_zero = true;
                continue;
            }
            let coef = coefs.0[place];
            let quantizer = if i == 0 { dc } else { ac };
            // What a level costs, and how much error it takes away.
            let weigh = |level: i32| {
                let known = level as u32;
                let rest = if (known as usize) < TABLED { prices.rest[known as usize].into() } else { rest_of(known) };
                let bits = before + u32::from(costs.token[token(known)]) + rest;
                let off = coef.abs() - dequantised(level, quantizer, tx_size) as f32;
                (coef * coef - off * off, bits)
            };
            let (less, cost) = weigh(level);
            let mut chosen = (level, less, cost);
            if effort.weigh {
                let mut sum = lambda * cost as f32 - less;
                if level > 1 {
                    let (less, bits) = weigh(level - 1);
                    let other = lambda * bits as f32 - less;
                    if other < sum {
                        (sum, chosen) = (other, (level - 1, less, bits));
                    }
                }
                if level <= 2 && lambda * zero as f32 <= sum {
                    chosen = (0, 0.0, zero);
                }
            }
            let (level, less, cost) = chosen;
            gain += less;
            bits += cost;
            after_zero = level == 0;
            if level > 0 {
                sizes[place] = size_class(level as u32);
                coded[i] = if coef < 0.0 { -level } else { level } as i16;
                let end = scan.steps.get(i + 1).map_or(0, |next| u32::from(prices_of(next.band, context_at(sizes, next)).end));
                let sum = lambda * (bits + end) as f32 - gain;
                if sum < best_sum {
                    (best, best_sum) = ((i + 1, gain, bits + end), sum);
                }
            }
        }
    }
    for (eight, _) in room.some[..count / 8].iter().enumerate().filter(|(_, &some)| some != 0) {
        sizes[8 * eight..8 * eight + 8].fill(0);
    }
    let (end, gain, bits) = best;
    levels.truncate(begin + end);
    Outcome { end, bits, error: ((energy - gain) / squares).max(0.0), energy: energy_of_samples }
}

/// What zeros at positions `from` to `to` of a scan cost if no level is near
/// them, without saying before the first one that there are more.
#[inline]
fn zeros(scan: &Scan, prices: &[Tokens; 36], from: usize, to: usize) -> u32 {
    // From here on all positions are in the last band.
    const LAST: usize = 21;
    let price = |band: u8| u32::from(prices[(usize::from(band) * 6).min(35)].token[0]);
    let early: u32 = scan.steps[from.min(LAST)..to.min(LAST)].iter().map(|step| price(step.band)).sum();
    early + to.saturating_sub(from.max(LAST)) as u32 * price(5)
}

/// Puts what the decoder makes of these levels where it transforms them back.
/// The result is what its `reconstruct` wants to know of their places.
pub(super) fn restore(levels: &[i16], kind: Kind, residual: &mut Residual) -> usize {
    let mut seen = 0;
    let mut quantizer = kind.steps[0];
    for (step, &level) in scan(kind.tx_size, kind.tx_type).steps.iter().zip(levels) {
        if level != 0 {
            let size = dequantised(i32::from(level).abs(), quantizer, kind.tx_size);
            let place = usize::from(step.place);
            residual.coefs[place & 1023] = if level < 0 { -size } else { size } as i16;
            seen |= place;
        }
        quantizer = kind.steps[1];
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vp9::probs::ProbContext;

    fn kind(tx_size: u8, steps: [i32; 2]) -> Kind {
        Kind { tx_size, tx_type: 0, chroma: false, inter: true, context: 0, steps }
    }

    #[test]
    fn plain_rounding_keeps_what_is_large_enough() {
        let mut coefs = Coefs::default();
        let at = |i: usize| usize::from(scan(1, 0).steps[i].place);
        coefs.0[at(0)] = 100.0;
        coefs.0[at(3)] = -47.0;
        coefs.0[at(9)] = 13.0;
        let mut levels = vec![7];
        let effort = Effort { lambda: 0.0, weigh: false };
        let prices = Prices::new(&ProbContext::default(), false);
        let outcome = choose(&coefs, kind(1, [10, 20]), effort, &prices, &mut Room::default(), &mut levels);
        assert_eq!(levels, [7, 10, 0, 0, -2]);
        assert_eq!(outcome.end, 4);
        assert_eq!(outcome.error, (49.0 + 169.0) / 64.0);
        assert_eq!(outcome.energy, (10_000.0 + 2209.0 + 169.0) / 64.0);
        let mut residual = Residual::default();
        assert_eq!(restore(&levels[1..], kind(1, [10, 20]), &mut residual), at(3));
        assert_eq!((residual.coefs[0], residual.coefs[at(3)]), (100, -40));
        assert_eq!(residual.coefs.iter().filter(|&&c| c != 0).count(), 2);
    }

    /// What these levels cost, position by position, as 9.3.2 has the contexts.
    fn plain_count(levels: &[i16], kind: Kind, prices: &Prices) -> u32 {
        let scan = scan(kind.tx_size, kind.tx_type);
        let costs = |band: u8, around: usize| {
            &prices.coefs[coef_context(kind.tx_size.into(), kind.chroma.into(), kind.inter.into(), band.into(), around)]
        };
        let mut sizes = [0u8; 1024];
        let (mut bits, mut after_zero) = (0, false);
        for (i, step) in scan.steps.iter().enumerate() {
            let [a, b] = step.around.map(|place| usize::from(sizes[usize::from(place)]));
            let costs = costs(step.band, if i == 0 { kind.context } else { (1 + a + b) >> 1 });
            let Some(level) = levels.get(i).map(|level| u32::from(level.unsigned_abs())) else {
                return bits + u32::from(costs.end);
            };
            bits += if after_zero { 0 } else { u32::from(costs.more) } + u32::from(costs.token[token(level)]);
            bits += if level > 0 { rest_of(level) } else { 0 };
            sizes[usize::from(step.place)] = size_class(level);
            after_zero = level == 0;
        }
        bits
    }

    /// Runs of zeros are skipped when levels are chosen. What it says they cost
    /// has to be right all the same, block after block in the same room.
    #[test]
    fn bits_are_those_of_a_plain_count() {
        let prices = Prices::new(&ProbContext::default(), false);
        let mut room = Room::default();
        let mut state = 77u32;
        let mut below = |end: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % end
        };
        let mut seen = [0; 2];
        for round in 0..600 {
            let tx_size = (round % 4) as u8;
            let tx_type = if tx_size == 3 { 0 } else { below(4) as u8 };
            let mut coefs = Coefs::default();
            let count = 16u32 << (2 * tx_size);
            // From a single one to all of them.
            let part = 1 + below(count);
            for _ in 0..1 + below(1 + count / part) {
                let most = if below(9) == 0 { 40_000 } else { 400 };
                coefs.0[below(count) as usize] = below(most) as f32 - 200.0;
            }
            let kind = Kind { tx_type, chroma: below(2) == 1, context: below(3) as usize, ..kind(tx_size, [70, 80]) };
            let effort = Effort { lambda: 0.03, weigh: below(3) > 0 };
            let mut levels = Vec::new();
            let outcome = choose(&coefs, kind, effort, &prices, &mut room, &mut levels);
            assert_eq!(outcome.end, levels.len());
            assert_eq!(outcome.bits, plain_count(&levels, kind, &prices), "{round}: {levels:?}");
            seen[usize::from(levels.contains(&0))] += 1;
        }
        assert!(seen[0] > 50 && seen[1] > 200, "{seen:?}");
    }

    /// The dearer bits are, the fewer are spent; and nothing beats the choice
    /// that was made by leaving out its end.
    #[test]
    fn levels_get_smaller_as_bits_get_dearer() {
        let prices = Prices::new(&ProbContext::default(), false);
        let mut coefs = Coefs::default();
        let mut state = 3u32;
        for (i, coef) in coefs.0.iter_mut().enumerate().take(256) {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *coef = ((state >> 20) as f32 - 2048.0) / (4.0 + (i % 16) as f32);
        }
        let mut before = u32::MAX;
        for lambda in [0.0, 0.05, 0.2, 1.0, 10.0] {
            let mut levels = Vec::new();
            let effort = Effort { lambda, weigh: true };
            let outcome = choose(&coefs, kind(2, [60, 70]), effort, &prices, &mut Room::default(), &mut levels);
            assert_eq!(levels.len(), outcome.end);
            assert!(outcome.bits <= before, "{lambda}: {} bits after {before}", outcome.bits);
            before = outcome.bits;
        }
        assert_eq!(before, u32::from(prices.coefs[coef_context(2, 0, 1, 0, 0)].end));
    }
}
