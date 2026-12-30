//! Exponents, clauses 7.2.7 to 7.2.10: how many leading zeros each coefficient
//! has, and in how much detail to send them. Fine steps and new ones for each
//! block take many bits; coarse and old ones make the exponents smaller than
//! they need be, and each step too small wastes a bit in the mantissa.

use std::ops::Range;

use super::transform::Spectrum;
use super::BLOCKS;
use crate::avx2::{self, Kernel};
use crate::codec::ac3::exponents::{channel_groups, coupling_groups, Strategy};
use crate::codec::ac3::header::BLOCK;

/// An exponent for each coefficient.
pub(super) type Exponents = [u8; BLOCK];

/// The most leading zeros there are.
pub(super) const MOST: u8 = 24;
/// The first exponent of a channel has four bits.
const MOST_FIRST: u8 = 15;

/// Blocks that share exponents.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Run {
    pub blocks: Range<usize>,
    /// How many exponents share a step: 1, 2 and 3 for 1, 2 and 4.
    pub strategy: Strategy,
}

/// Which of a block's coefficients a channel sends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    /// From the first up to this one.
    Full(usize),
    /// The low frequency channel: seven, and one way to send them.
    Low,
    /// The coupling channel's.
    Coupling(usize, usize),
}

impl Kind {
    pub(super) fn bins(self) -> Range<usize> {
        match self {
            Kind::Full(end) => 0..end,
            Kind::Low => 0..7,
            Kind::Coupling(start, end) => start..end,
        }
    }

    fn groups(self, strategy: Strategy) -> usize {
        match self {
            Kind::Full(end) => channel_groups(strategy, end),
            Kind::Low => 2,
            Kind::Coupling(start, end) => coupling_groups(strategy, end - start),
        }
    }

    /// Bits that new exponents take, with everything that comes with them.
    pub(super) fn bits(self, strategy: Strategy) -> usize {
        // The first exponent, the bandwidth and the gain range.
        let extra = if let Kind::Full(_) = self { 4 + 6 + 2 } else { 4 };
        7 * self.groups(strategy) + extra
    }
}

/// The exponents of a block as they are.
pub(super) fn extract(spectrum: &Spectrum, out: &mut Exponents) {
    avx2::run(Extract { spectrum, out });
}

struct Extract<'a> {
    spectrum: &'a Spectrum,
    out: &'a mut Exponents,
}

impl Kernel for Extract<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (out, x) in self.out.iter_mut().zip(self.spectrum) {
            // A number from 0.5 to 1 has 126 in its exponent field.
            let field = (x.to_bits() >> 23 & 0xff) as i32;
            *out = (126 - field).clamp(0, i32::from(MOST)) as u8;
        }
    }
}

/// The exponents of a part that are sent in steps, moved to the front, and
/// what stands alone before them. Loops over whole arrays, whose length the
/// compiler knows, are far faster than those over the bins in use.
#[derive(Clone, Copy)]
struct Moved {
    alone: Option<u8>,
    rest: Exponents,
    /// How many pieces of [`PIECE`] of the rest are in use.
    pieces: usize,
}

/// Exponents worked on at once.
const PIECE: usize = 32;

/// The first bin of a part that is sent as a step.
fn first_step(kind: Kind) -> usize {
    kind.bins().start + usize::from(!matches!(kind, Kind::Coupling(..)))
}

impl Moved {
    /// `filler` goes where nothing is sent.
    fn new(exponents: &Exponents, kind: Kind, filler: u8) -> Moved {
        let sent = first_step(kind)..kind.bins().end;
        let pieces = sent.len().div_ceil(PIECE);
        let mut rest = [filler; BLOCK];
        rest[..sent.len()].copy_from_slice(&exponents[sent.clone()]);
        // The first exponent of a channel stands alone.
        let alone = (sent.start > kind.bins().start).then(|| exponents[kind.bins().start]);
        Moved { alone, rest, pieces }
    }

    /// The smaller ones of both.
    #[inline(always)]
    fn least(&mut self, other: &Moved) {
        let pieces = self.rest.as_chunks_mut::<PIECE>().0.iter_mut().zip(other.rest.as_chunks::<PIECE>().0);
        for (least, other) in pieces.take(self.pieces) {
            for (least, other) in least.iter_mut().zip(other) {
                *least = (*least).min(*other);
            }
        }
        self.alone = self.alone.min(other.alone);
    }

    /// By how much `sent` is below these in all.
    #[inline(always)]
    fn excess(&self, sent: &Moved) -> u32 {
        let mut sum = 0u16;
        let pieces = self.rest.as_chunks::<PIECE>().0.iter().zip(sent.rest.as_chunks::<PIECE>().0);
        for (useful, sent) in pieces.take(self.pieces) {
            for (useful, sent) in useful.iter().zip(sent) {
                sum += u16::from(useful.saturating_sub(*sent));
            }
        }
        u32::from(sum) + u32::from(self.alone.unwrap_or(0).saturating_sub(sent.alone.unwrap_or(0)))
    }

    /// What the decoder gets if these must not be exceeded and `N` exponents
    /// share a step: the largest ones whose steps are no more than two apart.
    #[inline(always)]
    fn decoded<const N: usize>(&self) -> Moved {
        // Beyond both ends there is nothing to limit them.
        let mut steps = [64u8; BLOCK + 2 * MARGIN];
        let first = MARGIN + usize::from(self.alone.is_some());
        let count = self.pieces * PIECE / N;
        for (out, values) in steps[first..].iter_mut().zip(self.rest.as_chunks::<N>().0).take(count) {
            *out = values.iter().fold(MOST, |least, &value| least.min(value));
        }
        if let Some(alone) = self.alone {
            steps[MARGIN] = alone.min(MOST_FIRST);
        }
        // After four rounds each of them has seen all others up to 15 places
        // away, more than from the smallest to the largest there is.
        let count = (first - MARGIN + count).next_multiple_of(PIECE).min(BLOCK);
        let mut other = [64u8; BLOCK + 2 * MARGIN];
        spread::<1>(&steps, &mut other, count);
        spread::<2>(&other, &mut steps, count);
        spread::<4>(&steps, &mut other, count);
        spread::<8>(&other, &mut steps, count);
        let mut rest = [0; BLOCK];
        for (i, out) in rest.as_chunks_mut::<32>().0.iter_mut().enumerate().take(self.pieces) {
            if let Some(steps) = steps[first + 32 / N * i..].first_chunk::<32>() {
                *out = std::array::from_fn(|k| steps[k / N]);
            }
        }
        Moved { alone: self.alone.map(|_| steps[MARGIN]), rest, pieces: self.pieces }
    }
}

/// Lowers steps so that they are no more than two apart for each place between
/// them and those `REACH` places away.
#[inline(always)]
fn spread<const REACH: usize>(from: &[u8; BLOCK + 2 * MARGIN], to: &mut [u8; BLOCK + 2 * MARGIN], count: usize) {
    let more = 2 * REACH as u8;
    let sides = from[MARGIN - REACH..].as_chunks::<PIECE>().0.iter().zip(from[MARGIN + REACH..].as_chunks::<PIECE>().0);
    let pieces = to[MARGIN..].as_chunks_mut::<PIECE>().0.iter_mut().zip(from[MARGIN..].as_chunks::<PIECE>().0);
    for ((out, own), (left, right)) in pieces.zip(sides).take(count / PIECE) {
        *out = std::array::from_fn(|i| own[i].min(left[i] + more).min(right[i] + more));
    }
}

/// Values to spare on both sides of the steps.
const MARGIN: usize = 32;

/// What the decoder gets if a channel sends `limit`, the smallest exponents of
/// the blocks of a run, with a strategy. Exponents only ever become smaller.
struct Decoded<'a> {
    limit: &'a Exponents,
    kind: Kind,
    strategy: Strategy,
    out: &'a mut Exponents,
}

impl Kernel for Decoded<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Decoded { limit, kind, strategy, out } = self;
        let limit = Moved::new(limit, kind, MOST);
        let decoded = match strategy {
            1 => limit.decoded::<1>(),
            2 => limit.decoded::<2>(),
            _ => limit.decoded::<4>(),
        };
        let sent = first_step(kind)..kind.bins().end;
        if let Some(alone) = decoded.alone {
            out[kind.bins().start] = alone;
        }
        out[sent.clone()].copy_from_slice(&decoded.rest[..sent.len()]);
    }
}

/// Finds the runs that take the fewest bits.
///
/// `limit` has the exponents of each block, which must not be exceeded, and
/// `useful` the same without what lies below the noise anyway: a mantissa
/// takes as many bits more as an exponent is below that. In a `tight` frame even
/// one coarse set for all blocks may be the best there is.
pub(super) fn plan(limit: &[Exponents; BLOCKS], useful: &[Exponents; BLOCKS], kind: Kind, tight: bool, runs: &mut Vec<Run>) {
    let limit = &limit.each_ref().map(|limit| Moved::new(limit, kind, MOST));
    let useful = &useful.each_ref().map(|useful| Moved::new(useful, kind, 0));
    let breaks = avx2::run(Breaks { useful });
    // The fewest bits up to each block, and the last run on the way.
    let mut best = [(u32::MAX, 0, 1); BLOCKS + 1];
    best[0].0 = 0;
    let mut sent = limit[0];
    for first in (0..BLOCKS).filter(|&first| breaks[first]) {
        let mut least = limit[first];
        for last in first..BLOCKS {
            avx2::run(Least { least: &mut least, other: &limit[last] });
            if !breaks[last + 1] {
                continue;
            }
            // Fine steps are too dear for few blocks, and coarse ones a waste
            // for many.
            let strategies: &[Strategy] = match last - first {
                _ if kind == Kind::Low => &[1],
                5 if tight => &[1, 2, 3],
                0 => &[3],
                1 => &[2],
                2 => &[1, 2],
                _ => &[1],
            };
            for &strategy in strategies {
                let limit = &least;
                match strategy {
                    1 => avx2::run(Shared::<1> { limit, out: &mut sent }),
                    2 => avx2::run(Shared::<2> { limit, out: &mut sent }),
                    _ => avx2::run(Shared::<4> { limit, out: &mut sent }),
                }
                let wasted: u32 = useful[first..=last].iter().map(|useful| avx2::run(Wasted { useful, sent: &sent })).sum();
                let all = best[first].0 + kind.bits(strategy) as u32 + wasted;
                if all < best[last + 1].0 {
                    best[last + 1] = (all, first, strategy);
                }
            }
        }
    }
    runs.clear();
    let mut end = BLOCKS;
    while end > 0 {
        let (_, first, strategy) = best[end];
        runs.push(Run { blocks: first..end, strategy });
        end = first;
    }
    runs.reverse();
}

/// How many blocks may get new exponents, apart from the first.
const MOST_BREAKS: usize = 3;

/// Finds the blocks at which new exponents are most likely to pay: those that
/// differ most from the one before.
struct Breaks<'a> {
    useful: &'a [Moved; BLOCKS],
}

impl Kernel for Breaks<'_> {
    type Output = [bool; BLOCKS + 1];

    #[inline(always)]
    fn run(self) -> [bool; BLOCKS + 1] {
        let mut changes = [0; BLOCKS + 1];
        for (n, change) in changes.iter_mut().enumerate().take(BLOCKS).skip(1) {
            let (before, after) = (&self.useful[n - 1], &self.useful[n]);
            *change = before.excess(after) + after.excess(before);
        }
        let mut sorted = changes;
        sorted.sort_unstable();
        let least = sorted[BLOCKS + 1 - MOST_BREAKS];
        std::array::from_fn(|n| n == 0 || n == BLOCKS || changes[n] >= least)
    }
}

/// The smallest exponents of a run with one more block.
struct Least<'a> {
    least: &'a mut Moved,
    other: &'a Moved,
}

impl Kernel for Least<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        self.least.least(self.other);
    }
}

/// What the decoder gets where `N` exponents share a step.
struct Shared<'a, const N: usize> {
    limit: &'a Moved,
    out: &'a mut Moved,
}

impl<const N: usize> Kernel for Shared<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        *self.out = self.limit.decoded::<N>();
    }
}

/// The bits that the mantissas of a block waste.
struct Wasted<'a> {
    useful: &'a Moved,
    sent: &'a Moved,
}

impl Kernel for Wasted<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        self.useful.excess(self.sent)
    }
}

/// Works out what the decoder gets for a run whose smallest exponents are
/// `limit`, and the code words that say it.
pub(super) fn encode(limit: &Exponents, kind: Kind, strategy: Strategy, out: &mut Exponents, words: &mut Words) {
    avx2::run(Decoded { limit, kind, strategy, out });
    let spread = 1usize << (strategy - 1);
    let bins = kind.bins();
    words.groups.clear();
    // The coupling channel's first exponent only says where the steps start
    // from, in steps of two.
    let (mut last, mut next) = match kind {
        Kind::Coupling(start, _) => {
            words.first = (out[start] / 2).min(MOST_FIRST);
            (2 * words.first, start)
        }
        _ => {
            words.first = out[bins.start];
            (words.first, bins.start + 1)
        }
    };
    for _ in 0..kind.groups(strategy) {
        let mut word = 0;
        for _ in 0..3 {
            // The last word may stand for more than there are.
            let step = if next < bins.end { out[next] } else { last };
            word = 5 * word + step + 2 - last;
            last = step;
            next += spread;
        }
        words.groups.push(word);
    }
}

/// Exponents as they are sent.
#[derive(Default, Clone)]
pub(super) struct Words {
    pub first: u8,
    pub groups: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::ac3::bits::BitReader;
    use crate::codec::ac3::exponents::{read, SLACK};
    use crate::codec::sound_coding::bits::BitWriter;

    fn exponents(seed: u32, rough: u32) -> Exponents {
        let mut state = seed;
        let mut level = 6i32;
        std::array::from_fn(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            level = (level + (state >> 16) as i32 % (2 * rough as i32 + 1) - rough as i32).clamp(0, 24);
            level as u8
        })
    }

    /// The decoder reads what `encode` says it does, and it is never too large.
    #[test]
    fn what_is_sent_can_be_read_and_is_small_enough() {
        let kinds = [Kind::Full(73), Kind::Full(76), Kind::Full(253), Kind::Low, Kind::Coupling(37, 73), Kind::Coupling(109, 217)];
        for seed in 0..200 {
            let limit = exponents(seed, 1 + seed % 9);
            for kind in kinds {
                for strategy in if kind == Kind::Low { 1..=1 } else { 1..=3 } {
                    let (mut out, mut words) = ([0; BLOCK], Words::default());
                    encode(&limit, kind, strategy, &mut out, &mut words);
                    let bins = kind.bins();
                    assert!(out[bins.clone()].iter().zip(&limit[bins.clone()]).all(|(a, b)| a <= b));
                    let mut w = BitWriter::new();
                    words.groups.iter().for_each(|&word| w.put(word.into(), 7));
                    let bytes = w.finish();
                    let mut back = [0u8; BLOCK + SLACK];
                    let groups = words.groups.len();
                    let first = u32::from(words.first);
                    if let Kind::Coupling(start, _) = kind {
                        read(&mut BitReader::new(&bytes), strategy, groups, 2 * first, &mut back[start..]).unwrap();
                    } else {
                        back[0] = words.first;
                        read(&mut BitReader::new(&bytes), strategy, groups, first, &mut back[1..]).unwrap();
                    }
                    assert_eq!(out[bins.clone()], back[bins.clone()], "{kind:?} {strategy} {seed}");
                }
            }
        }
    }

    #[test]
    fn exponents_are_leading_zeros() {
        let mut spectrum = [0.0; BLOCK];
        for (i, x) in [0.99, 0.5, -0.4999, 0.25, 1e-9, -1.5, f32::MIN_POSITIVE / 4.0].into_iter().enumerate() {
            spectrum[i] = x;
        }
        let mut out = [9; BLOCK];
        extract(&spectrum, &mut out);
        assert_eq!(out[..8], [0, 0, 1, 1, 24, 0, 24, 24]);
    }

    /// Blocks that are alike share fine exponents, and one that is not gets
    /// its own.
    #[test]
    fn runs_follow_the_sound() {
        let (loud, soft) = (exponents(1, 1), exponents(1, 1).map(|e| (e + 9).min(24)));
        let mut runs = Vec::new();
        plan(&[loud; 6], &[loud; 6], Kind::Full(253), false, &mut runs);
        assert_eq!(runs, [Run { blocks: 0..6, strategy: 1 }]);
        let blocks = [soft, soft, soft, loud, loud, loud];
        plan(&blocks, &blocks, Kind::Full(253), false, &mut runs);
        assert_eq!(runs.iter().map(|run| run.blocks.clone()).collect::<Vec<_>>(), [0..3, 3..6]);
        // What can't be heard is not worth new ones.
        plan(&blocks, &[loud; 6], Kind::Full(253), false, &mut runs);
        assert_eq!(runs.len(), 1);
        plan(&blocks, &blocks, Kind::Low, false, &mut runs);
        assert!(runs.iter().all(|run| run.strategy == 1));
    }
}
