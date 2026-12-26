//! Choosing the scale factors of a channel: which bands are sent, how finely,
//! and what that costs, by a rate-distortion search.

use super::math::{exp2, log2};
use super::quantise::{distortion, fewest_bits, quantise, smallest_scale};
use crate::codec::aac::decoder::huffman_tables::SCALE_FACTOR;

/// Most bands of a channel: 8 window groups of 15.
pub(crate) const MAX_BANDS: usize = 120;

/// What a channel's band is sent as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Kind {
    /// Nothing: the decoder gets zeros.
    #[default]
    Zero,
    /// Quantised values.
    Values,
    /// Only its energy: the decoder makes up noise.
    Noise,
    /// Only how it follows from the left channel.
    Intensity,
}

/// The result of trying one scale factor on one band.
#[derive(Clone, Copy, Default)]
struct Trial {
    /// The scale factor plus one; 0 for an empty slot.
    scale: u16,
    bits: u16,
    /// Audibility of the error it leaves.
    heard: f32,
}

const TRIALS: usize = 32;
/// Added before cutting off a fraction. Less than a half: a value rounded
/// down also takes fewer bits.
const ROUNDING: f32 = 0.36;
/// Scale factors tried below and above the one at which the noise is about
/// what it is worth to have.
const BELOW: i32 = 2;
const ABOVE: i32 = 5;
/// Rough bits a band adds to the section data.
const SECTION_BITS: f32 = 2.0;
/// Bits a band has to be able to save to be worth looking at.
const LEAST_BITS: f32 = 3.0;
/// Rough bits of the energy of a band sent as noise.
pub(crate) const NOISE_BITS: f32 = 5.0;
/// How much more it counts to drop a band that the last frame sent, and how
/// much less not to send one that it did not send.
const STAY: f32 = 2.0;
/// Marks a state no path leads to.
pub(crate) const FAR: f32 = 1e30;
/// Scale factors a search state can be, rounded up to whole groups of four
/// beyond the last.
const STATES: usize = 264;

/// One channel's spectrum with everything the search needs to know, band by
/// band. Bands are slices of the spectrum; for short windows it is sorted so
/// that a band holds its lines of every window in the group.
pub(crate) struct Channel {
    pub values: Vec<f32>,
    magnitudes: Vec<f32>,
    /// `|x|^(3/4)`, the scale on which the quantiser is uniform.
    roots: Vec<f32>,
    pub energy: [f32; MAX_BANDS],
    /// Audibility of the band's noise per unit of energy: the sum over its
    /// partitions of noise over threshold.
    pub audibility: [f32; MAX_BANDS],
    /// Partitions the band spans.
    pub partitions: [f32; MAX_BANDS],
    /// How audible it is to send the band as noise, or [`FAR`].
    pub as_noise: [f32; MAX_BANDS],
    /// The energy the decoder's noise then has, as it is sent.
    pub noise_level: [i16; MAX_BANDS],
    /// Sum of `|x|^(1/2)`, to which the quantising noise is proportional.
    spread: [f32; MAX_BANDS],
    lowest: [u8; MAX_BANDS],
    /// Highest scale factor at which something is left of the band.
    highest: [u8; MAX_BANDS],
    trials: Vec<[Trial; TRIALS]>,
}

/// Scale factors and kinds of all bands of a channel.
#[derive(Clone)]
pub(crate) struct Choice {
    pub kinds: [Kind; MAX_BANDS],
    pub scales: [i16; MAX_BANDS],
}

impl Choice {
    pub(crate) fn new() -> Choice {
        Choice {
            kinds: [Kind::Zero; MAX_BANDS],
            scales: [0; MAX_BANDS],
        }
    }
}

/// Which bands of a channel the last frame sent. A band that comes and goes
/// from frame to frame is heard as chirping ("birdies"), more than one that is
/// always there or never.
#[derive(Clone)]
pub(crate) struct Habit {
    /// What it counts for, band by band, not to send it.
    weights: [f32; MAX_BANDS],
}

impl Habit {
    pub(crate) fn new() -> Habit {
        Habit { weights: [1.0; MAX_BANDS] }
    }

    /// Note which bands of a long window were sent. Short windows have other
    /// bands, so after them, and in them, nothing is known.
    pub(crate) fn note(&mut self, long: bool, sent: impl Iterator<Item = bool>) {
        self.weights.fill(1.0);
        if long {
            for (weight, sent) in self.weights.iter_mut().zip(sent) {
                *weight = if sent { STAY } else { 1.0 / STAY };
            }
        }
    }
}

/// Buffers of the search.
pub(crate) struct Scratch {
    q: Vec<i32>,
    /// The lowest total that leads to each state, after each band.
    totals: Vec<[f32; STATES]>,
    /// Whether the band was sent on the way there.
    sent: Vec<[bool; STATES]>,
    /// The states in use after each band: whole groups of four.
    reached: [(usize, usize); MAX_BANDS + 1],
}

impl Scratch {
    pub(crate) fn new() -> Scratch {
        Scratch {
            q: vec![0; 1024],
            totals: vec![[FAR; STATES]; MAX_BANDS + 1],
            sent: vec![[false; STATES]; MAX_BANDS + 1],
            reached: [(0, 0); MAX_BANDS + 1],
        }
    }
}

/// How audible noise is in a band of `partitions`, if it comes to `noise` in
/// units of the threshold, summed over them. It grows a little faster than
/// the noise, so that noise spreads out rather than piling up somewhere.
#[inline]
pub(crate) fn audible(noise: f32, partitions: f32) -> f32 {
    noise * (noise / partitions).sqrt().sqrt()
}

/// The noise in units of the threshold, summed over the partitions, at which
/// a bit more or less for `lines` lines does not pay at `price` per bit: a
/// bit per line takes 6 dB off the noise.
#[inline]
pub(crate) fn worthwhile(price: f32, lines: f32, partitions: f32) -> f32 {
    partitions * exp2(0.8 * log2(price * lines / (1.386 * 1.25 * partitions)))
}

/// Information in values against noise: `log2(1 + x^2 scale) / 2` summed.
#[inline]
pub(crate) fn information(values: &[f32], scale: f32) -> f32 {
    let mut sums = [0.0f32; 4];
    let (whole, rest) = values.as_chunks::<8>();
    for x in whole {
        for i in 0..4 {
            sums[i] += log2((1.0 + x[i] * x[i] * scale) * (1.0 + x[i + 4] * x[i + 4] * scale));
        }
    }
    let rest: f32 = rest.as_chunks::<2>().0.iter().map(|x| log2((1.0 + x[0] * x[0] * scale) * (1.0 + x[1] * x[1] * scale))).sum();
    0.5 * (sums[0] + sums[1] + sums[2] + sums[3] + rest)
}

/// The lowest cost of getting from any state in use to `state`.
#[inline]
fn cheapest(total: &[f32; STATES], active: (usize, usize), state: usize, change: &[f32; 128]) -> f32 {
    // Whole groups of four that are at most 60 away.
    let low = active.0.max(state.saturating_sub(60).next_multiple_of(4));
    let high = active.1.min((state + 61) & !3);
    if low >= high {
        return FAR;
    }
    let mut least = [FAR; 4];
    let steps = &change[low + 60 - state..];
    for (t, c) in total[low..high].as_chunks::<4>().0.iter().zip(steps.as_chunks::<4>().0) {
        for i in 0..4 {
            let cost = t[i] + c[i];
            least[i] = if cost < least[i] { cost } else { least[i] };
        }
    }
    least.iter().copied().fold(FAR, f32::min)
}

impl Channel {
    pub(crate) fn new() -> Channel {
        Channel {
            values: vec![0.0; 1024],
            magnitudes: vec![0.0; 1024],
            roots: vec![0.0; 1024],
            energy: [0.0; MAX_BANDS],
            audibility: [0.0; MAX_BANDS],
            partitions: [1.0; MAX_BANDS],
            as_noise: [FAR; MAX_BANDS],
            noise_level: [0; MAX_BANDS],
            spread: [0.0; MAX_BANDS],
            lowest: [0; MAX_BANDS],
            highest: [0; MAX_BANDS],
            trials: vec![[Trial::default(); TRIALS]; MAX_BANDS],
        }
    }

    /// Work out what the search needs from `values`, after they changed.
    pub(crate) fn prepare(&mut self, offsets: &[u16]) {
        let lines = usize::from(offsets[offsets.len() - 1]);
        let mut halves = [0.0f32; 1024];
        let sources = self.values[..lines].iter().zip(&mut self.magnitudes[..lines]);
        for ((x, m), (r, h)) in sources.zip(self.roots[..lines].iter_mut().zip(&mut halves)) {
            *m = x.abs();
            *h = m.sqrt();
            *r = *h * h.sqrt();
        }
        for (band, edge) in offsets.windows(2).enumerate() {
            let lines = usize::from(edge[0])..usize::from(edge[1]);
            let (mut energy, mut spread, mut peak) = ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            let values = self.values[lines.clone()].as_chunks::<4>().0;
            let rest = halves[lines.clone()].as_chunks::<4>().0.iter().zip(self.roots[lines].as_chunks::<4>().0);
            for (x, (h, r)) in values.iter().zip(rest) {
                for i in 0..4 {
                    energy[i] += x[i] * x[i];
                    spread[i] += h[i];
                    peak[i] = if r[i] > peak[i] { r[i] } else { peak[i] };
                }
            }
            self.energy[band] = energy.iter().sum();
            self.spread[band] = spread.iter().sum();
            let peak = peak.iter().copied().fold(0.0, f32::max);
            self.lowest[band] = smallest_scale(peak).min(255) as u8;
            // Above this the largest value rounds to zero.
            let top = 100.0 + 16.0 / 3.0 * log2((peak / (1.0 - ROUNDING)).max(1e-9));
            self.highest[band] = top.clamp(f32::from(self.lowest[band]), 255.0) as u8;
            self.trials[band] = [Trial::default(); TRIALS];
        }
    }

    /// Roughly the bits the values take at `price`: their information
    /// against the noise that is worthwhile then (perceptual entropy).
    pub(crate) fn entropy(&self, offsets: &[u16], price: f32) -> f32 {
        let mut bits = 0.0;
        for (band, edge) in offsets.windows(2).enumerate() {
            let values = &self.values[usize::from(edge[0])..usize::from(edge[1])];
            let count = values.len() as f32;
            let scale = self.audibility[band] * count / worthwhile(price, count, self.partitions[band]);
            bits += information(values, scale);
        }
        bits
    }

    /// Quantise one band at one scale factor, or remember having done so.
    #[inline]
    fn trial(&mut self, band: usize, lines: std::ops::Range<usize>, scale: i32, q: &mut [i32]) -> Trial {
        let slot = self.trials[band][scale as usize % TRIALS];
        if i32::from(slot.scale) == scale + 1 {
            return slot;
        }
        let q = &mut q[..lines.len()];
        let all = quantise(&self.roots[lines.clone()], scale, ROUNDING, q);
        let (bits, noise) = if all == 0 {
            (0, self.energy[band])
        } else {
            (fewest_bits(q, all), distortion(&self.magnitudes[lines], q, scale))
        };
        let new = Trial {
            scale: scale as u16 + 1,
            bits: bits.min(u32::from(u16::MAX)) as u16,
            heard: audible(noise * self.audibility[band], self.partitions[band]),
        };
        self.trials[band][scale as usize % TRIALS] = new;
        new
    }

    /// What it costs at `price` per bit not to send a band's values, and what
    /// it is instead. At an infinite price it is nothing.
    fn unsent(&self, band: usize, price: f32, habit: &Habit) -> (f32, Kind) {
        let silent = habit.weights[band] * audible(self.energy[band] * self.audibility[band], self.partitions[band]);
        let noise = self.as_noise[band] + NOISE_BITS * price;
        if noise < silent {
            (noise, Kind::Noise)
        } else {
            (silent, Kind::Zero)
        }
    }

    /// The scale factors to try on a band: those around the one where the
    /// noise is what is worthwhile at `price`.
    fn candidates(&self, band: usize, lines: usize, price: f32) -> std::ops::Range<usize> {
        let noise = worthwhile(price, lines as f32, self.partitions[band]) / self.audibility[band];
        // A quantiser step adds a noise of about 0.148 of its size squared
        // per line, and the steps grow with the root of the value.
        let ideal = 100.0 + 8.0 / 3.0 * log2(noise / (0.148 * self.spread[band]));
        let (lowest, highest) = (i32::from(self.lowest[band]), i32::from(self.highest[band]));
        // At a low price a finer step may be worthwhile than the values fit;
        // the finest one that does must then do.
        let ideal = (ideal.clamp(0.0, 255.0) as i32).min(highest - 1).max(lowest);
        let (first, last) = ((ideal - BELOW).max(lowest), (ideal + ABOVE).min(highest));
        first as usize..last as usize + 1
    }

    /// The scale factors that keep the audible noise plus `price` for every
    /// bit lowest. A Viterbi search: the state is the last scale factor sent,
    /// since the next one is sent as the difference from it.
    pub(crate) fn choose(&mut self, offsets: &[u16], price: f32, habit: &Habit, scratch: &mut Scratch, choice: &mut Choice) {
        let bands = offsets.len() - 1;
        // Price of going from state p to s, at [p - s + 60].
        let mut change = [FAR; 128];
        for (difference, slot) in (-60i32..=60).rev().zip(&mut change) {
            *slot = price * f32::from(SCALE_FACTOR[(difference + 60) as usize].0);
        }
        scratch.reached[0] = (0, 0);
        // Total of the path that has sent nothing yet.
        let mut nothing = [0.0f32; MAX_BANDS + 1];
        for band in 0..bands {
            let lines = usize::from(offsets[band])..usize::from(offsets[band + 1]);
            let (unsent, _) = self.unsent(band, price, habit);
            let (before, after) = scratch.totals.split_at_mut(band + 1);
            let (total, next) = (&before[band], &mut after[0]);
            let active = scratch.reached[band];
            let sent = &mut scratch.sent[band + 1];
            let tried = if self.energy[band] > 0.0 && unsent > price * LEAST_BITS { self.candidates(band, lines.len(), price) } else { 0..0 };
            let reach = if tried.is_empty() {
                active
            } else if active.1 == 0 {
                (tried.start & !3, (tried.end + 3) & !3)
            } else {
                (active.0.min(tried.start & !3), active.1.max((tried.end + 3) & !3))
            };
            // Not sending the band leaves every state as it is.
            next[reach.0..reach.1].fill(FAR);
            sent[reach.0..reach.1].fill(false);
            for (n, t) in next[active.0..active.1].iter_mut().zip(&total[active.0..active.1]) {
                *n = t + unsent;
            }
            for s in tried {
                let trial = self.trial(band, lines.clone(), s as i32, &mut scratch.q);
                if trial.bits == 0 {
                    continue;
                }
                let own = trial.heard + price * (f32::from(trial.bits) + SECTION_BITS);
                // The first band sent sets the global gain: a difference of 0.
                let best = cheapest(total, active, s, &change).min(nothing[band] + price);
                if best + own < next[s] {
                    next[s] = best + own;
                    sent[s] = true;
                }
            }
            nothing[band + 1] = nothing[band] + unsent;
            scratch.reached[band + 1] = reach;
        }
        // Walk back from the best end.
        let mut state = None;
        let mut least = nothing[bands];
        let (low, high) = scratch.reached[bands];
        for (s, &total) in (low..high).zip(&scratch.totals[bands][low..high]) {
            if total < least {
                least = total;
                state = Some(s);
            }
        }
        for band in (0..bands).rev() {
            match state {
                Some(s) if scratch.sent[band + 1][s] => {
                    choice.kinds[band] = Kind::Values;
                    choice.scales[band] = s as i16;
                    let total = &scratch.totals[band];
                    let mut best = nothing[band] + price;
                    state = None;
                    let (low, high) = scratch.reached[band];
                    let (low, high) = (low.max(s.saturating_sub(60)), high.min(s + 61));
                    for p in low..high {
                        let cost = total[p] + change[p + 60 - s];
                        if cost < best {
                            best = cost;
                            state = Some(p);
                        }
                    }
                }
                _ => {
                    choice.kinds[band] = self.unsent(band, price, habit).1;
                    if choice.kinds[band] == Kind::Noise {
                        choice.scales[band] = self.noise_level[band];
                    }
                }
            }
        }
    }

    /// The signed quantised values of a band. Says whether any is not zero.
    pub(crate) fn quantise(&self, lines: std::ops::Range<usize>, scale: i32, out: &mut [i32]) -> bool {
        let all = quantise(&self.roots[lines.clone()], scale, ROUNDING, out);
        for (q, x) in out.iter_mut().zip(&self.values[lines]) {
            if *x < 0.0 {
                *q = -*q;
            }
        }
        all != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFFSETS: [u16; 5] = [0, 4, 8, 16, 32];

    /// Four bands whose levels are far apart.
    fn channel(seed: u32) -> Channel {
        let mut state = seed;
        let mut channel = Channel::new();
        for band in 0..4 {
            let level = [3e5, 2.0, 6e3, 400.0][(band + seed as usize) % 4];
            for line in usize::from(OFFSETS[band])..usize::from(OFFSETS[band + 1]) {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                channel.values[line] = level * (state as i32 as f32 / 2f32.powi(31));
            }
            channel.audibility[band] = 1.0 / (level * level * 0.001 + 3.0);
        }
        channel.prepare(&OFFSETS);
        channel
    }

    /// The cost the search minimises, for one scale factor or none per band.
    fn cost(channel: &mut Channel, scales: &[Option<usize>], price: f32) -> f32 {
        let mut total = 0.0;
        let mut last = None;
        for (band, scale) in scales.iter().enumerate() {
            let lines = usize::from(OFFSETS[band])..usize::from(OFFSETS[band + 1]);
            let Some(scale) = *scale else {
                total += channel.unsent(band, price, &Habit::new()).0;
                continue;
            };
            let trial = channel.trial(band, lines, scale as i32, &mut vec![0; 1024]);
            let difference = scale as i32 - last.unwrap_or(scale as i32);
            if trial.bits == 0 || difference.abs() > 60 {
                return FAR;
            }
            total += trial.heard + price * (f32::from(trial.bits) + SECTION_BITS + f32::from(SCALE_FACTOR[(difference + 60) as usize].0));
            last = Some(scale as i32);
        }
        total
    }

    #[test]
    fn finds_the_best_of_all_choices() {
        let mut scratch = Scratch::new();
        let mut choice = Choice::new();
        let mut sent = 0;
        for seed in 1..12 {
            for price in [1e-4f32, 0.01, 0.3, 5.0] {
                let mut channel = channel(seed);
                let options: Vec<Vec<Option<usize>>> = (0..4)
                    .map(|b| {
                        let lines = usize::from(OFFSETS[b + 1] - OFFSETS[b]);
                        let tried = if channel.unsent(b, price, &Habit::new()).0 > price * LEAST_BITS { channel.candidates(b, lines, price) } else { 0..0 };
                        std::iter::once(None).chain(tried.map(Some)).collect()
                    })
                    .collect();
                let mut least = FAR;
                for a in &options[0] {
                    for b in &options[1] {
                        for c in &options[2] {
                            for d in &options[3] {
                                least = least.min(cost(&mut channel, &[*a, *b, *c, *d], price));
                            }
                        }
                    }
                }
                channel.choose(&OFFSETS, price, &Habit::new(), &mut scratch, &mut choice);
                let found: Vec<Option<usize>> =
                    (0..4).map(|b| (choice.kinds[b] == Kind::Values).then_some(choice.scales[b] as usize)).collect();
                sent += found.iter().flatten().count();
                let got = cost(&mut channel, &found, price);
                assert!((got - least).abs() <= 1e-4 * least, "seed {seed} price {price}: {got} for {least}, {found:?}");
            }
        }
        assert!(sent > 60, "only {sent} bands were sent");
    }

    /// Bands so far apart that their scale factors would differ by more than
    /// the 60 steps a codeword holds.
    #[test]
    fn differences_stay_within_60_steps() {
        let mut channel = Channel::new();
        for line in 0..32 {
            let level = if line / 4 % 2 == 0 { 8e6 } else { 1.0 };
            channel.values[line] = if line % 3 == 0 { level } else { -0.7 * level };
        }
        let offsets: Vec<u16> = (0..=8).map(|b| 4 * b).collect();
        for band in 0..8 {
            channel.audibility[band] = 1e4 / channel.values[4 * band].powi(2);
        }
        channel.prepare(&offsets);
        let mut choice = Choice::new();
        channel.choose(&offsets, 1e-3, &Habit::new(), &mut Scratch::new(), &mut choice);
        let scales: Vec<i16> = (0..8).filter(|&b| choice.kinds[b] == Kind::Values).map(|b| choice.scales[b]).collect();
        assert!(scales.len() >= 4, "{scales:?}");
        assert!(scales.windows(2).all(|s| (s[1] - s[0]).abs() <= 60), "{scales:?}");
    }

    #[test]
    fn an_infinite_price_sends_nothing() {
        let mut channel = channel(3);
        let mut choice = Choice::new();
        channel.choose(&OFFSETS, f32::INFINITY, &Habit::new(), &mut Scratch::new(), &mut choice);
        assert!(choice.kinds[..4].iter().all(|&k| k == Kind::Zero));
    }
}
