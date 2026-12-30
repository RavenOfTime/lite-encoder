//! Writing packets.
//!
//! Nothing in a packet depends on another one. For each we find the filter that fits its
//! samples best, instead of letting it learn from packet to packet as Apple's encoder does.

use super::bits::BitWriter;
use super::golomb::{self, Mean};
use super::predictor;
use super::{element, elements, Setup, FRAME};
use crate::avx2::{self, Kernel};
use crate::Error;

/// Numbers of factors to choose from.
const ORDERS: [usize; 4] = [4, 8, 12, 16];
const MOST: usize = 16;

/// How much noise there is from the learning of the factors, found by trying.
const NOISE: f64 = 0.4;

/// The largest shift of the factors. Every step in which they learn is one of these parts,
/// so a larger one makes a filter that is calmer but slower.
const SHIFT: u32 = 13;

/// How the first channel of a pair is mixed: in quarters from the right channel to the left.
const MIX_SHIFT: u32 = 2;

/// Of the running mean, see [`Mean::new`].
const FACTOR: u32 = 4;

/// Like the samples with each distance between them, multiplied and summed up.
type Alike = [f64; MOST + 2];

/// Encodes the samples of a track, one packet at a time.
#[derive(Debug)]
pub struct AlacEncoder {
    setup: Setup,
    /// Bytes and samples of a channel so far.
    bytes: u64,
    samples: u64,
    window: Vec<f64>,
    channels: [Channel; 2],
}

/// Room for one channel of an element.
#[derive(Debug, Default)]
struct Channel {
    /// As they came.
    whole: Vec<i32>,
    /// Without the lowest bits, and mixed.
    samples: Vec<i32>,
    /// The difference of two channels, and later what the filter leaves.
    other: Vec<i32>,
    /// Samples by the window.
    faded: Vec<f64>,
}

/// The filter of a channel, as it starts.
#[derive(Debug, Clone, Copy)]
struct Filter {
    order: usize,
    shift: u32,
    factors: [i32; MOST],
}

impl AlacEncoder {
    /// `bits` is 16 or 24. The channels come in the order of a WAV file.
    pub fn new(channels: u16, sample_rate: u32, bits: u8) -> Result<Self, Error> {
        if !(1..=8).contains(&channels) {
            return Err(Error::Encode(format!("ALAC holds up to 8 channels, not {channels}")));
        }
        if !matches!(bits, 16 | 24) {
            return Err(Error::Encode(format!("ALAC is written with 16 or 24 bits, not {bits}")));
        }
        Ok(AlacEncoder {
            setup: Setup::new(channels as u8, sample_rate, bits),
            bytes: 0,
            samples: 0,
            window: Vec::new(),
            channels: Default::default(),
        })
    }

    /// The setup record. Its sizes are known at the end.
    pub fn setup(&self) -> Setup {
        let rate = u128::from(self.bytes) * 8 * u128::from(self.setup.sample_rate) / u128::from(self.samples.max(1));
        Setup { average_rate: u32::try_from(rate).unwrap_or(0), ..self.setup }
    }

    /// A packet with these interleaved samples, up to [`FRAME`] for each channel. All but the
    /// last have that many.
    pub fn encode(&mut self, samples: &[i32]) -> Result<Vec<u8>, Error> {
        let count = usize::from(self.setup.channels);
        let length = samples.len() / count;
        if length == 0 || length > FRAME || samples.len() != length * count {
            return Err(Error::Encode(format!("an ALAC packet can't have {} samples", samples.len())));
        }
        let mut packet = self.packet(samples, length, false);
        // Noise and the shortest packets can come out larger than they went in.
        if packet.len() * 8 > samples.len() * usize::from(self.setup.bits) {
            let plain = self.packet(samples, length, true);
            if plain.len() < packet.len() {
                packet = plain;
            }
        }
        self.setup.max_packet = self.setup.max_packet.max(packet.len() as u32);
        self.bytes += packet.len() as u64;
        self.samples += length as u64;
        Ok(packet)
    }

    fn packet(&mut self, samples: &[i32], length: usize, is_plain: bool) -> Vec<u8> {
        let count = usize::from(self.setup.channels);
        let mut out = BitWriter::with_capacity(samples.len() * usize::from(self.setup.bits) / 8 + 64);
        // Elements of a kind are numbered.
        let mut numbers = [0; 8];
        for &(tag, places) in elements(self.setup.channels) {
            for (channel, &place) in self.channels.iter_mut().zip(places) {
                channel.whole.clear();
                channel.whole.extend(samples.iter().skip(place.into()).step_by(count));
            }
            out.write(tag, 3);
            out.write(numbers[tag as usize], 4);
            numbers[tag as usize] += 1;
            self.element(&mut out, places.len(), length, is_plain);
        }
        out.write(element::END, 3);
        out.into_bytes()
    }

    /// Write one channel or two.
    fn element(&mut self, out: &mut BitWriter, count: usize, length: usize, is_plain: bool) {
        let depth = u32::from(self.setup.bits);
        // The lowest bits of 24 are noise in nearly every recording.
        let low_bits = depth - 16;
        let is_partial = length != FRAME;
        out.write(0, 12);
        out.write(is_partial.into(), 1);
        out.write(if is_plain { 0 } else { low_bits / 8 }, 2);
        out.write(is_plain.into(), 1);
        if is_partial {
            out.write(length as u32, 32);
        }
        if is_plain {
            for at in 0..length {
                for channel in &self.channels[..count] {
                    out.write_signed(channel.whole[at], depth);
                }
            }
            return;
        }
        for channel in &mut self.channels[..count] {
            channel.samples.clear();
            channel.samples.extend(channel.whole.iter().map(|&sample| sample >> low_bits));
        }
        if self.window.len() != length {
            // Rounded off at both ends.
            self.window = (0..length)
                .map(|at| {
                    let at = (2 * at + 1) as f64 / length as f64 - 1.0;
                    1.0 - at * at
                })
                .collect();
        }
        let (mix, alike) = if count == 2 { self.mix() } else { (0, [self.alike(0), [0.0; MOST + 2]]) };
        let filters = [0, 1].map(|at| Filter::find(&alike[at], length));
        out.write(MIX_SHIFT, 8);
        out.write(mix, 8);
        for filter in &filters[..count] {
            // Prediction without a pass of differences before it.
            out.write(0, 4);
            out.write(filter.shift, 4);
            out.write(FACTOR, 3);
            out.write(filter.order as u32, 5);
            for &factor in &filter.factors[..filter.order] {
                out.write_signed(factor, 16);
            }
        }
        if low_bits > 0 {
            for at in 0..length {
                for channel in &self.channels[..count] {
                    out.write(channel.whole[at] as u32, low_bits);
                }
            }
        }
        // The difference of two channels takes a bit more than each of them.
        let size = 16 + (count as u32 - 1);
        let mean = Mean::new(&self.setup, FACTOR);
        let [first, second] = &mut self.channels;
        let [mut one, mut other] = filters;
        if count == 2 {
            predictor::predict([first.predict(&mut one), second.predict(&mut other)], size);
        } else {
            predictor::predict([first.predict(&mut one)], size);
        }
        for channel in &self.channels[..count] {
            golomb::write(out, mean, size, &channel.other);
        }
    }

    fn alike(&mut self, at: usize) -> Alike {
        let Channel { samples, faded, .. } = &mut self.channels[at];
        alike(samples, &self.window, faded)
    }

    /// Mix a pair in the way that seems to leave the least, and say how alike the samples are.
    fn mix(&mut self) -> (u32, [Alike; 2]) {
        let (left, right) = (self.alike(0), self.alike(1));
        let [first, second] = &mut self.channels;
        second.other.clear();
        second.other.extend(first.samples.iter().zip(&second.samples).map(|(&left, &right)| left - right));
        let difference = alike(&second.other, &self.window, &mut second.faded);
        // With l = r + d, a mix r + a * d is as alike as r is, plus a times what r and d have in
        // common, plus a * a times what d is. What they have in common follows from l.
        let mixed = |mix: u32| {
            let part = f64::from(mix) / f64::from(1 << MIX_SHIFT);
            let mut mixed = [0.0; MOST + 2];
            for (at, mixed) in mixed.iter_mut().enumerate() {
                let common = left[at] - right[at] - difference[at];
                *mixed = right[at] + part * common + part * part * difference[at];
            }
            mixed
        };
        let rest = |alike: &Alike| solve(alike, MOST, first.samples.len()).1;
        let mut best = (0, [left, right]);
        let mut least = rest(&left) * rest(&right);
        let of_difference = rest(&difference);
        for mix in 1..=1 << MIX_SHIFT {
            let first = mixed(mix);
            let rest = rest(&first) * of_difference;
            if rest < least {
                least = rest;
                best = (mix, [first, difference]);
            }
        }
        if best.0 != 0 {
            for ((left, right), &difference) in first.samples.iter_mut().zip(&mut second.samples).zip(&second.other) {
                *left = *right + ((best.0 as i32 * difference) >> MIX_SHIFT);
                *right = difference;
            }
        }
        best
    }
}

impl Channel {
    /// Let what is left of the samples go to `other`.
    fn predict<'a>(&'a mut self, filter: &'a mut Filter) -> predictor::Channel<'a> {
        self.other.resize(self.samples.len(), 0);
        let factors = &mut filter.factors[..filter.order];
        predictor::Channel { samples: &self.samples, left: &mut self.other, factors, shift: filter.shift }
    }
}

impl Filter {
    /// The one that seems to leave the least.
    fn find(alike: &Alike, length: usize) -> Self {
        let found = ORDERS.map(|order| Filter::expect(alike, order, length));
        let best = found.iter().min_by(|a, b| a.1.total_cmp(&b.1));
        best.expect("there are some").0
    }

    /// The best filter of so many factors, and about how many bits it takes.
    fn expect(alike: &Alike, order: usize, length: usize) -> (Self, f64) {
        let (wanted, rest) = solve(alike, order, length);
        let largest = wanted.iter().fold(0.0_f64, |largest, factor| largest.max(factor.abs()));
        let mut shift = SHIFT;
        while shift > 0 && largest * f64::from(1_u32 << shift) > 32_000.0 {
            shift -= 1;
        }
        let mut filter = Filter { order, shift, factors: [0; MOST] };
        for (factor, wanted) in filter.factors.iter_mut().zip(wanted) {
            *factor = (wanted * f64::from(1_u32 << shift)).round() as i32;
        }
        // Every step of the factors is as wide as any other, whether it is needed or not. That
        // is noise, and there is more of it the louder the samples are for what is left of them.
        let loudness: f64 = (1..=order).map(|back| (2.0 * (alike[0] - alike[back])).max(0.0).sqrt()).sum();
        let noise = NOISE * rest.sqrt() * loudness / f64::from(1_u32 << shift);
        let each = ((rest + noise) / length as f64).max(0.05);
        // Halving what is left saves a bit of every sample.
        (filter, length as f64 * 0.5 * each.log2() + 16.0 * order as f64)
    }
}

/// The sums of products of samples with those before them, faded in and out by `window`.
fn alike(samples: &[i32], window: &[f64], faded: &mut Vec<f64>) -> Alike {
    faded.clear();
    // Zeros in front, so that every sample has something before it.
    faded.resize(MOST + 1, 0.0);
    faded.extend(samples.iter().zip(window).map(|(&sample, &window)| f64::from(sample) * window));
    avx2::run(Products { samples: faded })
}

struct Products<'a> {
    samples: &'a [f64],
}

impl Kernel for Products<'_> {
    type Output = Alike;

    #[inline(always)]
    fn run(self) -> Alike {
        let mut out = [0.0; MOST + 2];
        for (distance, out) in out.iter_mut().enumerate() {
            let now = &self.samples[MOST + 1..];
            let before = &self.samples[MOST + 1 - distance..][..now.len()];
            // Sixteen sums side by side: a processor starts an addition before the last is done.
            let mut sums = [0.0; 16];
            let (now, now_rest) = now.as_chunks::<16>();
            let (before, before_rest) = before.as_chunks::<16>();
            for (now, before) in now.iter().zip(before) {
                for ((sum, now), before) in sums.iter_mut().zip(now).zip(before) {
                    *sum += now * before;
                }
            }
            let rest: f64 = now_rest.iter().zip(before_rest).map(|(now, before)| now * before).sum();
            *out = sums.iter().sum::<f64>() + rest;
        }
        out
    }
}

/// The best factors for a filter of so many, and what it leaves, squared and summed up.
///
/// The filter predicts how far a sample is from the oldest, from how far the others are from
/// that. What these have in common follows from `alike`; the rest is a system of
/// equations, which is solved by Cholesky's method.
fn solve(alike: &Alike, order: usize, length: usize) -> ([f64; MOST], f64) {
    // The samples are rounded, which is noise. It keeps the equations solvable too.
    let noise = alike[0] * 1e-9 + length as f64 / 12.0;
    let alike = |a: usize, b: usize| alike[a.abs_diff(b)] + if a == b { noise } else { 0.0 };
    // Sample 0 is the one to predict, 1 is the newest known, and `oldest` the last.
    let oldest = order + 1;
    let common = |a: usize, b: usize| alike(a, b) - alike(a, oldest) - alike(b, oldest) + alike(oldest, oldest);
    let mut lower = [[0.0; MOST]; MOST];
    let mut found = [0.0; MOST];
    let mut rest = common(0, 0);
    for row in 0..order {
        for column in 0..=row {
            let mut sum = common(row + 1, column + 1);
            for (a, b) in lower[row][..column].iter().zip(&lower[column]) {
                sum -= a * b;
            }
            lower[row][column] = if row == column { sum.max(1e-9).sqrt() } else { sum / lower[column][column] };
        }
        let mut sum = common(0, row + 1);
        for at in 0..row {
            sum -= lower[row][at] * found[at];
        }
        found[row] = sum / lower[row][row];
        rest -= found[row] * found[row];
    }
    for row in (0..order).rev() {
        let mut sum = found[row];
        for at in row + 1..order {
            sum -= lower[at][row] * found[at];
        }
        found[row] = sum / lower[row][row];
    }
    (found, rest.max(1e-9))
}
