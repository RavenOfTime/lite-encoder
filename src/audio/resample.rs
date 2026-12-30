//! Sample rate conversion with a polyphase windowed-sinc filter.
//!
//! An output sample is the input, as the continuous wave it stands for, read
//! at the output sample's time. That is a sum over the input samples around
//! that time, each weighted by a low-pass filter's curve at its distance: a
//! sinc, cut to length by a Kaiser window. The curve cuts off below half the
//! lower of the two rates, so that going down in rate removes what the output
//! cannot hold.
//!
//! At a ratio of `up / down` in lowest terms, output samples fall on only
//! `up` different positions ("phases") between two input samples. The
//! weights for each phase are worked out once and kept in a table.

use std::array;
use std::f64::consts::PI;
use std::hint::black_box;

use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// The lowest and highest sample rate [`Resampler`] takes, in Hz.
pub const MIN_RATE: u32 = 1_000;
pub const MAX_RATE: u32 = 768_000;
/// The most channels [`Resampler`] takes.
pub const MAX_CHANNELS: u16 = 64;

/// Half the filter's length, in samples at the lower of the two rates.
const HALF_LENGTH: f64 = 88.0;
/// The middle of the filter's slope, as a part of the lower Nyquist rate.
/// The slope runs from 0.9 to 1.0 times that rate: below it all sound
/// passes, and above it all sound is gone.
const CUTOFF: f64 = 0.95;
/// The shape of the Kaiser window. With the length above it gives the slope
/// its width, and noise and leaks about 133 dB down.
const KAISER_BETA: f64 = 13.75;

/// The most phases with a table row each. A ratio with more of them gets
/// rows at even distances, and weights for a phase in between come from the
/// four rows around it.
const MAX_EXACT_PHASES: u64 = 1024;
/// The most weights in a table with a row for each phase (4 MB).
const MAX_EXACT_WEIGHTS: u64 = 1 << 20;
/// Rows for each sample at the lower rate, when there isn't one for each
/// phase. Cubic interpolation between them is off by less than -180 dB.
const ROWS_PER_SAMPLE: f64 = 256.0;

/// Sums are kept in this many parallel parts, so that the compiler can use
/// vector instructions without changing the order of the additions. The
/// filter's length is a multiple of it.
const LANES: usize = 8;
/// Lanes are added up after this many samples, so that rounding errors don't
/// build up in long filters.
const SUM_LENGTH: usize = 32 * LANES;

/// The zeroth-order modified Bessel function of the first kind.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * f64::EPSILON {
        term *= quarter / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// The filter's weights for every phase.
struct Table {
    /// Weights in a row: input samples that make one output sample.
    taps: usize,
    /// The rows one after the other. A row's first weight is for the input
    /// sample `taps / 2 - 1` before the last one at or before the output
    /// sample's time.
    weights: Vec<f32>,
    /// The number of phases.
    phases: u64,
    /// `None` with a row for each phase. Otherwise this many rows span the
    /// time from one input sample to the next, with one more row before
    /// them and two after.
    spacing: Option<u64>,
}

impl Table {
    fn new(up: u64, down: u64) -> Self {
        // Input samples for each sample at the lower rate.
        let stretch = (down as f64 / up as f64).max(1.0);
        let half = (HALF_LENGTH * stretch / LANES as f64).ceil() as usize * LANES;
        let taps = 2 * half;
        let exact = up <= MAX_EXACT_PHASES && up * taps as u64 <= MAX_EXACT_WEIGHTS;
        let spacing = (!exact).then(|| (ROWS_PER_SAMPLE / stretch).ceil() as u64);

        // Cycles per input sample, times two.
        let cutoff = CUTOFF / stretch;
        let peak = bessel_i0(KAISER_BETA);
        let curve = |distance: f64| {
            let x = distance / half as f64;
            if x.abs() >= 1.0 {
                return 0.0;
            }
            let window = bessel_i0(KAISER_BETA * (1.0 - x * x).sqrt()) / peak;
            let angle = PI * cutoff * distance;
            let sinc = if angle == 0.0 { 1.0 } else { angle.sin() / angle };
            sinc * window
        };

        let (first, last, steps) = match spacing {
            None => (0, up as i64 - 1, up),
            Some(steps) => (-1, steps as i64 + 1, steps),
        };
        let mut weights = Vec::with_capacity((last - first + 1) as usize * taps);
        let mut row = vec![0f64; taps];
        for step in first..=last {
            let position = step as f64 / steps as f64;
            for (tap, weight) in row.iter_mut().enumerate() {
                *weight = curve(tap as f64 - (half - 1) as f64 - position);
            }
            // Every row adds up to 1, so that a constant stays what it is.
            let sum: f64 = row.iter().sum();
            weights.extend(row.iter().map(|weight| (weight / sum) as f32));
        }
        Table {
            taps,
            weights,
            phases: up,
            spacing,
        }
    }

    /// The weights for `phase`. `blend` holds them when they have to be
    /// worked out, and is `taps` long then.
    #[inline(always)]
    fn row<'a>(&'a self, phase: u64, blend: &'a mut [f32]) -> &'a [f32] {
        let Some(spacing) = self.spacing else {
            return &self.weights[phase as usize * self.taps..][..self.taps];
        };
        let position = phase * spacing;
        let before = (position / self.phases) as usize;
        let t = (position % self.phases) as f64 / self.phases as f64;
        // The cubic through the row before `before`, itself, and the two
        // after it.
        let [a, b, c, d] = [
            -t * (t - 1.0) * (t - 2.0) / 6.0,
            (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
            -(t + 1.0) * t * (t - 2.0) / 2.0,
            (t + 1.0) * t * (t - 1.0) / 6.0,
        ]
        .map(|weight| weight as f32);
        let rows = &self.weights[before * self.taps..][..4 * self.taps];
        let (first, rest) = rows.split_at(self.taps);
        let (second, rest) = rest.split_at(self.taps);
        let (third, fourth) = rest.split_at(self.taps);
        let rows = first.iter().zip(second).zip(third).zip(fourth);
        for (out, (((w, x), y), z)) in blend.iter_mut().zip(rows) {
            *out = a * w + b * x + c * y + d * z;
        }
        blend
    }
}

/// Two output samples for each of two channels: the sums of the products of
/// their samples and the weights. All lists are equally long.
///
/// This many sums at once keep the processor busy, which can start the next
/// addition long before the last one of the same sum is done.
struct Weigh<'a> {
    /// Both channels' samples for the first output sample, then for the second.
    samples: [[&'a [f32]; 2]; 2],
    weights: [&'a [f32]; 2],
}

impl<'a> Kernel for Weigh<'a> {
    type Output = [[f32; 2]; 2];

    #[inline(always)]
    fn run(self) -> [[f32; 2]; 2] {
        let mut totals = [[0f64; 2]; 2];
        let mut from = 0;
        while from < self.weights[0].len() {
            // The products are added up in separate sums: one for the first
            // and every eighth after it, one for the second and every eighth
            // after it, and so on.
            let mut sums = [[[0f32; LANES]; 2]; 2];
            let part = |list: &'a [f32]| -> &'a [[f32; LANES]] {
                let to = list.len().min(from + SUM_LENGTH);
                list[from..to].as_chunks().0
            };
            let [[a, b], [c, d]] = self.samples;
            let [v, w] = self.weights;
            let early = part(a).iter().zip(part(b)).zip(part(v));
            let late = part(c).iter().zip(part(d)).zip(part(w));
            for (((a, b), v), ((c, d), w)) in early.zip(late) {
                for (sums, (samples, weights)) in sums.iter_mut().zip([([a, b], v), ([c, d], w)]) {
                    for (sums, samples) in sums.iter_mut().zip(samples) {
                        for ((sum, sample), weight) in sums.iter_mut().zip(samples).zip(weights) {
                            *sum += sample * weight;
                        }
                    }
                }
            }
            // Without this the compiler picks vectors half as wide, to suit how
            // the sums are used from here on.
            let sums = black_box(sums);
            for (totals, sums) in totals.iter_mut().zip(sums) {
                for (total, sums) in totals.iter_mut().zip(sums) {
                    let sums: [f32; LANES / 2] = array::from_fn(|n| sums[n] + sums[n + LANES / 2]);
                    *total += f64::from((sums[0] + sums[1]) + (sums[2] + sums[3]));
                }
            }
            from += SUM_LENGTH;
        }
        totals.map(|totals| totals.map(|total| total as f32))
    }
}

fn greatest_common_divisor(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// All of `output`, the first sample of which is at `place`. Returns where the one
/// after the last is.
struct Fill<'a> {
    table: &'a Table,
    blends: &'a mut [Vec<f32>; 2],
    history: &'a [f32],
    capacity: usize,
    channels: usize,
    up: u64,
    down: u64,
    place: (usize, u64),
    output: &'a mut [f32],
}

impl Kernel for Fill<'_> {
    type Output = (usize, u64);

    #[inline(always)]
    fn run(mut self) -> (usize, u64) {
        // Where the output sample after one at `start` and `phase` is.
        let (up, down) = (self.up, self.down);
        let (whole, part) = ((down / up) as usize, down % up);
        let next = |(start, phase): (usize, u64)| {
            let phase = phase + part;
            let carry = phase >= up;
            (start + whole + usize::from(carry), if carry { phase - up } else { phase })
        };
        let count = self.output.len() / self.channels;
        let period = up as usize;
        let mut place = self.place;
        let mut done = 0;
        while count - done >= 2 * period {
            // Two output samples a period apart have the same weights, which
            // the processor then has to get only once.
            for number in done..done + period {
                let later = (place.0 + down as usize, place.1);
                self.write([place, later], [number, number + period]);
                place = next(place);
            }
            place.0 += down as usize;
            done += 2 * period;
        }
        while done < count {
            // Two neighbours, or the last one twice.
            let second = next(place);
            if done + 1 < count {
                self.write([place, second], [done, done + 1]);
                place = next(second);
                done += 2;
            } else {
                self.write([place; 2], [done; 2]);
                place = second;
                done += 1;
            }
        }
        place
    }
}

impl Fill<'_> {
    /// Works out the output samples with these two numbers, at these places.
    #[inline(always)]
    fn write(&mut self, places: [(usize, u64); 2], numbers: [usize; 2]) {
        let taps = self.table.taps;
        let [blend, other_blend] = &mut *self.blends;
        let weights = [self.table.row(places[0].1, blend), self.table.row(places[1].1, other_blend)];
        let window = |channel: usize, start: usize| &self.history[channel * self.capacity + start..][..taps];
        for first in (0..self.channels).step_by(2) {
            // An odd last channel is its own partner.
            let second = (first + 1).min(self.channels - 1);
            let samples = [
                [window(first, places[0].0), window(second, places[0].0)],
                [window(first, places[1].0), window(second, places[1].0)],
            ];
            let sums = Weigh { samples, weights }.run();
            for (number, sums) in numbers.into_iter().zip(sums) {
                let frame = &mut self.output[number * self.channels..][..self.channels];
                (frame[first], frame[second]) = (sums[0], sums[1]);
            }
        }
    }
}

/// What is needed when the two rates differ.
struct Converter {
    channels: usize,
    up: u64,
    down: u64,
    table: Table,
    /// Room for the weights of two output samples.
    blends: [Vec<f32>; 2],
    /// `capacity` samples of the first channel, then of the next, and so on.
    history: Vec<f32>,
    capacity: usize,
    /// Samples of each channel in `history`.
    filled: usize,
    /// Where in `history` the next output sample's sum starts.
    start: usize,
    /// The time from the last input sample at or before the next output
    /// sample to that output sample, in parts of `up`.
    phase: u64,
    /// Samples of each channel taken in and given out since the start.
    taken: u64,
    given: u64,
}

impl Converter {
    fn new(channels: usize, in_rate: u32, out_rate: u32) -> Self {
        let divisor = greatest_common_divisor(in_rate, out_rate);
        let (up, down) = (u64::from(out_rate / divisor), u64::from(in_rate / divisor));
        let table = Table::new(up, down);
        // New samples fill the second part, and when that is full the last
        // `taps` of them at most move to the front.
        let capacity = table.taps + table.taps.max(1024);
        let mut converter = Converter {
            channels,
            up,
            down,
            blends: array::from_fn(|_| vec![0.0; if table.spacing.is_some() { table.taps } else { 0 }]),
            history: vec![0.0; capacity * channels],
            capacity,
            table,
            filled: 0,
            start: 0,
            phase: 0,
            taken: 0,
            given: 0,
        };
        converter.restart();
        converter
    }

    /// Get ready for the first sample of a new stream.
    fn restart(&mut self) {
        // Silence before the first sample puts the first output sample at
        // the same time as the first input sample.
        self.filled = 0;
        self.push_silence(self.table.taps / 2 - 1);
        self.start = 0;
        self.phase = 0;
        self.taken = 0;
        self.given = 0;
    }

    fn push_silence(&mut self, frames: usize) {
        for plane in self.history.chunks_exact_mut(self.capacity) {
            plane[self.filled..self.filled + frames].fill(0.0);
        }
        self.filled += frames;
    }

    /// Make room for new samples if there is none, and return how many fit.
    fn room(&mut self) -> usize {
        if self.filled == self.capacity {
            for plane in self.history.chunks_exact_mut(self.capacity) {
                plane.copy_within(self.start.., 0);
            }
            self.filled -= self.start;
            self.start = 0;
        }
        self.capacity - self.filled
    }

    /// Take in whole frames, and append all output that doesn't depend on
    /// later ones.
    fn push(&mut self, mut input: &[f32], output: &mut Vec<f32>) {
        while !input.is_empty() {
            let frames = self.room().min(input.len() / self.channels);
            let (now, later) = input.split_at(frames * self.channels);
            for (channel, plane) in self.history.chunks_exact_mut(self.capacity).enumerate() {
                let new = &mut plane[self.filled..self.filled + frames];
                for (sample, frame) in new.iter_mut().zip(now.chunks_exact(self.channels)) {
                    *sample = frame[channel];
                }
            }
            self.filled += frames;
            self.taken += frames as u64;
            self.convert(u64::MAX, output);
            input = later;
        }
    }

    /// Append output while there is input for it, up to `end` samples of
    /// each channel since the start.
    fn convert(&mut self, end: u64, output: &mut Vec<f32>) {
        let Some(room) = self.filled.checked_sub(self.start + self.table.taps) else { return };
        let count = ((room as u64 + 1) * self.up - 1 - self.phase) / self.down + 1;
        let count = count.min(end - self.given) as usize;
        let from = output.len();
        output.resize(from + count * self.channels, 0.0);
        let place = avx2::run(Fill {
            table: &self.table,
            blends: &mut self.blends,
            history: &self.history,
            capacity: self.capacity,
            channels: self.channels,
            up: self.up,
            down: self.down,
            place: (self.start, self.phase),
            output: &mut output[from..],
        });
        (self.start, self.phase) = place;
        self.given += count as u64;
    }

    /// Append the output that is left, as if silence followed.
    fn finish(&mut self, output: &mut Vec<f32>) {
        // One output sample for every time before the end of the input.
        let end = (u128::from(self.taken) * u128::from(self.up)).div_ceil(self.down.into());
        let end = u64::try_from(end).unwrap_or(u64::MAX);
        while self.given < end {
            let frames = self.room().min(self.table.taps);
            self.push_silence(frames);
            self.convert(end, output);
        }
        self.restart();
    }
}

/// Changes the sample rate of interleaved sound.
///
/// Sound up to 0.9 times half the lower rate passes unchanged, and sound the
/// lower rate cannot hold is removed. The first output sample is for the same
/// time as the first input sample. How the input is cut into blocks makes no
/// difference to the output, down to the last bit.
pub struct Resampler {
    channels: usize,
    /// `None` when the rates are equal.
    converter: Option<Converter>,
    /// The start of a frame whose other channels haven't come in yet.
    partial: Vec<f32>,
}

impl Resampler {
    pub fn new(channels: u16, in_rate: u32, out_rate: u32) -> Result<Self> {
        if !(1..=MAX_CHANNELS).contains(&channels) {
            return Err(Error::Spec(format!(
                "cannot resample {channels} channels, only 1 to {MAX_CHANNELS}"
            )));
        }
        for rate in [in_rate, out_rate] {
            if !(MIN_RATE..=MAX_RATE).contains(&rate) {
                return Err(Error::Spec(format!(
                    "a sample rate of {rate} Hz is outside {MIN_RATE} to {MAX_RATE}"
                )));
            }
        }
        let channels = usize::from(channels);
        Ok(Resampler {
            channels,
            converter: (in_rate != out_rate).then(|| Converter::new(channels, in_rate, out_rate)),
            partial: Vec::with_capacity(channels),
        })
    }

    /// Take in interleaved samples, and append all output that doesn't
    /// depend on later ones. A block may end between two channels.
    pub fn process(&mut self, mut input: &[f32], output: &mut Vec<f32>) {
        if !self.partial.is_empty() {
            let missing = (self.channels - self.partial.len()).min(input.len());
            self.partial.extend_from_slice(&input[..missing]);
            input = &input[missing..];
            if self.partial.len() < self.channels {
                return;
            }
            match &mut self.converter {
                Some(converter) => converter.push(&self.partial, output),
                None => output.extend_from_slice(&self.partial),
            }
            self.partial.clear();
        }
        let (whole, rest) = input.split_at(input.len() - input.len() % self.channels);
        match &mut self.converter {
            Some(converter) => converter.push(whole, output),
            None => output.extend_from_slice(whole),
        }
        self.partial.extend_from_slice(rest);
    }

    /// Append the output that is left. In all, `n` input samples per channel
    /// give `n * out_rate / in_rate` output samples, rounded up. Samples of
    /// an unfinished frame are dropped.
    ///
    /// The next call to [`Resampler::process`] starts a new stream.
    pub fn flush(&mut self, output: &mut Vec<f32>) {
        self.partial.clear();
        if let Some(converter) = &mut self.converter {
            converter.finish(output);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_function_values() {
        // Abramowitz and Stegun, table 9.8 (which has them times exp(-x)).
        for (x, expected) in [(0.0, 1.0), (1.0, 0.465_759_607_7), (10.0, 0.127_833_337_1)] {
            let value: f64 = bessel_i0(x) * f64::exp(-x);
            assert!((value - expected).abs() < 1e-9, "{x}: {value}");
        }
    }

    #[test]
    fn rows_in_between_are_as_good_as_real_ones() {
        // Twice as many phases as have a row each: every other one is also a
        // phase of the exact table.
        let exact = Table::new(MAX_EXACT_PHASES, 1);
        let blended = Table::new(2 * MAX_EXACT_PHASES, 1);
        assert_eq!((exact.spacing, blended.spacing), (None, Some(256)));
        assert_eq!(exact.taps, blended.taps);
        let (mut none, mut blend) = ([], vec![0f32; blended.taps]);
        for phase in 0..MAX_EXACT_PHASES {
            let expected = exact.row(phase, &mut none);
            let row = blended.row(2 * phase, &mut blend);
            for (value, expected) in row.iter().zip(expected) {
                // The largest weights are close to 1.
                assert!((value - expected).abs() < 1.5e-7, "phase {phase}");
            }
        }
    }

    /// Long pieces are worked out in pairs of samples far apart, short ones from
    /// neighbour to neighbour, and a last one by itself: all with the same result.
    #[test]
    fn long_and_short_pieces_give_the_same_samples() {
        let mut seed = 1u32;
        let input: Vec<f32> = (0..30_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 >> 16) as f32 / 32768.0
            })
            .collect();
        for (channels, from, to) in [(1, 44_100, 48_000), (2, 48_000, 44_100), (3, 48_000, 16_000), (2, 44_100, 47_999)] {
            let resample = |piece: usize| {
                let mut resampler = Resampler::new(channels, from, to).unwrap();
                let mut output = Vec::new();
                for piece in input.chunks(piece * usize::from(channels)) {
                    resampler.process(piece, &mut output);
                }
                resampler.flush(&mut output);
                output
            };
            let expected = resample(1);
            for piece in [2, 7, 100, 1_000, 30_000] {
                assert_eq!(resample(piece), expected, "{channels} {from} {to} {piece}");
            }
        }
    }

    #[test]
    fn memory_depends_on_the_rates_only() {
        for (from, to) in [(44_100, 48_000), (192_000, 8_000), (44_100, 47_999)] {
            let mut converter = Converter::new(2, from, to);
            let sizes = |c: &Converter| {
                [&c.history, &c.blends[0], &c.blends[1], &c.table.weights].map(|v| (v.as_ptr(), v.capacity()))
            };
            let before = sizes(&converter);
            assert!(before[0].1 <= 2 * (converter.table.taps + converter.table.taps.max(1024)));
            let mut output = Vec::new();
            for _ in 0..20 {
                output.clear();
                converter.push(&[0.5; 4000], &mut output);
                assert!(converter.filled <= converter.capacity);
            }
            assert_eq!(sizes(&converter), before);
        }
        // Rate pairs at the extremes get no larger table than any other.
        for (from, to) in [(767_999, 1_000), (768_000, 1_001), (383_999, 65_536)] {
            let converter = Converter::new(1, from, to);
            assert!(converter.table.weights.len() as u64 <= MAX_EXACT_WEIGHTS);
        }
    }
}
