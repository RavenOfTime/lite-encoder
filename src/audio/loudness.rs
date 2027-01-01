//! How loud sound is to people, and sound that is as loud as it should be.
//!
//! The measure is that of ITU-R BS.1770-4 and EBU R 128: loudness in LUFS over
//! all of a programme, its true peak, and the loudness range of EBU Tech 3342.

use std::collections::VecDeque;

use super::biquad::Biquad;
use super::dynamics::Limiter;
use super::{ChannelLayout, Speaker};

/// Loudness is taken in steps of 100 ms.
const STEPS: u64 = 10;

/// What is quieter counts as silence, in LUFS.
const SILENCE: f64 = -70.0;

/// Steps in a block, and in what is called short-term loudness.
const BLOCK: usize = 4;
const SHORT: usize = 30;

/// The loudness of a mean power.
fn loudness(power: f64) -> f64 {
    -0.691 + 10.0 * power.log10()
}

fn power(loudness: f64) -> f64 {
    10_f64.powf((loudness + 0.691) / 10.0)
}

/// What a tone of a level is in decibels. Silence is negative infinity.
fn decibels(level: f32) -> f64 {
    20.0 * f64::from(level).log10()
}

/// How sound reaches the ear, as the recommendation has it at 48 kHz: the head
/// makes high tones louder, and low ones count for less.
struct Ear {
    head: Biquad,
    low: Biquad,
    /// What each channel counts for.
    weights: Vec<f64>,
    heard: Vec<f32>,
}

impl Ear {
    fn new(layout: ChannelLayout, rate: u32) -> Self {
        let channels = layout.channels();
        let head = Biquad::of(
            channels,
            [1.53512485958697, -2.69169618940638, 1.19839281085285],
            [1.0, -1.69065929318241, 0.73248077421585],
        );
        let low = Biquad::of(
            channels,
            [1.0, -2.0, 1.0],
            [1.0, -1.99004745483398, 0.99007225036621],
        );
        let weight = |speaker: &Speaker| match speaker {
            Speaker::LowFrequency => 0.0,
            Speaker::BackLeft | Speaker::BackRight | Speaker::SideLeft | Speaker::SideRight => 1.41,
            _ => 1.0,
        };
        let rate = f64::from(rate);
        Ear {
            head: head.at_rate(48_000.0, rate),
            low: low.at_rate(48_000.0, rate),
            weights: layout.speakers().iter().map(weight).collect(),
            heard: Vec::new(),
        }
    }

    /// The power of the next samples, added up over all channels and samples.
    fn hear(&mut self, samples: &[f32]) -> f64 {
        self.heard.clear();
        self.heard.extend_from_slice(samples);
        self.head.process(&mut self.heard, 1.0, |_| true);
        self.low.process(&mut self.heard, 1.0, |_| true);
        let channels = self.weights.len();
        let mut sum = 0.0;
        for (channel, weight) in self.weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            let samples = self.heard.iter().skip(channel).step_by(channels);
            sum += weight * samples.map(|s| f64::from(*s).powi(2)).sum::<f64>();
        }
        sum
    }
}

/// Finds the highest point of the wave between samples.
struct Peak {
    channels: usize,
    /// For the points between two samples, what each sample around them counts.
    phases: Vec<[f32; Self::TAPS]>,
    /// The samples of each channel that the next one needs, and room for more.
    held: Vec<Vec<f32>>,
}

impl Peak {
    const TAPS: usize = 32;

    fn new(channels: usize, rate: u32) -> Self {
        // As many points as make it 192 kHz.
        let points = (192_000_u32.div_ceil(rate.max(1))).clamp(1, 24) as usize;
        let phase = |n: usize| {
            let mut taps = [0.0; Self::TAPS];
            for (tap, value) in taps.iter_mut().enumerate() {
                let away = tap as f64 - (Self::TAPS / 2 - 1) as f64 - n as f64 / points as f64;
                let turn = std::f64::consts::PI * away;
                let wave = if away == 0.0 { 1.0 } else { turn.sin() / turn };
                let edge = 2.0 * turn / (Self::TAPS + 1) as f64;
                *value = (wave * (0.42 + 0.5 * edge.cos() + 0.08 * (2.0 * edge).cos())) as f32;
            }
            let sum: f32 = taps.iter().sum();
            taps.map(|tap| tap / sum)
        };
        Peak {
            channels,
            phases: (1..points).map(phase).collect(),
            held: vec![vec![0.0; Self::TAPS - 1]; channels],
        }
    }

    /// The highest point around each of the next samples of all channels goes to
    /// `peaks`. They are for the time half the length of a row of taps ago.
    fn find(&mut self, samples: &[f32], peaks: &mut Vec<f32>) {
        let start = peaks.len();
        peaks.resize(start + samples.len() / self.channels, 0.0);
        self.look(samples, |_, n, peak| peaks[start + n] = peaks[start + n].max(peak));
    }

    /// The same: `see` gets the channel, the number of the sample and its peak.
    fn look(&mut self, samples: &[f32], mut see: impl FnMut(usize, usize, f32)) {
        for (channel, held) in self.held.iter_mut().enumerate() {
            held.extend(samples.iter().skip(channel).step_by(self.channels));
            for (n, around) in held.windows(Self::TAPS).enumerate() {
                let around: &[f32; Self::TAPS] = around.try_into().expect("as many as asked for");
                let mut most = around[Self::TAPS / 2 - 1].abs();
                for phase in &self.phases {
                    let mut sums = [0.0_f32; 8];
                    for n in 0..Self::TAPS {
                        sums[n % 8] += around[n] * phase[n];
                    }
                    most = most.max(sums.iter().sum::<f32>().abs());
                }
                see(channel, n, most);
            }
            held.drain(..held.len() - (Self::TAPS - 1));
        }
    }
}

/// Counts samples in steps of a tenth of a second.
struct Steps {
    channels: usize,
    rate: u64,
    count: u64,
    in_step: u64,
}

impl Steps {
    fn new(channels: usize, rate: u32) -> Self {
        Steps { channels, rate: rate.into(), count: 0, in_step: 0 }
    }

    /// How many samples the current step has in all.
    fn size(&self) -> u64 {
        (self.count + 1) * self.rate / STEPS - self.count * self.rate / STEPS
    }

    /// The part of `samples` that belongs to the current step, the rest, and how
    /// many samples the step has had if that ends it.
    fn cut<'a>(&mut self, samples: &'a [f32]) -> (&'a [f32], &'a [f32], Option<u64>) {
        let size = self.size();
        let count = (samples.len() / self.channels).min((size - self.in_step) as usize);
        let (now, later) = samples.split_at(count * self.channels);
        self.in_step += count as u64;
        let is_over = self.in_step == size;
        if is_over {
            self.count += 1;
            self.in_step = 0;
        }
        (now, later, is_over.then_some(size))
    }
}

/// How many blocks have which loudness, for what has to be known all the time.
struct Histogram {
    /// How many there are, and the sum of their powers.
    bins: Vec<(u32, f64)>,
}

impl Histogram {
    const PER_LU: f64 = 20.0;

    fn new() -> Self {
        Histogram { bins: vec![(0, 0.0); (100.0 * Self::PER_LU) as usize] }
    }

    fn bin(&self, loudness: f64) -> usize {
        (((loudness - SILENCE) * Self::PER_LU).max(0.0) as usize).min(self.bins.len() - 1)
    }

    fn push(&mut self, power: f64) {
        let loudness = loudness(power);
        if loudness >= SILENCE {
            let bin = self.bin(loudness);
            self.bins[bin].0 += 1;
            self.bins[bin].1 += power;
        }
    }

    fn mean_from(&self, bin: usize) -> Option<f64> {
        let (count, sum) = self.bins[bin..]
            .iter()
            .fold((0, 0.0), |(count, sum), bin| (count + u64::from(bin.0), sum + bin.1));
        (count > 0).then(|| sum / count as f64)
    }

    /// Like [`integrated`].
    fn integrated(&self) -> (f64, f64) {
        let Some(mean) = self.mean_from(0) else {
            return (f64::NEG_INFINITY, SILENCE);
        };
        let threshold = (loudness(mean) - 10.0).max(SILENCE);
        let mean = self.mean_from(self.bin(threshold)).unwrap_or(0.0);
        (loudness(mean), threshold)
    }

    /// Like [`range`].
    fn range(&self) -> f64 {
        let Some(mean) = self.mean_from(0) else {
            return 0.0;
        };
        let first = self.bin((loudness(mean) - 20.0).max(SILENCE));
        let count: u32 = self.bins[first..].iter().map(|bin| bin.0).sum();
        let at = |part: f64| {
            let mut left = (f64::from(count.max(1) - 1) * part).round() as u32;
            let is_there = |bin: &(u32, f64)| match left < bin.0 {
                true => true,
                false => {
                    left -= bin.0;
                    false
                }
            };
            self.bins[first..].iter().position(is_there).unwrap_or(0) as f64 / Self::PER_LU
        };
        at(0.95) - at(0.10)
    }
}

/// Measures how loud sound is.
pub struct Loudness {
    ear: Ear,
    peak: Option<Peak>,
    steps: Steps,
    sum: f64,
    /// The mean power of each step.
    powers: Vec<f64>,
    blocks: Histogram,
    shorts: Histogram,
    /// Of each channel, between the samples and at them.
    highest: Vec<[f32; 3]>,
    /// What the power of one channel is multiplied by.
    share: f64,
}

/// How loud sound is at a moment, in LUFS and LU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moment {
    /// Of the last 400 ms and of the last 3 s, if there have been as many.
    pub momentary: Option<f64>,
    pub short: Option<f64>,
    /// Of everything so far.
    pub integrated: f64,
    pub range: f64,
}

/// What a [`Loudness`] has measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measured {
    /// Of the whole programme in LUFS, negative infinity for silence.
    pub integrated: f64,
    /// Blocks below this did not count, in LUFS.
    pub threshold: f64,
    /// The quiet parts and the loud ones, and below what they did not count.
    /// What is between them is the loudness range.
    pub low: f64,
    pub high: f64,
    pub range_threshold: f64,
    /// Of the wave between the samples in dBTP, if it was asked for, and of the
    /// samples in dBFS.
    pub true_peak: f64,
    pub sample_peak: f64,
}

impl Measured {
    /// From the quiet to the loud parts, in LU.
    pub fn range(&self) -> f64 {
        self.high - self.low
    }
}

impl Loudness {
    /// Finding the true peak takes longer than all the rest.
    pub fn new(layout: ChannelLayout, rate: u32, has_true_peak: bool) -> Self {
        let channels = layout.channels();
        Loudness {
            ear: Ear::new(layout, rate),
            peak: has_true_peak.then(|| Peak::new(channels, rate)),
            steps: Steps::new(channels, rate),
            sum: 0.0,
            powers: Vec::new(),
            blocks: Histogram::new(),
            shorts: Histogram::new(),
            highest: vec![[0.0; 3]; channels],
            share: 1.0,
        }
    }

    /// Count one channel as if it came from two speakers.
    pub fn doubled(self) -> Self {
        self.louder(10.0 * 2.0_f64.log10())
    }

    /// Count one channel as so many decibels louder.
    pub fn louder(mut self, decibels: f64) -> Self {
        if self.ear.weights.len() == 1 {
            self.share = 10_f64.powf(decibels / 10.0);
        }
        self
    }

    /// The next interleaved samples.
    pub fn push(&mut self, samples: &[f32]) {
        self.push_with(samples, |_, _, _| ());
    }

    /// The same, and after each tenth of a second `see` gets what is known then,
    /// the number of samples so far, and the highest points of each channel: in
    /// dBTP, in dBFS, and that of this tenth in dBTP.
    pub fn push_with(&mut self, mut samples: &[f32], mut see: impl FnMut(Moment, u64, Vec<[f64; 3]>)) {
        let channels = self.highest.len();
        while !samples.is_empty() {
            let (now, later, over) = self.steps.cut(samples);
            samples = later;
            for (channel, [_, highest, _]) in self.highest.iter_mut().enumerate() {
                let samples = now.iter().skip(channel).step_by(channels);
                *highest = samples.fold(*highest, |most, sample| most.max(sample.abs()));
            }
            if let Some(peak) = &mut self.peak {
                let highest = &mut self.highest;
                peak.look(now, |channel, _, peak| {
                    let [all, _, latest] = &mut highest[channel];
                    (*all, *latest) = (all.max(peak), latest.max(peak));
                });
            }
            self.sum += self.ear.hear(now) * self.share;
            if let Some(size) = over {
                self.powers.push(std::mem::take(&mut self.sum) / size.max(1) as f64);
                let peaks = self.highest.iter().map(|peaks| peaks.map(decibels)).collect();
                see(self.step(), self.steps.count * self.steps.rate / STEPS, peaks);
                self.highest.iter_mut().for_each(|peaks| peaks[2] = 0.0);
            }
        }
    }

    /// Count the blocks that end now.
    fn step(&mut self) -> Moment {
        let last = |size: usize| {
            let from = self.powers.len().checked_sub(size)?;
            Some(self.powers[from..].iter().sum::<f64>() / size as f64)
        };
        let (block, short) = (last(BLOCK), last(SHORT));
        block.into_iter().for_each(|power| self.blocks.push(power));
        short.into_iter().for_each(|power| self.shorts.push(power));
        Moment {
            momentary: block.map(loudness),
            short: short.map(loudness),
            integrated: self.blocks.integrated().0,
            range: self.shorts.range(),
        }
    }

    pub fn measured(&self) -> Measured {
        let (integrated, threshold) = integrated(&self.powers);
        let (low, high, range_threshold) = range(&self.powers);
        let highest = |which: usize| self.highest.iter().fold(0.0_f32, |most, h| most.max(h[which]));
        Measured {
            integrated,
            threshold,
            low,
            high,
            range_threshold,
            true_peak: decibels(highest(0)),
            sample_peak: decibels(highest(1)),
        }
    }

    /// The highest point of each channel in dBTP and in dBFS.
    pub fn peaks(&self) -> impl Iterator<Item = [f64; 2]> + '_ {
        self.highest.iter().map(|[all, sample, _]| [*all, *sample].map(decibels))
    }
}

/// The means of so many steps in a row.
fn blocks(powers: &[f64], size: usize) -> Vec<f64> {
    powers.windows(size).map(|block| block.iter().sum::<f64>() / size as f64).collect()
}

fn mean_above(blocks: &[f64], least: f64) -> Option<f64> {
    let (count, sum) = blocks
        .iter()
        .filter(|block| **block >= least)
        .fold((0_usize, 0.0), |(count, sum), block| (count + 1, sum + block));
    (count > 0).then(|| sum / count as f64)
}

/// The loudness of all steps together, and what was too quiet to count.
fn integrated(powers: &[f64]) -> (f64, f64) {
    let blocks = blocks(powers, BLOCK);
    let Some(mean) = mean_above(&blocks, power(SILENCE)) else {
        return (f64::NEG_INFINITY, SILENCE);
    };
    let threshold = (loudness(mean) - 10.0).max(SILENCE);
    let mean = mean_above(&blocks, power(threshold)).unwrap_or(0.0);
    (loudness(mean), threshold)
}

/// The quiet and the loud parts, and what was too quiet to count.
fn range(powers: &[f64]) -> (f64, f64, f64) {
    let mut blocks = blocks(powers, SHORT);
    let Some(mean) = mean_above(&blocks, power(SILENCE)) else {
        return (SILENCE, SILENCE, SILENCE);
    };
    let threshold = (loudness(mean) - 20.0).max(SILENCE);
    blocks.retain(|block| *block >= power(threshold));
    blocks.sort_unstable_by(f64::total_cmp);
    let at = |part: f64| blocks[((blocks.len() - 1) as f64 * part).round() as usize];
    (loudness(at(0.10)), loudness(at(0.95)), threshold)
}

/// What sound should be like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    /// In LUFS.
    pub integrated: f64,
    /// In dBTP.
    pub true_peak: f64,
    /// Whether one channel counts as if it came from two speakers.
    pub is_doubled: bool,
}

/// Makes sound as loud as it should be while it comes in.
///
/// The gain follows the loudness of the three seconds around a moment, smoothed
/// over two more, and stays as it is in pauses. A limiter takes care of peaks.
pub struct Normalizer {
    target: Target,
    ear: Ear,
    is_doubled: bool,
    steps: Steps,
    sum: f64,
    powers: Vec<f64>,
    blocks: Histogram,
    /// In decibels, for each step whose surroundings are known.
    wanted: Vec<Option<f64>>,
    /// Those that have not gone out, by steps.
    waiting: VecDeque<Vec<f32>>,
    current: Vec<f32>,
    /// How many steps have gone out, and the gain where the last one ended.
    done: usize,
    gain: f64,
    limiter: Limiter,
    /// What has come out, how loud that is in LUFS, and what is added to the gain
    /// because of it.
    heard: Loudness,
    loud: f64,
    correction: f64,
}

/// Steps to each side for the loudness of a moment, and for a smooth gain.
const AROUND: usize = SHORT / 2;
const SMOOTH: usize = 10;

impl Normalizer {
    pub fn new(layout: ChannelLayout, rate: u32, target: Target) -> Self {
        let channels = layout.channels();
        Normalizer {
            target,
            ear: Ear::new(layout, rate),
            is_doubled: target.is_doubled && channels == 1,
            steps: Steps::new(channels, rate),
            sum: 0.0,
            powers: Vec::new(),
            blocks: Histogram::new(),
            wanted: Vec::new(),
            waiting: VecDeque::new(),
            current: Vec::new(),
            done: 0,
            gain: 0.0,
            limiter: Limiter::for_true_peak(channels, rate, 10_f64.powf(target.true_peak / 20.0)),
            heard: match target.is_doubled {
                true => Loudness::new(layout, rate, false).doubled(),
                false => Loudness::new(layout, rate, false),
            },
            loud: f64::NEG_INFINITY,
            correction: 0.0,
        }
    }

    pub fn process(&mut self, mut samples: &[f32], output: &mut Vec<f32>) {
        while !samples.is_empty() {
            let (now, later, over) = self.steps.cut(samples);
            samples = later;
            self.sum += self.ear.hear(now) * if self.is_doubled { 2.0 } else { 1.0 };
            self.current.extend_from_slice(now);
            if let Some(size) = over {
                self.powers.push(std::mem::take(&mut self.sum) / size.max(1) as f64);
                if let Some(from) = self.powers.len().checked_sub(BLOCK) {
                    self.blocks.push(self.powers[from..].iter().sum::<f64>() / BLOCK as f64);
                }
                self.waiting.push_back(std::mem::take(&mut self.current));
                while self.wanted.len() + AROUND < self.powers.len() {
                    self.want();
                }
                while self.done + SMOOTH < self.wanted.len() {
                    self.give(output);
                }
            }
        }
    }

    pub fn finish(&mut self, output: &mut Vec<f32>) {
        if !self.current.is_empty() {
            self.powers.push(std::mem::take(&mut self.sum) * self.steps.channels as f64
                / self.current.len() as f64);
            self.waiting.push_back(std::mem::take(&mut self.current));
        }
        while self.wanted.len() < self.powers.len() {
            self.want();
        }
        while self.done < self.wanted.len() {
            self.give(output);
        }
        self.limiter.finish(output);
    }

    /// Find the gain for one more step.
    fn want(&mut self) {
        let at = self.wanted.len();
        let around = &self.powers[at.saturating_sub(AROUND)..self.powers.len().min(at + AROUND + 1)];
        // Pauses make nothing quieter.
        let (_, threshold) = self.blocks.integrated();
        let loud = mean_above(around, power(threshold));
        self.wanted.push(loud.map(|loud| self.target.integrated - loudness(loud)));
    }

    /// Let one step go.
    fn give(&mut self, output: &mut Vec<f32>) {
        let Some(mut samples) = self.waiting.pop_front() else {
            return;
        };
        let at = self.done;
        let range = at.saturating_sub(SMOOTH)..self.wanted.len().min(at + SMOOTH + 1);
        let (mut sum, mut weights) = (0.0, 0.0);
        for place in range {
            if let Some(wanted) = self.wanted[place] {
                let weight = (SMOOTH + 1 - place.abs_diff(at)) as f64;
                sum += weight * wanted;
                weights += weight;
            }
        }
        // In a pause it stays.
        let next = if weights > 0.0 { sum / weights + self.correction } else { self.gain };
        if at == 0 {
            self.gain = next;
        }
        let channels = self.steps.channels;
        let count = (samples.len() / channels) as f64;
        for (n, frame) in samples.chunks_exact_mut(channels).enumerate() {
            let decibels = self.gain + (next - self.gain) * n as f64 / count;
            let gain = (decibels * std::f64::consts::LN_10 / 20.0).exp() as f32;
            frame.iter_mut().for_each(|sample| *sample *= gain);
        }
        self.gain = next;
        self.done += 1;
        let from = output.len();
        self.limiter.process(&samples, output);
        // The limiter takes something away, and loud parts count for more. That is
        // made up for bit by bit.
        let loud = &mut self.loud;
        self.heard.push_with(&output[from..], |moment, _, _| *loud = moment.integrated);
        if self.done > SHORT && self.loud.is_finite() {
            let missing = (3.0 * (self.target.integrated - self.loud)).clamp(-4.0, 4.0);
            self.correction += (missing - self.correction) / SHORT as f64;
        }
    }
}

/// The highest points between samples, for a [`Limiter`].
pub(super) struct TruePeaks(Peak);

impl TruePeaks {
    /// So much later than its sample a peak is known.
    pub(super) const LATE: usize = Peak::TAPS / 2;

    pub(super) fn new(channels: usize, rate: u32) -> Self {
        TruePeaks(Peak::new(channels, rate))
    }

    pub(super) fn find(&mut self, samples: &[f32], peaks: &mut Vec<f32>) {
        self.0.find(samples, peaks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// A tone in all channels, for each loudness in dBFS so many seconds.
    fn tones(channels: usize, rate: u32, parts: &[(f64, f64)]) -> Vec<f32> {
        let mut samples = Vec::new();
        for (level, seconds) in parts {
            let level = 10_f64.powf(level / 20.0);
            for n in 0..(seconds * f64::from(rate)) as u32 {
                let sample = level * (TAU * 1000.0 * f64::from(n) / f64::from(rate)).sin();
                samples.extend(std::iter::repeat_n(sample as f32, channels));
            }
        }
        samples
    }

    fn measure(layout: ChannelLayout, rate: u32, samples: &[f32]) -> Measured {
        let mut meter = Loudness::new(layout, rate, rate == 48_000 && samples.len() <= 9_000_000);
        samples.chunks(1000 * layout.channels()).for_each(|block| meter.push(block));
        meter.measured()
    }

    /// The signals of EBU Tech 3341 and 3342.
    #[test]
    fn it_reads_what_the_ebu_says_it_should() {
        for rate in [48_000, 44_100] {
            for (parts, loud) in [
                (&[(-23.0, 20.0)][..], -23.0),
                (&[(-33.0, 20.0)], -33.0),
                (&[(-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0)], -23.0),
                (&[(-72.0, 10.0), (-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0), (-72.0, 10.0)], -23.0),
                (&[(-26.0, 20.0), (-20.0, 20.1), (-26.0, 20.0)], -23.0),
            ] {
                let made = measure(ChannelLayout::Stereo, rate, &tones(2, rate, parts));
                assert!((made.integrated - loud).abs() < 0.1, "{rate} {parts:?}: {made:?}");
            }
            for (parts, range) in [
                (&[(-20.0, 20.0), (-30.0, 20.0)][..], 10.0),
                (&[(-20.0, 20.0), (-15.0, 20.0)], 5.0),
                (&[(-40.0, 20.0), (-20.0, 20.0)], 20.0),
                (&[(-50.0, 20.0), (-35.0, 20.0), (-20.0, 20.0), (-35.0, 20.0), (-50.0, 20.0)], 15.0),
            ] {
                let made = measure(ChannelLayout::Stereo, rate, &tones(2, rate, parts));
                assert!((made.range() - range).abs() < 0.2, "{rate} {parts:?}: {made:?}");
            }
        }
        let silent = measure(ChannelLayout::Mono, 48_000, &[0.0; 96_000]);
        assert_eq!((silent.integrated, silent.range()), (f64::NEG_INFINITY, 0.0));
    }

    #[test]
    fn a_peak_between_samples_is_found() {
        // Every sample is at 45 degrees, so none is higher than 0.707.
        let wave = |n: u32| (TAU * (f64::from(n) / 4.0 + 0.125)).sin() as f32;
        let samples: Vec<f32> = (0..48_000).map(wave).collect();
        let most = samples.iter().fold(0.0_f32, |most, s| most.max(s.abs()));
        assert!(most < 0.708);
        // The start of a wave that is cut off is a little higher.
        let made = measure(ChannelLayout::Mono, 48_000, &samples);
        assert!((-0.1..1.5).contains(&made.true_peak), "{made:?}");
        let mut smooth = samples.clone();
        for n in 0..4800 {
            let part = n as f32 / 4800.0;
            smooth[n] *= part;
            smooth[47_999 - n] *= part;
        }
        let made = measure(ChannelLayout::Mono, 48_000, &smooth);
        assert!(made.true_peak.abs() < 0.1, "{made:?}");
    }

    #[test]
    fn it_gets_as_loud_as_it_should() {
        let parts = [(-40.0, 15.0), (-20.0, 15.0), (-30.0, 15.0)];
        let samples = tones(2, 48_000, &parts);
        let target = Target { integrated: -16.0, true_peak: -1.5, is_doubled: false };
        let mut normalizer = Normalizer::new(ChannelLayout::Stereo, 48_000, target);
        let mut output = Vec::new();
        samples.chunks(3000).for_each(|block| normalizer.process(block, &mut output));
        normalizer.finish(&mut output);
        assert_eq!(output.len(), samples.len());
        let made = measure(ChannelLayout::Stereo, 48_000, &output);
        assert!((made.integrated + 16.0).abs() < 1.0, "{made:?}");
        assert!(made.true_peak < -1.4, "{made:?}");
    }
}
