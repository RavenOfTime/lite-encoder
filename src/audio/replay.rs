//! How much louder or quieter a piece of music has to be played to be as loud as
//! others: the first ReplayGain, by D. Robinson (2001).

use super::convolve::Convolver;
use super::equalize::{curve_answer, Taper};

/// How much each frequency counts, in decibels, from 20 Hz up in sixths of an
/// octave. The proposal has filters that come close to how people hear music that
/// is about as loud as a concert; this is what ffmpeg was measured to do with them.
const WEIGHTS: [f64; 61] = [
    -19.96, -17.55, -15.43, -13.7, -11.72, -9.57, -7.94, -5.65, -3.93, -1.78, 0.16, 1.97, 3.78,
    5.61, 7.36, 9.01, 10.42, 11.62, 12.53, 13.3, 13.88, 14.28, 14.53, 14.69, 14.74, 14.79, 14.83,
    14.81, 14.77, 14.7, 14.62, 14.53, 14.42, 14.29, 14.14, 14.01, 13.98, 14.15, 14.62, 15.46, 16.61,
    17.9, 19.22, 20.44, 21.4, 21.86, 21.5, 20.21, 18.09, 15.22, 11.68, 8.33, 6.66, 6.77, 6.54, 1.47,
    -5.02, -12.35, -18.9, -23.51, -31.36,
];

/// How far the gain goes up for music that is next to silent.
const MOST: f64 = 64.0;

/// Listens to music and says what gain it needs.
pub struct ReplayGain {
    channels: usize,
    ear: Convolver,
    /// How many samples of all channels the filter is late by, and how many of them
    /// are still to come. They are not counted.
    delay: usize,
    late: usize,
    /// How many of all channels make a block of 50 ms.
    block: usize,
    /// The sum of the squares of the block so far, and how many samples it has.
    sum: f64,
    filled: usize,
    /// The mean power of each block, over all channels together.
    powers: Vec<f32>,
    peak: f32,
    heard: Vec<f32>,
}

impl ReplayGain {
    pub fn new(channels: usize, rate: u32) -> Self {
        let weight = |frequency: f64| {
            let place = (6.0 * (frequency / 20.0).log2()).clamp(-12.0, 60.0);
            let (from, part) = (place.max(0.0).floor().min(59.0) as usize, place.fract().max(0.0));
            // Below the table it falls on, by 2 dB for each step.
            let below = 2.0 * place.min(0.0);
            let part = if place >= 60.0 { 1.0 } else { part };
            let level = WEIGHTS[from] + (WEIGHTS[from + 1] - WEIGHTS[from]) * part + below;
            10.0_f64.powf(level / 20.0)
        };
        // Long enough for the lowest frequencies that count.
        let delay = (rate as usize / 12).min(8000);
        let answer = curve_answer(rate, delay, 5.0, Taper::NAMES[1].1, weight).unwrap_or(vec![1.0]);
        ReplayGain {
            channels,
            delay: answer.len() / 2 * channels,
            late: answer.len() / 2 * channels,
            ear: Convolver::new(&vec![answer; channels]),
            block: (rate as usize / 20).max(1) * channels,
            sum: 0.0,
            filled: 0,
            powers: Vec::new(),
            peak: 0.0,
            heard: Vec::new(),
        }
    }

    /// The next samples of all channels in turn.
    pub fn hear(&mut self, samples: &[f32]) {
        self.peak = samples.iter().fold(self.peak, |most, sample| most.max(sample.abs()));
        self.heard.clear();
        self.ear.process(samples, &mut self.heard);
        self.count();
    }

    fn count(&mut self) {
        let skipped = self.late.min(self.heard.len());
        self.late -= skipped;
        // It is given back afterwards, for the next samples.
        let heard = std::mem::take(&mut self.heard);
        let mut rest = &heard[skipped..];
        while !rest.is_empty() {
            let (now, later) = rest.split_at((self.block - self.filled).min(rest.len()));
            rest = later;
            self.sum += now.iter().map(|sample| f64::from(*sample).powi(2)).sum::<f64>();
            self.filled += now.len();
            if self.filled == self.block {
                self.end_block();
            }
        }
        self.heard = heard;
    }

    fn end_block(&mut self) {
        let count = (self.filled / self.channels).max(1);
        self.powers.push((std::mem::take(&mut self.sum) / count as f64) as f32);
        self.filled = 0;
    }

    /// There is no more music: the gain in decibels, and the highest sample.
    pub fn finish(&mut self) -> (f64, f32) {
        // The filter still has as much as it is late.
        self.heard.clear();
        self.ear.process(&vec![0.0; self.delay], &mut self.heard);
        self.ear.finish(&mut self.heard);
        self.count();
        if self.filled > 0 {
            self.end_block();
        }
        // One block in twenty is louder than what counts.
        self.powers.sort_unstable_by(f32::total_cmp);
        let above = self.powers.len().div_ceil(20);
        let power = self.powers.len().checked_sub(above).and_then(|at| self.powers.get(at));
        let gain = -10.0 * f64::from(power.copied().unwrap_or(0.0)).log10();
        (gain.min(MOST), self.peak)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn gain(rate: u32, channels: usize, sample: impl Fn(f64) -> f64) -> (f64, f32) {
        let mut meter = ReplayGain::new(channels, rate);
        let own = |n: u32| std::iter::repeat_n(sample(f64::from(n) / f64::from(rate)) as f32, channels);
        let samples: Vec<f32> = (0..2 * rate).flat_map(own).collect();
        samples.chunks(1000 * channels).for_each(|part| meter.hear(part));
        meter.finish()
    }

    /// What ffmpeg was measured to say about tones of half the height.
    #[test]
    fn tones_get_the_gain_that_ffmpeg_gives() {
        for (rate, frequency, wanted) in [
            (44_100, 100.0, 1.82),
            (44_100, 1000.0, -5.12),
            (48_000, 3150.0, -12.14),
            (48_000, 8000.0, 2.18),
            (8000, 1000.0, -5.12),
        ] {
            let tone = |time: f64| 0.5 * (TAU * frequency * time).sin();
            let (own, peak) = gain(rate, 1, tone);
            assert!((own - wanted).abs() < 0.2, "{frequency} Hz at {rate}: {own}");
            // The samples of the highest tone miss its peak.
            assert!((0.43..=0.5).contains(&peak), "{peak}");
            assert!((gain(rate, 2, tone).0 - own + 3.01).abs() < 0.01);
        }
        assert_eq!(gain(48_000, 1, |_| 0.0), (64.0, 0.0));
        // As loud as the loudest twentieth.
        for (share, wanted) in [(0.02, 14.88), (0.07, -5.12)] {
            let part = |time: f64| if time < 2.0 * share { 0.5 } else { 0.05 };
            let (own, _) = gain(44_100, 1, |time| part(time) * (TAU * 1000.0 * time).sin());
            assert!((own - wanted).abs() < 0.2, "{share}: {own}");
        }
    }
}
