//! Less steady noise, frequency by frequency: for "afftdn".
//!
//! Overlapping pieces of the sound are taken apart into frequencies. What is no
//! louder than the noise is made quieter, by the rule of Wiener, and how loud
//! the sound itself is follows from the piece before as well, as Ephraim and
//! Malah described it in 1984: that keeps the rest of the noise from ringing.

use std::collections::VecDeque;

use super::fourier::{hann, RealFft};
use super::pieces::Pieces;
use crate::avx2::{self, Kernel};

/// How many frequencies a profile of noise has numbers for.
pub const NOISE_BANDS: usize = 15;

/// Pieces that each sample is in.
const OVERLAP: usize = 4;

/// So many pieces in a row the quietest one is looked for in, to follow noise:
/// that is a second and a half. Speech has a pause in that time.
const FOLLOWED: usize = 120;

/// The middle of the quietest of so many pieces lies this much below the noise,
/// as measured with white noise.
const QUIETEST: f64 = 1.45;

/// Which part of the noise is at which frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NoiseProfile {
    /// The same everywhere.
    White,
    /// That of records.
    Vinyl,
    Shellac,
    /// In decibels at 80 Hz and at each time half as much again. Only how they
    /// differ counts.
    Bands([f64; NOISE_BANDS]),
}

/// Decibels at frequencies, of the noise of records relative to white noise.
/// These are what ffmpeg was measured to expect.
const VINYL: [(f64, f64); 14] = [
    (50.0, 16.8), (100.0, 14.8), (200.0, 10.2), (400.0, 6.1), (800.0, 3.0), (1500.0, 0.9), (2000.0, -0.3),
    (3000.0, -2.4), (4000.0, -4.3), (6000.0, -7.2), (8000.0, -9.6), (12_000.0, -12.9), (15_000.0, -14.8),
    (20_000.0, -17.2),
];
const SHELLAC: [(f64, f64); 9] = [
    (50.0, 12.6), (100.0, 9.9), (200.0, 4.8), (400.0, 0.6), (600.0, -1.2), (800.0, -2.0), (1000.0, -2.5),
    (2000.0, -3.2), (4000.0, -3.5),
];

impl NoiseProfile {
    /// How much louder than white noise it is at a frequency, in decibels.
    fn at(&self, frequency: f64) -> f64 {
        let place = frequency.max(1.0).ln();
        let along = |points: &mut dyn Iterator<Item = (f64, f64)>| {
            let mut before: Option<(f64, f64)> = None;
            for (frequency, value) in points {
                let next = (frequency.ln(), value);
                if place <= next.0 {
                    return before.map_or(value, |last| {
                        last.1 + (value - last.1) * (place - last.0) / (next.0 - last.0)
                    });
                }
                before = Some(next);
            }
            before.map_or(0.0, |last| last.1)
        };
        match self {
            NoiseProfile::White => 0.0,
            NoiseProfile::Vinyl => along(&mut VINYL.into_iter()),
            NoiseProfile::Shellac => along(&mut SHELLAC.into_iter()),
            NoiseProfile::Bands(bands) => {
                let mean = bands.iter().sum::<f64>() / NOISE_BANDS as f64;
                along(&mut bands.iter().enumerate().map(|(band, value)| (centre(band), value - mean)))
            }
        }
    }
}

/// The frequency of a band.
fn centre(band: usize) -> f64 {
    80.0 * 1.5_f64.powi(band as i32)
}

/// Whose noise is taken where channels are followed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseLink {
    /// Each has its own.
    Apart,
    Least,
    Most,
    Mean,
}

/// What a [`Denoiser`] does. Levels are in decibels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Denoising {
    /// So much quieter noise gets.
    pub reduction: f64,
    /// How loud all of the noise is, as the root of its mean square.
    pub floor: f64,
    pub profile: NoiseProfile,
    /// Whether the floor follows the quiet parts of the sound.
    pub follows: bool,
    /// For that, so much above what was found, in steps of 2 dB from 1 on.
    pub offset: f64,
    pub link: NoiseLink,
    /// Whatever is below this level is taken as noise too.
    pub residual: Option<f64>,
    /// From 0 to 1: how much the piece before counts.
    pub steadiness: f64,
    /// So many frequencies on both sides share their gain.
    pub smooth: usize,
}

/// Takes noise out of sound. What comes out is [`Self::late`] samples late.
pub struct Denoiser {
    pieces: Pieces,
    pub denoising: Denoising,
    rate: u32,
    window: Vec<f32>,
    /// What the squares of white noise as loud as 1 come to at each frequency.
    whole: f64,
    fft: RealFft,
    /// By frequency: the profile, as a factor for the power.
    profile: Vec<f32>,
    /// The frequencies of the bands, for what is measured.
    bands: Vec<(usize, usize)>,
    lanes: Vec<Lane>,
    frame: Vec<f32>,
    /// The frequencies of all channels.
    parts: Vec<[Vec<f32>; 2]>,
    gains: Vec<f32>,
}

struct Lane {
    /// How loud the sound without noise was, by frequency, as a multiple of the
    /// noise.
    last: Vec<f32>,
    /// The level of the noise in decibels.
    floor: f64,
    /// How loud the quiet part of the last pieces was.
    level: f64,
    levels: VecDeque<f64>,
    /// What a sample of the noise has come to, and of how many pieces.
    capture: Option<(Vec<f64>, u64)>,
}

impl Denoiser {
    pub fn new(channels: usize, rate: u32, denoising: Denoising) -> Self {
        // 50 ms are long enough to tell tones apart, and short enough for the
        // start of words.
        let hop = (rate as usize / 80).max(4);
        let length = OVERLAP * hop;
        let fft = RealFft::new(length.next_power_of_two().clamp(8, 1 << 17));
        // The root of the usual window, before and after.
        let window: Vec<f32> = hann(length).map(|part| part.sqrt() as f32).collect();
        let step = f64::from(rate) / fft.length() as f64;
        let bin = |frequency: f64| ((frequency / step).round() as usize).clamp(1, fft.bins());
        let edges = |band: usize| {
            let middle = centre(band);
            (bin(middle / 1.5_f64.sqrt()), bin(middle * 1.5_f64.sqrt()))
        };
        let lane = || Lane {
            last: vec![0.0; fft.bins()],
            floor: denoising.floor,
            level: f64::NAN,
            levels: VecDeque::new(),
            capture: None,
        };
        let bins = fft.bins();
        let mut denoiser = Denoiser {
            // As late as in ffmpeg, where it is no choice.
            pieces: Pieces::new((channels, channels), length, hop, OVERLAP / 2 * hop),
            denoising,
            rate,
            whole: window.iter().map(|part| f64::from(*part).powi(2)).sum(),
            window,
            profile: Vec::new(),
            bands: (0..NOISE_BANDS).map(edges).filter(|(from, to)| from < to).collect(),
            lanes: (0..channels.max(1)).map(|_| lane()).collect(),
            frame: vec![0.0; fft.length()],
            parts: vec![[vec![0.0; bins], vec![0.0; bins]]; channels.max(1)],
            gains: vec![0.0; bins],
            fft,
        };
        denoiser.set_profile();
        denoiser
    }

    fn set_profile(&mut self) {
        let step = f64::from(self.rate) / self.fft.length() as f64;
        let profile = self.denoising.profile;
        self.profile = (0..self.fft.bins())
            .map(|bin| 10_f64.powf(profile.at(bin as f64 * step) / 10.0) as f32)
            .collect();
    }

    pub fn late(&self) -> usize {
        self.pieces.late()
    }

    /// Work like this from now on.
    pub fn change(&mut self, denoising: Denoising) {
        let before = std::mem::replace(&mut self.denoising, denoising);
        if denoising.floor != before.floor {
            self.lanes.iter_mut().for_each(|lane| lane.floor = denoising.floor);
        }
        if denoising.profile != before.profile {
            self.set_profile();
        }
    }

    /// Take what comes now as a sample of the noise, or stop that and use it.
    pub fn listen(&mut self, is_on: bool) {
        let bins = self.fft.bins();
        for lane in &mut self.lanes {
            match (is_on, lane.capture.take()) {
                (true, _) => lane.capture = Some((vec![0.0; bins], 0)),
                (false, Some((powers, count))) if count > 0 => {
                    let mean = |powers: &[f64]| {
                        powers.iter().sum::<f64>() / powers.len() as f64 / count as f64 / self.whole
                    };
                    let all = mean(&powers).max(1e-20);
                    lane.floor = 10.0 * all.log10();
                    // Neighbours together, as one frequency is not steady enough.
                    for (bin, own) in self.profile.iter_mut().enumerate() {
                        let near = bin.saturating_sub(8)..(bin + 9).min(bins);
                        *own = (mean(&powers[near]) / all) as f32;
                    }
                }
                _ => {}
            }
        }
    }

    /// Append what is finished once these samples have come.
    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        self.with_pieces(|pieces, own| {
            pieces.process(samples, output, &mut |input, sums| own.work(input, sums));
        });
    }

    /// Append what is left. In all, as many samples come out as went in.
    pub fn finish(&mut self, output: &mut Vec<f32>) {
        self.with_pieces(|pieces, own| {
            pieces.finish(output, &mut |input, sums| own.work(input, sums));
        });
    }

    fn with_pieces(&mut self, go: impl FnOnce(&mut Pieces, &mut Self)) {
        let mut pieces = std::mem::replace(&mut self.pieces, Pieces::new((1, 1), 1, 1, 0));
        go(&mut pieces, self);
        self.pieces = pieces;
    }

    /// One piece of every channel.
    fn work(&mut self, input: &[Vec<f32>], sums: &mut [Vec<f32>]) {
        let length = self.window.len();
        for (waiting, [re, im]) in input.iter().zip(&mut self.parts) {
            for ((out, sample), part) in self.frame.iter_mut().zip(waiting).zip(&self.window) {
                *out = sample * part;
            }
            self.frame[length..].fill(0.0);
            self.fft.forward(&self.frame, re, im);
        }
        if self.denoising.follows {
            self.follow();
        }
        let Denoising { reduction, residual, steadiness, smooth, .. } = self.denoising;
        // Even at 1 it has to forget at some time.
        let hold = if steadiness > 0.0 { steadiness.powf(0.12).min(0.995) } else { 0.0 };
        let least = 10_f64.powf(-reduction / 20.0) as f32;
        for ((lane, [re, im]), sum) in self.lanes.iter_mut().zip(&mut self.parts).zip(sums) {
            if let Some((powers, count)) = &mut lane.capture {
                for ((sum, re), im) in powers.iter_mut().zip(&*re).zip(&*im) {
                    *sum += f64::from(re * re + im * im);
                }
                *count += 1;
            }
            let floor = lane.floor.max(residual.unwrap_or(f64::MIN));
            avx2::run(Gains {
                re,
                im,
                profile: &self.profile,
                noise: (10_f64.powf(floor / 10.0) * self.whole) as f32,
                hold: hold as f32,
                least,
                last: &mut lane.last,
                gains: &mut self.gains,
            });
            if smooth > 0 {
                even_out(&mut self.gains, smooth);
            }
            avx2::run(Apply { parts: [&mut *re, &mut *im], gains: &self.gains });
            self.fft.inverse(re, im, &mut self.frame);
            // The squares of the windows add up to the other half of this.
            let scale = 2.0 / OVERLAP as f32;
            avx2::run(AddUp { sum, samples: &self.frame, window: &self.window, scale });
        }
    }

    /// Find out how loud the noise is by now.
    fn follow(&mut self) {
        for (lane, [re, im]) in self.lanes.iter_mut().zip(&self.parts) {
            // The level in each band, relative to the profile. Tones are in some of
            // them only, so one of the lower ones stands for the noise.
            let mut levels: Vec<f64> = Vec::with_capacity(NOISE_BANDS);
            for &(from, to) in &self.bands {
                let bins = re[from..to].iter().zip(&im[from..to]).zip(&self.profile[from..to]);
                let sum: f64 = bins.map(|((re, im), own)| f64::from((re * re + im * im) / own)).sum();
                levels.push(sum / (to - from) as f64 / self.whole);
            }
            levels.sort_by(f64::total_cmp);
            let level = levels.get(levels.len() / 3).copied().unwrap_or(0.0);
            if level < 1e-12 {
                // Silence says nothing about the noise.
                continue;
            }
            lane.level = if lane.level.is_nan() { level } else { lane.level * 0.8 + level * 0.2 };
            lane.levels.push_back(lane.level);
            if lane.levels.len() > FOLLOWED {
                lane.levels.pop_front();
            }
            let quietest = lane.levels.iter().copied().fold(f64::INFINITY, f64::min);
            let found = 10.0 * (quietest * QUIETEST).log10() + 2.0 * (self.denoising.offset - 1.0);
            // Not in one step, as that would be heard.
            lane.floor += (found.clamp(-90.0, -15.0) - lane.floor) * 0.1;
        }
        let floors = self.lanes.iter().map(|lane| lane.floor);
        let all = match self.denoising.link {
            NoiseLink::Apart => return,
            NoiseLink::Least => floors.fold(f64::INFINITY, f64::min),
            NoiseLink::Most => floors.fold(f64::NEG_INFINITY, f64::max),
            NoiseLink::Mean => floors.sum::<f64>() / self.lanes.len() as f64,
        };
        self.lanes.iter_mut().for_each(|lane| lane.floor = all);
    }
}

/// Each gets the mean of itself and of so many on both sides.
fn even_out(gains: &mut [f32], around: usize) {
    let mut sums = Vec::with_capacity(gains.len() + 1);
    sums.push(0.0_f64);
    let mut sum = 0.0;
    for gain in &*gains {
        sum += f64::from(*gain);
        sums.push(sum);
    }
    let all = gains.len();
    for (at, gain) in gains.iter_mut().enumerate() {
        let (from, to) = (at.saturating_sub(around), (at + around + 1).min(all));
        *gain = ((sums[to] - sums[from]) / (to - from) as f64) as f32;
    }
}

/// Multiplies all frequencies by their gains.
struct Apply<'a> {
    parts: [&'a mut [f32]; 2],
    gains: &'a [f32],
}

impl Kernel for Apply<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for part in self.parts {
            part.iter_mut().zip(self.gains).for_each(|(part, gain)| *part *= gain);
        }
    }
}

/// Adds a piece, multiplied by its window, to those before it.
struct AddUp<'a> {
    sum: &'a mut [f32],
    samples: &'a [f32],
    window: &'a [f32],
    scale: f32,
}

impl Kernel for AddUp<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let parts = self.samples.iter().zip(self.window);
        for (sum, (sample, part)) in self.sum.iter_mut().zip(parts) {
            *sum += sample * part * self.scale;
        }
    }
}

/// How much of each frequency stays.
struct Gains<'a> {
    re: &'a [f32],
    im: &'a [f32],
    profile: &'a [f32],
    noise: f32,
    hold: f32,
    least: f32,
    last: &'a mut [f32],
    gains: &'a mut [f32],
}

impl Kernel for Gains<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Gains { re, im, profile, noise, hold, least, last, gains } = self;
        let noise = noise.max(1e-24);
        let bins = re.iter().zip(im).zip(profile);
        for (((re, im), own), (last, gain)) in bins.zip(last.iter_mut().zip(gains)) {
            // How much louder than the noise all of it is, and how much louder the
            // sound in it seems to be.
            let all = (re * re + im * im) / (noise * own);
            let sound = hold * *last + (1.0 - hold) * (all - 1.0).max(0.0);
            let part = sound / (1.0 + sound);
            *last = part * part * all;
            *gain = part.max(least);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: Denoising = Denoising {
        reduction: 20.0,
        floor: -40.0,
        profile: NoiseProfile::White,
        follows: false,
        offset: 1.0,
        link: NoiseLink::Least,
        residual: None,
        steadiness: 0.5,
        smooth: 0,
    };
    const RATE: u32 = 16_000;

    /// White noise of 1% of full scale, which is -40 dB, for each of the channels.
    fn noise(count: usize) -> Vec<f32> {
        let mut state = 1_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 8) / f64::from(1 << 24)
        };
        // The sum of twelve is nearly a bell curve with a width of 1.
        (0..count).map(|_| (((0..12).map(|_| next()).sum::<f64>() - 6.0) * 0.01) as f32).collect()
    }

    fn level(samples: &[f32]) -> f64 {
        let sum: f64 = samples.iter().map(|sample| f64::from(*sample).powi(2)).sum();
        10.0 * (sum / samples.len() as f64).log10()
    }

    fn run(denoiser: &mut Denoiser, samples: &[f32]) -> Vec<f32> {
        let mut made = Vec::new();
        samples.chunks(700).for_each(|part| denoiser.process(part, &mut made));
        denoiser.finish(&mut made);
        assert_eq!(made.len(), samples.len());
        made
    }

    #[test]
    fn noise_goes_and_a_tone_stays() {
        let noise = noise(32_000);
        let made = run(&mut Denoiser::new(1, RATE, PLAIN), &noise);
        assert!(level(&made[8000..]) < -52.0, "{}", level(&made[8000..]));
        let tone = |n: usize| (n as f32 * 0.3).sin() * 0.3;
        let heard: Vec<f32> = noise.iter().enumerate().map(|(n, sample)| sample + tone(n)).collect();
        let mut denoiser = Denoiser::new(1, RATE, PLAIN);
        let late = denoiser.late();
        assert_eq!(late, 400);
        let made = run(&mut denoiser, &heard);
        let rest: Vec<f32> = (8000..32_000).map(|n| made[n] - tone(n - late)).collect();
        assert!(level(&rest) < -50.0, "{}", level(&rest));
    }

    #[test]
    fn the_floor_is_found_when_it_is_not_told() {
        let noise = noise(80_000);
        let quiet = Denoising { floor: -70.0, ..PLAIN };
        let end = |made: Vec<f32>| level(&made[60_000..]);
        assert!(end(run(&mut Denoiser::new(1, RATE, quiet), &noise)) > -41.0);
        let mut denoiser = Denoiser::new(1, RATE, Denoising { follows: true, ..quiet });
        let made = end(run(&mut denoiser, &noise));
        assert!(made < -50.0, "{made}");
        assert!((denoiser.lanes[0].floor + 40.0).abs() < 1.5, "{}", denoiser.lanes[0].floor);
        // A sample of the noise tells it too, and which frequencies it has.
        let mut denoiser = Denoiser::new(1, RATE, quiet);
        denoiser.listen(true);
        run(&mut denoiser, &noise[..16_000]);
        denoiser.listen(false);
        assert!((denoiser.lanes[0].floor + 40.0).abs() < 0.5, "{}", denoiser.lanes[0].floor);
        assert!(end(run(&mut denoiser, &noise)) < -50.0);
    }

    #[test]
    fn profiles_have_the_shape_that_they_are_given() {
        let mut bands = [0.0; NOISE_BANDS];
        bands[4] = 15.0;
        let own = NoiseProfile::Bands(bands);
        for (profile, frequency, decibels) in [
            (NoiseProfile::White, 1000.0, 0.0),
            (NoiseProfile::Vinyl, 50.0, 16.8),
            (NoiseProfile::Vinyl, 30.0, 16.8),
            (NoiseProfile::Vinyl, 8000.0, -9.6),
            (NoiseProfile::Shellac, 20_000.0, -3.5),
            (own, 405.0, 14.0),
            (own, 80.0, -1.0),
        ] {
            let made = profile.at(frequency);
            assert!((made - decibels).abs() < 0.01, "{profile:?} at {frequency}: {made}");
        }
    }

    #[test]
    fn channels_share_a_floor_if_they_should() {
        let one = noise(64_000);
        let both: Vec<f32> = one.iter().flat_map(|sample| [*sample, sample * 0.1]).collect();
        for (link, wanted) in [
            (NoiseLink::Apart, [-40.0, -60.0]),
            (NoiseLink::Least, [-60.0, -60.0]),
            (NoiseLink::Most, [-40.0, -40.0]),
            (NoiseLink::Mean, [-50.0, -50.0]),
        ] {
            let denoising = Denoising { follows: true, link, floor: -50.0, ..PLAIN };
            let mut denoiser = Denoiser::new(2, RATE, denoising);
            run(&mut denoiser, &both);
            for (lane, wanted) in denoiser.lanes.iter().zip(wanted) {
                assert!((lane.floor - wanted).abs() < 2.5, "{link:?}: {}, not {wanted}", lane.floor);
            }
        }
    }

    #[test]
    fn neighbours_share_their_gains() {
        let mut gains = [0.0, 0.0, 3.0, 0.0, 0.0, 0.0];
        even_out(&mut gains, 1);
        assert_eq!(gains, [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
    }
}
