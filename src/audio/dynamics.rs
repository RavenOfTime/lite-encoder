//! Filters whose gain follows how loud the sound is.

use std::collections::VecDeque;
use std::f64::consts::PI;

use super::loudness::TruePeaks;

/// Keeps sound below a limit. The gain goes down before a peak comes, so that
/// there is no step, and nothing ever gets past the limit.
pub struct Limiter {
    channels: usize,
    limit: f64,
    /// So many samples before a peak the gain starts to go down.
    ahead: usize,
    /// How much of the way back to 1 the gain keeps at each sample.
    hold: f64,
    /// Those that have not gone out.
    waiting: VecDeque<f32>,
    /// The samples of the last while that need a gain lower than all after them.
    least: VecDeque<(u64, f64)>,
    count: u64,
    /// The gain before it is smoothed, now and for the last samples, and the sum
    /// of those.
    gain: f64,
    gains: VecDeque<f64>,
    sum: f64,
    true_peaks: Option<TruePeaks>,
    peaks: Vec<f32>,
}

impl Limiter {
    /// `attack` and `release` are in seconds.
    pub fn new(channels: usize, rate: u32, limit: f64, attack: f64, release: f64) -> Self {
        let ahead = (attack * f64::from(rate)).round().max(1.0) as usize;
        Limiter {
            channels: channels.max(1),
            limit,
            ahead,
            hold: (-1.0 / (release * f64::from(rate)).max(1.0)).exp(),
            waiting: VecDeque::new(),
            least: VecDeque::new(),
            count: 0,
            gain: 1.0,
            gains: VecDeque::from(vec![1.0; ahead + 1]),
            sum: (ahead + 1) as f64,
            true_peaks: None,
            peaks: Vec::new(),
        }
    }

    /// Keeps the wave between the samples below the limit as well.
    pub(super) fn for_true_peak(channels: usize, rate: u32, limit: f64) -> Self {
        let limiter = Limiter::new(channels, rate, limit * 0.995, 0.005, 0.1);
        Limiter { true_peaks: Some(TruePeaks::new(channels, rate)), ..limiter }
    }

    /// How many samples late the output is.
    fn late(&self) -> usize {
        self.ahead + self.true_peaks.as_ref().map_or(0, |_| TruePeaks::LATE)
    }

    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        self.peaks.clear();
        match &mut self.true_peaks {
            Some(true_peaks) => true_peaks.find(samples, &mut self.peaks),
            None => self.peaks.extend(
                samples
                    .chunks_exact(self.channels)
                    .map(|frame| frame.iter().fold(0.0_f32, |most, sample| most.max(sample.abs()))),
            ),
        }
        self.waiting.extend(samples);
        for peak in std::mem::take(&mut self.peaks) {
            let need = (self.limit / f64::from(peak).max(1e-30)).min(1.0);
            // The lowest of the last few.
            while self.least.back().is_some_and(|(_, other)| *other >= need) {
                self.least.pop_back();
            }
            self.least.push_back((self.count, need));
            if self.least.front().is_some_and(|(at, _)| at + (self.ahead as u64) < self.count) {
                self.least.pop_front();
            }
            self.count += 1;
            let least = self.least.front().map_or(1.0, |(_, need)| *need);
            self.gain = least.min(least + (self.gain - least) * self.hold);
            // Their mean is not above any of those that the oldest sample needs.
            self.gains.push_back(self.gain);
            self.sum += self.gain - self.gains.pop_front().unwrap_or(1.0);
            if self.count > self.late() as u64 {
                let gain = (self.sum / (self.ahead + 1) as f64).min(1.0) as f32;
                output.extend(self.waiting.drain(..self.channels).map(|sample| sample * gain));
            }
        }
    }

    /// Append what is left. In all, as many samples go out as came in.
    pub fn finish(&mut self, output: &mut Vec<f32>) {
        let left = output.len() + self.waiting.len();
        let silence = vec![0.0; self.late() * self.channels];
        self.process(&silence, output);
        output.truncate(left);
        self.waiting.clear();
    }
}

/// What a [`Compressor`] does. Levels are parts of full scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Compression {
    /// Above this level the sound gets quieter, or below it if `is_upward`.
    pub threshold: f64,
    pub is_upward: bool,
    /// So many decibels in are one out.
    pub ratio: f64,
    /// Around the threshold the ratio sets in gradually, from the threshold
    /// divided by the root of this to the threshold times that.
    pub knee: f64,
    /// In seconds.
    pub attack: f64,
    pub release: f64,
    /// Whether all channels together count, and not the loudest one.
    pub is_mean: bool,
    /// Whether the power counts, and not the level.
    pub is_power: bool,
}

/// Hears how loud sound is by now: one number for all channels, which follows
/// them with some delay.
struct Ear {
    is_mean: bool,
    is_power: bool,
    /// How much of a new level counts at once while it goes up, and down.
    speed: [f64; 2],
    level: f64,
}

impl Ear {
    /// The times are in seconds.
    fn new(rate: u32, [attack, release]: [f64; 2], is_mean: bool, is_power: bool) -> Self {
        // So that most of the way is gone after the time that was asked for.
        let speed = |time: f64| (4.0 / (time * f64::from(rate)).max(1e-9)).min(1.0);
        Ear { is_mean, is_power, speed: [speed(attack), speed(release)], level: 0.0 }
    }

    /// The level, or the power if that is what counts, with one more sample of
    /// all channels.
    fn hear(&mut self, frame: &[f32]) -> f64 {
        let levels = frame.iter().map(|sample| f64::from(sample.abs()));
        let mut level = match self.is_mean {
            true => levels.sum::<f64>() / frame.len() as f64,
            false => levels.fold(0.0, f64::max),
        };
        if self.is_power {
            level *= level;
        }
        let speed = self.speed[usize::from(level < self.level)];
        self.level += (level - self.level) * speed;
        if self.level < 1e-30 {
            self.level = 0.0;
        }
        self.level
    }
}

/// What a filter listens to that changes the gain of some sound: that sound
/// itself, or another one that goes on at the same time.
#[derive(Debug, Clone, Copy)]
pub enum Heard<'a> {
    Itself,
    /// Its samples and how many channels it has.
    Other(&'a [f32], usize),
}

/// Goes through sound frame by frame, next to what is heard with it, and
/// multiplies each frame by what `gain` says.
fn follow(ear: &mut Ear, channels: usize, samples: &mut [f32], heard: Heard, gain: impl Fn(f64) -> f64) {
    let change = |frame: &mut [f32], level: f64| {
        let gain = gain(level);
        frame.iter_mut().for_each(|sample| *sample = (f64::from(*sample) * gain) as f32);
    };
    match heard {
        Heard::Itself => samples.chunks_exact_mut(channels).for_each(|frame| {
            let level = ear.hear(frame);
            change(frame, level);
        }),
        Heard::Other(others, wide) => {
            for (frame, other) in samples.chunks_exact_mut(channels).zip(others.chunks_exact(wide.max(1))) {
                let level = ear.hear(other);
                change(frame, level);
            }
        }
    }
}

/// Makes loud sound less loud by a part.
pub struct Compressor {
    compression: Compression,
    channels: usize,
    ear: Ear,
}

impl Compressor {
    pub fn new(channels: usize, rate: u32, compression: Compression) -> Self {
        let Compression { attack, release, is_mean, is_power, .. } = compression;
        Compressor {
            compression,
            channels: channels.max(1),
            ear: Ear::new(rate, [attack, release], is_mean, is_power),
        }
    }

    /// What sound of a level is multiplied by.
    pub fn gain(&self, level: f64) -> f64 {
        self.compression.gain(level)
    }

    /// The next samples. `mix` of what comes out is compressed, and the rest is
    /// as it was. `louder` goes on top of the compressed part.
    pub fn process(&mut self, samples: &mut [f32], louder: f64, mix: f64) {
        self.process_by(samples, Heard::Itself, louder, mix);
    }

    /// The same, where something else can say how loud it is.
    pub fn process_by(&mut self, samples: &mut [f32], heard: Heard, louder: f64, mix: f64) {
        let compression = self.compression;
        follow(&mut self.ear, self.channels, samples, heard, |level| {
            let level = if compression.is_power { level.sqrt() } else { level };
            1.0 - mix + compression.gain(level) * louder * mix
        });
    }
}

impl Compression {
    /// What sound of a level is multiplied by.
    pub fn gain(&self, level: f64) -> f64 {
        // Upside down for the other direction.
        let sign = if self.is_upward { -1.0 } else { 1.0 };
        let edge = self.threshold * self.knee.powf(-0.5 * sign);
        if level <= 0.0 || sign * level <= sign * edge {
            return 1.0;
        }
        let over = bent(sign * (level / self.threshold).ln(), self.knee.ln());
        (sign * over * (1.0 / self.ratio - 1.0)).exp()
    }
}

/// So far above a threshold, where that counts from it on, and less around it. All
/// are logarithms, and the knee is as wide as `knee`.
fn bent(over: f64, knee: f64) -> f64 {
    let half = knee / 2.0;
    if over <= -half {
        0.0
    } else if over >= half {
        over
    } else {
        (over + half) * (over + half) / (4.0 * half)
    }
}

/// What a [`Gate`] does. Levels are parts of full scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gating {
    /// Below this level the sound gets quieter, or louder above it if
    /// `is_upward`.
    pub threshold: f64,
    pub is_upward: bool,
    /// One decibel less becomes so many.
    pub ratio: f64,
    /// It gets no quieter than by this factor.
    pub least: f64,
    /// As in [`Compression`].
    pub knee: f64,
    pub attack: f64,
    pub release: f64,
    pub is_mean: bool,
    pub is_power: bool,
}

impl Gating {
    /// What sound is multiplied by. Where the power counts, `level` is the power,
    /// and a decibel of it is as much as one of the level: twice as steep. That
    /// is how ffmpeg was measured to do it.
    fn gain(&self, level: f64) -> f64 {
        if level <= 0.0 {
            return if self.is_upward { 1.0 } else { self.least };
        }
        let threshold = if self.is_power { self.threshold * self.threshold } else { self.threshold };
        let sign = if self.is_upward { 1.0 } else { -1.0 };
        let edge = threshold * self.knee.sqrt().powf(-sign);
        if sign * level <= sign * edge {
            return 1.0;
        }
        let over = sign * bent(sign * (level / threshold.max(1e-30)).ln(), self.knee.ln());
        let gain = (over * (self.ratio - 1.0)).exp();
        if self.is_upward { gain } else { gain.max(self.least) }
    }
}

/// Makes quiet sound quieter still, so that nothing is heard between what
/// should be.
pub struct Gate {
    gating: Gating,
    channels: usize,
    ear: Ear,
}

impl Gate {
    pub fn new(channels: usize, rate: u32, gating: Gating) -> Self {
        let Gating { attack, release, is_mean, is_power, .. } = gating;
        let ear = Ear::new(rate, [attack, release], is_mean, is_power);
        Gate { gating, channels: channels.max(1), ear }
    }

    pub fn process(&mut self, samples: &mut [f32], heard: Heard, louder: f64) {
        let gating = self.gating;
        follow(&mut self.ear, self.channels, samples, heard, |level| gating.gain(level) * louder);
    }
}

/// What a [`Leveller`] does. Levels are parts of full scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Levelling {
    /// How long a piece is that gets a gain of its own, in samples.
    pub frame: usize,
    /// So many pieces around one decide on its gain. It is an odd number.
    pub around: usize,
    /// How high the highest sample of a piece should be.
    pub peak: f64,
    /// No piece gets louder by more than this factor.
    pub most: f64,
    /// How high the root of the mean power may be. 0 stands for any height.
    pub power: f64,
    /// Whether all channels get the same gain.
    pub is_coupled: bool,
    /// What is before the start and behind the end: the same as next to it, or
    /// sound that needs no gain.
    pub is_even: bool,
    /// Pieces whose highest sample is below this keep the gain of the last one.
    pub least: f64,
}

/// Makes quiet parts louder, piece by piece, without changing how loud things
/// next to each other are.
///
/// Each piece has a gain up to which nothing in it is too loud. The least of
/// those around it is what it could have, and the mean of these, weighted by how
/// far away they are, is what it gets.
pub struct Leveller {
    levelling: Levelling,
    channels: usize,
    /// How much each of the pieces around one counts.
    weights: Vec<f64>,
    /// The pieces that have not gone out, and one that is not complete.
    waiting: VecDeque<Vec<f32>>,
    current: Vec<f32>,
    /// By lanes: one for all channels, or one for each.
    lanes: Vec<Lane>,
}

#[derive(Default)]
struct Lane {
    /// The gains that the next pieces could have, and before them some of those
    /// that have gone out.
    gains: VecDeque<f64>,
    leasts: VecDeque<f64>,
    last: f64,
    /// Where the last piece ended.
    now: f64,
    is_started: bool,
}

/// Like the smaller one of two numbers, without a corner where they meet.
fn soft_limit(value: f64, limit: f64) -> f64 {
    // The area below the bell curve.
    let x = PI.sqrt() / 2.0 * value / limit;
    let step = x.min(6.0) / 64.0;
    let mut sum = 0.0;
    for n in 0..=64 {
        let at = f64::from(n) * step;
        let weight = if n == 0 || n == 64 { 1.0 } else if n % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * (-at * at).exp();
    }
    limit * (2.0 / PI.sqrt() * sum * step / 3.0).min(1.0)
}

impl Leveller {
    pub fn new(channels: usize, levelling: Levelling) -> Self {
        let around = levelling.around | 1;
        let half = (around / 2) as f64;
        let spread = (half / 3.0).max(1e-3);
        let weight = |n: usize| (-((n as f64 - half) / spread).powi(2) / 2.0).exp();
        let weights: Vec<f64> = (0..around).map(weight).collect();
        let sum: f64 = weights.iter().sum();
        let channels = channels.max(1);
        let lanes = if levelling.is_coupled { 1 } else { channels };
        Leveller {
            levelling: Levelling { around, frame: levelling.frame.max(1), ..levelling },
            channels,
            weights: weights.iter().map(|weight| weight / sum).collect(),
            waiting: VecDeque::new(),
            current: Vec::new(),
            lanes: (0..lanes).map(|_| Lane { last: 1.0, ..Lane::default() }).collect(),
        }
    }

    pub fn process(&mut self, mut samples: &[f32], output: &mut Vec<f32>) {
        let size = self.levelling.frame * self.channels;
        while !samples.is_empty() {
            let (now, later) = samples.split_at(samples.len().min(size - self.current.len()));
            self.current.extend_from_slice(now);
            samples = later;
            if self.current.len() == size {
                self.piece(output);
            }
        }
    }

    pub fn finish(&mut self, output: &mut Vec<f32>) {
        if !self.current.is_empty() {
            self.piece(output);
        }
        // What is behind the end.
        while !self.waiting.is_empty() {
            for at in 0..self.lanes.len() {
                let gain = if self.levelling.is_even { self.lanes[at].last } else { 1.0 };
                self.see(at, gain);
            }
            self.give(output);
        }
    }

    /// One more piece is complete.
    fn piece(&mut self, output: &mut Vec<f32>) {
        let samples = std::mem::take(&mut self.current);
        let Levelling { peak, most, power, least, .. } = self.levelling;
        let lanes = self.lanes.len();
        for at in 0..lanes {
            let lane = samples.iter().skip(at).step_by(lanes).map(|sample| f64::from(sample.abs()));
            let highest = lane.clone().fold(0.0, f64::max);
            let count = (samples.len() / lanes).max(1) as f64;
            let mean = (lane.map(|level| level * level).sum::<f64>() / count).sqrt();
            let mut gain = peak / highest.max(1e-9);
            if power > 0.0 {
                gain = gain.min(power / mean.max(1e-9));
            }
            let gain = if highest < least { self.lanes[at].last } else { soft_limit(gain, most) };
            self.lanes[at].last = gain;
            self.see(at, gain);
        }
        self.waiting.push_back(samples);
        self.give(output);
    }

    /// The next gain that a piece could have by itself.
    fn see(&mut self, at: usize, gain: f64) {
        let around = self.levelling.around;
        let lane = &mut self.lanes[at];
        if !lane.is_started {
            lane.is_started = true;
            let before = if self.levelling.is_even { gain } else { 1.0 };
            lane.gains.extend(std::iter::repeat_n(before, around / 2));
            lane.leasts.extend(std::iter::repeat_n(before, around / 2));
            lane.now = before;
        }
        lane.gains.push_back(gain);
        if lane.gains.len() == around {
            lane.leasts.push_back(lane.gains.iter().copied().fold(f64::INFINITY, f64::min));
            lane.gains.pop_front();
        }
    }

    /// Let those pieces go of which enough around them is known.
    fn give(&mut self, output: &mut Vec<f32>) {
        let around = self.levelling.around;
        while self.lanes.iter().all(|lane| lane.leasts.len() >= around) {
            let Some(mut samples) = self.waiting.pop_front() else {
                return;
            };
            let count = (samples.len() / self.channels) as f64;
            let lanes = self.lanes.len();
            for (at, lane) in self.lanes.iter_mut().enumerate() {
                let next: f64 =
                    lane.leasts.iter().zip(&self.weights).map(|(gain, weight)| gain * weight).sum();
                lane.leasts.pop_front();
                let (from, step) = (lane.now, (next - lane.now) / count);
                for (n, frame) in samples.chunks_exact_mut(self.channels).enumerate() {
                    let gain = from + step * (n + 1) as f64;
                    let own = frame.iter_mut().skip(at).step_by(lanes);
                    own.for_each(|sample| *sample = (f64::from(*sample) * gain) as f32);
                }
                lane.now = next;
            }
            output.append(&mut samples);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_gets_past_the_limit_and_quiet_sound_stays() {
        let mut state = 7_u32;
        let samples: Vec<f32> = (0..40_000)
            .map(|n| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let loud = if (10_000..30_000).contains(&n) { 2.0 } else { 0.4 };
                (state as f32 / u32::MAX as f32 - 0.5) * loud
            })
            .collect();
        let mut limiter = Limiter::new(2, 48_000, 0.5, 0.005, 0.01);
        let mut output = Vec::new();
        samples.chunks(334).for_each(|block| limiter.process(block, &mut output));
        limiter.finish(&mut output);
        assert_eq!(output.len(), samples.len());
        assert!(output.iter().all(|sample| sample.abs() <= 0.5));
        assert!(output.iter().fold(0.0_f32, |most, s| most.max(s.abs())) > 0.45);
        let same = output[..9000].iter().zip(&samples).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(same, "the quiet part has changed");
    }

    #[test]
    fn a_compressor_has_the_ratio_it_should() {
        let compression = Compression {
            threshold: 0.1,
            is_upward: false,
            ratio: 4.0,
            knee: 1.0001,
            attack: 0.005,
            release: 0.05,
            is_mean: false,
            is_power: false,
        };
        let compressor = Compressor::new(1, 48_000, compression);
        // 20 dB above the threshold is 5 dB above it.
        assert!((20.0 * compressor.gain(1.0).log10() + 15.0).abs() < 0.01);
        assert_eq!(compressor.gain(0.05), 1.0);
        let upward = Compression { is_upward: true, ..compression };
        let compressor = Compressor::new(1, 48_000, upward);
        assert!((20.0 * compressor.gain(0.01).log10() - 15.0).abs() < 0.01);
        assert_eq!(compressor.gain(0.5), 1.0);

        let mut compressor = Compressor::new(1, 48_000, compression);
        let mut samples = vec![1.0; 48_000];
        compressor.process(&mut samples, 2.0, 1.0);
        assert!(samples[0] > 1.5 && (samples[47_999] - 0.3557).abs() < 0.001);
    }
    #[test]
    fn quiet_parts_get_louder_and_loud_ones_stay() {
        let levelling = Levelling {
            frame: 1000,
            around: 5,
            peak: 0.9,
            most: 10.0,
            power: 0.0,
            is_coupled: true,
            is_even: true,
            least: 0.0,
        };
        let wave = |n: usize| {
            let level = if n < 20_000 { 0.09 } else { 0.9 };
            level * (n as f32 * 0.3).sin()
        };
        let samples: Vec<f32> = (0..40_500).flat_map(|n| [wave(n), wave(n) * 0.5]).collect();
        let mut leveller = Leveller::new(2, levelling);
        let mut output = Vec::new();
        samples.chunks(774).for_each(|block| leveller.process(block, &mut output));
        leveller.finish(&mut output);
        assert_eq!(output.len(), samples.len());
        let gain = |from: usize| {
            let most = |samples: &[f32]| {
                samples[2 * from..2 * from + 200].iter().fold(0.0_f32, |most, s| most.max(s.abs()))
            };
            most(&output) / most(&samples)
        };
        // 10 times is as much as it may be, and it gets there softly.
        assert!((7.0..9.0).contains(&gain(5000)), "{}", gain(5000));
        assert!((0.95..1.01).contains(&gain(30_000)), "{}", gain(30_000));
        let highest = output.iter().fold(0.0_f32, |most, sample| most.max(sample.abs()));
        assert!(highest < 0.95, "{highest}");
        assert!((soft_limit(0.1, 10.0) - 0.1).abs() < 1e-3);
        assert!((soft_limit(1e6, 10.0) - 10.0).abs() < 1e-3);
    }

    const GATE: Gating = Gating {
        threshold: 0.1,
        is_upward: false,
        ratio: 2.0,
        least: 0.01,
        knee: 1.0,
        attack: 0.001,
        release: 0.001,
        is_mean: true,
        is_power: false,
    };

    /// The gain that a gate gives to sound of a level that stays the same.
    fn gated(gating: Gating, level: f32) -> f32 {
        let mut samples = vec![level; 2000];
        Gate::new(1, 48_000, gating).process(&mut samples, Heard::Itself, 1.0);
        samples[1999] / level
    }

    #[test]
    fn a_gate_shuts_below_its_threshold() {
        for (gating, level, wanted) in [
            (GATE, 0.2, 1.0),
            (GATE, 0.05, 0.5),
            (Gating { ratio: 3.0, ..GATE }, 0.05, 0.25),
            (GATE, 0.0005, 0.01),
            // Decibels of the power count as much as those of the level.
            (Gating { is_power: true, ..GATE }, 0.05, 0.25),
            (Gating { is_upward: true, ..GATE }, 0.2, 2.0),
            (Gating { is_upward: true, ..GATE }, 0.05, 1.0),
            // In the middle of the knee an eighth of its width counts.
            (Gating { knee: 2.0, ..GATE }, 0.1, 0.917),
        ] {
            let made = gated(gating, level);
            assert!((made - wanted).abs() < 0.012 * wanted.max(0.1), "{gating:?} at {level}: {made}, not {wanted}");
        }
        // Something else can open it.
        let mut samples = vec![0.05; 4000];
        let loud = vec![0.3; 2000];
        Gate::new(2, 48_000, GATE).process(&mut samples, Heard::Other(&loud, 1), 2.0);
        assert_eq!(samples[3998..], [0.1, 0.1]);
    }
}
