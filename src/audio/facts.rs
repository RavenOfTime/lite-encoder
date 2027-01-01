//! What there is to know about the samples of each channel: their levels, how
//! they change from one to the next, and how many bits they use.

use std::collections::VecDeque;

/// How samples were stored before they became floating point numbers. Levels are
/// given in that unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stored {
    S16,
    S32,
    F32,
}

impl Stored {
    /// The format with the fewest bits that all of these can come from.
    pub fn of(samples: &[f32]) -> Self {
        let fits = |scale: f32| {
            samples.iter().all(|sample| {
                let whole = sample * scale;
                whole.fract() == 0.0 && (-scale..scale).contains(&whole)
            })
        };
        match () {
            () if fits(32_768.0) => Stored::S16,
            () if fits(8_388_608.0) => Stored::S32,
            () => Stored::F32,
        }
    }

    /// The largest number, for a level of 1.
    fn full(self) -> f64 {
        match self {
            Stored::S16 => 32_767.0,
            Stored::S32 => 2_147_483_647.0,
            Stored::F32 => 1.0,
        }
    }

    /// The level that a number has to reach to be as loud as `level`: ffmpeg
    /// compares whole numbers with a whole number.
    pub fn level(self, level: f64) -> f64 {
        match self {
            Stored::F32 => level,
            _ => (level * self.full()).trunc() / self.scale(),
        }
    }

    /// What 1 is in it.
    fn scale(self) -> f64 {
        match self {
            Stored::S16 => 32_768.0,
            Stored::S32 => 2_147_483_648.0,
            Stored::F32 => 1.0,
        }
    }

    fn width(self) -> u32 {
        if self == Stored::S16 { 16 } else { 32 }
    }
}

/// Steps of the levels for the entropy.
const STEPS: usize = 8192;

/// How often the highest or lowest level turns up, and for how long.
#[derive(Debug, Clone, Default)]
struct Extreme {
    level: f64,
    count: u64,
    run: f64,
    /// The squares of all runs that are over.
    runs: f64,
}

impl Extreme {
    fn hear(&mut self, sample: f64, is_beyond: bool, was_same: bool) {
        if is_beyond {
            *self = Extreme { level: sample, count: 1, run: 1.0, runs: 0.0 };
        } else if sample == self.level {
            self.count += 1;
            self.run = if was_same { self.run + 1.0 } else { 1.0 };
        } else if was_same && self.run > 0.0 {
            self.runs += self.run * self.run;
            self.run = 0.0;
        }
    }
}

/// One channel so far. Everything is in the unit of the stored samples.
#[derive(Debug, Clone)]
struct Lane {
    count: u64,
    last: Option<f64>,
    /// Whether the last sample that was not 0 was above 0.
    was_above: bool,
    crossings: u64,
    lowest: Extreme,
    highest: Extreme,
    loudest: f64,
    loudest_count: u64,
    quietest: f64,
    sum: f64,
    squares: f64,
    /// A mean of the squares that forgets.
    power: f64,
    least_power: f64,
    most_power: f64,
    least_step: f64,
    most_step: f64,
    steps: f64,
    step_squares: f64,
    /// The last samples, and those that could be the loudest of a window.
    recent: VecDeque<f32>,
    peaks: VecDeque<f32>,
    floor: f64,
    floor_count: u64,
    histogram: Vec<u32>,
    /// Bits that some sample has, that all have, and that some size has.
    some: u32,
    all: u32,
    sizes: u32,
    not_numbers: u64,
    endless: u64,
    tiny: u64,
}

impl Lane {
    fn new() -> Self {
        Lane {
            count: 0,
            last: None,
            was_above: false,
            crossings: 0,
            lowest: Extreme { level: f64::INFINITY, ..Extreme::default() },
            highest: Extreme { level: f64::NEG_INFINITY, ..Extreme::default() },
            loudest: 0.0,
            loudest_count: 0,
            quietest: f64::INFINITY,
            sum: 0.0,
            squares: 0.0,
            power: 0.0,
            least_power: f64::INFINITY,
            most_power: f64::NEG_INFINITY,
            least_step: f64::INFINITY,
            most_step: f64::NEG_INFINITY,
            steps: 0.0,
            step_squares: 0.0,
            recent: VecDeque::new(),
            peaks: VecDeque::new(),
            floor: f64::INFINITY,
            floor_count: 0,
            histogram: vec![0; STEPS + 1],
            some: 0,
            all: !0,
            sizes: 0,
            not_numbers: 0,
            endless: 0,
            tiny: 0,
        }
    }

    fn hear(&mut self, sample: f32, stored: Stored, window: usize, keeps: f64) {
        if !sample.is_finite() {
            self.not_numbers += u64::from(sample.is_nan());
            self.endless += u64::from(sample.is_infinite());
            return;
        }
        self.tiny += u64::from(sample.is_subnormal());
        let level = f64::from(sample) * stored.scale();
        let size = level.abs();
        self.count += 1;
        let last = self.last.replace(level);
        self.lowest.hear(level, level < self.lowest.level, last == Some(self.lowest.level));
        self.highest.hear(level, level > self.highest.level, last == Some(self.highest.level));
        if size > self.loudest {
            (self.loudest, self.loudest_count) = (size, 0);
        }
        self.loudest_count += u64::from(size == self.loudest);
        if level != 0.0 {
            self.quietest = self.quietest.min(size);
            self.crossings += u64::from(self.was_above != (level > 0.0));
            self.was_above = level > 0.0;
        }
        self.sum += level;
        self.squares += level * level;
        self.power = self.power * keeps + (1.0 - keeps) * level * level;
        if self.count > window as u64 {
            self.least_power = self.least_power.min(self.power);
            self.most_power = self.most_power.max(self.power);
        }
        if let Some(last) = last {
            let step = (level - last).abs();
            self.least_step = self.least_step.min(step);
            self.most_step = self.most_step.max(step);
            self.steps += step;
            self.step_squares += step * step;
        }
        self.floor(sample.abs(), window);
        let place = (size / stored.full() * (STEPS - 1) as f64).min(STEPS as f64);
        self.histogram[place.round_ties_even() as usize] += 1;
        let bits = |level: f64| match stored {
            Stored::F32 => (level * 2_147_483_648.0).round_ties_even() as i64 as u32,
            _ => level as i64 as u32,
        };
        self.some |= bits(level);
        self.all &= bits(level);
        self.sizes |= bits(size);
    }

    /// The loudest sample of the last ones, for each place, and the lowest of
    /// those. Of the same level only one is kept, which makes the window end
    /// early where it was the loudest, as in ffmpeg.
    fn floor(&mut self, size: f32, window: usize) {
        if self.recent.len() == window {
            let gone = self.recent.pop_front();
            if self.peaks.front().copied() == gone {
                self.peaks.pop_front();
            }
        }
        while self.peaks.back().is_some_and(|peak| *peak <= size) {
            self.peaks.pop_back();
        }
        self.recent.push_back(size);
        self.peaks.push_back(size);
        if self.recent.len() == window {
            let peak = f64::from(self.peaks[0]);
            if peak < self.floor {
                (self.floor, self.floor_count) = (peak, 0);
            }
            self.floor_count += u64::from(peak == self.floor);
        }
    }

    fn entropy(&self) -> f64 {
        let part = |count: &u32| f64::from(*count) / self.count.max(1) as f64;
        let used = self.histogram.iter().filter(|count| **count > 0).map(part);
        -used.map(|part| part * part.log2()).sum::<f64>() / (STEPS as f64).log2()
    }
}

/// What was found out about one channel, or about all.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Facts {
    /// The mean of all samples, with a level of 1 for full scale.
    pub offset: f64,
    /// These are in the unit in which the samples were stored.
    pub lowest: f64,
    pub highest: f64,
    pub least_step: f64,
    pub most_step: f64,
    pub mean_step: f64,
    pub rms_step: f64,
    /// Levels again, not decibels.
    pub peak: f64,
    pub rms: f64,
    pub loudest_rms: f64,
    pub quietest_rms: f64,
    /// Mean length of the runs at the highest and lowest level, by samples.
    pub flatness: f64,
    pub peaks: f64,
    pub absolute_peaks: f64,
    pub floor: f64,
    pub floor_count: f64,
    pub entropy: f64,
    /// Bits in the sizes of samples, in the samples, from the lowest to the top
    /// one that changes, and those that change.
    pub bits: [u32; 4],
    /// The loudest sample for the quietest one that is not silent.
    pub range: f64,
    pub crossings: u64,
    pub crossing_rate: f64,
    pub not_numbers: f64,
    pub endless: f64,
    pub tiny: f64,
    /// Samples of one channel.
    pub count: u64,
    /// `peak` in the unit of `lowest`.
    pub loudest: f64,
}

/// Listens to sound and counts.
pub struct FactFinder {
    lanes: Vec<Lane>,
    window: usize,
    keeps: f64,
    stored: Stored,
}

impl FactFinder {
    /// `seconds` is how long the window is for the loudest and quietest places.
    pub fn new(channels: usize, rate: u32, seconds: f64) -> Self {
        let window = seconds * f64::from(rate);
        FactFinder {
            lanes: vec![Lane::new(); channels],
            window: (window + 0.5).max(1.0) as usize,
            keeps: (-1.0 / window).exp(),
            stored: Stored::S16,
        }
    }

    /// Forget everything.
    pub fn reset(&mut self) {
        // As in ffmpeg, which side of 0 the sound was on is not forgotten.
        self.lanes.iter_mut().for_each(|lane| *lane = Lane { was_above: lane.was_above, ..Lane::new() });
    }

    pub fn stored(&self) -> Stored {
        self.stored
    }

    /// Listen to samples of all channels in turn, which were stored like this.
    pub fn hear(&mut self, samples: &[f32], stored: Stored) {
        if stored != self.stored && self.lanes.iter().any(|lane| lane.count > 0) {
            self.change(stored);
        }
        self.stored = stored;
        let channels = self.lanes.len();
        for (number, lane) in self.lanes.iter_mut().enumerate() {
            for sample in samples.iter().skip(number).step_by(channels) {
                lane.hear(*sample, stored, self.window, self.keeps);
            }
        }
    }

    /// Go on in another unit.
    fn change(&mut self, stored: Stored) {
        let ratio = stored.scale() / self.stored.scale();
        for lane in &mut self.lanes {
            for level in [
                &mut lane.lowest.level,
                &mut lane.highest.level,
                &mut lane.loudest,
                &mut lane.quietest,
                &mut lane.sum,
                &mut lane.least_step,
                &mut lane.most_step,
                &mut lane.steps,
            ] {
                *level *= ratio;
            }
            for power in [
                &mut lane.squares,
                &mut lane.power,
                &mut lane.least_power,
                &mut lane.most_power,
                &mut lane.step_squares,
            ] {
                *power *= ratio * ratio;
            }
            lane.last = lane.last.map(|last| last * ratio);
            let shift = stored.width() - self.stored.width();
            for bits in [&mut lane.some, &mut lane.all, &mut lane.sizes] {
                *bits <<= shift;
            }
        }
    }

    /// About one channel.
    pub fn facts(&self, channel: usize) -> Facts {
        let lane = &self.lanes[channel];
        self.about(std::slice::from_ref(lane))
    }

    /// About all of them together.
    pub fn overall(&self) -> Facts {
        self.about(&self.lanes)
    }

    fn about(&self, lanes: &[Lane]) -> Facts {
        let full = self.stored.full();
        let count = lanes.iter().map(|lane| lane.count).sum::<u64>();
        if count == 0 {
            let not_numbers = lanes.iter().map(|lane| lane.not_numbers as f64).sum();
            return Facts { floor: f64::NAN, not_numbers, ..Facts::default() };
        }
        let sum = |of: &dyn Fn(&Lane) -> f64| lanes.iter().map(of).sum::<f64>();
        let mean = |of: &dyn Fn(&Lane) -> f64| sum(of) / lanes.len() as f64;
        let least = |of: &dyn Fn(&Lane) -> f64| lanes.iter().map(of).fold(f64::INFINITY, f64::min);
        let most = |of: &dyn Fn(&Lane) -> f64| lanes.iter().map(of).fold(f64::NEG_INFINITY, f64::max);
        let counted = |lane: &Lane| lane.count.max(1) as f64;
        let steps = |lane: &Lane| lane.count.saturating_sub(1).max(1) as f64;
        let offsets = lanes.iter().map(|lane| lane.sum / counted(lane) / full);
        let or = |of: &dyn Fn(&Lane) -> u32| lanes.iter().map(of).fold(0, |a, b| a | b);
        let width = self.stored.width();
        let mask = if width == 16 { 0xFFFF } else { !0 };
        let changing = or(&|lane| (lane.some ^ lane.all) & mask);
        let power = sum(&|lane| lane.squares) / count as f64;
        let loudest = most(&|lane| lane.loudest);
        let is_long = lanes.iter().all(|lane| lane.count > self.window as u64);
        // If there was no whole window, the sound is one.
        let window = |lane: &Lane, power: f64| if is_long { power } else { lane.squares / counted(lane) };
        let level = |power: f64| power.max(0.0).sqrt() / full;
        let loudest_rms = level(most(&|lane| window(lane, lane.most_power)));
        let quietest_rms = level(least(&|lane| window(lane, lane.least_power)));
        let peaks = sum(&|lane| (lane.lowest.count + lane.highest.count) as f64);
        let runs = sum(&|lane| lane.lowest.runs + lane.highest.runs);
        let floors = lanes.iter().map(|lane| lane.floor).filter(|floor| floor.is_finite());
        let floor = floors.fold(f64::NAN, f64::max);
        let is_silent = loudest == 0.0;
        Facts {
            offset: offsets.fold(0.0, |a: f64, b| if b.abs() > a.abs() { b } else { a }),
            lowest: least(&|lane| lane.lowest.level),
            highest: most(&|lane| lane.highest.level),
            least_step: least(&|lane| lane.least_step),
            most_step: most(&|lane| lane.most_step),
            mean_step: mean(&|lane| lane.steps / steps(lane)),
            rms_step: mean(&|lane| lane.step_squares / steps(lane)).sqrt(),
            peak: loudest / full,
            rms: power.sqrt() / full,
            loudest_rms,
            quietest_rms,
            flatness: runs / peaks,
            peaks: peaks / lanes.len() as f64,
            absolute_peaks: mean(&|lane| lane.loudest_count as f64),
            floor: floor * self.stored.scale() / full,
            floor_count: mean(&|lane| lane.floor_count as f64),
            entropy: mean(&Lane::entropy),
            bits: [
                (or(&|lane| lane.sizes) & mask).count_ones(),
                (or(&|lane| lane.some) & mask).count_ones(),
                if changing == 0 { 0 } else { width - changing.trailing_zeros() },
                changing.count_ones(),
            ],
            range: if is_silent { 0.0 } else { 2.0 * loudest / least(&|lane| lane.quietest) },
            crossings: lanes.iter().map(|lane| lane.crossings).sum(),
            crossing_rate: sum(&|lane| lane.crossings as f64) / count as f64,
            not_numbers: mean(&|lane| lane.not_numbers as f64),
            endless: mean(&|lane| lane.endless as f64),
            tiny: mean(&|lane| lane.tiny as f64),
            count: lanes[0].count,
            loudest,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(samples: &[i16], window: f64) -> Facts {
        let samples: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32_768.0).collect();
        assert_eq!(Stored::of(&samples), Stored::S16);
        let mut finder = FactFinder::new(1, 1000, window);
        finder.hear(&samples, Stored::S16);
        finder.facts(0)
    }

    #[test]
    fn runs_and_peaks_are_counted() {
        let facts = facts(&[5, 5, 5, -7, -7, 3, 0, 5], 0.01);
        assert_eq!((facts.lowest, facts.highest, facts.peaks), (-7.0, 5.0, 6.0));
        // The last run is not over.
        assert_eq!(facts.flatness * facts.peaks, 13.0);
        assert_eq!((facts.absolute_peaks, facts.crossings), (2.0, 3));
        assert_eq!((facts.least_step, facts.most_step), (0.0, 12.0));
        assert!(facts.floor.is_nan() && facts.rms == facts.loudest_rms);
    }

    #[test]
    fn bits_are_those_that_samples_use() {
        for (samples, bits) in [
            (&[256, 512, -256, 0][..], [2, 8, 8, 8]),
            (&[-256, -512], [2, 8, 8, 1]),
            (&[1025, 2048], [3, 3, 16, 3]),
            (&[-1], [1, 16, 0, 0]),
            (&[0, 0], [0; 4]),
        ] {
            assert_eq!(facts(samples, 0.05).bits, bits, "{samples:?}");
        }
    }

    #[test]
    fn the_floor_is_the_quietest_window() {
        let samples = [
            5114, 5273, -7984, 2985, -4297, -5959, 396, 6099, 248, 865, -3319, -4131,
        ];
        let facts = facts(&samples, 0.01);
        assert_eq!(((facts.floor * 32_767.0).round(), facts.floor_count), (7984.0, 3.0));
        assert!(facts.quietest_rms < facts.loudest_rms);
    }

    #[test]
    fn the_unit_can_change_on_the_way() {
        let first = [0.5, -0.25, 0.125];
        let second = [0.1, 0.3];
        let mut one = FactFinder::new(1, 1000, 0.002);
        one.hear(&first, Stored::S16);
        one.hear(&second, Stored::F32);
        let mut other = FactFinder::new(1, 1000, 0.002);
        other.hear(&[first.as_slice(), &second].concat(), Stored::F32);
        let (one, other) = (one.facts(0), other.facts(0));
        assert!((one.rms - other.rms).abs() < 1e-9 && one.lowest == other.lowest);
        assert!((one.mean_step - other.mean_step).abs() < 1e-9);
    }
}
