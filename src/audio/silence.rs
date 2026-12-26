//! Leaves silence out.

use std::collections::VecDeque;

/// How loud the last while was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detection {
    /// The mean of the levels.
    Mean,
    /// The root of the mean power.
    Power,
    Peak,
}

/// One end of the sound, or a pause.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quiet {
    /// Below this level it is silent.
    pub threshold: f64,
    /// In samples: how long sound has to last at the start, and silence after
    /// it, to count. That much silence stays.
    pub duration: usize,
    /// So much more of the silence stays.
    pub keep: usize,
    /// Whether all channels have to be loud or silent, and not just one.
    pub needs_all: bool,
}

/// What a [`SilenceCutter`] leaves out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cuts {
    pub start: Quiet,
    /// Everything before the sound that comes for this time goes. 0 leaves the
    /// start as it is.
    pub start_periods: u32,
    pub stop: Quiet,
    /// Everything from this silence on goes. With `goes_on`, only the silences.
    pub stop_periods: u32,
    pub goes_on: bool,
    pub detection: Detection,
    /// How long the last while is, in samples.
    pub window: usize,
}

/// How loud each channel is.
struct Levels {
    detection: Detection,
    window: usize,
    channels: usize,
    past: VecDeque<f64>,
    sums: Vec<f64>,
    /// For peaks: the samples that are higher than all after them.
    peaks: Vec<VecDeque<(u64, f64)>>,
    count: u64,
}

impl Levels {
    fn see(&mut self, frame: &[f32]) {
        self.count += 1;
        for (channel, sample) in frame.iter().enumerate() {
            let level = f64::from(sample.abs());
            if self.detection == Detection::Peak {
                let peaks = &mut self.peaks[channel];
                while peaks.back().is_some_and(|(_, other)| *other <= level) {
                    peaks.pop_back();
                }
                peaks.push_back((self.count, level));
                if peaks.front().is_some_and(|(at, _)| at + self.window as u64 <= self.count) {
                    peaks.pop_front();
                }
                continue;
            }
            let value = if self.detection == Detection::Power { level * level } else { level };
            self.past.push_back(value);
            self.sums[channel] += value;
            if self.past.len() > self.window * self.channels {
                self.sums[channel] -= self.past.pop_front().unwrap_or(0.0);
            }
        }
    }

    fn level(&self, channel: usize) -> f64 {
        let mean = (self.sums[channel] / self.window as f64).max(0.0);
        match self.detection {
            Detection::Mean => mean,
            Detection::Power => mean.sqrt(),
            Detection::Peak => self.peaks[channel].front().map_or(0.0, |(_, level)| *level),
        }
    }

    fn is_loud(&self, threshold: f64, needs_all: bool) -> bool {
        let mut loud = (0..self.channels).map(|channel| self.level(channel) > threshold);
        if needs_all { loud.all(|is| is) } else { loud.any(|is| is) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Start,
    Sound,
    /// In a pause of which so many more samples stay.
    Pause(usize),
    Over,
}

/// Leaves silence at the start, at the end and in between out.
pub struct SilenceCutter {
    cuts: Cuts,
    levels: Levels,
    state: State,
    /// Sound that may not last.
    held: Vec<f32>,
    /// The end of the silence before it.
    before: VecDeque<f32>,
    /// How long it has been silent, once there was sound.
    quiet: Option<usize>,
    periods: u32,
}

impl SilenceCutter {
    pub fn new(channels: usize, cuts: Cuts) -> Self {
        let channels = channels.max(1);
        SilenceCutter {
            cuts,
            levels: Levels {
                detection: cuts.detection,
                window: cuts.window.max(1),
                channels,
                past: VecDeque::new(),
                sums: vec![0.0; channels],
                peaks: vec![VecDeque::new(); channels],
                count: 0,
            },
            state: if cuts.start_periods > 0 { State::Start } else { State::Sound },
            held: Vec::new(),
            before: VecDeque::new(),
            quiet: None,
            periods: 0,
        }
    }

    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        let channels = self.levels.channels;
        let Cuts { start, stop, stop_periods, goes_on, .. } = self.cuts;
        for frame in samples.chunks_exact(channels) {
            if self.state == State::Over {
                return;
            }
            self.levels.see(frame);
            match self.state {
                State::Start => {
                    if self.levels.is_loud(start.threshold, start.needs_all) {
                        self.held.extend_from_slice(frame);
                        if self.held.len() >= start.duration * channels {
                            self.periods += 1;
                            if self.periods >= self.cuts.start_periods {
                                output.extend(self.before.drain(..));
                                output.append(&mut self.held);
                                (self.state, self.periods) = (State::Sound, 0);
                                self.quiet = Some(0);
                            }
                        }
                    } else {
                        self.before.extend(self.held.drain(..));
                        self.before.extend(frame);
                        let most = start.keep * channels;
                        self.before.drain(..self.before.len().saturating_sub(most));
                    }
                }
                State::Sound => {
                    // Silence in all channels is that none is loud.
                    if self.cuts.stop_periods > 0 {
                        if self.levels.is_loud(stop.threshold, !stop.needs_all) {
                            self.quiet = Some(0);
                        } else if let Some(quiet) = &mut self.quiet {
                            *quiet += 1;
                            if *quiet > stop.duration {
                                self.quiet = Some(0);
                                self.periods += 1;
                                if self.periods >= stop_periods {
                                    self.periods = 0;
                                    self.state = State::Pause(stop.keep);
                                }
                            }
                        }
                    }
                    match &mut self.state {
                        State::Pause(0) if !goes_on => self.state = State::Over,
                        State::Pause(0) => {}
                        State::Pause(left) => {
                            *left -= 1;
                            output.extend_from_slice(frame);
                        }
                        _ => output.extend_from_slice(frame),
                    }
                }
                State::Pause(left) => {
                    let is_loud = self.levels.is_loud(stop.threshold, !stop.needs_all);
                    self.state = match (is_loud, left, goes_on) {
                        (false, 1.., _) => State::Pause(left - 1),
                        (true, _, true) => State::Sound,
                        (false, 0, true) => continue,
                        _ => State::Over,
                    };
                    if self.state != State::Over {
                        output.extend_from_slice(frame);
                    }
                }
                State::Over => {}
            }
        }
    }

    /// Whether nothing more will come out.
    pub fn is_over(&self) -> bool {
        self.state == State::Over
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which samples stay of sound that has a number of loud ones, of silent
    /// ones and so on.
    fn kept(parts: &[usize], cuts: Cuts) -> Vec<(usize, usize)> {
        let mut samples = Vec::new();
        for (n, count) in parts.iter().enumerate() {
            let level = if n % 2 == 0 { 0.4 } else { 0.0 };
            samples.extend((0..*count).map(|_| level));
        }
        samples.iter_mut().enumerate().for_each(|(n, sample)| *sample += n as f32 * 1e-5);
        let mut cutter = SilenceCutter::new(1, cuts);
        let mut output = Vec::new();
        samples.chunks(77).for_each(|block| cutter.process(block, &mut output));
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for sample in output {
            let number = samples.iter().position(|other| *other == sample).unwrap();
            match runs.last_mut() {
                Some((_, last)) if *last + 1 == number => *last = number,
                _ => runs.push((number, number)),
            }
        }
        runs
    }

    #[test]
    fn silence_goes_where_it_should() {
        let quiet = Quiet { threshold: 0.1, duration: 0, keep: 0, needs_all: true };
        let cuts = Cuts {
            start: quiet,
            start_periods: 0,
            stop: Quiet { duration: 80, ..quiet },
            stop_periods: 1,
            goes_on: true,
            detection: Detection::Peak,
            window: 0,
        };
        let sound = [100, 200, 100, 200, 100];
        assert_eq!(kept(&sound, cuts), [(0, 179), (300, 479), (600, 699)]);
        let keep = Cuts { stop: Quiet { keep: 40, ..cuts.stop }, ..cuts };
        assert_eq!(kept(&sound, keep), [(0, 219), (300, 519), (600, 699)]);
        // Without `goes_on` that is all.
        assert_eq!(kept(&sound, Cuts { goes_on: false, ..cuts }), [(0, 179)]);
        assert_eq!(kept(&sound, Cuts { goes_on: false, ..keep }), [(0, 219)]);
        let none = Cuts { stop: quiet, ..cuts };
        assert_eq!(kept(&sound, none), [(0, 99), (300, 399), (600, 699)]);
        // A pause that is too short stays, and so does silence before all sound.
        assert_eq!(kept(&[0, 90, 50, 70, 50, 90], cuts), [(0, 339)]);

        let start = Cuts { start_periods: 1, stop_periods: 0, ..cuts };
        let sound = [0, 70, 3, 50, 100, 90, 10];
        assert_eq!(kept(&sound, start), [(70, 322)]);
        let longer = Cuts { start: Quiet { duration: 20, keep: 10, ..quiet }, ..start };
        assert_eq!(kept(&sound, longer), [(113, 322)]);
        assert_eq!(kept(&sound, Cuts { stop_periods: 1, ..longer }), [(113, 302), (313, 322)]);
    }

    #[test]
    fn levels_are_those_of_the_last_while() {
        for (detection, level) in
            [(Detection::Mean, 0.15), (Detection::Power, 0.0325_f64.sqrt()), (Detection::Peak, 0.25)]
        {
            let quiet = Quiet { threshold: 0.1, duration: 0, keep: 0, needs_all: false };
            let cuts = Cuts {
                start: quiet,
                start_periods: 1,
                stop: quiet,
                stop_periods: 0,
                goes_on: false,
                detection,
                window: 4,
            };
            let mut levels = SilenceCutter::new(2, cuts).levels;
            for sample in [0.9, -0.8, 0.05, -0.05, 0.25, 0.25] {
                levels.see(&[sample, 0.0]);
            }
            assert!((levels.level(0) - level).abs() < 1e-6, "{detection:?}: {}", levels.level(0));
            assert_eq!(levels.level(1), 0.0);
            assert!(levels.is_loud(0.1, false) && !levels.is_loud(0.1, true));
        }
    }
}
