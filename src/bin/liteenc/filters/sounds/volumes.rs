//! Filters that change how loud sound is, by a curve or by its half waves:
//! `compand`, `mcompand`, `speechnorm`, `acontrast` and `acrusher`.

use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use lite_encoder::audio::{butterworth, Cascade, Side};

use super::super::Options;
use super::entry::{Custom, Entry, Switch};
use super::tones::{are_meant, some_channels};
use super::Stream;
use crate::run::Failure;
use crate::say::note;

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "compand",
        options: &[
            &["attacks"],
            &["decays"],
            &["points"],
            &["soft-knee"],
            &["gain"],
            &["volume"],
            &["delay"],
        ],
        switch: Switch::None,
        new: compand,
    },
    Entry { name: "mcompand", options: &[&["args"]], switch: Switch::None, new: bands },
    Entry {
        name: "speechnorm",
        options: &[
            &["peak", "p"],
            &["expansion", "e"],
            &["compression", "c"],
            &["threshold", "t"],
            &["raise", "r"],
            &["fall", "f"],
            &["channels", "h"],
            &["invert", "i"],
            &["link", "l"],
            &["rms", "m"],
        ],
        switch: Switch::Hears,
        new: speech,
    },
    Entry { name: "acontrast", options: &[&["contrast"]], switch: Switch::None, new: contrast },
    Entry {
        name: "acrusher",
        options: &[
            &["level_in"],
            &["level_out"],
            &["bits"],
            &["mix"],
            &["mode"],
            &["dc"],
            &["aa"],
            &["samples"],
            &["lfo"],
            &["lforange"],
            &["lforate"],
        ],
        switch: Switch::Skips,
        new: crush,
    },
];

// ------------------------------------------------------------------- compand --

/// A curve of straight lines with round corners, in decibels: how much louder
/// sound gets that is so loud.
#[derive(Clone)]
struct Curve {
    points: Vec<(f64, f64)>,
    /// Where each round corner starts and ends, and the numbers of its parabola.
    corners: Vec<([f64; 2], [f64; 3])>,
    /// Goes on top of what the curve says.
    louder: f64,
}

type Point = (f64, f64);

/// The parabola through three points.
fn parabola([a, b, c]: [Point; 3]) -> [f64; 3] {
    let (first, second) = ((b.1 - a.1) / (b.0 - a.0), (c.1 - a.1) / (c.0 - a.0));
    let bend = (second - first) / (c.0 - b.0);
    let slope = first - bend * (a.0 + b.0);
    [bend, slope, a.1 - slope * a.0 - bend * a.0 * a.0]
}

impl Curve {
    /// The points are how loud sound comes in and goes out.
    fn new(points: &[Point], knee: f64, louder: f64) -> Self {
        let mut points: Vec<Point> = points.iter().map(|(from, to)| (*from, to - from)).collect();
        let (first, last) = (points[0], points[points.len() - 1]);
        // Full scale stays full scale if nothing is said about it.
        let end = (last.0.max(0.0), 0.0);
        if last != end {
            points.push(end);
        }
        points.insert(0, (first.0 - 2.0 * knee.max(1.0), first.1));
        let mut corners = Vec::new();
        for around in points.windows(3) {
            // As far from the corner as the knee is wide, or half of the way.
            let beside = |other: Point| {
                let corner = around[1];
                let (x, y) = (other.0 - corner.0, other.1 - corner.1);
                let size = x.hypot(y);
                let part = if size > 0.0 { knee.min(size / 2.0) / size } else { 0.0 };
                (corner.0 + x * part, corner.1 + y * part)
            };
            let (from, to) = (beside(around[0]), beside(around[2]));
            let middle = ((from.0 + around[1].0 + to.0) / 3.0, (from.1 + around[1].1 + to.1) / 3.0);
            if from.0 < middle.0 && middle.0 < to.0 {
                corners.push(([from.0, to.0], parabola([from, middle, to])));
            }
        }
        Curve { points, corners, louder }
    }

    /// The gain in decibels for sound that is so loud.
    fn gain(&self, level: f64) -> f64 {
        let corner = self.corners.iter().find(|([from, to], _)| (*from..=*to).contains(&level));
        if let Some((_, [bend, slope, base])) = corner {
            return (bend * level + slope) * level + base + self.louder;
        }
        let next = self.points.partition_point(|(place, _)| *place < level);
        match (next.checked_sub(1).and_then(|last| self.points.get(last)), self.points.get(next)) {
            (Some((from, low)), Some((to, high))) => {
                low + (high - low) * (level - from) / (to - from) + self.louder
            }
            (None, Some((_, low))) => low + self.louder,
            // Above the last point the sound is as it was.
            _ => 0.0,
        }
    }
}

/// Points like `-70/-60|-20/-14`, with one of the marks between them.
fn points(text: &str, marks: &[char]) -> Result<Vec<Point>, String> {
    let level = |text: &str| text.trim().parse::<f64>().ok().filter(|level| level.is_finite());
    let mut points: Vec<Point> = Vec::new();
    for part in text.split(marks).filter(|part| !part.is_empty()) {
        let point = part.split_once('/').and_then(|(from, to)| level(from).zip(level(to)));
        let point = point.ok_or_else(|| format!("`{part}` is not two levels in decibels like -40/-20"))?;
        if points.last().is_some_and(|last| last.0 > point.0) {
            return Err(format!("`{part}` comes after a point that is louder"));
        }
        points.push(point);
    }
    if points.is_empty() { Err("there has to be a point".into()) } else { Ok(points) }
}

/// How fast it follows sound that gets louder, and sound that gets quieter: the
/// part of the way that is gone with each sample.
fn speeds((attack, decay): (f64, f64), rate: u32) -> [f64; 2] {
    let rate = f64::from(rate);
    [attack, decay].map(|time| if time * rate > 1.0 { 1.0 - (-1.0 / (time * rate)).exp() } else { 1.0 })
}

/// How loud each channel is by now, and what is made of it.
struct Following {
    curve: Curve,
    /// For each channel how fast it goes up and down, and where it is.
    levels: Vec<([f64; 2], f64)>,
}

impl Following {
    /// The times are for the first channels, and the last ones for all others.
    fn new(curve: Curve, times: &[(f64, f64)], volume: f64, channels: usize, rate: u32) -> Self {
        let start = 10f64.powf(volume / 20.0);
        let own = |channel: usize| (speeds(times[channel.min(times.len() - 1)], rate), start);
        Following { curve, levels: (0..channels).map(own).collect() }
    }

    fn hear(&mut self, channel: usize, sample: f64) {
        let (speeds, level) = &mut self.levels[channel];
        let way = sample.abs() - *level;
        *level += way * speeds[usize::from(way < 0.0)];
    }

    fn gain(&self, channel: usize) -> f64 {
        // Silence has no logarithm, and stays what it is.
        let level = self.levels[channel].1.max(1e-60);
        10f64.powf(self.curve.gain(20.0 * level.log10()) / 20.0)
    }
}

/// Numbers with bars or spaces between them.
fn numbers(options: &Options, name: &str, usual: &str) -> Result<Vec<f64>, String> {
    let text = options.get(name).unwrap_or(usual);
    let number = |part: &str| part.parse::<f64>().ok().filter(|number| (0.0..1e6).contains(number));
    let numbers: Option<Vec<f64>> =
        text.split(['|', ' ']).filter(|part| !part.is_empty()).map(number).collect();
    let numbers = numbers.filter(|numbers| !numbers.is_empty());
    numbers.ok_or_else(|| options.wrong(name, "these are times in seconds with `|` between them"))
}

fn compand(options: &Options) -> Result<Custom, String> {
    let (attacks, decays) = (numbers(options, "attacks", "0")?, numbers(options, "decays", "0.8")?);
    if attacks.len() != decays.len() {
        return Err(options.wrong("attacks", "there have to be as many as decays"));
    }
    let times: Vec<(f64, f64)> = attacks.into_iter().zip(decays).collect();
    let text = options.get("points").unwrap_or("-70/-70|-60/-20|1/0");
    let points = points(text, &['|', ' ']).map_err(|reason| options.wrong("points", &reason))?;
    let knee = options.number("soft-knee", 0.01, 0.01, 900.0)?;
    let curve = Curve::new(&points, knee, options.number("gain", 0.0, -900.0, 900.0)?);
    let volume = options.number("volume", 0.0, -900.0, 0.0)?;
    let delay = options.number("delay", 0.0, 0.0, 20.0)?;
    Ok(Custom::later(move |link, _| {
        let channels = link.channels();
        Ok(Companding {
            following: Following::new(curve.clone(), &times, volume, channels, link.rate),
            channels,
            ahead: (delay * f64::from(link.rate)) as usize * channels,
            waiting: VecDeque::new(),
        })
    })
    .with_late(move |link| (delay * f64::from(link.rate)) as usize))
}

/// Hears sound before it changes it.
struct Companding {
    following: Following,
    channels: usize,
    /// By how many samples of all channels.
    ahead: usize,
    waiting: VecDeque<f32>,
}

impl Companding {
    fn give(&mut self, out: &mut Vec<f32>) {
        for (channel, sample) in self.waiting.drain(..self.channels).enumerate() {
            out.push((f64::from(sample) * self.following.gain(channel)) as f32);
        }
    }
}

impl Stream for Companding {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        for frame in samples.chunks_exact(self.channels) {
            for (channel, sample) in frame.iter().enumerate() {
                self.following.hear(channel, (*sample).into());
            }
            self.waiting.extend(frame);
            if self.waiting.len() > self.ahead {
                self.give(out);
            }
        }
        Ok(())
    }

    /// The last samples are as loud as the last level says.
    fn finish(&mut self, out: &mut Vec<f32>) {
        while !self.waiting.is_empty() {
            self.give(out);
        }
    }
}

// ------------------------------------------------------------------ mcompand --

/// One band of `mcompand`.
#[derive(Clone)]
struct Band {
    times: Vec<(f64, f64)>,
    curve: Curve,
    /// The highest frequency.
    top: f64,
    delay: f64,
    volume: f64,
}

const BANDS: &str = "0.005,0.1 6 -47/-40,-34/-34,-17/-33 100 | 0.003,0.05 6 -47/-40,-34/-34,-17/-33 400 | \
    0.000625,0.0125 6 -47/-40,-34/-34,-15/-33 1600 | 0.0001,0.025 6 -47/-40,-34/-34,-31/-31,-0/-30 6400 | \
    0,0.025 6 -38/-31,-28/-28,-0/-25 22000";

impl Band {
    /// `attack,decay[,attack,decay...] knee points frequency [delay [volume [gain]]]`.
    fn new(text: &str) -> Result<Self, String> {
        let parts: Vec<&str> = text.split_whitespace().collect();
        if parts.len() < 4 || parts.len() > 7 {
            let needed = "`attack,decay knee points frequency [delay [volume [gain]]]`";
            return Err(format!("`{}` is not {needed}", text.trim()));
        }
        let number = |text: &str| {
            let number = text.parse::<f64>().ok().filter(|number| number.is_finite());
            number.ok_or_else(|| format!("`{text}` is not a number"))
        };
        let times = parts[0].split(',').map(number).collect::<Result<Vec<f64>, String>>()?;
        if times.len() % 2 != 0 || times.iter().any(|time| *time < 0.0) {
            return Err(format!("`{}` are not times that come in pairs", parts[0]));
        }
        let or = |place: usize, usual: f64| parts.get(place).map_or(Ok(usual), |text| number(text));
        let knee = number(parts[1])?.max(0.01);
        let points = points(parts[2], &[','])?;
        if or(6, 0.0)? != 0.0 {
            note!("`mcompand`: the gain of a band does nothing, as in ffmpeg");
        }
        let delay = or(4, 0.0)?;
        if !(0.0..=20.0).contains(&delay) {
            return Err(format!("a delay of {delay} s is not from 0 to 20"));
        }
        Ok(Band {
            times: times.as_chunks::<2>().0.iter().map(|pair| (pair[0], pair[1])).collect(),
            curve: Curve::new(&points, knee, 0.0),
            top: number(parts[3])?,
            delay,
            // Silence comes before the sound if nothing else is said.
            volume: or(5, f64::NEG_INFINITY)?,
        })
    }
}

fn bands(options: &Options) -> Result<Custom, String> {
    let text = options.get("args").unwrap_or(BANDS);
    let bands: Vec<Band> = text
        .split('|')
        .map(Band::new)
        .collect::<Result<_, String>>()
        .map_err(|reason| options.wrong("args", &reason))?;
    if bands.windows(2).any(|pair| pair[1].top <= pair[0].top) {
        return Err(options.wrong("args", "the frequencies have to go up"));
    }
    Ok(Custom::in_place(move |link| {
        let (channels, rate) = (link.channels(), link.rate);
        if let Some(band) = bands.iter().find(|band| !(0.0..f64::from(rate) / 2.0).contains(&band.top)) {
            let reason = "a band has to end below half of the sample rate";
            return Err(format!("`mcompand`: {} Hz is too high: {reason}", band.top));
        }
        // A filter by Linkwitz and Riley is one by Butterworth twice.
        let twice = |top: f64, side: Side| {
            let mut cascade = butterworth(rate, 2, top, side);
            cascade.extend(cascade.clone());
            vec![cascade; channels]
        };
        // Every band comes as late as the latest one, or they would not fit together.
        let late = bands.iter().map(|band| band.delay).fold(0.0, f64::max);
        let late = VecDeque::from(vec![0.0; (late * f64::from(rate)) as usize]);
        let own = |band: &Band| Split {
            below: twice(band.top, Side::Low),
            above: twice(band.top, Side::High),
            following: Following::new(band.curve.clone(), &band.times, band.volume, channels, rate),
            late: vec![late.clone(); channels],
        };
        let mut splits: Vec<Split> = bands.iter().map(own).collect();
        Ok(move |samples: &mut [f32]| {
            for channel in 0..channels {
                let lane = samples.iter().skip(channel).step_by(channels);
                let mut rest: Vec<f64> = lane.map(|sample| f64::from(*sample)).collect();
                let mut sum = vec![0.0; rest.len()];
                for split in &mut splits {
                    split.run(channel, &mut rest, &mut sum);
                }
                let lane = samples.iter_mut().skip(channel).step_by(channels);
                lane.zip(sum).for_each(|(sample, sum)| *sample = sum as f32);
            }
        })
    }))
}

/// Takes one band out of the sound.
struct Split {
    /// For each channel.
    below: Vec<Cascade>,
    above: Vec<Cascade>,
    following: Following,
    late: Vec<VecDeque<f64>>,
}

impl Split {
    fn run(&mut self, channel: usize, rest: &mut [f64], sum: &mut [f64]) {
        let mut band = rest.to_vec();
        self.below[channel].run(&mut band);
        self.above[channel].run(rest);
        for (sum, sample) in sum.iter_mut().zip(band) {
            self.following.hear(channel, sample);
            // The volume is that of now, so with a delay it goes down in time.
            self.late[channel].push_back(sample);
            *sum += self.late[channel].pop_front().unwrap_or(sample) * self.following.gain(channel);
        }
    }
}

// ---------------------------------------------------------------- speechnorm --

#[derive(Clone)]
struct Speech {
    peak: f64,
    rms: f64,
    /// The highest gain, and the lowest one.
    most: f64,
    least: f64,
    threshold: f64,
    /// By how much the gain changes from one half wave to the next.
    raise: f64,
    fall: f64,
    is_turned: bool,
    is_linked: bool,
    channels: Option<Vec<usize>>,
}

fn speech(options: &Options) -> Result<Custom, String> {
    let speech = Speech {
        peak: options.number("peak", 0.95, 0.0, 1.0)?,
        rms: options.number("rms", 0.0, 0.0, 1.0)?,
        most: options.number("expansion", 2.0, 1.0, 50.0)?,
        least: 1.0 / options.number("compression", 2.0, 1.0, 50.0)?,
        threshold: options.number("threshold", 0.0, 0.0, 1.0)?,
        raise: options.number("raise", 0.001, 0.0, 1.0)?,
        fall: options.number("fall", 0.001, 0.0, 1.0)?,
        is_turned: options.flag("invert", false)?,
        is_linked: options.flag("link", false)?,
        channels: some_channels(options, "channels")?,
    };
    Ok(Custom::later(move |link, _| {
        let lanes = are_meant(&speech.channels, link.layout).into_iter().map(|is_meant| Waves {
            is_meant,
            is_up: None,
            last: speech.most,
            waves: VecDeque::new(),
            open: Wave::default(),
        });
        Ok(Normalizing {
            speech: speech.clone(),
            lanes: lanes.collect(),
            longest: (link.rate as usize / 10).max(1),
            gain: 1.0,
            waiting: VecDeque::new(),
        })
    }))
}

/// From one time that a sound goes through zero to the next.
#[derive(Clone, Copy, Default)]
struct Wave {
    count: usize,
    peak: f64,
    power: f64,
    gain: f64,
}

struct Waves {
    is_meant: bool,
    /// On which side of zero it is.
    is_up: Option<bool>,
    /// The gain of the last wave.
    last: f64,
    waves: VecDeque<Wave>,
    open: Wave,
}

impl Speech {
    fn gain(&self, wave: Wave, last: f64) -> f64 {
        let mut most = self.most;
        if wave.peak > 0.0 {
            most = most.min(self.peak / wave.peak);
            if self.rms > 0.0 {
                most = most.min(self.rms / (wave.power / wave.count as f64).sqrt());
            }
        }
        let is_loud = if self.is_turned { wave.peak <= self.threshold } else { wave.peak >= self.threshold };
        match is_loud {
            true => (last + self.raise).min(most),
            false => (last - self.fall).max(self.least).min(most),
        }
    }
}

impl Waves {
    fn end(&mut self, speech: &Speech) {
        if self.open.count > 0 {
            let mut wave = std::mem::take(&mut self.open);
            wave.gain = speech.gain(wave, self.last);
            self.last = wave.gain;
            self.waves.push_back(wave);
        }
    }

    fn hear(&mut self, sample: f64, longest: usize, speech: &Speech) {
        let is_other = match self.is_up {
            Some(true) => sample < 0.0,
            Some(false) => sample > 0.0,
            None => false,
        };
        if is_other || self.open.count >= longest {
            self.end(speech);
        }
        if is_other || self.is_up.is_none() {
            self.is_up = Some(sample >= 0.0);
        }
        self.open.count += 1;
        self.open.peak = self.open.peak.max(sample.abs());
        self.open.power += sample * sample;
    }
}

struct Normalizing {
    speech: Speech,
    lanes: Vec<Waves>,
    longest: usize,
    /// That of all channels, if they are linked.
    gain: f64,
    waiting: VecDeque<f32>,
}

impl Normalizing {
    /// Give out what is known by now. Linked channels have to know the next wave.
    fn give(&mut self, is_end: bool, out: &mut Vec<f32>) {
        let channels = self.lanes.len();
        loop {
            let meant = || self.lanes.iter().filter(|lane| lane.is_meant);
            let needed = if self.speech.is_linked && !is_end { 2 } else { 1 };
            if self.waiting.is_empty() || meant().any(|lane| lane.waves.len() < needed) {
                return;
            }
            // As far as no channel gets to its next wave.
            let left = meant().filter_map(|lane| lane.waves.front().map(|wave| wave.count)).min();
            let count = left.unwrap_or(usize::MAX).min(self.waiting.len() / channels);
            let samples = self.waiting.drain(..count * channels).map(f64::from);
            if self.speech.is_linked {
                // The gain moves to the least that comes next.
                let next = |lane: &Waves| {
                    let own = lane.waves.front().map_or(1.0, |wave| wave.gain);
                    let ends = lane.waves.front().is_some_and(|wave| wave.count == count);
                    lane.waves.get(1).filter(|_| ends).map_or(own, |wave| wave.gain.min(own))
                };
                let to = meant().map(next).fold(f64::INFINITY, f64::min);
                let to = if to.is_finite() { to } else { 1.0 };
                let (from, step) = (self.gain, (to - self.gain) / count as f64);
                let gains = self.lanes.iter().map(|lane| lane.is_meant).collect::<Vec<_>>();
                out.extend(samples.enumerate().map(|(place, sample)| {
                    let (frame, channel) = (place / channels, place % channels);
                    let gain = if gains[channel] { from + step * frame as f64 } else { 1.0 };
                    (sample * gain) as f32
                }));
                self.gain = to;
            } else {
                let gain = |lane: &Waves| match lane.waves.front() {
                    Some(wave) if lane.is_meant => wave.gain,
                    _ => 1.0,
                };
                let gains: Vec<f64> = self.lanes.iter().map(gain).collect();
                let made = samples.enumerate().map(|(place, sample)| (sample * gains[place % channels]) as f32);
                out.extend(made);
            }
            for lane in self.lanes.iter_mut().filter(|lane| lane.is_meant) {
                let is_over = lane.waves.front_mut().is_some_and(|wave| {
                    wave.count -= count;
                    wave.count == 0
                });
                if is_over {
                    lane.waves.pop_front();
                }
            }
        }
    }
}

impl Stream for Normalizing {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        for frame in samples.chunks_exact(self.lanes.len()) {
            for (lane, sample) in self.lanes.iter_mut().zip(frame).filter(|(lane, _)| lane.is_meant) {
                lane.hear((*sample).into(), self.longest, &self.speech);
            }
        }
        self.waiting.extend(samples);
        self.give(false, out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        for lane in self.lanes.iter_mut().filter(|lane| lane.is_meant) {
            lane.end(&self.speech);
        }
        self.give(true, out);
    }
}

// ----------------------------------------------------------------- acontrast --

fn contrast(options: &Options) -> Result<Custom, String> {
    let contrast = options.number("contrast", 33.0, 0.0, 100.0)? / 750.0;
    Ok(Custom::in_place(move |_| {
        Ok(move |samples: &mut [f32]| {
            for sample in samples {
                let turned = f64::from(*sample) * FRAC_PI_2;
                *sample = (turned + contrast * (4.0 * turned).sin()).sin() as f32;
            }
        })
    }))
}

// ------------------------------------------------------------------ acrusher --

#[derive(Clone, Copy)]
struct Crushing {
    levels: [f64; 2],
    /// How many steps there are up to full scale.
    steps: f64,
    /// Whether the steps are the same in decibels.
    is_log: bool,
    mix: f64,
    /// How much higher the steps are above zero than below.
    uneven: f64,
    /// How much of a step is a smooth way to the next one.
    smooth: f64,
}

impl Crushing {
    /// The nearest step.
    fn round(&self, sample: f64) -> f64 {
        let factor = if sample > 0.0 { self.uneven } else { 1.0 / self.uneven };
        let size = sample.abs() * factor;
        let root = (self.steps / 2.0).sqrt();
        let (place, level): (f64, &dyn Fn(f64) -> f64) = if self.is_log {
            if size < 1e-30 {
                return 0.0;
            }
            // ffmpeg counts these steps with 24 bits. With `bits=64`, as many people write
            // it, nothing but the sign is left of a sample, and that is what they hear.
            let place = (size.ln() * root + root * root) as f32;
            (place.into(), &|step| ((step - root * root) / root).exp())
        } else {
            (size * self.steps, &|step| step / self.steps)
        };
        let part = place - place.floor();
        // How far it is on the way to the next step.
        let way = match self.smooth > 0.0 {
            true => 0.5 - 0.5 * (PI * ((part - 0.5) / self.smooth + 0.5).clamp(0.0, 1.0)).cos(),
            false => f64::from(u8::from(part >= 0.5)),
        };
        let (low, high) = (level(place.floor()), level(place.floor() + 1.0));
        ((low + (high - low) * way) / factor).copysign(sample)
    }
}

fn crush(options: &Options) -> Result<Custom, String> {
    let level = |name: &str| options.number(name, 1.0, 0.015625, 64.0);
    let ways = [("lin", false), ("0", false), ("log", true), ("1", true)];
    let crushing = Crushing {
        levels: [level("level_in")?, level("level_out")?],
        steps: options.number("bits", 8.0, 1.0, 64.0)?.exp2() - 1.0,
        is_log: options.choice("mode", false, &ways)?,
        mix: options.number("mix", 0.5, 0.0, 1.0)?,
        uneven: options.number("dc", 1.0, 0.25, 4.0)?,
        smooth: options.number("aa", 0.5, 0.0, 1.0)?,
    };
    let held = options.number("samples", 1.0, 1.0, 250.0)?;
    let range = options.number("lforange", 20.0, 1.0, 250.0)?;
    let speed = options.number("lforate", 0.3, 0.01, 200.0)?;
    let moves = options.flag("lfo", false)?;
    let least = ((held + range / 2.0).min(250.0) - range).max(1.0);
    Ok(Custom::in_place(move |link| {
        let channels = link.channels();
        let step = speed / f64::from(link.rate);
        let (mut turned, mut count) = (0.0, 0.0);
        let mut last = vec![0.0; channels];
        Ok(move |samples: &mut [f32]| {
            for frame in samples.chunks_exact_mut(channels) {
                // Some samples are held for a while.
                let wanted = match moves {
                    true => least + range * (0.5 + 0.5 * f64::sin(TAU * turned)),
                    false => held,
                };
                turned = (turned + step) % 1.0;
                count += 1.0;
                let is_new = count >= (wanted + 0.5).floor();
                if is_new {
                    count = 0.0;
                }
                for (sample, last) in frame.iter_mut().zip(&mut last) {
                    let now = f64::from(*sample) * crushing.levels[0];
                    if is_new {
                        *last = now;
                    }
                    let now = *last * crushing.mix + now * (1.0 - crushing.mix);
                    let made = now * crushing.mix + crushing.round(now) * (1.0 - crushing.mix);
                    *sample = (made * crushing.levels[1]) as f32;
                }
            }
        })
    }))
}
