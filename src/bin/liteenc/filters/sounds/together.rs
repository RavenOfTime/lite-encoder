//! Filters that listen to two sounds at once: `asdr`, `asisdr`, `axcorrelate`,
//! `sidechaincompress`, `sidechaingate`, `amultiply` and `afir`.

use std::collections::VecDeque;

use lite_encoder::audio::{ChannelLayout, Compressor, Convolver, Gate, Heard, Mixer, LONGEST_ANSWER};

use super::super::loud::{compression, COMPRESSOR_OPTIONS};
use super::cleaning::gating;
use super::super::flow::{Ports, Work, Worker};
use super::super::more::{short, JointEntry, Several, Want};
use super::super::stage::{Sound, SoundLink, Spot};
use super::super::Options;
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::{Failure, EXIT_ERROR};

pub const JOINTS: &[JointEntry] = &[
    JointEntry { name: "asdr", options: &[], has_enable: false, new: |_| Ok(ratio("asdr", "SDR")) },
    JointEntry {
        name: "asisdr",
        options: &[],
        has_enable: false,
        new: |_| Ok(ratio("asisdr", "SI-SDR")),
    },
    JointEntry {
        name: "axcorrelate",
        options: &[&["size"], &["algo"]],
        has_enable: false,
        new: correlation,
    },
    JointEntry {
        name: "afir",
        options: &[
            &["dry"],
            &["wet"],
            &["length"],
            &["gtype"],
            &["irnorm"],
            &["irlink"],
            &["irgain"],
            &["irfmt"],
            &["maxir"],
            &["response"],
            &["channel"],
            &["size"],
            &["rate"],
            &["minp"],
            &["maxp"],
            &["nbirs"],
            &["ir"],
            &["precision"],
            &["irload"],
        ],
        has_enable: false,
        new: convolution,
    },
    super::steep::ACROSSOVER,
    super::ears::HEADPHONE,
    JointEntry {
        name: "sidechaincompress",
        options: COMPRESSOR_OPTIONS,
        has_enable: false,
        new: sidechain_compressor,
    },
    JointEntry {
        name: "sidechaingate",
        options: super::GATE_OPTIONS,
        has_enable: true,
        new: sidechain_gate,
    },
    JointEntry { name: "amultiply", options: &[], has_enable: false, new: |_| Ok(product()) },
];

/// What is made of as many samples of two sounds.
pub trait Blend {
    /// Put samples behind `out`. If there are fewer than came in, the rest
    /// follows later.
    fn blend(&mut self, first: &[f32], second: &[f32], out: &mut Vec<f32>);

    fn finish(&mut self, out: &mut Vec<f32>) {
        let _ = out;
    }
}

/// Two sounds that go on side by side, until one of them ends.
struct Blended<B> {
    blend: B,
    /// Samples of all channels that wait for those of the other sound.
    waiting: [Vec<f32>; 2],
    channels: [usize; 2],
    /// How many channels go out.
    made: usize,
    /// The time of the next sample to come in, and to go out.
    at: [Option<i64>; 2],
    out: Option<i64>,
}

/// A joint of two sounds. What `make` returns blends them, with as many channels
/// as it says.
pub fn pair<B: Blend + 'static>(
    has_own_layouts: bool,
    make: impl Fn([SoundLink; 2], &Spot) -> Result<(B, SoundLink), String> + Send + Sync + 'static,
) -> Several {
    let several =
        Several::new(vec![(Kind::Audio, Want::Any); 2], vec![Kind::Audio], move |given, spot| {
            let (AnyLink::Sound(first), AnyLink::Sound(second)) = (given[0].0, given[1].0) else {
                return Err("this is for sound".into());
            };
            let (blend, link) = make([first, second], spot)?;
            let worker = Blended {
                blend,
                waiting: Default::default(),
                channels: [first.channels(), second.channels()],
                made: link.channels(),
                at: [None; 2],
                out: None,
            };
            Ok((Box::new(worker), vec![(AnyLink::Sound(link), given[0].1 && given[1].1)]))
        });
    if has_own_layouts { several.with_own_layouts() } else { several }
}

impl<B: Blend> Blended<B> {
    fn give(&mut self, samples: Vec<f32>, ports: &mut Ports) {
        if !samples.is_empty() {
            let start = self.out.unwrap_or(0);
            self.out = Some(start + (samples.len() / self.made) as i64);
            ports.output(0).push(Sound { samples, start, tags: None });
        }
    }
}

impl<B: Blend> Worker for Blended<B> {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        for input in 0..2 {
            if !self.waiting[input].is_empty() && !ports.output(0).is_closed {
                continue;
            }
            let sound = if ports.output(0).is_closed { None } else { ports.input(input).pop::<Sound>() };
            let Some(sound) = sound else {
                if ports.input(input).end.is_none() && !ports.output(0).is_closed {
                    return Ok(Work::Needs(input));
                }
                let mut samples = Vec::new();
                self.blend.finish(&mut samples);
                self.give(samples, ports);
                ports.output(0).end = Some(self.out.unwrap_or(0));
                (0..2).for_each(|input| ports.input(input).close());
                return Ok(Work::Done);
            };
            // Gaps are silent, and nothing is heard twice.
            let place = *self.at[input].get_or_insert(sound.start);
            let channels = self.channels[input];
            let gap = usize::try_from(sound.start - place).unwrap_or(0);
            let early = usize::try_from(place - sound.start).unwrap_or(0);
            let count = sound.samples.len() / channels;
            self.waiting[input].resize(gap * channels, 0.0);
            self.waiting[input].extend(sound.samples.iter().skip(early * channels));
            self.at[input] = Some(place + (gap + count.saturating_sub(early)) as i64);
            if input == 0 {
                self.out.get_or_insert(sound.start);
            }
            if self.waiting[input].is_empty() {
                return Ok(Work::Some);
            }
        }
        let [first, second] = [0, 1].map(|input| self.waiting[input].len() / self.channels[input]);
        let count = first.min(second);
        let taken = [0, 1].map(|input| {
            let rest = self.waiting[input].split_off(count * self.channels[input]);
            std::mem::replace(&mut self.waiting[input], rest)
        });
        let mut samples = Vec::with_capacity(count * self.made);
        self.blend.blend(&taken[0], &taken[1], &mut samples);
        self.give(samples, ports);
        Ok(Work::Some)
    }
}

// ---------------------------------------------------------- asdr and asisdr --

/// How much stronger the first sound is than what the second one lacks of it.
struct Ratio {
    name: &'static str,
    text: &'static str,
    /// The sums of the squares of both, and of their products, by channels.
    sums: Vec<[f64; 3]>,
    spot: Spot,
}

fn ratio(name: &'static str, text: &'static str) -> Several {
    pair(false, move |[link, _], spot| {
        Ok((Ratio { name, text, sums: vec![[0.0; 3]; link.channels()], spot: *spot }, link))
    })
}

impl Blend for Ratio {
    fn blend(&mut self, first: &[f32], second: &[f32], out: &mut Vec<f32>) {
        let channels = self.sums.len();
        for (a, b) in first.chunks_exact(channels).zip(second.chunks_exact(channels)) {
            for ((a, b), sums) in a.iter().zip(b).zip(&mut self.sums) {
                let (a, b) = (f64::from(*a), f64::from(*b));
                *sums = [sums[0] + a * a, sums[1] + b * b, sums[2] + a * b];
            }
        }
        out.extend(first);
    }
}

impl Drop for Ratio {
    fn drop(&mut self) {
        for (channel, [first, second, both]) in self.sums.iter().enumerate() {
            // The second one may have any volume for `asisdr`.
            let (like, left) = if self.name == "asdr" {
                (*first, first - 2.0 * both + second)
            } else {
                let like = if *second > 0.0 { both * both / second } else { 0.0 };
                (like, first - like)
            };
            let ratio = short(10.0 * (like / left.max(0.0)).log10(), 6);
            self.spot.say(self.name, format_args!("{} ch{channel}: {ratio} dB", self.text));
        }
    }
}

// --------------------------------------------------------------- axcorrelate --

/// How alike the next samples of both sounds are, from -1 to 1.
struct Correlation {
    size: usize,
    /// Whether what both have as their mean is left out.
    is_centred: bool,
    lanes: Vec<Lane>,
}

/// The samples of one channel that are looked at, and their sums.
#[derive(Clone, Default)]
struct Lane {
    pairs: VecDeque<(f64, f64)>,
    sums: [f64; 5],
}

impl Lane {
    fn add(&mut self, (a, b): (f64, f64), sign: f64) {
        for (sum, value) in self.sums.iter_mut().zip([a, b, a * a, b * b, a * b]) {
            *sum += sign * value;
        }
    }

    /// Move on by one, and say how alike they are once there are enough.
    fn next(&mut self, pair: (f64, f64), size: usize, is_centred: bool) -> Option<f32> {
        self.add(pair, 1.0);
        self.pairs.push_back(pair);
        if self.pairs.len() < size {
            return None;
        }
        let [a, b, aa, bb, ab] = self.sums;
        let share = if is_centred { 1.0 / size as f64 } else { 0.0 };
        let power = (aa - a * a * share) * (bb - b * b * share);
        let alike = if power > 1e-18 { (ab - a * b * share) / power.sqrt() } else { 0.0 };
        if let Some(gone) = self.pairs.pop_front() {
            self.add(gone, -1.0);
        }
        Some(alike.clamp(-1.0, 1.0) as f32)
    }
}

fn correlation(options: &Options) -> Result<Several, String> {
    let size = options.number("size", 256.0, 2.0, 131_072.0)? as usize;
    let ways = [("slow", true), ("fast", false), ("best", true), ("0", true), ("1", false), ("2", true)];
    let is_centred = options.choice("algo", true, &ways)?;
    Ok(pair(false, move |[link, _], _| {
        let lanes = vec![Lane::default(); link.channels()];
        Ok((Correlation { size, is_centred, lanes }, link))
    }))
}

impl Blend for Correlation {
    fn blend(&mut self, first: &[f32], second: &[f32], out: &mut Vec<f32>) {
        let channels = self.lanes.len();
        for (a, b) in first.chunks_exact(channels).zip(second.chunks_exact(channels)) {
            for ((a, b), lane) in a.iter().zip(b).zip(&mut self.lanes) {
                let pair = (f64::from(*a), f64::from(*b));
                out.extend(lane.next(pair, self.size, self.is_centred));
            }
        }
    }

    /// Behind the end there is silence.
    fn finish(&mut self, out: &mut Vec<f32>) {
        if self.lanes.iter().all(|lane| lane.pairs.is_empty()) {
            return;
        }
        let silence = vec![0.0; (self.size - 1) * self.lanes.len()];
        self.blend(&silence, &silence, out);
    }
}

// ---------------------------------------------------- sidechains, amultiply --

/// The first sound, which the second one makes quieter.
struct Sidechain<F> {
    work: F,
}

impl<F: FnMut(&mut [f32], &mut [f32])> Blend for Sidechain<F> {
    fn blend(&mut self, first: &[f32], second: &[f32], out: &mut Vec<f32>) {
        let from = out.len();
        out.extend(first);
        (self.work)(&mut out[from..], &mut second.to_vec());
    }
}

/// `work` gets as many samples of both, and changes the first ones.
fn sidechain<F: FnMut(&mut [f32], &mut [f32]) + 'static>(
    make: impl Fn([SoundLink; 2]) -> F + Send + Sync + 'static,
) -> Several {
    pair(true, move |links, _| Ok((Sidechain { work: make(links) }, links[0])))
}

fn louder(samples: &mut [f32], factor: f64) {
    if factor != 1.0 {
        samples.iter_mut().for_each(|sample| *sample = (f64::from(*sample) * factor) as f32);
    }
}

fn sidechain_compressor(options: &Options) -> Result<Several, String> {
    let (compression, [before, heard, after], mix) = compression(options)?;
    Ok(sidechain(move |[link, other]| {
        let mut compressor = Compressor::new(link.channels(), link.rate, compression);
        move |samples: &mut [f32], others: &mut [f32]| {
            louder(samples, before);
            louder(others, heard);
            compressor.process_by(samples, Heard::Other(others, other.channels()), after, mix);
        }
    }))
}

fn sidechain_gate(options: &Options) -> Result<Several, String> {
    let (gating, [before, heard, after]) = gating(options)?;
    Ok(sidechain(move |[link, other]| {
        let mut gate = Gate::new(link.channels(), link.rate, gating);
        move |samples: &mut [f32], others: &mut [f32]| {
            louder(others, heard);
            gate.process(samples, Heard::Other(others, other.channels()), before * after);
        }
    }))
}

fn product() -> Several {
    pair(false, |[link, _], _| {
        let work = |samples: &mut [f32], others: &mut [f32]| {
            samples.iter_mut().zip(others).for_each(|(sample, other)| *sample *= *other);
        };
        Ok((Sidechain { work }, link))
    })
}

// --------------------------------------------------------------------- afir --

/// How the answers of `afir` are made ready.
#[derive(Clone, Copy)]
struct Preparing {
    /// The part of them that counts.
    length: f64,
    /// Which sum of powers becomes 1; less than 0 is none of them.
    norm: f64,
    /// Whether the loudest channel says how loud all of them are.
    is_linked: bool,
    gain: f64,
    is_mono: bool,
    longest: f64,
}

impl Preparing {
    /// The answer for each channel of `to` from a sound with the speakers of `from`.
    fn answers(&self, sound: Vec<f32>, from: ChannelLayout, to: ChannelLayout) -> Result<Vec<Vec<f32>>, Failure> {
        let (mut sound, mut channels) = (sound, from.channels());
        let wanted = if self.is_mono { ChannelLayout::Mono } else { to };
        // One channel is good for all.
        if channels != wanted.channels() && channels > 1 {
            let mut mixed = Vec::new();
            Mixer::new(from, wanted).process(&sound, &mut mixed)?;
            (sound, channels) = (mixed, wanted.channels());
        }
        let count = ((sound.len() / channels) as f64 * self.length).max(1.0) as usize;
        let own = |channel| sound.iter().skip(channel).step_by(channels).copied().collect();
        let mut answers: Vec<Vec<f32>> = (0..channels).map(own).collect();
        if self.norm >= 0.0 {
            let size = |answer: &Vec<f32>| {
                let parts = answer.iter().map(|part| f64::from(*part));
                if self.norm == 0.0 {
                    return parts.sum::<f64>().abs();
                }
                parts.map(|part| part.abs().powf(self.norm)).sum::<f64>().powf(1.0 / self.norm)
            };
            let sizes: Vec<f64> = answers.iter().map(size).collect();
            let most = sizes.iter().copied().fold(0.0, f64::max);
            for (answer, size) in answers.iter_mut().zip(sizes) {
                let size = if self.is_linked { most } else { size };
                if size > 0.0 {
                    answer.iter_mut().for_each(|part| *part = (f64::from(*part) / size) as f32);
                }
            }
        }
        // What is cut off has counted for the norm.
        answers.iter_mut().for_each(|answer| answer.truncate(count));
        let gain = self.gain as f32;
        answers.iter_mut().flatten().for_each(|part| *part *= gain);
        Ok((0..to.channels()).map(|channel| answers[channel.min(channels - 1)].clone()).collect())
    }
}

fn convolution(options: &Options) -> Result<Several, String> {
    if options.flag("response", false)? {
        return Err(options.wrong("response", "pictures of it are not done here"));
    }
    options.number("minp", 8192.0, 1.0, 65_536.0)?;
    options.number("maxp", 8192.0, 8.0, 65_536.0)?;
    options.choice("precision", (), &["auto", "float", "double"].map(|name| (name, ())))?;
    options.choice("irload", (), &["init", "access"].map(|name| (name, ())))?;
    let dry = options.number("dry", 1.0, 0.0, 10.0)?;
    let wet = options.number("wet", 1.0, 0.0, 10.0)?;
    let preparing = Preparing {
        length: options.number("length", 1.0, 0.0, 1.0)?,
        norm: options.number("irnorm", 1.0, -1.0, 2.0)?,
        is_linked: options.flag("irlink", true)?,
        gain: options.number("irgain", 1.0, 0.0, 1.0)? * dry * wet,
        is_mono: options.choice("irfmt", false, &[("mono", true), ("input", false)])?,
        longest: options.number("maxir", 30.0, 0.1, 60.0)?,
    };
    let answers = options.number("nbirs", 1.0, 1.0, 32.0)? as usize;
    let chosen = options.number("ir", 0.0, 0.0, 31.0)? as usize;
    if chosen >= answers {
        return Err(options.wrong("ir", &format!("there are only {answers}")));
    }
    let inputs = vec![(Kind::Audio, Want::Any); 1 + answers];
    let several = Several::new(inputs, vec![Kind::Audio], move |given, spot| {
        let (AnyLink::Sound(link), AnyLink::Sound(answer)) = (given[0].0, given[1 + chosen].0) else {
            return Err("this is for sound".into());
        };
        if given[1 + chosen].1 {
            return Err("the sound to convolve with has no end".into());
        }
        let worker = Convolution {
            answers,
            chosen: 1 + chosen,
            preparing,
            links: [link, answer],
            is_real: spot.is_real,
            sound: Some(Vec::new()),
            convolver: Convolver::new(&[]),
            pieces: VecDeque::new(),
            made: Vec::new(),
        };
        Ok((Box::new(worker), vec![(AnyLink::Sound(link), given[0].1)]))
    });
    Ok(several.with_own_layouts())
}

struct Convolution {
    /// How many sounds there are to convolve with, and which input has the one that
    /// is used.
    answers: usize,
    chosen: usize,
    preparing: Preparing,
    links: [SoundLink; 2],
    is_real: bool,
    /// What has come of the sound to convolve with, until it has ended.
    sound: Option<Vec<f32>>,
    convolver: Convolver,
    /// The start and the size of each piece that has not come out.
    pieces: VecDeque<(i64, usize)>,
    made: Vec<f32>,
}

impl Convolution {
    fn give(&mut self, ports: &mut Ports) {
        while self.pieces.front().is_some_and(|(_, size)| *size <= self.made.len()) {
            if let Some((start, size)) = self.pieces.pop_front() {
                let samples = self.made.drain(..size).collect();
                ports.output(0).push(Sound { samples, start, tags: None });
            }
        }
    }
}

impl Worker for Convolution {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let [link, answer] = self.links;
        // The others can only be chosen while it runs, which is not done here.
        (1..=self.answers).filter(|other| *other != self.chosen).for_each(|other| ports.input(other).close());
        if ports.output(0).is_closed {
            [0, self.chosen].into_iter().for_each(|input| ports.input(input).close());
            return Ok(Work::Done);
        }
        if let Some(all) = &mut self.sound {
            if let Some(sound) = ports.input(self.chosen).pop::<Sound>() {
                all.extend(sound.samples);
                let most = (self.preparing.longest * f64::from(answer.rate)) as usize;
                if all.len() / answer.channels() > most.min(LONGEST_ANSWER) {
                    let reason = format!("`afir`: the second sound is longer than {} s", self.preparing.longest);
                    return Err(Failure::new(EXIT_ERROR, reason));
                }
                return Ok(Work::Some);
            }
            if ports.input(self.chosen).end.is_none() {
                return Ok(Work::Needs(self.chosen));
            }
            let all = std::mem::take(all);
            self.sound = None;
            if self.is_real {
                let answers = self.preparing.answers(all, answer.layout, link.layout)?;
                self.convolver = Convolver::new(&answers);
            }
        }
        if let Some(sound) = ports.input(0).pop::<Sound>() {
            self.pieces.push_back((sound.start, sound.samples.len()));
            match self.is_real {
                true => self.convolver.process(&sound.samples, &mut self.made),
                false => self.made.extend(&sound.samples),
            }
            self.give(ports);
            return Ok(Work::Some);
        }
        let Some(end) = ports.input(0).end else {
            return Ok(Work::Needs(0));
        };
        self.convolver.finish(&mut self.made);
        self.give(ports);
        ports.output(0).end = Some(end);
        Ok(Work::Done)
    }
}

