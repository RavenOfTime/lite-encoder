//! Filters for ears and voices: `headphone` and `dialoguenhance`.

use std::collections::VecDeque;

use lite_encoder::audio::{ChannelLayout, Convolver, Dialogue, Middle, Speaker, LONGEST_ANSWER};

use super::super::flow::{Ports, Work, Worker};
use super::super::more::{JointEntry, Several, Want};
use super::super::stage::{Sound, SoundLink};
use super::super::Options;
use super::entry::{Custom, Entry, Switch};
use super::{Stream, Streamed};
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::{Failure, EXIT_ERROR};
use crate::sound_filters::SPEAKERS;

pub const FILTERS: &[Entry] = &[Entry {
    name: "dialoguenhance",
    options: &[&["original"], &["enhance"], &["voice"]],
    switch: Switch::None,
    new: dialogue,
}];

pub const HEADPHONE: JointEntry = JointEntry {
    name: "headphone",
    options: &[&["map"], &["gain"], &["lfe"], &["type"], &["size"], &["hrir"]],
    has_enable: false,
    new: headphone,
};

// ------------------------------------------------------------ dialoguenhance --

/// The middle comes out a third louder in ffmpeg, whose windows have a sum of 4/3.
const LOUDER: f64 = 4.0 / 3.0;

fn dialogue(options: &Options) -> Result<Custom, String> {
    let middle = Middle {
        plain: (options.number("original", 1.0, 0.0, 1.0)? * LOUDER) as f32,
        speech: (options.number("enhance", 1.0, 0.0, 3.0)? * LOUDER) as f32,
        voice: options.number("voice", 2.0, 2.0, 32.0)? as f32,
    };
    let filter = Custom::new(move |link, _| {
        let to = SoundLink { layout: ChannelLayout::Surround30, ..link };
        Ok((Streamed::stage(Speaking(Dialogue::new(link.rate, middle)), to, 1.0), to))
    });
    Ok(filter.in_layout(ChannelLayout::Stereo))
}

struct Speaking(Dialogue);

impl Stream for Speaking {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        self.0.process(samples, out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        self.0.finish(out);
    }
}

// ----------------------------------------------------------------- headphone --

/// For each channel that comes in, decibels that everything gets quieter.
const ROOM: f64 = 3.0;

#[derive(Clone)]
struct Hearing {
    speakers: Vec<Speaker>,
    /// Whether all answers are in one sound.
    is_one: bool,
    gain: f64,
    low: f64,
}

fn headphone(options: &Options) -> Result<Several, String> {
    let map = options.get("map").filter(|map| !map.is_empty());
    let map = map.ok_or_else(|| options.wrong("map", "it has to be given, like FL|FR"))?;
    let speaker = |name: &str| {
        let known = SPEAKERS.iter().find(|(known, _)| *known == name.trim());
        known.map(|(_, speaker)| *speaker).ok_or_else(|| {
            options.wrong("map", &format!("`{name}` is not a channel like FL"))
        })
    };
    let speakers: Vec<Speaker> = map.split('|').map(speaker).collect::<Result<_, _>>()?;
    let ways = ["time", "freq", "0", "1"].map(|name| (name, ()));
    options.choice("type", (), &ways)?;
    options.number("size", 1024.0, 1024.0, 96_000.0)?;
    let forms = [("stereo", false), ("0", false), ("multich", true), ("1", true)];
    let hearing = Hearing {
        is_one: options.choice("hrir", false, &forms)?,
        gain: options.number("gain", 0.0, -20.0, 40.0)?,
        low: options.number("lfe", 0.0, -20.0, 40.0)?,
        speakers,
    };
    let answers = if hearing.is_one { 1 } else { hearing.speakers.len() };
    let inputs = vec![(Kind::Audio, Want::Any); 1 + answers];
    let several = Several::new(inputs, vec![Kind::Audio], move |given, spot| {
        let links = given.iter().map(|(link, _)| match link {
            AnyLink::Sound(link) => Ok(*link),
            _ => Err("this is for sound".to_string()),
        });
        let links: Vec<SoundLink> = links.collect::<Result<_, _>>()?;
        if given[1..].iter().any(|(_, is_endless)| *is_endless) {
            return Err("an answer to convolve with has no end".into());
        }
        let (link, others) = (links[0], &links[1..]);
        if hearing.speakers.len() < link.channels() {
            return Err(format!("`map` has to name all {} channels", link.channels()));
        }
        let needed = if hearing.is_one { 2 * link.channels() } else { 2 };
        if others.iter().any(|other| other.channels() < needed) {
            return Err(format!("each answer has to have {needed} channels"));
        }
        let to = SoundLink { layout: ChannelLayout::Stereo, ..link };
        let worker = Virtual {
            hearing: hearing.clone(),
            link,
            channels: others.iter().map(|other| other.channels()).collect(),
            is_real: spot.is_real,
            answers: vec![Vec::new(); others.len()],
            is_ready: false,
            ears: [Convolver::new(&[]), Convolver::new(&[])],
            low: None,
            pieces: VecDeque::new(),
            waiting: VecDeque::new(),
            made: [Vec::new(), Vec::new()],
        };
        Ok((Box::new(worker), vec![(AnyLink::Sound(to), given[0].1)]))
    });
    Ok(several.with_own_layouts())
}

/// Speakers around somebody who wears headphones.
struct Virtual {
    hearing: Hearing,
    link: SoundLink,
    /// How many channels each sound with answers has.
    channels: Vec<usize>,
    is_real: bool,
    /// What has come of them.
    answers: Vec<Vec<f32>>,
    is_ready: bool,
    /// For each ear the answers of all speakers.
    ears: [Convolver; 2],
    /// The channel for low frequencies, which comes from nowhere, and its gain.
    low: Option<(usize, f32)>,
    /// The start and the size of each piece that has not come out.
    pieces: VecDeque<(i64, usize)>,
    /// The low channel of those.
    waiting: VecDeque<f32>,
    made: [Vec<f32>; 2],
}

impl Virtual {
    /// All answers are there.
    fn prepare(&mut self) -> Result<(), Failure> {
        let speakers = self.link.layout.speakers();
        let least = ROOM * speakers.len() as f64;
        let factor = |level: f64| 10f64.powf((level - least) / 20.0) as f32;
        let gain = factor(self.hearing.gain);
        let mut ears = [Vec::new(), Vec::new()];
        for (channel, speaker) in speakers.iter().enumerate() {
            let Some(place) = self.hearing.speakers.iter().position(|named| named == speaker) else {
                let name = SPEAKERS.iter().find(|(_, known)| known == speaker).map_or("?", |known| known.0);
                let reason = format!("`headphone`: `map` does not name the channel {name}");
                return Err(Failure::new(EXIT_ERROR, reason));
            };
            let is_low = *speaker == Speaker::LowFrequency;
            if is_low {
                self.low = Some((channel, factor(self.hearing.gain + self.hearing.low)));
            }
            let (sound, first) = if self.hearing.is_one { (0, 2 * place) } else { (place, 0) };
            for (side, ear) in ears.iter_mut().enumerate() {
                let lane = self.answers[sound].iter().skip(first + side).step_by(self.channels[sound]);
                ear.push(if is_low { Vec::new() } else { lane.map(|part| part * gain).collect() });
            }
        }
        self.ears = ears.map(|answers| Convolver::new(&answers));
        Ok(())
    }

    fn give(&mut self, ports: &mut Ports) {
        let channels = self.link.channels();
        while let Some(&(start, size)) = self.pieces.front() {
            if self.made[0].len() < size * channels {
                return;
            }
            self.pieces.pop_front();
            let mut samples = vec![0.0; 2 * size];
            for (side, made) in self.made.iter_mut().enumerate() {
                let sums = made.chunks_exact(channels).map(|frame| frame.iter().sum::<f32>());
                samples.iter_mut().skip(side).step_by(2).zip(sums).for_each(|(sample, sum)| *sample = sum);
                made.drain(..size * channels);
            }
            for (frame, low) in samples.as_chunks_mut::<2>().0.iter_mut().zip(self.waiting.drain(..size)) {
                frame.iter_mut().for_each(|sample| *sample += low);
            }
            ports.output(0).push(Sound { samples, start, tags: None });
        }
    }
}

impl Worker for Virtual {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let others = self.answers.len();
        if ports.output(0).is_closed {
            (0..=others).for_each(|input| ports.input(input).close());
            return Ok(Work::Done);
        }
        if !self.is_ready {
            for (number, answer) in self.answers.iter_mut().enumerate() {
                while let Some(sound) = ports.input(1 + number).pop::<Sound>() {
                    answer.extend(sound.samples);
                }
                if answer.len() / self.channels[number] > LONGEST_ANSWER {
                    let reason = "`headphone`: an answer is too long".to_string();
                    return Err(Failure::new(EXIT_ERROR, reason));
                }
                if ports.input(1 + number).end.is_none() {
                    return Ok(Work::Needs(1 + number));
                }
            }
            self.is_ready = true;
            if self.is_real {
                self.prepare()?;
            }
        }
        if let Some(sound) = ports.input(0).pop::<Sound>() {
            let channels = self.link.channels();
            let size = sound.samples.len() / channels;
            if !self.is_real {
                ports.output(0).push(Sound { samples: vec![0.0; 2 * size], start: sound.start, tags: None });
                return Ok(Work::Some);
            }
            self.pieces.push_back((sound.start, size));
            let low = |frame: &[f32]| self.low.map_or(0.0, |(channel, gain)| frame[channel] * gain);
            self.waiting.extend(sound.samples.chunks_exact(channels).map(low));
            for (ear, made) in self.ears.iter_mut().zip(&mut self.made) {
                ear.process(&sound.samples, made);
            }
            self.give(ports);
            return Ok(Work::Some);
        }
        let Some(end) = ports.input(0).end else {
            return Ok(Work::Needs(0));
        };
        if self.is_real {
            for (ear, made) in self.ears.iter_mut().zip(&mut self.made) {
                ear.finish(made);
            }
            self.give(ports);
        }
        ports.output(0).end = Some(end);
        Ok(Work::Done)
    }
}
