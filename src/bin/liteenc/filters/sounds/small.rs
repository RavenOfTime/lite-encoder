//! Small filters about pieces of sound and their times, and sums of samples:
//! `aeval`, `asetnsamples`, `aselect`, `arealtime` and `rubberband`.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use lite_encoder::audio::{ChannelLayout, Resampler, Tempo, MAX_RATE, MIN_RATE};

use super::super::stage::{Sound, SoundLink, Stage};
use super::super::Options;
use super::curves::with_two;
use super::entry::{Custom, Entry, Switch};
use super::parts::{Both, Cutter};
use super::{Changed, Stream, Streamed};
use crate::expression::Expression;
use crate::run::Failure;
use crate::say::note;

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "aeval",
        options: &[&["exprs"], &["channel_layout", "c"]],
        switch: Switch::Skips,
        new: evaluate,
    },
    Entry {
        name: "asetnsamples",
        options: &[&["nb_out_samples", "n"], &["pad", "p"]],
        switch: Switch::None,
        new: cut,
    },
    Entry { name: "aselect", options: &[&["expr", "e"], &["outputs", "n"]], switch: Switch::None, new: select },
    Entry { name: "arealtime", options: &[&["limit"], &["speed"]], switch: Switch::None, new: wait },
    Entry {
        name: "rubberband",
        options: &[
            &["tempo"],
            &["pitch"],
            &["transients"],
            &["detector"],
            &["phase"],
            &["window"],
            &["smoothing"],
            &["formant"],
            &["pitchq"],
            &["channels"],
        ],
        switch: Switch::None,
        new: stretch,
    },
];

// --------------------------------------------------------------------- aeval --

const EVALUATED: [&str; 6] = ["ch", "n", "s", "t", "nb_in_channels", "nb_out_channels"];

fn evaluate(options: &Options) -> Result<Custom, String> {
    let text = options.get("exprs").filter(|text| !text.trim().is_empty());
    let text = text.ok_or_else(|| options.wrong("exprs", "it has to be given"))?;
    let sums: Vec<Expression> = text
        .split('|')
        .map(|text| Expression::of_pictures(&with_two(text, &["val"])?, &EVALUATED, &["val"]))
        .collect::<Result<_, String>>()
        .map_err(|reason| options.wrong("exprs", &reason))?;
    let layout = match options.get("channel_layout") {
        Some("same") => None,
        Some(name) => Some(ChannelLayout::from_name(name).ok_or_else(|| {
            options.wrong("channel_layout", &format!("`{name}` is not a layout like stereo"))
        })?),
        None => Some(ChannelLayout::for_channels(sums.len() as u16).ok_or_else(|| {
            options.wrong("exprs", &format!("there is no layout for {} channels", sums.len()))
        })?),
    };
    Ok(Custom::new(move |link, _| {
        let to = SoundLink { layout: layout.unwrap_or(link.layout), ..link };
        let (from, count) = (link.channels(), to.channels());
        // The last one is for all that follow.
        if sums.len() > count {
            return Err(format!("`aeval`: there are {} sums for {count} channels", sums.len()));
        }
        let sums = (0..count).map(|channel| sums[channel.min(sums.len() - 1)].clone()).collect();
        let evaluator = Evaluator { sums, from, rate: link.rate.into(), count: 0 };
        Ok((Box::new(evaluator), to))
    }))
}

struct Evaluator {
    /// For each channel that comes out.
    sums: Vec<Expression>,
    /// How many channels come in.
    from: usize,
    rate: f64,
    count: u64,
}

impl Stage<Sound> for Evaluator {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let mut samples = Vec::with_capacity(sound.samples.len() / self.from * self.sums.len());
        let mut values = [0.0, 0.0, self.rate, 0.0, self.from as f64, self.sums.len() as f64];
        for frame in sound.samples.chunks_exact(self.from) {
            values[1] = self.count as f64;
            values[3] = self.count as f64 / self.rate;
            self.count += 1;
            // A channel that is not there is the last one.
            let look = |_, channel: f64, _| {
                let place = if channel > 0.0 { channel as usize } else { 0 };
                f64::from(frame[place.min(frame.len() - 1)])
            };
            for (channel, sum) in self.sums.iter().enumerate() {
                values[0] = channel as f64;
                samples.push(sum.at(&values, &look) as f32);
            }
        }
        out.push_back(Sound { samples, start: sound.start, tags: sound.tags });
        Ok(())
    }
}

// --------------------------------------------------------------- asetnsamples --

fn cut(options: &Options) -> Result<Custom, String> {
    let count = options.number("nb_out_samples", 1024.0, 1.0, f64::from(i32::MAX))? as usize;
    let fills = options.flag("pad", true)?;
    Ok(Custom::new(move |link, _| Ok((Box::new(Cutter::new(link.channels(), count, fills)), link))))
}

// ------------------------------------------------------------------- aselect --

const SELECTED: [&str; 19] = [
    "n", "selected_n", "prev_selected_n", "TB", "pts", "t", "prev_pts", "prev_t", "prev_selected_pts",
    "prev_selected_t", "start_pts", "start_t", "consumed_samples_n", "consumed_sample_n", "samples_n",
    "sample_rate", "key", "pos", "scene",
];

fn select(options: &Options) -> Result<Custom, String> {
    if options.number("outputs", 1.0, 1.0, 1e9)? != 1.0 {
        return Err(options.wrong("outputs", "there is one output here; use `asplit` before"));
    }
    let sum = options.expression("expr", "1", &SELECTED)?;
    Ok(Custom::new(move |link, _| {
        let mut values = [f64::NAN; SELECTED.len()];
        values[..2].fill(0.0);
        (values[3], values[12], values[13]) = (1.0 / f64::from(link.rate), 0.0, 0.0);
        (values[15], values[16]) = (link.rate.into(), 1.0);
        Ok((Box::new(Selecting { sum: sum.clone(), values, link }), link))
    }))
}

struct Selecting {
    sum: Expression,
    /// Those of [`SELECTED`].
    values: [f64; SELECTED.len()],
    link: SoundLink,
}

impl Stage<Sound> for Selecting {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let (start, rate) = (sound.start as f64, f64::from(self.link.rate));
        let count = (sound.samples.len() / self.link.channels()) as f64;
        let values = &mut self.values;
        (values[4], values[5], values[14]) = (start, start / rate, count);
        if values[10].is_nan() {
            (values[10], values[11]) = (start, start / rate);
        }
        if self.sum.of(values) != 0.0 {
            (values[2], values[8], values[9]) = (values[0], start, start / rate);
            values[1] += 1.0;
            values[12] += count;
            values[13] += count;
            out.push_back(sound);
        }
        let values = &mut self.values;
        values[0] += 1.0;
        (values[6], values[7]) = (values[4], values[5]);
        Ok(())
    }
}

// ----------------------------------------------------------------- arealtime --

fn wait(options: &Options) -> Result<Custom, String> {
    let limit = options.seconds("limit")?.unwrap_or(2.0).max(0.0);
    let speed = options.number("speed", 1.0, f64::MIN_POSITIVE, f64::MAX)?;
    Ok(Custom::steady(move |link, _| {
        let mut begin: Option<(Instant, f64)> = None;
        let rate = f64::from(link.rate);
        Ok(Box::new(Changed(move |_: &mut [f32], start: i64| {
            let now = Instant::now();
            let time = start as f64 / rate / speed;
            let (since, first) = *begin.get_or_insert((now, time));
            let left = time - first - now.duration_since(since).as_secs_f64();
            // After a gap in the times it starts anew.
            if left.abs() > limit {
                begin = Some((now, time));
            } else if left > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(left));
            }
        })))
    }))
}

// ---------------------------------------------------------------- rubberband --

/// How it works in the library that ffmpeg uses for it, which is not in here.
const HINTS: [(&str, &[&str]); 8] = [
    ("transients", &["crisp", "mixed", "smooth"]),
    ("detector", &["compound", "percussive", "soft"]),
    ("phase", &["laminar", "independent"]),
    ("window", &["standard", "short", "long"]),
    ("smoothing", &["off", "on"]),
    ("formant", &["shifted", "preserved"]),
    ("pitchq", &["speed", "quality", "consistency"]),
    ("channels", &["apart", "together"]),
];

fn stretch(options: &Options) -> Result<Custom, String> {
    let tempo = options.number("tempo", 1.0, 0.01, 100.0)?;
    let pitch = options.number("pitch", 1.0, 0.01, 100.0)?;
    for (name, known) in HINTS {
        let known: Vec<(&str, usize)> = known.iter().enumerate().map(|(place, name)| (*name, place)).collect();
        if options.choice(name, 0, &known)? > 0 {
            if name == "formant" {
                return Err(options.wrong(name, "the sound of a voice moves with its pitch here"));
            }
            note!("`rubberband`: `{name}` changes nothing here");
        }
    }
    Ok(Custom::new(move |link, _| {
        // Sound that is played faster is higher too, and longer sound makes up for
        // the time.
        let slower = tempo / pitch;
        let first = Streamed::stage(Slowed::new(link, slower), link, 1.0 / slower);
        if pitch == 1.0 {
            return Ok((first, link));
        }
        let scale = (f64::from(MAX_RATE) / pitch.max(1.0)).min(48_000.0 * 16.0).floor();
        let (from, to) = ((scale * pitch).round() as u32, scale as u32);
        if from < MIN_RATE || to < MIN_RATE {
            return Err(format!("`rubberband`: a pitch of {pitch} is too far away"));
        }
        let resampler = Resampler::new(link.channels() as u16, from, to).map_err(|e| e.to_string())?;
        let second = Streamed::stage(Played(resampler), link, 1.0 / pitch);
        Ok((Box::new(Both { first, second }), link))
    }))
}

/// Sound at another speed that sounds as high as before.
enum Slowed {
    Same,
    Other(Box<Tempo>),
}

impl Slowed {
    fn new(link: SoundLink, tempo: f64) -> Self {
        match tempo == 1.0 {
            true => Slowed::Same,
            false => Slowed::Other(Box::new(Tempo::new(link.channels(), link.rate, tempo))),
        }
    }
}

impl Stream for Slowed {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        match self {
            Slowed::Same => out.extend(samples),
            Slowed::Other(tempo) => tempo.process(samples, out),
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        if let Slowed::Other(tempo) = self {
            tempo.finish(out);
        }
    }
}

struct Played(Resampler);

impl Stream for Played {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        self.0.process(samples, out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        self.0.flush(out);
    }
}
