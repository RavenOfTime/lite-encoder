//! Small filters: `volume` with more than a number, and `aloop`.

use std::collections::VecDeque;

use super::super::stage::{Sound, Stage};
use super::super::Options;
use super::entry::{Custom, Entry, Length, Switch};
use super::Changed;
use crate::expression::Expression;
use crate::run::{Failure, EXIT_ERROR};
use crate::sound_filters::signed_gain;

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "volume",
        options: &[
            &["volume"],
            &["precision"],
            &["eval"],
            &["replaygain"],
            &["replaygain_preamp"],
            &["replaygain_noclip"],
        ],
        switch: Switch::Skips,
        new: volume,
    },
    Entry {
        name: "aloop",
        options: &[&["loop"], &["size"], &["start"], &["time"]],
        switch: Switch::None,
        new: repeat,
    },
];

/// What `volume` can go by.
const NAMES: [&str; 12] = [
    "n", "nb_channels", "nb_consumed_samples", "nb_samples", "pos", "pts", "sample_rate",
    "startpts", "startt", "t", "tb", "volume",
];

/// `volume=0.5+0.5*sin(t):eval=frame`.
fn volume(options: &Options) -> Result<Custom, String> {
    let is_coarse = match options.get("precision").unwrap_or("float") {
        "fixed" | "0" => true,
        "float" | "1" | "double" | "2" => false,
        _ => return Err(options.wrong("precision", "there are fixed, float and double")),
    };
    let each_time = match options.get("eval").unwrap_or("once") {
        "once" | "0" => false,
        "frame" | "1" => true,
        _ => return Err(options.wrong("eval", "there are once and frame")),
    };
    if !matches!(options.get("replaygain").unwrap_or("drop"), "drop" | "0" | "ignore" | "1") {
        return Err(options.wrong("replaygain", "there are drop and ignore"));
    }
    options.number("replaygain_preamp", 0.0, -15.0, 15.0)?;
    let text = options.get("volume").unwrap_or("1").to_string();
    // A number with `dB` is no expression, and cannot change.
    let sum = match text.strip_suffix("dB") {
        Some(_) => Expression::new(&signed_gain(&text)?.to_string(), &NAMES)?,
        None => options.expression("volume", "1", &NAMES)?,
    };
    // As in ffmpeg, which then counts with 8 bits behind the point.
    let rounded = move |gain: f64| match is_coarse {
        true => (gain * 256.0 + 0.5).floor() / 256.0,
        false => gain,
    };
    Ok(Custom::steady(move |link, _| {
        let sum = sum.clone();
        let (channels, rate) = (link.channels(), f64::from(link.rate));
        let mut values = [f64::NAN; NAMES.len()];
        values[1] = channels as f64;
        values[6] = rate;
        values[10] = 1.0 / rate;
        let mut now = sum.of(&values);
        if !each_time && !now.is_finite() {
            return Err(format!("`volume`: `{text}` is not a number before there is any sound"));
        }
        let mut count = 0.0;
        Ok(Box::new(Changed(move |samples: &mut [f32], start: i64| {
            if each_time {
                let start = start as f64;
                values[0] = count;
                (values[5], values[9]) = (start, start / rate);
                if count == 0.0 {
                    (values[7], values[8]) = (start, start / rate);
                }
                values[11] = if now.is_finite() { now } else { 0.0 };
                now = sum.of(&values);
                count += 1.0;
            }
            let gain = if now.is_finite() { rounded(now) } else { 0.0 };
            samples.iter_mut().for_each(|sample| *sample = (f64::from(*sample) * gain) as f32);
        })))
    }))
}

// --------------------------------------------------------------------- aloop --

/// The most samples of all channels that are kept to be heard again.
const MOST_KEPT: usize = 1 << 28;

fn repeat(options: &Options) -> Result<Custom, String> {
    let rounds = options.number("loop", 0.0, -1.0, f64::from(i32::MAX))? as i64;
    let size = options.number("size", 0.0, 0.0, f64::from(i32::MAX))? as usize;
    let start = options.number("start", 0.0, -1.0, 9e15)?.max(0.0) as u64;
    let time = options.seconds("time")?;
    let filter = Custom::new(move |link, _| {
        let skips = time.map_or(start, |time| (time * f64::from(link.rate)).round().max(0.0) as u64);
        let stage = Repeating {
            channels: link.channels(),
            skips,
            size: size * link.channels(),
            rounds: if size == 0 { 0 } else { rounds },
            kept: Vec::new(),
            waiting: Vec::new(),
            at: None,
        };
        Ok((Box::new(stage), link))
    });
    Ok(if rounds < 0 && size > 0 { filter.with_length(Length::Endless) } else { filter })
}

/// Gives a part of the sound again and again.
struct Repeating {
    channels: usize,
    /// How many samples of each channel come before it.
    skips: u64,
    /// How many samples it has for all channels.
    size: usize,
    /// How often it is still to come again; less than 0 is without end.
    rounds: i64,
    kept: Vec<f32>,
    /// What came with its end.
    waiting: Vec<f32>,
    /// Where the next output starts.
    at: Option<i64>,
}

impl Repeating {
    fn give(&mut self, samples: Vec<f32>, out: &mut VecDeque<Sound>) {
        let start = self.at.unwrap_or(0);
        if !samples.is_empty() {
            self.at = Some(start + (samples.len() / self.channels) as i64);
            out.push_back(Sound { samples, start, tags: None });
        }
    }
}

impl Stage<Sound> for Repeating {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        self.at.get_or_insert(sound.start);
        let mut samples = sound.samples;
        if self.rounds != 0 {
            let before = (samples.len() / self.channels).min(usize::try_from(self.skips).unwrap_or(usize::MAX));
            self.skips -= before as u64;
            let wanted = &samples[before * self.channels..];
            let part = wanted.len().min(self.size - self.kept.len());
            if self.kept.len() + part > MOST_KEPT {
                let reason = "`aloop`: this is too long to be kept in memory".to_string();
                return Err(Failure::new(EXIT_ERROR, reason));
            }
            self.kept.extend(&wanted[..part]);
            if self.kept.len() == self.size {
                self.waiting = samples.split_off(before * self.channels + part);
            }
        }
        self.give(samples, out);
        Ok(())
    }

    fn go_on(&mut self, out: &mut VecDeque<Sound>) -> Result<bool, Failure> {
        if self.rounds != 0 && self.kept.len() == self.size {
            // Short parts come several times at once.
            let several = (4096 * self.channels).div_ceil(self.size);
            let rounds = if self.rounds < 0 { several } else { several.min(self.rounds as usize) };
            self.rounds -= if self.rounds < 0 { 0 } else { rounds as i64 };
            self.give(self.kept.repeat(rounds), out);
            return Ok(true);
        }
        let waiting = std::mem::take(&mut self.waiting);
        self.give(waiting, out);
        Ok(false)
    }

    /// If the end comes before the part is complete, it is what there is.
    fn finish(&mut self, end: i64, out: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        if self.kept.is_empty() || self.kept.len() == self.size {
            return Ok(self.at.unwrap_or(end));
        }
        self.size = self.kept.len();
        while self.rounds > 0 {
            self.go_on(out)?;
        }
        Ok(self.at.unwrap_or(end))
    }
}
