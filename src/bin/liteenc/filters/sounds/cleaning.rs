//! Filters against noise, clicks and other damage: `afftdn`, `anlmdn`,
//! `adeclick`, `adeclip`, `agate` and `deesser`.

use std::collections::VecDeque;

use lite_encoder::audio::{
    Alike, AlikeMean, Deesser, Deessing, Denoiser, Denoising, Fault, Gate, Gating, Heard, NoiseLink,
    NoiseProfile, Repair, Repairer, NOISE_BANDS,
};

use super::super::stage::{SoundLink, Spot};
use super::super::Options;
use super::entry::{Custom, Entry, Switch};
use super::{Changed, Stream};
use crate::run::Failure;
use super::super::loud::level_within;

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "afftdn",
        options: &[
            &["noise_reduction", "nr"],
            &["noise_floor", "nf"],
            &["noise_type", "nt"],
            &["band_noise", "bn"],
            &["residual_floor", "rf"],
            &["track_noise", "tn"],
            &["track_residual", "tr"],
            &["output_mode", "om"],
            &["adaptivity", "ad"],
            &["floor_offset", "fo"],
            &["noise_link", "nl"],
            &["band_multiplier", "bm"],
            &["sample_noise", "sn"],
            &["gain_smooth", "gs"],
        ],
        switch: Switch::Hears,
        new: denoise,
    },
    Entry {
        name: "anlmdn",
        options: &[
            &["strength", "s"],
            &["patch", "p"],
            &["research", "r"],
            &["output", "o"],
            &["smooth", "m"],
        ],
        switch: Switch::Hears,
        new: mean_of_alike,
    },
    Entry {
        name: "adeclick",
        options: &[
            &["window", "w"],
            &["overlap", "o"],
            &["arorder", "a"],
            &["threshold", "t"],
            &["burst", "b"],
            &["method", "m"],
        ],
        switch: Switch::Hears,
        new: |options| repair(options, false),
    },
    Entry {
        name: "adeclip",
        options: &[
            &["window", "w"],
            &["overlap", "o"],
            &["arorder", "a"],
            &["threshold", "t"],
            &["hsize", "n"],
            &["method", "m"],
        ],
        switch: Switch::Hears,
        new: |options| repair(options, true),
    },
    Entry {
        name: "agate",
        options: super::GATE_OPTIONS,
        switch: Switch::Skips,
        new: gate,
    },
    Entry {
        name: "deesser",
        options: &[&["i"], &["m"], &["f"], &["s"]],
        switch: Switch::Skips,
        new: deess,
    },
];

/// What comes out of a filter that takes something away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Output {
    Input,
    Rest,
    /// What it took away.
    Taken,
}

impl Output {
    fn of(self, before: f32, after: f32) -> f32 {
        match self {
            Output::Input => before,
            Output::Rest => after,
            Output::Taken => before - after,
        }
    }
}

/// Sound on its way past a filter that is late.
struct Bypass {
    waiting: VecDeque<f32>,
    output: Output,
}

impl Bypass {
    /// `late` counts the samples of all channels.
    fn new(late: usize, output: Output) -> Self {
        Bypass { waiting: VecDeque::from(vec![0.0; late]), output }
    }

    fn push(&mut self, samples: &[f32]) {
        if self.output != Output::Rest {
            self.waiting.extend(samples);
        }
    }

    fn mix(&mut self, made: &mut [f32]) {
        if self.output != Output::Rest {
            let count = made.len();
            let before = self.waiting.drain(..count);
            for (sample, before) in made.iter_mut().zip(before) {
                *sample = self.output.of(before, *sample);
            }
        }
    }
}

// -------------------------------------------------------------------- afftdn --

fn denoise(options: &Options) -> Result<Custom, String> {
    let bands = || -> Result<NoiseProfile, String> {
        let mut bands = [0.0; NOISE_BANDS];
        let text = options.get("band_noise").unwrap_or("");
        let parts = text.split([' ', '|']).filter(|part| !part.is_empty());
        for (number, part) in parts.enumerate() {
            let value: Option<f64> = part.parse().ok().filter(|value: &f64| value.abs() <= 1000.0);
            let place = bands.get_mut(number).zip(value);
            let (place, value) = place.ok_or_else(|| {
                options.wrong("band_noise", &format!("`{text}` is not a list of up to 15 decibels"))
            })?;
            *place = value;
        }
        Ok(NoiseProfile::Bands(bands))
    };
    let kinds = ["white", "vinyl", "shellac", "custom"].into_iter().enumerate();
    let kinds: Vec<(&str, usize)> = kinds.clone().chain(kinds.map(|(n, name)| (n, &name[..1]))).map(|(n, name)| (name, n)).collect();
    let profile = match options.choice("noise_type", 0, &kinds)? {
        0 => NoiseProfile::White,
        1 => NoiseProfile::Vinyl,
        2 => NoiseProfile::Shellac,
        _ => bands()?,
    };
    let links = [
        ("none", NoiseLink::Apart),
        ("min", NoiseLink::Least),
        ("max", NoiseLink::Most),
        ("average", NoiseLink::Mean),
    ];
    let residual = options.number("residual_floor", -38.0, -80.0, -20.0)?;
    if options.number("band_multiplier", 1.25, 0.2, 5.0)? != 1.25 {
        return Err(options.wrong("band_multiplier", "each frequency has a gain of its own here"));
    }
    let denoising = Denoising {
        reduction: options.number("noise_reduction", 12.0, 0.01, 97.0)?,
        floor: options.number("noise_floor", -50.0, -80.0, -20.0)?,
        profile,
        follows: options.flag("track_noise", false)?,
        offset: options.number("floor_offset", 1.0, -2.0, 2.0)?,
        link: options.choice("noise_link", NoiseLink::Least, &links)?,
        residual: options.flag("track_residual", false)?.then_some(residual),
        steadiness: options.number("adaptivity", 0.5, 0.0, 1.0)?,
        smooth: options.number("gain_smooth", 0.0, 0.0, 50.0)? as usize,
    };
    let output = output(options, "output_mode")?;
    let samples = [("none", false), ("start", true), ("begin", true), ("stop", false), ("end", false)];
    let listens = options.choice("sample_noise", false, &samples)?;
    Ok(Custom::later(move |link, _| {
        let mut denoiser = Denoiser::new(link.channels(), link.rate, denoising);
        if listens {
            denoiser.listen(true);
        }
        let bypass = Bypass::new(denoiser.late() * link.channels(), output);
        Ok(Denoise { denoiser, bypass })
    })
    .with_late(move |link| Denoiser::new(link.channels(), link.rate, denoising).late()))
}

fn output(options: &Options, name: &str) -> Result<Output, String> {
    options.choice(
        name,
        Output::Rest,
        &[
            ("input", Output::Input),
            ("i", Output::Input),
            ("output", Output::Rest),
            ("o", Output::Rest),
            ("noise", Output::Taken),
            ("n", Output::Taken),
        ],
    )
}

struct Denoise {
    denoiser: Denoiser,
    bypass: Bypass,
}

impl Stream for Denoise {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        let from = out.len();
        self.bypass.push(samples);
        self.denoiser.process(samples, out);
        self.bypass.mix(&mut out[from..]);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        let from = out.len();
        self.denoiser.finish(out);
        self.bypass.mix(&mut out[from..]);
    }
}

// -------------------------------------------------------------------- anlmdn --

fn mean_of_alike(options: &Options) -> Result<Custom, String> {
    let strength = options.number("strength", 1e-5, 1e-5, 10_000.0)?;
    let time = |name: &str, usual: f64, least: f64, most: f64| {
        let seconds = options.seconds(name)?.unwrap_or(usual);
        match (least..=most).contains(&seconds) {
            true => Ok(seconds),
            false => Err(options.wrong(name, &format!("{seconds} s is not from {least} to {most} s"))),
        }
    };
    let patch = time("patch", 0.002, 0.001, 0.1)?;
    let reach = time("research", 0.006, 0.002, 0.3)?;
    let cut = options.number("smooth", 11.0, 1.0, 1000.0)?;
    let output = output(options, "output")?;
    let mean = move |link: SoundLink| {
        let samples = |seconds: f64| (seconds * f64::from(link.rate)).round() as usize;
        let alike = Alike { strength, patch: samples(patch), reach: samples(reach), cut };
        AlikeMean::new(link.channels(), alike)
    };
    let filter = Custom::in_place(move |link| {
        let mut mean = mean(link);
        let mut bypass = Bypass::new(mean.late() * link.channels(), output);
        let mut made = Vec::new();
        Ok(move |samples: &mut [f32]| {
            bypass.push(samples);
            made.clear();
            mean.process(samples, &mut made);
            bypass.mix(&mut made);
            samples.copy_from_slice(&made);
        })
    });
    Ok(filter.with_late(move |link| mean(link).late()))
}

// -------------------------------------------------------- adeclick and adeclip --

fn repair(options: &Options, is_clipping: bool) -> Result<Custom, String> {
    let window = options.number("window", 55.0, 10.0, 100.0)? / 1000.0;
    let overlap = options.number("overlap", 75.0, 50.0, 95.0)? / 100.0;
    let order = options.number("arorder", if is_clipping { 8.0 } else { 2.0 }, 0.0, 25.0)? / 100.0;
    let threshold = options.number("threshold", if is_clipping { 10.0 } else { 2.0 }, 1.0, 100.0)?;
    let burst = options.number("burst", 2.0, 0.0, 10.0)? / 100.0;
    let levels = options.number("hsize", 1000.0, 100.0, 9999.0)? as usize;
    let methods = [("add", false), ("a", false), ("save", true), ("s", true)];
    let is_exact = options.choice("method", false, &methods)?;
    Ok(Custom::later(move |link, spot| {
        let window = (window * f64::from(link.rate)) as usize;
        let part = |part: f64| (window as f64 * part) as usize;
        let fault = match is_clipping {
            true => Fault::Clipping { threshold, levels },
            false => Fault::Clicks { threshold, burst: part(burst) },
        };
        let repair = Repair {
            fault,
            window,
            hop: part(1.0 - overlap),
            order: part(order).max(1),
            is_exact,
        };
        Ok(Mended { repairer: Repairer::new(link.channels(), repair), spot: *spot, is_clipping })
    }))
}

struct Mended {
    repairer: Repairer,
    spot: Spot,
    is_clipping: bool,
}

impl Stream for Mended {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        self.repairer.process(samples, out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        self.repairer.finish(out);
    }
}

impl Drop for Mended {
    /// Nobody may have asked whether there is more behind the last sample.
    fn drop(&mut self) {
        let Repairer { found, count, .. } = &self.repairer;
        if *count > 0 {
            let (name, what) = match self.is_clipping {
                true => ("adeclip", "clips"),
                false => ("adeclick", "clicks"),
            };
            let part = super::super::more::short(100.0 * *found as f64 / *count as f64, 6);
            self.spot.say(name, format_args!("Detected {what} in {found} of {count} samples ({part}%)."));
        }
    }
}

// --------------------------------------------------------------------- agate --

/// What `agate` and `sidechaingate` are told: how to work, and the factors for
/// what comes in, what is heard and what goes out.
pub fn gating(options: &Options) -> Result<(Gating, [f64; 3]), String> {
    let level = |name: &str, usual: f64, least: f64, most: f64| level_within(options, name, usual, least, most);
    let modes = [("downward", false), ("upward", true), ("0", false), ("1", true)];
    let links = [("average", true), ("maximum", false), ("0", true), ("1", false)];
    let detections = [("peak", false), ("rms", true), ("0", false), ("1", true)];
    let gating = Gating {
        threshold: level("threshold", 0.125, 0.0, 1.0)?,
        is_upward: options.choice("mode", false, &modes)?,
        ratio: options.number("ratio", 2.0, 1.0, 9000.0)?,
        least: level("range", 0.06125, 0.0, 1.0)?,
        knee: options.number("knee", 2.828_427_125, 1.0, 8.0)?,
        attack: options.number("attack", 20.0, 0.01, 9000.0)? / 1000.0,
        release: options.number("release", 250.0, 0.01, 9000.0)? / 1000.0,
        is_mean: options.choice("link", true, &links)?,
        is_power: options.choice("detection", true, &detections)?,
    };
    let factors = [
        level("level_in", 1.0, 0.015_625, 64.0)?,
        level("level_sc", 1.0, 0.015_625, 64.0)?,
        level("makeup", 1.0, 1.0, 64.0)?,
    ];
    Ok((gating, factors))
}

fn gate(options: &Options) -> Result<Custom, String> {
    // Its own sound is heard as it comes, whatever `level_sc` says, as in ffmpeg.
    let (gating, [before, _, after]) = gating(options)?;
    Ok(Custom::in_place(move |link| {
        // A level that it listens at is another threshold.
        let gating = Gating { threshold: gating.threshold / before, ..gating };
        let mut gate = Gate::new(link.channels(), link.rate, gating);
        Ok(move |samples: &mut [f32]| gate.process(samples, Heard::Itself, before * after))
    }))
}

// ------------------------------------------------------------------- deesser --

fn deess(options: &Options) -> Result<Custom, String> {
    let part = |name: &str, usual: f64| options.number(name, usual, 0.0, 1.0);
    let deessing = Deessing { intensity: part("i", 0.0)?, least: part("m", 0.5)?, kept: part("f", 0.5)? };
    let modes = [("i", Output::Input), ("o", Output::Rest), ("e", Output::Taken)];
    let output = options.choice("s", Output::Rest, &modes)?;
    Ok(Custom::steady(move |link, _| {
        let mut deesser = Deesser::new(link.channels(), link.rate, deessing);
        Ok(Box::new(Changed(move |samples: &mut [f32], _| {
            let before = (output != Output::Rest).then(|| samples.to_vec());
            deesser.process(samples);
            for (sample, before) in samples.iter_mut().zip(before.into_iter().flatten()) {
                *sample = output.of(before, *sample);
            }
        })))
    }))
}
