//! Filters that look at how loud sound is: some change that, some leave the
//! quiet parts out, and some only say what they have found.

use std::collections::VecDeque;

use lite_encoder::audio::{
    Compression, Compressor, Cuts, Detection, Leveller, Levelling, Limiter, Loudness, Measured,
    Moment, Normalizer, Quiet, SilenceCutter, Stored, Target,
};

use super::more::time_text;
use super::sounds::{Changed, Later, Stream, Streamed};
use super::sounds::parts::{Both, Cutter};
use super::stage::{Sound, SoundLink, Spot, Stage};
use super::{Names, Options};
use crate::run::Failure;
use crate::say::note;
use crate::sound_filters::gain;

/// The options of `acompressor` and `sidechaincompress`.
pub const COMPRESSOR_OPTIONS: &[Names] = &[
    &["level_in"],
    &["mode"],
    &["threshold"],
    &["ratio"],
    &["attack"],
    &["release"],
    &["makeup"],
    &["knee"],
    &["link"],
    &["detection"],
    &["level_sc"],
    &["mix"],
];

/// Each filter with its options, in the order in which they can be given
/// without a name.
pub const FILTERS: &[(&str, &[Names])] = &[
    (
        "loudnorm",
        &[
            &["I", "i"],
            &["LRA", "lra"],
            &["TP", "tp"],
            &["measured_I", "measured_i"],
            &["measured_LRA", "measured_lra"],
            &["measured_TP", "measured_tp"],
            &["measured_thresh"],
            &["offset"],
            &["linear"],
            &["dual_mono"],
            &["print_format"],
        ],
    ),
    (
        "dynaudnorm",
        &[
            &["framelen", "f"],
            &["gausssize", "g"],
            &["peak", "p"],
            &["maxgain", "m"],
            &["targetrms", "r"],
            &["coupling", "n"],
            &["altboundary", "b"],
            &["threshold", "t"],
        ],
    ),
    (
        "acompressor",
        COMPRESSOR_OPTIONS,
    ),
    (
        "alimiter",
        &[&["level_in"], &["level_out"], &["limit"], &["attack"], &["release"], &["level"], &["latency"]],
    ),
    (
        "silenceremove",
        &[
            &["start_periods"],
            &["start_duration"],
            &["start_threshold"],
            &["start_silence"],
            &["start_mode"],
            &["stop_periods"],
            &["stop_duration"],
            &["stop_threshold"],
            &["stop_silence"],
            &["stop_mode"],
            &["detection"],
            &["window"],
        ],
    ),
    ("silencedetect", &[&["noise", "n"], &["duration", "d"], &["mono", "m"]]),
    ("volumedetect", &[]),
    (
        "ebur128",
        &[
            &["video"],
            &["size"],
            &["meter"],
            &["framelog"],
            &["metadata"],
            &["peak"],
            &["dualmono"],
            &["panlaw"],
            &["target"],
            &["gauge"],
            &["scale"],
        ],
    ),
];

/// How the results of `loudnorm` are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Print {
    Nothing,
    Json,
    Summary,
}

/// One of the filters, as it was asked for. Times are in seconds.
#[derive(Debug, Clone, PartialEq)]
pub enum Loud {
    Normal {
        target: Target,
        /// In decibels, for all of the sound, and otherwise it follows the sound.
        gain: Option<f64>,
        offset: f64,
        print: Print,
    },
    Level {
        frame: f64,
        levelling: Levelling,
    },
    Compress {
        compression: Compression,
        before: f64,
        after: f64,
        mix: f64,
    },
    Limit {
        before: f64,
        after: f64,
        limit: f64,
        attack: f64,
        release: f64,
    },
    Cut {
        cuts: Cuts,
        /// For the start and the stop.
        durations: [f64; 2],
        keeps: [f64; 2],
        window: f64,
    },
    FindSilence {
        level: f64,
        duration: f64,
        by_channel: bool,
    },
    Volume,
    Meter {
        has_true_peak: bool,
        has_sample_peak: bool,
        is_log: bool,
        /// How much louder one channel counts, as if it came from two speakers.
        doubled: Option<f64>,
        has_tags: bool,
        /// Whether levels are those above the target.
        is_relative: bool,
        target: f64,
    },
}

/// A level like `0.1` or `-20dB` within its limits.
pub fn level_within(options: &Options, name: &str, usual: f64, least: f64, most: f64) -> Result<f64, String> {
    let level = options.get(name).map_or(Ok(usual), gain).map_err(|e| options.wrong(name, &e))?;
    match (least..=most).contains(&level) {
        true => Ok(level),
        false => Err(options.wrong(name, &format!("{level} is not from {least} to {most}"))),
    }
}

/// What `acompressor` and `sidechaincompress` are told: how to work, the factors
/// for what comes in, what is heard and what goes out, and how much of it counts.
pub fn compression(options: &Options) -> Result<(Compression, [f64; 3], f64), String> {
    let modes = [("downward", false), ("upward", true), ("0", false), ("1", true)];
    let links = [("average", true), ("maximum", false), ("0", true), ("1", false)];
    let detections = [("peak", false), ("rms", true), ("0", false), ("1", true)];
    let compression = Compression {
        threshold: level_within(options, "threshold", 0.125, 0.000_976_563, 1.0)?,
        is_upward: options.choice("mode", false, &modes)?,
        ratio: options.number("ratio", 2.0, 1.0, 20.0)?,
        knee: options.number("knee", 2.828_43, 1.0, 8.0)?,
        attack: options.number("attack", 20.0, 0.01, 2000.0)? / 1000.0,
        release: options.number("release", 250.0, 0.01, 9000.0)? / 1000.0,
        is_mean: options.choice("link", true, &links)?,
        is_power: options.choice("detection", true, &detections)?,
    };
    let factors = [
        level_within(options, "level_in", 1.0, 0.015_625, 64.0)?,
        level_within(options, "level_sc", 1.0, 0.015_625, 64.0)?,
        level_within(options, "makeup", 1.0, 1.0, 64.0)?,
    ];
    Ok((compression, factors, options.number("mix", 1.0, 0.0, 1.0)?))
}

impl Loud {
    pub fn new(name: &str, options: &Options) -> Result<Self, String> {
        // `0.1` or `-20dB`.
        let level = |name: &str, usual: f64| {
            options.get(name).map_or(Ok(usual), gain).map_err(|e| options.wrong(name, &e))
        };
        let within = |name: &str, usual: f64, least: f64, most: f64| {
            let level = level(name, usual)?;
            match (least..=most).contains(&level) {
                true => Ok(level),
                false => Err(options.wrong(name, &format!("{level} is not from {least} to {most}"))),
            }
        };
        let time = |name: &str, usual: f64| -> Result<f64, String> {
            Ok(options.seconds(name)?.unwrap_or(usual).max(0.0))
        };
        Ok(match name {
            "loudnorm" => Self::normal(options)?,
            "dynaudnorm" => Loud::Level {
                frame: options.number("framelen", 500.0, 10.0, 8000.0)? / 1000.0,
                levelling: Levelling {
                    frame: 0,
                    around: options.number("gausssize", 31.0, 3.0, 301.0)? as usize | 1,
                    peak: options.number("peak", 0.95, 0.0, 1.0)?,
                    most: options.number("maxgain", 10.0, 1.0, 100.0)?,
                    power: options.number("targetrms", 0.0, 0.0, 1.0)?,
                    is_coupled: options.flag("coupling", true)?,
                    is_even: options.flag("altboundary", false)?,
                    least: options.number("threshold", 0.0, 0.0, 1.0)?,
                },
            },
            "acompressor" => {
                // Without a sound of its own to listen to, `level_sc` does nothing in
                // ffmpeg either.
                let (compression, [before, _, after], mix) = compression(options)?;
                Loud::Compress { compression, before, after, mix }
            }
            "alimiter" => {
                // The sound is never late, whether it is asked for or not.
                options.flag("latency", true)?;
                let limit = within("limit", 1.0, 0.0625, 1.0)?;
                let is_raised = options.flag("level", true)?;
                Loud::Limit {
                    before: within("level_in", 1.0, 0.015_625, 64.0)?,
                    after: within("level_out", 1.0, 0.015_625, 64.0)?
                        * if is_raised { 1.0 / limit } else { 1.0 },
                    limit,
                    attack: options.number("attack", 5.0, 0.1, 80.0)? / 1000.0,
                    release: options.number("release", 50.0, 1.0, 8000.0)? / 1000.0,
                }
            }
            "silenceremove" => {
                let modes = [("any", false), ("all", true), ("0", false), ("1", true)];
                let detections = [
                    ("avg", Detection::Mean),
                    ("rms", Detection::Power),
                    ("peak", Detection::Peak),
                    ("0", Detection::Mean),
                    ("1", Detection::Power),
                    ("2", Detection::Peak),
                ];
                let quiet = |threshold, mode, usual| {
                    Ok::<_, String>(Quiet {
                        threshold: level(threshold, 0.0)?,
                        duration: 0,
                        keep: 0,
                        needs_all: options.choice(mode, usual, &modes)?,
                    })
                };
                let stops = options.number("stop_periods", 0.0, -9000.0, 9000.0)?;
                Loud::Cut {
                    cuts: Cuts {
                        start: quiet("start_threshold", "start_mode", false)?,
                        start_periods: options.number("start_periods", 0.0, 0.0, 9000.0)? as u32,
                        stop: quiet("stop_threshold", "stop_mode", true)?,
                        stop_periods: stops.abs() as u32,
                        goes_on: stops < 0.0,
                        detection: options.choice("detection", Detection::Power, &detections)?,
                        window: 0,
                    },
                    durations: [time("start_duration", 0.0)?, time("stop_duration", 0.0)?],
                    keeps: [time("start_silence", 0.0)?, time("stop_silence", 0.0)?],
                    window: time("window", 0.02)?,
                }
            }
            "silencedetect" => Loud::FindSilence {
                level: level("noise", 0.001)?,
                duration: time("duration", 2.0)?,
                by_channel: options.flag("mono", false)?,
            },
            "volumedetect" => Loud::Volume,
            _ => {
                let mut peaks = [false; 2];
                for kind in options.get("peak").unwrap_or("none").split('+') {
                    match kind {
                        "none" => peaks = [false; 2],
                        "true" => peaks[0] = true,
                        "sample" => peaks[1] = true,
                        other => {
                            let reason = format!("`{other}` is not known; there are none, sample, true");
                            return Err(options.wrong("peak", &reason));
                        }
                    }
                }
                if options.flag("video", false)? {
                    return Err(options.wrong("video", "the picture is not done here"));
                }
                let logs = [("quiet", false), ("info", true), ("verbose", false)];
                let has_tags = options.flag("metadata", false)?;
                let pan_law = options.number("panlaw", -3.010_299_956_639_81, -10.0, 0.0)?;
                let scales =
                    [("absolute", false), ("LUFS", false), ("relative", true), ("LU", true)];
                Loud::Meter {
                    has_true_peak: peaks[0],
                    has_sample_peak: peaks[1],
                    // Who wants it in metadata does not want to read it.
                    is_log: options.choice("framelog", !has_tags, &logs)?,
                    has_tags,
                    doubled: options.flag("dualmono", false)?.then_some(-pan_law),
                    target: options.number("target", -23.0, -23.0, 0.0)?,
                    is_relative: options.choice("scale", false, &scales)?,
                }
            }
        })
    }

    fn normal(options: &Options) -> Result<Self, String> {
        let integrated = options.number("I", -24.0, -70.0, -5.0)?;
        let range = options.number("LRA", 7.0, 1.0, 50.0)?;
        let true_peak = options.number("TP", -2.0, -9.0, 0.0)?;
        let offset = options.number("offset", 0.0, -99.0, 99.0)?;
        let measured = |name: &str, least: f64, most: f64| {
            Ok::<_, String>(match options.get(name) {
                Some(_) => Some(options.number(name, 0.0, least, most)?),
                None => None,
            })
        };
        let before = measured("measured_I", -99.0, 0.0)?;
        let before_range = measured("measured_LRA", 0.0, 99.0)?;
        let before_peak = measured("measured_TP", -99.0, 99.0)?;
        let threshold = measured("measured_thresh", -99.0, 0.0)?;
        let is_linear = options.flag("linear", true)?;
        let gain = match (before, before_range, before_peak, threshold) {
            (Some(before), Some(before_range), Some(peak), Some(_)) if is_linear => {
                // Only if that leaves it within the bounds.
                let gain = integrated - before;
                (before_range <= range && peak + gain <= true_peak).then_some(gain)
            }
            _ => None,
        };
        let formats = [
            ("none", Print::Nothing),
            ("json", Print::Json),
            ("summary", Print::Summary),
        ];
        Ok(Loud::Normal {
            target: Target {
                integrated,
                true_peak,
                is_doubled: options.flag("dual_mono", false)?,
            },
            gain,
            offset,
            print: options.choice("print_format", Print::Nothing, &formats)?,
        })
    }

    /// Whether as many samples come out as go in, at the same times.
    pub fn keeps_count(&self) -> bool {
        !matches!(self, Loud::Cut { .. })
    }

    pub fn stage(&self, link: SoundLink, spot: &Spot) -> Box<dyn Stage<Sound>> {
        let SoundLink { layout, rate } = link;
        let channels = link.channels();
        let samples = |seconds: f64| (seconds * f64::from(rate)).round() as usize;
        match self {
            Loud::Normal { target, gain, offset, print } => {
                let gain = gain.map(|gain| 10_f64.powf(gain / 20.0) as f32);
                let target = *target;
                let aim = Target { integrated: target.integrated + offset, ..target };
                let meter = || {
                    let meter = Loudness::new(layout, rate, true);
                    if target.is_doubled { meter.doubled() } else { meter }
                };
                let report = (*print != Print::Nothing).then(|| Report {
                    print: *print,
                    has_heard: false,
                    meters: [meter(), meter()],
                    target: target.integrated,
                    is_linear: gain.is_some(),
                });
                let normalizer = match gain {
                    Some(gain) => Gain::Same(gain),
                    None => Gain::Follows(Box::new(Normalizer::new(layout, rate, aim))),
                };
                Later::stage(Normal { normalizer, report })
            }
            Loud::Level { frame, levelling } => {
                let levelling = Levelling { frame: samples(*frame), ..*levelling };
                Later::stage(Leveller::new(channels, levelling))
            }
            Loud::Compress { compression, before, after, mix } => {
                // A level that it listens at is another threshold.
                let threshold = compression.threshold / before;
                let compression = Compression { threshold, ..*compression };
                let mut compressor = Compressor::new(channels, rate, compression);
                let (before, after, mix) = (*before as f32, *after, *mix);
                let change = move |samples: &mut [f32], _| {
                    compressor.process(samples, after, mix);
                    if before != 1.0 {
                        samples.iter_mut().for_each(|sample| *sample *= before);
                    }
                };
                Box::new(Changed(change))
            }
            Loud::Limit { before, after, limit, attack, release } => {
                let limiter = Limiter::new(channels, rate, *limit, *attack, *release);
                let gains = [*before as f32, *after as f32];
                Later::stage(Limited { limiter, gains, louder: Vec::new() })
            }
            Loud::Cut { cuts, durations, keeps, window } => {
                let quiet = |quiet: Quiet, which: usize| Quiet {
                    duration: samples(durations[which]),
                    keep: samples(keeps[which]),
                    ..quiet
                };
                let cuts = Cuts {
                    start: quiet(cuts.start, 0),
                    stop: quiet(cuts.stop, 1),
                    window: samples(*window),
                    ..*cuts
                };
                Streamed::stage(SilenceCutter::new(channels, cuts), link, 1.0)
            }
            Loud::FindSilence { level, duration, by_channel } => Box::new(Listening::new(FindSilence {
                channels,
                level: *level,
                stored: Stored::S16,
                least: (samples(*duration) as i64).max(1),
                rate,
                lanes: vec![None; if *by_channel { channels } else { 1 }],
                by_channel: *by_channel,
                end: 0,
                spot: *spot,
            })),
            Loud::Volume => Box::new(Listening::new(Volume { counts: vec![0; 32_769], spot: *spot })),
            Loud::Meter {
                has_true_peak,
                has_sample_peak,
                is_log,
                has_tags,
                doubled,
                target,
                is_relative,
            } => {
                let meter = Loudness::new(layout, rate, *has_true_peak);
                let listening = Box::new(Listening::new(Meter {
                    meter: match doubled {
                        Some(decibels) => meter.louder(*decibels),
                        None => meter,
                    },
                    rate,
                    start: None,
                    has_peaks: [*has_true_peak, *has_sample_peak],
                    is_log: *is_log,
                    has_tags: *has_tags,
                    target: *target,
                    is_relative: *is_relative,
                    last: Moment { momentary: None, short: None, integrated: -70.0, range: 0.0 },
                    spot: *spot,
                }));
                // Each piece ends with a measure, so that it can have it.
                match has_tags {
                    true => Box::new(Both {
                        first: Box::new(Cutter::new(channels, (rate / 10) as usize, false)),
                        second: listening,
                    }),
                    false => listening,
                }
            }
        }
    }
}

enum Gain {
    /// The same factor for all samples.
    Same(f32),
    Follows(Box<Normalizer>),
}

/// Makes sound as loud as it should be, and says how loud it was and is.
struct Normal {
    normalizer: Gain,
    report: Option<Report>,
}

impl Stream for Normal {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        let from = out.len();
        match &mut self.normalizer {
            Gain::Same(gain) => out.extend(samples.iter().map(|sample| sample * *gain)),
            Gain::Follows(normalizer) => normalizer.process(samples, out),
        }
        if let Some(report) = &mut self.report {
            report.has_heard = true;
            report.meters[0].push(samples);
            report.meters[1].push(&out[from..]);
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        let from = out.len();
        if let Gain::Follows(normalizer) = &mut self.normalizer {
            normalizer.finish(out);
        }
        if let Some(report) = &mut self.report {
            report.meters[1].push(&out[from..]);
        }
    }
}

impl Drop for Normal {
    /// Nobody may have asked whether there is more behind the last sample.
    fn drop(&mut self) {
        if let Some(report) = self.report.as_ref().filter(|report| report.has_heard) {
            report.say();
        }
    }
}

/// How loud sound was before and is now.
struct Report {
    print: Print,
    has_heard: bool,
    meters: [Loudness; 2],
    target: f64,
    is_linear: bool,
}

/// A number as C prints it, which writes `-inf`.
fn number(value: f64, digits: usize) -> String {
    format!("{value:.digits$}")
}

impl Report {
    fn say(&self) {
        let [before, after] = self.meters.each_ref().map(Loudness::measured);
        let offset = self.target - after.integrated;
        if self.print == Print::Json {
            // The names are those that scripts look for.
            let part = |name: &str, measured: &Measured| {
                [
                    ("i", measured.integrated),
                    ("tp", measured.true_peak),
                    ("lra", measured.range()),
                    ("thresh", measured.threshold),
                ]
                .map(|(what, value)| format!("\t\"{name}_{what}\" : \"{}\",\n", number(value, 2)))
                .concat()
            };
            let kind = if self.is_linear { "linear" } else { "dynamic" };
            note!(
                "[Parsed_loudnorm_0]\n{{\n{}{}\t\"normalization_type\" : \"{kind}\",\n\t\
                 \"target_offset\" : \"{}\"\n}}",
                part("input", &before),
                part("output", &after),
                number(offset, 2)
            );
            return;
        }
        let part = |name: &str, measured: &Measured| {
            format!(
                "{:<20}{:>6} LUFS\n{:<20}{:>6} dBTP\n{:<20}{:>6} LU\n{:<20}{:>6} LUFS\n",
                format!("{name} Integrated:"),
                number(measured.integrated, 1),
                format!("{name} True Peak:"),
                number(measured.true_peak, 1),
                format!("{name} LRA:"),
                number(measured.range(), 1),
                format!("{name} Threshold:"),
                number(measured.threshold, 1)
            )
        };
        let kind = if self.is_linear { "Linear" } else { "Dynamic" };
        note!(
            "[Parsed_loudnorm_0]\n{}\n{}\nNormalization Type:   {kind}\nTarget Offset:      {:>6} LU",
            part("Input", &before),
            part("Output", &after),
            number(offset, 1)
        );
    }
}

impl Stream for Leveller {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        self.process(samples, out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        Leveller::finish(self, out);
    }
}

impl Stream for SilenceCutter {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        self.process(samples, out);
        Ok(())
    }

    fn finish(&mut self, _: &mut Vec<f32>) {}

    fn is_over(&self) -> bool {
        SilenceCutter::is_over(self)
    }
}

struct Limited {
    limiter: Limiter,
    /// Before it and behind it.
    gains: [f32; 2],
    louder: Vec<f32>,
}

impl Stream for Limited {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        let from = out.len();
        self.louder.clear();
        self.louder.extend(samples.iter().map(|sample| sample * self.gains[0]));
        self.limiter.process(&self.louder, out);
        out[from..].iter_mut().for_each(|sample| *sample *= self.gains[1]);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        let from = out.len();
        self.limiter.finish(out);
        out[from..].iter_mut().for_each(|sample| *sample *= self.gains[1]);
    }
}

/// Something that hears sound and leaves it as it is. It can put tags on it.
pub trait Listener {
    fn hear(&mut self, sound: &mut Sound);

    /// Say what is known at the end.
    fn report(&mut self);
}

/// A [`Listener`] on the way of the sound. It reports as well if nobody wants the
/// rest of the sound.
pub struct Listening<L: Listener> {
    listener: L,
    has_heard: bool,
}

impl<L: Listener> Listening<L> {
    pub fn new(listener: L) -> Self {
        Listening { listener, has_heard: false }
    }
}

impl<L: Listener> Stage<Sound> for Listening<L> {
    fn push(&mut self, mut sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        self.has_heard = true;
        self.listener.hear(&mut sound);
        out.push_back(sound);
        Ok(())
    }
}

impl<L: Listener> Drop for Listening<L> {
    fn drop(&mut self) {
        if self.has_heard {
            self.listener.report();
        }
    }
}

struct FindSilence {
    channels: usize,
    level: f64,
    /// What the samples seem to come from.
    stored: Stored,
    /// So many samples of silence count.
    least: i64,
    rate: u32,
    by_channel: bool,
    /// Where the silence of each channel started, and whether it was said.
    lanes: Vec<Option<(i64, bool)>>,
    end: i64,
    spot: Spot,
}

impl FindSilence {
    fn say(&self, lane: usize, text: &str) {
        let channel = if self.by_channel { format!("channel: {lane} | ") } else { String::new() };
        note!("[Parsed_silencedetect_{}] {channel}{text}", self.spot.number);
    }

    fn end(&self, lane: usize, from: i64, to: i64) {
        let time = |samples: i64| time_text(samples as f64 / f64::from(self.rate));
        let text = format!("silence_end: {} | silence_duration: {}", time(to), time(to - from));
        self.say(lane, &text);
    }
}

impl Listener for FindSilence {
    fn hear(&mut self, sound: &mut Sound) {
        let lanes = self.lanes.len();
        self.stored = Stored::of(&sound.samples).max(self.stored);
        let level = self.stored.level(self.level);
        self.end = sound.start + (sound.samples.len() / self.channels) as i64;
        let mut found = Vec::new();
        for (n, frame) in sound.samples.chunks_exact(self.channels).enumerate() {
            let at = sound.start + n as i64;
            for lane in 0..lanes {
                let mut own = frame.iter().skip(lane).step_by(lanes);
                let is_silent = own.all(|sample| f64::from(sample.abs()) < level);
                match (is_silent, self.lanes[lane]) {
                    (true, None) => self.lanes[lane] = Some((at, false)),
                    (false, Some((from, is_said))) => {
                        if is_said {
                            self.end(lane, from, at);
                            found.push(("silence_end", lane, at));
                            found.push(("silence_duration", lane, at - from));
                        }
                        self.lanes[lane] = None;
                    }
                    _ => {}
                }
                if let Some((from, false)) = self.lanes[lane] {
                    if at + 1 - from >= self.least {
                        self.say(
                            lane,
                            &format!("silence_start: {}", time_text(from as f64 / f64::from(self.rate))),
                        );
                        self.lanes[lane] = Some((from, true));
                        found.push(("silence_start", lane, from));
                    }
                }
            }
        }
        for (name, lane, samples) in found {
            let channel = if self.by_channel { format!(".{}", lane + 1) } else { String::new() };
            let time = time_text(samples as f64 / f64::from(self.rate));
            sound.tag(&format!("lavfi.{name}{channel}"), time);
        }
    }

    fn report(&mut self) {
        for (lane, state) in self.lanes.iter().enumerate() {
            if let Some((from, true)) = *state {
                self.end(lane, from, self.end);
            }
        }
    }
}

/// How many samples there are of each level that 16 bits can have.
struct Volume {
    counts: Vec<u64>,
    spot: Spot,
}

impl Listener for Volume {
    fn hear(&mut self, sound: &mut Sound) {
        for sample in &sound.samples {
            let level = (sample.abs() * 32_768.0).round_ties_even().min(32_768.0);
            self.counts[level as usize] += 1;
        }
    }

    fn report(&mut self) {
        // Silence is as quiet as a sample of 16 bits can be.
        let decibels = |power: f64| (10.0 * (power / 32_768.0_f64.powi(2)).log10()).max(-91.0);
        let count: u64 = self.counts.iter().sum();
        let square = |level: usize| (level * level) as f64;
        let power: f64 = self.counts.iter().enumerate().map(|(n, count)| square(n) * *count as f64).sum();
        let number = self.spot.number;
        let say = |text: String| note!("[Parsed_volumedetect_{number}] {text}");
        say(format!("n_samples: {count}"));
        say(format!("mean_volume: {:.1} dB", decibels(power / count.max(1) as f64)));
        let highest = self.counts.iter().rposition(|count| *count > 0).unwrap_or(0);
        say(format!("max_volume: {:.1} dB", decibels(square(highest))));
        // How many there are of the loudest, until it is one in a thousand.
        let mut steps = [0_u64; 92];
        for (level, count) in self.counts.iter().enumerate() {
            steps[(-decibels(square(level))) as usize] += count;
        }
        let first = steps.iter().position(|step| *step > 0).unwrap_or(steps.len());
        let mut sum = 0;
        for (step, part) in steps.iter().enumerate().skip(first) {
            if sum >= count / 1000 && sum > 0 {
                break;
            }
            say(format!("histogram_{step}db: {part}"));
            sum += part;
        }
    }
}

/// `ebur128`.
struct Meter {
    meter: Loudness,
    rate: u32,
    start: Option<i64>,
    /// In dBTP and in dBFS.
    has_peaks: [bool; 2],
    is_log: bool,
    has_tags: bool,
    target: f64,
    is_relative: bool,
    last: Moment,
    spot: Spot,
}

/// That is what the formula gives for next to nothing.
fn loud(loudness: Option<f64>) -> f64 {
    loudness.unwrap_or(-120.691).max(-120.691)
}

impl Meter {
    fn tag(&self, sound: &mut Sound) {
        let Moment { momentary, short, integrated, range } = self.last;
        let measured = self.meter.measured();
        let (low, high) = if range > 0.0 { (measured.low, measured.high) } else { (0.0, 0.0) };
        let mut tag = |name: &str, value: f64| {
            sound.tag(&format!("lavfi.r128.{name}"), format!("{value:.3}"));
        };
        tag("M", loud(momentary));
        tag("S", loud(short));
        tag("I", integrated.max(-70.0));
        tag("LRA", range);
        tag("LRA.low", low);
        tag("LRA.high", high);
        for (which, name) in [(1, "sample_peak"), (0, "true_peak")] {
            if self.has_peaks[which] {
                let level = |decibels: f64| 10_f64.powf(decibels / 20.0);
                let mut highest = 0.0_f64;
                for (channel, peaks) in self.meter.peaks().enumerate() {
                    tag(&format!("{name}s_ch{channel}"), level(peaks[which]));
                    highest = highest.max(level(peaks[which]));
                }
                tag(name, highest);
            }
        }
    }
}

impl Listener for Meter {
    fn hear(&mut self, sound: &mut Sound) {
        let start = *self.start.get_or_insert(sound.start);
        let mut moments = Vec::new();
        self.meter.push_with(&sound.samples, |moment, count, peaks| moments.push((moment, count, peaks)));
        self.last = moments.last().map_or(self.last, |(moment, ..)| *moment);
        // The end of the sound that is too short for one more measure has none.
        if self.has_tags && !moments.is_empty() {
            self.tag(sound);
        }
        if !self.is_log {
            return;
        }
        for (moment, count, channels) in moments {
            let time = time_text((start + count as i64 - 1) as f64 / f64::from(self.rate));
            let (unit, zero) = if self.is_relative { ("LU  ", self.target) } else { ("LUFS", 0.0) };
            let mut peaks = String::new();
            let [has_true, has_sample] = self.has_peaks;
            for (has, which, name) in [(has_sample, 1, "SPK"), (has_true, 2, "FTPK"), (has_true, 0, "TPK")] {
                if has {
                    let each = channels.iter().map(|peaks| format!(" {:5.1}", peaks[which]));
                    peaks += &format!("  {name}:{} dBFS", each.collect::<String>());
                }
            }
            note!(
                "[Parsed_ebur128_{}] t: {time:<10} TARGET:{} LUFS    M:{:6.1} S:{:6.1}     \
                 I:{:6.1} {unit}       LRA:{:6.1} LU{peaks}",
                self.spot.number,
                self.target,
                loud(moment.momentary) - zero,
                loud(moment.short) - zero,
                moment.integrated.max(-70.0) - zero,
                moment.range
            );
        }
    }

    fn report(&mut self) {
        let measured = self.meter.measured();
        let mut text = format!(
            "[Parsed_ebur128_{}] Summary:\n\n  Integrated loudness:\n    I:         {:5.1} LUFS\n    \
             Threshold: {:5.1} LUFS\n\n  Loudness range:\n    LRA:       {:5.1} LU\n    \
             Threshold: {:5.1} LUFS\n    LRA low:   {:5.1} LUFS\n    LRA high:  {:5.1} LUFS",
            self.spot.number,
            measured.integrated.max(-70.0),
            measured.threshold,
            measured.range(),
            measured.range_threshold,
            measured.low,
            measured.high
        );
        let peaks = [("Sample peak", measured.sample_peak), ("True peak", measured.true_peak)];
        for ((name, peak), has) in peaks.into_iter().zip([self.has_peaks[1], self.has_peaks[0]]) {
            if has {
                text += &format!("\n\n  {name}:\n    Peak:      {peak:5.1} dBFS");
            }
        }
        note!("{text}");
    }
}
