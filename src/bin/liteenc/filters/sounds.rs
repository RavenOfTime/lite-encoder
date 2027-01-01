//! Filters for sound that are more than a sum of its samples. Those that are
//! listed here are the ones that everybody uses; the others are in the modules
//! of this one, and [`entry`] says how they are written down.

mod changing;
mod cleaning;
mod curves;
mod ears;
mod effects;
mod measuring;
pub mod parts;
mod small;
mod space;
mod steep;
pub mod together;
mod tones;
mod volumes;
pub mod entry;

use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use lite_encoder::audio::{ChannelLayout, Mixer, Resampler, Tempo, MAX_RATE, MIN_RATE};

use super::loud::{self, Loud};
use super::stage::{Sound, SoundLink, Spot, Stage, Tags};
use super::{Names, Options};
use crate::expression::Expression;
use crate::run::Failure;
use super::channels::Map;
use entry::{Custom, Length, Switch, Switched, ENABLE_NAMES};
use crate::sound_filters::SoundFilters;

/// The options of `agate` and `sidechaingate`.
pub const GATE_OPTIONS: &[Names] = &[
    &["level_in"],
    &["mode"],
    &["range"],
    &["threshold"],
    &["ratio"],
    &["attack"],
    &["release"],
    &["makeup"],
    &["knee"],
    &["detection"],
    &["link"],
    &["level_sc"],
];

/// Each filter with its options, in the order in which they can be given
/// without a name.
const FILTERS: &[(&str, &[Names])] = &[
    ("anull", &[]),
    ("atempo", &[&["tempo"]]),
    (
        "afade",
        &[
            &["type", "t"],
            &["start_sample", "ss"],
            &["nb_samples", "ns"],
            &["start_time", "st"],
            &["duration", "d"],
            &["curve", "c"],
            &["silence"],
            &["unity"],
        ],
    ),
    (
        "atrim",
        &[
            &["start", "starti"],
            &["end", "endi"],
            &["start_pts"],
            &["end_pts"],
            &["duration", "durationi"],
            &["start_sample"],
            &["end_sample"],
        ],
    ),
    ("asetpts", &[&["expr"]]),
    ("asetrate", &[&["sample_rate", "r"]]),
    ("adelay", &[&["delays"], &["all"]]),
    ("areverse", &[]),
    ("apad", &[&["packet_size"], &["pad_len"], &["whole_len"], &["pad_dur"], &["whole_dur"]]),
    (
        "aformat",
        &[&["sample_fmts", "f"], &["sample_rates", "r"], &["channel_layouts", "cl"]],
    ),
    ("channelmap", Map::OPTIONS),
    ("aecho", &[&["in_gain"], &["out_gain"], &["delays"], &["decays"]]),
];

/// Those of [`FILTERS`] and of [`loud`] that `enable` can switch off, and what it
/// does with them.
const WITH_SWITCH: [(&str, Switch); 5] = [
    ("adelay", Switch::None),
    ("afade", Switch::Skips),
    ("dynaudnorm", Switch::Hears),
    ("alimiter", Switch::Hears),
    ("loudnorm", Switch::None),
];

/// What `enable` does with a filter for sound.
fn switch(name: &str) -> Switch {
    let own = WITH_SWITCH.iter().find(|(known, _)| *known == name).map(|(_, switch)| *switch);
    own.or(entry::find(name).map(|entry| entry.switch)).unwrap_or(Switch::None)
}

/// Whether a filter for sound can be switched off with `enable`.
pub fn has_enable(name: &str) -> bool {
    switch(name) != Switch::None
}

/// The most that `areverse` keeps in memory, in bytes.
const MOST_KEPT: usize = 2 << 30;

const SETPTS_NAMES: [&str; 17] = [
    "PTS", "N", "NB_CONSUMED_SAMPLES", "NB_SAMPLES", "S", "T", "TB", "STARTPTS", "STARTT", "SR",
    "SAMPLE_RATE", "PREV_INPTS", "PREV_INT", "PREV_OUTPTS", "PREV_OUTT", "RTCTIME", "RTCSTART",
];

/// How loud sound is on its way from nothing to all, by the part of the way.
pub type Curve = fn(f64) -> f64;

const CURVES: [(&str, Curve); 24] = [
    ("tri", |way| way),
    ("qsin", |way| (way * FRAC_PI_2).sin()),
    ("hsin", |way| (1.0 - (way * PI).cos()) / 2.0),
    ("log", |way| (1.0 + 0.2 * way.log10()).clamp(0.0, 1.0)),
    ("ipar", |way| 1.0 - (1.0 - way) * (1.0 - way)),
    ("qua", |way| way * way),
    ("cub", |way| way * way * way),
    ("squ", f64::sqrt),
    ("cbr", f64::cbrt),
    ("par", |way| 1.0 - (1.0 - way).sqrt()),
    ("iqsin", |way| way.asin() / FRAC_PI_2),
    ("ihsin", |way| (1.0 - 2.0 * way).acos() / PI),
    ("quat", |way| way.powi(4)),
    ("quatr", |way| way.powf(0.25)),
    ("qsin2", |way| (way * FRAC_PI_2).sin().powi(2)),
    ("hsin2", |way| ((1.0 - (way * PI).cos()) / 2.0).powi(2)),
    ("exp", |way| 10f64.powf(5.0 * way - 5.0)),
    ("esin", |way| 1.0 - (FRAC_PI_4 * ((2.0 * way - 1.0).powi(3) + 1.0)).cos()),
    ("dese", |way| both_ways(way, f64::cbrt)),
    ("desi", |way| both_ways(way, |way| way.powi(3))),
    ("losi", |way| {
        // How steep it is was measured.
        let at = |way: f64| 1.0 / (1.0 + (-7.389_671_361_502_348 * (way - 0.5)).exp());
        (at(way) - at(0.0)) / (at(1.0) - at(0.0))
    }),
    ("sinc", |way| hump(1.0 - way)),
    ("isinc", |way| 1.0 - hump(way)),
    ("nofade", |_| 1.0),
];

/// A curve up to the middle, and the same turned around behind it.
fn both_ways(way: f64, curve: impl Fn(f64) -> f64) -> f64 {
    if way <= 0.5 { curve(2.0 * way) / 2.0 } else { 1.0 - curve(2.0 - 2.0 * way) / 2.0 }
}

/// sin(x) / x, from 1 in the middle to 0 at the first time that it is 0.
fn hump(way: f64) -> f64 {
    if way <= 0.0 { 1.0 } else { (way * PI).sin() / (way * PI) }
}

/// The curve that an option asks for.
pub fn fade_curve(options: &Options, option: &str) -> Result<Curve, String> {
    options.choice(option, CURVES[0].1, &CURVES)
}

/// One filter, as it was asked for.
#[derive(Debug, Clone, PartialEq)]
pub enum SoundFilter {
    Same,
    /// Those of [`entry`].
    Custom(Box<Custom>),
    /// One that is on only while this is true.
    While(Box<Expression>, Box<SoundFilter>, Switch),
    Loud(Box<Loud>),
    /// Silence goes behind the end, for ever or by one of these.
    Pad(Option<Pad>),
    /// The first of these rates and layouts, if it is not one of them yet.
    Format(Vec<u32>, Vec<ChannelLayout>),
    Echo {
        gains: [f64; 2],
        /// In seconds, and how much of the sound comes back then.
        echoes: Vec<(f64, f64)>,
    },
    /// Channels in other places.
    Map(Map),
    /// Volume, mixing or another sample rate, one of them.
    Simple(Box<SoundFilters>),
    Tempo(f64),
    Fade(Fade),
    Trim(Trim),
    SetPts(Box<Expression>),
    SetRate(u32),
    /// For each channel, in samples or in seconds. The last one is for all that
    /// are not named if the flag is set.
    Delay(Vec<Time>, bool),
    Reverse,
}

/// How much silence goes behind the end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pad {
    /// So much more.
    More(Time),
    /// So much that all of it is as long as that.
    Whole(Time),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Time {
    Seconds(f64),
    Samples(i64),
}

impl Time {
    fn samples(self, link: &SoundLink) -> i64 {
        match self {
            Time::Seconds(seconds) => (seconds * f64::from(link.rate)).round() as i64,
            Time::Samples(samples) => samples,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fade {
    is_out: bool,
    start: Time,
    length: Time,
    curve: &'static str,
    silence: f64,
    unity: f64,
}

/// Sound passes if any of the starts is over and any of the ends is to come.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Trim {
    starts: Vec<Time>,
    ends: Vec<Time>,
    duration: Option<f64>,
    /// Counted from the first sample.
    numbers: (Option<i64>, Option<i64>),
}

impl SoundFilter {
    /// One filter with its options, such as `atempo=1.5`.
    pub fn new(text: &str) -> Result<Self, String> {
        let (name, options) = match text.split_once('=') {
            Some((name, options)) => (name.trim(), Some(options)),
            None => (text.trim(), None),
        };
        if let Some(entry) = entry::find(name) {
            let options = Options::new(name, entry.options, options)?;
            let filter = SoundFilter::Custom(Box::new((entry.new)(&options)?.named(text)));
            return filter.switched(name, &options);
        }
        let mut all = FILTERS.iter().chain(loud::FILTERS);
        let Some((name, known)) = all.find(|(known, _)| *known == name) else {
            let all = FILTERS.iter().chain(loud::FILTERS);
            let entries = entry::all().map(|entry| entry.name).filter(|name| *name != "volume");
            let names = all.map(|(name, _)| *name).chain(entries);
            let names: Vec<&str> = names.collect();
            return Err(format!(
                "there is no sound filter `{name}`; there are volume, aresample, pan, {}",
                names.join(", ")
            ));
        };
        let options = &Options::new(name, known, options)?;
        Self::known(name, options)?.switched(name, options)
    }

    /// The same, but only while the option `enable` says so.
    fn switched(self, name: &str, options: &Options) -> Result<Self, String> {
        if options.get("enable").is_none() {
            return Ok(self);
        }
        let enable = Box::new(options.expression("enable", "1", &ENABLE_NAMES)?);
        Ok(SoundFilter::While(enable, Box::new(self), switch(name)))
    }

    /// One of [`FILTERS`] or of [`loud`].
    fn known(name: &str, options: &Options) -> Result<Self, String> {
        let whole = |name: &str| {
            let is_given = options.get(name).is_some();
            let number = options.number(name, 0.0, 0.0, 9e15)?;
            Ok::<_, String>(is_given.then_some(number as i64))
        };
        Ok(match name {
            "anull" => SoundFilter::Same,
            "atempo" => SoundFilter::Tempo(options.number("tempo", 1.0, 0.5, 100.0)?),
            "afade" => {
                let types = [("in", false), ("out", true), ("0", false), ("1", true)];
                let time = |time, samples, usual| {
                    let seconds = options.seconds(time)?.filter(|seconds| *seconds > 0.0);
                    let samples = whole(samples)?.unwrap_or(usual);
                    Ok::<_, String>(seconds.map_or(Time::Samples(samples), Time::Seconds))
                };
                let curves = CURVES.map(|(name, _)| (name, name));
                SoundFilter::Fade(Fade {
                    is_out: options.choice("type", false, &types)?,
                    start: time("start_time", "start_sample", 0)?,
                    length: time("duration", "nb_samples", 44_100)?,
                    curve: options.choice("curve", "tri", &curves)?,
                    silence: options.number("silence", 0.0, 0.0, 1.0)?,
                    unity: options.number("unity", 1.0, 0.0, 1.0)?,
                })
            }
            "atrim" => {
                let times = |seconds, samples| {
                    let seconds = options.seconds(seconds)?.map(Time::Seconds);
                    let samples = whole(samples)?.map(Time::Samples);
                    Ok::<_, String>(seconds.into_iter().chain(samples).collect())
                };
                SoundFilter::Trim(Trim {
                    starts: times("start", "start_pts")?,
                    ends: times("end", "end_pts")?,
                    duration: options.seconds("duration")?.filter(|duration| *duration > 0.0),
                    numbers: (whole("start_sample")?, whole("end_sample")?),
                })
            }
            "asetpts" => {
                SoundFilter::SetPts(Box::new(options.expression("expr", "PTS", &SETPTS_NAMES)?))
            }
            "asetrate" => {
                SoundFilter::SetRate(options.number("sample_rate", 44_100.0, 1.0, 768_000.0)? as u32)
            }
            "adelay" => {
                let delay = |text: &str| {
                    let text = text.trim();
                    let (number, scale) = match (text.strip_suffix('S'), text.strip_suffix('s')) {
                        (Some(samples), _) => (samples, 0.0),
                        (_, Some(seconds)) => (seconds, 1.0),
                        _ => (text, 1e-3),
                    };
                    let number: Option<f64> = number.parse().ok();
                    let number = number.filter(|number| (0.0..1e9).contains(number));
                    let number = number.ok_or_else(|| {
                        let reason = "is not a time in ms, like 1.5s or like 4800S for samples";
                        options.wrong("delays", &format!("`{text}` {reason}"))
                    })?;
                    Ok(match scale {
                        0.0 => Time::Samples(number as i64),
                        scale => Time::Seconds(number * scale),
                    })
                };
                let delays = options.get("delays").unwrap_or("0").split('|').map(delay);
                let delays = delays.collect::<Result<_, String>>()?;
                SoundFilter::Delay(delays, options.flag("all", false)?)
            }
            "areverse" => SoundFilter::Reverse,
            "apad" => {
                // Both are -1 if they are not given.
                let time = |seconds: &str, samples: &str| {
                    let seconds = options.seconds(seconds)?.filter(|seconds| *seconds >= 0.0);
                    let samples = options.number(samples, -1.0, -1.0, 9e15)? as i64;
                    let samples = Some(samples).filter(|samples| *samples >= 0);
                    Ok::<_, String>(seconds.map(Time::Seconds).or(samples.map(Time::Samples)))
                };
                let more = time("pad_dur", "pad_len")?.map(Pad::More);
                let whole = time("whole_dur", "whole_len")?.map(Pad::Whole);
                if more.is_some() && whole.is_some() {
                    return Err("`apad`: give how much to add or how long all should be, not both".into());
                }
                SoundFilter::Pad(more.or(whole))
            }
            "aformat" => {
                let list = |name: &str| options.get(name).unwrap_or("").split('|').filter(|t| !t.is_empty());
                let rate = |text: &str| {
                    let rate = text.parse().ok().filter(|rate| (MIN_RATE..=MAX_RATE).contains(rate));
                    rate.ok_or_else(|| {
                        options.wrong("sample_rates", &format!("`{text}` is not a rate in Hz"))
                    })
                };
                let layout = |text: &str| {
                    ChannelLayout::from_name(text).ok_or_else(|| {
                        options.wrong("channel_layouts", &format!("`{text}` is not a layout like stereo"))
                    })
                };
                // Between filters all samples are floats.
                SoundFilter::Format(
                    list("sample_rates").map(rate).collect::<Result<_, _>>()?,
                    list("channel_layouts").map(layout).collect::<Result<_, _>>()?,
                )
            }
            "channelmap" => SoundFilter::Map(Map::new(options)?),
            "aecho" => {
                let list = |name: &str, usual: &'static str, most: f64| {
                    let text = options.get(name).unwrap_or(usual);
                    let number = |text: &str| {
                        let number = text.trim().parse().ok();
                        number.filter(|n| *n > 0.0 && *n <= most).ok_or_else(|| {
                            options.wrong(name, &format!("`{text}` is not a number up to {most}"))
                        })
                    };
                    text.split('|').map(number).collect::<Result<Vec<f64>, String>>()
                };
                let delays = list("delays", "1000", 90_000.0)?;
                let decays = list("decays", "0.5", 1.0)?;
                if delays.len() != decays.len() {
                    return Err("`aecho`: there have to be as many delays as decays".into());
                }
                SoundFilter::Echo {
                    gains: [options.number("in_gain", 0.6, 0.0, 1.0)?, options.number("out_gain", 0.3, 0.0, 1.0)?],
                    echoes: delays.iter().map(|delay| delay / 1000.0).zip(decays).collect(),
                }
            }
            name if loud::FILTERS.iter().any(|(known, _)| *known == name) => {
                SoundFilter::Loud(Box::new(Loud::new(name, options)?))
            }
            _ => return Err(format!("there is no sound filter `{name}`")),
        })
    }

    /// Whether sound comes out for ever, by whether it comes in like that.
    pub fn is_endless(&self, before: bool) -> Result<bool, String> {
        Ok(match self {
            SoundFilter::Trim(trim) => {
                let has_end = !trim.ends.is_empty() || trim.duration.is_some();
                before && !has_end && trim.numbers.1.is_none()
            }
            SoundFilter::Reverse if before => {
                return Err("`areverse` starts with the last sample, and there is none".into());
            }
            SoundFilter::Pad(pad) => before || pad.is_none(),
            SoundFilter::While(_, filter, _) => filter.is_endless(before)?,
            SoundFilter::Custom(custom) => match custom.length {
                Length::Same => before,
                Length::Endless => true,
            },
            _ => before,
        })
    }

    /// Whether the same pieces come out as go in, at the same times.
    fn keeps_count(&self) -> bool {
        match self {
            SoundFilter::Loud(loud) => loud.keeps_count(),
            SoundFilter::Custom(custom) => custom.keeps_count,
            SoundFilter::While(_, filter, _) => filter.keeps_count(),
            SoundFilter::Same | SoundFilter::Fade(_) => true,
            _ => false,
        }
    }

    /// How many samples pass before the first one comes out.
    fn late(&self, link: SoundLink) -> usize {
        match self {
            SoundFilter::Custom(custom) => custom.late(link),
            _ => 0,
        }
    }

    /// The only speakers that it knows, if there are such.
    fn layout(&self) -> Option<ChannelLayout> {
        match self {
            SoundFilter::Custom(custom) => custom.layout,
            SoundFilter::While(_, filter, _) => filter.layout(),
            _ => None,
        }
    }

    /// What it works like for sound like that of `link`, and what comes out.
    /// If the spot is not real, only the number of samples and their times count.
    pub fn stage(
        &self,
        link: SoundLink,
        spot: &Spot,
    ) -> Result<(Box<dyn Stage<Sound>>, SoundLink), String> {
        if let Some(layout) = self.layout().filter(|layout| *layout != link.layout) {
            return parts::in_layout(link, layout, |link| self.stage(link, spot));
        }
        let channels = link.channels();
        // It is made all the same, to find out whether it can be.
        if !spot.is_real && self.keeps_count() {
            let real = Spot { is_real: true, speaks: false, ..*spot };
            self.stage(link, &real)?;
            return SoundFilter::Same.stage(link, &real);
        }
        Ok(match self {
            SoundFilter::Custom(custom) => return custom.stage(link, spot),
            SoundFilter::While(enable, filter, switch) => {
                let (stage, to) = filter.stage(link, spot)?;
                if to != link {
                    return Err("`enable` is only for filters that leave the speakers as they are".into());
                }
                let stage = Switched {
                    enable: (**enable).clone(),
                    stage,
                    switch: *switch,
                    rate: link.rate,
                    count: 0,
                    waiting: VecDeque::new(),
                    past: VecDeque::from(vec![0.0; filter.late(link) * channels]),
                };
                (Box::new(stage), to)
            }
            SoundFilter::Loud(loud) => (loud.stage(link, spot), link),
            SoundFilter::Pad(pad) => {
                let stage = Padded { channels, pad: *pad, link, count: 0, end: 0, left: 0 };
                (Box::new(stage), link)
            }
            SoundFilter::Format(rates, layouts) => {
                let to = SoundLink {
                    rate: match rates.contains(&link.rate) {
                        true => link.rate,
                        false => rates.first().copied().unwrap_or(link.rate),
                    },
                    layout: match layouts.contains(&link.layout) {
                        true => link.layout,
                        false => layouts.first().copied().unwrap_or(link.layout),
                    },
                };
                (converter(link, to)?, to)
            }
            SoundFilter::Echo { gains, echoes } => {
                let samples = |(delay, decay): &(f64, f64)| {
                    ((delay * f64::from(link.rate)) as usize * channels, *decay as f32)
                };
                let echoes: Vec<_> = echoes.iter().map(samples).collect();
                let most = echoes.iter().map(|(delay, _)| *delay).max().unwrap_or(0);
                let past = VecDeque::from(vec![0.0; most]);
                let echo = Echo { gains: gains.map(|gain| gain as f32), echoes, past };
                (Streamed::stage(echo, link, 1.0), link)
            }
            SoundFilter::Map(map) => {
                let (stream, to) = map.stream(link)?;
                (Streamed::stage(stream, to, 1.0), to)
            }
            SoundFilter::Same => (Box::new(Changed(|_: &mut [f32], _| ())), link),
            SoundFilter::Simple(filters) => {
                let mixer = filters.mixer(link.layout)?;
                let layout = mixer.as_ref().map_or(link.layout, |(_, layout)| *layout);
                let to = SoundLink { layout, rate: filters.sample_rate.unwrap_or(link.rate) };
                let resampler = Resampler::new(layout.channels() as u16, link.rate, to.rate)
                    .map_err(|e| e.to_string())?;
                let mixer = mixer.map(|(mixer, _)| mixer);
                let stream = Simple { mixer, mixed: Vec::new(), resampler };
                let ratio = f64::from(to.rate) / f64::from(link.rate);
                let fills_start = filters.fills_start.then(|| link.channels());
                (Streamed::filling(stream, to, ratio, fills_start), to)
            }
            SoundFilter::Tempo(tempo) => {
                (Streamed::stage(Tempo::new(channels, link.rate, *tempo), link, 1.0), link)
            }
            SoundFilter::Fade(fade) => {
                let Fade { is_out, silence, unity, .. } = *fade;
                let (start, length) = (fade.start.samples(&link), fade.length.samples(&link));
                let (_, curve) = CURVES[CURVES.iter().position(|(n, _)| *n == fade.curve).unwrap_or(0)];
                let length = length.max(1);
                let change = move |samples: &mut [f32], first: i64| {
                    for (n, frame) in samples.chunks_exact_mut(channels).enumerate() {
                        let way = (first + n as i64 - start).clamp(0, length) as f64 / length as f64;
                        let way = if is_out { 1.0 - way } else { way };
                        // Outside of the fade it is all or nothing.
                        let part = if way >= 1.0 { 1.0 } else if way <= 0.0 { 0.0 } else { curve(way) };
                        let gain = silence + (unity - silence) * part;
                        frame.iter_mut().for_each(|s| *s = (f64::from(*s) * gain) as f32);
                    }
                };
                (Box::new(Changed(change)), link)
            }
            SoundFilter::Trim(trim) => {
                let samples = |times: &[Time]| -> Vec<i64> {
                    times.iter().map(|time| time.samples(&link)).collect()
                };
                let stage = Trimmed {
                    channels,
                    starts: samples(&trim.starts),
                    ends: samples(&trim.ends),
                    duration: trim.duration.map(|duration| Time::Seconds(duration).samples(&link)),
                    numbers: trim.numbers,
                    count: 0,
                    first: None,
                    end: None,
                    is_over: false,
                };
                (Box::new(stage), link)
            }
            SoundFilter::SetPts(expression) => {
                let stage = SetPts {
                    expression: (**expression).clone(),
                    link,
                    first: None,
                    count: 0,
                    before: [f64::NAN; 2],
                    end: None,
                };
                (Box::new(stage), link)
            }
            SoundFilter::SetRate(rate) => {
                (Box::new(Changed(|_: &mut [f32], _| ())), SoundLink { rate: *rate, ..link })
            }
            SoundFilter::Delay(delays, is_for_all) => {
                let last = delays.last().copied().filter(|_| *is_for_all);
                let delay = |channel| {
                    let delay: Option<Time> = delays.get(channel).copied().or(last);
                    delay.map_or(0, |delay| delay.samples(&link).max(0) as usize)
                };
                let delays: Vec<usize> = (0..channels).map(delay).collect();
                let most = delays.iter().copied().max().unwrap_or(0);
                if most.saturating_mul(4 * channels) > MOST_KEPT {
                    return Err("`adelay`: that is more than fits in memory".into());
                }
                let lanes = delays.iter().map(|&delay| VecDeque::from(vec![0.0; delay])).collect();
                (Streamed::stage(Delay { lanes, most }, link, 1.0), link)
            }
            SoundFilter::Reverse => {
                (Streamed::stage(Reverse { channels, kept: Vec::new() }, link, 1.0), link)
            }
        })
    }
}

/// Samples get other values where they are.
pub struct Changed<F>(pub F);

impl<F: FnMut(&mut [f32], i64)> Stage<Sound> for Changed<F> {
    fn push(&mut self, mut sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        (self.0)(&mut sound.samples, sound.start);
        out.push_back(sound);
        Ok(())
    }
}

/// What gives another number of samples than it gets, or gives them later.
pub trait Stream {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure>;
    fn finish(&mut self, out: &mut Vec<f32>);

    /// Whether nothing more comes out, whatever goes in.
    fn is_over(&self) -> bool {
        false
    }
}

/// Its output starts when its input does, and has no gaps.
pub struct Streamed<S> {
    stream: S,
    channels: usize,
    /// Samples out for each one that comes in.
    ratio: f64,
    /// Where the next output starts.
    next: Option<i64>,
    /// How many channels come in, if silence goes in front of a late start.
    fills_start: Option<usize>,
}

impl<S: Stream + 'static> Streamed<S> {
    pub fn stage(stream: S, to: SoundLink, ratio: f64) -> Box<dyn Stage<Sound>> {
        Self::filling(stream, to, ratio, None)
    }

    fn filling(
        stream: S,
        to: SoundLink,
        ratio: f64,
        fills_start: Option<usize>,
    ) -> Box<dyn Stage<Sound>> {
        Box::new(Streamed { stream, channels: to.channels(), ratio, next: None, fills_start })
    }
}

impl<S> Streamed<S> {
    fn give(&mut self, samples: Vec<f32>, out: &mut VecDeque<Sound>) {
        let start = self.next.unwrap_or(0);
        if !samples.is_empty() {
            self.next = Some(start + (samples.len() / self.channels) as i64);
            out.push_back(Sound { samples, start, tags: None });
        }
    }
}

impl<S: Stream> Stage<Sound> for Streamed<S> {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let ratio = self.ratio;
        let mut samples = Vec::new();
        if let (None, Some(channels), true) = (self.next, self.fills_start, sound.start > 0) {
            self.next = Some(0);
            let mut left = sound.start as usize * channels;
            let silence = vec![0.0; left.min(4096 * channels)];
            while left > 0 {
                let part = left.min(silence.len());
                self.stream.take(&silence[..part], &mut samples)?;
                left -= part;
            }
        }
        self.next.get_or_insert_with(|| (sound.start as f64 * ratio).round() as i64);
        self.stream.take(&sound.samples, &mut samples)?;
        self.give(samples, out);
        Ok(())
    }

    fn finish(&mut self, _: i64, out: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        let mut samples = Vec::new();
        self.stream.finish(&mut samples);
        self.give(samples, out);
        Ok(self.next.unwrap_or(0))
    }

    fn is_full(&self) -> bool {
        self.stream.is_over()
    }
}

/// A stream that gives as many samples as it gets, only later. They come out in
/// the same pieces and at the same times.
pub struct Later<S> {
    stream: S,
    /// Where each piece starts that has not come out, how many samples of all
    /// channels it has, and what is known about it.
    pieces: VecDeque<(i64, usize, Tags)>,
    made: Vec<f32>,
}

impl<S: Stream + 'static> Later<S> {
    pub fn stage(stream: S) -> Box<dyn Stage<Sound>> {
        Box::new(Later { stream, pieces: VecDeque::new(), made: Vec::new() })
    }
}

impl<S> Later<S> {
    fn give(&mut self, out: &mut VecDeque<Sound>) {
        while self.pieces.front().is_some_and(|(_, size, _)| *size <= self.made.len()) {
            if let Some((start, size, tags)) = self.pieces.pop_front() {
                out.push_back(Sound { samples: self.made.drain(..size).collect(), start, tags });
            }
        }
    }
}

impl<S: Stream> Stage<Sound> for Later<S> {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        self.pieces.push_back((sound.start, sound.samples.len(), sound.tags));
        self.stream.take(&sound.samples, &mut self.made)?;
        self.give(out);
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        self.stream.finish(&mut self.made);
        self.give(out);
        Ok(end)
    }
}

/// Turns sound into that of another rate and with other speakers.
pub fn converter(from: SoundLink, to: SoundLink) -> Result<Box<dyn Stage<Sound>>, String> {
    let mixer = (from.layout != to.layout).then(|| Mixer::new(from.layout, to.layout));
    let resampler = Resampler::new(to.layout.channels() as u16, from.rate, to.rate)
        .map_err(|e| e.to_string())?;
    let stream = Simple { mixer, mixed: Vec::new(), resampler };
    Ok(Streamed::stage(stream, to, f64::from(to.rate) / f64::from(from.rate)))
}

struct Simple {
    mixer: Option<Mixer>,
    mixed: Vec<f32>,
    resampler: Resampler,
}

impl Stream for Simple {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        let samples = match &self.mixer {
            Some(mixer) => {
                self.mixed.clear();
                mixer.process(samples, &mut self.mixed)?;
                &self.mixed
            }
            None => samples,
        };
        self.resampler.process(samples, out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        self.resampler.flush(out);
    }
}

impl Stream for Tempo {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        self.process(samples, out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        Tempo::finish(self, out);
    }
}

struct Delay {
    /// What each channel still has to give. It starts with silence.
    lanes: Vec<VecDeque<f32>>,
    /// The longest delay, which is how much longer the sound gets.
    most: usize,
}

impl Delay {
    fn put(&mut self, sample: impl Fn(usize) -> f32, out: &mut Vec<f32>) {
        for (channel, lane) in self.lanes.iter_mut().enumerate() {
            lane.push_back(sample(channel));
            out.extend(lane.pop_front());
        }
    }
}

impl Stream for Delay {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        for frame in samples.chunks_exact(self.lanes.len()) {
            self.put(|channel| frame[channel], out);
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        (0..self.most).for_each(|_| self.put(|_| 0.0, out));
    }
}

struct Reverse {
    channels: usize,
    kept: Vec<f32>,
}

impl Stream for Reverse {
    fn take(&mut self, samples: &[f32], _: &mut Vec<f32>) -> Result<(), Failure> {
        self.kept.extend_from_slice(samples);
        if 4 * self.kept.len() > MOST_KEPT {
            return Err(Failure::unsupported(format!(
                "`areverse` needs all sound in memory, and there is more than {} GB of it; cut \
                 it with -ss and -t",
                MOST_KEPT >> 30
            )));
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        let frames = std::mem::take(&mut self.kept);
        frames.chunks_exact(self.channels).rev().for_each(|frame| out.extend_from_slice(frame));
    }
}

/// Puts silence behind the end.
struct Padded {
    channels: usize,
    pad: Option<Pad>,
    link: SoundLink,
    /// Samples so far, and where the next one is.
    count: i64,
    end: i64,
    /// So much silence is still to come.
    left: i64,
}

impl Stage<Sound> for Padded {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let length = (sound.samples.len() / self.channels) as i64;
        self.count += length;
        self.end = sound.start + length;
        out.push_back(sound);
        Ok(())
    }

    fn go_on(&mut self, out: &mut VecDeque<Sound>) -> Result<bool, Failure> {
        let size = self.left.min(4096);
        if size > 0 {
            out.push_back(Sound {
                samples: vec![0.0; size as usize * self.channels],
                start: self.end,
                tags: None,
            });
            self.end += size;
            self.left -= size;
        }
        Ok(self.left > 0)
    }

    fn finish(&mut self, _: i64, _: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        self.left = match self.pad {
            None => i64::MAX - self.end.max(0),
            Some(Pad::More(more)) => more.samples(&self.link),
            Some(Pad::Whole(whole)) => (whole.samples(&self.link) - self.count).max(0),
        };
        Ok(self.end + self.left)
    }
}

struct Echo {
    /// For what comes in, and for all of it.
    gains: [f32; 2],
    /// How many samples ago, counted in all channels, and how much of them.
    echoes: Vec<(usize, f32)>,
    past: VecDeque<f32>,
}

impl Stream for Echo {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        for sample in samples {
            let back = |(delay, decay): &(usize, f32)| self.past[self.past.len() - delay] * decay;
            let echo: f32 = self.echoes.iter().map(back).sum();
            out.push((sample * self.gains[0] + echo) * self.gains[1]);
            self.past.push_back(*sample);
            self.past.pop_front();
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        // What comes back when there is nothing new.
        let silence = vec![0.0; self.past.len()];
        let _ = self.take(&silence, out);
    }
}

struct Trimmed {
    channels: usize,
    starts: Vec<i64>,
    ends: Vec<i64>,
    duration: Option<i64>,
    numbers: (Option<i64>, Option<i64>),
    /// Samples so far.
    count: i64,
    /// Where the first one that passed is, and behind the last one.
    first: Option<i64>,
    end: Option<i64>,
    is_over: bool,
}

impl Stage<Sound> for Trimmed {
    fn push(&mut self, mut sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let length = (sound.samples.len() / self.channels) as i64;
        let (start, stop) = (sound.start, sound.start + length);
        // Where a number counted from the first sample is.
        let place = |number: i64| start + number - self.count;
        let starts = self.starts.iter().copied().chain(self.numbers.0.map(place));
        let from = starts.min().unwrap_or(start).max(start).min(stop);
        if from < stop {
            self.first.get_or_insert(from);
        }
        let ends = self.ends.iter().copied().chain(self.numbers.1.map(place));
        // The duration counts from what passed first.
        let ends = ends.chain(self.first.zip(self.duration).map(|(first, length)| first + length));
        let to = ends.max();
        self.count += length;
        self.is_over = to.is_some_and(|to| to <= stop);
        let to = to.unwrap_or(stop).clamp(from, stop);
        if from < to {
            let place = |sample: i64| (sample - start) as usize * self.channels;
            sound.samples.truncate(place(to));
            sound.samples.drain(..place(from));
            self.end = Some(to);
            out.push_back(Sound { start: from, ..sound });
        }
        Ok(())
    }

    fn finish(&mut self, _: i64, _: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        Ok(self.end.unwrap_or(0))
    }

    fn is_full(&self) -> bool {
        self.is_over
    }
}

struct SetPts {
    expression: Expression,
    link: SoundLink,
    first: Option<f64>,
    count: i64,
    /// Where the last piece started, before and after.
    before: [f64; 2],
    end: Option<i64>,
}

impl Stage<Sound> for SetPts {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let length = (sound.samples.len() / self.link.channels()) as i64;
        let (start, rate) = (sound.start as f64, f64::from(self.link.rate));
        let first = *self.first.get_or_insert(start);
        let [before, after] = self.before;
        let (count, size) = (self.count as f64, length as f64);
        let new = self.expression.of(&[
            start, count, count, size, size, start / rate, 1.0 / rate, first, first / rate, rate,
            rate, before, before / rate, after, after / rate, f64::NAN, f64::NAN,
        ]);
        if new.is_nan() || new.abs() >= 9e15 {
            return Err(Failure::usage(format!(
                "`asetpts`: the sound at {} s gets no time: the value is {new}",
                start / rate
            )));
        }
        self.before = [start, new];
        self.count += length;
        let start = new.round() as i64;
        self.end = Some(start + length);
        out.push_back(Sound { start, ..sound });
        Ok(())
    }

    fn finish(&mut self, end: i64, _: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        Ok(self.end.unwrap_or(end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_1_SQRT_2;

    const LINK: SoundLink = SoundLink { layout: ChannelLayout::Stereo, rate: 1000 };
    const REAL: Spot = Spot { number: 0, speaks: false, is_real: true, gives_rgb: false };

    /// How loud ffmpeg makes 1 after a tenth, a quarter and seven tenths.
    #[test]
    fn curves_are_those_of_ffmpeg() {
        let wanted = [
            ("tri", [0.100_000, 0.250_000, 0.700_000]),
            ("qsin", [0.156_434, 0.382_683, 0.891_007]),
            ("hsin", [0.024_472, 0.146_447, 0.793_893]),
            ("log", [0.800_000, 0.879_588, 0.969_020]),
            ("ipar", [0.190_000, 0.437_500, 0.910_000]),
            ("qua", [0.010_000, 0.062_500, 0.490_000]),
            ("cub", [0.001_000, 0.015_625, 0.343_000]),
            ("squ", [0.316_228, 0.500_000, 0.836_660]),
            ("cbr", [0.464_159, 0.629_961, 0.887_904]),
            ("par", [0.051_317, 0.133_975, 0.452_277]),
            ("iqsin", [0.063_769, 0.160_861, 0.493_633]),
            ("ihsin", [0.204_833, 0.333_333, 0.630_990]),
            ("quat", [0.000_100, 0.003_906, 0.240_100]),
            ("quatr", [0.562_341, FRAC_1_SQRT_2, 0.914_691]),
            ("qsin2", [0.024_472, 0.146_447, 0.793_893]),
            ("hsin2", [0.000_599, 0.021_447, 0.630_265]),
            ("exp", [0.000_032, 0.000_178, 0.031_623]),
            ("esin", [0.072_555, 0.226_990, 0.329_314]),
            ("dese", [0.292_402, 0.396_850, 0.578_284]),
            ("desi", [0.004_000, 0.062_500, 0.892_000]),
            ("losi", [0.026_496, 0.117_632, 0.830_278]),
            ("sinc", [0.109_292, 0.300_105, 0.858_394]),
            ("isinc", [0.016_368, 0.099_684, 0.632_117]),
            ("nofade", [1.0, 1.0, 1.0]),
        ];
        assert_eq!(wanted.map(|(name, _)| name), CURVES.map(|(name, _)| name));
        for ((name, values), (_, curve)) in wanted.iter().zip(CURVES) {
            for (way, value) in [0.1, 0.25, 0.7].into_iter().zip(values) {
                let made = curve(way);
                assert!((made - value).abs() < 2e-6, "{name} at {way}: {made}, not {value}");
            }
        }
    }

    /// What a filter makes of stereo samples in pieces of 100, and where it
    /// starts and ends.
    fn run(text: &str, count: i64, start: i64) -> (i64, Vec<[f32; 2]>, i64) {
        let filter = SoundFilter::new(text).unwrap_or_else(|e| panic!("{text}: {e}"));
        let (mut stage, _) = filter.stage(LINK, &REAL).unwrap_or_else(|e| panic!("{text}: {e}"));
        let mut out = VecDeque::new();
        for from in (0..count).step_by(100) {
            let samples = (from..count.min(from + 100)).flat_map(|n| [n as f32, -(n as f32)]);
            let sound = Sound { samples: samples.collect(), start: start + from, tags: None };
            if !stage.is_full() {
                stage.push(sound, &mut out).unwrap();
            }
        }
        let end = stage.finish(start + count, &mut out).unwrap();
        let first = out.front().map_or(0, |sound| sound.start);
        let mut next = first;
        let mut all = Vec::new();
        for sound in out {
            assert_eq!(sound.start, next, "{text}: a gap");
            all.extend(sound.samples.chunks(2).map(|frame| [frame[0], frame[1]]));
            next += (sound.samples.len() / 2) as i64;
        }
        assert_eq!(end, next, "{text}: the end");
        (first, all, end)
    }

    #[test]
    fn samples_go_where_they_should() {
        for (text, first, count, begin, last) in [
            ("anull", 50, 1000, [0.0, 0.0], [999.0, -999.0]),
            ("atrim=0.2:0.4", 200, 200, [150.0, -150.0], [349.0, -349.0]),
            ("atrim=start_sample=30:end_sample=40", 80, 10, [30.0, -30.0], [39.0, -39.0]),
            ("atrim=start=0.5:duration=0.25", 500, 250, [450.0, -450.0], [699.0, -699.0]),
            ("atrim=end=0.06", 50, 10, [0.0, 0.0], [9.0, -9.0]),
            ("asetpts=PTS-STARTPTS", 0, 1000, [0.0, 0.0], [999.0, -999.0]),
            ("asetpts=PTS+0.5/TB", 550, 1000, [0.0, 0.0], [999.0, -999.0]),
            ("asetpts=N", 0, 1000, [0.0, 0.0], [999.0, -999.0]),
            ("areverse", 50, 1000, [999.0, -999.0], [0.0, 0.0]),
            ("adelay=20|50S", 50, 1050, [0.0, 0.0], [0.0, -999.0]),
            ("adelay=0.1s:all=1", 50, 1100, [0.0, 0.0], [999.0, -999.0]),
            ("adelay=100", 50, 1100, [0.0, 0.0], [999.0, 0.0]),
            ("atempo=2", 50, 500, [0.0, 0.0], [999.0, -999.0]),
        ] {
            let (start, samples, _) = run(text, 1000, 50);
            assert_eq!((start, samples.len()), (first, count), "{text}");
            assert_eq!(samples[0], begin, "{text}");
            if text != "atempo=2" {
                assert_eq!(samples[count - 1], last, "{text}");
            }
        }
    }

    /// The bands of `mcompand` are all as late as the latest one.
    #[test]
    fn bands_come_together() {
        let of = |delays: [&str; 2]| {
            let band = |top: u32, delay| format!("0.01\\,0.1 6 -47/-40\\,-17/-33 {top} {delay}");
            run(&format!("mcompand={} | {}", band(50, delays[0]), band(300, delays[1])), 1000, 0).1
        };
        let late = of(["0.05", "0.05"]);
        assert!(late[..50].iter().all(|frame| *frame == [0.0; 2]) && late[60][0] != 0.0);
        assert!(of(["0", "0.05"]) == late && of(["0.05", "0.02"]) == late);
        assert!(of(["0", "0"])[10][0] != 0.0);
    }

    #[test]
    fn fades_have_their_curves() {
        for (text, at, part) in [
            ("afade=st=0.1:d=0.2", 100, 0.0),
            ("afade=st=0.1:d=0.2", 150, 0.25),
            ("afade=st=0.1:d=0.2", 400, 1.0),
            ("afade=t=out:st=0.5:d=0.2", 499, 1.0),
            ("afade=t=out:st=0.5:d=0.2", 550, 0.75),
            ("afade=t=out:st=0.5:d=0.2", 700, 0.0),
            ("afade=ns=400:c=qua", 200, 0.25),
            ("afade=ns=400:curve=hsin", 100, 0.146_446_6),
            ("afade=ns=400:silence=0.5:unity=0.9", 200, 0.7),
        ] {
            let made = run(text, 1000, 0).1[at][0] / at as f32;
            assert!((made - part).abs() < 1e-4, "{text} at {at}: {made}");
        }
        for (name, curve) in CURVES.iter().filter(|(name, _)| *name != "nofade") {
            let values: Vec<f64> = (1..=50).map(|n| curve(f64::from(n) / 50.0)).collect();
            assert!((values[49] - 1.0).abs() < 1e-9, "{name}");
            assert!(values.windows(2).all(|pair| pair[0] <= pair[1]), "{name}");
        }
    }

    #[test]
    fn what_is_wrong_is_named() {
        for (text, reason) in [
            ("atempo=0.4", "not a number from 0.5 to 100"),
            ("afade=curve=round", "`round` is not known"),
            ("adelay=x", "`x` is not a time in ms"),
            ("lowpass=f=100:loud=1", "no option `loud`"),
            ("lowpass=t=x", "`x` is not known"),
            ("equalizer=c=XX", "`XX` is not a channel"),
            ("asetpts=foo", "`foo` is not known"),
        ] {
            let error = SoundFilter::new(text).expect_err(text);
            assert!(error.contains(reason), "{text}: {error}");
        }
        let error = SoundFilter::new("channelmap=5").unwrap().stage(LINK, &REAL).err().unwrap();
        assert!(error.contains("has no channel 5"), "{error}");
        let endless = |text: &str| SoundFilter::new(text).unwrap().is_endless(true);
        assert_eq!((endless("atrim=end=3"), endless("atrim=start=3")), (Ok(false), Ok(true)));
        assert!(endless("areverse").is_err());
    }
}
