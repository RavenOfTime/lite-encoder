//! Filters that say something about sound and leave it as it is: `astats`,
//! `ashowinfo`, `ametadata`, `aspectralstats`, `aphasemeter`, `replaygain` and
//! `drmeter`.

use std::collections::VecDeque;

use lite_encoder::audio::{
    ChannelLayout, FactFinder, Facts, ReplayGain, SpectrumFacts, SpectrumMeter, Stored,
};
use lite_encoder::filter::SoundWindow;

use super::super::finders::{plan, About, PLAN_OPTIONS};
use super::super::loud::{Listener, Listening};
use super::super::more::{short, time_text};
use super::super::stage::{Sound, SoundLink, Spot, Stage};
use super::super::Options;
use super::entry::{Custom, Entry, Switch};
use super::parts::{in_layout, Both, Cutter};
use crate::run::Failure;

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "astats",
        options: &[
            &["length"],
            &["metadata"],
            &["reset"],
            &["measure_perchannel"],
            &["measure_overall"],
        ],
        switch: Switch::None,
        new: statistics,
    },
    Entry { name: "ashowinfo", options: &[], switch: Switch::Skips, new: show },
    Entry { name: "ametadata", options: PLAN_OPTIONS, switch: Switch::Skips, new: metadata },
    Entry {
        name: "aspectralstats",
        options: &[&["win_size"], &["win_func"], &["overlap"], &["measure"]],
        switch: Switch::None,
        new: spectrum,
    },
    Entry {
        name: "aphasemeter",
        options: &[
            &["rate", "r"],
            &["size", "s"],
            &["rc"],
            &["gc"],
            &["bc"],
            &["mpc"],
            &["video"],
            &["phasing"],
            &["tolerance", "t"],
            &["angle", "a"],
            &["duration", "d"],
        ],
        switch: Switch::None,
        new: phase,
    },
    Entry {
        name: "replaygain",
        options: &[&["track_gain"], &["track_peak"]],
        switch: Switch::None,
        new: replay_gain,
    },
    Entry { name: "drmeter", options: &[&["length"]], switch: Switch::None, new: dynamic_range },
];

fn decibels(level: f64) -> f64 {
    20.0 * level.log10()
}

/// A number as C prints it, with six digits behind the point.
fn plain(value: f64) -> String {
    if value.is_nan() { "nan".into() } else { format!("{value:.6}") }
}

/// Which of some names are asked for, such as `Peak_level+RMS_level`.
fn chosen(options: &Options, name: &str, all: &[&str]) -> Result<Vec<bool>, String> {
    let Some(text) = options.get(name) else {
        return Ok(vec![true; all.len()]);
    };
    let mut chosen = vec![false; all.len()];
    // A sign in front changes what usually is there, which is all.
    if text.starts_with('-') {
        chosen.fill(true);
    }
    let mut rest = text;
    while !rest.is_empty() {
        let is_less = rest.starts_with('-');
        rest = rest.trim_start_matches(['+', '-', '|']);
        let end = rest.find(['+', '-', '|']).unwrap_or(rest.len());
        let own;
        (own, rest) = rest.split_at(end);
        match (own, all.iter().position(|known| *known == own)) {
            ("all", _) => chosen.fill(!is_less),
            ("none" | "0" | "", _) => {}
            (_, Some(place)) => chosen[place] = !is_less,
            _ => {
                let names = all.join(", ");
                return Err(options.wrong(name, &format!("`{own}` is not known; there are {names}")));
            }
        }
    }
    Ok(chosen)
}

// -------------------------------------------------------------------- astats --

/// The names of the measures for metadata and in what is said, in their order.
const FACTS: [(&str, &str); 28] = [
    ("DC_offset", "DC offset"),
    ("Min_level", "Min level"),
    ("Max_level", "Max level"),
    ("Min_difference", "Min difference"),
    ("Max_difference", "Max difference"),
    ("Mean_difference", "Mean difference"),
    ("RMS_difference", "RMS difference"),
    ("Peak_level", "Peak level dB"),
    ("RMS_level", "RMS level dB"),
    ("RMS_peak", "RMS peak dB"),
    ("RMS_trough", "RMS through dB"),
    ("Crest_factor", "Crest factor"),
    ("Flat_factor", "Flat factor"),
    ("Peak_count", "Peak count"),
    ("Abs_Peak_count", "Abs Peak count"),
    ("Noise_floor", "Noise floor dB"),
    ("Noise_floor_count", "Noise floor count"),
    ("Entropy", "Entropy"),
    ("Bit_depth", "Bit depth"),
    ("Dynamic_range", "Dynamic range"),
    ("Zero_crossings", "Zero crossings"),
    ("Zero_crossings_rate", "Zero crossings rate"),
    ("Number_of_samples", "Number of samples"),
    ("Number_of_NaNs", "Number of NaNs"),
    ("Number_of_Infs", "Number of Infs"),
    ("Number_of_denormals", "Number of denormals"),
    // `Bit_depth` has two more numbers in metadata than names.
    ("", ""),
    ("", ""),
];

/// What makes no sense for all channels together, and for one of them.
const ONLY_EACH: [&str; 4] =
    ["Crest_factor", "Dynamic_range", "Zero_crossings", "Zero_crossings_rate"];
const ONLY_ALL: [&str; 1] = ["Number_of_samples"];
/// Whole numbers have none of these.
const ONLY_FLOATS: [&str; 3] = ["Number_of_NaNs", "Number_of_Infs", "Number_of_denormals"];

/// Which measures are asked for.
type Chosen = Vec<bool>;

struct Statistics {
    finder: FactFinder,
    channels: usize,
    has_tags: bool,
    /// After how many pieces it starts again.
    reset: u64,
    count: u64,
    each: Chosen,
    overall: Chosen,
    spot: Spot,
}

fn statistics(options: &Options) -> Result<Custom, String> {
    let length = options.number("length", 0.05, 0.0, 10.0)?;
    let has_tags = options.flag("metadata", false)?;
    let reset = options.number("reset", 0.0, 0.0, f64::from(i32::MAX))? as u64;
    let names = FACTS.map(|(name, _)| name);
    let each = chosen(options, "measure_perchannel", &names[..26])?;
    let overall = chosen(options, "measure_overall", &names[..26])?;
    Ok(Custom::steady(move |link, spot| {
        Ok(Box::new(Listening::new(Statistics {
            finder: FactFinder::new(link.channels(), link.rate, length),
            channels: link.channels(),
            has_tags,
            reset,
            count: 0,
            each: each.clone(),
            overall: overall.clone(),
            spot: *spot,
        })))
    }))
}

/// One measure in numbers; the bits have four.
fn numbers(facts: &Facts, name: &str) -> Vec<f64> {
    vec![match name {
        "DC_offset" => facts.offset,
        "Min_level" => facts.lowest,
        "Max_level" => facts.highest,
        "Min_difference" => facts.least_step,
        "Max_difference" => facts.most_step,
        "Mean_difference" => facts.mean_step,
        "RMS_difference" => facts.rms_step,
        "Peak_level" => decibels(facts.peak),
        "RMS_level" => decibels(facts.rms),
        "RMS_peak" => decibels(facts.loudest_rms),
        "RMS_trough" => decibels(facts.quietest_rms),
        "Crest_factor" if facts.rms > 0.0 => facts.peak / facts.rms,
        "Crest_factor" => 1.0,
        "Flat_factor" => decibels(facts.flatness),
        "Peak_count" => facts.peaks,
        "Abs_Peak_count" => facts.absolute_peaks,
        "Noise_floor" => decibels(facts.floor),
        "Noise_floor_count" => facts.floor_count,
        "Entropy" => facts.entropy,
        "Bit_depth" => return facts.bits.map(f64::from).to_vec(),
        "Dynamic_range" => decibels(facts.range),
        "Zero_crossings" => facts.crossings as f64,
        "Zero_crossings_rate" => facts.crossing_rate,
        "Number_of_samples" => facts.count as f64,
        "Number_of_NaNs" => facts.not_numbers,
        "Number_of_Infs" => facts.endless,
        _ => facts.tiny,
    }]
}

impl Statistics {
    /// The measures of one channel, or of all if that is not one.
    fn wanted(&self, is_one: bool) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
        let chosen = if is_one { &self.each } else { &self.overall };
        let not: &[&str] = if is_one { &ONLY_ALL } else { &ONLY_EACH };
        let is_whole = self.finder.stored() != Stored::F32;
        let all = FACTS.iter().zip(chosen).filter(|(_, is_chosen)| **is_chosen).map(|(name, _)| *name);
        all.filter(move |(name, _)| {
            !not.contains(name) && !(is_whole && ONLY_FLOATS.contains(name))
        })
    }

    fn tag(&self, sound: &mut Sound) {
        let mut put = |channel: &str, facts: &Facts, is_one: bool| {
            for (name, _) in self.wanted(is_one) {
                let mut numbers = numbers(facts, name);
                // The peak of this one is not that of full scale.
                if name == "Crest_factor" && facts.rms > 0.0 {
                    numbers[0] = facts.loudest / facts.rms;
                }
                let name = match name {
                    // As ffmpeg has it, which writes over the other one.
                    "Abs_Peak_count" if is_one => "Peak_count".to_string(),
                    // These are written with spaces.
                    "Number_of_NaNs" | "Number_of_Infs" | "Number_of_denormals" => name.replace('_', " "),
                    name => name.to_string(),
                };
                for (number, value) in numbers.into_iter().enumerate() {
                    let more = if number == 0 { String::new() } else { (number + 1).to_string() };
                    sound.tag(&format!("lavfi.astats.{channel}.{name}{more}"), plain(value));
                }
            }
        };
        for channel in 0..self.channels {
            put(&(channel + 1).to_string(), &self.finder.facts(channel), true);
        }
        put("Overall", &self.finder.overall(), false);
    }

    fn say(&self, facts: &Facts, is_one: bool) {
        for (name, text) in self.wanted(is_one) {
            let numbers = numbers(facts, name);
            let value = match name {
                "Bit_depth" => numbers.iter().map(|bits| format!("{bits}")).collect::<Vec<_>>().join("/"),
                // How often something is there has no point in it, unless it is
                // the mean of all.
                "Peak_count" | "Abs_Peak_count" | "Noise_floor_count" | "Zero_crossings"
                | "Number_of_NaNs" | "Number_of_Infs" | "Number_of_denormals"
                    if is_one =>
                {
                    format!("{}", numbers[0])
                }
                "Number_of_samples" => format!("{}", numbers[0]),
                _ => plain(numbers[0]),
            };
            self.spot.say("astats", format_args!("{text}: {value}"));
        }
    }
}

impl Listener for Statistics {
    fn hear(&mut self, sound: &mut Sound) {
        if self.reset > 0 && self.count >= self.reset {
            self.finder.reset();
            self.count = 0;
        }
        self.count += 1;
        // Once there was a finer sample, whole numbers are not what they came from.
        let stored = Stored::of(&sound.samples).max(self.finder.stored());
        self.finder.hear(&sound.samples, stored);
        if self.has_tags {
            self.tag(sound);
        }
    }

    fn report(&mut self) {
        if self.each.contains(&true) {
            for channel in 0..self.channels {
                self.spot.say("astats", format_args!("Channel: {}", channel + 1));
                self.say(&self.finder.facts(channel), true);
            }
        }
        if self.overall.contains(&true) {
            self.spot.say("astats", format_args!("Overall"));
            self.say(&self.finder.overall(), false);
        }
    }
}

// ----------------------------------------------------------------- ashowinfo --

struct Show {
    count: u64,
    link: SoundLink,
    spot: Spot,
}

fn show(_: &Options) -> Result<Custom, String> {
    Ok(Custom::steady(|link, spot| {
        Ok(Box::new(Listening::new(Show { count: 0, link, spot: *spot })))
    }))
}

/// Adler-32 that starts with 0, over the bytes behind others that gave `before`.
fn checksum(before: u32, bytes: impl Iterator<Item = u8>) -> u32 {
    const MODULUS: u32 = 65_521;
    let (mut low, mut high) = (before & 0xFFFF, before >> 16);
    for byte in bytes {
        low = (low + u32::from(byte)) % MODULUS;
        high = (high + low) % MODULUS;
    }
    high << 16 | low
}

impl Listener for Show {
    fn hear(&mut self, sound: &mut Sound) {
        let channels = self.link.channels();
        let samples = &sound.samples;
        let whole = |scale: f64| move |sample: &f32| (f64::from(*sample) * scale) as i32;
        // Sound that was not made of whole numbers comes from decoders that keep
        // the channels apart.
        let (format, sums) = match Stored::of(samples) {
            Stored::S16 => {
                let bytes = samples.iter().map(whole(32_768.0));
                ("s16", vec![checksum(0, bytes.flat_map(|s| (s as i16).to_le_bytes()))])
            }
            Stored::S32 => {
                let bytes = samples.iter().map(whole(2_147_483_648.0));
                ("s32", vec![checksum(0, bytes.flat_map(i32::to_le_bytes))])
            }
            Stored::F32 => {
                let plane = |channel| {
                    let own = samples.iter().skip(channel).step_by(channels);
                    checksum(0, own.flat_map(|sample| sample.to_le_bytes()))
                };
                ("fltp", (0..channels).map(plane).collect())
            }
        };
        let all = match sums.as_slice() {
            [one] => *one,
            _ => (0..channels).fold(0, |all, channel| {
                let own = samples.iter().skip(channel).step_by(channels);
                checksum(all, own.flat_map(|sample| sample.to_le_bytes()))
            }),
        };
        let planes: String = sums.iter().map(|sum| format!("{sum:08X} ")).collect();
        self.spot.say(
            "ashowinfo",
            format_args!(
                "n:{} pts:{} pts_time:{} fmt:{format} channels:{channels} chlayout:{} rate:{} \
                 nb_samples:{} checksum:{all:08X} plane_checksums: [ {planes}]",
                self.count,
                sound.start,
                time_text(sound.start as f64 / f64::from(self.link.rate)),
                self.link.layout.name(),
                self.link.rate,
                samples.len() / channels,
            ),
        );
        self.count += 1;
    }

    fn report(&mut self) {}
}

// ----------------------------------------------------------------- ametadata --

struct Judged {
    about: About,
    rate: u32,
    chooses: bool,
}

fn metadata(options: &Options) -> Result<Custom, String> {
    let plan = plan(options)?;
    Ok(Custom::new(move |link, spot| {
        let about = plan.start("ametadata", 1.0 / f64::from(link.rate), spot)?;
        Ok((Box::new(Judged { about, rate: link.rate, chooses: plan.chooses() }), link))
    }))
}

impl Stage<Sound> for Judged {
    fn push(&mut self, mut sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let seconds = sound.start as f64 / f64::from(self.rate);
        if self.about.judge(&mut sound.tags, seconds)? {
            out.push_back(sound);
        }
        Ok(())
    }

    fn looks_at_pictures(&self) -> bool {
        self.chooses
    }
}

// ------------------------------------------------------------ aspectralstats --

const MEASURES: [&str; 13] = [
    "mean", "variance", "centroid", "spread", "skewness", "kurtosis", "entropy", "flatness",
    "crest", "flux", "slope", "decrease", "rolloff",
];

struct Spectrum {
    meters: Vec<SpectrumMeter>,
    chosen: Chosen,
}

fn spectrum(options: &Options) -> Result<Custom, String> {
    let size = options.number("win_size", 2048.0, 32.0, 65_536.0)? as usize;
    if !size.is_power_of_two() {
        return Err(options.wrong("win_size", "only powers of two are done here"));
    }
    let window = options.choice("win_func", SoundWindow::Hann, &SoundWindow::NAMES)?;
    let overlap = options.number("overlap", 0.5, 0.0, 1.0)?;
    let hop = ((size as f64 * (1.0 - overlap)) as usize).max(1);
    let chosen = chosen(options, "measure", &MEASURES)?;
    let window = window.samples(size);
    Ok(Custom::new(move |link, _| {
        let meters = (0..link.channels()).map(|_| SpectrumMeter::new(&window, hop, link.rate)).collect();
        let stage = Both {
            first: Box::new(Cutter::new(link.channels(), hop, false)),
            second: Box::new(Listening::new(Spectrum { meters, chosen: chosen.clone() })),
        };
        Ok((Box::new(stage), link))
    }))
}

impl Listener for Spectrum {
    fn hear(&mut self, sound: &mut Sound) {
        let channels = self.meters.len();
        for (channel, meter) in self.meters.iter_mut().enumerate() {
            let own = sound.samples.iter().skip(channel).step_by(channels).copied();
            let SpectrumFacts {
                mean, variance, centroid, spread, skewness, kurtosis, entropy, flatness, crest,
                flux, slope, decrease, rolloff,
            } = meter.measure(own);
            let values = [
                mean, variance, centroid, spread, skewness, kurtosis, entropy, flatness, crest,
                flux, slope, decrease, rolloff,
            ];
            for ((name, value), is_chosen) in MEASURES.iter().zip(values).zip(&self.chosen) {
                if *is_chosen {
                    let name = format!("lavfi.aspectralstats.{}.{name}", channel + 1);
                    sound.tag(&name, short(value, 6));
                }
            }
        }
    }

    fn report(&mut self) {}
}

// --------------------------------------------------------------- aphasemeter --

/// How alike the two channels are: 1 if they are the same, 0 if they have
/// nothing to do with each other, -1 if one is the other upside down.
pub fn likeness(samples: &[f32]) -> f64 {
    let pairs = samples.as_chunks::<2>().0;
    let sum: f64 = pairs
        .iter()
        .map(|[left, right]| {
            let power = left * left + right * right;
            f64::from(if power > 0.0 { 2.0 * left * right / power } else { 1.0 })
        })
        .sum();
    sum / pairs.len().max(1) as f64
}

/// One of the two things that it looks for.
struct Condition {
    name: &'static str,
    /// Since when it is so, and whether that was said.
    since: Option<(i64, bool)>,
}

/// What `aphasemeter` was asked to look for. The angle is in radians.
#[derive(Debug, Clone, Copy)]
pub struct Phasing {
    is_on: bool,
    tolerance: f64,
    angle: f64,
    seconds: f64,
}

impl Phasing {
    pub fn new(options: &Options) -> Result<Self, String> {
        Ok(Phasing {
            is_on: options.flag("phasing", false)?,
            tolerance: options.number("tolerance", 0.0, 0.0, 1.0)?,
            angle: options.number("angle", 170.0, 90.0, 180.0)?.to_radians(),
            seconds: options.seconds("duration")?.unwrap_or(2.0),
        })
    }
}

/// Tags stereo sound with how alike its channels are.
pub struct PhaseMeter {
    phasing: Phasing,
    conditions: [Condition; 2],
    rate: f64,
    end: i64,
    spot: Spot,
}

impl PhaseMeter {
    pub fn new(phasing: Phasing, rate: u32, spot: &Spot) -> Self {
        let conditions = ["mono", "out_phase"].map(|name| Condition { name, since: None });
        PhaseMeter { phasing, conditions, rate: f64::from(rate), end: 0, spot: *spot }
    }

    pub fn see(&mut self, sound: &mut Sound) -> f64 {
        let phase = likeness(&sound.samples);
        sound.tag("lavfi.aphasemeter.phase", plain(phase));
        self.end = sound.start + sound.samples.len() as i64 / 2;
        if self.phasing.is_on {
            let holds = [
                phase >= 1.0 - self.phasing.tolerance - 1e-6,
                phase <= self.phasing.angle.cos(),
            ];
            for (which, holds) in holds.into_iter().enumerate() {
                self.follow(which, holds, sound);
            }
        }
        phase
    }

    fn follow(&mut self, which: usize, holds: bool, sound: &mut Sound) {
        let condition = &mut self.conditions[which];
        let time = |samples: i64| time_text(samples as f64 / self.rate);
        if !holds {
            if let Some((since, true)) = condition.since.take() {
                let (end, length) = (time(sound.start), time(sound.start - since));
                let name = condition.name;
                sound.tag(&format!("lavfi.aphasemeter.{name}_end"), end);
                sound.tag(&format!("lavfi.aphasemeter.{name}_duration"), length);
                self.say_end(which, since, sound.start);
            }
            return;
        }
        let (since, is_said) = *condition.since.get_or_insert((sound.start, false));
        if !is_said && (self.end - since) as f64 >= self.phasing.seconds * self.rate {
            condition.since = Some((since, true));
            let name = condition.name;
            sound.tag(&format!("lavfi.aphasemeter.{name}_start"), time(since));
            self.spot.say("aphasemeter", format_args!("{name}_start: {}", time(since)));
        }
    }

    fn say_end(&self, which: usize, since: i64, end: i64) {
        let time = |samples: i64| time_text(samples as f64 / self.rate);
        let name = self.conditions[which].name;
        self.spot.say(
            "aphasemeter",
            format_args!("{name}_end: {} | {name}_duration: {}", time(end), time(end - since)),
        );
    }

    /// There is no more sound.
    pub fn end(&mut self) {
        for which in 0..self.conditions.len() {
            if let Some((since, true)) = self.conditions[which].since.take() {
                self.say_end(which, since, self.end);
            }
        }
    }
}

impl Listener for PhaseMeter {
    fn hear(&mut self, sound: &mut Sound) {
        self.see(sound);
    }

    fn report(&mut self) {
        self.end();
    }
}

fn phase(options: &Options) -> Result<Custom, String> {
    let phasing = Phasing::new(options)?;
    if options.flag("video", true)? {
        return Err(options.wrong("video", "the picture is not done here; video=0 leaves it out"));
    }
    Ok(Custom::new(move |link, spot| {
        in_layout(link, ChannelLayout::Stereo, |link| {
            let meter = PhaseMeter::new(phasing, link.rate, spot);
            Ok((Box::new(Listening::new(meter)), link))
        })
    }))
}

// ---------------------------------------------------------------- replaygain --

struct Replay {
    meter: ReplayGain,
    spot: Spot,
}

fn replay_gain(_: &Options) -> Result<Custom, String> {
    Ok(Custom::steady(|link, spot| {
        let meter = ReplayGain::new(link.channels(), link.rate);
        Ok(Box::new(Listening::new(Replay { meter, spot: *spot })))
    }))
}

impl Listener for Replay {
    fn hear(&mut self, sound: &mut Sound) {
        self.meter.hear(&sound.samples);
    }

    fn report(&mut self) {
        let (gain, peak) = self.meter.finish();
        self.spot.say("replaygain", format_args!("track_gain = {gain:+.2} dB"));
        self.spot.say("replaygain", format_args!("track_peak = {peak:.6}"));
    }
}

// ------------------------------------------------------------------- drmeter --

/// The dynamic range as the "TT Dynamic Range Meter" of the Pleasurize Music
/// Foundation has it: how far the second highest peak is above the loudest fifth.
struct DynamicRange {
    /// Samples of each channel in a block.
    size: usize,
    count: usize,
    /// The squares and the peak of the block that is not full, for each channel.
    now: Vec<(f64, f64)>,
    blocks: Vec<Vec<(f64, f64)>>,
    spot: Spot,
}

fn dynamic_range(options: &Options) -> Result<Custom, String> {
    let length = options.number("length", 3.0, 0.01, 10.0)?;
    Ok(Custom::steady(move |link, spot| {
        let channels = link.channels();
        Ok(Box::new(Listening::new(DynamicRange {
            size: (length * f64::from(link.rate)).round().max(1.0) as usize,
            count: 0,
            now: vec![(0.0, 0.0); channels],
            blocks: vec![Vec::new(); channels],
            spot: *spot,
        })))
    }))
}

impl DynamicRange {
    fn close(&mut self) {
        for (now, blocks) in self.now.iter_mut().zip(&mut self.blocks) {
            let (squares, peak) = std::mem::take(now);
            // A full tone counts as loud as its peak.
            blocks.push((2.0 * squares / self.count as f64, peak));
        }
        self.count = 0;
    }

    fn range(blocks: &[(f64, f64)]) -> Option<f64> {
        let mut powers: Vec<f64> = blocks.iter().map(|(power, _)| *power).collect();
        let mut peaks: Vec<f64> = blocks.iter().map(|(_, peak)| *peak).collect();
        powers.sort_by(|a, b| b.total_cmp(a));
        peaks.sort_by(|a, b| b.total_cmp(a));
        let loudest = powers.len().div_ceil(5);
        let power = powers[..loudest].iter().sum::<f64>() / loudest.max(1) as f64;
        let peak = *peaks.get(1).or(peaks.first())?;
        (power > 0.0 && peak > 0.0).then(|| decibels(peak / power.sqrt()))
    }
}

impl Listener for DynamicRange {
    fn hear(&mut self, sound: &mut Sound) {
        for frame in sound.samples.chunks_exact(self.now.len()) {
            for (sample, (squares, peak)) in frame.iter().zip(&mut self.now) {
                let sample = f64::from(*sample);
                *squares += sample * sample;
                *peak = peak.max(sample.abs());
            }
            self.count += 1;
            if self.count == self.size {
                self.close();
            }
        }
    }

    fn report(&mut self) {
        if self.count > 0 {
            self.close();
        }
        let ranges: Vec<Option<f64>> = self.blocks.iter().map(|own| Self::range(own)).collect();
        let Some(all) = ranges.iter().copied().collect::<Option<Vec<f64>>>() else {
            self.spot.say("drmeter", format_args!("No data, dynamic range not measurable"));
            return;
        };
        for (channel, range) in all.iter().enumerate() {
            let range = short(*range, 6);
            self.spot.say("drmeter", format_args!("Channel {}: DR: {range}", channel + 1));
        }
        let mean = short(all.iter().sum::<f64>() / all.len() as f64, 6);
        self.spot.say("drmeter", format_args!("Overall DR: {mean}"));
    }
}
