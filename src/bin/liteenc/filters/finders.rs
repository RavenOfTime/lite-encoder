//! Filters that find something out about pictures and leave them as they are:
//! `blackdetect`, `cropdetect`, `signalstats` and the like, and `metadata`,
//! which has what they found.

use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use lite_encoder::filter::{
    checksums, dark_samples, difference, histogram, profiles, spread, Histogram, PlaneStatistics, SceneChange,
    SignalMeter,
};
use lite_encoder::Error;

use super::more::{short, time_text, Entry, More, Want};
use super::stage::{tag, Layer, Link, Samples, Shot, Spot, Stage, Tags};
use super::{Names, Options};
use crate::colours;
use crate::expression::Expression;
use crate::run::Failure;

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "thumbnail",
        options: &[&["n"], &["log"]],
        has_enable: false,
        new: thumbnail,
    },
    Entry {
        name: "blackdetect",
        options: &[
            &["d", "black_min_duration"],
            &["pic_th", "picture_black_ratio_th"],
            &["pix_th", "pixel_black_th"],
        ],
        has_enable: false,
        new: black_detect,
    },
    Entry {
        name: "blackframe",
        options: &[&["amount"], &["threshold", "thresh"]],
        has_enable: false,
        new: black_frame,
    },
    Entry {
        name: "cropdetect",
        options: &[&["limit"], &["round"], &["reset", "reset_count"], &["skip"], &["mode"]],
        has_enable: true,
        new: crop_detect,
    },
    Entry {
        name: "freezedetect",
        options: &[&["n", "noise"], &["d", "duration"]],
        has_enable: false,
        new: freeze_detect,
    },
    Entry {
        name: "scdet",
        options: &[&["threshold", "t"], &["sc_pass", "s"]],
        has_enable: false,
        new: scene_detect,
    },
    Entry {
        name: "showinfo",
        options: &[&["checksum"], &["udu_sei_as_ascii"]],
        has_enable: false,
        new: show_info,
    },
    Entry {
        name: "signalstats",
        options: &[&["stat"], &["out"]],
        has_enable: false,
        new: signal_statistics,
    },
    Entry {
        name: "metadata",
        options: PLAN_OPTIONS,
        has_enable: true,
        new: metadata,
    },
];

/// Something that looks at pictures one after the other.
trait Finder {
    /// Returns whether the picture goes on.
    fn see(&mut self, shot: &mut Shot, layer: &Layer) -> Result<bool, Error>;

    /// There are no more.
    fn end(&mut self) {}

    /// Whether [`Self::see`] ever returns `false`.
    fn chooses(&self) -> bool {
        false
    }
}

struct Finding<T: Finder> {
    finder: T,
    has_ended: bool,
}

impl<T: Finder> Finding<T> {
    fn end(&mut self) {
        if !std::mem::replace(&mut self.has_ended, true) {
            self.finder.end();
        }
    }
}

impl<T: Finder> Stage for Finding<T> {
    fn push(&mut self, mut shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let goes_on = match shot.layer.clone() {
            Some(layer) => self.finder.see(&mut shot, &layer)?,
            None => true,
        };
        if goes_on {
            out.push_back(shot);
        }
        Ok(())
    }

    fn finish(&mut self, end: i64, _: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        self.end();
        Ok(end)
    }

    fn looks_at_pictures(&self) -> bool {
        self.finder.chooses()
    }
}

/// When nobody asks for more pictures, there is still something to say.
impl<T: Finder> Drop for Finding<T> {
    fn drop(&mut self) {
        self.end();
    }
}

fn found<T: Finder + 'static>(finder: T) -> Box<dyn Stage> {
    Box::new(Finding { finder, has_ended: false })
}

/// A time as it is written behind `pts_time:`.
fn seconds(time: f64) -> String {
    time_text(time)
}

/// A time in the unit that ffmpeg would count in.
fn ticks(shot: &Shot, tick: f64) -> i64 {
    (shot.seconds() / tick).round() as i64
}

// --------------------------------------------------------------- thumbnail --

fn thumbnail(options: &Options) -> Result<More, String> {
    let size = options.number("n", 100.0, 2.0, 1e6)? as usize;
    Ok(More::of_times(Want::Planes, move |link, spot| {
        let batch = Batch { size, seen: Vec::new(), first: 0, spot: *spot };
        Ok((Box::new(batch), link))
    }))
}

/// Of so many pictures the one that is most like all of them.
struct Batch {
    size: usize,
    /// With how often each value comes in each plane.
    seen: Vec<(Shot, Vec<Histogram>)>,
    /// The number of the first of these.
    first: u64,
    spot: Spot,
}

impl Batch {
    fn choose(&mut self, out: &mut VecDeque<Shot>) {
        let count = self.seen.len();
        let mut mean = vec![0.0; self.seen.first().map_or(0, |(_, counts)| 256 * counts.len())];
        for (_, counts) in &self.seen {
            for (mean, own) in mean.iter_mut().zip(counts.as_flattened()) {
                *mean += f64::from(*own) / count as f64;
            }
        }
        let error = |counts: &[Histogram]| -> f64 {
            let pairs = mean.iter().zip(counts.as_flattened());
            pairs.map(|(mean, own)| (mean - f64::from(*own)).powi(2)).sum()
        };
        let errors: Vec<f64> = self.seen.iter().map(|(_, counts)| error(counts)).collect();
        let best = (0..count).min_by(|&a, &b| errors[a].total_cmp(&errors[b]));
        let mut seen = std::mem::take(&mut self.seen);
        self.first += count as u64;
        if let Some(best) = best {
            let (shot, _) = seen.swap_remove(best);
            self.spot.say(
                "thumbnail",
                format_args!(
                    "frame id #{best} (pts_time={:.6}) selected from a set of {count} images",
                    shot.seconds()
                ),
            );
            out.push_back(shot);
        }
    }
}

impl Stage for Batch {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let counts = match &shot.layer {
            Some(layer) => {
                let planes = 0..layer.picture.planes.len();
                planes.map(|plane| histogram(&layer.picture, plane)).collect::<Result<_, _>>()?
            }
            None => Vec::new(),
        };
        self.seen.push((shot, counts));
        if self.seen.len() == self.size {
            self.choose(out);
        }
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        self.choose(out);
        Ok(end)
    }

    fn looks_at_pictures(&self) -> bool {
        true
    }
}

// ------------------------------------------------------------ black and still --

/// The value of luma for a part of the way from black to white.
fn luma(part: f64, link: &Link) -> f64 {
    match link.kind.range {
        lite_encoder::filter::Range::Limited => 16.0 + part * 219.0,
        lite_encoder::filter::Range::Full => part * 255.0,
    }
}

/// How many samples of luma are at most as bright as `most`, of how many.
fn dark(layer: &Layer, most: f64) -> Result<(u64, u64), Error> {
    match most {
        most if most < 0.0 => dark_samples(&layer.picture, 0, 0).map(|(_, all)| (0, all)),
        most => dark_samples(&layer.picture, 0, most as u8),
    }
}

fn black_detect(options: &Options) -> Result<More, String> {
    let least = options.number("d", 2.0, 0.0, f64::MAX)?;
    let part = options.number("pic_th", 0.98, 0.0, 1.0)?;
    let level = options.number("pix_th", 0.1, 0.0, 1.0)?;
    Ok(More::new(Want::Yuv, move |link, spot| {
        let level = luma(level, &link).floor();
        let black = Black { least, part, level, start: None, last: 0.0, spot: *spot };
        Ok((found(black), link))
    }))
}

struct Black {
    /// How many seconds it has to be black.
    least: f64,
    part: f64,
    level: f64,
    start: Option<f64>,
    last: f64,
    spot: Spot,
}

impl Black {
    fn over(&mut self, end: f64) {
        if let Some(start) = self.start.take().filter(|start| end - start >= self.least) {
            self.spot.say(
                "blackdetect",
                format_args!(
                    "black_start:{} black_end:{} black_duration:{}",
                    seconds(start),
                    seconds(end),
                    seconds(end - start)
                ),
            );
        }
    }
}

impl Finder for Black {
    fn see(&mut self, shot: &mut Shot, layer: &Layer) -> Result<bool, Error> {
        let (dark, all) = dark(layer, self.level)?;
        let time = shot.seconds();
        self.last = time;
        let is_black = dark as f64 / all as f64 >= self.part;
        if is_black && self.start.is_none() {
            self.start = Some(time);
            shot.tag("lavfi.black_start", seconds(time));
        } else if !is_black && self.start.is_some() {
            self.over(time);
            shot.tag("lavfi.black_end", seconds(time));
        }
        Ok(true)
    }

    fn end(&mut self) {
        self.over(self.last);
    }
}

fn black_frame(options: &Options) -> Result<More, String> {
    let amount = options.number("amount", 98.0, 0.0, 100.0)? as u64;
    let level = options.number("threshold", 32.0, 0.0, 255.0)?.floor() - 1.0;
    Ok(More::new(Want::Yuv, move |link, spot| {
        let black = BlackFrame { amount, level, tick: link.tick, count: 0, key: 0, spot: *spot };
        Ok((found(black), link))
    }))
}

struct BlackFrame {
    /// Hundredths of a picture that have to be black.
    amount: u64,
    level: f64,
    tick: f64,
    count: u64,
    /// The number of the last one that needed no other.
    key: u64,
    spot: Spot,
}

/// The letter for the type of a picture. Only of the first kind it is known.
fn letter(shot: &Shot) -> char {
    if shot.is_key { 'I' } else { '?' }
}

impl Finder for BlackFrame {
    fn see(&mut self, shot: &mut Shot, layer: &Layer) -> Result<bool, Error> {
        let (dark, all) = dark(layer, self.level)?;
        let part = dark * 100 / all;
        if shot.is_key {
            self.key = self.count;
        }
        if part >= self.amount {
            self.spot.say(
                "blackframe",
                format_args!(
                    "frame:{} pblack:{part} pts:{} t:{:.6} type:{} last_keyframe:{}",
                    self.count,
                    ticks(shot, self.tick),
                    shot.seconds(),
                    letter(shot),
                    self.key
                ),
            );
            shot.tag("lavfi.blackframe.pblack", part.to_string());
        }
        self.count += 1;
        Ok(true)
    }
}

fn freeze_detect(options: &Options) -> Result<More, String> {
    let noise = options.number("n", 0.001, 0.0, 1.0)?;
    let least = options.seconds("d")?.unwrap_or(2.0);
    Ok(More::new(Want::Planes, move |link, spot| {
        let still = Still { noise, least, first: None, is_still: false, spot: *spot };
        Ok((found(still), link))
    }))
}

struct Still {
    /// How far a picture can be from another one that is the same.
    noise: f64,
    least: f64,
    /// The picture that all others are compared with, and its time.
    first: Option<(Arc<Layer>, f64)>,
    is_still: bool,
    spot: Spot,
}

impl Finder for Still {
    fn see(&mut self, shot: &mut Shot, layer: &Layer) -> Result<bool, Error> {
        let time = shot.seconds();
        let mut is_same = false;
        if let Some((first, start)) = &self.first {
            let start = *start;
            let (mut sum, mut count) = (0, 0);
            for plane in 0..layer.picture.planes.len() {
                let (own, samples) = difference(&first.picture, &layer.picture, plane)?;
                sum += own;
                count += samples;
            }
            is_same = sum as f64 / count.max(1) as f64 / 256.0 <= self.noise;
            let mut tell = |name: &str, value: f64| {
                let value = seconds(value);
                let name = format!("lavfi.freezedetect.{name}");
                self.spot.say("freezedetect", format_args!("{name}: {value}"));
                shot.tag(&name, value);
            };
            if is_same && !self.is_still && time - start >= self.least {
                self.is_still = true;
                tell("freeze_start", start);
            } else if !is_same && self.is_still {
                self.is_still = false;
                tell("freeze_duration", time - start);
                tell("freeze_end", time);
            }
        }
        if !is_same {
            self.first = shot.layer.clone().map(|layer| (layer, time));
        }
        Ok(true)
    }
}

// --------------------------------------------------------------- cropdetect --

fn crop_detect(options: &Options) -> Result<More, String> {
    options.choice("mode", (), &[("black", ()), ("0", ())])?;
    let limit = options.number("limit", 24.0 / 255.0, 0.0, 65535.0)?;
    let round = options.number("round", 16.0, 0.0, 65535.0)? as i64;
    let reset = options.number("reset", 0.0, 0.0, 1e9)? as i64;
    let skip = options.number("skip", 2.0, 0.0, 1e9)? as i64;
    Ok(More::new(Want::Yuv, move |link, spot| {
        let edges = Edges {
            limit,
            round: match round {
                0 | 1 => 16,
                odd if odd % 2 == 1 => 2 * odd,
                even => even,
            },
            reset,
            count: -skip,
            found: Edges::nothing(link.shape.size),
            size: link.shape.size,
            tick: link.tick,
            spot: *spot,
        };
        Ok((found(edges), link))
    }))
}

struct Edges {
    limit: f64,
    /// What the sides have to be multiples of.
    round: i64,
    /// After so many pictures it starts again.
    reset: i64,
    count: i64,
    /// The first and last column and the first and last row with something in
    /// it.
    found: [i64; 4],
    size: (u32, u32),
    tick: f64,
    spot: Spot,
}

impl Edges {
    fn nothing(size: (u32, u32)) -> [i64; 4] {
        [i64::from(size.0) - 1, 0, i64::from(size.1) - 1, 0]
    }

    /// Where a row of samples from `first` to `last` starts, and how many of
    /// them there are, so that both suit chroma and [`Self::round`].
    fn part(&self, first: i64, last: i64) -> (i64, i64) {
        let start = (first + 1) & !1;
        let length = last - start + 1;
        let less = length % self.round;
        (start + ((less / 2 + 1) & !1), length - less)
    }
}

impl Finder for Edges {
    fn see(&mut self, shot: &mut Shot, layer: &Layer) -> Result<bool, Error> {
        self.count += 1;
        if self.count <= 0 {
            return Ok(true);
        }
        if self.reset > 0 && self.count > self.reset {
            self.found = Self::nothing(self.size);
            self.count = 1;
        }
        let limit = if self.limit < 1.0 { (self.limit * 255.0).round() } else { self.limit };
        let (rows, columns) = profiles(&layer.picture)?;
        let is_bright = |mean: &u32| f64::from(*mean) > limit;
        for (place, means) in [(0, &columns), (2, &rows)] {
            if let Some(first) = means.iter().position(is_bright) {
                self.found[place] = self.found[place].min(first as i64);
            }
            if let Some(last) = means.iter().rposition(is_bright) {
                self.found[place + 1] = self.found[place + 1].max(last as i64);
            }
        }
        let [x1, x2, y1, y2] = self.found;
        let ((x, w), (y, h)) = (self.part(x1, x2), self.part(y1, y2));
        let numbers =
            [("x1", x1), ("x2", x2), ("y1", y1), ("y2", y2), ("w", w), ("h", h), ("x", x), ("y", y)];
        for (name, number) in numbers {
            shot.tag(&format!("lavfi.cropdetect.{name}"), number.to_string());
        }
        shot.tag("lavfi.cropdetect.limit", format!("{:.6}", self.limit));
        if w > 0 && h > 0 {
            self.spot.say(
                "cropdetect",
                format_args!(
                    "x1:{x1} x2:{x2} y1:{y1} y2:{y2} w:{w} h:{h} x:{x} y:{y} pts:{} t:{:.6} \
                     limit:{:.6} crop={w}:{h}:{x}:{y}",
                    ticks(shot, self.tick),
                    shot.seconds(),
                    self.limit
                ),
            );
        }
        Ok(true)
    }
}

// -------------------------------------------------------------------- scenes --

fn scene_detect(options: &Options) -> Result<More, String> {
    let threshold = options.number("threshold", 10.0, 0.0, 100.0)?;
    let passes = options.flag("sc_pass", false)?;
    let make = move |link, spot: &Spot| {
        let cuts = Cuts { threshold, passes, scene: SceneChange::default(), spot: *spot };
        Ok((found(cuts), link))
    };
    let filter = if passes { More::of_times } else { More::new };
    Ok(filter(Want::Yuv, make))
}

struct Cuts {
    threshold: f64,
    /// Whether only the first pictures of scenes go on.
    passes: bool,
    scene: SceneChange,
    spot: Spot,
}

impl Finder for Cuts {
    fn see(&mut self, shot: &mut Shot, layer: &Layer) -> Result<bool, Error> {
        // In hundredths of the 256 values there are.
        let (mean, change) = self.scene.measure(&layer.picture)?;
        let [mean, change] = [mean, change].map(|own| own * 100.0 / 256.0);
        let score = mean.min(change).clamp(0.0, 100.0);
        shot.tag("lavfi.scd.mafd", format!("{mean:.3}"));
        shot.tag("lavfi.scd.score", format!("{score:.3}"));
        let is_cut = score >= self.threshold;
        if is_cut {
            let time = seconds(shot.seconds());
            self.spot.say(
                "scdet",
                format_args!("lavfi.scd.score: {score:.3}, lavfi.scd.time: {time}"),
            );
            shot.tag("lavfi.scd.time", time);
        }
        Ok(is_cut || !self.passes)
    }

    fn chooses(&self) -> bool {
        self.passes
    }
}

// ------------------------------------------------------------------- numbers --

fn show_info(options: &Options) -> Result<More, String> {
    let has_checksums = options.flag("checksum", true)?;
    options.flag("udu_sei_as_ascii", false)?;
    Ok(More::new(Want::Any, move |link, spot| {
        let ticks = (1.0 / link.tick).round();
        let base = if (1.0 / ticks - link.tick).abs() < 1e-12 {
            format!("1/{ticks}")
        } else {
            let (pictures, per) = link.rate.unwrap_or((0, 1));
            format!("{per}/{pictures}")
        };
        let (pictures, per) = link.rate.unwrap_or((0, 1));
        spot.say(
            "showinfo",
            format_args!("config in time_base: {base}, frame_rate: {pictures}/{per}"),
        );
        Ok((found(Info { link, has_checksums, count: 0, spot: *spot }), link))
    }))
}

struct Info {
    link: Link,
    has_checksums: bool,
    count: u64,
    spot: Spot,
}

impl Finder for Info {
    fn see(&mut self, shot: &mut Shot, layer: &Layer) -> Result<bool, Error> {
        if !self.spot.speaks {
            return Ok(true);
        }
        let list = |all: &[String]| all.join(" ");
        let link = &self.link;
        let (width, height) = link.shape.size;
        let step = link.step().map_or(0.0, |step| step as f64 / 1e9);
        let (sar, per) = link.shape.pixels.map_or((0, 1), |p| (p.width(), p.height()));
        let mut text = format!(
            "n:{:4} pts:{:7} pts_time:{:<7} duration:{:7} duration_time:{:<7} fmt:{} \
             cl:unspecified sar:{sar}/{per} s:{width}x{height} i:P iskey:{} type:{} ",
            self.count,
            ticks(shot, link.tick),
            seconds(shot.seconds()),
            (step / link.tick).round(),
            seconds(step),
            layer.picture.format.name(),
            u8::from(shot.is_key),
            letter(shot),
        );
        if self.has_checksums {
            let (all, planes) = checksums(&layer.picture)?;
            let planes: Vec<String> = planes.iter().map(|sum| format!("{sum:08X}")).collect();
            let (mut means, mut spreads) = (Vec::new(), Vec::new());
            for plane in 0..planes.len() {
                let (mean, own) = spread(&histogram(&layer.picture, plane)?);
                means.push(format!("{}", mean.round()));
                spreads.push(format!("{own:.1}"));
            }
            text += &format!(
                "checksum:{all:08X} plane_checksum:[{}] mean:[{}] stdev:[{}]",
                list(&planes),
                list(&means),
                list(&spreads)
            );
        }
        self.spot.say("showinfo", format_args!("{text}"));
        let [mut range, mut matrix, primaries, transfer] = colours::names(&link.colour);
        if link.samples != Samples::Yuv {
            (range, matrix) = ("pc", "gbr");
        }
        self.spot.say(
            "showinfo",
            format_args!(
                "color_range:{range} color_space:{matrix} color_primaries:{primaries} \
                 color_trc:{transfer}"
            ),
        );
        self.count += 1;
        Ok(true)
    }
}

fn signal_statistics(options: &Options) -> Result<More, String> {
    for name in ["stat", "out"] {
        if options.get(name).is_some() {
            return Err(options.wrong(name, "only the numbers about all samples are here"));
        }
    }
    Ok(More::new(Want::Yuv, |link, _| Ok((found(Signals(SignalMeter::new())), link))))
}

struct Signals(SignalMeter);

impl Finder for Signals {
    fn see(&mut self, shot: &mut Shot, layer: &Layer) -> Result<bool, Error> {
        let found = self.0.measure(&layer.picture)?;
        let mut tag = |name: &str, value: f64| {
            shot.tag(&format!("lavfi.signalstats.{name}"), short(value, 6));
        };
        for (name, plane) in ["Y", "U", "V", "SAT"].into_iter().zip(&found.planes) {
            let PlaneStatistics { least, low, mean, high, most } = *plane;
            tag(&format!("{name}MIN"), f64::from(least));
            tag(&format!("{name}LOW"), f64::from(low));
            tag(&format!("{name}AVG"), mean);
            tag(&format!("{name}HIGH"), f64::from(high));
            tag(&format!("{name}MAX"), f64::from(most));
        }
        tag("HUEMED", f64::from(found.hue.0));
        tag("HUEAVG", found.hue.1);
        for (name, change) in ["Y", "U", "V"].into_iter().zip(found.changes) {
            tag(&format!("{name}DIF"), change);
        }
        for (name, bits) in ["Y", "U", "V"].into_iter().zip(found.bits) {
            tag(&format!("{name}BITDEPTH"), f64::from(bits));
        }
        Ok(true)
    }
}

// ------------------------------------------------------------------ metadata --

/// What `metadata` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Only pictures go on that have it.
    Select,
    Add,
    Modify,
    Delete,
    Print,
}

/// How two values are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum How {
    Same,
    Starts,
    Ends,
    Less,
    Equal,
    Greater,
    Computed,
}

/// The options that `metadata` and `ametadata` have.
pub const PLAN_OPTIONS: &[Names] =
    &[&["mode"], &["key"], &["value"], &["function"], &["expr"], &["file"], &["direct"]];

pub fn plan(options: &Options) -> Result<Plan, String> {
    let modes = [
        ("select", Mode::Select),
        ("add", Mode::Add),
        ("modify", Mode::Modify),
        ("delete", Mode::Delete),
        ("print", Mode::Print),
    ];
    let mode = options.choice("mode", Mode::Select, &modes)?;
    let hows = [
        ("same_str", How::Same),
        ("starts_with", How::Starts),
        ("less", How::Less),
        ("equal", How::Equal),
        ("greater", How::Greater),
        ("expr", How::Computed),
        ("ends_with", How::Ends),
    ];
    let how = options.choice("function", How::Same, &hows)?;
    options.flag("direct", false)?;
    let given = |name: &str| options.get(name).map(str::to_string);
    let (key, value, file) = (given("key"), given("value"), given("file"));
    if key.is_none() && matches!(mode, Mode::Select | Mode::Add | Mode::Modify) {
        return Err(options.wrong("key", "say which one"));
    }
    if value.is_none() && matches!(mode, Mode::Add | Mode::Modify) {
        return Err(options.wrong("value", "say what it is to be"));
    }
    let names = ["VALUE1", "VALUE2"];
    let expression = match (how, options.get("expr")) {
        (How::Computed, None) => return Err(options.wrong("expr", "say what to compute")),
        (How::Computed, _) => Some(options.expression("expr", "1", &names)?),
        _ => None,
    };
    Ok(Plan { mode, how, key, value, file, expression })
}

/// `metadata` or `ametadata`, as it was asked for.
#[derive(Clone)]
pub struct Plan {
    mode: Mode,
    how: How,
    key: Option<String>,
    value: Option<String>,
    file: Option<String>,
    expression: Option<Expression>,
}

impl Plan {
    /// Whether only some pictures or pieces of sound go on.
    pub fn chooses(&self) -> bool {
        self.mode == Mode::Select
    }

    /// `tick` is what times are counted in, in seconds.
    pub fn start(&self, name: &'static str, tick: f64, spot: &Spot) -> Result<About, String> {
        let is_said = spot.speaks && self.mode == Mode::Print;
        let out: Option<Box<dyn Write>> = match self.file.as_deref().filter(|_| is_said) {
            Some("-" | "pipe:1") => Some(Box::new(std::io::stdout())),
            Some("pipe:2") => Some(Box::new(std::io::stderr())),
            Some(name) => {
                let file = File::create(name).map_err(|e| format!("cannot write '{name}': {e}"))?;
                Some(Box::new(file))
            }
            None => None,
        };
        Ok(About { plan: self.clone(), name, out, count: 0, tick, spot: *spot })
    }
}

fn metadata(options: &Options) -> Result<More, String> {
    let plan = plan(options)?;
    let filter = if plan.chooses() { More::of_times } else { More::new };
    Ok(filter(Want::Any, move |link: Link, spot: &Spot| {
        Ok((found(plan.start("metadata", link.tick, spot)?), link))
    }))
}

pub struct About {
    plan: Plan,
    name: &'static str,
    /// The file that it goes to.
    out: Option<Box<dyn Write>>,
    count: u64,
    tick: f64,
    spot: Spot,
}

impl About {
    /// Whether a value is as asked for. Without that any will do.
    fn suits(&self, own: &str) -> bool {
        let Some(wanted) = &self.plan.value else {
            return true;
        };
        let numbers = || -> Option<(f64, f64)> {
            Some((own.trim().parse().ok()?, wanted.trim().parse().ok()?))
        };
        let holds = |test: fn(f64, f64) -> bool| numbers().is_some_and(|(a, b)| test(a, b));
        /// Two numbers that are no further apart are equal.
        const NEAR: f64 = f32::EPSILON as f64;
        match self.plan.how {
            How::Same => own == wanted,
            How::Starts => own.starts_with(wanted.as_str()),
            How::Ends => own.ends_with(wanted.as_str()),
            How::Less => holds(|a, b| a < b - NEAR),
            How::Equal => holds(|a, b| (a - b).abs() < NEAR),
            How::Greater => holds(|a, b| a > b + NEAR),
            How::Computed => numbers().is_some_and(|(a, b)| {
                self.plan.expression.as_ref().is_some_and(|e| e.of(&[a, b]) != 0.0)
            }),
        }
    }

    fn write(&mut self, line: &str) -> Result<(), Error> {
        match &mut self.out {
            Some(out) => Ok(writeln!(out, "{line}")?),
            None => {
                self.spot.say(self.name, format_args!("{line}"));
                Ok(())
            }
        }
    }
}

impl About {
    /// Look at what is known about a picture or a piece of sound that starts at
    /// some time, change it, and return whether it goes on.
    pub fn judge(&mut self, all: &mut Tags, seconds: f64) -> Result<bool, Error> {
        let number = self.count;
        self.count += 1;
        let key = self.plan.key.clone();
        let tags = all.clone().unwrap_or_default();
        let own = key.as_ref().and_then(|key| tags.iter().find(|(name, _)| name == key));
        let suits = own.is_some_and(|(_, own)| self.suits(own));
        match self.plan.mode {
            Mode::Select => return Ok(suits),
            Mode::Add | Mode::Modify => {
                let is_new = own.is_none();
                if let (Some(key), Some(value)) = (&key, &self.plan.value) {
                    if is_new == (self.plan.mode == Mode::Add) {
                        tag(all, key, value.clone());
                    }
                }
            }
            Mode::Delete if key.is_none() => *all = None,
            Mode::Delete => {
                if suits {
                    let rest = tags.iter().filter(|(name, _)| Some(name) != key.as_ref());
                    *all = Some(Arc::new(rest.cloned().collect()));
                }
            }
            Mode::Print => {
                let is_wanted = if key.is_some() { suits } else { !tags.is_empty() };
                if !is_wanted || !self.spot.speaks {
                    return Ok(true);
                }
                let (pts, time) = ((seconds / self.tick).round() as i64, time_text(seconds));
                self.write(&format!("frame:{number:<4} pts:{pts:<7} pts_time:{time}"))?;
                for (name, value) in tags.iter() {
                    if key.as_ref().is_none_or(|key| key == name) {
                        self.write(&format!("{name}={value}"))?;
                    }
                }
            }
        }
        Ok(true)
    }
}

impl Finder for About {
    fn see(&mut self, shot: &mut Shot, _: &Layer) -> Result<bool, Error> {
        let seconds = shot.seconds();
        self.judge(&mut shot.tags, seconds)
    }

    fn chooses(&self) -> bool {
        self.plan.chooses()
    }
}
