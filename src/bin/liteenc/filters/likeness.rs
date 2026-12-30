//! Filters that compare pictures and say what came of it: `psnr` and `ssim`
//! with those of a second input, `idet` with the ones before and after.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use lite_encoder::filter::{similarity, squared_error, weaving, Picture};
use lite_encoder::Error;

use super::flow::{Ports, Work, Worker};
use super::joints::{over, Pair, Paired};
use super::mixing::pictures;
use super::more::{into_yuv, Entry, JointEntry, More, Several, Want};
use super::stage::{Layer, Link, Samples, Shot, Spot, Stage};
use super::Options;
use crate::expression::Expression;
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::Failure;

pub const FILTERS: &[Entry] = &[Entry {
    name: "idet",
    options: &[
        &["intl_thres"], &["prog_thres"], &["rep_thres"], &["half_life"],
        &["analyze_interlaced_flag"],
    ],
    has_enable: false,
    new: interlace_detect,
}];

pub const JOINTS: &[JointEntry] = &[
    JointEntry {
        name: "psnr",
        options: &[
            &["stats_file", "f"], &["stats_version"], &["output_max"], &["eof_action"],
            &["shortest"], &["repeatlast"], &["ts_sync_mode"], &["enable"],
        ],
        has_enable: false,
        new: signal_to_noise,
    },
    JointEntry {
        name: "ssim",
        options: &[
            &["stats_file", "f"], &["eof_action"], &["shortest"], &["repeatlast"],
            &["ts_sync_mode"], &["enable"],
        ],
        has_enable: false,
        new: structure,
    },
];

// --------------------------------------------------------- with a second input --

/// The planes in the order in which they are named.
type Named = &'static [(char, usize)];

const YUV: Named = &[('y', 0), ('u', 1), ('v', 2)];
/// The planes of gbrp are in another order than their name.
const RGB: Named = &[('r', 2), ('g', 0), ('b', 1)];

/// What compares two pictures, and in the end says how near they all were.
trait Meter {
    /// Returns the findings of this pair, and what goes to the file about it.
    fn see(&mut self, a: &Picture, b: &Picture, planes: Named) -> Result<Findings, Error>;

    /// What there is to say about all of them.
    fn sum(&self, planes: Named) -> String;
}

struct Findings {
    tags: Vec<(String, String)>,
    line: String,
}

struct Compared {
    name: &'static str,
    pair: Pair,
    links: [Link; 2],
    planes: Named,
    meter: Box<dyn Meter>,
    enable: Option<Expression>,
    out: Option<Box<dyn Write>>,
    /// Of the pictures, and of those that were compared.
    count: u64,
    seen: u64,
    spot: Spot,
}

impl Compared {
    /// The picture of a layer as it is compared.
    fn picture(&self, layer: &Arc<Layer>, input: usize) -> Result<Arc<Layer>, Error> {
        let link = &self.links[input];
        if self.planes == RGB || link.samples == Samples::Yuv {
            return Ok(layer.clone());
        }
        let mut own = Layer::clone(layer);
        into_yuv(&mut own, link.kind)?;
        Ok(Arc::new(own))
    }
}

impl Worker for Compared {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let (mut shot, other) = match self.pair.next(ports) {
            Paired::Not(work) => return Ok(work),
            Paired::Both(shot, other) => (shot, other),
        };
        let place = [shot.seconds(), self.count as f64];
        self.count += 1;
        let is_on = self.enable.as_ref().is_none_or(|own| own.of(&place) != 0.0);
        if let (Some(own), Some(other), true) =
            (&shot.layer, other.and_then(|other| other.layer), is_on)
        {
            let (own, other) = (self.picture(own, 0)?, self.picture(&other, 1)?);
            let found = self.meter.see(&own.picture, &other.picture, self.planes)?;
            self.seen += 1;
            for (name, value) in found.tags {
                shot.tag(&format!("lavfi.{}.{name}", self.name), value);
            }
            if let Some(out) = &mut self.out {
                writeln!(out, "n:{} {}", self.seen, found.line).map_err(Error::from)?;
            }
        }
        ports.output(0).push(shot);
        Ok(Work::Some)
    }
}

/// The last word comes when nobody asks for more pictures, whatever the reason.
impl Drop for Compared {
    fn drop(&mut self) {
        if self.seen > 0 {
            let text = self.meter.sum(self.planes);
            self.spot.say(self.name, format_args!("{} {text}", self.name.to_uppercase()));
        }
    }
}

/// The filter that such a meter makes. `head` is the first line of its file.
fn compared(
    name: &'static str,
    options: &Options,
    head: impl Fn(Named) -> String + Send + Sync + 'static,
    meter: impl Fn() -> Box<dyn Meter> + Send + Sync + 'static,
) -> Result<Several, String> {
    let over = over(options)?;
    options.choice("ts_sync_mode", (), &[("default", ()), ("0", ())])?;
    let enable = options.get("enable").map(|_| options.expression("enable", "1", &["t", "n"]));
    let enable = enable.transpose()?;
    let file = options.get("stats_file").map(str::to_string);
    let inputs = vec![(Kind::Video, Want::Planes); 2];
    Ok(Several::new(inputs, vec![Kind::Video], move |given, spot| {
        let links = pictures(name, given)?;
        let is_rgb = links.iter().all(|link| link.samples == Samples::Rgb);
        let planes = if is_rgb { RGB } else { YUV };
        let mut out: Option<Box<dyn Write>> = match file.as_deref().filter(|_| spot.speaks) {
            None => None,
            Some("-") => Some(Box::new(std::io::stdout())),
            Some(name) => {
                let file = File::create(name).map_err(|e| format!("cannot write '{name}': {e}"))?;
                Some(Box::new(std::io::BufWriter::new(file)))
            }
        };
        if let Some(out) = &mut out {
            write!(out, "{}", head(planes)).map_err(|e| e.to_string())?;
        }
        let worker = Compared {
            name,
            pair: Pair::new(over),
            links: [links[0], links[1]],
            planes,
            meter: meter(),
            enable: enable.clone(),
            out,
            count: 0,
            seen: 0,
            spot: *spot,
        };
        Ok((Box::new(worker), vec![(AnyLink::Pictures(links[0]), Pair::is_endless(over, given))]))
    }))
}

/// How many times larger the largest square is than the mean one, in decibels.
fn decibels(error: f64) -> f64 {
    10.0 * (255.0 * 255.0 / error).log10()
}

/// A finding is a short number in ffmpeg, and its last digits show that.
fn found(number: f64) -> String {
    format!("{:.6}", number as f32)
}

struct Noise {
    has_most: bool,
    /// The sum of the mean errors of each plane, and of all of them together.
    planes: [f64; 3],
    all: f64,
    least: f64,
    most: f64,
    count: u64,
}

fn signal_to_noise(options: &Options) -> Result<Several, String> {
    let version = options.number("stats_version", 1.0, 1.0, 2.0)?;
    let has_most = options.flag("output_max", false)?;
    if has_most && version < 2.0 {
        return Err(options.wrong("output_max", "this needs `stats_version=2`"));
    }
    let head = move |planes: Named| {
        let mut text = String::new();
        if version >= 2.0 {
            text.push_str("psnr_log_version:2 fields:n");
            for kind in ["mse", "psnr", "max"].iter().take(if has_most { 3 } else { 2 }) {
                let _ = write!(text, ",{kind}_avg");
                for (name, _) in planes {
                    let _ = write!(text, ",{kind}_{name}");
                }
            }
            text.push('\n');
        }
        text
    };
    compared("psnr", options, head, move || {
        let (planes, all, most) = ([0.0; 3], 0.0, 0.0);
        Box::new(Noise { has_most, planes, all, least: f64::INFINITY, most, count: 0 })
    })
}

impl Meter for Noise {
    fn see(&mut self, a: &Picture, b: &Picture, planes: Named) -> Result<Findings, Error> {
        let mut errors = [0.0; 3];
        let (mut squares, mut samples) = (0, 0);
        for (error, (_, plane)) in errors.iter_mut().zip(planes) {
            let (sum, count) = squared_error(a, b, *plane)?;
            *error = sum as f64 / count as f64;
            squares += sum;
            samples += count;
        }
        let all = squares as f64 / samples as f64;
        self.planes.iter_mut().zip(errors).for_each(|(sum, own)| *sum += own);
        self.all += all;
        self.least = self.least.min(all);
        self.most = self.most.max(all);
        self.count += 1;

        let mut tags = Vec::new();
        let mut line = format!("mse_avg:{all:.2} ");
        let mut levels = format!("psnr_avg:{:.2} ", decibels(all));
        let mut most = "max_avg:255 ".to_string();
        for ((name, _), error) in planes.iter().zip(errors) {
            let level = decibels(error);
            let _ = write!(line, "mse_{name}:{error:.2} ");
            let _ = write!(levels, "psnr_{name}:{level:.2} ");
            let _ = write!(most, "max_{name}:255 ");
            tags.push((format!("mse.{name}"), found(error)));
            tags.push((format!("psnr.{name}"), found(level)));
        }
        tags.push(("mse_avg".into(), found(all)));
        tags.push(("psnr_avg".into(), found(decibels(all))));
        line.push_str(&levels);
        if self.has_most {
            line.push_str(&most);
        }
        Ok(Findings { tags, line })
    }

    fn sum(&self, planes: Named) -> String {
        let count = self.count as f64;
        let mut text = String::new();
        for ((name, _), sum) in planes.iter().zip(self.planes) {
            let _ = write!(text, "{name}:{:.6} ", decibels(sum / count));
        }
        let [all, least, most] = [self.all / count, self.most, self.least].map(decibels);
        text + &format!("average:{all:.6} min:{least:.6} max:{most:.6}")
    }
}

struct Structure {
    planes: [f64; 3],
    all: f64,
    count: u64,
}

fn structure(options: &Options) -> Result<Several, String> {
    compared("ssim", options, |_| String::new(), || {
        Box::new(Structure { planes: [0.0; 3], all: 0.0, count: 0 })
    })
}

/// How far a likeness is from 1, in decibels.
fn likeness_level(likeness: f64) -> f64 {
    if likeness >= 1.0 { f64::INFINITY } else { -10.0 * (1.0 - likeness).log10() }
}

impl Meter for Structure {
    fn see(&mut self, a: &Picture, b: &Picture, planes: Named) -> Result<Findings, Error> {
        let mut own = [0.0; 3];
        let (mut sum, mut samples) = (0.0, 0);
        for (own, (_, plane)) in own.iter_mut().zip(planes) {
            let (width, height) = a.format.plane_size(*plane, a.width, a.height);
            // A plane without room for a window has no likeness, as in ffmpeg.
            *own = similarity(a, b, *plane)?.unwrap_or(f64::NAN);
            sum += *own * (width * height) as f64;
            samples += width * height;
        }
        let all = sum / samples as f64;
        self.planes.iter_mut().zip(own).for_each(|(sum, own)| *sum += own);
        self.all += all;
        self.count += 1;
        let mut tags = Vec::new();
        let mut line = String::new();
        for ((name, _), own) in planes.iter().zip(own) {
            let name = name.to_ascii_uppercase();
            let _ = write!(line, "{name}:{own:.6} ");
            tags.push((name.to_string(), found(own)));
        }
        let level = likeness_level(all);
        tags.push(("All".into(), found(all)));
        tags.push(("dB".into(), found(level)));
        line.push_str(&format!("All:{all:.6} ({level:.6})"));
        Ok(Findings { tags, line })
    }

    fn sum(&self, planes: Named) -> String {
        let mut text = String::new();
        let means = planes.iter().zip(self.planes).map(|((name, _), sum)| (*name, sum));
        for (name, sum) in means {
            let mean = sum / self.count as f64;
            let name = name.to_ascii_uppercase();
            let _ = write!(text, "{name}:{mean:.6} ({:.6}) ", likeness_level(mean));
        }
        let all = self.all / self.count as f64;
        text + &format!("All:{all:.6} ({:.6})", likeness_level(all))
    }
}

// --------------------------------------------------------------------- idet --

/// What the rows of a picture look like. The first letters are ffmpeg's: the
/// top field first, the bottom field first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Look {
    Top,
    Bottom,
    Plain,
    Unclear,
}

const LOOKS: [(Look, &str, &str); 4] = [
    (Look::Top, "tff", "TFF"),
    (Look::Bottom, "bff", "BFF"),
    (Look::Plain, "progressive", "Progressive"),
    (Look::Unclear, "undetermined", "Undetermined"),
];

const REPEATS: [(&str, &str); 3] = [("neither", "Neither"), ("top", "Top"), ("bottom", "Bottom")];

/// How often something was found: since the start, and with what is long ago
/// counting less.
#[derive(Debug, Clone, Copy)]
struct Tally<const N: usize> {
    all: [u64; N],
    fading: [f64; N],
}

impl<const N: usize> Default for Tally<N> {
    fn default() -> Self {
        Tally { all: [0; N], fading: [0.0; N] }
    }
}

impl<const N: usize> Tally<N> {
    fn count(&mut self, what: usize, fade: f64) {
        self.fading.iter_mut().for_each(|own| *own *= fade);
        self.fading[what] += 1.0;
        self.all[what] += 1;
    }
}

struct Fields {
    /// How many times rougher something has to be to count.
    woven: f64,
    plain: f64,
    repeated: f64,
    fade: f64,
    last: Option<Arc<Layer>>,
    waiting: Option<Shot>,
    /// What the last four pictures looked like by themselves, the last one first.
    past: [Look; 4],
    /// What they are taken for together.
    whole: Look,
    repeats: Tally<3>,
    singles: Tally<4>,
    wholes: Tally<4>,
    has_ended: bool,
    spot: Spot,
}

fn interlace_detect(options: &Options) -> Result<More, String> {
    let limit = |name, usual| options.number(name, usual, -1.0, f64::from(f32::MAX));
    let woven = limit("intl_thres", 1.04)?;
    let plain = limit("prog_thres", 1.5)?;
    let repeated = limit("rep_thres", 3.0)?;
    let half_life = options.number("half_life", 0.0, -1.0, f64::from(i32::MAX))?;
    if options.number("analyze_interlaced_flag", 0.0, 0.0, f64::from(i32::MAX))? != 0.0 {
        let reason = "liteenc does not read what the film says about its fields here";
        return Err(options.wrong("analyze_interlaced_flag", reason));
    }
    let fade = if half_life > 0.0 { 0.5f64.powf(1.0 / half_life) } else { 1.0 };
    Ok(More::new(Want::Planes, move |link, spot| {
        let fields = Fields {
            woven,
            plain,
            repeated,
            fade,
            last: None,
            waiting: None,
            past: [Look::Unclear; 4],
            whole: Look::Unclear,
            repeats: Tally::default(),
            singles: Tally::default(),
            wholes: Tally::default(),
            has_ended: false,
            spot: *spot,
        };
        Ok((Box::new(fields), link))
    }))
}

/// What pictures are taken for of which the last four looked like `past`: if
/// those that are clear agree, and are more than two, or the first ones.
fn together(past: &[Look; 4], before: Look) -> Look {
    let mut clear = past.iter().filter(|look| **look != Look::Unclear);
    let Some(first) = clear.next() else {
        return before;
    };
    let others = clear.clone().count();
    let is_enough = before == Look::Unclear || others >= 2;
    if is_enough && clear.all(|look| look == first) { *first } else { before }
}

impl Fields {
    /// Look at the picture that waits, now that the one behind it is known.
    fn judge(&mut self, next: Option<&Arc<Layer>>) -> Result<Option<Shot>, Error> {
        let Some(mut shot) = self.waiting.take() else {
            return Ok(None);
        };
        let Some(now) = shot.layer.clone() else {
            return Ok(Some(shot));
        };
        let last = self.last.replace(now.clone()).unwrap_or_else(|| now.clone());
        let next = next.unwrap_or(&now);
        let found = weaving(&last.picture, &now.picture, &next.picture)?;
        let [upper, lower] = found.woven.map(|sum| sum as f64);
        let single = if upper > self.woven * lower {
            Look::Top
        } else if lower > self.woven * upper {
            Look::Bottom
        } else if lower > self.plain * found.own as f64 {
            Look::Plain
        } else {
            Look::Unclear
        };
        // The field that did not change came twice.
        let [upper, lower] = found.changes.map(|sum| sum as f64);
        let repeat = if lower > self.repeated * upper {
            1
        } else if upper > self.repeated * lower {
            2
        } else {
            0
        };
        self.past.rotate_right(1);
        self.past[0] = single;
        self.whole = together(&self.past, self.whole);
        self.repeats.count(repeat, self.fade);
        self.singles.count(single as usize, self.fade);
        self.wholes.count(self.whole as usize, self.fade);

        shot.tag("lavfi.idet.repeated.current_frame", REPEATS[repeat].0.into());
        for ((name, _), count) in REPEATS.iter().zip(self.repeats.fading) {
            shot.tag(&format!("lavfi.idet.repeated.{name}"), format!("{count:.2}"));
        }
        for (kind, look, tally) in
            [("single", single, &self.singles), ("multiple", self.whole, &self.wholes)]
        {
            let name = LOOKS[look as usize].1;
            shot.tag(&format!("lavfi.idet.{kind}.current_frame"), name.into());
            for ((_, name, _), count) in LOOKS.iter().zip(tally.fading) {
                shot.tag(&format!("lavfi.idet.{kind}.{name}"), format!("{count:.2}"));
            }
        }
        Ok(Some(shot))
    }

    fn end(&mut self) {
        if std::mem::replace(&mut self.has_ended, true) || self.singles.all == [0; 4] {
            return;
        }
        let mut text = String::new();
        for ((_, name), count) in REPEATS.iter().zip(self.repeats.all) {
            let _ = write!(text, " {name}:{count:6}");
        }
        self.spot.say("idet", format_args!("Repeated Fields:{text}"));
        for (kind, tally) in [("Single", &self.singles), ("Multi", &self.wholes)] {
            let mut text = String::new();
            for ((_, _, name), count) in LOOKS.iter().zip(tally.all) {
                let _ = write!(text, " {name}:{count:6}");
            }
            self.spot.say("idet", format_args!("{kind} frame detection:{text}"));
        }
    }
}

impl Stage for Fields {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        out.extend(self.judge(shot.layer.as_ref())?);
        self.waiting = Some(shot);
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        out.extend(self.judge(None)?);
        self.end();
        Ok(end)
    }
}

/// When nobody asks for more pictures, there is still something to say.
impl Drop for Fields {
    fn drop(&mut self) {
        self.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_pictures_make_up_their_mind_together() {
        let read = |letter: char| match letter {
            't' => Look::Top,
            'b' => Look::Bottom,
            'p' => Look::Plain,
            _ => Look::Unclear,
        };
        let film = |singles: &str| -> String {
            let (mut past, mut whole) = ([Look::Unclear; 4], Look::Unclear);
            singles
                .chars()
                .map(|letter| {
                    past.rotate_right(1);
                    past[0] = read(letter);
                    whole = together(&past, whole);
                    ['t', 'b', 'p', 'u'][whole as usize]
                })
                .collect()
        };
        // What ffmpeg makes of films that look like this.
        assert_eq!(film("ppttttttt"), "ppppptttt");
        assert_eq!(film("uutttbbbbb"), "uuttttttbb");
        assert_eq!(film("ptttub"), "pppptt");
    }

    #[test]
    fn levels_are_those_of_ffmpeg() {
        assert_eq!(format!("{:.6}", decibels(0.0)), "inf");
        assert_eq!(format!("{:.2}", decibels(24.07)), "34.32");
        assert_eq!(format!("{:.4}", likeness_level(0.957362)), "13.7020");
        assert_eq!(format!("{:.6}", likeness_level(1.0)), "inf");
    }
}
