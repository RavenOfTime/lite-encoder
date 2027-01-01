//! Filters that make one picture of several: `blend`, `tblend`, `xfade`,
//! `maskedmerge`, `alphamerge` and `alphaextract`. And `acrossfade`.

use std::collections::VecDeque;
use std::sync::Arc;

use lite_encoder::filter::{
    blend, masked_merge, transition, BlendMode, Blender, Picture, PixelFormat, Range,
    Transition,
};
use lite_encoder::Error;

use super::flow::{Ports, Work, Worker};
use super::joints::{over, Feed, Outlook, Pair, Paired, SAME};
use super::more::{Entry, JointEntry, Joined, More, Several, Want};
use super::sounds::{fade_curve, Curve};
use super::stage::{Layer, Link, Samples, Shot, Sound, Stage};
use super::{Names, Options};
use crate::expression::Expression;
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::Failure;
use crate::say::caution;

/// The options of `blend` and `tblend`, in ffmpeg's order.
macro_rules! blend_names {
    ($($more:expr),*) => {
        &[
            &["c0_mode"], &["c1_mode"], &["c2_mode"], &["c3_mode"], &["all_mode"],
            &["c0_expr"], &["c1_expr"], &["c2_expr"], &["c3_expr"], &["all_expr"],
            &["c0_opacity"], &["c1_opacity"], &["c2_opacity"], &["c3_opacity"], &["all_opacity"],
            $($more),*
        ]
    };
}

pub const FILTERS: &[Entry] = &[
    Entry { name: "tblend", options: blend_names!(), has_enable: false, new: tblend },
    Entry { name: "alphaextract", options: &[], has_enable: false, new: alpha_extract },
];

/// What filters with two inputs do when the second one ends.
const LATE: [Names; 3] = [&["eof_action"], &["shortest"], &["repeatlast"]];

pub const JOINTS: &[JointEntry] = &[
    JointEntry {
        name: "blend",
        options: blend_names!(LATE[0], LATE[1], LATE[2], &["enable"]),
        has_enable: false, new: blend_two,
    },
    JointEntry { name: "maskedmerge", options: &[&["planes"], &["enable"]], has_enable: false, new: masked },
    JointEntry { name: "alphamerge", options: &LATE, has_enable: false, new: alpha_merge },
    JointEntry {
        name: "xfade",
        options: &[&["transition"], &["duration"], &["offset"], &["expr"]],
        has_enable: false, new: cross_fade,
    },
    JointEntry {
        name: "acrossfade",
        options: &[
            &["nb_samples", "ns"], &["duration", "d"], &["overlap", "o"], &["curve1", "c1"],
            &["curve2", "c2"],
        ],
        has_enable: false, new: cross_fade_sound,
    },
];

/// The pictures of an input that a filter was given, and an error if they are
/// not as large as those of the first.
pub fn pictures(filter: &str, given: &[Outlook]) -> Result<Vec<Link>, String> {
    let mut links = Vec::with_capacity(given.len());
    for (link, _) in given {
        let AnyLink::Pictures(link) = link else {
            return Err(format!("`{filter}` is for pictures"));
        };
        links.push(*link);
    }
    let size = |link: &Link| format!("{}x{}", link.shape.size.0, link.shape.size.1);
    match links.iter().find(|link| link.shape.size != links[0].shape.size) {
        Some(other) => Err(format!(
            "the inputs of `{filter}` have to be of the same size, and are {} and {}; `scale` \
             changes one",
            size(&links[0]),
            size(other)
        )),
        None => Ok(links),
    }
}

// ----------------------------------------------------------- two at a time --

/// What becomes of a picture and the one of the second input that is seen at
/// the same time.
type Work2 = Box<dyn FnMut(&mut Layer, &Layer, f64, u64) -> Result<(), Error>>;

/// Does something to every picture of a first input with the one of a second.
struct Two {
    pair: Pair,
    work: Work2,
    enable: Option<Expression>,
    count: u64,
}

impl Two {
    fn joined(name: &str, options: &Options, given: &[Outlook], work: Work2) -> Joined {
        pictures(name, given)?;
        let over = over(options)?;
        let enable = options.get("enable").map(|_| options.expression("enable", "1", &["t", "n"]));
        let worker = Two { pair: Pair::new(over), work, enable: enable.transpose()?, count: 0 };
        Ok((Box::new(worker), vec![(given[0].0, Pair::is_endless(over, given))]))
    }
}

impl Worker for Two {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let (mut shot, other) = match self.pair.next(ports) {
            Paired::Not(work) => return Ok(work),
            Paired::Both(shot, other) => (shot, other),
        };
        let number = self.count;
        self.count += 1;
        let time = shot.seconds();
        let is_on = self.enable.as_ref().is_none_or(|own| own.of(&[time, number as f64]) != 0.0);
        // Where there is no second picture yet, the first one stays as it is.
        if let (Some(layer), Some(other), true) =
            (&mut shot.layer, other.and_then(|other| other.layer), is_on)
        {
            let mut changed = Layer::clone(layer);
            (self.work)(&mut changed, &other, time, number)?;
            *layer = Arc::new(changed);
        }
        ports.output(0).push(shot);
        Ok(Work::Some)
    }
}

// -------------------------------------------------------------------- blend --

/// The names in the expressions of `blend`. `X` and `Y` are those of the plane.
const BLEND_NAMES: [&str; 12] =
    ["X", "Y", "W", "H", "SW", "SH", "T", "N", "A", "B", "TOP", "BOTTOM"];

/// What is done to each plane.
struct Blend {
    blenders: Vec<Blender>,
    expressions: Vec<Option<(Expression, f64)>>,
}

impl Blend {
    fn new(options: &Options) -> Result<Self, String> {
        let modes = BlendMode::NAMES;
        let mut blend = Blend { blenders: Vec::new(), expressions: Vec::new() };
        let all_mode = options.choice("all_mode", BlendMode::Normal, &modes)?;
        let all_opacity = options.number("all_opacity", 1.0, 0.0, 1.0)?;
        for plane in 0..3 {
            let own = |what: &str| {
                let own = format!("c{plane}_{what}");
                // What is said for all counts more.
                let all = format!("all_{what}");
                if options.get(&all).is_some() || options.get(&own).is_none() { all } else { own }
            };
            let mode = match own("mode").as_str() {
                "all_mode" => all_mode,
                own => options.choice(own, BlendMode::Normal, &modes)?,
            };
            let opacity = match own("opacity").as_str() {
                "all_opacity" => all_opacity,
                own => options.number(own, 1.0, 0.0, 1.0)?,
            };
            let name = own("expr");
            let expression = options.get(&name).map(|_| options.expression(&name, "A", &BLEND_NAMES));
            blend.blenders.push(Blender::new(mode, opacity));
            blend.expressions.push(expression.transpose()?.map(|own| (own, opacity)));
        }
        Ok(blend)
    }

    fn run(&self, top: &mut Picture, bottom: &Picture, time: f64, number: u64) -> Result<(), Error> {
        let still = Blender::new(BlendMode::Normal, 1.0);
        let plain = self.blenders.iter().zip(&self.expressions);
        let plain: Vec<&Blender> =
            plain.map(|(own, slow)| if slow.is_some() { &still } else { own }).collect();
        blend(top, bottom, &plain)?;
        let size = (top.width, top.height);
        for (plane, slow) in self.expressions.iter().enumerate().take(top.planes.len()) {
            let Some((expression, opacity)) = slow else {
                continue;
            };
            let (width, height) = top.format.plane_size(plane, size.0, size.1);
            let stride = top.strides[plane];
            let (wide, high) = (width as f64, height as f64);
            let (sw, sh) = (wide / f64::from(size.0), high / f64::from(size.1));
            let others = bottom.planes[plane].chunks(bottom.strides[plane]);
            let rows = top.planes[plane].chunks_mut(stride).zip(others).take(height).enumerate();
            for (y, (row, others)) in rows {
                for (x, (own, other)) in row.iter_mut().zip(others).enumerate().take(width) {
                    let (a, b) = (f64::from(*own), f64::from(*other));
                    let made = expression.of(&[
                        x as f64, y as f64, wide, high, sw, sh, time, number as f64, a, b, a, b,
                    ]);
                    // As in ffmpeg, what does not fit starts again from 0.
                    *own = (a + (made - a) * opacity) as i64 as u8;
                }
            }
        }
        Ok(())
    }
}

fn blend_two(options: &Options) -> Result<Several, String> {
    Blend::new(options)?;
    let inputs = vec![(Kind::Video, Want::Planes); 2];
    let options = options.clone();
    Ok(Several::new(inputs, vec![Kind::Video], move |given, _| {
        let blend = Blend::new(&options)?;
        let work = move |top: &mut Layer, bottom: &Layer, time, number| {
            blend.run(&mut top.picture, &bottom.picture, time, number + 1)
        };
        Two::joined("blend", &options, given, Box::new(work))
    }))
}

/// `tblend`: each picture with the one before it.
struct WithLast {
    blend: Blend,
    last: Option<Shot>,
    count: u64,
}

fn tblend(options: &Options) -> Result<More, String> {
    Blend::new(options)?;
    let options = options.clone();
    Ok(More::of_times(Want::Planes, move |link, _| {
        let stage = WithLast { blend: Blend::new(&options)?, last: None, count: 0 };
        Ok((Box::new(stage), link))
    }))
}

impl Stage for WithLast {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        // The first one has none before it, and is left out.
        let Some(last) = self.last.replace(shot.clone()) else {
            return Ok(());
        };
        self.count += 1;
        let mut made = shot;
        let time = made.seconds();
        if let (Some(layer), Some(last)) = (&mut made.layer, last.layer) {
            let mut changed = Layer::clone(layer);
            self.blend.run(&mut changed.picture, &last.picture, time, self.count)?;
            *layer = Arc::new(changed);
        }
        out.push_back(made);
        Ok(())
    }
}

// ------------------------------------------------------------- transparency --

fn alpha_merge(options: &Options) -> Result<Several, String> {
    let inputs = vec![(Kind::Video, Want::Any), (Kind::Video, Want::Yuv)];
    let options = options.clone();
    Ok(Several::new(inputs, vec![Kind::Video], move |given, _| {
        // White is 235 in most films, and has to cover everything.
        let range = pictures("alphamerge", given)?[1].kind.range;
        let levels: [u8; 256] = std::array::from_fn(|luma| match range {
            Range::Limited => ((luma as f64 - 16.0) * 255.0 / 219.0).round() as u8,
            Range::Full => luma as u8,
        });
        let work = move |main: &mut Layer, other: &Layer, _, _| {
            let mask = &other.picture;
            let mut alpha = Picture::new(PixelFormat::Gray, mask.width, mask.height)?;
            for (alpha, luma) in alpha.planes[0].iter_mut().zip(&mask.planes[0]) {
                *alpha = levels[usize::from(*luma)];
            }
            main.alpha = Some(alpha);
            Ok(())
        };
        let (worker, mut made) = Two::joined("alphamerge", &options, given, Box::new(work))?;
        if let (AnyLink::Pictures(link), _) = &mut made[0] {
            link.has_alpha = true;
        }
        Ok((worker, made))
    }))
}

/// The transparency as grey pictures.
fn alpha_extract(_: &Options) -> Result<More, String> {
    Ok(More::new(Want::Any, |link, _| {
        let levels: [u8; 256] = std::array::from_fn(|alpha| match link.kind.range {
            Range::Limited => (16.0 + alpha as f64 * 219.0 / 255.0).round() as u8,
            Range::Full => alpha as u8,
        });
        let work = move |layer: &mut Layer, _| {
            let (width, height) = (layer.picture.width, layer.picture.height);
            let mut made = Picture::new(PixelFormat::Yuv420p, width, height)?;
            match &layer.alpha {
                Some(alpha) => {
                    for (luma, alpha) in made.planes[0].iter_mut().zip(&alpha.planes[0]) {
                        *luma = levels[usize::from(*alpha)];
                    }
                }
                None => made.planes[0].fill(levels[255]),
            }
            made.planes[1..].iter_mut().for_each(|plane| plane.fill(128));
            *layer = Layer::new(made, None);
            Ok(())
        };
        let link = Link { samples: Samples::Yuv, has_alpha: false, ..link };
        Ok((super::more::alone(true, work), link))
    }))
}

// ------------------------------------------------------------- maskedmerge --

struct Masked {
    feeds: [Feed; 3],
    planes: u32,
}

fn masked(options: &Options) -> Result<Several, String> {
    let planes = options.number("planes", 15.0, 0.0, 15.0)? as u32;
    if options.get("enable").is_some() {
        return Err(options.wrong("enable", "is not done for this filter"));
    }
    Ok(Several::new(vec![(Kind::Video, Want::Planes); 3], vec![Kind::Video], move |given, _| {
        pictures("maskedmerge", given)?;
        let worker = Masked { feeds: Default::default(), planes };
        Ok((Box::new(worker), vec![(given[0].0, given.iter().any(|(_, is_endless)| *is_endless))]))
    }))
}

impl Worker for Masked {
    /// Every new picture of any input makes one, as soon as all have one. An
    /// input that is over keeps its last one.
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        if ports.output(0).is_closed {
            (0..3).for_each(|number| ports.input(number).close());
            return Ok(Work::Done);
        }
        for (number, feed) in self.feeds.iter_mut().enumerate() {
            if !feed.look(ports.input(number)) {
                return Ok(Work::Needs(number));
            }
        }
        let is_empty = |feed: &Feed| feed.now.is_none() && feed.next.is_none();
        let time = self.feeds.iter().filter_map(Feed::time).min();
        let Some(time) = time.filter(|_| !self.feeds.iter().any(is_empty)) else {
            (0..3).for_each(|number| ports.input(number).close());
            ports.output(0).end = self.feeds.iter().filter_map(|feed| feed.end).max();
            return Ok(Work::Done);
        };
        for feed in &mut self.feeds {
            if feed.time().is_some_and(|next| next <= time.saturating_add(SAME)) {
                feed.now = feed.next.take();
            }
        }
        let [Some(shot), Some(_), Some(_)] = self.feeds.each_ref().map(|feed| &feed.now) else {
            return Ok(Work::Some);
        };
        let mut shot = Shot { time, ..shot.clone() };
        let layer = |feed: &Feed| feed.now.as_ref().and_then(|shot| shot.layer.clone());
        let others = (layer(&self.feeds[1]), layer(&self.feeds[2]));
        if let (Some(own), (Some(other), Some(mask))) = (&mut shot.layer, others) {
            let mut changed = Layer::clone(own);
            let mut made = changed.picture.clone();
            masked_merge(&mut made, &other.picture, &mask.picture)?;
            for (plane, samples) in made.planes.into_iter().enumerate() {
                if self.planes >> plane & 1 == 1 {
                    changed.picture.planes[plane] = samples;
                }
            }
            *own = Arc::new(changed);
        }
        ports.output(0).push(shot);
        Ok(Work::Some)
    }
}

// -------------------------------------------------------------------- xfade --

/// The first input up to `offset`, then both for `duration`, then the second
/// one.
struct CrossFade {
    kind: Transition,
    duration: i64,
    offset: i64,
    /// When the first input starts, once that is known.
    start: Option<i64>,
    /// How much later the pictures of the second input are seen.
    late: Option<i64>,
    /// Whether nothing more is taken from the first input.
    is_over: bool,
    feeds: [Feed; 2],
}

fn cross_fade(options: &Options) -> Result<Several, String> {
    if options.get("transition") == Some("custom") || options.get("expr").is_some() {
        return Err(options.wrong("transition", "`custom` with an own expression is not done here"));
    }
    let kind = options.choice("transition", Transition::Fade, &Transition::NAMES)?;
    let time = |name, usual: f64| {
        let seconds = options.seconds(name)?.unwrap_or(usual);
        Ok::<_, String>((seconds * 1e9).round() as i64)
    };
    let duration = time("duration", 1.0)?;
    if !(0..=60_000_000_000).contains(&duration) {
        return Err(options.wrong("duration", "it goes from 0 to 60 seconds"));
    }
    let offset = time("offset", 0.0)?;
    let inputs = vec![(Kind::Video, Want::Planes); 2];
    Ok(Several::new(inputs, vec![Kind::Video], move |given, _| {
        let links = pictures("xfade", given)?;
        let is_other = match (links[0].rate, links[1].rate) {
            (Some(a), Some(b)) => u64::from(a.0) * u64::from(b.1) != u64::from(b.0) * u64::from(a.1),
            _ => false,
        };
        if is_other {
            return Err("the inputs of `xfade` have to come at the same rate; `fps` changes one".into());
        }
        // ffmpeg counts in the unit of the film, which is often a whole picture.
        let ticks = |time: i64| {
            let tick = links[0].tick * 1e9;
            if tick > 0.0 { ((time as f64 / tick + 1e-6).round() * tick).round() as i64 } else { time }
        };
        let worker = CrossFade {
            kind,
            duration: ticks(duration),
            offset: ticks(offset),
            start: None,
            late: None,
            is_over: false,
            feeds: Default::default(),
        };
        Ok((Box::new(worker), vec![(given[0].0, given[1].1)]))
    })
    .in_rgb())
}

impl Worker for CrossFade {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        if ports.output(0).is_closed {
            (0..2).for_each(|number| ports.input(number).close());
            return Ok(Work::Done);
        }
        if !self.is_over {
            if !self.feeds[0].look(ports.input(0)) {
                return Ok(Work::Needs(0));
            }
            match self.feeds[0].time() {
                Some(time) => {
                    let offset = *self.start.get_or_insert(time) + self.offset;
                    if time < offset - SAME {
                        let shot = self.feeds[0].next.take();
                        shot.into_iter().for_each(|shot| ports.output(0).push(shot));
                        return Ok(Work::Some);
                    }
                    self.is_over = time >= offset + self.duration - SAME;
                }
                None => {
                    self.is_over = true;
                    let end = self.feeds[0].end.unwrap_or(0);
                    if self.late.is_none() && end < self.start.unwrap_or(0) + self.offset - SAME {
                        caution!(
                            "the first input of `xfade` ends before the offset, and the second one \
                             comes right behind it"
                        );
                    }
                    self.offset = self.offset.min(end - self.start.unwrap_or(0));
                }
            }
            if self.is_over {
                ports.input(0).close();
            }
        }
        if !self.feeds[1].look(ports.input(1)) {
            return Ok(Work::Needs(1));
        }
        let Some(mut shot) = self.feeds[1].next.take() else {
            ports.input(0).close();
            let late = self.late.unwrap_or(0);
            ports.output(0).end = self.feeds[1].end.map(|end| end + late);
            return Ok(Work::Done);
        };
        let offset = self.start.unwrap_or(0) + self.offset;
        shot.time += *self.late.get_or_insert(offset - shot.time);
        if self.is_over {
            ports.output(0).push(shot);
            return Ok(Work::Some);
        }
        let Some(mut first) = self.feeds[0].next.take() else {
            return Ok(Work::Some);
        };
        if let (Some(from), Some(to)) = (&first.layer, &shot.layer) {
            let gone = (first.time - offset) as f32 / self.duration.max(1) as f32;
            let left = (1.0 - gone).clamp(0.0, 1.0);
            let made = transition(self.kind, &from.picture, &to.picture, left)?;
            first.layer = Some(Arc::new(Layer::new(made, None)));
        }
        ports.output(0).push(first);
        Ok(Work::Some)
    }
}

// --------------------------------------------------------------- acrossfade --

/// The end of one sound over the start of another, or both next to each other.
struct SoundFade {
    /// Samples of each channel that the change takes.
    length: usize,
    channels: usize,
    overlaps: bool,
    curves: [Curve; 2],
    /// The last ones of the first input.
    kept: VecDeque<f32>,
    /// Whether the first input is over.
    /// What came of the second one, until it is clear how long the change is.
    waiting: Vec<f32>,
    is_late: bool,
    /// The number of the next sample to go out, and of the second input.
    out: i64,
    taken: usize,
}

fn cross_fade_sound(options: &Options) -> Result<Several, String> {
    let samples = options.number("nb_samples", 44_100.0, 1.0, 1e8)? as usize;
    let seconds = options.seconds("duration")?.filter(|seconds| *seconds > 0.0);
    let overlaps = options.flag("overlap", true)?;
    let curves = [fade_curve(options, "curve1")?, fade_curve(options, "curve2")?];
    Ok(Several::new(vec![(Kind::Audio, Want::Any); 2], vec![Kind::Audio], move |given, _| {
        let AnyLink::Sound(link) = given[0].0 else {
            return Err("`acrossfade` is for sound".into());
        };
        let length = seconds.map_or(samples, |own| (own * f64::from(link.rate)).round() as usize);
        let worker = SoundFade {
            length: length.max(1),
            channels: link.channels(),
            overlaps,
            curves,
            kept: VecDeque::new(),
            waiting: Vec::new(),
            is_late: false,
            out: 0,
            taken: 0,
        };
        Ok((Box::new(worker), vec![(given[0].0, given[0].1 || given[1].1)]))
    }))
}

impl SoundFade {
    fn send(&mut self, samples: Vec<f32>, ports: &mut Ports) {
        let start = self.out;
        self.out += (samples.len() / self.channels) as i64;
        ports.output(0).push(Sound { samples, start, tags: None });
    }

    /// How loud each of the two is at a sample of the change.
    fn gains(&self, at: usize) -> [f64; 2] {
        let length = self.length as f64;
        let [first, second] = self.curves;
        [first((self.length - 1 - at) as f64 / length), second(at as f64 / length)]
    }
}

impl Worker for SoundFade {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        if ports.output(0).is_closed {
            (0..2).for_each(|number| ports.input(number).close());
            return Ok(Work::Done);
        }
        let channels = self.channels;
        if !self.is_late {
            let Some(sound) = ports.input(0).pop::<Sound>() else {
                if ports.input(0).end.is_none() {
                    return Ok(Work::Needs(0));
                }
                self.is_late = true;
                self.length = self.length.min(self.kept.len() / channels).max(1);
                if !self.overlaps {
                    let kept: Vec<f32> = std::mem::take(&mut self.kept).into();
                    let faded = kept.chunks(channels).enumerate().flat_map(|(at, all)| {
                        let gain = self.gains(at.min(self.length - 1))[0];
                        all.iter().map(move |own| (f64::from(*own) * gain) as f32)
                    });
                    let faded = faded.collect();
                    self.send(faded, ports);
                }
                return Ok(Work::Some);
            };
            self.kept.extend(sound.samples);
            let more = self.kept.len().saturating_sub(self.length * channels);
            if more > 0 {
                let ready = self.kept.drain(..more).collect();
                self.send(ready, ports);
            }
            return Ok(Work::Some);
        }
        let next = ports.input(1).pop::<Sound>();
        let is_last = next.is_none();
        if is_last && ports.input(1).end.is_none() {
            return Ok(Work::Needs(1));
        }
        self.waiting.extend(next.into_iter().flat_map(|sound| sound.samples));
        if self.taken == 0 {
            let count = self.waiting.len() / channels;
            if count < self.length && !is_last {
                return Ok(Work::Some);
            }
            // The change takes no longer than the second one is.
            self.length = self.length.min(count).max(1);
            let early = self.kept.len().saturating_sub(self.length * channels);
            if early > 0 {
                let early = self.kept.drain(..early).collect();
                self.send(early, ports);
            }
        }
        let mut samples = std::mem::take(&mut self.waiting);
        if samples.is_empty() {
            let left: Vec<f32> = std::mem::take(&mut self.kept).into();
            if !left.is_empty() {
                self.send(left, ports);
            }
            ports.output(0).end = Some(self.out);
            return Ok(Work::Done);
        }
        for all in samples.chunks_mut(channels) {
            if self.taken >= self.length {
                break;
            }
            let [first, second] = self.gains(self.taken);
            for own in all {
                let before = if self.overlaps { self.kept.pop_front().unwrap_or(0.0) } else { 0.0 };
                *own = (f64::from(before) * first + f64::from(*own) * second) as f32;
            }
            self.taken += 1;
        }
        self.send(samples, ports);
        Ok(Work::Some)
    }
}
