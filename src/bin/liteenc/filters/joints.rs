//! Filters with several inputs or several outputs: `overlay`, `hstack`,
//! `concat`, `amix`, `split` and the like.
//!
//! They work on whatever comes in at the same time. Which pictures go together
//! is a matter of times alone, so nothing is drawn while only those are wanted.

use std::collections::VecDeque;
use std::sync::Arc;

use lite_encoder::audio::ChannelLayout;
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::filter::{Kernel, Picture, PixelFormat, Range, ScaleJob, Scaler};
use lite_encoder::Error;

use super::flow::{Edge, Ports, Work, Worker};
use super::more::{self, Several, Want};
use super::stage::{Layer, Link, Samples, Shot, Sound, SoundLink, Spot, Stage, SECOND};
use super::{Names, Options, Shape};
use crate::expression::Expression;
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::Failure;

/// Times that are no further apart are the same: files round them, each in its
/// own way.
pub const SAME: i64 = SECOND / 1000;

/// Samples that are mixed at a time.
const BLOCK: usize = 1024;

/// The most inputs or outputs of a filter.
const MOST: f64 = 1024.0;

/// A width and a height.
type Size = (u32, u32);

/// A link, and whether it goes on for ever.
pub type Outlook = (AnyLink, bool);

const INPUTS: Names = &["inputs", "n"];

const FILTERS: &[(&str, &[Names])] = &[
    ("split", &[&["outputs"]]),
    ("asplit", &[&["outputs"]]),
    (
        "overlay",
        &[
            &["x"],
            &["y"],
            &["eof_action"],
            &["eval"],
            &["shortest"],
            &["format"],
            &["repeatlast"],
            &["enable"],
        ],
    ),
    ("hstack", &[INPUTS, &["shortest"]]),
    ("vstack", &[INPUTS, &["shortest"]]),
    ("xstack", &[INPUTS, &["layout"], &["grid"], &["shortest"], &["fill"]]),
    ("concat", &[&["n"], &["v"], &["a"], &["unsafe"]]),
    (
        "amix",
        &[INPUTS, &["duration"], &["dropout_transition"], &["weights"], &["normalize"]],
    ),
    ("amerge", &[INPUTS]),
];

const OVERLAY_NAMES: [&str; 14] = [
    "main_w", "W", "main_h", "H", "overlay_w", "w", "overlay_h", "h", "x", "y", "hsub", "vsub", "n",
    "t",
];

/// What pictures do when those on top of them are over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Over {
    /// The last one stays.
    Repeat,
    /// They go on alone.
    Pass,
    End,
}

/// How long something goes on that has several inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Until {
    Longest,
    Shortest,
    First,
}

/// Where the pictures of an `xstack` are.
#[derive(Debug, Clone, PartialEq)]
pub enum Places {
    Row,
    Column,
    /// So many next to each other, and so many rows.
    Grid(usize, usize),
    /// For each input the sums of its two sides: numbers, and widths or heights
    /// of others.
    Sums(Vec<[Vec<Term>; 2]>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Term {
    Number(u32),
    Width(usize),
    Height(usize),
}

/// One of these filters, as it was asked for.
#[derive(Debug, Clone, PartialEq)]
pub enum Joint {
    Split(Kind, usize),
    Overlay {
        x: Box<Expression>,
        y: Box<Expression>,
        enable: Option<Box<Expression>>,
        /// Whether it stays where the first one is.
        is_still: bool,
        over: Over,
    },
    Stack {
        inputs: usize,
        places: Places,
        is_shortest: bool,
    },
    Concat {
        parts: usize,
        pictures: usize,
        sounds: usize,
    },
    Mix {
        weights: Vec<f64>,
        until: Until,
        /// How long the others take to become louder when one is over, in
        /// seconds. Without it they are as loud as they come.
        fades: Option<f64>,
    },
    Merge(usize),
    /// Those of [`more`].
    More(Several),
}

/// Whether there is a filter of this name here.
pub fn is_known(name: &str) -> bool {
    names().any(|known| known == name)
}

pub fn names() -> impl Iterator<Item = &'static str> {
    FILTERS.iter().map(|(name, _)| *name).chain(more::all_joints().map(|entry| entry.name))
}

/// What becomes of pictures when those that go with them are over.
pub fn over(options: &Options) -> Result<Over, String> {
    let list = [("repeat", Over::Repeat), ("pass", Over::Pass), ("endall", Over::End)];
    let mut over = options.choice("eof_action", Over::Repeat, &list)?;
    if !options.flag("repeatlast", true)? {
        over = Over::Pass;
    }
    if options.flag("shortest", false)? {
        over = Over::End;
    }
    Ok(over)
}

impl Joint {
    /// `name` is one of [`names`].
    pub fn new(name: &str, options: Option<&str>) -> Result<Self, String> {
        if let Some(entry) = more::find_joint(name) {
            let text = format!("{name}={}", options.unwrap_or_default());
            let options = Options::new(name, entry.options, options)?;
            return Ok(Joint::More((entry.new)(&options)?.named(text)));
        }
        let known = FILTERS.iter().find(|(known, _)| *known == name).map_or(&[][..], |(_, k)| *k);
        let options = &Options::new(name, known, options)?;
        let count = |name: &str, usual: f64, least: f64| {
            options.number(name, usual, least, MOST).map(|count| count as usize)
        };
        Ok(match name {
            "split" => Joint::Split(Kind::Video, count("outputs", 2.0, 1.0)?),
            "asplit" => Joint::Split(Kind::Audio, count("outputs", 2.0, 1.0)?),
            "overlay" => {
                let side = |name| options.expression(name, "0", &OVERLAY_NAMES).map(Box::new);
                let enable = options.get("enable").map(|_| side("enable")).transpose()?;
                Joint::Overlay {
                    x: side("x")?,
                    y: side("y")?,
                    enable,
                    is_still: options.choice("eval", false, &[("frame", false), ("init", true)])?,
                    over: self::over(options)?,
                }
            }
            "hstack" | "vstack" | "xstack" => {
                let mut inputs = count("inputs", 2.0, 2.0)?;
                let places = match (name, options.get("grid"), options.get("layout")) {
                    ("hstack", ..) => Places::Row,
                    ("vstack", ..) => Places::Column,
                    (_, Some(grid), _) => {
                        let sides = grid.split_once('x').and_then(|(columns, rows)| {
                            Some((columns.parse().ok()?, rows.parse().ok()?))
                        });
                        let is_fine = |(columns, rows): &(usize, usize)| {
                            columns.checked_mul(*rows).is_some_and(|all| (2..=1024).contains(&all))
                        };
                        let sides = sides.filter(is_fine);
                        let (columns, rows) = sides.ok_or_else(|| {
                            options.wrong("grid", &format!("`{grid}` is not a grid like 2x2"))
                        })?;
                        inputs = columns * rows;
                        Places::Grid(columns, rows)
                    }
                    (_, None, Some(layout)) => Places::Sums(
                        places(layout, inputs).map_err(|e| options.wrong("layout", &e))?,
                    ),
                    (_, None, None) if inputs == 2 => Places::Row,
                    _ => return Err("`xstack` needs a layout, or a grid like 2x2".into()),
                };
                Joint::Stack {
                    inputs,
                    places,
                    is_shortest: options.flag("shortest", false)?,
                }
            }
            "concat" => {
                let joint = Joint::Concat {
                    parts: count("n", 2.0, 1.0)?,
                    pictures: count("v", 1.0, 0.0)?,
                    sounds: count("a", 0.0, 0.0)?,
                };
                if joint.outputs().is_empty() {
                    return Err("`concat` with v=0 and a=0 has nothing to do".into());
                }
                joint
            }
            "amix" => {
                let inputs = count("inputs", 2.0, 1.0)?;
                let untils = [
                    ("longest", Until::Longest),
                    ("shortest", Until::Shortest),
                    ("first", Until::First),
                ];
                let mut weights = Vec::new();
                for text in options.get("weights").unwrap_or("1").split_whitespace() {
                    let weight: Option<f64> = text.parse().ok().filter(|w: &f64| w.is_finite());
                    weights.push(weight.ok_or_else(|| {
                        options.wrong("weights", &format!("`{text}` is not a number"))
                    })?);
                }
                // The last one is for all others too.
                weights.resize(inputs, weights.last().copied().unwrap_or(1.0));
                let fades = options.number("dropout_transition", 2.0, 0.0, 1e6)?;
                Joint::Mix {
                    weights,
                    until: options.choice("duration", Until::Longest, &untils)?,
                    fades: options.flag("normalize", true)?.then_some(fades),
                }
            }
            _ => Joint::Merge(count("inputs", 2.0, 1.0)?),
        })
    }

    /// What has to come in, in this order.
    pub fn inputs(&self) -> Vec<Kind> {
        match self {
            Joint::Split(kind, _) => vec![*kind],
            Joint::Overlay { .. } => vec![Kind::Video; 2],
            Joint::Stack { inputs, .. } => vec![Kind::Video; *inputs],
            Joint::Concat { parts, .. } => self.outputs().repeat(*parts),
            Joint::Mix { weights, .. } => vec![Kind::Audio; weights.len()],
            Joint::Merge(inputs) => vec![Kind::Audio; *inputs],
            Joint::More(joint) => joint.inputs.iter().map(|(kind, _)| *kind).collect(),
        }
    }

    /// The samples that an input has to have.
    pub fn wants(&self, input: usize) -> Want {
        match self {
            Joint::Split(..) => Want::Any,
            Joint::More(joint) => joint.inputs.get(input).map_or(Want::Any, |(_, want)| *want),
            _ => Want::Yuv,
        }
    }

    pub fn outputs(&self) -> Vec<Kind> {
        match self {
            Joint::Split(kind, outputs) => vec![*kind; *outputs],
            Joint::Overlay { .. } | Joint::Stack { .. } => vec![Kind::Video],
            Joint::Concat { pictures, sounds, .. } => {
                [vec![Kind::Video; *pictures], vec![Kind::Audio; *sounds]].concat()
            }
            Joint::Mix { .. } | Joint::Merge(_) => vec![Kind::Audio],
            Joint::More(joint) => joint.outputs.clone(),
        }
    }

    /// What each input has to be turned into first, so that they go together.
    /// Sizes stay as they are.
    pub fn alike(&self, given: &[AnyLink]) -> Vec<AnyLink> {
        let streams = self.outputs().len().max(1);
        let like = |number: usize| match self {
            Joint::Concat { .. } => given[number % streams],
            Joint::More(joint) => {
                let kind = joint.inputs[number].0;
                let first = joint.inputs.iter().position(|(other, _)| *other == kind);
                given[first.unwrap_or(number)]
            }
            _ => given[0],
        };
        let samples = given.iter().map(|link| match link {
            AnyLink::Pictures(link) => link.samples,
            AnyLink::Sound(_) => Samples::Yuv,
        });
        let samples: Vec<Samples> = samples.collect();
        let alike = given.iter().enumerate().map(|(number, link)| match (*link, like(number)) {
            (AnyLink::Pictures(link), AnyLink::Pictures(like)) => {
                let (colour, kind) = (like.colour, like.kind);
                let samples = match self {
                    Joint::More(joint) => joint.samples(number, &samples),
                    _ => self.wants(number).of(link.samples),
                };
                AnyLink::Pictures(Link { colour, kind, samples, ..link })
            }
            (AnyLink::Sound(link), AnyLink::Sound(like)) => AnyLink::Sound(match self {
                Joint::Merge(_) => SoundLink { rate: like.rate, ..link },
                Joint::More(joint) if joint.has_own_layouts => SoundLink { rate: like.rate, ..link },
                _ => like,
            }),
            _ => *link,
        });
        alike.collect()
    }

    /// What does the work, and what comes out of it, each with whether it goes
    /// on for ever. `given` is as [`Self::alike`] wants it.
    pub fn worker(
        &self,
        given: &[Outlook],
        spot: &Spot,
    ) -> Result<(Box<dyn Worker>, Vec<Outlook>), String> {
        let shapes: Vec<Shape> = given
            .iter()
            .filter_map(|(link, _)| match link {
                AnyLink::Pictures(link) => Some(link.shape),
                AnyLink::Sound(_) => None,
            })
            .collect();
        let sounds: Vec<SoundLink> = given
            .iter()
            .filter_map(|(link, _)| match link {
                AnyLink::Sound(link) => Some(*link),
                AnyLink::Pictures(_) => None,
            })
            .collect();
        let (first, _) = given[0];
        let all = given.iter().all(|(_, is_endless)| *is_endless);
        let any = given.iter().any(|(_, is_endless)| *is_endless);
        Ok(match self {
            Joint::More(joint) => joint.worker(given, spot)?,
            Joint::Split(_, outputs) => (Box::new(Split), vec![given[0]; *outputs]),
            Joint::Overlay { x, y, enable, is_still, over } => {
                let size = |shape: &Shape| [f64::from(shape.size.0), f64::from(shape.size.1)];
                let ([main_w, main_h], [w, h]) = (size(&shapes[0]), size(&shapes[1]));
                let values = [
                    main_w, main_w, main_h, main_h, w, w, h, h, f64::NAN, f64::NAN, 2.0, 2.0, 0.0, 0.0,
                ];
                let is_endless = Pair::is_endless(*over, given);
                let worker = Overlay {
                    pair: Pair::new(*over),
                    place: [x.clone(), y.clone()],
                    enable: enable.clone(),
                    still: None,
                    is_still: *is_still,
                    values,
                };
                (Box::new(worker), vec![(first, is_endless)])
            }
            Joint::Stack { places, is_shortest, .. } => {
                let AnyLink::Pictures(link) = first else {
                    return Err("this is for pictures".into());
                };
                let sizes: Vec<(u32, u32)> = shapes.iter().map(|shape| shape.size).collect();
                let (corners, size) = places.corners(&sizes)?;
                let worker = Stack {
                    feeds: sizes.iter().map(|_| Feed::default()).collect(),
                    corners,
                    size,
                    range: link.kind.range,
                    is_shortest: *is_shortest,
                };
                let link = Link { shape: Shape { size, ..link.shape }, ..link };
                let is_endless = if *is_shortest { all } else { any };
                (Box::new(worker), vec![(AnyLink::Pictures(link), is_endless)])
            }
            Joint::Concat { parts, .. } => {
                let streams = given.len() / parts;
                let mut links: Vec<AnyLink> = given[..streams].iter().map(|(link, _)| *link).collect();
                for (number, (link, _)) in given.iter().enumerate() {
                    let (AnyLink::Pictures(link), AnyLink::Pictures(first)) =
                        (link, &mut links[number % streams])
                    else {
                        continue;
                    };
                    let (one, other) = (first.shape.size, link.shape.size);
                    if one != other {
                        return Err(format!(
                            "all parts need pictures of the same size, and these have {}x{} and \
                             {}x{}; put a scale filter in front",
                            one.0, one.1, other.0, other.1
                        ));
                    }
                    first.rate = first.rate.filter(|rate| Some(*rate) == link.rate);
                }
                let lanes = links.iter().map(|link| Lane::new(*link)).collect();
                let worker = Concat { parts: *parts, part: 0, offset: 0, lanes };
                (Box::new(worker), links.into_iter().map(|link| (link, any)).collect())
            }
            Joint::Mix { weights, until, fades } => {
                let link = sounds[0];
                let total: f64 = weights.iter().map(|weight| weight.abs()).sum();
                let worker = Mix {
                    lanes: Lanes::new(&sounds),
                    weights: weights.clone(),
                    until: *until,
                    norm: total,
                    slope: 0.0,
                    active: weights.len(),
                    fades: fades.map(|seconds| (seconds * f64::from(link.rate)).max(1.0)),
                };
                let is_endless = match until {
                    Until::Longest => any,
                    Until::Shortest => all,
                    Until::First => given[0].1,
                };
                (Box::new(worker), vec![(first, is_endless)])
            }
            Joint::Merge(_) => {
                let channels: usize = sounds.iter().map(SoundLink::channels).sum();
                let layout = u16::try_from(channels).ok().and_then(ChannelLayout::for_channels);
                let layout =
                    layout.ok_or_else(|| format!("no speakers are known for {channels} channels"))?;
                let link = SoundLink { layout, ..sounds[0] };
                let merge = Merge { lanes: Lanes::new(&sounds), places: None };
                (Box::new(merge), vec![(AnyLink::Sound(link), all)])
            }
        })
    }
}

/// `0_0|w0_0|0_h0`: where each picture is, going by the sizes of others.
fn places(text: &str, inputs: usize) -> Result<Vec<[Vec<Term>; 2]>, String> {
    let wrong = || format!("`{text}` is not like 0_0|w0_0|0_h0|w0_h0, with a place for each input");
    let term = |text: &str| {
        let number = |text: &str| text.parse::<usize>().ok().filter(|number| *number < inputs);
        match (text.strip_prefix('w'), text.strip_prefix('h')) {
            (Some(input), _) => number(input).map(Term::Width),
            (_, Some(input)) => number(input).map(Term::Height),
            _ => text.parse().ok().filter(|number| *number < 1 << 16).map(Term::Number),
        }
    };
    let sum = |text: &str| text.split('+').map(|text| term(text.trim())).collect::<Option<Vec<_>>>();
    let place = |text: &str| {
        let (x, y) = text.split_once('_')?;
        Some([sum(x)?, sum(y)?])
    };
    let places: Vec<_> = text.split('|').map(place).collect::<Option<_>>().ok_or_else(wrong)?;
    if places.len() == inputs { Ok(places) } else { Err(wrong()) }
}

impl Places {
    /// Where each picture goes, and the size of all together.
    fn corners(&self, sizes: &[Size]) -> Result<(Vec<(i64, i64)>, Size), String> {
        let mut corners = Vec::with_capacity(sizes.len());
        let (mut x, mut y) = (0u32, 0u32);
        for (number, &(width, height)) in sizes.iter().enumerate() {
            let is_equal = match self {
                Places::Row => height == sizes[0].1,
                Places::Column => width == sizes[0].0,
                Places::Grid(..) => (width, height) == sizes[0],
                Places::Sums(_) => true,
            };
            if !is_equal {
                let what = match self {
                    Places::Row => "height",
                    Places::Column => "width",
                    _ => "size",
                };
                return Err(format!(
                    "all pictures need the same {what}, and these are {}x{} and {width}x{height}; \
                     put a scale filter in front",
                    sizes[0].0, sizes[0].1
                ));
            }
            corners.push(match self {
                Places::Row => {
                    x = x.saturating_add(width);
                    (x - width, 0)
                }
                Places::Column => {
                    y = y.saturating_add(height);
                    (0, y - height)
                }
                Places::Grid(columns, _) => {
                    ((number % columns) as u32 * width, (number / columns) as u32 * height)
                }
                Places::Sums(sums) => {
                    let side = |terms: &[Term]| {
                        terms.iter().fold(0u32, |sum, term| {
                            sum.saturating_add(match *term {
                                Term::Number(number) => number,
                                Term::Width(input) => sizes[input].0,
                                Term::Height(input) => sizes[input].1,
                            })
                        })
                    };
                    (side(&sums[number][0]), side(&sums[number][1]))
                }
            });
        }
        let (mut width, mut height) = (0, 0);
        for ((x, y), (w, h)) in corners.iter().zip(sizes) {
            width = width.max(x.saturating_add(*w));
            height = height.max(y.saturating_add(*h));
        }
        if width > super::MAX_SIDE || height > super::MAX_SIDE {
            return Err(format!("the pictures together are too large: {width}x{height}"));
        }
        let corners = corners.into_iter().map(|(x, y)| (i64::from(x), i64::from(y))).collect();
        Ok((corners, (width, height)))
    }
}

struct Split;

impl Worker for Split {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let outputs = ports.outputs();
        if (0..outputs).all(|number| ports.output(number).is_closed) {
            ports.input(0).close();
            return Ok(Work::Done);
        }
        if let Some(shot) = ports.input(0).pop::<Shot>() {
            (0..outputs).for_each(|number| ports.output(number).push(shot.clone()));
            return Ok(Work::Some);
        }
        if let Some(sound) = ports.input(0).pop::<Sound>() {
            (0..outputs).for_each(|number| ports.output(number).push(sound.clone()));
            return Ok(Work::Some);
        }
        let Some(end) = ports.input(0).end else {
            return Ok(Work::Needs(0));
        };
        (0..outputs).for_each(|number| ports.output(number).end = Some(end));
        Ok(Work::Done)
    }
}

/// The pictures of one input, as far as they are known.
#[derive(Default)]
pub struct Feed {
    pub now: Option<Shot>,
    pub next: Option<Shot>,
    /// Until when the last one is seen, once there is no other.
    pub end: Option<i64>,
}

impl Feed {
    /// Whether the next picture is known, or that there is none.
    pub fn look(&mut self, edge: &mut Edge) -> bool {
        if self.next.is_none() && self.end.is_none() {
            self.next = edge.pop();
            if self.next.is_none() {
                self.end = edge.end;
            }
        }
        self.next.is_some() || self.end.is_some()
    }

    /// When the next picture comes.
    pub fn time(&self) -> Option<i64> {
        self.next.as_ref().map(|shot| shot.time)
    }

    /// Whether nothing is seen any more at a time.
    fn is_over(&self, time: i64) -> bool {
        self.next.is_none() && self.end.is_some_and(|end| end <= time)
    }
}

/// The pictures of a first input, each with the one of a second input that is
/// seen at the same time.
pub struct Pair {
    feeds: [Feed; 2],
    over: Over,
    /// Once the first input is over: the time of the next picture that comes
    /// from the second for the last one of the first, and whether there was one.
    late: Option<i64>,
    has_gone_on: bool,
}

/// What came of a call to [`Pair::next`].
pub enum Paired {
    /// The work is not done, or it is all done.
    Not(Work),
    Both(Shot, Option<Shot>),
}

impl Pair {
    pub fn new(over: Over) -> Self {
        Pair { feeds: Default::default(), over, late: None, has_gone_on: false }
    }

    /// Whether what comes out goes on for ever, by whether the inputs do.
    pub fn is_endless(over: Over, given: &[Outlook]) -> bool {
        let mut each = given.iter().map(|(_, is_endless)| *is_endless);
        if over == Over::End { each.all(|is| is) } else { each.any(|is| is) }
    }

    pub fn next(&mut self, ports: &mut Ports) -> Paired {
        if ports.output(0).is_closed {
            (0..2).for_each(|number| ports.input(number).close());
            return Paired::Not(Work::Done);
        }
        if !self.feeds[0].look(ports.input(0)) {
            return Paired::Not(Work::Needs(0));
        }
        let below = self.feeds[0].time().or(self.late);
        if below.is_none() && !self.feeds[1].look(ports.input(1)) {
            return Paired::Not(Work::Needs(1));
        }
        // When the first input is over, its last picture stays as long as
        // there are others in the second.
        let next = below.or(self.feeds[1].time().filter(|_| self.over == Over::Repeat));
        self.late = next.filter(|_| self.feeds[0].next.is_none());
        let Some(time) = next.filter(|_| below.is_some() || self.feeds[0].now.is_some()) else {
            let ends = self.feeds.iter().filter_map(|feed| feed.end);
            ports.output(0).end = if self.has_gone_on { ends.max() } else { self.feeds[0].end };
            ports.input(1).close();
            return Paired::Not(Work::Done);
        };
        loop {
            if !self.feeds[1].look(ports.input(1)) {
                return Paired::Not(Work::Needs(1));
            }
            if self.feeds[1].time().is_none_or(|next| next > time.saturating_add(SAME)) {
                break;
            }
            self.feeds[1].now = self.feeds[1].next.take();
        }
        if self.feeds[1].is_over(time) {
            match self.over {
                Over::Repeat => {}
                Over::Pass => self.feeds[1].now = None,
                Over::End => {
                    ports.input(0).close();
                    ports.output(0).end = Some(time);
                    return Paired::Not(Work::Done);
                }
            }
        }
        self.has_gone_on = self.late.take().is_some();
        let Feed { now, next, .. } = &mut self.feeds[0];
        let shot = next.take().or(now.take()).map(|shot| Shot { time, ..shot });
        now.clone_from(&shot);
        match shot {
            Some(shot) => Paired::Both(shot, self.feeds[1].now.clone()),
            None => Paired::Not(Work::Some),
        }
    }
}

struct Overlay {
    /// The pictures below, and those on top.
    pair: Pair,
    place: [Box<Expression>; 2],
    enable: Option<Box<Expression>>,
    /// Where the first one was, if all others are to be there too.
    still: Option<(i64, i64)>,
    is_still: bool,
    /// Those of [`OVERLAY_NAMES`].
    values: [f64; 14],
}

impl Overlay {
    /// Where the picture on top is for the next one below, if it is seen.
    fn corner(&mut self, seconds: f64) -> Option<(i64, i64)> {
        self.values[13] = seconds;
        // Either side can go by the other one.
        for number in [0, 1, 0] {
            self.values[8 + number] = self.place[number].of(&self.values);
        }
        let is_shown = self.enable.as_ref().is_none_or(|enable| enable.of(&self.values) != 0.0);
        self.values[12] += 1.0;
        // Only every second sample has a colour.
        let side = |value: f64| value.is_finite().then_some(value as i64 & !1);
        let mut corner = side(self.values[8]).zip(side(self.values[9]));
        if self.is_still {
            corner = Some(*self.still.get_or_insert(corner?));
        }
        corner.filter(|_| is_shown)
    }
}

impl Worker for Overlay {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let (mut shot, top) = match self.pair.next(ports) {
            Paired::Not(work) => return Ok(work),
            Paired::Both(shot, top) => (shot, top),
        };
        let corner = self.corner(shot.seconds());
        if let (Some(corner), Some(top)) = (corner, top.and_then(|top| top.layer)) {
            shot.layer = shot.layer.take().map(|below| {
                let mut layer = Arc::unwrap_or_clone(below);
                layer.cover(&top, corner);
                Arc::new(layer)
            });
        }
        ports.output(0).push(shot);
        Ok(Work::Some)
    }
}

impl Layer {
    /// Put another picture on top, with its upper left corner at an even place.
    fn cover(&mut self, top: &Layer, (x, y): (i64, i64)) {
        let (width, height) = (self.picture.width as i64, self.picture.height as i64);
        let (top_width, top_height) = (top.picture.width as i64, top.picture.height as i64);
        if x >= width || y >= height || x + top_width <= 0 || y + top_height <= 0 {
            return;
        }
        // Chroma goes by the opacity of all samples it stands for.
        for plane in [1, 2, 0] {
            let shift = i64::from(plane > 0);
            let half = |side: i64| (side + shift) >> shift;
            let (left, upper) = (x >> shift, y >> shift);
            let columns = left.max(0)..half(width).min(left + half(top_width));
            let rows = upper.max(0)..half(height).min(upper + half(top_height));
            if columns.is_empty() {
                continue;
            }
            let length = (columns.end - columns.start) as usize;
            for row in rows {
                let from = (row - upper) as usize * top.picture.strides[plane]
                    + (columns.start - left) as usize;
                let to = row as usize * self.picture.strides[plane] + columns.start as usize;
                let source = &top.picture.planes[plane][from..from + length];
                let covers = |layer: &Layer, column: usize, row: i64| match &layer.alpha {
                    None => 255,
                    Some(alpha) => alpha.opacity(column, row as usize, shift as usize),
                };
                let target = &mut self.picture.planes[plane][to..to + length];
                match (&top.alpha, &self.alpha) {
                    (None, _) => target.copy_from_slice(source),
                    (Some(_), None) => {
                        for (n, (target, source)) in target.iter_mut().zip(source).enumerate() {
                            let column = (columns.start - left) as usize + n;
                            let part = covers(top, column, row - upper);
                            let sum = u32::from(*source) * part + u32::from(*target) * (255 - part);
                            *target = ((sum + 127) / 255) as u8;
                        }
                    }
                    (Some(_), Some(below)) => {
                        for (n, (target, source)) in target.iter_mut().zip(source).enumerate() {
                            let column = (columns.start - left) as usize + n;
                            let part = covers(top, column, row - upper);
                            let own = below.opacity(columns.start as usize + n, row as usize, shift as usize);
                            // How much of what is seen here is from the top.
                            let all = part * 255 + own * (255 - part);
                            let sum = u32::from(*source) * part * 255
                                + u32::from(*target) * own * (255 - part);
                            *target = (sum + all / 2).checked_div(all).map_or(*target, |s| s as u8);
                        }
                    }
                }
            }
        }
        let Some(below) = &mut self.alpha else {
            return;
        };
        for row in y.max(0)..height.min(y + top_height) {
            for column in x.max(0)..width.min(x + top_width) {
                let place = row as usize * below.strides[0] + column as usize;
                let part = match &top.alpha {
                    None => 255,
                    Some(alpha) => alpha.opacity((column - x) as usize, (row - y) as usize, 0),
                };
                let own = &mut below.planes[0][place];
                *own = ((part * 255 + u32::from(*own) * (255 - part) + 127) / 255) as u8;
            }
        }
    }
}

trait Opacity {
    fn opacity(&self, column: usize, row: usize, shift: usize) -> u32;
}

impl Opacity for Picture {
    /// Of a sample, or with a `shift` of 1 of the four that a chroma sample
    /// stands for.
    fn opacity(&self, column: usize, row: usize, shift: usize) -> u32 {
        let (stride, plane) = (self.strides[0], &self.planes[0]);
        if shift == 0 {
            return u32::from(plane[row * stride + column]);
        }
        let (right, below) = (self.width as usize - 1, self.height as usize - 1);
        let mut sum = 2;
        for row in [2 * row, (2 * row + 1).min(below)] {
            for column in [2 * column, (2 * column + 1).min(right)] {
                sum += u32::from(plane[row * stride + column]);
            }
        }
        sum / 4
    }
}

struct Stack {
    feeds: Vec<Feed>,
    corners: Vec<(i64, i64)>,
    size: (u32, u32),
    range: Range,
    is_shortest: bool,
}

impl Stack {
    fn draw(&self) -> Result<Option<Arc<Layer>>, Error> {
        let layers: Option<Vec<&Arc<Layer>>> =
            self.feeds.iter().map(|feed| feed.now.as_ref()?.layer.as_ref()).collect();
        let Some(layers) = layers else {
            return Ok(None);
        };
        let mut picture = Picture::new(PixelFormat::Yuv420p, self.size.0, self.size.1)?;
        let black = if self.range == Range::Full { 0 } else { 16 };
        picture.planes[0].fill(black);
        picture.planes[1..].iter_mut().for_each(|plane| plane.fill(128));
        let mut whole = Layer::new(picture, None);
        for (layer, corner) in layers.into_iter().zip(&self.corners) {
            whole.cover(layer, (corner.0 & !1, corner.1 & !1));
        }
        Ok(Some(Arc::new(whole)))
    }
}

impl Worker for Stack {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        loop {
            let is_closed = ports.output(0).is_closed;
            for (number, feed) in self.feeds.iter_mut().enumerate() {
                if is_closed {
                    ports.input(number).close();
                } else if !feed.look(ports.input(number)) {
                    return Ok(Work::Needs(number));
                }
            }
            if is_closed {
                return Ok(Work::Done);
            }
            let next = self.feeds.iter().filter_map(Feed::time).min();
            let is_over = |feed: &Feed| next.is_some_and(|time| feed.is_over(time));
            if next.is_none() || self.is_shortest && self.feeds.iter().any(is_over) {
                let ends = self.feeds.iter().filter_map(|feed| feed.end);
                let end = if self.is_shortest { ends.min() } else { ends.max() };
                ports.output(0).end = end;
                (0..self.feeds.len()).for_each(|number| ports.input(number).close());
                return Ok(Work::Done);
            }
            let time = next.unwrap_or(0);
            for feed in &mut self.feeds {
                if feed.time().is_some_and(|next| next <= time.saturating_add(SAME)) {
                    feed.now = feed.next.take();
                }
            }
            // One that never had a picture is black.
            let is_waiting = |feed: &Feed| feed.now.is_none() && feed.next.is_some();
            if self.feeds.iter().any(is_waiting) {
                continue;
            }
            let is_key = self.feeds.iter().all(|feed| feed.now.as_ref().is_none_or(|shot| shot.is_key));
            ports.output(0).push(Shot { time, layer: self.draw()?, is_key, tags: None });
            return Ok(Work::Some);
        }
    }
}

/// One of the outputs of [`Concat`].
struct Lane {
    link: AnyLink,
    /// How far the part has come, and where its end is, by its own time.
    reached: i64,
    end: Option<i64>,
    /// The number of the next sample in the output.
    sample: i64,
}

impl Lane {
    fn new(link: AnyLink) -> Self {
        Lane { link, reached: i64::MIN, end: None, sample: 0 }
    }
}

struct Concat {
    parts: usize,
    /// The one that is going on, and when it started.
    part: usize,
    offset: i64,
    lanes: Vec<Lane>,
}

impl Worker for Concat {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let streams = self.lanes.len();
        loop {
            if (0..streams).all(|number| ports.output(number).is_closed) {
                (0..streams * self.parts).for_each(|number| ports.input(number).close());
                return Ok(Work::Done);
            }
            if self.part == self.parts {
                for (number, lane) in self.lanes.iter().enumerate() {
                    ports.output(number).end = Some(match lane.link {
                        AnyLink::Pictures(_) => self.offset,
                        AnyLink::Sound(_) => lane.sample,
                    });
                }
                return Ok(Work::Done);
            }
            // They go on side by side.
            let behind = (0..streams).filter(|&number| self.lanes[number].end.is_none());
            let Some(number) = behind.min_by_key(|&number| self.lanes[number].reached) else {
                self.finish_part(ports);
                continue;
            };
            let input = ports.input(self.part * streams + number);
            let lane = &mut self.lanes[number];
            match lane.link {
                AnyLink::Pictures(_) => {
                    if let Some(mut shot) = input.pop::<Shot>() {
                        lane.reached = shot.time;
                        shot.time = shot.time.saturating_add(self.offset);
                        ports.output(number).push(shot);
                        return Ok(Work::Some);
                    }
                    lane.end = input.end;
                }
                AnyLink::Sound(link) => {
                    if let Some(mut sound) = input.pop::<Sound>() {
                        lane.reached = link.time(sound.start);
                        sound.start = (sound.start + link.samples(self.offset)).max(lane.sample);
                        lane.sample = sound.start + (sound.samples.len() / link.channels()) as i64;
                        ports.output(number).push(sound);
                        return Ok(Work::Some);
                    }
                    lane.end = input.end.map(|end| link.time(end));
                }
            }
            if lane.end.is_none() {
                return Ok(Work::Needs(self.part * streams + number));
            }
        }
    }
}

impl Concat {
    /// A part is as long as the longest of its streams.
    fn finish_part(&mut self, ports: &mut Ports) {
        let length = self.lanes.iter().filter_map(|lane| lane.end).max().unwrap_or(0).max(0);
        self.offset = self.offset.saturating_add(length);
        self.part += 1;
        for (number, lane) in self.lanes.iter_mut().enumerate() {
            (lane.end, lane.reached) = (None, i64::MIN);
            let AnyLink::Sound(link) = lane.link else {
                continue;
            };
            let end = link.samples(self.offset);
            while lane.sample < end && !ports.output(number).is_closed {
                let count = (end - lane.sample).min(i64::from(link.rate));
                let samples = vec![0.0; count as usize * link.channels()];
                ports.output(number).push(Sound { samples, start: lane.sample, tags: None });
                lane.sample += count;
            }
        }
    }
}

/// The samples that wait at each input of a filter, all from the same time on.
pub struct Lanes {
    waiting: Vec<VecDeque<f32>>,
    channels: Vec<usize>,
    has_ended: Vec<bool>,
    /// The number of the next sample.
    at: i64,
}

impl Lanes {
    pub fn new(links: &[SoundLink]) -> Self {
        Lanes {
            waiting: links.iter().map(|_| VecDeque::new()).collect(),
            channels: links.iter().map(SoundLink::channels).collect(),
            has_ended: vec![false; links.len()],
            at: 0,
        }
    }

    /// How many samples an input has for each channel.
    fn count(&self, input: usize) -> usize {
        self.waiting[input].len() / self.channels[input]
    }

    fn is_over(&self, input: usize) -> bool {
        self.has_ended[input] && self.waiting[input].is_empty()
    }

    /// Get as much as makes a block of every input that goes on, or say which
    /// one has to give more.
    fn fill(&mut self, ports: &mut Ports) -> Option<usize> {
        for input in 0..self.waiting.len() {
            while !self.has_ended[input] && self.count(input) < BLOCK {
                let Some(sound) = ports.input(input).pop::<Sound>() else {
                    if ports.input(input).end.is_none() {
                        return Some(input);
                    }
                    self.has_ended[input] = true;
                    break;
                };
                // Gaps are silent, and nothing is heard twice.
                let place = self.at + self.count(input) as i64;
                let channels = self.channels[input];
                let gap = usize::try_from(sound.start - place).unwrap_or(0) * channels;
                let early = usize::try_from(place - sound.start).unwrap_or(0) * channels;
                let waiting = &mut self.waiting[input];
                waiting.resize(waiting.len() + gap, 0.0);
                waiting.extend(sound.samples.iter().skip(early));
            }
        }
        None
    }

    /// How many samples all have that are not over.
    fn ready(&self) -> usize {
        let going_on = (0..self.waiting.len()).filter(|&input| !self.is_over(input));
        going_on.map(|input| self.count(input)).min().unwrap_or(0).min(BLOCK)
    }

    fn close(&self, ports: &mut Ports) {
        (0..self.waiting.len()).for_each(|input| ports.input(input).close());
    }
}

struct Mix {
    lanes: Lanes,
    weights: Vec<f64>,
    until: Until,
    /// What the sum is divided by, and how much less that becomes with every
    /// sample until it is the weight of those that go on.
    norm: f64,
    slope: f64,
    /// How many went on in the last block.
    active: usize,
    /// How many samples it takes until the others are louder.
    fades: Option<f64>,
}

impl Worker for Mix {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let lanes = &mut self.lanes;
        if ports.output(0).is_closed {
            lanes.close(ports);
            return Ok(Work::Done);
        }
        if let Some(input) = lanes.fill(ports) {
            return Ok(Work::Needs(input));
        }
        let inputs = self.weights.len();
        let active: Vec<usize> = (0..inputs).filter(|&input| !lanes.is_over(input)).collect();
        let is_done = match self.until {
            Until::Longest => active.is_empty(),
            Until::Shortest => active.len() < inputs,
            Until::First => active.first() != Some(&0),
        };
        if is_done {
            ports.output(0).end = Some(lanes.at);
            lanes.close(ports);
            return Ok(Work::Done);
        }
        let target: f64 = active.iter().map(|&input| self.weights[input].abs()).sum();
        if active.len() != self.active {
            self.active = active.len();
            self.slope = self.fades.map_or(0.0, |samples| (self.norm - target).max(0.0) / samples);
        }
        let count = lanes.ready();
        let channels = lanes.channels[0];
        let mut samples = vec![0.0f32; count * channels];
        for &input in &active {
            let weight = self.weights[input] as f32;
            let taken = lanes.waiting[input].drain(..count * channels);
            samples.iter_mut().zip(taken).for_each(|(sum, sample)| *sum += weight * sample);
        }
        if self.fades.is_some() {
            for frame in samples.chunks_exact_mut(channels) {
                self.norm = (self.norm - self.slope).max(target);
                let gain = if self.norm > 0.0 { (1.0 / self.norm) as f32 } else { 0.0 };
                frame.iter_mut().for_each(|sample| *sample *= gain);
            }
        }
        ports.output(0).push(Sound { samples, start: lanes.at, tags: None });
        lanes.at += count as i64;
        Ok(Work::Some)
    }
}

/// The channels of all inputs next to each other.
/// Puts the channels of all inputs side by side.
pub struct Merge {
    pub lanes: Lanes,
    /// Which of them go out, if not all do.
    pub places: Option<Vec<usize>>,
}

impl Worker for Merge {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let lanes = &mut self.lanes;
        if ports.output(0).is_closed {
            lanes.close(ports);
            return Ok(Work::Done);
        }
        if let Some(input) = lanes.fill(ports) {
            return Ok(Work::Needs(input));
        }
        if (0..lanes.waiting.len()).any(|input| lanes.is_over(input)) {
            ports.output(0).end = Some(lanes.at);
            lanes.close(ports);
            return Ok(Work::Done);
        }
        let count = lanes.ready();
        let mut samples = Vec::with_capacity(count * lanes.channels.iter().sum::<usize>());
        for _ in 0..count {
            for (waiting, &channels) in lanes.waiting.iter_mut().zip(&lanes.channels) {
                samples.extend(waiting.drain(..channels));
            }
        }
        if let Some(places) = &self.places {
            let whole = samples.chunks_exact(lanes.channels.iter().sum());
            samples = whole.flat_map(|frame| places.iter().map(|&place| frame[place])).collect();
        }
        ports.output(0).push(Sound { samples, start: lanes.at, tags: None });
        lanes.at += count as i64;
        Ok(Work::Some)
    }
}

/// Gives the samples of pictures another meaning, for the same colours.
pub struct Rekind {
    from: YuvKind,
    to: YuvKind,
    scalers: Option<(Size, Box<[Scaler; 2]>)>,
    /// Pictures are often the same one again.
    last: Option<(Arc<Layer>, Arc<Layer>)>,
}

impl Rekind {
    pub fn new(from: YuvKind, to: YuvKind) -> Self {
        Rekind { from, to, scalers: None, last: None }
    }

    fn turn(&mut self, picture: &Picture) -> Result<Picture, Error> {
        let size = (picture.width, picture.height);
        let scalers = match self.scalers.take().filter(|(before, _)| *before == size) {
            Some((_, scalers)) => scalers,
            None => {
                let job = |out_format, kind: YuvKind, in_range, out_range| ScaleJob {
                    out_width: size.0,
                    out_height: size.1,
                    out_format,
                    kernel: Kernel::Bilinear,
                    matrix: kind.matrix,
                    in_range,
                    out_range,
                };
                let there = job(PixelFormat::Rgb24, self.from, self.from.range, Range::Full);
                let back = job(PixelFormat::Yuv420p, self.to, Range::Full, self.to.range);
                Box::new([
                    Scaler::new(size.0, size.1, PixelFormat::Yuv420p, &there)?,
                    Scaler::new(size.0, size.1, PixelFormat::Rgb24, &back)?,
                ])
            }
        };
        let rgb = scalers[0].run(picture)?;
        let turned = scalers[1].run(&rgb)?;
        self.scalers = Some((size, scalers));
        Ok(turned)
    }
}

impl Stage for Rekind {
    fn push(&mut self, mut shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        if let Some(layer) = shot.layer.take() {
            let known = self.last.as_ref().filter(|(before, _)| Arc::ptr_eq(before, &layer));
            let turned = match known {
                Some((_, turned)) => turned.clone(),
                None => {
                    let picture = self.turn(&layer.picture)?;
                    Arc::new(Layer::new(picture, layer.alpha.clone()))
                }
            };
            self.last = Some((layer, turned.clone()));
            shot.layer = Some(turned);
        }
        out.push_back(shot);
        Ok(())
    }
}
