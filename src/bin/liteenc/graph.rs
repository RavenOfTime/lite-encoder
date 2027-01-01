//! Filters that a plain row of pictures is not enough for: those that change
//! times, that need several inputs or have several outputs.
//!
//! A [`Graph`] reads the inputs on its own and gives raw pictures and samples,
//! as if they came from another file. [`GraphDemuxer`] puts them next to the
//! streams of the inputs, and everything behind it, such as `-ss`, `-shortest`
//! and the encoders, goes on as if there was no graph.
//!
//! An output is read several times: first for its times, then for its pictures.
//! While only the times are wanted, no picture is decoded or made, unless the
//! times depend on what is in them.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use bytes::Bytes;

use lite_encoder::audio::format::SampleFormat;
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::demux::images::ImageFormat;
use lite_encoder::demux::{Audible, Demuxer, PacketInfo, SkippedTrack};
use lite_encoder::filter::{pack, to_yuv, PixelFormat, Titles};
use lite_encoder::media::{
    Codec, Display, Metadata, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::{Part, TranscodeArgs};
use crate::audio::SourceFormat;
use crate::complex::{Complex, Origin, Piece};
use crate::cut::{CutDemuxer, Limits, Use, Wanted, Window};
use crate::filters::crew::Hands;
use crate::filters::flow::{Flow, Node, Worker};
use crate::filters::inlet::{sound_packet, Inlet, PictureInlet, SoundInlet, TitleInlet};
use crate::filters::joints::Joint;
use crate::filters::more::{self, Want};
use crate::filters::sounds::{converter, SoundFilter};
use crate::filters::stage::{Layer, Line, Link, Samples, Shot, Sound, SoundLink, Spot, SECOND};
use crate::filters::Filter;
use crate::frame_rate::Times;
use crate::inputs::Inputs;
use crate::maps::Kind;
use crate::run::{output_container, Failure};
use crate::sources::Made as MadeUp;
use crate::video::{is_yuv, Pictures, Stated};

/// The numbers of the tracks that graphs make start behind these, by the option
/// that asked for them. No file has as many tracks.
const MADE: [(u32, &str); 3] =
    [(3 << 24, "-af"), (2 << 24, "-vf"), (1 << 24, "-filter_complex")];

/// How many bytes of silence stand for sound of which only the length counts.
const QUIET: usize = 1 << 16;

/// The option that a track comes from, if it is not from an input.
pub fn maker(track: TrackId) -> Option<&'static str> {
    MADE.iter().find(|(first, _)| track.0 >= *first).map(|(_, flag)| *flag)
}

/// What is known about what is on an edge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnyLink {
    Pictures(Link),
    Sound(SoundLink),
}

/// A stream of an input that goes into a graph.
struct Source {
    file: usize,
    /// As its own demuxer has it.
    track: Track,
    window: Rc<Window>,
    link: AnyLink,
    /// Goes on top of its times.
    shift: i64,
    /// What is before this is not wanted, by its own times.
    from: Duration,
}

/// One filter, with the numbers of its edges.
struct Element {
    what: What,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    name: String,
    /// Which one it is among those that were asked for.
    number: usize,
}

enum What {
    Source(Box<Source>),
    Filter(Box<Filter>),
    Sound(Box<SoundFilter>),
    Joint(Box<Joint>),
    /// Pictures or sound from nowhere.
    MadeUp(Box<MadeUp>, AnyLink),
    /// Subtitles that are pictures, and what goes on top of their times.
    Titles(Rc<Titles>, i64),
}

/// What comes out of a graph.
pub struct Outlet {
    edge: usize,
    pub track: Track,
    /// The stream of the inputs whose place it takes, counted among all.
    pub origin: Option<usize>,
    /// Its name in a `-filter_complex`.
    pub label: Option<String>,
    /// Whether it goes on for ever.
    is_endless: bool,
}

/// How much of the outputs is of use.
#[derive(Debug, Clone, Copy, Default)]
struct Bound {
    /// Nothing from this time on.
    until: Option<i64>,
    /// From the first time on, this many pictures.
    pictures: Option<(i64, u64)>,
    /// Nothing that is behind the end of all that has one.
    shortest: bool,
}

pub struct Graph {
    parts: Vec<Element>,
    edges: usize,
    pub outlets: Vec<Outlet>,
    bound: Bound,
    /// The time of the packets that is 0 in the graph.
    zero: Duration,
    /// The options for what decodes the inputs: none that change anything.
    plain: TranscodeArgs,
    /// What came out when it was read for the times.
    record: Rc<RefCell<Option<Rc<Vec<Noted>>>>>,
    /// A demuxer cannot say with which code to exit.
    failure: Rc<RefCell<Option<Failure>>>,
    /// Whether the output can have pictures in RGB as they are.
    keeps_rgb: bool,
    /// Whether it has no others.
    is_rgb: bool,
    /// Whether filters have said what they found: they do so once.
    has_spoken: Cell<bool>,
}

/// A packet without its bytes.
#[derive(Debug, Clone, Copy)]
struct Noted {
    track: TrackId,
    pts: Duration,
    is_key: bool,
    size: usize,
}

impl Graph {
    fn new(args: &TranscodeArgs, zero: Duration) -> Self {
        let output = args.output_part.range();
        let rate = args.output_frame_rate;
        let count = args.pictures.count;
        let mut until = (output.end < Duration::MAX).then(|| nanos(output.end));
        if let (Some(count), Some((pictures, seconds))) = (count, rate) {
            // It takes a little more than that to know what the last one is.
            let steps = i128::from(count) + i128::from(pictures) / i128::from(seconds) + 2;
            let time = steps * i128::from(seconds) * i128::from(SECOND) / i128::from(pictures);
            let time = i64::try_from(time).unwrap_or(i64::MAX);
            let end = nanos(output.start).saturating_add(time);
            until = Some(until.map_or(end, |until| until.min(end)));
        }
        Graph {
            parts: Vec::new(),
            edges: 0,
            outlets: Vec::new(),
            bound: Bound {
                until,
                pictures: count.filter(|_| rate.is_none()).map(|n| (nanos(output.start), n)),
                shortest: args.shortest,
            },
            zero,
            plain: TranscodeArgs {
                filters: Vec::new(),
                complex: None,
                sound_filters: None,
                sample_rate: None,
                channels: None,
                sample_size: None,
                output_frame_rate: None,
                has_even_pictures: None,
                output_part: Part::default(),
                pictures: Default::default(),
                ..args.clone()
            },
            record: Rc::default(),
            failure: Rc::default(),
            keeps_rgb: keeps_rgb(args),
            is_rgb: is_for_pictures(args)
                && ImageFormat::from_path(&args.output) != Some(ImageFormat::Jpeg),
            has_spoken: Cell::new(false),
        }
    }

    /// The filters of `-vf` for the first video track among `tracks`, and those of
    /// `-af` for all sound. Their outputs take the place of these tracks.
    pub fn of_tracks(
        inputs: &Inputs,
        all: &[Track],
        tracks: &mut [Track],
        args: &TranscodeArgs,
    ) -> Result<Self, Failure> {
        let zero = inputs.joined().map(|joined| joined.start).unwrap_or_default();
        let mut graph = Graph::new(args, zero);
        let mut has_pictures = false;
        let mut chains = Vec::new();
        let sounds = args.sound_filters.as_ref().map_or(&[][..], |filters| &filters.ordered);
        for track in tracks.iter_mut() {
            let filters = match track.kind {
                TrackKind::Audio { .. } if !sounds.is_empty() => {
                    let filters = sounds.iter().cloned();
                    filters.map(|filter| What::Sound(Box::new(filter))).collect()
                }
                TrackKind::Video { .. } if !has_pictures && !args.filters.is_empty() => {
                    has_pictures = true;
                    let filters = args.filters.iter().cloned();
                    filters.map(|filter| What::Filter(Box::new(filter))).collect::<Vec<_>>()
                }
                _ => continue,
            };
            let place = all.iter().position(|t| t.id == track.id).expect("it is one of them");
            let mut edge = graph.source(inputs, place)?;
            for (number, filter) in filters.into_iter().enumerate() {
                let flag = if track.codec.is_video() { "-vf" } else { "-af" };
                edge = graph.part(filter, vec![edge], 1, flag, number)[0];
            }
            chains.push((edge, place, track));
        }
        let links = graph.whole_links(inputs, chains.iter_mut().map(|(edge, ..)| edge))?;
        for (number, (edge, place, track)) in chains.into_iter().enumerate() {
            let first = MADE[usize::from(track.codec.is_video())].0;
            let (link, is_endless) = links[edge];
            let id = TrackId(first + number as u32);
            graph.outlets.push(Outlet {
                edge,
                track: graph.made(id, link),
                origin: Some(place),
                label: None,
                is_endless,
            });
            *track = graph.outlets[number].track.clone();
        }
        Ok(graph)
    }

    /// The filters of a `-filter_complex`. `all` are the streams of the inputs
    /// that can be read.
    pub fn of_complex(
        inputs: &Inputs,
        all: &[Track],
        complex: &Complex,
        args: &TranscodeArgs,
    ) -> Result<Self, Failure> {
        let zero = inputs.joined().map(|joined| joined.start).unwrap_or_default();
        let mut graph = Graph::new(args, zero);
        // The streams that have been given out, by their numbers among all. An input
        // without a name takes the first other one, and as in ffmpeg those that are
        // named further on still count as free.
        let mut used = Vec::new();
        let mut made: Vec<Vec<usize>> = Vec::with_capacity(complex.steps.len());
        for step in &complex.steps {
            let mut edges = Vec::with_capacity(step.inputs.len());
            for origin in &step.inputs {
                let place = match origin {
                    &Origin::Step(step, output) => {
                        edges.push(made[step][output]);
                        continue;
                    }
                    Origin::Stream(map) => {
                        let (file, number) = map.first(&inputs.kinds(), &|file, n| inputs.stream_info(file, n))?;
                        if let Some(edge) = graph.titles(inputs, file, number)? {
                            edges.push(edge);
                            continue;
                        }
                        Some(inputs.number(file, number))
                    }
                    Origin::Unused(kind) => {
                        let is_it = |place: &usize| {
                            all[*place].codec.is_video() == (*kind == Kind::Video)
                                && !used.contains(place)
                        };
                        (0..all.len()).find(is_it)
                    }
                };
                used.extend(place);
                let place = place.filter(|place| *place < all.len()).ok_or_else(|| {
                    Failure::usage(format!(
                        "`-filter_complex`: `{}` has an input for which there is no stream that \
                         can be read",
                        step.name
                    ))
                })?;
                edges.push(graph.source(inputs, place)?);
            }
            let number = step.number;
            made.push(match &step.piece {
                Piece::Pictures(filter) => {
                    graph.part(What::Filter(filter.clone()), edges, 1, &step.name, number)
                }
                Piece::Joint(joint) => {
                    let outputs = joint.outputs().len();
                    graph.part(What::Joint(joint.clone()), edges, outputs, &step.name, number)
                }
                Piece::Sound(filters) => {
                    for filter in filters {
                        let filter = What::Sound(Box::new(filter.clone()));
                        edges = graph.part(filter, edges, 1, &step.name, number);
                    }
                    edges
                }
                Piece::Made(made) => {
                    let demuxer = made.demuxer();
                    let open = || Ok(made.demuxer());
                    let link = graph.first_link(&open, &demuxer.tracks()[0], &Window::default())?;
                    graph.part(What::MadeUp(made.clone(), link), edges, 1, &step.name, number)
                }
            });
        }
        let mut edges: Vec<usize> =
            complex.exits.iter().map(|exit| made[exit.step][exit.output]).collect();
        let links = graph.whole_links(inputs, edges.iter_mut())?;
        for ((number, exit), edge) in complex.exits.iter().enumerate().zip(edges) {
            let (link, is_endless) = links[edge];
            graph.outlets.push(Outlet {
                edge,
                track: graph.made(TrackId(MADE[2].0 + number as u32), link),
                origin: None,
                label: exit.label.clone(),
                is_endless,
            });
        }
        Ok(graph)
    }

    /// What is on all edges. Where an output holds RGB, or can hold transparent
    /// pictures, its edge is moved behind a filter that makes RGB of them. The
    /// filters before it know that, and one that scales does both in one step,
    /// with all the colours there are.
    fn whole_links<'a>(
        &mut self,
        inputs: &Inputs,
        outputs: impl Iterator<Item = &'a mut usize>,
    ) -> Result<Vec<(AnyLink, bool)>, Failure> {
        let links = self.links(inputs)?;
        let parts = self.parts.len();
        // Films stay in YUV as long as they can.
        let has_film = self.parts.iter().any(|part| match &part.what {
            What::Source(source) => {
                matches!(source.link, AnyLink::Pictures(_)) && !PictureInlet::has_rgb(&source.track)
            }
            _ => false,
        });
        for edge in outputs {
            let AnyLink::Pictures(link) = links[*edge].0 else {
                continue;
            };
            let wants_rgb = self.is_rgb || self.keeps_rgb && (link.has_alpha || !has_film);
            if wants_rgb && link.samples == Samples::Yuv {
                let number = self.parts.len();
                *edge = self.part(What::Filter(Box::new(Filter::Rgb)), vec![*edge], 1, "format", number)[0];
            }
        }
        if self.parts.len() == parts { Ok(links) } else { self.links(inputs) }
    }

    fn part(
        &mut self,
        what: What,
        inputs: Vec<usize>,
        outputs: usize,
        name: &str,
        number: usize,
    ) -> Vec<usize> {
        let outputs: Vec<usize> = (self.edges..self.edges + outputs).collect();
        self.edges += outputs.len();
        let name = name.to_string();
        self.parts.push(Element { what, inputs, outputs: outputs.clone(), name, number });
        outputs
    }

    /// The edge for a stream of subtitles that are pictures. `None` if it is
    /// something else.
    fn titles(&mut self, inputs: &Inputs, file: usize, number: usize) -> Result<Option<usize>, Failure> {
        let place = number.checked_sub(inputs.tracks_of(file));
        let Some(track) = place.and_then(|place| inputs.subtitles(file).get(place)) else {
            return Ok(None);
        };
        let name = inputs.args_of(file).path.display().to_string();
        if !Titles::can_read(&track.format) {
            return Err(Failure::unsupported(format!(
                "`-filter_complex`: stream {file}:{number} has subtitles in the format {}, and those are no pictures \
                 here; the filter `subtitles={name}` draws text",
                track.format.name()
            )));
        }
        let track = inputs.open_alone(file)?.read_subtitles(track.id)?;
        let shift = nanos(inputs.shift(file)).saturating_sub(nanos(self.zero));
        let end = inputs.joined().map_or(Duration::MAX, |joined| joined.parts[file].end);
        let titles = Titles::new(track, end.saturating_sub(inputs.shift(file)))?;
        let titles = What::Titles(Rc::new(titles), shift);
        Ok(Some(self.part(titles, Vec::new(), 1, &name, 0)[0]))
    }

    /// The edge for a stream, counted among those of all inputs.
    fn source(&mut self, inputs: &Inputs, place: usize) -> Result<usize, Failure> {
        let (file, number) = inputs.place_of(place);
        let mut demuxer = inputs.open_alone(file)?;
        let mut track = demuxer.tracks()[number].clone();
        let input = inputs.args_of(file);
        if let (TrackKind::Video { display, .. }, true) = (&mut track.kind, input.stays_turned) {
            display.rotation = Rotation::None;
        }
        let open = || inputs.open_alone(file);
        let link_of = |window: &Window| self.first_link(&open, &track, window);
        let (window, link) = if inputs.is_endless(file) {
            // It starts at 0, and what is before the part is left out later.
            // No reading would find its end.
            let window = Window::default();
            let link = link_of(&window)?;
            (window, link)
        } else {
            let wanted = [Wanted { track: track.clone(), usage: Use::Decode, input: 0 }];
            let (part, container) = (input.part.range(), inputs.container(file));
            let limits = Limits::default();
            let window = Window::find(&mut *demuxer, part, container, &wanted, None, limits)?;
            let link = link_of(&window)?;
            (window, link)
        };
        drop(demuxer);
        let shift = nanos(inputs.shift(file)).saturating_sub(nanos(self.zero));
        let from = if inputs.is_endless(file) { input.part.range().start } else { Duration::ZERO };
        let source = Source { file, track, window: Rc::new(window), link, shift, from };
        let name = input.path.display().to_string();
        Ok(self.part(What::Source(Box::new(source)), Vec::new(), 1, &name, 0)[0])
    }

    /// What a stream is like when it is decoded. `open` reads it from the start.
    fn first_link(
        &self,
        open: &dyn Fn() -> Result<Box<dyn Demuxer>, Failure>,
        track: &Track,
        window: &Window,
    ) -> Result<AnyLink, Failure> {
        if let TrackKind::Audio { .. } = track.kind {
            let format = SourceFormat::of(track, &mut *open()?)?;
            return Ok(AnyLink::Sound(format.link()));
        }
        let pictures = Pictures::new(track, &self.plain, window)?;
        let shape = pictures.shape();
        if shape.size.0 == 0 || shape.size.1 == 0 {
            return Err(Failure::unsupported("the input does not say how large its pictures are"));
        }
        let colour = pictures.colour();
        let rate = match pictures.known_rate() {
            Some(rate) => rate,
            None => first_rate(track, &mut *open()?)?,
        };
        // Files of raw pictures and single ones count pictures.
        let counts = matches!(track.codec, Codec::RawVideo(_)) || track.codec.is_picture();
        let tick = if counts { f64::from(rate.1) / f64::from(rate.0) } else { 1e-6 };
        Ok(AnyLink::Pictures(Link {
            shape,
            colour,
            kind: YuvKind::of_video(colour, shape.size.1),
            samples: Samples::Yuv,
            has_alpha: track.codec.is_picture() && track.codec != Codec::Mjpeg,
            rate: Some(rate),
            unit: 1e-6,
            tick,
            origin: 0,
        }))
    }

    /// For each edge whether pictures of it are used as RGB.
    fn uses_of_rgb(&self) -> Vec<bool> {
        let mut uses = vec![false; self.edges];
        for part in self.parts.iter().rev() {
            for (place, &input) in part.inputs.iter().enumerate() {
                let wants = match &part.what {
                    What::Filter(filter) => filter.wants(),
                    What::Joint(joint) => joint.wants(place),
                    _ => continue,
                };
                uses[input] = match wants {
                    Want::Rgb | Want::RgbLater => true,
                    Want::Yuv => false,
                    // It hands them on.
                    Want::Any | Want::Planes => part.outputs.iter().all(|&output| uses[output]),
                };
            }
        }
        uses
    }

    /// Everything at work from the start, and what is on each edge. With
    /// `is_real` pictures are decoded and made, and with `speaks` filters say
    /// what they find in them.
    fn start(
        &self,
        inputs: &Inputs,
        is_real: bool,
        speaks: bool,
    ) -> Result<(Flow, Vec<(AnyLink, bool)>), Failure> {
        let uses_of_rgb = self.uses_of_rgb();
        let hands = Hands::new(self.plain.threads);
        let mut links: Vec<Option<(AnyLink, bool)>> = vec![None; self.edges];
        let mut nodes = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            let mut edges = part.inputs.clone();
            let given: Vec<(AnyLink, bool)> =
                part.inputs.iter().map(|&edge| links[edge].expect("made before")).collect();
            let wrong = |reason: String| Failure::usage(format!("`{}`: {reason}", part.name));
            let gives_rgb = part.outputs.first().is_some_and(|&output| uses_of_rgb[output]);
            let spot = Spot { number: part.number, speaks, is_real, gives_rgb };
            let (worker, made): (Box<dyn Worker>, Vec<(AnyLink, bool)>) = match &part.what {
                What::Source(source) => {
                    let mut link = source.link;
                    if let (AnyLink::Pictures(link), true) = (&mut link, gives_rgb) {
                        if PictureInlet::has_rgb(&source.track) {
                            link.samples = Samples::Rgb;
                        }
                    }
                    let worker = self.inlet(inputs, source, &link, is_real)?;
                    (worker, vec![(link, inputs.is_endless(source.file))])
                }
                What::Filter(filter) => {
                    let (AnyLink::Pictures(link), is_endless) = given[0] else {
                        return Err(wrong("this is for pictures, and it gets sound".into()));
                    };
                    let (mut stages, link) = filter.stage(link, &spot).map_err(wrong)?;
                    hands.lend(&mut stages);
                    let is_endless = filter.is_endless(is_endless).map_err(wrong)?;
                    let line: Line<Shot> = Line::new(stages);
                    (Box::new(line), vec![(AnyLink::Pictures(link), is_endless)])
                }
                What::Sound(filter) => {
                    let (AnyLink::Sound(link), is_endless) = given[0] else {
                        return Err(wrong("this is for sound, and it gets pictures".into()));
                    };
                    let (stage, link) = filter.stage(link, &spot).map_err(wrong)?;
                    let is_endless = filter.is_endless(is_endless).map_err(wrong)?;
                    let line: Line<Sound> = Line::new(vec![stage]);
                    (Box::new(line), vec![(AnyLink::Sound(link), is_endless)])
                }
                What::MadeUp(made, link) => {
                    let demuxer = made.demuxer();
                    let track = demuxer.tracks()[0].clone();
                    let inlet = Inlet { demuxer, track, shift: 0, from: Duration::ZERO };
                    let worker = self.worker(inlet, link, &Window::default(), is_real)?;
                    (worker, vec![(*link, made.is_endless())])
                }
                What::Titles(titles, shift) => {
                    let link = AnyLink::Pictures(TitleInlet::link(titles));
                    (Box::new(TitleInlet::new(titles.clone(), *shift, is_real)), vec![(link, false)])
                }
                What::Joint(joint) => {
                    let kind = |link: &AnyLink| match link {
                        AnyLink::Pictures(_) => Kind::Video,
                        AnyLink::Sound(_) => Kind::Audio,
                    };
                    if !given.iter().map(|(link, _)| kind(link)).eq(joint.inputs()) {
                        return Err(wrong("it gets pictures for sound, or sound for pictures".into()));
                    }
                    // What differs is changed on the way.
                    let before: Vec<AnyLink> = given.iter().map(|(link, _)| *link).collect();
                    let mut alike = joint.alike(&before);
                    for ((from, to), edge) in before.iter().zip(&mut alike).zip(&mut edges) {
                        let worker: Box<dyn Worker> = match (from, &mut *to) {
                            (AnyLink::Pictures(from), AnyLink::Pictures(to)) => {
                                let mut stages = more::between(from, to);
                                hands.lend(&mut stages);
                                if stages.is_empty() {
                                    continue;
                                }
                                Box::new(Line::<Shot>::new(stages))
                            }
                            (AnyLink::Sound(from), AnyLink::Sound(to)) if from != to => {
                                let stage = converter(*from, *to).map_err(wrong)?;
                                Box::new(Line::<Sound>::new(vec![stage]))
                            }
                            _ => continue,
                        };
                        let (inputs, outputs) = (vec![*edge], vec![links.len()]);
                        *edge = links.len();
                        links.push(Some((*to, false)));
                        nodes.push(Node { worker, inputs, outputs, name: part.name.clone() });
                    }
                    let alike: Vec<(AnyLink, bool)> =
                        alike.into_iter().zip(&given).map(|(link, (_, is))| (link, *is)).collect();
                    joint.worker(&alike, &spot).map_err(wrong)?
                }
            };
            for (&edge, link) in part.outputs.iter().zip(made) {
                links[edge] = Some(link);
            }
            nodes.push(Node {
                worker,
                inputs: edges,
                outputs: part.outputs.clone(),
                name: part.name.clone(),
            });
        }
        let links = links.into_iter().map(|link| link.expect("every edge comes from a part"));
        let links: Vec<_> = links.collect();
        let mut flow = Flow::new(nodes, links.len());
        // With several output files, some of this can be for another one.
        let is_unused = |edge: usize| self.outlets.iter().all(|outlet| outlet.edge != edge);
        for edge in (0..links.len()).filter(|&edge| is_unused(edge)) {
            flow.close_end(edge);
        }
        Ok((flow, links))
    }

    fn links(&self, inputs: &Inputs) -> Result<Vec<(AnyLink, bool)>, Failure> {
        Ok(self.start(inputs, false, false)?.1)
    }

    fn inlet(
        &self,
        inputs: &Inputs,
        source: &Source,
        link: &AnyLink,
        is_real: bool,
    ) -> Result<Box<dyn Worker>, Failure> {
        let Source { file, track, window, shift, from, .. } = source;
        let mut demuxer = inputs.open_alone(*file)?;
        if window.is_cut() {
            demuxer = Box::new(CutDemuxer::new(demuxer, window));
        }
        let inlet = Inlet { demuxer, track: track.clone(), shift: *shift, from: *from };
        self.worker(inlet, link, window, is_real)
    }

    /// What gives the pictures or the sound of a stream.
    fn worker(
        &self,
        inlet: Inlet,
        link: &AnyLink,
        window: &Window,
        is_real: bool,
    ) -> Result<Box<dyn Worker>, Failure> {
        Ok(match link {
            AnyLink::Pictures(link) => {
                let pictures = match is_real {
                    true => Some(Pictures::new(&inlet.track, &self.plain, window)?),
                    false => None,
                };
                Box::new(PictureInlet::new(inlet, pictures, link, window))
            }
            AnyLink::Sound(link) => {
                Box::new(SoundInlet::new(inlet, SourceFormat::from(*link), &self.plain)?)
            }
        })
    }

    /// Refuse outputs that go on for ever when nothing says where to stop.
    /// `has_others` is whether streams of the inputs go into the output as well.
    pub fn check_end(&self, has_others: bool) -> Result<(), Failure> {
        let Bound { until, pictures, shortest } = self.bound;
        let ends = |outlet: &Outlet| {
            !outlet.is_endless || pictures.is_some() && outlet.track.codec.is_video()
        };
        let is_fine = until.is_some()
            || self.outlets.iter().all(ends)
            || (shortest || pictures.is_some()) && self.outlets.iter().any(ends)
            || shortest && has_others;
        if is_fine {
            return Ok(());
        }
        Err(Failure::usage(
            "what the filters make has no end; say how long with -t, or how many pictures with \
             -frames:v, or add another stream and -shortest",
        ))
    }

    /// Reads the streams of `rest`, and next to them what comes out of the graph.
    /// Without `is_real` its pictures have no bytes.
    pub fn demuxer(
        &self,
        inputs: &Inputs,
        rest: Box<dyn Demuxer>,
        is_real: bool,
    ) -> Result<Box<dyn Demuxer>, Failure> {
        let made = match self.record.borrow().as_ref().filter(|_| !is_real) {
            Some(record) => Made::Record(record.clone(), 0),
            None => {
                let speaks = is_real && !self.has_spoken.replace(true);
                let (mut flow, mut links) = self.start(inputs, is_real, speaks)?;
                if !is_real && flow.looks_at_pictures() {
                    (flow, links) = self.start(inputs, true, false)?;
                }
                let lane = |outlet: &Outlet| Lane {
                    edge: outlet.edge,
                    track: outlet.track.id,
                    link: links[outlet.edge].0,
                    is_endless: outlet.is_endless,
                    reached: 0,
                    count: 0,
                    is_over: false,
                };
                let lanes = self.outlets.iter().map(lane).collect();
                let notes = (!is_real).then(Vec::new);
                Made::Flow { flow, lanes, notes, bound: self.bound }
            }
        };
        let mut tracks = rest.tracks().to_vec();
        tracks.extend(self.outlets.iter().map(|outlet| outlet.track.clone()));
        Ok(Box::new(GraphDemuxer {
            rest,
            rest_reached: Some(Duration::ZERO),
            tracks,
            made,
            reached: Some(Duration::ZERO),
            zero: self.zero,
            quiet: Bytes::from_static(&[0; QUIET]),
            record: self.record.clone(),
            failure: self.failure.clone(),
        }))
    }

    /// The track for what comes out of a graph.
    fn made(&self, id: TrackId, link: AnyLink) -> Track {
        match link {
            AnyLink::Pictures(link) => {
                let (width, height) = link.shape.size;
                let display = Display {
                    rotation: Rotation::None,
                    colour: link.colour,
                    pixel_aspect: link.shape.pixels.unwrap_or(PixelAspect::SQUARE),
                };
                let is_rgb = self.keeps_rgb && link.samples != Samples::Yuv;
                let format = if is_rgb { PixelFormat::Rgba } else { PixelFormat::Yuv420p };
                let kind = TrackKind::Video { width, height, display };
                // Each picture has its palette behind it.
                let has_palette = is_rgb && link.samples == Samples::Indexed;
                let extra_data = vec![1; usize::from(has_palette)];
                Track { id, codec: Codec::RawVideo(format), kind, extra_data }
            }
            AnyLink::Sound(link) => Track {
                id,
                codec: Codec::Pcm(SampleFormat::F32),
                kind: TrackKind::Audio {
                    sample_rate: link.rate,
                    channels: link.channels() as u8,
                },
                extra_data: link.layout.mask().to_le_bytes().to_vec(),
            },
        }
    }

    /// Why a demuxer of this graph failed, if one did.
    pub fn failure(&self) -> Option<Failure> {
        self.failure.borrow_mut().take()
    }
}

fn nanos(time: Duration) -> i64 {
    i64::try_from(time.as_nanos()).unwrap_or(i64::MAX)
}

/// Pictures per second, going by the first ones.
fn first_rate(track: &Track, demuxer: &mut dyn Demuxer) -> Result<(u32, u32), Failure> {
    /// So many can come in another order than they are shown.
    const LATE: usize = 17;
    const MOST: usize = 300;

    let mut all = Vec::new();
    while let Some(packet) = demuxer.read_packet_if(&mut |_| false)? {
        if packet.track == track.id {
            all.push(packet.pts);
        }
        if all.len() == MOST {
            all.sort_unstable();
            all.truncate(MOST - LATE);
            break;
        }
    }
    let mut times = Times::default();
    all.into_iter().for_each(|time| times.add(time));
    Ok(times.frame_rate(Stated::of(track).frame_rate))
}

/// How far an output has been read.
struct Lane {
    edge: usize,
    track: TrackId,
    link: AnyLink,
    is_endless: bool,
    /// Behind what came last.
    reached: i64,
    /// Pictures that the output may get.
    count: u64,
    is_over: bool,
}

/// Where the packets of a graph come from.
enum Made {
    Flow { flow: Flow, lanes: Vec<Lane>, notes: Option<Vec<Noted>>, bound: Bound },
    Record(Rc<Vec<Noted>>, usize),
}

struct GraphDemuxer {
    rest: Box<dyn Demuxer>,
    /// The latest time so far, `None` at the end.
    rest_reached: Option<Duration>,
    tracks: Vec<Track>,
    made: Made,
    reached: Option<Duration>,
    zero: Duration,
    quiet: Bytes,
    record: Rc<RefCell<Option<Rc<Vec<Noted>>>>>,
    failure: Rc<RefCell<Option<Failure>>>,
}

/// A packet of a graph, before its bytes are made.
enum Fresh {
    Shot(Shot),
    Sound(Sound),
}

/// The bytes of a picture for the output: yuv420p, or rgba and the colours of
/// its palette.
fn raw(layer: &Layer, link: &Link, is_rgb: bool) -> Result<Vec<u8>, Error> {
    if is_rgb {
        let mut raw = pack(&layer.picture, layer.alpha.as_ref())?.to_raw()?;
        let palette = layer.palette.iter().flat_map(|palette| palette.colours());
        raw.extend(palette.flatten());
        return Ok(raw);
    }
    match link.samples {
        Samples::Yuv => layer.picture.to_raw(),
        _ => to_yuv(&layer.picture, link.kind.matrix, link.kind.range)?.to_raw(),
    }
}

impl GraphDemuxer {
    fn made(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Failure> {
        let quiet = |size: usize| match size {
            0 => Bytes::new(),
            1..=QUIET => self.quiet.slice(..size),
            _ => vec![0; size].into(),
        };
        let (flow, lanes, notes, bound) = match &mut self.made {
            Made::Record(notes, next) => {
                let noted = notes.get(*next).copied();
                *next += 1;
                return Ok(noted.map(|Noted { track, pts, is_key, size }| Packet {
                    track,
                    pts,
                    keyframe: is_key,
                    data: quiet(size),
                }));
            }
            Made::Flow { flow, lanes, notes, bound } => (flow, lanes, notes, bound),
        };
        loop {
            let ends = |lane: &Lane| {
                let is_counted = matches!(lane.link, AnyLink::Pictures(_)) && bound.pictures.is_some();
                !lane.is_endless || is_counted
            };
            let is_shortest = bound.shortest || bound.pictures.is_some();
            if is_shortest && !lanes.iter().any(|lane| ends(lane) && !lane.is_over) {
                let has_rest = bound.shortest && self.rest_reached.is_some();
                let last = lanes.iter().filter(|lane| ends(lane)).map(|lane| lane.reached).max();
                let rest = (bound.shortest && self.rest_reached.is_none()).then_some(0);
                if let Some(last) = last.or(rest).filter(|_| !has_rest) {
                    lanes.iter_mut().for_each(|lane| lane.is_over |= lane.reached > last);
                }
            }
            let behind = lanes.iter_mut().filter(|lane| !lane.is_over);
            let Some(lane) = behind.min_by_key(|lane| lane.reached) else {
                if let Some(notes) = notes.take() {
                    *self.record.borrow_mut() = Some(Rc::new(notes));
                }
                return Ok(None);
            };
            if !flow.fill(lane.edge)? {
                lane.is_over = true;
                continue;
            }
            let edge = flow.edge(lane.edge);
            let (fresh, time) = match lane.link {
                AnyLink::Pictures(_) => {
                    let Some(shot) = edge.pop::<Shot>() else { continue };
                    lane.reached = lane.reached.max(shot.time);
                    let is_first = bound.pictures.is_none_or(|(start, _)| shot.time >= start);
                    lane.count += u64::from(is_first);
                    let time = shot.time;
                    (Fresh::Shot(shot), time)
                }
                AnyLink::Sound(link) => {
                    let Some(mut sound) = edge.pop::<Sound>() else { continue };
                    // What is before the start is not heard.
                    let early = usize::try_from(-sound.start).unwrap_or(0) * link.channels();
                    if early > 0 {
                        sound.samples.drain(..early.min(sound.samples.len()));
                        sound.start = 0;
                    }
                    let length = (sound.samples.len() / link.channels()) as i64;
                    lane.reached = lane.reached.max(link.time(sound.start + length));
                    if length == 0 {
                        continue;
                    }
                    let time = link.time(sound.start);
                    (Fresh::Sound(sound), time)
                }
            };
            let is_enough = bound.pictures.is_some_and(|(_, most)| lane.count > most + 1);
            if bound.until.is_some_and(|until| time >= until) || is_enough {
                // This one still shows that the end is not the last picture's.
                lane.is_over = true;
                edge.close();
            }
            let Ok(after) = u64::try_from(time) else {
                continue;
            };
            let pts = self.zero.saturating_add(Duration::from_nanos(after));
            let (is_key, size) = match &fresh {
                Fresh::Shot(shot) => {
                    let TrackKind::Video { width, height, .. } =
                        self.tracks.iter().find(|t| t.id == lane.track).expect("one of them").kind
                    else {
                        continue;
                    };
                    let (width, height) = (width as usize, height as usize);
                    let size = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
                    // Every one of them can be decoded alone.
                    (true, if shot.layer.is_some() { size } else { 0 })
                }
                Fresh::Sound(sound) => (true, 4 * sound.samples.len()),
            };
            if let Some(notes) = notes {
                let size = if matches!(fresh, Fresh::Shot(_)) { 0 } else { size };
                notes.push(Noted { track: lane.track, pts, is_key, size });
                return Ok(Some(Packet { track: lane.track, pts, keyframe: is_key, data: quiet(size) }));
            }
            let info = PacketInfo { track: lane.track, pts, keyframe: is_key, size: size as u64 };
            if !wants(&info) {
                let data = Bytes::new();
                return Ok(Some(Packet { track: lane.track, pts, keyframe: is_key, data }));
            }
            return Ok(Some(match fresh {
                Fresh::Sound(sound) => sound_packet(lane.track, pts, &sound.samples),
                Fresh::Shot(shot) => {
                    let layer = shot.layer.ok_or_else(|| {
                        Error::Decode("a filter gave a time without a picture".into())
                    })?;
                    let AnyLink::Pictures(link) = lane.link else { continue };
                    let is_rgb = self.tracks.iter().any(|track| {
                        track.id == lane.track && track.codec == Codec::RawVideo(PixelFormat::Rgba)
                    });
                    let data = raw(&layer, &link, is_rgb)?.into();
                    Packet { track: lane.track, pts, keyframe: is_key, data }
                }
            }));
        }
    }
}

impl Demuxer for GraphDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        loop {
            let is_rest = match (self.rest_reached, self.reached) {
                (None, None) => return Ok(None),
                (Some(rest), Some(made)) => rest <= made,
                (rest, _) => rest.is_some(),
            };
            if is_rest {
                let packet = self.rest.read_packet_if(wants)?;
                let Some(packet) = packet else {
                    self.rest_reached = None;
                    continue;
                };
                self.rest_reached = self.rest_reached.max(Some(packet.pts));
                return Ok(Some(packet));
            }
            let packet = self.made(wants).map_err(|failure| {
                let error = Error::Decode(failure.message.clone());
                *self.failure.borrow_mut() = Some(failure);
                error
            })?;
            let Some(packet) = packet else {
                self.reached = None;
                continue;
            };
            self.reached = self.reached.max(Some(packet.pts));
            return Ok(Some(packet));
        }
    }

    fn skipped(&self) -> &[SkippedTrack] {
        self.rest.skipped()
    }

    fn damage(&self) -> Option<&str> {
        self.rest.damage()
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        self.rest.metadata()
    }

    fn audible(&self, track: TrackId) -> Audible {
        match maker(track) {
            Some(_) => Audible::ALL,
            None => self.rest.audible(track),
        }
    }
}

/// Whether the output can have pictures in RGB as they are.
fn keeps_rgb(args: &TranscodeArgs) -> bool {
    let is_raw = || output_container(args).is_ok_and(|container| container == Container::RawVideo);
    is_for_pictures(args) || !is_yuv(args.pixel_format) && is_raw()
}

fn is_for_pictures(args: &TranscodeArgs) -> bool {
    output_container(args).is_ok_and(|container| container.is_for_pictures())
}

/// Whether the filters of these options need a graph.
pub fn is_needed(args: &TranscodeArgs) -> bool {
    let starts_late = !args.output_part.range().start.is_zero();
    if args.complex.is_some()
        || args.sound_filters.as_ref().is_some_and(|filters| !filters.ordered.is_empty())
    {
        return true;
    }
    // Only a graph has pictures in RGB, and transparent ones.
    if !args.filters.is_empty() && !args.no_video && keeps_rgb(args) {
        return true;
    }
    args.filters.iter().any(|filter| filter.needs_graph() || starts_late && filter.counts())
}

/// The options of an input that a graph reads: how long the output is says
/// nothing about how much of the input there has to be.
pub fn unbounded(args: &TranscodeArgs) -> TranscodeArgs {
    let mut args = args.clone();
    args.output_part = Part::default();
    args.pictures.count = None;
    args
}
