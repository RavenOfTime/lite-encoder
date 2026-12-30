//! An H.265 encoder of our own.
//!
//! It writes Main profile streams with one slice a picture, from ITU-T H.265
//! and the published literature. Ideas that have a name are named where they
//! are used.

mod angles;
mod bins;
mod block;
mod deblock;
mod decide;
mod field;
mod grid;
mod group;
mod headers;
mod interp;
mod levels;
mod measure;
mod picture;
mod price;
mod quant;
mod sao;
mod scan;
mod search;
mod strip;
mod syntax;
mod transform;
mod vectors;
mod wave;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

use self::bins::zero_words;
use self::bits::{append_escaped, BitWriter};
use self::crew::{reclaim, Crew, Locker};
use self::decide::{Tools, LOG2_GROUP};
use self::fade::{weights, Fade, Weights};
use self::group::{order_between, reorders, Held, Role, Window, MOST_BETWEEN};
use self::guide::Guide;
use self::headers::{choose_level, Demands, Predicted, SliceHeader, StreamHeader, Supply, Timing, Unit};
use self::look::{Compare, Look, Promised};
use self::picture::{Canvas, Reference};
use self::plane::{Picture, Plane};
use self::price::Price;
use self::rate::{Between, Controller, Foresight, Mix, Tuning, Verdict};
pub use self::rate::{Limit, RateControl};
use self::scene::{Change, Small, Sums};
use self::adaptive::Texture;
use self::syntax::Rules;
use self::vectors::{Cited, Lists, Moves, CANDIDATES};
use self::wave::{Counts, Ingredients, Outcome, Spares, Wave};
use crate::codec::encode_common::{adaptive, bits, cost, crew, fade, guide, look, plane, rate, scene};
use crate::media::{Codec, Colour, Encoder, Frame, Packet, PixelAspect, TrackId};
use crate::Error;

/// The largest quantizer of 8-bit video.
const MAX_QP: u8 = 51;

/// How much time to spend looking for a smaller result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    /// Smaller coding tree blocks, one reference picture, and no more than one
    /// way of each kind compared by its real cost.
    Fast,
    #[default]
    Normal,
    /// Also cuts blocks unevenly, splits their transforms, and searches longer.
    Slow,
}

/// What an [`H265Encoder`] is asked to do.
#[derive(Debug, Clone, Copy)]
pub struct H265Settings {
    pub rate: RateControl,
    /// Most pictures from one IDR picture to the next; 1 makes every picture
    /// one. Scene cuts bring them earlier.
    pub keyframe_interval: u32,
    /// A scene cut brings no IDR picture when the last one is not as far away
    /// as this; 0 is for always, and `u32::MAX` for never.
    pub scene_distance: u32,
    pub effort: Effort,
    /// How many earlier pictures one may be predicted from, 1 to 4. Fewer are
    /// used where the level has no room for so many. `None` for what suits the
    /// effort.
    pub references: Option<u8>,
    /// Most pictures in a row, 0 to 7, that are predicted from both sides. That
    /// takes far fewer bits, but [`Encoder::encode`] then gives packets back
    /// later and in another order than the pictures are shown in. `None` for as
    /// many as suit the level.
    pub b_pictures: Option<u8>,
    /// Whether pictures that are shown before a key picture may be predicted
    /// from others before it as well as from the key picture, where it is only
    /// there because of the interval. That takes fewer bits, but whoever starts
    /// at such a picture (a CRA picture) never sees those pictures.
    pub open_groups: bool,
    /// Whether each IDR picture brings the parameter sets along. Without them
    /// they are only in [`H265Encoder::extra_data`], as MP4 files want it that
    /// say `hvc1`.
    pub repeats_parameter_sets: bool,
    /// Written into the stream for players; samples are never converted.
    pub colour: Colour,
    pub pixel_aspect: Option<PixelAspect>,
    /// How many threads to use, the calling one included: 0 for as many as
    /// there are cores, 1 to start none. The stream is the same for any number.
    /// Small pictures have work for only a few.
    pub threads: usize,
}

impl Default for H265Settings {
    fn default() -> Self {
        H265Settings {
            rate: RateControl::Quality { number: 28.0, limit: None },
            keyframe_interval: 250,
            scene_distance: 0,
            effort: Effort::Normal,
            references: None,
            b_pictures: None,
            open_groups: false,
            repeats_parameter_sets: true,
            colour: Colour::default(),
            pixel_aspect: None,
            threads: 0,
        }
    }
}

/// How many pictures and blocks were coded in which way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Statistics {
    /// Where a decoder can start, CRA pictures included.
    pub idr_pictures: u64,
    /// Those predicted only from pictures shown before them.
    pub p_pictures: u64,
    pub b_pictures: u64,
    /// Attempts at pictures that were thrown away because they came out too
    /// large.
    pub repeated: u64,
    /// Pictures without content of their own, see [`Limit`].
    pub blank: u64,
    /// Pictures that were too large for the buffer all the same.
    pub too_large: u64,
    /// In blocks of 8x8 samples: those that are only copied from other
    /// pictures, those that come from there and have something added, and those
    /// predicted from the samples around them.
    pub skipped: u64,
    pub inter: u64,
    pub intra: u64,
    /// Those of the last kind that have their samples as they are instead,
    /// because everything else would take more bits.
    pub raw: u64,
    /// The luma quantizers of all these blocks together.
    pub quantizers: u64,
}

impl Statistics {
    /// The mean luma quantizer.
    pub fn mean_quantizer(&self) -> f64 {
        self.quantizers as f64 / (self.skipped + self.inter + self.intra).max(1) as f64
    }

    fn add(&mut self, counts: Counts) {
        self.skipped += counts.skipped;
        self.inter += counts.inter;
        self.intra += counts.intra;
        self.raw += counts.raw;
        self.quantizers += counts.quantizers;
    }
}

/// Encodes 8-bit 4:2:0 pictures of one size, given in the order they are shown.
///
/// The methods of [`Encoder`] give packets in the order a decoder needs them.
/// With B pictures that is not the order of their times. The packets come some
/// pictures later, at most [`H265Encoder::delay`], and [`Encoder::flush`] gives
/// the rest: B pictures wait for the picture after them, and with several
/// threads the next pictures are begun while the last ones are still being
/// coded. The packets are the same for any number of threads.
///
/// [`H265Encoder::encode`] gives back each picture's packet at once, but cannot
/// make B pictures. Without those its packets are the same.
pub struct H265Encoder {
    header: StreamHeader,
    open_groups: bool,
    repeats_parameter_sets: bool,
    keyframe_interval: u32,
    scene_distance: u32,
    tools: Tools,
    /// For key pictures, outer ones, and those of the pyramid that others need
    /// and that none does.
    prices: [Arc<Vec<Price>>; 4],
    spares: Arc<Spares>,
    crew: Crew,
    locker: Locker,
    rate: Foresight,
    /// Whether blocks get quantizers of their own.
    adaptive: bool,
    track: TrackId,
    /// Size of the picture as it is coded.
    size: (usize, usize),
    /// Most pictures in a row between two outer ones.
    between: usize,
    /// How many pictures one is predicted from at most, on either side.
    references: usize,
    /// Pictures that are being looked at, as they are shown, and how many more
    /// of them there may be than are needed.
    given: VecDeque<Given>,
    ahead: usize,
    /// Pictures whose turn has not come yet, as they are shown.
    coming: VecDeque<Looked>,
    /// Pictures whose kind is decided, in the order of coding.
    arranged: VecDeque<Arranged>,
    /// Pictures that are being coded, in order, and at most how many.
    pending: VecDeque<Pending>,
    depth: usize,
    /// Finished ones whose packets are not due yet, with what a decoder shows.
    waiting: VecDeque<(Packet, Canvas)>,
    /// Pictures that others are predicted from, and which of them a decoder
    /// still has when it gets the next one.
    shelf: Vec<Kept>,
    window: Window,
    /// What a decoder shows for the last packet.
    shown: Canvas,
    spare: Spare,
    /// The last picture given, in small, and the last one that is arranged and
    /// not between others, with its place.
    small: Option<Promised>,
    outer: Option<(u64, Promised)>,
    /// Pictures looked at so far.
    looked: u64,
    /// Pictures since the last IDR picture; `None` before the first.
    since_idr: Option<u32>,
    /// What [`Looked::place`] was of the last IDR picture that was begun.
    idr_place: u64,
    /// The same of the last key picture of any kind.
    key_place: u64,
    /// Pictures that are finished, and how many were when the last key picture
    /// was.
    finished: u64,
    finished_key: u64,
    last_pts: Duration,
    statistics: Statistics,
}

impl H265Encoder {
    /// An encoder for `width` by `height` samples at `frame_rate` pictures
    /// per second, given as a fraction. The rate decides the level and is
    /// written into the stream; timestamps come from the frames.
    pub fn new(width: u32, height: u32, frame_rate: (u32, u32), settings: H265Settings) -> Result<Self, Error> {
        let refuse = |why: String| Err(Error::Encode(format!("H.265 encoder: {why}")));
        if width == 0 || height == 0 {
            return refuse(format!("a picture of {width}x{height} has no samples"));
        }
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return refuse(format!(
                "{width}x{height} is an odd size, which 4:2:0 H.265 cannot express; \
                 crop or pad it to even numbers"
            ));
        }
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return refuse(format!("{}/{} is not a frame rate", frame_rate.0, frame_rate.1));
        }
        let (bit_rate, limit) = match settings.rate.wishes() {
            Ok(wishes) => wishes,
            Err(why) => return refuse(why),
        };
        if settings.keyframe_interval == 0 {
            return refuse("the keyframe interval must be at least 1".into());
        }
        let Some((coded_width, coded_height)) = coded_size(width, height) else {
            return refuse(format!("{width}x{height} is larger than any level allows"));
        };
        let level = choose_level(Demands {
            width: coded_width,
            height: coded_height,
            frame_rate,
            bit_rate: limit.map_or(bit_rate, |limit| limit.max_rate),
            buffer: limit.map_or(0, |limit| limit.buffer),
            // Fine quantizers were asked for to keep everything.
            anything: matches!(settings.rate, RateControl::Quantizer(0..10)),
        })?;
        let size = (coded_width as usize, coded_height as usize);
        let tools = Tools::new(settings.effort);
        let references = settings.references.map_or(tools.references, usize::from);
        if !(1..=MOST_REFERENCES).contains(&references) {
            return refuse(format!("{references} reference pictures are not 1 to {MOST_REFERENCES}"));
        }
        let wanted = settings.b_pictures.map_or(MOST_BETWEEN, usize::from);
        if wanted > MOST_BETWEEN {
            return refuse(format!("more than {MOST_BETWEEN} B pictures in a row are not possible"));
        }
        // Single pictures have nothing between them.
        let mut between = if settings.keyframe_interval < 3 { 0 } else { wanted };
        let room = level.most_pictures(size.0 * size.1);
        // Those between two others need both.
        let outer = |between: usize| references.max(if between > 0 { 2 } else { 1 });
        while between > 0 && Window::most(outer(between), between) > room {
            between -= 1;
        }
        let outer = outer(between).min(room - 1);
        let log2_tree = if settings.effort == Effort::Fast { 5 } else { 6 };
        let adaptive = !matches!(settings.rate, RateControl::Quantizer(_));
        let header = StreamHeader {
            width,
            height,
            level,
            frame_rate,
            supply: limit.map(|Limit { max_rate, buffer }| Supply { bit_rate: max_rate, buffer }),
            colour: settings.colour,
            pixel_aspect: settings.pixel_aspect,
            log2_tree,
            splits_transforms: true,
            uneven_parts: tools.uneven_parts,
            qp: if let RateControl::Quantizer(qp) = settings.rate { qp } else { 26 },
            quantizer_depth: adaptive.then_some(log2_tree - LOG2_GROUP),
            references: [references.min(outer) as u8, 1],
            kept: Window::most(outer, between) as u8,
            reorders: reorders(between) as u8,
            weighted: true,
        };
        let mut parameter_sets = Vec::new();
        header.append_parameter_sets(&mut parameter_sets);
        // The least a key picture can take: these, twenty bytes for the slice
        // header and what is lost at the ends, 36 for the messages that say
        // when a buffer needs it, three for the length and the end of each
        // further row, and a few bits for each coding tree block without
        // levels.
        let [columns, rows] = [size.0, size.1].map(|side| side.div_ceil(1 << log2_tree));
        let least_key = (parameter_sets.len() + 20 + 36 + 3 * (rows - 1)) * 8 + 3 * columns * rows;
        // A buffer has to be known exactly before the next picture.
        let free = limit.is_none();
        let (threads, depth) = threads(settings.threads, size, 1 << log2_tree, free);
        let mut parts = [0.0; 3];
        for (_, role) in order_between(between) {
            parts[usize::from(role.layer()) - 1] += 1.0 / between as f64;
        }
        let rate = Controller::new(
            settings.rate,
            &TUNING,
            frame_rate,
            size.0.div_ceil(16) * size.1.div_ceil(16),
            Mix { count: between, parts },
            (level.most_bytes(frame_rate) * 8.0, least_key as f64),
        );
        Ok(H265Encoder {
            header,
            open_groups: settings.open_groups,
            repeats_parameter_sets: settings.repeats_parameter_sets,
            keyframe_interval: settings.keyframe_interval,
            scene_distance: settings.scene_distance,
            tools,
            prices: PRICES.map(|price| Arc::new((0..=MAX_QP).map(|qp| Price::new(qp, price)).collect())),
            spares: Arc::default(),
            crew: Crew::new(threads - 1, "h265-encode"),
            locker: Locker::default(),
            rate: Foresight::new(rate, if free { unknown_pictures(settings.rate) } else { 0 }),
            adaptive,
            track: TrackId(0),
            size,
            between,
            references: references.min(outer),
            given: VecDeque::new(),
            ahead: if depth > 1 { LOOKED_AHEAD } else { 0 },
            coming: VecDeque::new(),
            arranged: VecDeque::new(),
            pending: VecDeque::new(),
            depth,
            waiting: VecDeque::new(),
            shelf: Vec::new(),
            window: Window::new(outer),
            shown: Canvas::new(size.0, size.1),
            spare: Spare::default(),
            small: None,
            outer: None,
            looked: 0,
            since_idr: None,
            idr_place: 0,
            key_place: 0,
            finished: 0,
            finished_key: 0,
            last_pts: Duration::ZERO,
            statistics: Statistics::default(),
        })
    }

    /// The track number its packets carry; 0 unless set.
    pub fn set_track(&mut self, track: TrackId) {
        self.track = track;
    }

    /// The parameter sets as an `hvcC` record, as MP4 and Matroska store them.
    pub fn extra_data(&self) -> Vec<u8> {
        self.header.hvcc_record()
    }

    /// Encodes one picture into one access unit: NAL units with 4-byte
    /// lengths. IDR pictures bring the parameter sets along, unless
    /// [`H265Settings::repeats_parameter_sets`] says no.
    ///
    /// The packet is this picture's, so this is not for use between pictures
    /// given to [`Encoder::encode`], until [`Encoder::flush`]. It is never a B
    /// picture, whatever [`H265Settings::b_pictures`] says, because those have
    /// to wait for a later one; set that to 0, and the stream says so.
    pub fn encode(&mut self, frame: &Frame) -> Result<Packet, Error> {
        self.encode_now(frame, false)
    }

    /// The next packet of the pictures given to [`Encoder::encode`], as if
    /// there were no more of them. `None` if all have come back.
    pub fn next_packet(&mut self) -> Option<Packet> {
        self.next(false).or_else(|| self.next(true))
    }

    /// The next packet, once it is done. `last` says that no more pictures are
    /// to come after those given so far.
    fn next(&mut self, last: bool) -> Option<Packet> {
        while self.waiting.is_empty() {
            self.advance(self.pending.is_empty(), last);
            if self.pending.is_empty() {
                return None;
            }
            self.complete();
            self.advance(false, last);
        }
        let (packet, canvas) = self.waiting.pop_front()?;
        self.spare.canvases.push(std::mem::replace(&mut self.shown, canvas));
        self.last_pts = packet.pts;
        Some(packet)
    }

    /// After how many more pictures [`Encoder::encode`] gives back a packet:
    /// as many as there may be B pictures in a row, and some more with several
    /// threads unless there is a [`Limit`] to keep to.
    pub fn delay(&self) -> usize {
        self.depth - 1 + self.between + self.ahead
    }

    /// The picture a decoder shows for the last packet, with its time. All
    /// zeros before the first.
    pub fn reconstruction(&self) -> Frame {
        let picture = &self.shown.picture;
        let (width, height) = (self.header.width as usize, self.header.height as usize);
        let crop = |plane: &Plane, width: usize, height: usize| -> Vec<u8> {
            (0..height).flat_map(|y| &plane.row(y)[..width]).copied().collect()
        };
        Frame {
            pts: self.last_pts,
            width: self.header.width,
            height: self.header.height,
            planes: [
                crop(&picture.luma, width, height),
                crop(&picture.chroma[0], width / 2, height / 2),
                crop(&picture.chroma[1], width / 2, height / 2),
            ],
            strides: [width, width / 2, width / 2],
            concealed_macroblocks: 0,
        }
    }

    /// Counts over all pictures so far.
    pub fn statistics(&self) -> Statistics {
        self.statistics
    }

    fn encode_now(&mut self, frame: &Frame, force_idr: bool) -> Result<Packet, Error> {
        if self.outstanding() > 0 {
            return Err(Error::Encode("H.265 encoder: earlier packets have to be flushed first".into()));
        }
        self.take_in(frame, force_idr)?;
        Ok(self.next(true).expect("one was given"))
    }

    fn encode_later(&mut self, frame: &Frame, force_idr: bool) -> Result<Vec<Packet>, Error> {
        self.take_in(frame, force_idr)?;
        self.advance(false, false);
        let due = self.outstanding() > self.delay();
        Ok(if due { self.next(false).into_iter().collect() } else { Vec::new() })
    }

    /// Pictures given whose packets have not been.
    fn outstanding(&self) -> usize {
        self.given.len() + self.coming.len() + self.arranged.len() + self.pending.len() + self.waiting.len()
    }

    /// Takes a picture in, and lets the threads look at it.
    fn take_in(&mut self, frame: &Frame, force_idr: bool) -> Result<(), Error> {
        self.check(frame)?;
        let source = self.load(frame);
        let look = Arc::new(Look::new(Arc::clone(&source), self.adaptive, Arc::clone(self.crew.desk())));
        let compare = self.compare(look.small(), self.small.as_ref());
        self.crew.start(&look, true);
        self.small = Some(Arc::clone(look.small()));
        self.given.push_back(Given { source, pts: frame.pts, force_idr, look, compare });
        Ok(())
    }

    /// Lets the threads compare a picture with one shown before it.
    fn compare(&self, now: &Promised, before: Option<&Promised>) -> Arc<Compare> {
        let desk = Arc::clone(self.crew.desk());
        let rows = self.size.1.div_ceil(16);
        let compare = Arc::new(Compare::new(now, before, rows, self.header.weighted, desk));
        self.crew.start(&compare, true);
        compare
    }

    /// What a comparison comes to. Helps until it is done.
    fn compared(&mut self, compare: &Arc<Compare>) -> (Option<Fade>, Sums) {
        self.crew.help_until(&mut self.locker, || compare.is_done());
        self.crew.drop_job(compare);
        compare.result()
    }

    /// Goes on with everything that comes before coding, as far as that is
    /// possible without waiting for a thread. Waits for as long as there is
    /// nothing to code if `wait` says so. For `last` see [`Self::next`].
    fn advance(&mut self, mut wait: bool, last: bool) {
        loop {
            while let Some(next) = self.arranged.front() {
                // More at once would only take memory.
                let room = self.rate.may_miss(next.looked.new_scene).min(self.depth - 1);
                let ready = wait || next.compare.as_ref().is_none_or(|compare| compare.is_done());
                if self.pending.len() > room || !ready {
                    return;
                }
                let next = self.arranged.pop_front().expect("looked at just now");
                self.begin(next);
                wait = false;
            }
            if self.given.front().is_some_and(|given| wait || given.look.is_done() && given.compare.is_done()) {
                self.decide();
                self.arrange(false);
            } else if last && self.given.is_empty() && !self.coming.is_empty() {
                self.arrange(true);
            } else {
                return;
            }
        }
    }

    /// Decides whether the next picture becomes a key picture.
    fn decide(&mut self) {
        let Given { source, pts, force_idr, look, compare } = self.given.pop_front().expect("one was given");
        let (fade, sums) = self.compared(&compare);
        self.crew.drop_job(&look);
        let (small, texture) = look.result();
        let change = Change::new(sums, small.samples(), self.since_idr.is_some());
        let due = self.since_idr.is_none_or(|count| count >= self.keyframe_interval);
        let is_far = self.since_idr.is_none_or(|count| count >= self.scene_distance);
        let is_new = force_idr || self.since_idr.is_none() || change.is_cut && is_far;
        let key = match is_new || due {
            true if self.open_groups && !is_new && self.between > 0 => Some(Role::Open),
            true => Some(Role::Key),
            false => None,
        };
        let new_scene = change.is_cut || self.since_idr.is_none();
        self.since_idr = if key.is_some() { Some(1) } else { self.since_idr.map(|count| count.saturating_add(1)) };
        self.looked += 1;
        let (place, promised) = (self.looked, Arc::clone(look.small()));
        let looked = Looked { source, place, pts, small, promised, texture, change, fade, key, new_scene };
        self.coming.push_back(looked);
    }

    /// Decides what becomes of the coming pictures, as far as that is known
    /// already, or of all if no more are to come.
    fn arrange(&mut self, all: bool) {
        while let Some(next) = self.coming.front() {
            if let Some(role) = next.key {
                self.arrange_one(0, role);
                continue;
            }
            let to_key = self.coming.iter().position(|picture| picture.key.is_some());
            let run = to_key.unwrap_or(self.coming.len());
            if run <= self.between && to_key.is_none() && !all {
                break;
            }
            // An outer picture first, then those between it and the one before.
            // That can be a key picture if those before it may be predicted from
            // it.
            let (between, outer) = match self.coming.get(run).and_then(|picture| picture.key) {
                Some(Role::Open) if run <= self.between => (run, Role::Open),
                _ => (self.between.min(run - 1), Role::Outer),
            };
            self.arrange_one(between, outer);
            let mut taken = Vec::new();
            for (place, role) in order_between(between) {
                let gone = taken.iter().filter(|&&other| other < place).count();
                self.arrange_one(place - gone, role);
                taken.push(place);
            }
        }
    }

    fn arrange_one(&mut self, index: usize, role: Role) {
        let looked = self.coming.remove(index).expect("decided about just now");
        let mut compare = None;
        if !role.is_between() {
            // An outer picture is predicted from the last one before it. If
            // that is not the last picture shown, nobody has compared them yet.
            let before = self.outer.take().filter(|(place, _)| role == Role::Outer && looked.place - place > 1);
            compare = before.map(|(_, before)| self.compare(&looked.promised, Some(&before)));
            self.outer = Some((looked.place, Arc::clone(&looked.promised)));
        }
        self.arranged.push_back(Arranged { looked, role, compare });
    }

    /// Lets the threads begin with a picture.
    fn begin(&mut self, Arranged { looked, role, compare }: Arranged) {
        let Looked { source, place, pts, small, promised, texture, mut change, fade, new_scene, .. } = looked;
        self.window.go_on(place, role);
        let sides = self.window.sides(place);
        let nearest = |side: &[Held]| side.iter().take(self.references).map(|held| held.place).collect::<Vec<_>>();
        let mut references = match role {
            Role::Key | Role::Open => [Vec::new(), Vec::new()],
            Role::Outer => [nearest(&sides[0]), nearest(&sides[0])],
            _ => [nearest(&sides[0]), nearest(&sides[1])],
        };
        references[1].truncate(if role == Role::Outer { self.references } else { MOST_AFTER });
        let mut fades = vec![None; references[0].len()];
        match role {
            Role::Key | Role::Open => {
                if role == Role::Key {
                    self.idr_place = place;
                }
                self.key_place = place;
                self.statistics.idr_pictures += 1;
            }
            Role::Outer => {
                self.statistics.p_pictures += 1;
                let mut fading = fade.is_some();
                if let Some(compare) = compare {
                    let (fade, sums) = self.compared(&compare);
                    fading = fade.is_some();
                    change = Change::new(sums, small.samples(), true);
                }
                if fading {
                    // It has been going on for longer from the others.
                    let promised_by = |&place| self.compare(&promised, Some(&self.kept(place).promised));
                    let compares: Vec<_> = references[0].iter().map(promised_by).collect();
                    for (compare, fade) in compares.iter().zip(&mut fades) {
                        (*fade, _) = self.compared(compare);
                    }
                }
            }
            _ => self.statistics.b_pictures += 1,
        }

        // Both lists of an outer picture are the same.
        let guide = |place: u64, fade: Option<&Fade>| {
            let before = &self.kept(place).small;
            let before = fade.map_or_else(|| Arc::clone(before), |fade| fade.apply(before));
            Arc::new(Guide::new(Arc::clone(&small), before))
        };
        let guides = match role {
            Role::Outer => {
                let guides: Vec<_> =
                    references[0].iter().zip(&fades).map(|(&place, fade)| guide(place, fade.as_ref())).collect();
                [guides.clone(), guides]
            }
            _ => references.each_ref().map(|list| list.iter().map(|&place| guide(place, None)).collect()),
        };

        let qp = self.rate.plan(change, for_rate(role), new_scene);
        let kept = sides.map(|side| {
            let list = |held: &Held| (held.place.abs_diff(place) as u32, references.iter().flatten().any(|&p| p == held.place));
            side.iter().map(list).collect()
        });
        let mut picture = Pending {
            source,
            place,
            references,
            kept,
            role,
            order: (place - self.idr_place) as i64,
            is_lost: place < self.key_place,
            pts,
            texture,
            weights: weights(&fades),
            guides,
            qp,
            blank: false,
            attempt: None,
        };
        if self.is_kept(role) {
            self.shelf.push(Kept { place, role, small, promised, made: None });
            self.window.hold(Held { place, role });
        }
        self.attempt(&mut picture);
        self.pending.push_back(picture);
    }

    /// Whether others are predicted from such pictures.
    fn is_kept(&self, role: Role) -> bool {
        self.keyframe_interval > 1 && !matches!(role, Role::Free(_))
    }

    /// Waits for the oldest picture, and codes it again until it is not too
    /// large. Then its packet waits to be handed out.
    fn complete(&mut self) {
        let Some(mut picture) = self.pending.pop_front() else { return };
        let mut rate = self.rate.judge();
        let is_key = picture.role.is_key();
        let timing = Timing {
            waits: rate.waits().filter(|_| is_key),
            after: self.finished - self.finished_key,
            shown: picture.place - 1 + u64::from(self.header.reorders) - self.finished,
        };
        if is_key {
            self.finished_key = self.finished;
        }
        self.finished += 1;
        let Coded { data, counts, canvas } = loop {
            let coded = self.finish_attempt(&mut picture, timing);
            if picture.blank {
                self.statistics.blank += 1;
                break coded;
            }
            match rate.judge(coded.data.len() as f64 * 8.0) {
                Verdict::Fits => break coded,
                Verdict::Again(coarser) => picture.qp = coarser,
                Verdict::Blank => picture.blank = true,
            }
            self.statistics.repeated += 1;
            self.spare.canvases.push(coded.canvas);
            self.restart(&mut picture);
        };
        self.statistics.add(counts);
        let mean_qp = counts.quantizers as f64 / counts.all().max(1) as f64;
        if !rate.finish(data.len() as f64 * 8.0, mean_qp, picture.blank) {
            self.statistics.too_large += 1;
        }
        self.rate.settle(rate);

        self.clear_shelf();
        self.spare.sources.extend(reclaim(picture.source));
        let packet =
            Packet { track: self.track, pts: picture.pts, keyframe: is_key, data: Bytes::from(data) };
        self.waiting.push_back((packet, canvas));
    }

    fn kept(&self, place: u64) -> &Kept {
        self.shelf.iter().find(|kept| kept.place == place).expect("kept for as long as it is used")
    }

    /// Lets go of the pictures that nobody needs any more.
    fn clear_shelf(&mut self) {
        for i in (0..self.shelf.len()).rev() {
            let place = self.shelf[i].place;
            let needs = |picture: &Pending| {
                picture.place == place || picture.references.iter().flatten().any(|&other| other == place)
            };
            if !self.window.has(place) && !self.pending.iter().any(needs) {
                if let Some(made) = self.shelf.remove(i).made {
                    self.spare.keep(made);
                }
            }
        }
    }

    /// Copies the input, filled up to whole blocks.
    fn load(&mut self, frame: &Frame) -> Arc<Picture> {
        let (width, height) = (self.size.0.next_multiple_of(16), self.size.1.next_multiple_of(16));
        let mut source = self.spare.sources.pop().unwrap_or_else(|| Picture::new(width, height, 0));
        load(&mut source.luma, &frame.planes[0], frame.strides[0], frame.width, frame.height);
        for (i, plane) in source.chroma.iter_mut().enumerate() {
            load(plane, &frame.planes[i + 1], frame.strides[i + 1], frame.width / 2, frame.height / 2);
        }
        Arc::new(source)
    }

    /// Lets the threads begin with a picture, or begin again.
    fn attempt(&mut self, picture: &mut Pending) {
        let (width, height) = self.size;
        let target = self.is_kept(picture.role).then(|| {
            let mut reference = self.spare.references.pop().unwrap_or_else(|| Reference::new(width, height));
            reference.clear();
            Arc::new(reference)
        });
        let plain = Weights::default();
        let mut cited = [Vec::new(), Vec::new()];
        for (list, cited) in cited.iter_mut().enumerate() {
            for (i, &place) in picture.references[list].iter().enumerate() {
                let kept = self.kept(place);
                let Made { reference, moves } = kept.made.clone().expect("coded before those that need it");
                cited.push(Cited {
                    picture: reference.expect("others are predicted from it"),
                    moves,
                    distance: (picture.place as i64 - place as i64) as i32,
                    weights: if picture.role == Role::Outer { picture.weights[i] } else { plain },
                    guide: Some(Arc::clone(&picture.guides[list][i])),
                });
            }
        }
        let moves = Arc::new(Moves::new(width, height, self.header.log2_tree));
        let rules = Rules {
            log2_tree: self.header.log2_tree,
            predicted: !picture.role.is_key(),
            references: cited.each_ref().map(|list| list.len() as u8),
            merge_candidates: CANDIDATES as u8,
            uneven_parts: self.header.uneven_parts,
            splits_transforms: self.header.splits_transforms,
            second_as_predicted: false,
            offsets: !picture.blank,
        };
        let from = Ingredients {
            source: Arc::clone(&picture.source),
            width,
            height,
            rules,
            tools: self.tools,
            prices: Arc::clone(&self.prices[match picture.role {
                Role::Key | Role::Open => 0,
                Role::Outer => 1,
                Role::Middle(_) => 2,
                Role::Free(_) => 3,
            }]),
            qp: nearest(picture.qp),
            quantizers: picture.texture.as_ref().map(|texture| texture.quantizers(picture.qp)),
            blank: picture.blank,
            lists: Lists::new(cited, self.vectors_from(picture)),
            target: target.clone(),
            moves: Arc::clone(&moves),
        };
        let canvas = self.spare.canvases.pop().unwrap_or_else(|| Canvas::new(width, height));
        let wave = Arc::new(Wave::new(Arc::clone(&self.spares), from, canvas, Arc::clone(self.crew.desk())));
        self.crew.start(&wave, false);
        let made = Made { reference: target, moves };
        if let Some(kept) = self.shelf.iter_mut().find(|kept| kept.place == picture.place) {
            if let Some(old) = kept.made.replace(made.clone()) {
                self.spare.keep(old);
            }
        }
        picture.attempt = Some(Attempt { wave, made });
    }

    /// Begins again with a picture, and with all those that were predicted
    /// from what it was before.
    fn restart(&mut self, picture: &mut Pending) {
        if !self.is_kept(picture.role) {
            self.attempt(picture);
            return;
        }
        let mut pending = std::mem::take(&mut self.pending);
        for later in &mut pending {
            if let Some(attempt) = later.attempt.take() {
                self.crew.drop_job(&attempt.wave);
            }
        }
        self.attempt(picture);
        for later in &mut pending {
            self.attempt(later);
        }
        self.pending = pending;
    }

    /// Whose vectors others are guessed from: of the nearest picture that was
    /// itself predicted, preferably one after this one.
    fn vectors_from(&self, picture: &Pending) -> Option<(usize, usize)> {
        [1, 0].into_iter().find_map(|list| {
            let has_vectors = |&place: &u64| !self.kept(place).role.is_key();
            Some((list, picture.references[list].iter().position(has_vectors)?))
        })
    }

    /// Helps until the picture is done, and puts its packet together.
    fn finish_attempt(&mut self, picture: &mut Pending, timing: Timing) -> Coded {
        let Attempt { wave, made } = picture.attempt.take().expect("every picture under way has one");
        self.crew.help_until(&mut self.locker, || wave.is_done());
        self.crew.drop_job(&wave);
        let Outcome { canvas, rows, counts } = wave.outcome();
        drop(wave);

        let unit = match picture.role {
            Role::Key => Unit::Idr,
            Role::Open => Unit::Cra,
            Role::Middle(_) if picture.is_lost => Unit::Lost,
            Role::Free(_) if picture.is_lost => Unit::LostFree,
            Role::Outer | Role::Middle(_) => Unit::Trail,
            Role::Free(_) => Unit::TrailFree,
        };
        let mut data = Vec::new();
        if unit.is_key() && self.repeats_parameter_sets {
            self.header.append_parameter_sets(&mut data);
        }
        self.header.append_timing(&mut data, timing);
        let lengths: Vec<usize> = rows.iter().map(|row| row.bytes.len()).collect();
        let is_weighed = picture.weights.iter().any(|weights| *weights != Weights::default());
        let predicted = (!picture.role.is_key()).then(|| Predicted {
            references: picture.references.each_ref().map(|list| list.len() as u8),
            usual: self.header.references,
            weights: is_weighed.then_some([&picture.weights, &picture.weights]),
            vectors_from: self.vectors_from(picture).map(|(list, place)| (list, place as u8)),
            second_as_predicted: false,
            merge_candidates: CANDIDATES as u8,
        });
        let slice = SliceHeader {
            unit,
            order: picture.order,
            earlier: &picture.kept[0],
            later: &picture.kept[1],
            predicted,
            offsets: [!picture.blank; 2],
            qp_delta: i32::from(nearest(picture.qp)) - i32::from(self.header.qp),
            rows: &lengths,
        };
        let mut w = BitWriter::default();
        slice.write(&mut w);
        let start = data.len();
        data.extend_from_slice(&[0; 4]);
        data.extend_from_slice(&unit.header());
        append_escaped(&mut data, &w.finish());
        for row in &rows {
            data.extend_from_slice(&row.bytes);
        }
        let bins = rows.iter().map(|row| row.bins).sum();
        for _ in 0..zero_words(bins, data.len() - start - 4, self.size.0 * self.size.1) {
            data.extend_from_slice(&[0, 0, 3]);
        }
        let length = (data.len() - start - 4) as u32;
        data[start..][..4].copy_from_slice(&length.to_be_bytes());
        Wave::put_back(&self.spares, rows);
        if !self.shelf.iter().any(|kept| kept.place == picture.place) {
            self.spare.keep(made);
        }
        Coded { data, counts, canvas }
    }

    fn check(&self, frame: &Frame) -> Result<(), Error> {
        let (width, height) = (self.header.width, self.header.height);
        if (frame.width, frame.height) != (width, height) {
            return Err(Error::Encode(format!(
                "H.265 encoder: a frame of {}x{} in a stream of {width}x{height}",
                frame.width, frame.height
            )));
        }
        let (width, height) = (width as usize, height as usize);
        let sizes = [(width, height), (width / 2, height / 2), (width / 2, height / 2)];
        for (i, (width, height)) in sizes.into_iter().enumerate() {
            let (name, stride, length) = (["Y", "U", "V"][i], frame.strides[i], frame.planes[i].len());
            if stride < width {
                return Err(Error::Encode(format!(
                    "H.265 encoder: {name} stride {stride} is smaller than the width {width}"
                )));
            }
            let needed = (height - 1).checked_mul(stride).and_then(|start| start.checked_add(width));
            if needed.is_none_or(|needed| length < needed) {
                return Err(Error::Encode(format!(
                    "H.265 encoder: the {name} plane has {length} bytes, \
                     too few for {width}x{height} at stride {stride}"
                )));
            }
        }
        Ok(())
    }
}

/// A picture that was given, and those who look at it.
struct Given {
    source: Arc<Picture>,
    pts: Duration,
    force_idr: bool,
    look: Arc<Look>,
    /// With the picture shown before it.
    compare: Arc<Compare>,
}

/// A picture that will be coded next, or soon.
struct Arranged {
    looked: Looked,
    role: Role,
    /// With the last picture before it that it is predicted from, if that was
    /// not the one shown before it.
    compare: Option<Arc<Compare>>,
}

/// A picture as it was given, and what looking at it told.
struct Looked {
    source: Arc<Picture>,
    /// How many there were up to it, as they are shown.
    place: u64,
    pts: Duration,
    small: Arc<Small>,
    /// The same, for [`Compare`].
    promised: Promised,
    texture: Option<Texture>,
    /// How it follows from the one shown before it.
    change: Change,
    fade: Option<Fade>,
    /// Whether it becomes a key picture, and of which kind.
    key: Option<Role>,
    new_scene: bool,
}

/// What becomes of a picture: something to predict from, unless nothing is,
/// and its motion.
#[derive(Clone)]
struct Made {
    reference: Option<Arc<Reference>>,
    moves: Arc<Moves>,
}

/// A picture that others are predicted from.
struct Kept {
    /// See [`Looked`].
    place: u64,
    role: Role,
    small: Arc<Small>,
    promised: Promised,
    /// What became of it, or is becoming.
    made: Option<Made>,
}

/// A picture that is being coded, and all it takes to do so again.
struct Pending {
    source: Arc<Picture>,
    place: u64,
    /// The places of those it is predicted from, by list and the nearest
    /// first.
    references: [Vec<u64>; 2],
    /// See [`SliceHeader::earlier`] and [`SliceHeader::later`].
    kept: [Vec<(u32, bool)>; 2],
    role: Role,
    /// See [`SliceHeader::order`].
    order: i64,
    /// Whether nobody sees it who starts at the last key picture before it in
    /// the stream, as it is shown before that.
    is_lost: bool,
    pts: Duration,
    texture: Option<Texture>,
    /// How to weigh each of those in both lists of an outer picture.
    weights: Vec<Weights>,
    /// How it moves against each reference picture.
    guides: [Vec<Arc<Guide>>; 2],
    qp: f64,
    /// Whether nothing is coded, because everything else takes too many bits.
    blank: bool,
    attempt: Option<Attempt>,
}

struct Attempt {
    wave: Arc<Wave>,
    made: Made,
}

/// A picture coded once.
struct Coded {
    data: Vec<u8>,
    counts: Counts,
    canvas: Canvas,
}

/// Buffers of pictures that are done with, to use again.
#[derive(Default)]
struct Spare {
    sources: Vec<Picture>,
    references: Vec<Reference>,
    canvases: Vec<Canvas>,
}

impl Spare {
    fn keep(&mut self, Made { reference, .. }: Made) {
        self.references.extend(reference.and_then(reclaim));
    }
}

/// Most earlier pictures that one may be predicted from.
const MOST_REFERENCES: usize = 4;

/// Most later ones.
const MOST_AFTER: usize = 2;

/// How many times the price of a bit pictures have: key ones, outer ones, and
/// those of the pyramid that others need and that none does. Errors in what
/// others are built on go on in them.
const PRICES: [f64; 4] = [0.4, 0.57, 0.7, 0.9];

/// Each layer of the pyramid is coarser than the one before, as fewer pictures
/// are built on it.
const TUNING: Tuning = Tuning {
    key_finer: 4.0,
    fixed_key_finer: 3.0,
    between: &[
        Between { coarser: 2.0, usual: 0.45 },
        Between { coarser: 3.0, usual: 0.28 },
        Between { coarser: 4.0, usual: 0.15 },
    ],
    shift: 4.7,
    shift_between: 2.0,
    plain_weight: 800.0,
    repay: 1.5,
};

/// What a picture is for the rate control, see [`TUNING`].
fn for_rate(role: Role) -> rate::Role {
    match role {
        Role::Key | Role::Open => rate::Role::Key,
        Role::Outer => rate::Role::Outer,
        Role::Middle(layer) | Role::Free(layer) => rate::Role::Between(usize::from(layer) - 1),
    }
}

/// How many of the pictures right before one may be unfinished when it is
/// planned.
fn unknown_pictures(rate: RateControl) -> usize {
    match rate {
        // Each of them says a lot about the bits to come.
        RateControl::Bitrate { .. } => 3,
        _ => MOST_DEPTH - 1,
    }
}

/// How many pictures may be under way at once.
const MOST_DEPTH: usize = 8;

/// How many pictures more than are needed may be looked at before their turn
/// comes, with several threads. The one that calls the encoder then hardly ever
/// waits for it.
const LOOKED_AHEAD: usize = 3;

/// How many threads to use for pictures of this size when `wanted` are asked
/// for, see [`H265Settings::threads`].
///
/// The second result is how many pictures are under way at once. Only one is
/// if there is a buffer to watch, that is if `free` is false.
fn threads(wanted: usize, (width, height): (usize, usize), side: usize, free: bool) -> (usize, usize) {
    let (columns, rows) = (width.div_ceil(side), height.div_ceil(side));
    // The next picture follows some hundred lines behind.
    let depth = if free { MOST_DEPTH.min(1 + height / 100) } else { 1 };
    // Each row starts two blocks after the one above, so there are never more
    // under way than this.
    let most = rows.min(columns.div_ceil(2)).max(1) * depth;
    let threads = match wanted {
        0 => {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            cores.min((width * height * depth).div_ceil(LEAST_SHARE)).min(most)
        }
        wanted => wanted.min(most),
    };
    (threads, if threads > 1 { depth.min(threads + 1) } else { 1 })
}

/// So many samples are worth a thread at least.
const LEAST_SHARE: usize = 30_000;

/// The quantizer that a picture's exact one stands for.
fn nearest(qp: f64) -> u8 {
    qp.round().clamp(0.0, MAX_QP.into()) as u8
}

/// Whole coding blocks, if there can be so many.
fn coded_size(width: u32, height: u32) -> Option<(u32, u32)> {
    Some((width.checked_next_multiple_of(8)?, height.checked_next_multiple_of(8)?))
}

/// Copies a plane and repeats its last column and row up to whole blocks. What
/// lies there is never shown, and repeated samples cost the fewest bits.
fn load(plane: &mut Plane, samples: &[u8], stride: usize, width: u32, height: u32) {
    let (width, height) = (width as usize, height as usize);
    for y in 0..plane.height {
        let from = &samples[y.min(height - 1) * stride..][..width];
        let start = plane.offset(0, y as i32);
        let row = &mut plane.samples[start..][..plane.width];
        row[..width].copy_from_slice(from);
        row[width..].fill(from[width - 1]);
    }
}

impl Encoder for H265Encoder {
    fn codec(&self) -> Codec {
        Codec::H265
    }

    fn extra_data(&self) -> Vec<u8> {
        H265Encoder::extra_data(self)
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode_later(frame, false)
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode_later(frame, true)
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        Ok(std::iter::from_fn(|| self.next(true)).collect())
    }
}
