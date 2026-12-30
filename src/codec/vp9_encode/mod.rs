//! A VP9 encoder, after the "VP9 Bitstream & Decoding Process Specification",
//! version 0.6: 8-bit 4:2:0 pictures of any size, which is profile 0.
//!
//! On its way through [`Vp9Encoder`] a picture
//!
//! 1. is looked at by the threads ([`encode_common::look`]): how much of it is
//!    new, and whether a scene begins with it;
//! 2. gets its place in a group ([`group`]): the last picture of a group is coded
//!    first and stays hidden, and those between are built on both ends;
//! 3. is coded by a [`job::Job`]. Each superblock tries ways to cut it into
//!    blocks ([`decide`]) that are predicted from other pictures ([`inter`],
//!    [`search`]) or from what is around them ([`intra`]), and transforms what is
//!    left ([`transform`], [`levels`]). [`rate`] picks the quantizer, which is
//!    finer where errors are easy to see ([`segments`]);
//! 4. is filtered ([`filter`]) and written ([`syntax`], [`headers`], [`bits`]). All
//!    decisions are written down as a list of bits with the numbers of their
//!    probabilities ([`places`]) first. The probabilities themselves are only
//!    known once all of the picture has been counted.
//!
//! Costs in bits are those of the probabilities that the picture begins with
//! ([`prices`]). Everything after the prediction and the residual is the
//! decoder's own code, so what comes out here is what a decoder shows.
//!
//! [`encode_common::look`]: crate::codec::encode_common::look

mod bits;
mod decide;
mod filter;
mod group;
mod headers;
mod inter;
mod interp;
mod intra;
mod job;
mod levels;
mod measure;
mod places;
mod prices;
mod rate;
mod search;
mod segments;
mod syntax;
mod transform;
mod tries;

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytes::Bytes;

use self::decide::{Grade, Task};
use self::group::{Choice, Held, Modes, Role, Slots, Step};
use self::job::Job;
use self::prices::Prices;
use self::rate::{index_of, level_at, Rate};
use self::segments::Segments;
use self::syntax::Rules;
use self::tries::Tries;
use crate::codec::encode_common::crew::{Crew, Locker};
use crate::codec::encode_common::guide::Guide;
use crate::codec::encode_common::look::{Compare, Look, Promised};
use crate::codec::encode_common::plane::{Picture, Plane};
use crate::codec::encode_common::rate::Verdict;
use crate::codec::encode_common::scene::{Change, Small};
use crate::codec::vp9::header::{
    compound_allowed, compound_refs, CompressedHeader, FrameHeader, LoopFilter, ReferenceMode, Segmentation,
    TX_MODE_SELECT,
};
use crate::codec::vp9::mvpred::{use_prev_frame_mvs, LastFrame};
use crate::codec::vp9::probs::ProbContext;
use crate::codec::vp9::tables::{AC_QLOOKUP, SWITCHABLE};
use crate::media::{Codec, Colour, Encoder, Frame, Packet, TrackId};
use crate::Error;

/// What a bit is worth in squared errors, as a part of the square of the
/// quantizer's step.
const BIT_WORTH: f32 = 0.12;

/// The quantizer in the middle that [`encode_common::adaptive`] is asked about.
///
/// [`encode_common::adaptive`]: crate::codec::encode_common::adaptive
const MIDDLE: u8 = 26;

/// The largest quantizer of the settings.
const MAX_QUANTIZER: u8 = 63;

/// How much time to spend looking for a smaller result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    Fast,
    #[default]
    Normal,
    Slow,
}

/// What decides how large the stream becomes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateControl {
    /// The same quantizer for every picture shown when it is coded, 0 (nearly
    /// lossless) to 63 (smallest), and finer ones for those that others are built
    /// on. For comparisons.
    Quantizer(u8),
    /// The same visible quality everywhere, by a number from 0 to 63 in steps as
    /// fine as you like. Lower is better and larger; 24 to 40 is usual. With
    /// `most`, no more bits per second than that on average.
    Quality { number: f32, most: Option<u64>, limit: Option<Limit> },
    /// Bits per second over the whole stream. Hard scenes get more than easy ones.
    Bitrate { average: u64, limit: Option<Limit> },
}

/// How fast a player gets the stream, and how much it can keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limit {
    /// Bits per second.
    pub max_rate: u64,
    /// Bits.
    pub buffer: u64,
}

/// What a [`Vp9Encoder`] is asked to do.
#[derive(Debug, Clone, Copy)]
pub struct Vp9Settings {
    pub rate: RateControl,
    /// The most pictures from one key picture to the next.
    pub keyframe_interval: u32,
    /// The fewest, when a new scene begins.
    pub scene_distance: u32,
    pub effort: Effort,
    /// How many pictures make a group, 1 to 16. All of them but the last wait for
    /// it. With 1 no picture is hidden or waits for a later one. `None` leaves it
    /// to the encoder.
    pub group: Option<u8>,
    /// How many tile columns there are, as a power of two, as far as the width
    /// allows it. `None` is for up to 4, which lets most decoders use as many
    /// threads.
    pub tile_columns: Option<u8>,
    pub colour: Colour,
    /// 0 is for as many as the machine has. The stream does not depend on it.
    pub threads: usize,
}

impl Default for Vp9Settings {
    fn default() -> Self {
        Vp9Settings {
            rate: RateControl::Quality { number: 32.0, most: None, limit: None },
            keyframe_interval: 250,
            scene_distance: 0,
            effort: Effort::Normal,
            group: None,
            tile_columns: None,
            colour: Colour::default(),
            threads: 0,
        }
    }
}

/// How many pictures were coded in which way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Statistics {
    pub key_pictures: u64,
    /// Coded before their turn, and shown later.
    pub hidden_pictures: u64,
    pub other_pictures: u64,
    /// Coded once more, because the buffer was too small for them.
    pub repeated: u64,
    /// Left empty, because nothing else was small enough.
    pub blank: u64,
    /// Too large for the buffer all the same.
    pub too_large: u64,
}


/// A picture that the threads are looking at.
struct Given {
    source: Arc<Picture>,
    pts: Duration,
    force_key: bool,
    look: Arc<Look>,
    compare: Arc<Compare>,
}

/// One that is known, and waits for its turn.
struct Looked {
    source: Arc<Picture>,
    /// By the order on the screen, from 1 on.
    place: u64,
    pts: Duration,
    small: Arc<Small>,
    /// How much coarser than the picture each 16x16 samples should be, for
    /// [`segments`].
    wishes: Option<Arc<Vec<i8>>>,
    /// Against the picture before it on the screen.
    change: Change,
    key: bool,
}

/// What to do next with the pictures of a group.
enum Turn {
    Code { looked: Box<Looked>, role: Role, shown: bool },
    Show { place: u64, pts: Duration },
}

/// What the next picture has to know of the one coded before it.
struct Last {
    frame: LastFrame,
    modes: Modes,
    was_key: bool,
}

/// Encodes 8-bit 4:2:0 pictures of one size.
pub struct Vp9Encoder {
    size: (u32, u32),
    settings: Vp9Settings,
    crew: Crew,
    locker: Locker,
    track: TrackId,
    /// The most pictures of a group.
    group: usize,
    /// How many more to take in, for the threads to look at.
    ahead: usize,
    given: VecDeque<Given>,
    coming: VecDeque<Looked>,
    arranged: VecDeque<Turn>,
    /// Frames that go into the packet of the next picture that is shown.
    hidden: Vec<Vec<u8>>,
    waiting: VecDeque<(Packet, Arc<Picture>)>,
    shown: Option<(Duration, Arc<Picture>)>,
    small: Option<Promised>,
    looked: u64,
    since_key: Option<u32>,
    slots: Slots,
    contexts: [ProbContext; 4],
    last: Option<Last>,
    rate: Rate,
    /// What a decoder knows of segments, and the last map it got.
    segmentation: Option<Segmentation>,
    map: segments::Map,
    statistics: Statistics,
}

impl Vp9Encoder {
    pub fn new(width: u32, height: u32, frame_rate: (u32, u32), settings: Vp9Settings) -> Result<Self, Error> {
        let refuse = |why: String| Err(Error::Encode(format!("VP9 encoder: {why}")));
        if width == 0 || height == 0 {
            return refuse(format!("a picture of {width}x{height} has no samples"));
        }
        if width > 65536 || height > 65536 {
            return refuse(format!("{width}x{height} is larger than 65536x65536"));
        }
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return refuse(format!("{}/{} is not a frame rate", frame_rate.0, frame_rate.1));
        }
        let threads = match settings.threads {
            0 => std::thread::available_parallelism().map_or(1, |count| count.get()),
            threads => threads,
        };
        let group = group_length(&settings, frame_rate);
        let rate = Rate::new(settings.rate, frame_rate, (width, height), group)
            .map_err(|why| Error::Encode(format!("VP9 encoder: {why}")))?;
        Ok(Vp9Encoder {
            size: (width, height),
            settings,
            crew: Crew::new(threads - 1, "vp9-encode"),
            locker: Locker::default(),
            track: TrackId(0),
            group,
            ahead: if threads > 1 { 4 } else { 0 },
            given: VecDeque::new(),
            coming: VecDeque::new(),
            arranged: VecDeque::new(),
            hidden: Vec::new(),
            waiting: VecDeque::new(),
            shown: None,
            small: None,
            looked: 0,
            since_key: None,
            slots: Slots::default(),
            contexts: std::array::from_fn(|_| ProbContext::default()),
            last: None,
            rate,
            segmentation: None,
            map: segments::Map::default(),
            statistics: Statistics::default(),
        })
    }

    /// The track that the packets are for.
    pub fn set_track(&mut self, track: TrackId) {
        self.track = track;
    }

    pub fn statistics(&self) -> Statistics {
        self.statistics
    }

    /// After how many more pictures [`Encoder::encode`] gives back a packet.
    pub fn delay(&self) -> usize {
        self.group + self.ahead
    }

    /// The next packet of the pictures given so far, as if there were no more
    /// of them. `None` if all have come back.
    pub fn next_packet(&mut self) -> Option<Packet> {
        self.next(true)
    }

    fn next(&mut self, last: bool) -> Option<Packet> {
        while self.waiting.is_empty() {
            if let Some(step) = self.arranged.pop_front() {
                self.go(step);
            } else if !self.given.is_empty() && self.coming.len() < self.group {
                self.decide();
            } else if !self.coming.is_empty() && (last || self.coming.len() >= self.group || self.key_ahead().is_some()) {
                self.arrange();
            } else {
                return None;
            }
        }
        let (packet, picture) = self.waiting.pop_front()?;
        self.shown = Some((packet.pts, picture));
        Some(packet)
    }

    /// The picture a decoder shows for the last packet, with its time. All
    /// zeros before the first.
    pub fn reconstruction(&self) -> Frame {
        let blank;
        let (pts, picture) = match &self.shown {
            Some((pts, picture)) => (*pts, &**picture),
            None => {
                blank = filter::blank(self.size.0 as usize, self.size.1 as usize);
                (Duration::ZERO, &blank)
            }
        };
        let planes = filter::planes(picture);
        Frame {
            pts,
            width: self.size.0,
            height: self.size.1,
            planes: planes.map(|plane| (0..plane.height).flat_map(|y| plane.row(y)).copied().collect()),
            strides: planes.map(|plane| plane.width),
            concealed_macroblocks: 0,
        }
    }

    fn encode_later(&mut self, frame: &Frame, force_key: bool) -> Result<Vec<Packet>, Error> {
        self.take_in(frame, force_key)?;
        let due = self.outstanding() > self.delay();
        Ok(if due { self.next(false).into_iter().collect() } else { Vec::new() })
    }

    /// Pictures given whose packets have not been.
    fn outstanding(&self) -> usize {
        let arranged = self.arranged.iter().filter(|step| matches!(step, Turn::Show { .. } | Turn::Code { shown: true, .. }));
        self.given.len() + self.coming.len() + arranged.count() + self.waiting.len()
    }

    /// Takes a picture in, and lets the threads look at it.
    fn take_in(&mut self, frame: &Frame, force_key: bool) -> Result<(), Error> {
        self.check(frame)?;
        let source = Arc::new(self.load(frame));
        let whole = match (source.luma.width % 16, source.luma.height % 16) {
            (0, 0) => Arc::clone(&source),
            _ => Arc::new(in_whole_blocks(&source)),
        };
        let rows = whole.luma.height / 16;
        let desk = self.crew.desk();
        let look = Arc::new(Look::new(whole, !self.rate.is_fixed(), Arc::clone(desk)));
        let compare = Arc::new(Compare::new(look.small(), self.small.as_ref(), rows, false, Arc::clone(desk)));
        self.crew.start(&look, true);
        self.crew.start(&compare, true);
        self.small = Some(Arc::clone(look.small()));
        self.given.push_back(Given { source, pts: frame.pts, force_key, look, compare });
        Ok(())
    }

    fn check(&self, frame: &Frame) -> Result<(), Error> {
        let (width, height) = self.size;
        if (frame.width, frame.height) != (width, height) {
            return Err(Error::Encode(format!(
                "VP9 encoder: a frame of {}x{} in a stream of {width}x{height}",
                frame.width, frame.height
            )));
        }
        let (width, height) = (width as usize, height as usize);
        let half = (width.div_ceil(2), height.div_ceil(2));
        for (i, (width, height)) in [(width, height), half, half].into_iter().enumerate() {
            let (name, stride, length) = (["Y", "U", "V"][i], frame.strides[i], frame.planes[i].len());
            if stride < width {
                return Err(Error::Encode(format!(
                    "VP9 encoder: {name} stride {stride} is smaller than the width {width}"
                )));
            }
            let needed = (height - 1).checked_mul(stride).and_then(|start| start.checked_add(width));
            if needed.is_none_or(|needed| length < needed) {
                return Err(Error::Encode(format!(
                    "VP9 encoder: the {name} plane has {length} bytes, too few for {width}x{height} at stride {stride}"
                )));
            }
        }
        Ok(())
    }

    fn load(&self, frame: &Frame) -> Picture {
        let mut source = filter::blank(self.size.0 as usize, self.size.1 as usize);
        let planes = filter::planes_mut(&mut source).into_iter();
        for (plane, (samples, stride)) in planes.zip(frame.planes.iter().zip(frame.strides)) {
            copy_rows(plane, |y| &samples[y * stride..]);
        }
        source
    }

    /// Finds out what the next picture is.
    fn decide(&mut self) {
        let Some(Given { source, pts, force_key, look, compare }) = self.given.pop_front() else { return };
        self.crew.help_until(&mut self.locker, || compare.is_done());
        self.crew.drop_job(&compare);
        self.crew.drop_job(&look);
        let (_, sums) = compare.result();
        let (small, texture) = look.result();
        let change = Change::new(sums, small.samples(), self.since_key.is_some());
        let due = self.since_key.is_none_or(|count| count >= self.settings.keyframe_interval.max(1));
        let is_far = self.since_key.is_none_or(|count| count >= self.settings.scene_distance);
        let key = force_key || due || change.is_cut && is_far;
        self.since_key = if key { Some(1) } else { self.since_key.map(|count| count.saturating_add(1)) };
        self.looked += 1;
        self.coming.push_back(Looked {
            source,
            place: self.looked,
            pts,
            small,
            wishes: texture.map(|texture| Arc::new(texture.quantizers(MIDDLE.into()).iter().map(|&wish| wish as i8 - MIDDLE as i8).collect())),
            change,
            key,
        });
    }

    /// Where the next key picture is among those that are known.
    fn key_ahead(&self) -> Option<usize> {
        self.coming.iter().position(|looked| looked.key)
    }

    /// Makes a group of the next pictures.
    fn arrange(&mut self) {
        let count = match self.key_ahead() {
            Some(0) => {
                if let Some(looked) = self.coming.pop_front() {
                    self.arranged.push_back(Turn::Code { looked: Box::new(looked), role: Role::Key, shown: true });
                }
                return;
            }
            Some(count) => count,
            None => self.coming.len(),
        };
        let count = count.min(self.group);
        let mut pictures: Vec<Option<Looked>> = self.coming.drain(..count).map(Some).collect();
        let places: Vec<(u64, Duration)> = pictures.iter().flatten().map(|looked| (looked.place, looked.pts)).collect();
        for step in group::steps(count) {
            let next = match step {
                Step::Code { index, role, shown } => {
                    let Some(looked) = pictures[index].take() else { continue };
                    Turn::Code { looked: Box::new(looked), role, shown }
                }
                Step::Show(index) => Turn::Show { place: places[index].0, pts: places[index].1 },
            };
            self.arranged.push_back(next);
        }
    }

    fn go(&mut self, step: Turn) {
        match step {
            Turn::Code { looked, role, shown } => self.code(*looked, role, shown),
            Turn::Show { place, pts } => {
                let slot = self.slots.find(place).expect("kept until it is shown");
                let picture = Arc::clone(&self.slots.get(slot).expect("found just now").reference.picture);
                self.hidden.push(headers::show_existing(slot));
                self.show(pts, false, picture);
            }
        }
    }

    /// Makes a packet of the frames since the last one.
    fn show(&mut self, pts: Duration, keyframe: bool, picture: Arc<Picture>) {
        let data = Bytes::from(headers::packet(std::mem::take(&mut self.hidden)));
        self.waiting.push_back((Packet { track: self.track, pts, keyframe, data }, picture));
    }

    /// The header of a key picture. `context` says where its probabilities
    /// come from and go to.
    fn header(&self, index: u8, shown: bool, context: u8) -> FrameHeader {
        let (width, height) = self.size;
        let colour = self.settings.colour;
        let mut header = FrameHeader {
            profile: 0,
            key_frame: true,
            show_frame: shown,
            error_resilient_mode: false,
            intra_only: false,
            reset_frame_context: 0,
            bit_depth: 8,
            // 7.2.2 has its own numbers for what others call matrices.
            color_space: match colour.matrix {
                5 => 1,
                1 => 2,
                6 => 3,
                7 => 4,
                9 => 5,
                _ => 0,
            },
            color_range: colour.full_range == Some(true),
            subsampling_x: true,
            subsampling_y: true,
            refresh_frame_flags: 0xff,
            ref_frame_idx: [0; 3],
            ref_frame_sign_bias: [false; 4],
            allow_high_precision_mv: false,
            interpolation_filter: 0,
            width,
            height,
            render_width: width,
            render_height: height,
            refresh_frame_context: true,
            frame_parallel_decoding_mode: false,
            frame_context_idx: context,
            coded_frame_context_idx: context,
            loop_filter: LoopFilter {
                // A guess to begin with.
                level: (AC_QLOOKUP[usize::from(index)] / 8).min(40) as u8,
                ..LoopFilter::default()
            },
            base_q_idx: index,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
            segmentation: Segmentation::default(),
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            header_size_in_bytes: 0,
            uncompressed_size: 0,
        };
        let (least, most) = headers::tile_column_limits(header.sb64_cols() as usize);
        header.tile_cols_log2 = self.settings.tile_columns.unwrap_or(2).clamp(least, most);
        header
    }

    /// What a picture looks like next to those that it is predicted from.
    fn change(&mut self, looked: &Looked, role: Role) -> Change {
        let before = match role {
            // All that has changed since the last group counts.
            Role::Outer if !self.rate.is_fixed() => self.slots.choose(looked.place).held[0].clone(),
            _ => None,
        };
        let Some(before) = before.filter(|before| before.place + 1 < looked.place) else { return looked.change };
        let known = |small: &Arc<Small>| Arc::new(OnceLock::from(Arc::clone(small)));
        let rows = self.size.1.div_ceil(16) as usize;
        let desk = Arc::clone(self.crew.desk());
        let compare = Arc::new(Compare::new(&known(&looked.small), Some(&known(&before.small)), rows, false, desk));
        self.crew.start(&compare, true);
        self.crew.help_until(&mut self.locker, || compare.is_done());
        self.crew.drop_job(&compare);
        Change { is_cut: looked.change.is_cut, ..Change::new(compare.result().1, looked.small.samples(), true) }
    }

    fn code(&mut self, looked: Looked, role: Role, shown: bool) {
        let place = looked.place;
        let key = role == Role::Key;
        let scene = key && (looked.change.is_cut || self.last.is_none());
        let change = self.change(&looked, role);
        let mut level = self.rate.plan(change, role, scene);
        // Pictures that are quantised alike share their probabilities.
        let context = match role {
            Role::Key | Role::Outer => 0,
            Role::Middle(_) => 1,
            Role::Free(_) => 2,
        };
        if key {
            self.contexts.fill(ProbContext::default());
            self.segmentation = None;
        }
        let choice = if key { Choice::default() } else { self.slots.choose(place) };
        let probs = self.contexts[usize::from(context)].clone();
        let guide = |held: &Held| Arc::new(Guide::new(Arc::clone(&looked.small), Arc::clone(&held.small)));
        let guides = choice.held.each_ref().map(|held| held.as_deref().map(guide));
        // Blocks have to say their segment only where that pays: in pictures
        // that many others are built on.
        let wishes = looked.wishes.as_ref().filter(|_| matches!(role, Role::Key | Role::Outer));
        let mut blank = false;
        let coded = loop {
            let task = self.task(&looked.source, wishes, (index_of(level), blank), (role, shown, context), &choice, &guides);
            let after_key = self.last.as_ref().is_some_and(|last| last.was_key);
            let coded = Job::new(task, probs.clone(), after_key, self.crew.desk()).run(&self.crew, &mut self.locker);
            if blank {
                self.statistics.blank += 1;
                break coded;
            }
            match self.rate.judge(coded.data.len()) {
                Verdict::Fits => break coded,
                Verdict::Again(coarser) => level = coarser,
                Verdict::Blank => blank = true,
            }
            self.statistics.repeated += 1;
        };
        if !self.rate.finish(coded.data.len(), level_at(index_of(level)), blank) {
            self.statistics.too_large += 1;
        }
        let flags = coded.header.refresh_frame_flags;
        self.contexts[usize::from(context)] = coded.saved;
        let modes = Arc::new(coded.modes);
        if coded.header.segmentation.enabled {
            if coded.header.segmentation.update_map {
                self.map = segments::map(&modes, (coded.header.mi_rows() as usize, coded.header.mi_cols() as usize));
            }
            self.segmentation = Some(coded.header.segmentation.clone());
        }
        let frame = LastFrame { width: self.size.0, height: self.size.1, shown, intra_only: false };
        self.last = Some(Last { frame, modes: Arc::clone(&modes), was_key: key });
        let count = match (key, shown) {
            (true, _) => &mut self.statistics.key_pictures,
            (_, true) => &mut self.statistics.other_pictures,
            _ => &mut self.statistics.hidden_pictures,
        };
        *count += 1;
        self.hidden.push(coded.data);
        let picture = Arc::clone(&coded.reference.picture);
        self.slots.put(flags, Arc::new(Held { place, role, reference: coded.reference, small: looked.small, modes }));
        if shown {
            self.show(looked.pts, key, picture);
        }
    }

    /// All that the superblocks of a picture are coded from. `quantizer` is its
    /// index, and whether nothing but the smallest result counts.
    fn task(
        &self,
        source: &Arc<Picture>,
        wishes: Option<&Arc<Vec<i8>>>,
        quantizer: (u8, bool),
        (role, shown, context): (Role, bool, u8),
        choice: &Choice,
        guides: &[Option<Arc<Guide>>; 3],
    ) -> Task {
        let key = role == Role::Key;
        let (index, bit) = match quantizer {
            (index, false) => (index, BIT_WORTH),
            (_, true) => (255, 1e4),
        };
        let tries = Tries::new(self.settings.effort);
        let mut header = self.header(index, shown, context);
        if !key {
            header.key_frame = false;
            header.ref_frame_idx = choice.slots;
            header.ref_frame_sign_bias = choice.later;
            header.refresh_frame_flags =
                if matches!(role, Role::Free(_)) { 0 } else { 1 << self.slots.room(choice.place) };
            // With coarse quantizers the smallest steps are not worth their
            // bits.
            header.allow_high_precision_mv = index < 128;
            header.interpolation_filter = if tries.own_filters { SWITCHABLE } else { 0 };
        }
        let positions = (header.mi_rows() as usize, header.mi_cols() as usize);
        let segments = (!self.rate.is_fixed()).then(|| match wishes {
            Some(wishes) => Segments::told(Arc::clone(wishes), positions),
            None => Segments::kept(Arc::clone(&self.map), positions),
        });
        if segments.is_some() {
            header.segmentation = segments::header(index, wishes.is_some(), self.segmentation.as_ref());
        }
        let grade_of = |segment| Grade::new(segments::index_in(&header.segmentation, index, segment), bit);
        let last = self.last.as_ref();
        let compound = compound_allowed(choice.later);
        let held = choice.held.each_ref().map(|held| held.as_deref());
        Task {
            prices: Prices::new(&self.contexts[usize::from(context)], key),
            source: Arc::clone(source),
            grade: Grade::new(index, bit),
            grades: std::array::from_fn(grade_of),
            segments,
            tries,
            references: held.map(|held| Some(Arc::clone(&held?.reference))),
            guides: guides.clone(),
            // Key pictures are cut much finer than others.
            nearby: held.map(|held| held.filter(|held| held.role != Role::Key).map(|held| Arc::clone(&held.modes))),
            before: last.filter(|last| use_prev_frame_mvs(&header, &last.frame)).map(|last| Arc::clone(&last.modes)),
            rules: Rules {
                says: CompressedHeader {
                    tx_mode: TX_MODE_SELECT,
                    reference_mode: if compound { ReferenceMode::Select } else { ReferenceMode::Single },
                },
                compound: compound_refs(choice.later),
                mi_rows: positions.0,
                mi_cols: positions.1,
                header,
            },
        }
    }
}

/// How many pictures make a group. The hidden ones among them come in the packet
/// of the first, so a small buffer needs short groups.
fn group_length(settings: &Vp9Settings, frame_rate: (u32, u32)) -> usize {
    let wanted = settings.group.map_or(group::MOST, usize::from).clamp(1, group::MOST);
    let limit = match settings.rate {
        RateControl::Quality { limit, .. } | RateControl::Bitrate { limit, .. } => limit,
        RateControl::Quantizer(_) => None,
    };
    let Some(Limit { max_rate, buffer }) = limit else { return wanted };
    let pictures = buffer as f64 * f64::from(frame_rate.0) / f64::from(frame_rate.1) / max_rate.max(1) as f64;
    let fits = |group: &usize| rate::most_ahead(*group) as f64 * 3.0 <= pictures;
    [16, 8, 4, 2].into_iter().map(|group| wanted.min(group)).find(fits).unwrap_or(1)
}

/// Copies rows of samples into a plane, and extends it.
fn copy_rows<'a>(plane: &mut Plane, row: impl Fn(usize) -> &'a [u8]) {
    let width = plane.width;
    for y in 0..plane.height {
        let at = plane.offset(0, y as i32);
        plane.samples[at..at + width].copy_from_slice(&row(y)[..width]);
    }
    plane.extend(0..plane.height);
}

/// A copy whose sizes are multiples of 16, as those who look at it want it.
fn in_whole_blocks(source: &Picture) -> Picture {
    let round = |size: usize| size.next_multiple_of(16);
    let mut whole = Picture::new(round(source.luma.width), round(source.luma.height), 0);
    for (to, from) in filter::planes_mut(&mut whole).into_iter().zip(filter::planes(source)) {
        // The margin has the last samples again.
        copy_rows(to, |y| &from.samples[from.offset(0, y as i32)..]);
    }
    whole
}

impl Encoder for Vp9Encoder {
    fn codec(&self) -> Codec {
        Codec::Vp9
    }

    fn extra_data(&self) -> Vec<u8> {
        Vec::new()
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


