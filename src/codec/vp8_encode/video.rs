//! The encoder for video: takes pictures, gives back packets.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytes::Bytes;

use super::group::{self, Held, Role, Slots, Step};
use super::inter::{intra_prices, Common};
use super::job::{Coded, Job, Task};
use super::macroblock::{IntraPrices, Quantizer};
use super::places::{Prices, Table};
use super::rate::{self, index_of, level_at, Rate};
use super::syntax::{Deltas, Header, State};
use super::tokens::TokenPrices;
use super::tries::Tries;
use super::{filter_level, zones, Effort, MOST_FIRST, MOST_SIDE};
use crate::codec::encode_common::crew::{Crew, Locker};
use crate::codec::encode_common::guide::Guide;
use crate::codec::encode_common::look::{Compare, Look, Promised};
use crate::codec::encode_common::plane::Picture;
use crate::codec::encode_common::rate::Verdict;
use crate::codec::encode_common::scene::{Change, Small};
use crate::media::{Codec, Encoder, Frame, Packet, TrackId};
use crate::Error;

/// What a bit is worth in squared errors, as a part of the square of the
/// quantizer's step.
const BIT_WORTH: f32 = 0.28;
/// The same in pictures that few others are built on.
const WORTH_BETWEEN: f32 = 0.4;

/// The largest quantizer of the settings.
pub(super) const MAX_QUANTIZER: u8 = 63;

/// What decides how large the stream becomes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateControl {
    /// The same quantizer for every picture, 0 (nearly lossless) to 63 (smallest),
    /// and finer ones for those that others are built on. For comparisons.
    Quantizer(u8),
    /// The same visible quality everywhere, by a number from 0 to 63 in steps as
    /// fine as you like. Lower is better and larger. With `most`, no more bits per
    /// second than that on average.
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

/// What a [`Vp8Encoder`] is asked to do.
#[derive(Debug, Clone, Copy)]
pub struct Vp8Settings {
    pub rate: RateControl,
    /// The finest and the coarsest quantizer that `rate` may choose, 0 to 63. A
    /// [`Limit`] that cannot be kept otherwise goes beyond the coarsest one.
    pub quantizers: (u8, u8),
    /// The most pictures from one key picture to the next.
    pub keyframe_interval: u32,
    /// The fewest, when a new scene begins.
    pub scene_distance: u32,
    pub effort: Effort,
    /// How many pictures make a group, 1 to 16. All of them wait for the last one,
    /// which is coded first and comes in a packet of its own that shows nothing.
    /// With 1 there are no such packets and no picture waits for a later one.
    /// `None` leaves it to the encoder.
    pub group: Option<u8>,
    /// How many parts the coefficients are in, as a power of two up to 3, so that
    /// a decoder can use as many threads. `None` goes by the size of the pictures.
    pub partitions: Option<u8>,
    /// 0 is for as many as the machine has. The stream does not depend on it.
    pub threads: usize,
}

impl Default for Vp8Settings {
    fn default() -> Self {
        Vp8Settings {
            rate: RateControl::Quality { number: 32.0, most: None, limit: None },
            quantizers: (0, MAX_QUANTIZER),
            keyframe_interval: 250,
            scene_distance: 0,
            effort: Effort::Normal,
            group: None,
            partitions: None,
            threads: 0,
        }
    }
}

/// How many pictures were coded in which way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Statistics {
    pub key_pictures: u64,
    /// Coded before their turn, and once more when they are shown.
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
    /// Against the picture before it on the screen.
    change: Change,
    key: bool,
    /// Which macroblocks should be finer than others, if any.
    map: Option<zones::Map>,
}

/// Encodes 8-bit 4:2:0 pictures of one size.
pub struct Vp8Encoder {
    size: (u32, u32),
    settings: Vp8Settings,
    crew: Crew,
    locker: Locker,
    track: TrackId,
    /// The most pictures of a group.
    group: usize,
    /// How many more to take in, for the threads to look at.
    ahead: usize,
    given: VecDeque<Given>,
    coming: VecDeque<Looked>,
    arranged: VecDeque<(Arc<Looked>, Step)>,
    waiting: VecDeque<(Packet, Arc<Picture>)>,
    shown: Option<(Duration, Arc<Picture>)>,
    small: Option<Promised>,
    looked: u64,
    since_key: Option<u32>,
    slots: Slots,
    state: State,
    /// By how much the best level of the loop filter was off from what one expects from
    /// the quantizer, in the last picture of each kind.
    levels: [Option<i32>; 3],
    /// The probabilities that the last picture of each kind had.
    tables: [Table; 3],
    /// The segments that were told last, if there has been a map since the last key
    /// picture.
    map: Option<zones::Map>,
    rate: Rate,
    statistics: Statistics,
    /// The most bytes there can be before the coefficients. Only tests have less.
    most_first: usize,
}

impl Vp8Encoder {
    pub fn new(width: u32, height: u32, frame_rate: (u32, u32), settings: Vp8Settings) -> Result<Self, Error> {
        let refuse = |why: String| Err(Error::Encode(format!("VP8 encoder: {why}")));
        if width == 0 || height == 0 {
            return refuse(format!("a picture of {width}x{height} has no samples"));
        }
        if width as usize > MOST_SIDE || height as usize > MOST_SIDE {
            return refuse(format!("{width}x{height} is larger than {MOST_SIDE}x{MOST_SIDE}"));
        }
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return refuse(format!("{}/{} is not a frame rate", frame_rate.0, frame_rate.1));
        }
        let (finest, coarsest) = settings.quantizers;
        if finest > coarsest || coarsest > MAX_QUANTIZER {
            return refuse(format!("quantizers from {finest} to {coarsest} are not within 0 to {MAX_QUANTIZER}"));
        }
        let threads = match settings.threads {
            0 => std::thread::available_parallelism().map_or(1, |count| count.get()),
            threads => threads,
        };
        let group = group_length(&settings, frame_rate);
        let rate = Rate::new(settings.rate, frame_rate, (width, height), group)
            .map_err(|why| Error::Encode(format!("VP8 encoder: {why}")))?;
        Ok(Vp8Encoder {
            size: (width, height),
            settings,
            crew: Crew::new(threads - 1, "vp8-encode"),
            locker: Locker::default(),
            track: TrackId(0),
            group,
            ahead: if threads > 1 { 4 } else { 0 },
            given: VecDeque::new(),
            coming: VecDeque::new(),
            arranged: VecDeque::new(),
            waiting: VecDeque::new(),
            shown: None,
            small: None,
            looked: 0,
            since_key: None,
            slots: Slots::default(),
            state: State::default(),
            levels: Default::default(),
            tables: Default::default(),
            map: None,
            rate,
            statistics: Statistics::default(),
            most_first: MOST_FIRST,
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

    /// The next packet of the pictures given so far, as if there were no more of
    /// them. `None` if all have come back.
    pub fn next_packet(&mut self) -> Option<Packet> {
        self.next(true)
    }

    fn next(&mut self, last: bool) -> Option<Packet> {
        while self.waiting.is_empty() {
            if let Some((looked, step)) = self.arranged.pop_front() {
                self.code(&looked, &step);
            } else if !self.given.is_empty() && self.coming.len() < self.group {
                self.decide();
            } else if !self.coming.is_empty() && (last || self.coming.len() >= self.group || self.key_ahead().is_some()) {
                self.arrange();
            } else {
                return None;
            }
        }
        let (packet, picture) = self.waiting.pop_front()?;
        if is_shown(&packet) {
            self.shown = Some((packet.pts, picture));
        }
        Some(packet)
    }

    /// The picture a decoder shows after the last packet, with its time. All zeros
    /// before the first.
    pub fn reconstruction(&self) -> Frame {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let half = (width.div_ceil(2), height.div_ceil(2));
        let sizes = [(width, height), half, half];
        let (pts, planes) = match &self.shown {
            Some((pts, picture)) => {
                let planes = super::filter::planes(picture);
                let cut = |i: usize| (0..sizes[i].1).flat_map(|y| &planes[i].row(y)[..sizes[i].0]).copied().collect();
                (*pts, [0, 1, 2].map(cut))
            }
            None => (Duration::ZERO, sizes.map(|(width, height)| vec![0; width * height])),
        };
        let strides = sizes.map(|(width, _)| width);
        Frame { pts, width: self.size.0, height: self.size.1, planes, strides, concealed_macroblocks: 0 }
    }

    fn encode_later(&mut self, frame: &Frame, force_key: bool) -> Result<Vec<Packet>, Error> {
        self.take_in(frame, force_key)?;
        let mut packets = Vec::new();
        // A packet that shows nothing comes with the next one that does.
        while self.outstanding() > self.delay() {
            let Some(packet) = self.next(false) else { break };
            packets.push(packet);
        }
        Ok(packets)
    }

    /// Pictures given whose packets have not been.
    fn outstanding(&self) -> usize {
        let arranged = self.arranged.iter().filter(|(_, step)| step.is_shown);
        let waiting = self.waiting.iter().filter(|(packet, _)| is_shown(packet));
        self.given.len() + self.coming.len() + arranged.count() + waiting.count()
    }

    /// Takes a picture in, and lets the threads look at it.
    fn take_in(&mut self, frame: &Frame, force_key: bool) -> Result<(), Error> {
        self.check(frame)?;
        let source = Arc::new(self.load(frame));
        let rows = source.luma.height / 16;
        let desk = self.crew.desk();
        let look = Arc::new(Look::new(Arc::clone(&source), !self.rate.is_fixed(), Arc::clone(desk)));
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
                "VP8 encoder: a frame of {}x{} in a stream of {width}x{height}",
                frame.width, frame.height
            )));
        }
        let (width, height) = (width as usize, height as usize);
        let half = (width.div_ceil(2), height.div_ceil(2));
        for (i, (width, height)) in [(width, height), half, half].into_iter().enumerate() {
            let (name, stride, length) = (["Y", "U", "V"][i], frame.strides[i], frame.planes[i].len());
            if stride < width {
                return Err(Error::Encode(format!(
                    "VP8 encoder: {name} stride {stride} is smaller than the width {width}"
                )));
            }
            let needed = (height - 1).checked_mul(stride).and_then(|start| start.checked_add(width));
            if needed.is_none_or(|needed| length < needed) {
                return Err(Error::Encode(format!(
                    "VP8 encoder: the {name} plane has {length} bytes, too few for {width}x{height} at stride {stride}"
                )));
            }
        }
        Ok(())
    }

    /// The picture in whole macroblocks. What is added at its ends are the samples
    /// next to it.
    fn load(&self, frame: &Frame) -> Picture {
        let (columns, rows) = self.macroblocks();
        let mut source = Picture::new(16 * columns, 16 * rows, 0);
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let sizes = [(width, height), (width.div_ceil(2), height.div_ceil(2))];
        for (i, plane) in super::filter::planes_mut(&mut source).into_iter().enumerate() {
            let (width, height) = sizes[i.min(1)];
            for (y, line) in plane.samples.chunks_exact_mut(plane.stride).enumerate() {
                let row = &frame.planes[i][y.min(height - 1) * frame.strides[i]..][..width];
                line[..width].copy_from_slice(row);
                line[width..].fill(row[width - 1]);
            }
        }
        source
    }

    fn macroblocks(&self) -> (usize, usize) {
        (self.size.0.div_ceil(16) as usize, self.size.1.div_ceil(16) as usize)
    }

    /// Finds out what the next picture is.
    fn decide(&mut self) {
        let Some(Given { source, pts, force_key, look, compare }) = self.given.pop_front() else { return };
        self.crew.help_until(&mut self.locker, || compare.is_done());
        self.crew.drop_job(&compare);
        self.crew.drop_job(&look);
        let (_, sums) = compare.result();
        let (small, texture) = look.result();
        let map = texture.as_ref().map(zones::map);
        let change = Change::new(sums, small.samples(), self.since_key.is_some());
        let due = self.since_key.is_none_or(|count| count >= self.settings.keyframe_interval.max(1));
        let is_far = self.since_key.is_none_or(|count| count >= self.settings.scene_distance);
        let key = force_key || due || change.is_cut && is_far;
        self.since_key = if key { Some(1) } else { self.since_key.map(|count| count.saturating_add(1)) };
        self.looked += 1;
        self.coming.push_back(Looked { source, place: self.looked, pts, small, change, key, map });
    }

    /// Where the next key picture is among those that are known.
    fn key_ahead(&self) -> Option<usize> {
        self.coming.iter().position(|looked| looked.key)
    }

    /// Makes a group of the next pictures.
    fn arrange(&mut self) {
        let count = match self.key_ahead() {
            Some(0) => {
                self.arranged.extend(self.coming.pop_front().map(|looked| (Arc::new(looked), group::KEY)));
                return;
            }
            Some(count) => count,
            None => self.coming.len(),
        };
        let pictures: Vec<_> = self.coming.drain(..count.min(self.group)).map(Arc::new).collect();
        self.arranged.extend(group::steps(pictures.len()).into_iter().map(|step| (Arc::clone(&pictures[step.index]), step)));
    }

    /// What a picture looks like next to those that it is predicted from.
    fn change(&mut self, looked: &Looked, role: Role) -> Change {
        let before = match role {
            // All that has changed since the last group counts.
            Role::Outer if !self.rate.is_fixed() => self.slots.0[0].clone(),
            _ => None,
        };
        let Some(before) = before.filter(|before| before.place + 1 < looked.place) else { return looked.change };
        Change { is_cut: looked.change.is_cut, ..self.apart(&looked.small, &before.small) }
    }

    /// Compares two pictures that need not follow each other.
    fn apart(&mut self, now: &Arc<Small>, before: &Arc<Small>) -> Change {
        let known = |small: &Arc<Small>| Arc::new(OnceLock::from(Arc::clone(small)));
        let rows = self.macroblocks().1;
        let desk = Arc::clone(self.crew.desk());
        let compare = Arc::new(Compare::new(&known(now), Some(&known(before)), rows, false, desk));
        self.crew.start(&compare, true);
        self.crew.help_until(&mut self.locker, || compare.is_done());
        self.crew.drop_job(&compare);
        Change::new(compare.result().1, now.samples(), true)
    }

    fn code(&mut self, looked: &Looked, step: &Step) {
        let role = step.role;
        let key = role == Role::Key;
        let scene = key && (looked.change.is_cut || self.slots.0[0].is_none());
        let mut level = match (role, &self.slots.0[2]) {
            // As fine as the picture that is there.
            (Role::Echo, Some(altref)) => altref.level,
            _ => {
                let change = self.change(looked, role);
                let level = self.rate.plan(change, role, scene);
                let (finest, coarsest) = self.settings.quantizers;
                let bound = |quantizer: u8| rate::level_of_number(quantizer.into());
                if self.rate.is_fixed() { level } else { level.clamp(bound(finest), bound(coarsest)) }
            }
        };
        if key {
            self.slots = Slots::default();
            self.state = State::default();
            self.map = None;
        }
        let guide = |held: &Arc<Held>| Arc::new(Guide::new(Arc::clone(&looked.small), Arc::clone(&held.small)));
        let mut guides = self.slots.different().map(|held| held.map(guide));
        if !Tries::new(self.settings.effort).golden_guide {
            guides[1] = None;
        }
        let (mut blank, mut thrift) = (false, 0);
        let coded = loop {
            let task = self.task(looked, step, (index_of(level), blank, thrift), &guides);
            let coded = Job::new(task, self.crew.desk()).run(&self.crew, &mut self.locker);
            if coded.first > self.most_first && thrift < 2 {
                thrift += 1;
                continue;
            }
            if blank || role == Role::Echo {
                self.statistics.blank += u64::from(blank);
                break coded;
            }
            match self.rate.judge(coded.data.len()) {
                Verdict::Fits => break coded,
                Verdict::Again(coarser) => level = coarser,
                Verdict::Blank => blank = true,
            }
            self.statistics.repeated += 1;
        };
        if role == Role::Echo {
            self.rate.pass_on(coded.data.len());
        } else if !self.rate.finish(coded.data.len(), level_at(index_of(level)), blank) {
            self.statistics.too_large += 1;
        }
        *match (key, step.is_shown) {
            (true, _) => &mut self.statistics.key_pictures,
            (_, true) => &mut self.statistics.other_pictures,
            _ => &mut self.statistics.hidden_pictures,
        } += 1;
        let Coded { data, picture, header, state, table, best_level, .. } = coded;
        // Key pictures have nothing in common with the others here.
        if let Some(best) = best_level.filter(|_| !blank && !key) {
            self.levels[class(role)] = Some(i32::from(best) - filter_level(index_of(level)));
        }
        self.state = state;
        if header.has_map {
            self.map = Self::told(looked, role).cloned();
        }
        self.tables[class(role)] = table;
        let held = Held { place: looked.place, picture: Arc::clone(&picture), small: Arc::clone(&looked.small), level };
        self.slots.put(step, &Arc::new(held));
        // A packet that shows nothing has the time of the next one that does.
        let pts = match (step.is_shown, self.arranged.front()) {
            (false, Some((next, _))) => next.pts,
            _ => looked.pts,
        };
        let packet = Packet { track: self.track, pts, keyframe: key, data: Bytes::from(data) };
        self.waiting.push_back((packet, picture));
    }

    /// The map that a picture tells: it pays in those that others are built on.
    fn told(looked: &Looked, role: Role) -> Option<&zones::Map> {
        looked.map.as_ref().filter(|_| matches!(role, Role::Key | Role::Outer))
    }

    /// All that the macroblocks of a picture are coded from. `quantizer` is its
    /// index, whether nothing but the smallest result counts, and how much is saved
    /// on saying how macroblocks are predicted.
    fn task(&self, looked: &Looked, step: &Step, quantizer: (u8, bool, u8), guides: &[Option<Arc<Guide>>; 3]) -> Task {
        let key = step.role == Role::Key;
        let (index, worth) = match quantizer {
            (index, false, _) if step.role == Role::Between => (index, WORTH_BETWEEN),
            (index, false, _) => (index, BIT_WORTH),
            (_, true, _) => (127, 1e4),
        };
        let size = self.macroblocks();
        let references = self.slots.different();
        let is_later = |held: &Option<Arc<Held>>| held.as_ref().is_some_and(|held| held.place > looked.place);
        let turned = [is_later(&self.slots.0[1]), is_later(&self.slots.0[2])];
        let told = Self::told(looked, step.role);
        let segments = told.or(self.map.as_ref()).cloned();
        let extras = segments.is_some().then(|| {
            zones::extras(index, self.map.is_some().then_some(self.state.extras), filter_level)
        });
        let indices = extras.map_or([index; 4], |extras| zones::quantizers(index, &extras));
        let mut tries = Tries::new(self.settings.effort).thrifty(quantizer.2);
        // A picture that is only shown has been coded and filtered.
        let off = match step.role {
            Role::Echo => Some(-filter_level(index)),
            Role::Key => None,
            _ => self.levels[class(step.role)].filter(|_| !tries.seek_level),
        };
        if step.role == Role::Echo {
            (tries.still, tries.is_echo) = (Some(3), true);
        }
        let header = Header {
            key: key.then_some((self.size.0 as u16, self.size.1 as u16)),
            is_shown: step.is_shown,
            extras,
            has_map: told.is_some(),
            level: (filter_level(index) + off.unwrap_or(0)).clamp(0, 63) as u8,
            sharpness: 0,
            deltas: Deltas::default(),
            partitions: self.settings.partitions.unwrap_or(partitions_for(size.1)).min(3),
            quantizer: index,
            golden: step.golden,
            altref: step.altref,
            is_last: step.is_last,
            turned,
            is_kept: true,
        };
        let table = self.state.table.with_own(&self.tables[class(step.role)]);
        let prices = Prices::new(&table);
        Task {
            common: Common {
                size,
                references: references.map(|held| held.map(|held| Arc::clone(&held.picture))),
                guides: guides.clone(),
                turned: [false, false, turned[0], turned[1]],
                tokens: TokenPrices::new(&self.state.tokens),
                intra: if key { IntraPrices::default() } else { intra_prices(&prices) },
                prices,
                tries,
            },
            header,
            state: self.state.clone(),
            source: Arc::clone(&looked.source),
            quantizers: indices.map(|index| Quantizer::with_worth(index, worth)),
            segments,
            is_level_known: off.is_some(),
        }
    }
}

/// Which pictures are alike in what they are predicted from.
fn class(role: Role) -> usize {
    match role {
        Role::Key | Role::Outer => 0,
        Role::Between => 1,
        Role::Echo => 2,
    }
}

/// Whether a packet has a picture for the screen (9.1).
fn is_shown(packet: &Packet) -> bool {
    packet.data.first().is_some_and(|byte| byte >> 4 & 1 == 1)
}

/// As many parts for the coefficients as a decoder can use threads for, as a power
/// of two, for so many rows of macroblocks. Each takes some three bytes.
fn partitions_for(rows: usize) -> u8 {
    match rows {
        0..16 => 0,
        16..32 => 1,
        32..60 => 2,
        _ => 3,
    }
}

/// How many average pictures a buffer has to have room for if there are to be hidden
/// ones. In smaller ones those that others are built on have to be so coarse that all
/// of them suffer.
const LEAST_BUFFER: f64 = 6.0;

/// How many pictures make a group.
fn group_length(settings: &Vp8Settings, frame_rate: (u32, u32)) -> usize {
    let wanted = settings.group.map_or(group::USUAL, usize::from).clamp(1, group::MOST);
    let limit = match settings.rate {
        RateControl::Quality { limit, .. } | RateControl::Bitrate { limit, .. } => limit,
        RateControl::Quantizer(_) => None,
    };
    let Some(Limit { max_rate, buffer }) = limit else { return wanted };
    let pictures = buffer as f64 * f64::from(frame_rate.0) / f64::from(frame_rate.1) / max_rate.max(1) as f64;
    if pictures >= LEAST_BUFFER { wanted } else { 1 }
}

impl Encoder for Vp8Encoder {
    fn codec(&self) -> Codec {
        Codec::Vp8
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

#[cfg(test)]
mod tests {
    use super::*;

    /// There is an end to how much may be said before the coefficients (9.1). Real
    /// pictures are far from it, so here it is lower.
    #[test]
    fn less_is_said_where_there_is_no_room() {
        let (width, height) = (160, 96);
        let mut noise = 1u32;
        let mut plane = |size: u32| -> Vec<u8> {
            let mut next = || {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (noise >> 24) as u8
            };
            (0..size).map(|_| next()).collect()
        };
        let clip: Vec<Frame> = (0..6)
            .map(|index| Frame {
                pts: Duration::from_millis(40 * index),
                width,
                height,
                planes: [plane(width * height), plane(width * height / 4), plane(width * height / 4)],
                strides: [160, 80, 80],
                concealed_macroblocks: 0,
            })
            .collect();
        let settings = Vp8Settings { rate: RateControl::Quantizer(4), threads: 1, ..Vp8Settings::default() };
        let first_parts = |most: usize| -> Vec<usize> {
            let mut encoder = Vp8Encoder::new(width, height, (25, 1), settings).expect("good settings");
            encoder.most_first = most;
            let mut packets: Vec<Packet> = clip.iter().flat_map(|frame| encoder.encode(frame).expect("good input")).collect();
            packets.extend(encoder.flush().expect("the rest"));
            let mut decoder = crate::codec::vp8::Vp8Decoder::new();
            packets.iter().for_each(|packet| assert!(decoder.decode(&packet.data).is_ok()));
            // The size is what is above the lowest five of the first 24 bits.
            let size = |data: &[u8]| usize::from(data[0] >> 5) | usize::from(data[1]) << 3 | usize::from(data[2]) << 11;
            packets.iter().map(|packet| size(&packet.data)).collect()
        };
        let (free, bound) = (first_parts(MOST_FIRST), first_parts(560));
        assert!(free.iter().max() > Some(&900), "{free:?}");
        assert!(bound.iter().all(|&size| size <= 560), "{bound:?}");
    }
}
