//! An encoder for MPEG-2 video (ITU-T H.262) and MPEG-1 video (ISO/IEC
//! 11172-2): DVDs, television, and old players.
//!
//! - [`shot`]: coding one picture, with several threads.
//! - [`row`]: how each macroblock is predicted, what remains of it, and the bits
//!   for that.
//! - [`search`]: where a block comes from.
//! - [`predict`]: the samples from there.
//! - [`blocks`]: from samples to levels and back.
//! - [`codes`]: from all of that to bits.
//! - [`headers`]: what is in front of a stream, a group and a picture.
//! - [`pace`]: the scale of each picture for a bit rate.
//!
//! What a decoder makes of the stream is computed with the inverse transform of
//! the decoder next door. Decoders of other programs round some samples the other
//! way, which the standard allows.

mod blocks;
mod codes;
mod headers;
mod pace;
mod predict;
mod row;
mod search;
mod shot;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

pub use self::headers::FrameRate;
use self::headers::{Opening, Stream};
use self::pace::{Outcome, Pace, Planned, Scales, Sends, COARSEST};
use self::row::{intra_codes_pay, RuleBook, Tools};
use self::search::{Vector, MARGIN};
use self::shot::{Anchor, Plan, Shelf, Shot};
use crate::codec::encode_common::adaptive::Texture;
use crate::codec::encode_common::crew::{Crew, Locker};
use crate::codec::encode_common::look::{Compare, Look, Promised};
use crate::codec::encode_common::plane::{Picture, Plane};
pub use crate::codec::encode_common::rate::Limit;
use crate::codec::encode_common::rate::Role;
use crate::codec::encode_common::scene::Change;
use crate::codec::h264::scan::Scan;
use crate::codec::mpeg2::header::{Matrices, PictureKind};
use crate::media::{Codec, Colour, Encoder, Frame, Packet, PixelAspect, TrackId};
use crate::Error;

/// What decides how large the stream becomes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rate {
    /// The same scale for every P picture, 1 (best) to 31 (smallest). That of key
    /// pictures is a little finer, and that of B pictures coarser.
    Scale(u8),
    /// Bits per second over the whole stream. Unless
    /// [`Mpeg2Settings::has_even_scale`] says otherwise, smooth and dark parts of
    /// a picture have finer scales than busy ones.
    Average { bits: u64, limit: Option<Limit> },
}

#[derive(Debug, Clone)]
pub struct Mpeg2Settings {
    /// Whether to write MPEG-1.
    pub is_mpeg1: bool,
    pub rate: Rate,
    /// Whether all macroblocks of a picture have the same scale at a bit rate too.
    /// It is better by PSNR and worse to look at.
    pub has_even_scale: bool,
    /// Whether the stream takes the highest rate of its limit all the time. Zeros
    /// fill it up where the pictures take less.
    pub has_constant_rate: bool,
    /// At least every so many pictures one can be decoded without the others.
    pub keyframe_interval: u32,
    /// Most B pictures in a row. There are fewer of them where the pictures change
    /// a lot.
    pub b_pictures: u8,
    /// Whether every group of pictures can be decoded without the one before it.
    /// Otherwise the B pictures that are shown before its first picture need that.
    pub has_closed_groups: bool,
    /// How many threads to use, the calling one included: 0 for as many as there
    /// are cores. The stream is the same for any number.
    pub threads: usize,
    pub pixel_aspect: PixelAspect,
    pub colour: Colour,
    /// Which field of a frame is shown first, for pictures of interlaced video.
    /// Every macroblock can use the fields apart then. Not in MPEG-1.
    pub scan: Scan,
    /// Whether the chroma planes have as many lines as luma: 4:2:2, for studios.
    /// Frames are 4:2:0 otherwise. Not in MPEG-1.
    pub is_422: bool,
    /// How many bits the DC of intra blocks has more than 8, 2 at most. `None`
    /// takes what goes with the scale. MPEG-1 has none.
    pub dc_precision: Option<u8>,
    /// Keeps the pictures as a decoder has them, for
    /// [`Mpeg2Encoder::take_pictures`].
    pub keeps_pictures: bool,
}

impl Default for Mpeg2Settings {
    fn default() -> Self {
        Self {
            is_mpeg1: false,
            rate: Rate::Scale(4),
            has_even_scale: false,
            has_constant_rate: false,
            keyframe_interval: 12,
            b_pictures: 0,
            has_closed_groups: false,
            threads: 1,
            pixel_aspect: PixelAspect::SQUARE,
            colour: Colour::default(),
            scan: Scan::Progressive,
            is_422: false,
            dc_precision: None,
            keeps_pictures: false,
        }
    }
}

/// The largest difference between two pictures so many pictures apart that others
/// between them still pay for, as a part of the difference between neighbouring
/// samples. If they are further apart than they should be, the later one is
/// predicted badly.
const LARGEST_CHANGE: [f32; 5] = [f32::MAX, f32::MAX, 0.75, 0.52, 0.46];

pub struct Mpeg2Encoder {
    stream: Stream,
    settings: Mpeg2Settings,
    matrices: Matrices,
    /// For a bit rate.
    pace: Option<Pace>,
    crew: Crew,
    locker: Locker,
    /// The small copy of the last picture that was given.
    small: Option<Promised>,
    /// That of the last picture that others are predicted from.
    last_small: Option<Promised>,
    /// How many pictures were given, and the number of the last key picture.
    given: u64,
    key: Option<u64>,
    /// The number of the first picture of the group, in the order they are shown.
    group: u64,
    /// Pictures that wait until it is known what they become.
    waiting: Vec<Given>,
    /// The last picture that others are predicted from, and its number.
    last: Option<(Arc<Anchor>, u64)>,
    /// The code of its scale.
    last_code: u32,
    /// The largest parts of a vector in the last P picture.
    longest: Vector,
    /// B pictures that the threads are at.
    under_way: Vec<Started>,
    packets: VecDeque<Packet>,
    track: TrackId,
    pictures: Vec<Frame>,
    too_large: u64,
    /// The last pictures that others are predicted from, and those that were
    /// given. The memory of one that nothing else needs any more is used again.
    anchors: Vec<Arc<Anchor>>,
    sources: Vec<Arc<Picture>>,
    shelf: Shelf,
}

/// A picture as it was given.
struct Given {
    source: Arc<Picture>,
    pts: Duration,
    /// Its place in time, in pictures.
    number: u64,
    is_key: bool,
    /// Whether that is because of a new scene.
    is_cut: bool,
    small: Option<Promised>,
    /// Where errors are easy to see in it.
    texture: Option<Arc<Texture>>,
    /// How different it is from the one before it, and from the last one that
    /// others are predicted from.
    change: Option<Change>,
    far: Option<Change>,
}

/// A picture that is being coded.
struct Started {
    shot: Arc<Shot>,
    pts: Duration,
    planned: Option<Planned>,
    texture: Option<Arc<Texture>>,
    /// The headers of the stream and the group, if it begins one.
    front: Vec<u8>,
}

impl Mpeg2Encoder {
    /// For pictures of this size, so many of them in so many seconds. Only some
    /// rates can be said in the stream, see [`FrameRate`].
    pub fn new(
        width: u32,
        height: u32,
        frame_rate: (u32, u32),
        settings: Mpeg2Settings,
    ) -> Result<Self, Error> {
        let name = if settings.is_mpeg1 { "MPEG-1" } else { "MPEG-2" };
        let wrong = |text: String| Err(Error::Encode(format!("{name} encoder: {text}")));
        let largest = if settings.is_mpeg1 { 4095 } else { 16383 };
        // Half of the header's field may not be 0.
        let fits = |size: u32| size <= largest && !size.is_multiple_of(4096);
        if !fits(width) || !fits(height) || settings.is_mpeg1 && height > 16 * 175 {
            return wrong(format!("the size {width}x{height} has no place in a stream"));
        }
        let Some(rate) = FrameRate::exactly(frame_rate, settings.is_mpeg1) else {
            let (pictures, seconds) = FrameRate::nearest(frame_rate, settings.is_mpeg1);
            return wrong(format!(
                "{} pictures in {} s have no place in a stream, the nearest rate is {pictures} in {seconds} s",
                frame_rate.0, frame_rate.1
            ));
        };
        if settings.is_mpeg1 && (settings.is_422 || settings.scan != Scan::Progressive) {
            return wrong("neither fields nor 4:2:2 have a place in a stream".into());
        }
        if settings.has_constant_rate && !matches!(settings.rate, Rate::Average { limit: Some(_), .. }) {
            return wrong("a constant rate needs a limit that it keeps to".into());
        }
        let macroblocks = (width.div_ceil(16) * height.div_ceil(16)) as usize;
        let (pace, limit) = match settings.rate {
            Rate::Scale(scale) if !(1..=COARSEST).contains(&scale.into()) => {
                return wrong(format!("a scale of {scale} is not between 1 and {COARSEST}"));
            }
            Rate::Scale(_) => (None, None),
            Rate::Average { bits, limit } => {
                // Rounding may take the limit a little below the mean.
                let is_enough = limit.is_none_or(|limit| bits <= limit.max_rate);
                let limit = limit.map(Stream::limit);
                let bits = limit.filter(|_| is_enough).map_or(bits, |limit| bits.min(limit.max_rate));
                let is_constant = settings.has_constant_rate;
                let scales = Scales { are_fine: !settings.is_mpeg1 };
                let between = settings.b_pictures.into();
                match Pace::new(bits, limit, is_constant, frame_rate, macroblocks, between, scales) {
                    Ok(pace) => (Some(pace), limit),
                    Err(text) => return wrong(text),
                }
            }
        };
        let stream = Stream {
            is_mpeg1: settings.is_mpeg1,
            width,
            height,
            rate,
            pixel_aspect: settings.pixel_aspect,
            colour: settings.colour,
            is_422: settings.is_422,
            scan: settings.scan,
            limit,
        };
        Ok(Self {
            stream,
            matrices: Matrices::default(),
            crew: Crew::new(threads(settings.threads, macroblocks) - 1, "mpeg2-encode"),
            settings,
            pace,
            locker: Locker::default(),
            small: None,
            last_small: None,
            given: 0,
            key: None,
            group: 0,
            waiting: Vec::new(),
            last: None,
            last_code: COARSEST,
            longest: [0; 2],
            under_way: Vec::new(),
            packets: VecDeque::new(),
            track: TrackId(0),
            pictures: Vec::new(),
            too_large: 0,
            anchors: Vec::new(),
            sources: Vec::new(),
            shelf: Shelf::default(),
        })
    }

    /// The track number its packets carry; 0 unless set.
    pub fn set_track(&mut self, track: TrackId) {
        self.track = track;
    }

    /// The pictures so far as a decoder has them, in the order of the packets.
    /// There are none unless [`Mpeg2Settings::keeps_pictures`] is set.
    pub fn take_pictures(&mut self) -> Vec<Frame> {
        std::mem::take(&mut self.pictures)
    }

    /// How many pictures so far come too late for a player with the buffer of the
    /// limit, though next to nothing is left of them.
    pub fn too_large(&self) -> u64 {
        self.too_large
    }

    fn take_in(&mut self, frame: &Frame, force_key: bool) -> Result<(), Error> {
        if (frame.width, frame.height) != (self.stream.width, self.stream.height) {
            return Err(Error::Encode(format!(
                "MPEG-2 encoder: a picture of {}x{} instead of {}x{}",
                frame.width, frame.height, self.stream.width, self.stream.height
            )));
        }
        let (width, lines) = self.chroma_size();
        let has_all = |plane: usize| {
            let stride = frame.strides[plane];
            stride >= width && frame.planes[plane].len() >= stride * (lines - 1) + width
        };
        if !has_all(1) || !has_all(2) {
            return Err(Error::Encode(format!("MPEG-2 encoder: a picture without {lines} lines of chroma")));
        }
        let source = self.load(frame);
        let number = self.given;
        self.given += 1;
        // At a fixed scale without B pictures it is early enough to see how much of
        // a picture could be predicted once it is coded.
        let has_look = self.settings.b_pictures > 0 || self.pace.is_some();
        let (small, texture) = if has_look { self.look(&source) } else { (None, None) };
        let change = small.as_ref().map(|small| self.compare(small, self.small.clone()));
        let mut is_cut = change.is_some_and(|change| change.is_cut);
        if is_cut {
            self.code_waiting();
            is_cut = self.is_new(&source);
        }
        let mut far = change;
        let is_due = self.key.is_none_or(|key| number - key >= u64::from(self.settings.keyframe_interval));
        let is_key = force_key || is_due || is_cut;
        if force_key || is_cut || is_key && self.settings.has_closed_groups {
            // Nothing before a key picture needs it.
            self.code_waiting();
        } else if let Some(small) = small.as_ref().filter(|_| !self.waiting.is_empty()) {
            let change = self.compare(small, self.last_small.clone());
            let distance = self.waiting.len() + 1;
            far = Some(change);
            if change.inter > change.intra * LARGEST_CHANGE[distance.min(LARGEST_CHANGE.len() - 1)] {
                self.code_waiting();
                far = Some(self.compare(small, self.last_small.clone()));
            }
        }
        if is_key {
            self.key = Some(number);
        }
        self.small.clone_from(&small);
        self.waiting.push(Given { source, pts: frame.pts, number, is_key, is_cut, small, texture, change, far });
        if is_key || self.waiting.len() > usize::from(self.settings.b_pictures) {
            self.code_waiting();
        }
        Ok(())
    }

    /// Whether a picture has as little to do with the one before as it seems. Fast
    /// movement looks like a new scene in small copies, and a key picture is a
    /// waste then. So the picture is coded once for a try.
    fn is_new(&mut self, source: &Arc<Picture>) -> bool {
        let Some((before, _)) = self.last.clone() else { return true };
        let kind = PictureKind::Predicted;
        let scales = self.scales();
        let opening = Opening {
            kind,
            number: 0,
            delay: 0,
            code: self.last_code,
            has_fine_scales: scales.are_fine,
            f_code: [self.f_code(); 2],
        };
        let tools = self.tools(source, kind, scales.of(self.last_code));
        let shot = self.shoot(Plan {
            source: Arc::clone(source),
            opening,
            tools,
            rules: self.rules(&opening, tools, &[]),
            codes: Vec::new(),
            before: Some(before),
            after: None,
            times: [1; 2],
            keeps_samples: false,
        });
        self.wait_for(&shot);
        shot.is_cut()
    }

    /// What the codes of scales stand for.
    fn scales(&self) -> Scales {
        Scales { are_fine: self.pace.is_some() && !self.stream.is_mpeg1 }
    }

    /// Makes a small copy of a picture, and looks where errors are easy to see if
    /// that matters.
    fn look(&mut self, source: &Arc<Picture>) -> (Option<Promised>, Option<Arc<Texture>>) {
        let has_texture = self.pace.is_some() && !self.settings.has_even_scale;
        let look = Arc::new(Look::new(Arc::clone(source), has_texture, Arc::clone(self.crew.desk())));
        self.crew.start(&look, true);
        self.crew.help_until(&mut self.locker, || look.is_done());
        self.crew.drop_job(&look);
        // Passes on what went wrong, if anything did.
        let (_, texture) = look.result();
        (Some(Arc::clone(look.small())), texture.map(Arc::new))
    }

    /// How different a picture is from an earlier one.
    fn compare(&mut self, small: &Promised, before: Option<Promised>) -> Change {
        let rows = self.lines() / 16;
        let samples = small.get().map_or(0, |small| small.samples());
        let desk = Arc::clone(self.crew.desk());
        let compare = Arc::new(Compare::new(small, before.as_ref(), rows, false, desk));
        self.crew.start(&compare, true);
        self.crew.help_until(&mut self.locker, || compare.is_done());
        self.crew.drop_job(&compare);
        Change::new(compare.result().1, samples, before.is_some())
    }

    /// Codes the pictures that wait: the last one first, and then those between
    /// it and the one before as B pictures.
    fn code_waiting(&mut self) {
        let mut waiting = std::mem::take(&mut self.waiting);
        let Some(given) = waiting.pop() else { return };
        self.last_small.clone_from(&given.small);
        let kind = if given.is_key { PictureKind::Intra } else { PictureKind::Predicted };
        if given.is_key {
            self.group = waiting.first().map_or(given.number, |first| first.number);
        }
        let before = self.last.take();
        let has_begun = self.pace.as_ref().is_none_or(|pace| {
            let is_first = given.is_cut || given.number == 0;
            self.under_way.len() <= pace.may_miss(is_first)
        });
        if !has_begun {
            self.finish_all();
        }
        let mut started = self.start(&given, kind, before.clone(), None);
        // The packets of these come before that of the new one.
        self.finish_all();
        self.wait_for(&started.shot);
        let has_look = given.change.is_some();
        if kind == PictureKind::Predicted && !has_look && started.shot.is_cut() {
            (self.key, self.group) = (Some(given.number), given.number);
            started = self.start(&given, PictureKind::Intra, None, None);
        }
        let anchor = self.finish(started, true).expect("it was asked for");
        let time = given.number;
        for between in &waiting {
            if self.pace.as_ref().is_some_and(|pace| self.under_way.len() > pace.may_miss(false)) {
                self.finish_all();
            }
            let after = Some((Arc::clone(&anchor), time));
            let started = self.start(between, PictureKind::Bidirectional, before.clone(), after);
            self.under_way.push(started);
        }
        self.last = Some((anchor, time));
    }

    /// Lets the threads begin with a picture.
    fn start(
        &mut self,
        given: &Given,
        kind: PictureKind,
        before: Option<(Arc<Anchor>, u64)>,
        after: Option<(Arc<Anchor>, u64)>,
    ) -> Started {
        let mut planned = self.plan(given, kind);
        let scales = self.scales();
        let code = match (self.settings.rate, planned) {
            (_, Some(Planned { code, .. })) => code,
            // Others are predicted from the key pictures, and none from B pictures.
            (Rate::Scale(scale), _) => match kind {
                PictureKind::Intra => (u32::from(scale) * 8 + 5) / 10,
                PictureKind::Bidirectional => (u32::from(scale) * 27 + 30) / 20,
                _ => scale.into(),
            },
            (Rate::Average { .. }, None) => COARSEST,
        };
        let code = code.clamp(1, COARSEST);
        if kind != PictureKind::Bidirectional {
            self.last_code = code;
        }
        let texture = given.texture.clone();
        let codes = self.codes(&mut planned, &texture);
        let opening = Opening {
            kind,
            number: (given.number - self.group) as u32,
            delay: 0xffff,
            code,
            has_fine_scales: scales.are_fine,
            f_code: [self.f_code(); 2],
        };
        let is_anchor = kind != PictureKind::Bidirectional;
        let since = |anchor: &Option<(Arc<Anchor>, u64)>, until: u64| {
            anchor.as_ref().map_or(1, |(_, number)| until - number) as i32
        };
        let distance = after.as_ref().map_or(1, |(_, number)| since(&before, *number));
        let times = [since(&before, given.number), distance];
        let front = if kind == PictureKind::Intra {
            let is_closed = self.group == given.number;
            [self.stream.header(), self.stream.group(self.group, is_closed)].concat()
        } else {
            Vec::new()
        };
        let tools = self.tools(&given.source, kind, scales.of(code));
        let plan = Plan {
            source: Arc::clone(&given.source),
            opening,
            tools,
            rules: self.rules(&opening, tools, &codes),
            codes,
            before: before.map(|(anchor, _)| anchor).filter(|_| kind != PictureKind::Intra),
            times,
            after: after.map(|(anchor, _)| anchor),
            keeps_samples: is_anchor || self.settings.keeps_pictures,
        };
        Started { shot: self.shoot(plan), pts: given.pts, planned, texture, front }
    }

    /// The codes of the scales of the macroblocks, or nothing if all have the same.
    fn codes(&self, planned: &mut Option<Planned>, texture: &Option<Arc<Texture>>) -> Vec<u8> {
        match (&self.pace, planned, texture) {
            (Some(pace), Some(planned), Some(texture)) => {
                pace.spread(planned, texture, self.stream.width.div_ceil(16) as usize)
            }
            _ => Vec::new(),
        }
    }

    fn rules(&self, opening: &Opening, tools: Tools, codes: &[u8]) -> Arc<RuleBook> {
        let scales = Scales { are_fine: opening.has_fine_scales };
        let bounds = codes.iter().min().zip(codes.iter().max());
        let (least, most) = bounds.map_or((opening.code, opening.code), |(&a, &b)| (a.into(), b.into()));
        let scale = |code| scales.of(code);
        Arc::new(RuleBook::new(least..=most, scale, opening.f_code, tools, &self.matrices, opening.kind))
    }

    fn shoot(&mut self, plan: Plan) -> Arc<Shot> {
        let is_urgent = plan.opening.kind != PictureKind::Bidirectional;
        let shot = Arc::new(Shot::new(plan, Arc::clone(self.crew.desk()), Arc::clone(&self.shelf)));
        self.crew.start(&shot, is_urgent);
        shot
    }

    /// The way pictures are coded at this scale.
    fn tools(&self, source: &Picture, kind: PictureKind, scale: i32) -> Tools {
        let is_mpeg1 = self.stream.is_mpeg1;
        let has_fields = self.stream.scan != Scan::Progressive;
        let blocks = if self.stream.is_422 { 8 } else { 6 };
        let precision = match (self.settings.dc_precision, scale) {
            _ if is_mpeg1 => 0,
            (Some(precision), _) => u32::from(precision).min(2),
            (None, ..=2) => 2,
            (None, ..=4) => 1,
            _ => 0,
        };
        Tools {
            is_mpeg1,
            has_intra_codes: !is_mpeg1
                && kind == PictureKind::Intra
                && intra_codes_pay(source, blocks, scale, &self.matrices),
            // It goes down the columns first, where the two fields of a frame differ.
            has_alternate_scan: has_fields,
            has_fields,
            dc_precision: precision,
            blocks,
            sends: Sends::Everything,
        }
    }

    /// The range of the next vectors: they are about as long as the last ones, or
    /// a little longer.
    fn f_code(&self) -> [u32; 2] {
        // Eight samples more than in the last picture. With 3 a vector reaches 32
        // samples, and smaller numbers save next to nothing.
        let enough = |longest: i32, most: u32| {
            (3..most).find(|f_code| longest + 16 < 8 << f_code).unwrap_or(most)
        };
        if self.stream.is_mpeg1 {
            // One for both directions, 7 at most.
            return [enough(self.longest[0].max(self.longest[1]), 7); 2];
        }
        // Table 8-8.
        [enough(self.longest[0], 8), enough(self.longest[1], 5)]
    }

    /// The scale for a bit rate.
    fn plan(&mut self, given: &Given, kind: PictureKind) -> Option<Planned> {
        let pace = self.pace.as_mut()?;
        let is_first = given.is_cut || given.number == 0;
        let has_texture = given.texture.is_some();
        Some(match kind {
            PictureKind::Bidirectional => pace.plan(given.change?, Role::Between(0), false, has_texture),
            PictureKind::Intra => pace.plan(given.change?, Role::Key, is_first, has_texture),
            _ => pace.plan(given.far?, Role::Outer, false, has_texture),
        })
    }

    /// Waits for the B pictures that were begun.
    fn finish_all(&mut self) {
        for started in std::mem::take(&mut self.under_way) {
            self.finish(started, false);
        }
    }

    fn wait_for(&mut self, shot: &Arc<Shot>) {
        self.crew.help_until(&mut self.locker, || shot.is_done());
        self.crew.drop_job(shot);
    }

    /// Waits for a picture and makes a packet of it. If it is an anchor, others
    /// can be predicted from it afterwards.
    fn finish(&mut self, started: Started, is_anchor: bool) -> Option<Arc<Anchor>> {
        let Started { mut shot, pts, mut planned, texture, front } = started;
        let is_key = shot.opening.kind == PictureKind::Intra;
        let (mut opening, mut lack) = (shot.opening, 0);
        let mut head = loop {
            self.wait_for(&shot);
            let head = self.stream.picture(&opening, &shot.tools, front.clone());
            let (Some(pace), Some(before)) = (&mut self.pace, planned) else { break head };
            let again = match pace.finish(before, is_key, 8 * (head.len() + shot.length())) {
                Ok(Outcome { delay, lack: missing, is_too_large }) => {
                    lack = missing;
                    self.too_large += u64::from(is_too_large);
                    let Some(delay) = delay else { break head };
                    // From the last byte of the start code of the picture on.
                    opening.delay = self.stream.delay(delay, front.len() + 4);
                    break self.stream.picture(&opening, &shot.tools, front);
                }
                Err(again) => again,
            };
            planned = Some(again);
            opening.code = again.code;
            // Of the two tables, this one has the shorter end of a block.
            let has_intra_codes = shot.tools.has_intra_codes && again.sends == Sends::Everything;
            let tools = Tools { sends: again.sends, has_intra_codes, ..shot.tools };
            let codes = self.codes(&mut planned, &texture);
            shot = self.shoot(Plan {
                source: Arc::clone(&shot.source),
                opening,
                tools,
                rules: self.rules(&opening, tools, &codes),
                codes,
                before: shot.before.clone(),
                after: shot.after.clone(),
                times: shot.times,
                keeps_samples: shot.keeps_samples,
            });
        };
        // Zeros can be in front of any start code. Here they are taken out of the
        // buffer with this picture.
        head.resize(head.len() + lack, 0);
        shot.finish(&mut head);
        let data = head;
        self.packets.push_back(Packet {
            track: self.track,
            pts,
            keyframe: shot.opening.kind == PictureKind::Intra,
            data: data.into(),
        });
        if !shot.keeps_samples {
            return None;
        }
        let Anchor { mut picture, mut motion } = take_free(&mut self.anchors)
            .unwrap_or_else(|| Anchor { picture: self.new_picture(MARGIN), motion: Vec::new() });
        shot.put_together(&mut picture);
        if self.settings.keeps_pictures {
            self.pictures.push(self.frame(&picture, pts));
        }
        if !is_anchor {
            self.anchors.push(Arc::new(Anchor { picture, motion }));
            return None;
        }
        motion.clear();
        shot.motion().for_each(|part| motion.extend_from_slice(part));
        if shot.opening.kind == PictureKind::Predicted {
            self.longest = motion.iter().fold([0; 2], |longest, vector| {
                std::array::from_fn(|i| longest[i].max(vector[i].abs()))
            });
        }
        let anchor = Arc::new(Anchor { picture, motion });
        self.anchors.push(Arc::clone(&anchor));
        Some(anchor)
    }

    /// The lines of a picture with whole macroblocks, and an even number of rows of
    /// them if there are fields.
    fn lines(&self) -> usize {
        let unit = if self.stream.scan == Scan::Progressive { 16 } else { 32 };
        self.stream.height.next_multiple_of(unit) as usize
    }

    /// Room for a picture with whole macroblocks.
    fn new_picture(&self, margin: usize) -> Picture {
        let size = [self.stream.width.next_multiple_of(16) as usize, self.lines()];
        let lines = if self.stream.is_422 { size[1] } else { size[1] / 2 };
        let chroma = Plane::new(size[0] / 2, lines, margin / 2);
        Picture { luma: Plane::new(size[0], size[1], margin), chroma: [chroma.clone(), chroma] }
    }

    /// The size of a chroma plane as it is given and shown.
    fn chroma_size(&self) -> (usize, usize) {
        let (width, height) = (self.stream.width as usize, self.stream.height as usize);
        (width.div_ceil(2), if self.stream.is_422 { height } else { height.div_ceil(2) })
    }

    fn frame(&self, picture: &Picture, pts: Duration) -> Frame {
        let size = (self.stream.width as usize, self.stream.height as usize);
        let crop = |plane: &Plane, (width, height): (usize, usize)| -> Vec<u8> {
            (0..height).flat_map(|y| &plane.row(y)[..width]).copied().collect()
        };
        let chroma = self.chroma_size();
        Frame {
            pts,
            width: self.stream.width,
            height: self.stream.height,
            planes: [
                crop(&picture.luma, size),
                crop(&picture.chroma[0], chroma),
                crop(&picture.chroma[1], chroma),
            ],
            strides: [size.0, chroma.0, chroma.0],
            concealed_macroblocks: 0,
        }
    }

    /// A copy of the picture with whole macroblocks.
    fn load(&mut self, frame: &Frame) -> Arc<Picture> {
        let mut out = take_free(&mut self.sources).unwrap_or_else(|| self.new_picture(0));
        let size = (frame.width as usize, frame.height as usize);
        load(&mut out.luma, &frame.planes[0], frame.strides[0], size);
        let size = self.chroma_size();
        for (i, plane) in out.chroma.iter_mut().enumerate() {
            load(plane, &frame.planes[i + 1], frame.strides[i + 1], size);
        }
        let out = Arc::new(out);
        self.sources.push(Arc::clone(&out));
        out
    }

    fn encode_later(&mut self, frame: &Frame, force_key: bool) -> Result<Vec<Packet>, Error> {
        self.take_in(frame, force_key)?;
        Ok(self.packets.drain(..).collect())
    }
}

impl Encoder for Mpeg2Encoder {
    fn codec(&self) -> Codec {
        if self.stream.is_mpeg1 { Codec::Mpeg1Video } else { Codec::Mpeg2Video }
    }

    /// The sequence header, which every key picture has in front as well.
    fn extra_data(&self) -> Vec<u8> {
        self.stream.header()
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode_later(frame, false)
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode_later(frame, true)
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        self.code_waiting();
        self.finish_all();
        Ok(self.packets.drain(..).collect())
    }
}

/// One that nothing else holds.
fn take_free<T>(all: &mut Vec<Arc<T>>) -> Option<T> {
    let free = all.iter().position(|one| Arc::strong_count(one) == 1)?;
    Arc::into_inner(all.swap_remove(free))
}

/// How many threads have something to do with pictures of this size, when
/// `wanted` are asked for.
fn threads(wanted: usize, macroblocks: usize) -> usize {
    // So many macroblocks are worth a thread.
    const LEAST_SHARE: usize = 200;
    match wanted {
        0 => {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            cores.min(macroblocks.div_ceil(LEAST_SHARE)).clamp(1, 32)
        }
        wanted => wanted.min(64),
    }
}

/// Copies samples and repeats the last ones of each row and column.
fn load(plane: &mut Plane, samples: &[u8], stride: usize, (width, height): (usize, usize)) {
    for y in 0..plane.height {
        let row = &samples[y.min(height - 1) * stride..][..width];
        let start = plane.offset(0, y as i32);
        let line = &mut plane.samples[start..start + plane.width];
        line[..width].copy_from_slice(row);
        line[width..].fill(row[width - 1]);
    }
}
