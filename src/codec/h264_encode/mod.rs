//! An H.264 encoder of our own.
//!
//! It writes I, P and B pictures with one slice each, from ITU-T H.264 and the
//! published literature. Ideas that have a name are named where they are used.
//!
//! A picture goes through these steps:
//!
//! 1. [`scene`] compares it with the one before and asks for an IDR picture
//!    when they have nothing in common. Pictures that follow a P picture in
//!    coding but come before it on the screen become B pictures.
//! 2. [`rate`] picks a quantizer for the picture, and [`adaptive`] makes it
//!    finer where errors would show. When the result turns out too large, all
//!    that follows is done again with a coarser one.
//! 3. [`decide`] picks for every macroblock the type, vectors and prediction
//!    modes that cost the least error and bits together. [`plan`], [`plan_b`]
//!    and [`motion`] look for vectors, [`intra`] and [`intra_blocks`] predict
//!    from the samples around, and [`residual`] codes what remains; [`cost`]
//!    and [`transform`] do the arithmetic. With CABAC, [`trellis`] picks the
//!    levels.
//! 4. [`slice`] writes the choice as bits: [`macroblock`] and [`cavlc`] with
//!    variable-length codes, [`cabac`] and [`arith`] with arithmetic coding.
//! 5. [`deblock`] filters the result, and [`planes`] makes it ready to
//!    predict the next picture from.
//!
//! [`wave`] does steps 3 to 5 for several rows of macroblocks at once, on the
//! threads of a [`crew`]; [`look`] does the same for what comes before them.
//! The number of threads never changes the result.
//!
//! The encoder always knows exactly what a decoder will show, see
//! [`H264Encoder::reconstruction`].

mod arith;
mod cabac;
mod cavlc;
mod cells;
mod deblock;
mod decide;
mod headers;
mod intra;
mod intra8;
mod intra_blocks;
mod macroblock;
mod motion;
mod plan;
mod plan_b;
mod planes;
mod rate;
mod residual;
mod residual8;
mod slice;
mod transform;
mod transform8;
mod trellis;
mod wave;

use std::collections::VecDeque;
use std::sync::Arc;

use bytes::Bytes;

use self::arith::{zero_words, Contexts, Start};
use self::bits::{append_padded_nal, BitWriter};
use self::cells::{Cells, LEARNT_FROM};
use self::crew::{reclaim, Crew, Locker};
use self::decide::{bit_price, BitPrice, Mode, Rules, Tools};
use self::fade::{weights, Fade, Weights};
use self::guide::Guide;
use self::headers::{
    choose_level, to_name, Demands, SliceHeader, StreamHeader, FRAME_NUM_BITS, NAL_FREE_SLICE, NAL_IDR,
    NAL_MIDDLE_SLICE, NAL_SLICE,
};
use self::look::{Compare, Look, Promised};
use self::macroblock::{Kind, PictureType, Shape, MOST_BITS, MOST_REFERENCES};
use self::planes::{Canvas, Picture, Plane, Reference};
use self::rate::{Controller, Foresight, Verdict};
use self::residual::ResidualCoder;
use self::adaptive::Texture;
use self::scene::{Change, Small, Sums};
use self::slice::SliceWriter;
use self::wave::{Cited, Common, Ingredients, Outcome, Wave};
use crate::codec::encode_common::{adaptive, bits, cost, crew, fade, guide, look, scene};
use crate::codec::frame_threads::Stash;
use crate::media::{Codec, Colour, Encoder, Frame, Packet, PixelAspect, TrackId};
use crate::Error;

/// The largest quantizer of 8-bit video.
const MAX_QP: u8 = 51;

/// How much time to spend looking for a smaller result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    /// Decides almost everything by the difference between samples. One
    /// vector per macroblock.
    Fast,
    /// Compares the most promising choices by their real bits and error, and
    /// weighs every coefficient against its bits.
    #[default]
    Normal,
    /// Also splits blocks further, and searches longer.
    Slow,
}

/// Which decoders can play the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    /// Constrained Baseline: for the simplest decoders, and the largest files.
    Baseline,
    /// Adds arithmetic coding.
    Main,
    /// Adds the 8x8 transform. Nearly every decoder has it.
    #[default]
    High,
}

/// What decides how large the stream becomes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateControl {
    /// The same quantizer everywhere, 0 (nearly lossless) to 51 (smallest),
    /// and up to 2 more in B pictures. For comparisons; the other two look
    /// better at the same size.
    Quantizer(u8),
    /// The same visible quality everywhere, by a number from 0 to 51 in steps
    /// as fine as you like. Lower is better and larger; 18 to 28 is usual.
    Quality { number: f32, limit: Option<Limit> },
    /// Bits per second over the whole stream. Hard scenes get more than easy
    /// ones.
    Bitrate { average: u64, limit: Option<Limit> },
}

/// How fast a player gets the stream, and how much it can keep.
///
/// The buffer is taken to be 90 % full when the first picture is due. It never
/// runs empty: a picture that would do that is coded again with a coarser
/// quantizer. In the worst case it only repeats the one before, or is grey if
/// it is the first of a scene; [`Statistics::blank`] counts them. Not even
/// that helps when the buffer holds less than the few bytes such a picture
/// takes, see [`Statistics::too_large`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limit {
    /// Bits per second.
    pub max_rate: u64,
    /// Bits.
    pub buffer: u64,
}

/// What an [`H264Encoder`] is asked to do.
#[derive(Debug, Clone, Copy)]
pub struct H264Settings {
    pub rate: RateControl,
    /// Most pictures from one IDR picture to the next; 1 makes every picture
    /// one. Scene cuts bring them earlier.
    pub keyframe_interval: u32,
    /// A scene cut brings no IDR picture when the last one is not as far away
    /// as this; 0 is for always, and `u32::MAX` for never.
    pub scene_distance: u32,
    pub effort: Effort,
    pub profile: Profile,
    /// How many earlier pictures one may be predicted from, 1 to 4. Fewer are
    /// used where the level has no room for so many. `None` for what suits the
    /// effort.
    pub references: Option<u8>,
    /// Most B pictures in a row, 0 to 3. They are predicted from both sides,
    /// which takes far fewer bits, but [`Encoder::encode`] then gives packets
    /// back later and in another order than the pictures are shown in. `None`
    /// for 3, or 2 where the level has no room for as many pictures as 3 need.
    /// Baseline never has them.
    pub b_pictures: Option<u8>,
    /// Arithmetic coding (CABAC), which saves about a tenth of the bits.
    /// Baseline never has it.
    pub cabac: bool,
    /// Written into the stream for players; samples are never converted.
    pub colour: Colour,
    pub pixel_aspect: Option<PixelAspect>,
    /// How many threads to use, the calling one included: 0 for as many as
    /// there are cores, 1 to start none. The stream is the same for any number.
    /// Small pictures have work for only a few.
    pub threads: usize,
}

impl Default for H264Settings {
    fn default() -> Self {
        H264Settings {
            rate: RateControl::Quality { number: 23.0, limit: None },
            keyframe_interval: 250,
            scene_distance: 0,
            effort: Effort::Normal,
            profile: Profile::High,
            references: None,
            b_pictures: None,
            cabac: true,
            colour: Colour::default(),
            pixel_aspect: None,
            threads: 0,
        }
    }
}

/// What a picture is to the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// An IDR picture, where a decoder can start.
    Key,
    /// A P picture.
    Outer,
    /// A B picture that others are predicted from: those between it and its own
    /// reference pictures, and maybe the next P picture.
    Middle,
    /// A B picture that no other needs.
    Free,
}

impl Role {
    fn picture(self) -> PictureType {
        match self {
            Role::Key => PictureType::I,
            Role::Outer => PictureType::P,
            Role::Middle | Role::Free => PictureType::B,
        }
    }

    fn is_between(self) -> bool {
        self.picture() == PictureType::B
    }
}

/// How many pictures and macroblocks were coded in which way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Statistics {
    pub idr_pictures: u64,
    pub p_pictures: u64,
    pub b_pictures: u64,
    /// Attempts at pictures that were thrown away because they came out too
    /// large.
    pub repeated: u64,
    /// Pictures without content of their own, see [`Limit`].
    pub blank: u64,
    /// Pictures that were too large for the buffer all the same.
    pub too_large: u64,
    pub skipped: u64,
    /// In B pictures: moved like a skipped one, but with a residual.
    pub direct: u64,
    pub inter_16x16: u64,
    pub inter_16x8: u64,
    pub inter_8x16: u64,
    /// With or without further splits.
    pub inter_8x8: u64,
    pub intra_16x16: u64,
    pub intra_4x4: u64,
    pub intra_8x8: u64,
    /// Raw samples.
    pub pcm: u64,
    /// Those of all types whose luma went through the 8x8 transform.
    pub wide: u64,
    /// The luma quantizers of all macroblocks together.
    pub quantizers: u64,
}

impl Statistics {
    /// The mean luma quantizer.
    pub fn mean_quantizer(&self) -> f64 {
        let macroblocks = self.skipped
            + self.direct
            + self.inter_16x16
            + self.inter_16x8
            + self.inter_8x16
            + self.inter_8x8
            + self.intra_16x16
            + self.intra_4x4
            + self.intra_8x8
            + self.pcm;
        self.quantizers as f64 / macroblocks.max(1) as f64
    }

    /// Adds what was counted elsewhere.
    fn add(&mut self, other: &Statistics) {
        let pairs = [
            (&mut self.idr_pictures, other.idr_pictures),
            (&mut self.p_pictures, other.p_pictures),
            (&mut self.b_pictures, other.b_pictures),
            (&mut self.repeated, other.repeated),
            (&mut self.blank, other.blank),
            (&mut self.too_large, other.too_large),
            (&mut self.skipped, other.skipped),
            (&mut self.direct, other.direct),
            (&mut self.inter_16x16, other.inter_16x16),
            (&mut self.inter_16x8, other.inter_16x8),
            (&mut self.inter_8x16, other.inter_8x16),
            (&mut self.inter_8x8, other.inter_8x8),
            (&mut self.intra_16x16, other.intra_16x16),
            (&mut self.intra_4x4, other.intra_4x4),
            (&mut self.intra_8x8, other.intra_8x8),
            (&mut self.pcm, other.pcm),
            (&mut self.wide, other.wide),
            (&mut self.quantizers, other.quantizers),
        ];
        for (sum, more) in pairs {
            *sum += more;
        }
    }

    fn count(&mut self, kind: Kind, wide: bool, qp: u8) {
        self.wide += u64::from(wide);
        self.quantizers += u64::from(qp);
        *match kind {
            Kind::Skip => &mut self.skipped,
            Kind::Direct => &mut self.direct,
            Kind::Inter(Shape::Whole) => &mut self.inter_16x16,
            Kind::Inter(Shape::Rows) => &mut self.inter_16x8,
            Kind::Inter(Shape::Columns) => &mut self.inter_8x16,
            Kind::Inter(Shape::Quarters(_)) => &mut self.inter_8x8,
            Kind::Intra16x16(_) => &mut self.intra_16x16,
            Kind::Intra4x4 => &mut self.intra_4x4,
            Kind::Intra8x8 => &mut self.intra_8x8,
            Kind::Pcm => &mut self.pcm,
        } += 1;
    }
}

/// Encodes 8-bit 4:2:0 pictures of one size, given in the order they are shown.
///
/// The methods of [`Encoder`] give packets in the order a decoder needs them.
/// With B pictures that is not the order of their times. The packets come some
/// pictures later, at most [`H264Encoder::delay`], and [`Encoder::flush`] gives
/// the rest: B pictures wait for the picture after them, and with several
/// threads the next pictures are begun while the last ones are still being
/// coded. The packets are the same for any number of threads.
///
/// [`H264Encoder::encode`] gives back each picture's packet at once, but cannot
/// make B pictures. Without those its packets are the same.
pub struct H264Encoder {
    header: StreamHeader,
    keyframe_interval: u32,
    scene_distance: u32,
    common: Arc<Common>,
    crew: Crew,
    rate: Foresight,
    /// Whether macroblocks get quantizers of their own.
    adaptive: bool,
    /// In macroblocks.
    size: (usize, usize),
    track: TrackId,
    /// Most B pictures in a row.
    b_pictures: usize,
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
    /// Pictures that others are predicted from, and those of them that the next
    /// one may be: their numbers, the last one first.
    shelf: Vec<Kept>,
    window: Vec<u64>,
    /// What a decoder shows for the last packet.
    shown: Canvas,
    spare: Spare,
    locker: Locker,
    /// The last picture given, in small, and the last one that is arranged and
    /// not a B picture, with its place.
    small: Option<Promised>,
    outer: Option<(u64, Promised)>,
    /// Pictures looked at so far, and begun so far.
    looked: u64,
    count: u64,
    /// Pictures since the last IDR picture; `None` before the first.
    since_idr: Option<u32>,
    /// What [`Looked::place`] was of the last IDR picture that was begun.
    idr_place: u64,
    /// That of the last picture that others are predicted from.
    frame_num: u32,
    idr_pic_id: u32,
    last_pts: std::time::Duration,
    statistics: Statistics,
}

impl H264Encoder {
    /// An encoder for `width` by `height` samples at `frame_rate` pictures
    /// per second, given as a fraction. The rate decides the level and is
    /// written into the stream; timestamps come from the frames.
    pub fn new(
        width: u32,
        height: u32,
        frame_rate: (u32, u32),
        settings: H264Settings,
    ) -> Result<Self, Error> {
        let refuse = |why: String| Err(Error::Encode(format!("H.264 encoder: {why}")));
        if width == 0 || height == 0 {
            return refuse(format!("a picture of {width}x{height} has no samples"));
        }
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return refuse(format!(
                "{width}x{height} is an odd size, which 4:2:0 H.264 cannot express; \
                 crop or pad it to even numbers"
            ));
        }
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return refuse(format!("{}/{} is not a frame rate", frame_rate.0, frame_rate.1));
        }
        let mut limit = None;
        let mut bit_rate = 0;
        match settings.rate {
            RateControl::Quantizer(qp) if qp > MAX_QP => {
                return refuse(format!("quantizer {qp} is above {MAX_QP}"));
            }
            RateControl::Quantizer(_) => {}
            RateControl::Quality { number, limit: within } => {
                if !(0.0..=f32::from(MAX_QP)).contains(&number) {
                    return refuse(format!("quality {number} is not between 0 and {MAX_QP}"));
                }
                limit = within;
            }
            RateControl::Bitrate { average, limit: within } => {
                if average == 0 {
                    return refuse("a bit rate of 0 leaves nothing to code with".into());
                }
                (bit_rate, limit) = (average, within);
            }
        }
        if let Some(Limit { max_rate, buffer }) = limit {
            if max_rate == 0 || buffer == 0 {
                return refuse(format!("nothing fits a buffer of {buffer} bits at {max_rate} per second"));
            }
            if bit_rate > max_rate {
                return refuse(format!(
                    "an average of {bit_rate} bits per second is above the limit of {max_rate}"
                ));
            }
        }
        if settings.keyframe_interval == 0 {
            return refuse("the keyframe interval must be at least 1".into());
        }
        let level = choose_level(Demands {
            width_mbs: width.div_ceil(16),
            height_mbs: height.div_ceil(16),
            frame_rate,
            profile: settings.profile,
            bit_rate: limit.map_or(bit_rate, |limit| limit.max_rate),
            buffer: limit.map_or(0, |limit| limit.buffer),
            // Fine quantizers were asked for to keep everything.
            anything: matches!(settings.rate, RateControl::Quantizer(0..10)),
        })?;
        let (width_mbs, height_mbs) = (width.div_ceil(16) as usize, height.div_ceil(16) as usize);
        let tools = Tools::new(settings.effort);
        let macroblocks = width_mbs * height_mbs;
        let references = settings.references.unwrap_or(tools.references);
        if !(1..=MOST_REFERENCES as u8).contains(&references) {
            return refuse(format!("{references} reference pictures are not 1 to {MOST_REFERENCES}"));
        }
        if settings.b_pictures.is_some_and(|wanted| wanted > MOST_B_PICTURES) {
            return refuse(format!("more than {MOST_B_PICTURES} B pictures in a row are not possible"));
        }
        let room = level.most_pictures(macroblocks) as u8;
        // The last of three needs the P picture before them, the one after, and
        // the middle ones of this group and of that before.
        let has_room = room >= 4;
        let b_pictures = match settings.b_pictures {
            // Neither have single pictures anything between them.
            _ if settings.profile == Profile::Baseline || settings.keyframe_interval < 3 => 0,
            // Without the middle one to predict from, two do better.
            None => if has_room { 3 } else { 2 },
            Some(wanted) => wanted,
        };
        let middle = b_pictures == 3 && has_room;
        let kept = match middle {
            true => (references + 2).max(4),
            // A B picture also needs the one after it.
            false => references + u8::from(b_pictures > 0),
        };
        let kept = kept.min(room);
        let references = references.min(kept);
        let header = StreamHeader {
            profile: settings.profile,
            cabac: settings.cabac && settings.profile != Profile::Baseline,
            wide_allowed: settings.profile == Profile::High,
            width,
            height,
            level,
            frame_rate,
            colour: settings.colour,
            pixel_aspect: settings.pixel_aspect,
            qp: if let RateControl::Quantizer(qp) = settings.rate { qp } else { 26 },
            references,
            kept,
            reorders: u8::from(b_pictures > 0) + u8::from(middle),
        };
        let mut parameter_sets = Vec::new();
        header.append_parameter_sets(&mut parameter_sets);
        // The least an IDR picture can take: these, twenty bytes for the
        // slice header and what is lost at the ends, and eight bits for each
        // macroblock without a residual, of which CABAC leaves next to
        // nothing.
        let each = if header.cabac { 1 } else { 8 };
        let least_key = (parameter_sets.len() + 20) * 8 + macroblocks * each;
        // A buffer has to be known exactly before the next picture.
        let free = limit.is_none();
        let (threads, depth) = threads(settings.threads, width_mbs, height_mbs, free);
        let rate = Controller::new(
            settings.rate,
            frame_rate,
            macroblocks,
            b_pictures.into(),
            (level.most_bytes(frame_rate) * 8.0, least_key as f64),
        );
        // By how much error a bit is worth, see `bit_price`.
        let by_price = [1.0, B_PRICE];
        Ok(H264Encoder {
            header,
            keyframe_interval: settings.keyframe_interval,
            scene_distance: settings.scene_distance,
            common: Arc::new(Common {
                tools,
                rules: Rules {
                    level,
                    limits_spread: level.limits_spread(settings.profile),
                    wide_allowed: settings.profile == Profile::High,
                    raw_zeros: settings.profile == Profile::High,
                },
                residual: by_price.map(|factor| {
                    let coder = |qp| ResidualCoder::new(qp, factor * bit_price(qp), tools.weigh_levels);
                    (0..=MAX_QP).map(coder).collect()
                }),
                prices: by_price
                    .map(|factor| (0..=MAX_QP).map(|qp| BitPrice::new(factor * bit_price(qp))).collect()),
                tapes: Stash::default(),
                strips: Stash::default(),
            }),
            crew: Crew::new(threads - 1, "h264-encode"),
            rate: Foresight::new(rate, if free { unknown_pictures(settings.rate) } else { 0 }),
            adaptive: !matches!(settings.rate, RateControl::Quantizer(_)),
            size: (width_mbs, height_mbs),
            track: TrackId(0),
            b_pictures: b_pictures.into(),
            given: VecDeque::new(),
            ahead: if depth > 1 { LOOKED_AHEAD } else { 0 },
            coming: VecDeque::new(),
            arranged: VecDeque::new(),
            pending: VecDeque::new(),
            depth,
            waiting: VecDeque::new(),
            shelf: Vec::new(),
            window: Vec::new(),
            shown: Canvas::new(width_mbs, height_mbs),
            spare: Spare::default(),
            locker: Locker::default(),
            small: None,
            outer: None,
            looked: 0,
            count: 0,
            since_idr: None,
            idr_place: 0,
            frame_num: 0,
            idr_pic_id: 0,
            last_pts: std::time::Duration::ZERO,
            statistics: Statistics::default(),
        })
    }

    /// The track number its packets carry; 0 unless set.
    pub fn set_track(&mut self, track: TrackId) {
        self.track = track;
    }

    /// The parameter sets as an `avcC` record, as MP4 and Matroska store them.
    pub fn extra_data(&self) -> Vec<u8> {
        self.header.avcc_record()
    }

    /// Encodes one picture into one access unit: NAL units with 4-byte
    /// lengths. IDR pictures bring the parameter sets along.
    ///
    /// The packet is this picture's, so this is not for use between pictures
    /// given to [`Encoder::encode`], until [`Encoder::flush`]. It is never a B
    /// picture, whatever [`H264Settings::b_pictures`] says, because those have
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
        self.depth - 1 + self.b_pictures + self.ahead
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
            return Err(Error::Encode("H.264 encoder: earlier packets have to be flushed first".into()));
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
        let compare = Arc::new(Compare::new(now, before, self.size.1, self.header.weighted(), desk));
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

    /// Decides whether the next picture becomes an IDR picture.
    fn decide(&mut self) {
        let Given { source, pts, force_idr, look, compare } = self.given.pop_front().expect("one was given");
        let (fade, sums) = self.compared(&compare);
        self.crew.drop_job(&look);
        let (small, texture) = look.result();
        let change = Change::new(sums, small.samples(), self.since_idr.is_some());
        let due = self.since_idr.is_none_or(|count| count >= self.keyframe_interval);
        let is_far = self.since_idr.is_none_or(|count| count >= self.scene_distance);
        let idr = force_idr || due || change.is_cut && is_far;
        let new_scene = change.is_cut || self.since_idr.is_none();
        self.since_idr = if idr { Some(1) } else { self.since_idr.map(|count| count.saturating_add(1)) };
        self.looked += 1;
        let (place, promised) = (self.looked, Arc::clone(look.small()));
        let looked = Looked { source, place, pts, small, promised, texture, change, fade, idr, new_scene };
        self.coming.push_back(looked);
    }

    /// Decides what becomes of the coming pictures, as far as that is known
    /// already, or of all if no more are to come.
    fn arrange(&mut self, all: bool) {
        while let Some(next) = self.coming.front() {
            if next.idr {
                self.arrange_one(0, Role::Key);
                continue;
            }
            // Nothing is predicted across an IDR picture.
            let to_idr = self.coming.iter().position(|picture| picture.idr);
            let run = to_idr.unwrap_or(self.coming.len());
            if run <= self.b_pictures && to_idr.is_none() && !all {
                break;
            }
            // A P picture first, then those between it and the one before.
            let between = self.b_pictures.min(run - 1);
            self.arrange_one(between, Role::Outer);
            // The middle one of three then stands between the other two and
            // what they are predicted from.
            let middle = between == 3 && self.header.reorders > 1;
            if middle {
                self.arrange_one(1, Role::Middle);
            }
            for _ in usize::from(middle)..between {
                self.arrange_one(0, Role::Free);
            }
        }
    }

    fn arrange_one(&mut self, index: usize, role: Role) {
        let looked = self.coming.remove(index).expect("decided about just now");
        let mut compare = None;
        if !role.is_between() {
            // A P picture is predicted from the last one before it. If that is
            // not the last picture shown, nobody has compared them yet.
            let before = self.outer.take().filter(|(place, _)| role == Role::Outer && looked.place - place > 1);
            compare = before.map(|(_, before)| self.compare(&looked.promised, Some(&before)));
            self.outer = Some((looked.place, Arc::clone(&looked.promised)));
        }
        self.arranged.push_back(Arranged { looked, role, compare });
    }

    /// Lets the threads begin with a picture.
    fn begin(&mut self, Arranged { looked, role, compare }: Arranged) {
        let Looked { source, place, pts, small, promised, texture, mut change, fade, new_scene, .. } = looked;
        let kind = role.picture();
        let mut references = match kind {
            PictureType::I => [Vec::new(), Vec::new()],
            PictureType::P => [self.window_by_place(|_| true), Vec::new()],
            PictureType::B => {
                let after = self.window_by_place(|other| other > place);
                let next = *after.last().expect("coded before");
                [self.window_by_place(|other| other < place), vec![next]]
            }
        };
        references[0].truncate(self.header.references.into());
        let mut fades = vec![None; references[0].len()];
        let mut frame_num = 0;
        match kind {
            PictureType::I => {
                if self.count > 0 {
                    // Two IDR pictures in a row must not have the same number.
                    self.idr_pic_id ^= 1;
                }
                self.window.clear();
                self.idr_place = place;
                self.statistics.idr_pictures += 1;
            }
            PictureType::P => {
                frame_num = (self.frame_num + 1) % (1 << FRAME_NUM_BITS);
                self.statistics.p_pictures += 1;
                let mut fading = fade.is_some();
                if let Some(compare) = compare {
                    let (fade, sums) = self.compared(&compare);
                    fading = fade.is_some();
                    change = Change::new(sums, small.samples(), true);
                }
                if fading {
                    // It has been going on for longer from the others.
                    let promised_by = |&number| self.compare(&promised, Some(&self.kept(number).promised));
                    let compares: Vec<_> = references[0].iter().map(promised_by).collect();
                    for (compare, fade) in compares.iter().zip(&mut fades) {
                        (*fade, _) = self.compared(compare);
                    }
                }
            }
            PictureType::B => {
                // The number that the next one after the last reference has.
                frame_num = (self.frame_num + 1) % (1 << FRAME_NUM_BITS);
                self.statistics.b_pictures += 1;
            }
        }
        if role != Role::Free {
            self.frame_num = frame_num;
        }

        let guides = references.each_ref().map(|list| {
            let before = &self.kept(*list.first()?).small;
            // Only P pictures have any fades.
            let fade = fades[0].as_ref().filter(|_| kind == PictureType::P);
            let before = fade.map_or_else(|| Arc::clone(before), |fade: &Fade| fade.apply(before));
            Some(Arc::new(Guide::new(Arc::clone(&small), before)))
        });

        let qp = self.rate.plan(change, role, new_scene);
        self.count += 1;
        let number = self.count;
        let named = match role {
            Role::Outer => to_name(&references[0], &self.window),
            _ => &[],
        };
        let named = named.iter().map(|&number| self.kept(number).frame_num).collect();
        let mut picture = Pending {
            source,
            number,
            place,
            references,
            role,
            named,
            frame_num,
            order: (self.header.reorders > 0).then_some(place - self.idr_place),
            idr_pic_id: self.idr_pic_id,
            pts,
            texture,
            fades,
            guides,
            qp,
            mode: Mode::Usual,
            limits: MOST_BITS_TRIED,
            attempt: None,
        };
        if self.is_kept(role) {
            self.shelf.push(Kept { number, place, frame_num, small, promised, made: None });
            self.window.insert(0, number);
            self.window.truncate(self.header.kept.into());
        }
        self.attempt(&mut picture);
        self.pending.push_back(picture);
    }

    /// Those of the window that are shown at such places, the one shown last
    /// first.
    fn window_by_place(&self, wanted: impl Fn(u64) -> bool) -> Vec<u64> {
        let place = |&number: &u64| self.kept(number).place;
        let mut numbers: Vec<u64> = self.window.iter().copied().filter(|number| wanted(place(number))).collect();
        numbers.sort_unstable_by_key(|number| std::cmp::Reverse(place(number)));
        numbers
    }

    /// Whether others are predicted from such pictures.
    fn is_kept(&self, role: Role) -> bool {
        self.keyframe_interval > 1 && role != Role::Free
    }

    /// Waits for the oldest picture, and codes it again until it is legal and
    /// not too large. Then its packet waits to be handed out.
    fn complete(&mut self) {
        let Some(mut picture) = self.pending.pop_front() else { return };
        let mut rate = self.rate.judge();
        let Coded { data, statistics, canvas, .. } = loop {
            let coded = self.finish_attempt(&mut picture);
            let bits = coded.data.len() as f64 * 8.0;
            if !coded.legal && picture.limits.len() > 1 {
                picture.limits = &picture.limits[1..];
            } else if picture.mode == Mode::Blank {
                self.statistics.blank += 1;
                break coded;
            } else {
                match rate.judge(bits) {
                    Verdict::Fits => break coded,
                    Verdict::Again(coarser) => picture.qp = coarser,
                    Verdict::Blank => picture.mode = Mode::Blank,
                }
                picture.limits = MOST_BITS_TRIED;
                self.statistics.repeated += 1;
            }
            self.spare.canvases.push(coded.canvas);
            self.restart(&mut picture);
        };
        self.statistics.add(&statistics);
        let mean_qp = statistics.quantizers as f64 / self.macroblocks() as f64;
        if !rate.finish(data.len() as f64 * 8.0, mean_qp, picture.mode == Mode::Blank) {
            self.statistics.too_large += 1;
        }
        self.rate.settle(rate);

        self.clear_shelf();
        self.spare.sources.extend(reclaim(picture.source));
        let packet =
            Packet { track: self.track, pts: picture.pts, keyframe: picture.role == Role::Key, data: Bytes::from(data) };
        self.waiting.push_back((packet, canvas));
    }

    fn kept(&self, number: u64) -> &Kept {
        self.shelf.iter().find(|kept| kept.number == number).expect("kept for as long as it is used")
    }

    /// Lets go of the pictures that nobody needs any more.
    fn clear_shelf(&mut self) {
        for i in (0..self.shelf.len()).rev() {
            let number = self.shelf[i].number;
            let needs = |picture: &Pending| {
                picture.number == number || picture.references.iter().flatten().any(|&other| other == number)
            };
            if !self.window.contains(&number) && !self.pending.iter().any(needs) {
                if let Some(made) = self.shelf.remove(i).made {
                    self.spare.keep(made);
                }
            }
        }
    }

    fn macroblocks(&self) -> usize {
        self.size.0 * self.size.1
    }

    /// Copies the input, filled up to whole macroblocks.
    fn load(&mut self, frame: &Frame) -> Arc<Picture> {
        let blank = || planes::blank(self.size.0, self.size.1);
        let mut source = self.spare.sources.pop().unwrap_or_else(blank);
        load(&mut source.luma, &frame.planes[0], frame.strides[0], frame.width, frame.height);
        for (i, plane) in source.chroma.iter_mut().enumerate() {
            load(plane, &frame.planes[i + 1], frame.strides[i + 1], frame.width / 2, frame.height / 2);
        }
        Arc::new(source)
    }

    /// Lets the threads begin with a picture, or begin again.
    fn attempt(&mut self, picture: &mut Pending) {
        let (kind, qp) = (picture.role.picture(), nearest(picture.qp));
        let (idr, is_kept) = (kind == PictureType::I, self.is_kept(picture.role));
        let quantizers = match &picture.texture {
            Some(texture) => texture.quantizers(picture.qp),
            None => vec![qp; self.macroblocks()],
        };
        // The first of the three tables for P slices is the best one nearly
        // always: on 15 clips the others cost 0.3 % and 0.5 % more on average,
        // and choosing by what earlier pictures had learnt never changed it.
        let start = if idr { Start::Intra } else { Start::Inter(0) };
        let mut w = BitWriter::default();
        let weights = weights(&picture.fades);
        let slice = SliceHeader {
            picture: kind,
            // An IDR picture always says so.
            is_kept: picture.role != Role::Free,
            frame_num: picture.frame_num,
            order: picture.order,
            idr_pic_id: picture.idr_pic_id,
            qp_delta: i32::from(qp) - i32::from(self.header.qp),
            start: match start {
                Start::Inter(idc) if self.header.cabac => Some(idc),
                _ => None,
            },
            weights: self.header.weighted().then_some(weights.as_slice()).filter(|_| kind == PictureType::P),
            references: picture.references.each_ref().map(|list| list.len() as u8),
            usual_references: self.header.references,
            named: &picture.named,
        };
        slice.write(&mut w);

        let (width, height) = self.size;
        let reference = is_kept.then(|| {
            let mut reference = self.spare.references.pop().unwrap_or_else(|| Reference::new(width, height));
            reference.clear();
            Arc::new(reference)
        });
        let mut cells = self.spare.cells.pop().unwrap_or_else(|| Cells::new(width, height));
        // Of those that others are predicted from, the last one before this in
        // coding order. P pictures have it first in list 0, B pictures in
        // list 1.
        let last = picture.references.iter().rev().find_map(|list| list.first());
        let earlier = last.map(|&number| self.kept(number).made().cells);
        let lists = picture.references.each_ref().map(|list| {
            let cited = list.iter().zip(weights.iter().copied().chain(std::iter::repeat(Weights::default())));
            let cited = cited.map(|(&number, weights)| {
                let kept = self.kept(number);
                Cited {
                    picture: kept.made().reference.expect("others are predicted from it"),
                    weights,
                    distance: picture.place as i32 - kept.place as i32,
                }
            });
            cited.collect::<Vec<_>>()
        });
        cells.clear(lists[0].iter().map(|cited| cited.distance).collect());
        let cells = Arc::new(cells);
        let contexts = self.header.cabac.then(|| Contexts::new(start, qp));
        let writer = SliceWriter::new(w, contexts.clone(), qp);
        let from = Ingredients {
            source: Arc::clone(&picture.source),
            picture: kind,
            references: lists,
            guides: picture.guides.clone(),
            target: reference.clone(),
            cells: Arc::clone(&cells),
            earlier,
            quantizers,
            qp,
            contexts,
            mode: picture.mode,
            most_bits: picture.limits[0],
        };
        let canvas = self.spare.canvases.pop().unwrap_or_else(|| Canvas::new(width, height));
        let desk = Arc::clone(self.crew.desk());
        let wave = Arc::new(Wave::new(Arc::clone(&self.common), from, writer, canvas, desk));
        self.crew.start(&wave, false);
        let made = Made { reference, cells };
        if let Some(kept) = self.shelf.iter_mut().find(|kept| kept.number == picture.number) {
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

    /// Helps until the picture is done, and puts its packet together.
    fn finish_attempt(&mut self, picture: &mut Pending) -> Coded {
        let attempt = picture.attempt.take().expect("every picture under way has one");
        let Attempt { wave, made } = attempt;
        self.crew.help_until(&mut self.locker, || wave.is_done());
        self.crew.drop_job(&wave);
        let Outcome { writer, canvas, statistics } = wave.outcome();
        drop(wave);

        let mut data = Vec::new();
        let kind = match picture.role {
            Role::Key => NAL_IDR,
            Role::Outer => NAL_SLICE,
            Role::Middle => NAL_MIDDLE_SLICE,
            Role::Free => NAL_FREE_SLICE,
        };
        if kind == NAL_IDR {
            self.header.append_parameter_sets(&mut data);
        }
        let legal = writer.legal;
        let (payload, bins) = writer.finish();
        append_padded_nal(&mut data, &[kind], &payload, |bytes| {
            zero_words(bins, bytes, self.macroblocks())
        });
        if !self.shelf.iter().any(|kept| kept.number == picture.number) {
            self.spare.keep(made);
        }
        Coded { data, legal, statistics, canvas }
    }

    fn check(&self, frame: &Frame) -> Result<(), Error> {
        let (width, height) = (self.header.width, self.header.height);
        if (frame.width, frame.height) != (width, height) {
            return Err(Error::Encode(format!(
                "H.264 encoder: a frame of {}x{} in a stream of {width}x{height}",
                frame.width, frame.height
            )));
        }
        let (width, height) = (width as usize, height as usize);
        let sizes = [(width, height), (width / 2, height / 2), (width / 2, height / 2)];
        for (i, (width, height)) in sizes.into_iter().enumerate() {
            let (name, stride, length) = (["Y", "U", "V"][i], frame.strides[i], frame.planes[i].len());
            if stride < width {
                return Err(Error::Encode(format!(
                    "H.264 encoder: {name} stride {stride} is smaller than the width {width}"
                )));
            }
            let needed = (height - 1).checked_mul(stride).and_then(|start| start.checked_add(width));
            if needed.is_none_or(|needed| length < needed) {
                return Err(Error::Encode(format!(
                    "H.264 encoder: the {name} plane has {length} bytes, \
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
    pts: std::time::Duration,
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
    pts: std::time::Duration,
    small: Arc<Small>,
    /// The same, for [`Compare`].
    promised: Promised,
    texture: Option<Texture>,
    /// How it follows from the one shown before it.
    change: Change,
    fade: Option<Fade>,
    idr: bool,
    new_scene: bool,
}

/// What becomes of a picture: something to predict from, unless nothing is,
/// and its macroblocks.
#[derive(Clone)]
struct Made {
    reference: Option<Arc<Reference>>,
    cells: Arc<Cells>,
}

/// A picture that others are predicted from.
struct Kept {
    /// How many were begun up to it.
    number: u64,
    /// See [`Looked`].
    place: u64,
    /// See [`SliceHeader`].
    frame_num: u32,
    small: Arc<Small>,
    promised: Promised,
    /// What became of it, or is becoming.
    made: Option<Made>,
}

impl Kept {
    fn made(&self) -> Made {
        self.made.clone().expect("coded before those that need it")
    }
}

/// A picture that is being coded, and all it takes to do so again.
struct Pending {
    source: Arc<Picture>,
    /// As in [`Kept`].
    number: u64,
    place: u64,
    /// The numbers of those it is predicted from, by list and the nearest
    /// first.
    references: [Vec<u64>; 2],
    role: Role,
    /// See [`SliceHeader`].
    named: Vec<u32>,
    frame_num: u32,
    /// See [`SliceHeader::order`].
    order: Option<u64>,
    idr_pic_id: u32,
    pts: std::time::Duration,
    texture: Option<Texture>,
    /// How it follows from each of the reference pictures.
    fades: Vec<Option<Fade>>,
    /// How it moves against the nearest reference picture of each list.
    guides: [Option<Arc<Guide>>; 2],
    qp: f64,
    mode: Mode,
    /// What is left of [`MOST_BITS_TRIED`].
    limits: &'static [u32],
    attempt: Option<Attempt>,
}

struct Attempt {
    wave: Arc<Wave>,
    made: Made,
}

/// How many bits a macroblock takes is an estimate until the stream is
/// written. If one turns out to take more than it may, spec A.3.1, the picture
/// is coded again with raw samples for those that come near. In the end all of
/// them are raw, which is always legal.
const MOST_BITS_TRIED: &[u32] = &[MOST_BITS, 2900, 2500, 2000, 1000, 0];

/// A picture coded once.
struct Coded {
    data: Vec<u8>,
    /// Whether every macroblock keeps to the most bits it may have.
    legal: bool,
    /// Of this picture alone.
    statistics: Statistics,
    canvas: Canvas,
}

/// Buffers of pictures that are done with, to use again.
#[derive(Default)]
struct Spare {
    sources: Vec<Picture>,
    references: Vec<Reference>,
    cells: Vec<Cells>,
    canvases: Vec<Canvas>,
}

impl Spare {
    fn keep(&mut self, Made { reference, cells }: Made) {
        self.references.extend(reference.and_then(reclaim));
        self.cells.extend(reclaim(cells));
    }
}

/// Most B pictures in a row.
const MOST_B_PICTURES: u8 = 3;

/// How many times the price of a bit a B picture has. No other is predicted
/// from it, so its errors go no further.
const B_PRICE: f64 = 1.8;

/// How many pictures may be under way at once.
const MOST_DEPTH: usize = 8;

/// How many pictures more than are needed may be looked at before their turn
/// comes, with several threads. The one that calls the encoder then hardly ever
/// waits for it.
const LOOKED_AHEAD: usize = 3;

/// How many of the pictures right before one may be unfinished when it is
/// planned.
fn unknown_pictures(rate: RateControl) -> usize {
    match rate {
        // Each of them says a lot about the bits to come.
        RateControl::Bitrate { .. } => 3,
        _ => MOST_DEPTH - 1,
    }
}

/// How many threads to use for pictures of this many macroblocks when
/// `wanted` are asked for, see [`H264Settings::threads`].
///
/// The second result is how many pictures are under way at once. Only one is
/// if there is a buffer to watch, that is if `free` is false.
fn threads(wanted: usize, width: usize, height: usize, free: bool) -> (usize, usize) {
    // The next picture follows about six rows behind, see `Reference::serves`.
    let depth = if free { MOST_DEPTH.min(1 + height / 6) } else { 1 };
    // Each row starts a few macroblocks after the one above, so there are never
    // more under way than this.
    let most = height.min(width.div_ceil(LEARNT_FROM)).max(1) * depth;
    let threads = match wanted {
        0 => {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            // Waking a thread takes about as long as coding a few macroblocks,
            // so it should get more than those.
            cores.min((width * height * depth).div_ceil(LEAST_SHARE)).min(most)
        }
        wanted => wanted.min(most),
    };
    (threads, if threads > 1 { depth.min(threads + 1) } else { 1 })
}

/// See [`threads`].
const LEAST_SHARE: usize = 120;

/// The quantizer that a picture's exact one stands for.
fn nearest(qp: f64) -> u8 {
    qp.round().clamp(0.0, MAX_QP.into()) as u8
}

/// Copies a plane and repeats its last column and row up to whole
/// macroblocks. What lies there is never shown, and repeated samples cost the
/// fewest bits.
fn load(plane: &mut Plane, samples: &[u8], stride: usize, width: u32, height: u32) {
    let (width, height) = (width as usize, height as usize);
    for y in 0..plane.height {
        let row = &samples[y.min(height - 1) * stride..][..width];
        let start = plane.offset(0, y as i32);
        let line = &mut plane.samples[start..start + plane.width];
        line[..width].copy_from_slice(row);
        line[width..].fill(row[width - 1]);
    }
}

impl Encoder for H264Encoder {
    fn codec(&self) -> Codec {
        Codec::H264
    }

    fn extra_data(&self) -> Vec<u8> {
        H264Encoder::extra_data(self)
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
