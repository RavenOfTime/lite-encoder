//! An encoder for MPEG-4 Part 2: the Simple Profile, and the Advanced Simple
//! Profile with B pictures.
//!
//! - [`shot`]: coding one picture, with several threads.
//! - [`band`]: how each macroblock is predicted, and what remains of it.
//! - [`search`]: where a block comes from.
//! - [`blocks`]: from samples to levels and back.
//! - [`write`]: from all of that to bits, with the tables in [`codes`].
//! - [`headers`]: what is in front of a stream and of a picture.
//! - [`pace`]: the scale of each picture for a bit rate.
//!
//! What a decoder makes of the stream is computed with the functions of the
//! decoder next door. Decoders of other programs round some samples the other
//! way, which the standard allows.

mod band;
mod blocks;
mod codes;
mod headers;
mod pace;
mod search;
mod shot;
mod write;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use self::headers::{Opening, Stream};
use self::pace::{Pace, Planned, COARSEST};
use self::search::MARGIN;
use self::shot::{Anchor, Plan, Shelf, Shot};
use crate::codec::encode_common::crew::{Crew, Locker};
use crate::codec::encode_common::look::{Compare, Look, Promised};
use crate::codec::encode_common::plane::{Picture, Plane};
pub use crate::codec::encode_common::rate::Limit;
use crate::codec::encode_common::rate::Role;
use crate::codec::encode_common::scene::Change;
use crate::codec::mpeg4::header::PictureKind;
use crate::media::{Codec, Colour, Encoder, Frame, Packet, PixelAspect, TrackId};
use crate::Error;

/// What decides how large the stream becomes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rate {
    /// The same scale for every picture, 1 (best) to 31 (smallest), and a coarser
    /// one for B pictures.
    Scale(u8),
    /// Bits per second over the whole stream.
    Average { bits: u64, limit: Option<Limit> },
}

#[derive(Debug, Clone)]
pub struct Mpeg4Settings {
    pub rate: Rate,
    /// At least every so many pictures one can be decoded without the others.
    pub keyframe_interval: u32,
    /// Most B pictures in a row. There are fewer of them where the pictures change
    /// a lot.
    pub b_pictures: u8,
    /// Whether vectors count quarter samples instead of halves. The stream becomes
    /// smaller where things move slowly, and takes more time to make and to decode.
    pub has_quarter_samples: bool,
    /// How many threads to use, the calling one included: 0 for as many as there
    /// are cores. The stream is the same for any number.
    pub threads: usize,
    pub pixel_aspect: PixelAspect,
    pub colour: Colour,
    /// Says that the stream is as XviD makes them. A file with the code XVID
    /// needs that: without it decoders expect the first versions of XviD, and do
    /// again what those did wrong.
    pub is_like_xvid: bool,
    /// Keeps the pictures as a decoder has them, for
    /// [`Mpeg4Encoder::take_pictures`].
    pub keeps_pictures: bool,
}

impl Default for Mpeg4Settings {
    fn default() -> Self {
        Self {
            rate: Rate::Scale(4),
            keyframe_interval: 250,
            b_pictures: 0,
            has_quarter_samples: false,
            threads: 1,
            pixel_aspect: PixelAspect::SQUARE,
            colour: Colour::default(),
            is_like_xvid: false,
            keeps_pictures: false,
        }
    }
}

/// The largest difference between two pictures so many pictures apart that others
/// between them still pay for, as a part of the difference between neighbouring
/// samples. If they are further apart than they should be, the later one is
/// predicted badly.
const LARGEST_CHANGE: [f32; 5] = [f32::MAX, f32::MAX, 0.75, 0.52, 0.46];

pub struct Mpeg4Encoder {
    stream: Stream,
    settings: Mpeg4Settings,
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
    /// Pictures that wait until it is known what they become.
    waiting: Vec<Given>,
    /// The last picture that others are predicted from, and its time in ticks.
    last: Option<(Arc<Anchor>, u64)>,
    rounds_down: bool,
    /// The largest part of a vector in the last picture.
    longest: u32,
    /// B pictures that the threads are at.
    under_way: Vec<Started>,
    packets: VecDeque<Packet>,
    track: TrackId,
    pictures: Vec<Frame>,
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
}

impl Mpeg4Encoder {
    /// For pictures of this size, so many of them in so many seconds.
    pub fn new(
        width: u32,
        height: u32,
        frame_rate: (u32, u32),
        settings: Mpeg4Settings,
    ) -> Result<Self, Error> {
        let wrong = |text: String| Err(Error::Encode(format!("MPEG-4 encoder: {text}")));
        const LARGEST: u32 = 8191;
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return wrong(format!("the size {width}x{height} is not even"));
        }
        if width > LARGEST || height > LARGEST {
            return wrong(format!("{width}x{height} is larger than {LARGEST}x{LARGEST}"));
        }
        let Some((ticks, picture_ticks)) = clock(frame_rate) else {
            return wrong(format!("{} pictures in {} seconds", frame_rate.0, frame_rate.1));
        };
        let macroblocks = (width.div_ceil(16) * height.div_ceil(16)) as usize;
        let pace = match settings.rate {
            Rate::Scale(scale) if !(1..=COARSEST).contains(&i32::from(scale)) => {
                return wrong(format!("a scale of {scale} is not between 1 and {COARSEST}"));
            }
            Rate::Scale(_) => None,
            Rate::Average { bits, limit } => {
                match Pace::new(bits, limit, frame_rate, macroblocks, settings.b_pictures.into()) {
                    Ok(pace) => Some(pace),
                    Err(text) => return wrong(text),
                }
            }
        };
        let stream = Stream {
            width,
            height,
            ticks,
            picture_ticks,
            pixel_aspect: settings.pixel_aspect,
            colour: settings.colour,
            has_b_pictures: settings.b_pictures > 0,
            has_quarter_samples: settings.has_quarter_samples,
            maker: settings.is_like_xvid.then_some("XviD0062"),
        };
        Ok(Self {
            stream,
            crew: Crew::new(threads(settings.threads, macroblocks) - 1, "mpeg4-encode"),
            settings,
            pace,
            locker: Locker::default(),
            small: None,
            last_small: None,
            given: 0,
            key: None,
            waiting: Vec::new(),
            last: None,
            rounds_down: false,
            longest: 0,
            under_way: Vec::new(),
            packets: VecDeque::new(),
            track: TrackId(0),
            pictures: Vec::new(),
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
    /// There are none unless [`Mpeg4Settings::keeps_pictures`] is set.
    pub fn take_pictures(&mut self) -> Vec<Frame> {
        std::mem::take(&mut self.pictures)
    }

    fn take_in(&mut self, frame: &Frame, force_key: bool) -> Result<(), Error> {
        if (frame.width, frame.height) != (self.stream.width, self.stream.height) {
            return Err(Error::Encode(format!(
                "MPEG-4 encoder: a picture of {}x{} instead of {}x{}",
                frame.width, frame.height, self.stream.width, self.stream.height
            )));
        }
        let source = self.load(frame);
        let number = self.given;
        self.given += 1;
        // At a fixed scale without B pictures it is early enough to see how much of
        // a picture could be predicted once it is coded.
        let has_look = self.settings.b_pictures > 0 || self.pace.is_some();
        let small = has_look.then(|| self.shrink(&source));
        let change = small.as_ref().map(|small| self.compare(small, self.small.clone()));
        let is_cut = change.is_some_and(|change| change.is_cut);
        let mut far = change;
        let is_due = self.key.is_none_or(|key| number - key >= u64::from(self.settings.keyframe_interval));
        let is_key = force_key || is_due || is_cut;
        if is_key {
            // Nothing before a key picture needs it.
            self.code_waiting();
            self.key = Some(number);
        } else if let Some(small) = small.as_ref().filter(|_| !self.waiting.is_empty()) {
            let change = self.compare(small, self.last_small.clone());
            let distance = self.waiting.len() + 1;
            far = Some(change);
            if change.inter > change.intra * LARGEST_CHANGE[distance.min(LARGEST_CHANGE.len() - 1)] {
                self.code_waiting();
                far = Some(self.compare(small, self.last_small.clone()));
            }
        }
        self.small.clone_from(&small);
        self.waiting.push(Given { source, pts: frame.pts, number, is_key, is_cut, small, change, far });
        if is_key || self.waiting.len() > usize::from(self.settings.b_pictures) {
            self.code_waiting();
        }
        Ok(())
    }

    /// Makes a small copy of a picture.
    fn shrink(&mut self, source: &Arc<Picture>) -> Promised {
        let look = Arc::new(Look::new(Arc::clone(source), false, Arc::clone(self.crew.desk())));
        self.crew.start(&look, true);
        self.crew.help_until(&mut self.locker, || look.is_done());
        self.crew.drop_job(&look);
        // Passes on what went wrong, if anything did.
        look.result();
        Arc::clone(look.small())
    }

    /// How different a picture is from an earlier one.
    fn compare(&mut self, small: &Promised, before: Option<Promised>) -> Change {
        let rows = (self.stream.height as usize).div_ceil(16);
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
            self.key = Some(given.number);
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
        let planned = self.plan(given, kind);
        let scale = match (self.settings.rate, planned) {
            (_, Some(Planned { scale, .. })) => scale,
            (Rate::Scale(scale), _) if kind == PictureKind::Bidirectional => (i32::from(scale) * 5 + 6) / 4,
            (Rate::Scale(scale), _) => scale.into(),
            (Rate::Average { .. }, None) => COARSEST,
        };
        self.rounds_down = match kind {
            PictureKind::Predicted => !self.rounds_down,
            _ => false,
        };
        let ticks = |number: u64| number * u64::from(self.stream.picture_ticks);
        let second = |number: u64| ticks(number) / u64::from(self.stream.ticks);
        let since = before.as_ref().map_or(0, |(_, number)| second(*number));
        // Vectors are about as long as they were, or a little longer.
        // Four samples more than in the last picture.
        let more = if self.settings.has_quarter_samples { 16 } else { 8 };
        let f_code = (1..7).find(|f_code| self.longest + more < 16 << f_code).unwrap_or(7);
        let opening = Opening {
            kind,
            seconds: (second(given.number) - since) as u32,
            ticks: (ticks(given.number) % u64::from(self.stream.ticks)) as u32,
            rounds_down: self.rounds_down,
            scale: scale.min(COARSEST),
            f_code: [f_code; 2],
        };
        let is_anchor = kind != PictureKind::Bidirectional;
        let since = |anchor: &Option<(Arc<Anchor>, u64)>, until: u64| {
            anchor.as_ref().map_or(1, |(_, number)| until - number) as i32
        };
        let distance = after.as_ref().map_or(1, |(_, number)| since(&before, *number));
        let times = [since(&before, given.number), distance];
        let plan = Plan {
            source: Arc::clone(&given.source),
            shown: (self.stream.width as i32, self.stream.height as i32),
            opening,
            before: before.map(|(anchor, _)| anchor).filter(|_| kind != PictureKind::Intra),
            times,
            after: after.map(|(anchor, _)| anchor),
            has_quarter_samples: self.settings.has_quarter_samples,
            keeps_samples: is_anchor || self.settings.keeps_pictures,
        };
        Started { shot: self.shoot(plan), pts: given.pts, planned }
    }

    fn shoot(&mut self, plan: Plan) -> Arc<Shot> {
        let is_urgent = plan.opening.kind != PictureKind::Bidirectional;
        let shot = Arc::new(Shot::new(plan, Arc::clone(self.crew.desk()), Arc::clone(&self.shelf)));
        self.crew.start(&shot, is_urgent);
        shot
    }

    /// The scale for a bit rate.
    fn plan(&mut self, given: &Given, kind: PictureKind) -> Option<Planned> {
        let pace = self.pace.as_mut()?;
        let is_first = given.is_cut || given.number == 0;
        Some(match kind {
            PictureKind::Bidirectional => pace.plan(given.change?, Role::Between(0), false),
            PictureKind::Intra => pace.plan(given.change?, Role::Key, is_first),
            _ => pace.plan(given.far?, Role::Outer, false),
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
        let Started { mut shot, pts, mut planned } = started;
        let data = loop {
            self.wait_for(&shot);
            let data = shot.finish(self.stream.picture(&shot.opening));
            let (Some(pace), Some(planned)) = (&mut self.pace, &mut planned) else { break data };
            let Some(scale) = pace.finish(*planned, 8 * data.len()) else { break data };
            planned.scale = scale;
            shot = self.shoot(Plan {
                source: Arc::clone(&shot.source),
                shown: shot.shown,
                opening: Opening { scale, ..shot.opening },
                before: shot.before.clone(),
                after: shot.after.clone(),
                times: shot.times,
                has_quarter_samples: self.settings.has_quarter_samples,
                keeps_samples: shot.keeps_samples,
            });
        };
        self.packets.push_back(Packet {
            track: self.track,
            pts,
            keyframe: shot.opening.kind == PictureKind::Intra,
            data: data.into(),
        });
        if !shot.keeps_samples {
            return None;
        }
        let (width, height) = (16 * shot.size.0, 16 * shot.size.1);
        let Anchor { mut picture, mut motion } = take_free(&mut self.anchors).unwrap_or_else(|| {
            Anchor { picture: Picture::new(width, height, MARGIN), motion: Vec::new() }
        });
        shot.put_together(&mut picture);
        if self.settings.keeps_pictures {
            self.pictures.push(self.frame(&picture, pts));
        }
        if !is_anchor {
            self.anchors.push(Arc::new(Anchor { picture, motion }));
            return None;
        }
        picture.luma.extend(0..height);
        for plane in &mut picture.chroma {
            plane.extend(0..height / 2);
        }
        motion.clear();
        shot.motion().for_each(|part| motion.extend_from_slice(part));
        let longest = motion.iter().flat_map(|motion| motion.vectors).flatten();
        self.longest = longest.map(|part| u32::from(part.unsigned_abs())).max().unwrap_or(0);
        let anchor = Arc::new(Anchor { picture, motion });
        self.anchors.push(Arc::clone(&anchor));
        Some(anchor)
    }

    fn frame(&self, picture: &Picture, pts: Duration) -> Frame {
        let (width, height) = (self.stream.width as usize, self.stream.height as usize);
        let crop = |plane: &Plane, width: usize, height: usize| -> Vec<u8> {
            (0..height).flat_map(|y| &plane.row(y)[..width]).copied().collect()
        };
        Frame {
            pts,
            width: self.stream.width,
            height: self.stream.height,
            planes: [
                crop(&picture.luma, width, height),
                crop(&picture.chroma[0], width / 2, height / 2),
                crop(&picture.chroma[1], width / 2, height / 2),
            ],
            strides: [width, width / 2, width / 2],
            concealed_macroblocks: 0,
        }
    }

    /// A copy of the picture with whole macroblocks.
    fn load(&mut self, frame: &Frame) -> Arc<Picture> {
        let (width, height) = (frame.width as usize, frame.height as usize);
        let mut out = take_free(&mut self.sources).unwrap_or_else(|| {
            Picture::new(width.next_multiple_of(16), height.next_multiple_of(16), 0)
        });
        load(&mut out.luma, &frame.planes[0], frame.strides[0], (width, height));
        for (i, plane) in out.chroma.iter_mut().enumerate() {
            load(plane, &frame.planes[i + 1], frame.strides[i + 1], (width / 2, height / 2));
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

impl Encoder for Mpeg4Encoder {
    fn codec(&self) -> Codec {
        Codec::Mpeg4
    }

    fn extra_data(&self) -> Vec<u8> {
        self.stream.headers()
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

/// Parts of a second, 65535 at most, and how many of them a picture lasts.
fn clock((pictures, seconds): (u32, u32)) -> Option<(u32, u32)> {
    const MOST: u64 = 65535;
    if pictures == 0 || seconds == 0 {
        return None;
    }
    let (mut ticks, mut each) = (u64::from(pictures), u64::from(seconds));
    let (mut a, mut b) = (ticks, each);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (ticks, each) = (ticks / a, each / a);
    if ticks > MOST {
        // The nearest with fewer of them.
        each = (each * MOST + ticks / 2) / ticks;
        ticks = MOST;
    }
    (each > 0 && each <= MOST).then_some((ticks as u32, each as u32))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clocks_are_short_and_close() {
        assert_eq!(clock((25, 1)), Some((25, 1)));
        assert_eq!(clock((60, 2)), Some((30, 1)));
        assert_eq!(clock((30_000, 1001)), Some((30_000, 1001)));
        // 16 bits are not enough for this one.
        assert_eq!(clock((1_000_000, 33_333)), Some((65535, 2184)));
        assert_eq!((clock((25, 0)), clock((0, 1)), clock((1, 70_000))), (None, None, None));
    }

    /// In a picture this narrow decoders do not agree on what a vector is coded
    /// against, unless all of them are 0.
    #[test]
    fn a_picture_one_macroblock_wide_has_no_vectors() {
        for (width, has_vectors) in [(16, false), (32, true)] {
            let mut encoder =
                Mpeg4Encoder::new(width, 96, (25, 1), Mpeg4Settings::default()).unwrap();
            for index in 0..4 {
                let plane = |width: usize, height: usize| -> Vec<u8> {
                    let sample = |at: usize| ((at % width * 9) ^ ((at / width + 3 * index) * 5)) as u8;
                    (0..width * height).map(sample).collect()
                };
                let across = width as usize;
                let frame = Frame {
                    pts: Duration::from_millis(40 * index as u64),
                    width,
                    height: 96,
                    planes: [plane(across, 96), plane(across / 2, 48), plane(across / 2, 48)],
                    strides: [across, across / 2, across / 2],
                    concealed_macroblocks: 0,
                };
                encoder.encode(&frame).unwrap();
            }
            encoder.flush().unwrap();
            assert_eq!(encoder.longest > 0, has_vectors, "{width}");
        }
    }
}
