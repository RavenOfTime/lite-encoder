//! Pictures and sound on their way from one filter to the next.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use lite_encoder::audio::ChannelLayout;
use lite_encoder::codec::gif::Palette;
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::filter::Picture;
use lite_encoder::media::{Colour, Frame};
use lite_encoder::Error;

use super::crew::Hands;
use super::Shape;
use crate::run::Failure;
use crate::say::note;

/// Times count nanoseconds, and can be negative between two filters.
pub const SECOND: i64 = 1_000_000_000;

/// How long a picture lasts that is the only one.
pub const USUAL_STEP: i64 = SECOND / 25;

/// What the samples of the pictures between two filters are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Samples {
    /// yuv420p.
    Yuv,
    /// gbrp.
    Rgb,
    /// gbrp too, and all the colours are those of the picture's palette.
    Indexed,
}

/// A picture, and how much each of its samples covers.
#[derive(Debug, Clone)]
pub struct Layer {
    /// In the format that [`Samples`] says.
    pub picture: Picture,
    /// As large as luma, 255 for all. Without it everything is covered.
    pub alpha: Option<Picture>,
    /// Only of use with [`Samples::Indexed`].
    pub palette: Option<Arc<Palette>>,
}

impl Layer {
    pub fn new(picture: Picture, alpha: Option<Picture>) -> Self {
        Layer { picture, alpha, palette: None }
    }
}

/// What filters have found out about a picture, by the names of ffmpeg.
pub type Tags = Option<Arc<Vec<(String, String)>>>;

/// Put a finding next to the others, in the place of an older one.
pub fn tag(tags: &mut Tags, name: &str, value: String) {
    let tags = Arc::make_mut(tags.get_or_insert_default());
    match tags.iter_mut().find(|(known, _)| known == name) {
        Some((_, old)) => *old = value,
        None => tags.push((name.to_string(), value)),
    }
}

/// What is seen from some time on.
#[derive(Debug, Clone)]
pub struct Shot {
    pub time: i64,
    /// `None` while only the times are of interest: filters then do no work.
    pub layer: Option<Arc<Layer>>,
    /// Whether it needed no other picture to be decoded.
    pub is_key: bool,
    pub tags: Tags,
}

impl Shot {
    /// Put a finding next to the others, in the place of an older one.
    pub fn tag(&mut self, name: &str, value: String) {
        tag(&mut self.tags, name, value);
    }

    pub fn seconds(&self) -> f64 {
        self.time as f64 / SECOND as f64
    }

    /// The picture for the output, which has no transparency.
    pub fn into_frame(self) -> Result<Option<Frame>, Error> {
        let Some(layer) = self.layer else {
            return Ok(None);
        };
        let frame = Frame::try_from(Arc::unwrap_or_clone(layer).picture)?;
        Ok(Some(Frame { pts: Duration::from_nanos(self.time.max(0) as u64), ..frame }))
    }
}

/// What is known about the pictures between two filters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    pub shape: Shape,
    pub colour: Colour,
    /// What the samples mean, going by the colour. With RGB it says what
    /// becomes of them when a filter needs YUV again.
    pub kind: YuvKind,
    pub samples: Samples,
    /// Whether parts of the pictures can be transparent.
    pub has_alpha: bool,
    /// Pictures per second, as far as it is known.
    pub rate: Option<(u32, u32)>,
    /// The unit of `PTS` and `TB` in expressions, in seconds.
    pub unit: f64,
    /// The unit in which ffmpeg would count the times, as far as it is known,
    /// for what is said about pictures.
    pub tick: f64,
    /// Where a constant rate has a picture.
    pub origin: i64,
}

impl Link {
    /// From one picture to the next.
    pub fn step(&self) -> Option<i64> {
        self.rate.map(|(pictures, seconds)| {
            (i128::from(seconds) * i128::from(SECOND) / i128::from(pictures.max(1))) as i64
        })
    }
}

/// Where a filter stands, and what it is there for.
#[derive(Debug, Clone, Copy, Default)]
pub struct Spot {
    /// Its number among the filters, as they were written.
    pub number: usize,
    /// Whether this is the reading in which it says what it finds.
    pub speaks: bool,
    /// Whether pictures are made, and not only their times.
    pub is_real: bool,
    /// Whether what comes next works on RGB.
    pub gives_rgb: bool,
}

impl Spot {
    /// Say what a filter of this name has found, as ffmpeg does it.
    pub fn say(&self, filter: &str, text: std::fmt::Arguments) {
        if self.speaks {
            note!("[Parsed_{filter}_{}] {text}", self.number);
        }
    }
}

/// Samples of all channels in turn.
#[derive(Debug, Clone)]
pub struct Sound {
    pub samples: Vec<f32>,
    /// The number of the first one for each channel, counted from time 0.
    pub start: i64,
    pub tags: Tags,
}

impl Sound {
    /// Put a finding next to the others, in the place of an older one.
    pub fn tag(&mut self, name: &str, value: String) {
        tag(&mut self.tags, name, value);
    }
}

/// What is known about the sound between two filters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundLink {
    pub layout: ChannelLayout,
    pub rate: u32,
}

impl SoundLink {
    pub fn channels(&self) -> usize {
        self.layout.channels()
    }

    /// How many samples a time is.
    pub fn samples(&self, nanos: i64) -> i64 {
        let number = i128::from(nanos) * i128::from(self.rate);
        let second = i128::from(SECOND);
        i64::try_from((number + second / 2).div_euclid(second)).unwrap_or(i64::MAX)
    }

    /// When a sample is heard.
    pub fn time(&self, sample: i64) -> i64 {
        let nanos = i128::from(sample) * i128::from(SECOND) / i128::from(self.rate.max(1));
        i64::try_from(nanos).unwrap_or(i64::MAX)
    }
}

/// One filter with one input and one output at work, on pictures or on sound.
pub trait Stage<T = Shot> {
    /// Take the next piece and put what is finished into `out`.
    fn push(&mut self, item: T, out: &mut VecDeque<T>) -> Result<(), Failure>;

    /// There is nothing more, and the last piece goes on until `end`. Returns
    /// until when the last one of `out` does.
    fn finish(&mut self, end: i64, out: &mut VecDeque<T>) -> Result<i64, Failure> {
        let _ = out;
        Ok(end)
    }

    /// Go on with something that is too long for one call. It has to be called
    /// until it returns `false`, before anything else is.
    fn go_on(&mut self, out: &mut VecDeque<T>) -> Result<bool, Failure> {
        let _ = out;
        Ok(false)
    }

    /// Whether whatever comes now is not wanted.
    fn is_full(&self) -> bool {
        false
    }

    /// Whether the number of pictures or their times depend on what is in them.
    fn looks_at_pictures(&self) -> bool {
        false
    }

    /// These threads are there for what can be done at the same time.
    fn use_hands(&mut self, hands: &Hands) {
        let _ = hands;
    }
}

/// Stages one after the other. Pictures or sound are asked for at the end, and
/// each piece goes as far as it can before the next one is made.
pub struct Line<T = Shot> {
    stages: Vec<Place<T>>,
    /// What no stage has seen.
    waiting: VecDeque<T>,
    /// Once there is nothing more, the stage to tell so next, and the end of
    /// what came before it.
    ending: Option<(usize, i64)>,
}

/// A stage and what has come out of it.
struct Place<T> {
    stage: Box<dyn Stage<T>>,
    made: VecDeque<T>,
    /// Whether it may have more to give without another piece.
    is_busy: bool,
}

impl<T> Line<T> {
    pub fn new(stages: Vec<Box<dyn Stage<T>>>) -> Self {
        let place = |stage| Place { stage, made: VecDeque::new(), is_busy: false };
        let stages = stages.into_iter().map(place).collect();
        Line { stages, waiting: VecDeque::new(), ending: None }
    }

    pub fn push(&mut self, item: T) {
        self.waiting.push_back(item);
    }

    /// There is nothing more to push, and the last piece goes on until `end`.
    pub fn finish(&mut self, end: i64) {
        if self.ending.is_none() {
            let full = self.stages.iter().rposition(|place| place.stage.is_full());
            self.ending = Some((full.unwrap_or(0), end));
        }
    }

    /// Whether whatever is pushed now is of no use.
    pub fn is_full(&self) -> bool {
        self.stages.iter().any(|place| place.stage.is_full())
    }

    pub fn looks_at_pictures(&self) -> bool {
        self.stages.iter().any(|place| place.stage.looks_at_pictures())
    }

    /// When the last piece that came out ends. Only known when all are out.
    pub fn end(&self) -> Option<i64> {
        self.ending.filter(|(next, _)| *next == self.stages.len()).map(|(_, end)| end)
    }

    /// The next piece, or `None` if another one has to be pushed first, or if
    /// this was the last one.
    pub fn next(&mut self) -> Result<Option<T>, Failure> {
        loop {
            let last = self.stages.iter().rposition(|place| place.is_busy || !place.made.is_empty());
            let (item, next) = match last {
                Some(at) => {
                    let Place { stage, made, is_busy } = &mut self.stages[at];
                    let Some(item) = made.pop_front() else {
                        *is_busy = stage.go_on(made)?;
                        continue;
                    };
                    (item, at + 1)
                }
                None => match (self.waiting.pop_front(), self.ending) {
                    (Some(item), _) => (item, 0),
                    (None, Some((at, end))) if at < self.stages.len() => {
                        let Place { stage, made, is_busy } = &mut self.stages[at];
                        let end = stage.finish(end, made)?;
                        *is_busy = true;
                        self.ending = Some((at + 1, end));
                        continue;
                    }
                    (None, _) => return Ok(None),
                },
            };
            let Some(Place { stage, made, is_busy }) = self.stages.get_mut(next) else {
                return Ok(Some(item));
            };
            stage.push(item, made)?;
            *is_busy = true;
        }
    }
}

/// Follows the times of a row of pictures.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pace {
    first: Option<i64>,
    last: i64,
    pub count: u64,
}

impl Pace {
    pub fn see(&mut self, time: i64) {
        self.first.get_or_insert(time);
        self.last = time;
        self.count += 1;
    }

    /// From one picture to the next on average, if there were two.
    pub fn step(&self) -> Option<i64> {
        let first = self.first?;
        let steps = i64::try_from(self.count).ok()?.checked_sub(1).filter(|steps| *steps > 0)?;
        Some(self.last.saturating_sub(first) / steps).filter(|step| *step > 0)
    }

    pub fn last(&self) -> Option<i64> {
        self.first.map(|_| self.last)
    }

    /// Until when the last one is seen if nothing else is known.
    pub fn end(&self) -> i64 {
        self.last.saturating_add(self.step().unwrap_or(USUAL_STEP))
    }
}
