//! How a filter for sound is written down, for those that are not in the first
//! list of [`super`]: an [`Entry`] has its name and its options, and
//! [`Custom`] is what it does.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use lite_encoder::audio::ChannelLayout;

use super::super::stage::{Sound, SoundLink, Spot, Stage};
use super::super::{Names, Options};
use super::{Changed, Later, Stream};
use crate::expression::Expression;
use crate::run::Failure;

/// What `enable` does with a filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Switch {
    /// It has no such option in ffmpeg.
    None,
    /// While it is off, the filter does not see the sound at all.
    Skips,
    /// It goes on, and only what comes out is not used. Instead the sound comes
    /// as it was, but as late as the filter gives it.
    Hears,
}

/// One filter in a list of them.
pub struct Entry {
    pub name: &'static str,
    /// In the order in which they can be given without a name.
    pub options: &'static [Names],
    pub switch: Switch,
    pub new: fn(&Options) -> Result<Custom, String>,
}

/// All that are written like this.
const LISTS: &[&[Entry]] = &[
    super::cleaning::FILTERS,
    super::changing::FILTERS,
    super::measuring::FILTERS,
    super::tones::FILTERS,
    super::curves::FILTERS,
    super::steep::FILTERS,
    super::effects::FILTERS,
    super::space::FILTERS,
    super::volumes::FILTERS,
    super::small::FILTERS,
    super::ears::FILTERS,
];

pub fn all() -> impl Iterator<Item = &'static Entry> {
    LISTS.iter().flat_map(|list| list.iter())
}

pub fn find(name: &str) -> Option<&'static Entry> {
    all().find(|entry| entry.name == name)
}

/// What a filter does at some place.
pub type Made = Result<(Box<dyn Stage<Sound>>, SoundLink), String>;

type Make = dyn Fn(SoundLink, &Spot) -> Made + Send + Sync;
type Late = dyn Fn(SoundLink) -> usize + Send + Sync;

/// Whether sound comes out for ever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Length {
    /// If it comes in like that.
    Same,
    Endless,
}

/// One of these filters, as it was asked for.
#[derive(Clone)]
pub struct Custom {
    /// Whether the same pieces come out as go in, with as many samples and at
    /// the same times.
    pub keeps_count: bool,
    pub length: Length,
    make: Arc<Make>,
    /// How many samples it is late, if it is.
    late: Option<Arc<Late>>,
    /// The only speakers that it knows; other sound is mixed for them.
    pub layout: Option<ChannelLayout>,
    /// As it was written.
    pub text: String,
}

impl fmt::Debug for Custom {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_tuple("Custom").field(&self.text).finish()
    }
}

impl PartialEq for Custom {
    /// Whether both were written the same.
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl Custom {
    /// A filter that can change the number of samples, their times or the
    /// speakers.
    pub fn new(make: impl Fn(SoundLink, &Spot) -> Made + Send + Sync + 'static) -> Self {
        let make = Arc::new(make);
        Custom {
            keeps_count: false,
            length: Length::Same,
            make,
            late: None,
            layout: None,
            text: String::new(),
        }
    }

    /// A filter that leaves all that as it is.
    pub fn steady<F>(make: F) -> Self
    where
        F: Fn(SoundLink, &Spot) -> Result<Box<dyn Stage<Sound>>, String> + Send + Sync + 'static,
    {
        let make = move |link, spot: &Spot| make(link, spot).map(|stage| (stage, link));
        Custom { keeps_count: true, ..Custom::new(make) }
    }

    /// The same, for work that puts new samples in the place of the old ones.
    /// `make` is told of the sound and returns the work.
    pub fn in_place<F, W>(make: F) -> Self
    where
        F: Fn(SoundLink) -> Result<W, String> + Send + Sync + 'static,
        W: FnMut(&mut [f32]) + 'static,
    {
        Custom::steady(move |link, _| {
            let mut work = make(link)?;
            Ok(Box::new(Changed(move |samples: &mut [f32], _| work(samples))))
        })
    }

    /// The same, for work that needs to know what comes later. It gives as many
    /// samples as it gets, but not at once.
    pub fn later<F, S>(make: F) -> Self
    where
        F: Fn(SoundLink, &Spot) -> Result<S, String> + Send + Sync + 'static,
        S: Stream + 'static,
    {
        Custom::steady(move |link, spot| Ok(Later::stage(make(link, spot)?)))
    }

    pub fn with_length(self, length: Length) -> Self {
        Custom { length, ..self }
    }

    /// `late` says how many samples pass before the first one comes out.
    pub fn with_late(self, late: impl Fn(SoundLink) -> usize + Send + Sync + 'static) -> Self {
        Custom { late: Some(Arc::new(late)), ..self }
    }

    pub fn in_layout(self, layout: ChannelLayout) -> Self {
        Custom { layout: Some(layout), ..self }
    }

    pub fn late(&self, link: SoundLink) -> usize {
        self.late.as_ref().map_or(0, |late| late(link))
    }

    pub fn named(self, text: &str) -> Self {
        Custom { text: text.into(), ..self }
    }

    pub fn stage(&self, link: SoundLink, spot: &Spot) -> Made {
        (self.make)(link, spot)
    }
}

/// The variables of `enable`.
pub const ENABLE_NAMES: [&str; 5] = ["n", "t", "pos", "w", "h"];

/// Leaves sound as it is while a filter is switched off.
pub struct Switched {
    pub enable: Expression,
    pub stage: Box<dyn Stage<Sound>>,
    pub switch: Switch,
    pub rate: u32,
    pub count: u64,
    /// Whether the filter was on for each piece that has not come out of it.
    pub waiting: VecDeque<bool>,
    /// The sound as it was, from the first sample that has not come out.
    pub past: VecDeque<f32>,
}

impl Switched {
    /// Take back what the filter made of pieces that it should not change.
    fn give(&mut self, made: VecDeque<Sound>, out: &mut VecDeque<Sound>) {
        for mut sound in made {
            let before = self.past.drain(..sound.samples.len().min(self.past.len()));
            if self.waiting.pop_front() == Some(false) {
                sound.samples.iter_mut().zip(before).for_each(|(sample, before)| *sample = before);
            }
            out.push_back(sound);
        }
    }
}

impl Stage<Sound> for Switched {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let time = sound.start as f64 / f64::from(self.rate);
        let values = [self.count as f64, time, f64::NAN, f64::NAN, f64::NAN];
        self.count += 1;
        // Half and more is on, as in ffmpeg.
        let is_on = self.enable.of(&values).abs() >= 0.5;
        if self.switch == Switch::Hears {
            self.waiting.push_back(is_on);
            self.past.extend(&sound.samples);
            let mut made = VecDeque::new();
            self.stage.push(sound, &mut made)?;
            self.give(made, out);
        } else if is_on {
            self.stage.push(sound, out)?;
        } else {
            out.push_back(sound);
        }
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        let mut made = VecDeque::new();
        let end = self.stage.finish(end, &mut made)?;
        self.give(made, out);
        Ok(end)
    }
}
