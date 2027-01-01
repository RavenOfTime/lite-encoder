//! What filters have in common that are neither in [`super::looks`] nor in
//! [`super::timing`]: an [`Entry`] says how one is written, and [`More`] is
//! what it does.
//!
//! Each works on the samples it wants. Where those before it are others, they
//! are changed on the way, as ffmpeg does it.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::filter::{to_rgb, to_yuv};
use lite_encoder::Error;

use super::crew::Crew;
use super::flow::Worker;
use super::joints::{Outlook, Rekind};
use super::stage::{Layer, Link, Samples, Shot, Spot, Stage};
use super::{Names, Options};
use crate::maps::Kind;
use crate::run::Failure;

/// One filter in a list of them.
pub struct Entry {
    pub name: &'static str,
    /// In the order in which they can be given without a name.
    pub options: &'static [Names],
    /// Whether it can be switched on and off with `enable`, as in ffmpeg.
    pub has_enable: bool,
    pub new: fn(&Options) -> Result<More, String>,
}

/// All that are written like this.
const LISTS: &[&[Entry]] = &[
    super::palettes::FILTERS,
    super::finders::FILTERS,
    super::colouring::FILTERS,
    super::mixing::FILTERS,
    super::shapes::FILTERS,
    super::formulas::FILTERS,
    super::between::FILTERS,
    super::likeness::FILTERS,
    super::burn::FILTERS,
];

pub fn all() -> impl Iterator<Item = &'static Entry> {
    LISTS.iter().flat_map(|list| list.iter())
}

pub fn find(name: &str) -> Option<&'static Entry> {
    all().find(|entry| entry.name == name)
}

/// One filter with several inputs or outputs, or with sound on one side and
/// pictures on the other.
pub struct JointEntry {
    pub name: &'static str,
    pub options: &'static [Names],
    pub has_enable: bool,
    pub new: fn(&Options) -> Result<Several, String>,
}

const JOINT_LISTS: &[&[JointEntry]] = &[
    super::palettes::JOINTS,
    super::mixing::JOINTS,
    super::sight::JOINTS,
    super::likeness::JOINTS,
    super::channels::JOINTS,
    super::sounds::together::JOINTS,
];

pub fn all_joints() -> impl Iterator<Item = &'static JointEntry> {
    JOINT_LISTS.iter().flat_map(|list| list.iter())
}

pub fn find_joint(name: &str) -> Option<&'static JointEntry> {
    all_joints().find(|entry| entry.name == name)
}

/// What such a filter does with what comes in.
pub type Joined = Result<(Box<dyn Worker>, Vec<Outlook>), String>;

type MakeSeveral = dyn Fn(&[Outlook], &Spot) -> Joined + Send + Sync;

/// One of these, as it was asked for.
#[derive(Clone)]
pub struct Several {
    /// What has to come in. For sound it does not matter what is wanted.
    pub inputs: Vec<(Kind, Want)>,
    pub outputs: Vec<Kind>,
    /// Whether one input in RGB is enough for all of them to become that.
    prefers_rgb: bool,
    /// Whether each sound may have other speakers than the first one.
    pub has_own_layouts: bool,
    make: Arc<MakeSeveral>,
    pub text: String,
}

impl fmt::Debug for Several {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_tuple("Several").field(&self.text).finish()
    }
}

impl PartialEq for Several {
    /// Whether both were written the same.
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl Several {
    pub fn new(
        inputs: Vec<(Kind, Want)>,
        outputs: Vec<Kind>,
        make: impl Fn(&[Outlook], &Spot) -> Joined + Send + Sync + 'static,
    ) -> Self {
        Several {
            inputs,
            outputs,
            prefers_rgb: false,
            has_own_layouts: false,
            make: Arc::new(make),
            text: String::new(),
        }
    }

    pub fn in_rgb(self) -> Self {
        Several { prefers_rgb: true, ..self }
    }

    pub fn with_own_layouts(self) -> Self {
        Several { has_own_layouts: true, ..self }
    }

    /// The samples of an input. Those that take any have to come in the same
    /// ones, and the first of them says in which.
    pub fn samples(&self, input: usize, given: &[Samples]) -> Samples {
        let wants = |input: usize| self.inputs.get(input).map_or(Want::Any, |(_, want)| *want);
        if wants(input) != Want::Planes {
            return wants(input).of(given[input]);
        }
        let mut open = (0..given.len()).filter(|input| wants(*input) == Want::Planes);
        let samples = open.clone().map(|input| Want::Planes.of(given[input]));
        match open.next() {
            Some(first) if !self.prefers_rgb => Want::Planes.of(given[first]),
            _ => samples.max_by_key(|samples| *samples == Samples::Rgb).unwrap_or(Samples::Yuv),
        }
    }

    /// The same, and how it was written.
    pub fn named(self, text: String) -> Self {
        Several { text, ..self }
    }

    pub fn worker(&self, given: &[Outlook], spot: &Spot) -> Joined {
        (self.make)(given, spot)
    }
}

/// The samples that a filter works on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Want {
    Yuv,
    Rgb,
    /// RGB, but the filter turns them into that itself.
    RgbLater,
    /// Whatever comes. It makes new colours of them.
    Planes,
    /// Whatever comes, and the colours stay.
    Any,
}

impl Want {
    /// What pictures are when they come to the filter.
    pub fn of(self, samples: Samples) -> Samples {
        match (self, samples) {
            (Want::Yuv, _) => Samples::Yuv,
            (Want::Rgb, _) | (Want::Planes, Samples::Indexed) => Samples::Rgb,
            _ => samples,
        }
    }
}

/// What a filter does at some place.
pub type Made = Result<(Box<dyn Stage>, Link), String>;

type MakeOne = dyn Fn(Link, &Spot) -> Made + Send + Sync;

/// One of these filters, as it was asked for.
#[derive(Clone)]
pub struct More {
    pub wants: Want,
    /// Whether the times or the number of pictures can be others after it.
    pub is_timing: bool,
    make: Arc<MakeOne>,
    /// As it was written.
    pub text: String,
}

impl fmt::Debug for More {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_tuple("More").field(&self.text).finish()
    }
}

impl PartialEq for More {
    /// Whether both were written the same.
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl More {
    pub fn new(wants: Want, make: impl Fn(Link, &Spot) -> Made + Send + Sync + 'static) -> Self {
        More { wants, is_timing: false, make: Arc::new(make), text: String::new() }
    }

    /// The same, but there can be more or fewer pictures, or at other times.
    pub fn of_times(wants: Want, make: impl Fn(Link, &Spot) -> Made + Send + Sync + 'static) -> Self {
        More { is_timing: true, ..More::new(wants, make) }
    }

    /// Something that is done to every picture alone, and to all the same.
    pub fn same<F>(wants: Want, work: F) -> Self
    where
        F: Fn(&mut Layer) -> Result<(), Error> + Clone + Send + Sync + 'static,
    {
        More::new(wants, move |link, _| {
            let work = work.clone();
            Ok((alone(true, move |layer, _| work(layer)), link))
        })
    }

    /// The same, and parts of the pictures are transparent behind it.
    pub fn see_through(self) -> Self {
        let make = Arc::clone(&self.make);
        let make = move |link, spot: &Spot| {
            make(link, spot).map(|(stage, link)| (stage, Link { has_alpha: true, ..link }))
        };
        More { make: Arc::new(make), ..self }
    }

    /// The same, and how it was written.
    pub fn named(self, text: &str) -> Self {
        More { text: text.into(), ..self }
    }

    pub fn stage(&self, link: Link, spot: &Spot) -> Made {
        (self.make)(link, spot)
    }
}

/// Which picture it is that a filter gets.
#[derive(Debug, Clone, Copy)]
pub struct Moment {
    pub count: u64,
    /// In seconds.
    pub time: f64,
}

/// Changes one picture after the other.
struct Each<F> {
    work: F,
    count: u64,
    /// Whether a picture comes out the same at another time.
    is_steady: bool,
    /// A picture that is shown several times is only changed once.
    last: Option<(Arc<Layer>, Arc<Layer>)>,
}

/// The same as [`each`] for work that does not remember other pictures, so that
/// several can be in work at once.
pub fn alone<F>(is_steady: bool, work: F) -> Box<dyn Stage>
where
    F: FnMut(&mut Layer, Moment) -> Result<(), Error> + Clone + Send + 'static,
{
    Box::new(Crew::new(is_steady, Box::new(work)))
}

/// A stage that does `work` to every picture, one after the other. `is_steady`
/// says whether that is the same at all times.
pub fn each<F>(is_steady: bool, work: F) -> Box<dyn Stage>
where
    F: FnMut(&mut Layer, Moment) -> Result<(), Error> + 'static,
{
    Box::new(Each { work, count: 0, is_steady, last: None })
}

impl<F: FnMut(&mut Layer, Moment) -> Result<(), Error>> Stage for Each<F> {
    fn push(&mut self, mut shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let moment = Moment { count: self.count, time: shot.seconds() };
        self.count += 1;
        let Some(layer) = shot.layer.take() else {
            out.push_back(shot);
            return Ok(());
        };
        let known = self.last.take().filter(|(before, _)| Arc::ptr_eq(before, &layer));
        if let Some((before, after)) = known {
            shot.layer = Some(Arc::clone(&after));
            self.last = Some((before, after));
            out.push_back(shot);
            return Ok(());
        }
        let is_repeated = self.is_steady && Arc::strong_count(&layer) > 1;
        let before = is_repeated.then(|| Arc::clone(&layer));
        let mut changed = Arc::unwrap_or_clone(layer);
        (self.work)(&mut changed, moment)?;
        let after = Arc::new(changed);
        self.last = before.map(|before| (before, Arc::clone(&after)));
        shot.layer = Some(after);
        out.push_back(shot);
        Ok(())
    }
}

/// The samples of a layer as RGB, if they are those of `kind`.
pub fn into_rgb(layer: &mut Layer, kind: YuvKind) -> Result<(), Error> {
    layer.picture = to_rgb(&layer.picture, kind.matrix, kind.range)?;
    Ok(())
}

pub fn into_yuv(layer: &mut Layer, kind: YuvKind) -> Result<(), Error> {
    layer.picture = to_yuv(&layer.picture, kind.matrix, kind.range)?;
    Ok(())
}

/// What makes the pictures of one link those of another one.
pub fn between(from: &Link, to: &Link) -> Vec<Box<dyn Stage>> {
    let (kind, wanted) = (from.kind, to.kind);
    let stage: Box<dyn Stage> = match (from.samples, to.samples) {
        (Samples::Yuv, Samples::Rgb | Samples::Indexed) => {
            alone(true, move |layer, _| into_rgb(layer, kind))
        }
        (Samples::Rgb | Samples::Indexed, Samples::Yuv) => {
            alone(true, move |layer, _| into_yuv(layer, wanted))
        }
        (Samples::Yuv, Samples::Yuv)
            if (kind.matrix, kind.range) != (wanted.matrix, wanted.range) =>
        {
            Box::new(Rekind::new(kind, wanted))
        }
        _ => return Vec::new(),
    };
    vec![stage]
}

/// What has to be done to the pictures of `link` for a filter that wants
/// others, and what they are then.
pub fn prepared(link: Link, wants: Want) -> (Vec<Box<dyn Stage>>, Link) {
    let wanted = Link { samples: wants.of(link.samples), ..link };
    (between(&link, &wanted), wanted)
}

/// A time in seconds as ffmpeg writes it: to a millionth, or finer near 0.
pub fn time_text(seconds: f64) -> String {
    let finer = if seconds == 0.0 { 0.0 } else { (-seconds.abs().log10().floor() - 1.0).max(0.0) };
    let text = format!("{seconds:.*}", 6 + finer as usize);
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// A number as `%g` writes it, with `digits` digits.
pub fn short(number: f64, digits: usize) -> String {
    if number == 0.0 || !number.is_finite() {
        return if number.is_finite() { "0".into() } else { format!("{number}").to_lowercase() };
    }
    let whole = format!("{:.*e}", digits - 1, number);
    let (digits_of, power) = whole.split_once('e').unwrap_or((&whole, "0"));
    let power: i32 = power.parse().unwrap_or(0);
    let trimmed = |text: &str| match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => text.to_string(),
    };
    if power < -4 || power >= digits as i32 {
        let sign = if power < 0 { '-' } else { '+' };
        return format!("{}e{sign}{:02}", trimmed(digits_of), power.abs());
    }
    trimmed(&format!("{:.*}", (digits as i32 - 1 - power).max(0) as usize, number))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_that_meet_are_in_the_same_samples() {
        let input = |want| (Kind::Video, want);
        let inputs = vec![input(Want::Planes), input(Want::Planes), input(Want::Yuv)];
        let joint = Several::new(inputs, vec![Kind::Video], |_, _| unreachable!());
        let all = |joint: &Several, given: [Samples; 3]| [0, 1, 2].map(|at| joint.samples(at, &given));
        let (yuv, rgb) = (Samples::Yuv, Samples::Rgb);
        // The first one says it, or RGB wins. The third one takes only YUV.
        assert_eq!(all(&joint, [yuv, rgb, rgb]), [yuv, yuv, yuv]);
        assert_eq!(all(&joint, [rgb, yuv, yuv]), [rgb, rgb, yuv]);
        let joint = joint.in_rgb();
        assert_eq!(all(&joint, [yuv, rgb, rgb]), [rgb, rgb, yuv]);
        assert_eq!(all(&joint, [yuv, yuv, rgb]), [yuv, yuv, yuv]);
    }

    #[test]
    fn numbers_are_as_short_as_in_c() {
        for (number, text) in [
            (0.0, "0"),
            (0.04, "0.04"),
            (3.0, "3"),
            (1.0 / 3.0, "0.333333"),
            (100_000.0, "100000"),
            (1_234_567.0, "1.23457e+06"),
            (0.000_012_5, "1.25e-05"),
            (-2.5, "-2.5"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
        ] {
            assert_eq!(short(number, 6), text);
        }
    }
}
