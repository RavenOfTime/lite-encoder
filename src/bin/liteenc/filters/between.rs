//! `minterpolate`: another rate, with new pictures between those of the film.

use std::collections::VecDeque;
use std::sync::Arc;

use lite_encoder::filter::{mix, Motion, SceneChange};
use lite_encoder::Error;

use super::more::{Entry, More, Want};
use super::stage::{Layer, Link, Shot, Stage, SECOND};
use super::timing::MAX_PAUSE;
use super::{rate, Options};
use crate::run::Failure;

pub const FILTERS: &[Entry] = &[Entry {
    name: "minterpolate",
    options: &[
        &["fps"], &["mi_mode"], &["mc_mode"], &["me_mode"], &["me"], &["mb_size"], &["search_param"],
        &["vsbmc"], &["scd"], &["scd_threshold"],
    ],
    has_enable: false,
    new: interpolate,
}];

/// Times in files are cut off, by less than this.
const SLACK: i64 = 1000;

/// What is shown between two pictures of the film.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    /// The nearer one.
    Nearest,
    /// Some of both.
    Mixed,
    /// What moves is on its way from one place to the other.
    Moved,
}

fn interpolate(options: &Options) -> Result<More, String> {
    let rate = rate(options.get("fps").unwrap_or("60")).map_err(|e| options.wrong("fps", &e))?;
    let ways = [
        ("dup", Way::Nearest), ("0", Way::Nearest), ("blend", Way::Mixed), ("1", Way::Mixed),
        ("mci", Way::Moved), ("2", Way::Moved),
    ];
    let way = options.choice("mi_mode", Way::Moved, &ways)?;
    // These say how ffmpeg looks for motion. The search here is another one, that
    // is the same for all of them, but what is written has to make sense.
    options.choice("mc_mode", 0, &[("obmc", 0), ("0", 0), ("aobmc", 1), ("1", 1)])?;
    options.choice("me_mode", 0, &[("bidir", 0), ("0", 0), ("bilat", 1), ("1", 1)])?;
    let searches = ["esa", "tss", "tdls", "ntss", "fss", "ds", "hexbs", "epzs", "umh"];
    if options.get("me").is_some_and(|own| !searches.contains(&own)) {
        options.number("me", 8.0, 1.0, 9.0)?;
    }
    options.number("mb_size", 16.0, 4.0, 16.0)?;
    options.number("search_param", 32.0, 4.0, f64::from(i32::MAX))?;
    options.number("vsbmc", 0.0, 0.0, 1.0)?;
    let cuts = [("fdiff", true), ("1", true), ("none", false), ("0", false)];
    let looks = options.choice("scd", true, &cuts)?;
    let limit = options.number("scd_threshold", 10.0, 0.0, 100.0)?;
    Ok(More::of_times(Want::Yuv, move |link, _| {
        let stage = Interpolator {
            rate,
            origin: link.origin,
            way,
            limit: (looks && way != Way::Nearest).then_some(limit),
            cuts: SceneChange::default(),
            known: VecDeque::new(),
            next: None,
            gap: None,
        };
        let unit = f64::from(rate.1) / f64::from(rate.0);
        Ok((Box::new(stage), Link { rate: Some(rate), tick: unit, ..link }))
    }))
}

struct Interpolator {
    /// Pictures in so many seconds.
    rate: (u32, u32),
    origin: i64,
    way: Way,
    /// From what difference on, in percent, a picture begins a new scene.
    limit: Option<f64>,
    cuts: SceneChange,
    /// The last pictures of the film, and whether a scene begins with them.
    known: VecDeque<(Shot, bool)>,
    /// The step that comes next.
    next: Option<i64>,
    /// Where new pictures are being made.
    gap: Option<Gap>,
}

/// Two pictures of the film, and what goes between them.
struct Gap {
    first: Shot,
    second: Shot,
    way: Way,
    /// Found once it is needed.
    motion: Option<Motion>,
}

impl Gap {
    fn at(&mut self, time: i64) -> Result<Shot, Failure> {
        let length = (self.second.time - self.first.time).max(1);
        let share = ((time - self.first.time) as f64 / length as f64).clamp(0.0, 1.0);
        // The middle still belongs to the first one, and times are rounded.
        let near = if share > 0.500_001 { &self.second } else { &self.first };
        let mut made = Shot { time, ..near.clone() };
        let (Some(first), Some(second)) = (&self.first.layer, &self.second.layer) else {
            return Ok(made);
        };
        let picture = match self.way {
            Way::Moved | Way::Mixed if share == 0.0 || share == 1.0 => return Ok(made),
            Way::Nearest => return Ok(made),
            Way::Mixed => mix(&first.picture, &second.picture, share)?,
            Way::Moved => {
                if self.motion.is_none() {
                    self.motion = Some(Motion::new(&first.picture, &second.picture)?);
                }
                match &self.motion {
                    Some(motion) => motion.at(share as f32)?,
                    None => return Ok(made),
                }
            }
        };
        made.layer = Some(Arc::new(Layer { picture, ..Layer::clone(first) }));
        Ok(made)
    }
}

impl Interpolator {
    fn time(&self, step: i64) -> i64 {
        let nanos = i128::from(step) * i128::from(self.rate.1) * i128::from(SECOND);
        let nanos = nanos.div_euclid(i128::from(self.rate.0.max(1)));
        self.origin.saturating_add(i64::try_from(nanos).unwrap_or(i64::MAX))
    }

    /// The nearest step.
    fn step(&self, time: i64) -> i64 {
        let parts = i128::from(time - self.origin) * i128::from(self.rate.0);
        let step = i128::from(self.rate.1.max(1)) * i128::from(SECOND);
        i64::try_from((parts + step / 2).div_euclid(step)).unwrap_or(i64::MAX)
    }
}

impl Stage for Interpolator {
    fn push(&mut self, shot: Shot, _: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let is_cut = match (self.limit, &shot.layer) {
            (Some(limit), Some(layer)) => self.cuts.score(&layer.picture)? * 100.0 >= limit,
            _ => false,
        };
        self.known.push_back((shot, is_cut));
        // As in ffmpeg nothing comes before the third picture, and nothing
        // behind the last but one.
        if self.known.len() < 3 {
            return Ok(());
        }
        let first = self.known.pop_front().map(|(shot, _)| shot);
        if let (Some(first), Some((second, is_cut))) = (first, self.known.front().cloned()) {
            let pause = second.time - first.time;
            if pause > MAX_PAUSE {
                return Err(Failure::from(Error::Demux(format!(
                    "there is no new picture for {} s, so the times must be wrong",
                    pause / SECOND
                ))));
            }
            self.next.get_or_insert(self.step(first.time));
            let way = if is_cut { Way::Nearest } else { self.way };
            self.gap = Some(Gap { first, second, way, motion: None });
        }
        Ok(())
    }

    fn go_on(&mut self, out: &mut VecDeque<Shot>) -> Result<bool, Failure> {
        let (Some(gap), Some(next)) = (&self.gap, self.next) else {
            return Ok(false);
        };
        let time = self.time(next);
        // Times of films are cut off at the end, so a step may seem too late.
        if time > gap.second.time.saturating_add(SLACK) {
            self.gap = None;
            return Ok(false);
        }
        if let Some(gap) = &mut self.gap {
            out.push_back(gap.at(time)?);
        }
        self.next = Some(next + 1);
        Ok(true)
    }

    fn finish(&mut self, end: i64, _: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        Ok(self.next.map_or(end, |next| self.time(next)))
    }
}
