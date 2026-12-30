//! Filters that change which pictures there are, and when.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use lite_encoder::filter::{deinterlace, Canvas, Field, Fps, PixelFormat, SceneChange, MAX_SIDE};
use lite_encoder::Error;

use super::colours::Colour;
use super::flow::Piece;
use super::stage::{Layer, Link, Pace, Shot, Stage, SECOND};
use super::{Options, Shape};
use crate::expression::Expression;
use crate::run::Failure;

/// When a picture would be shown for longer than this, the times are taken to
/// be wrong.
pub const MAX_PAUSE: i64 = 3600 * SECOND;

/// Files count time in fractions that are cut off at a nanosecond. This is far
/// more than what is lost, and far less than a step.
const SLACK: i64 = 1000;

/// The most that `reverse` and `loop` keep in memory.
const MOST_KEPT: u64 = 2 << 30;

/// What to do, as it was asked for.
#[derive(Debug, Clone, PartialEq)]
pub enum Timing {
    SetPts(Box<Expression>),
    SetUnit(Box<Expression>),
    Trim(Trim),
    Select(Box<Expression>),
    /// How often again, or `None` for ever. How many pictures, and from which
    /// one or which time on.
    Loop { times: Option<u64>, size: u64, start: u64, time: Option<f64> },
    Tile(Tiles),
    Reverse,
    /// Whether to show both moments of a picture, and whether the first one is
    /// in the rows 0, 2, 4 and so on.
    Deinterlace { is_double: bool, is_top_first: bool },
}

/// In seconds and in numbers of pictures. A picture passes if any of the starts
/// is over and any of the ends is still to come.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Trim {
    pub start: Option<f64>,
    pub end: Option<f64>,
    /// Both of them in units of the time base.
    pts: (Option<f64>, Option<f64>),
    duration: Option<f64>,
    frames: (Option<u64>, Option<u64>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tiles {
    across: u32,
    down: u32,
    count: u32,
    margin: u32,
    padding: u32,
    colour: Colour,
    /// Pictures that are on two tables, and empty places on the first one.
    overlap: u32,
    empty: u32,
}

impl Trim {
    /// Whether it ends the pictures at some time.
    pub fn has_end(&self) -> bool {
        self.end.is_some()
            || self.pts.1.is_some()
            || self.duration.is_some()
            || self.frames.1.is_some()
    }
}

const SETPTS_NAMES: [&str; 19] = [
    "PTS", "N", "T", "TB", "STARTPTS", "STARTT", "FRAME_RATE", "FR", "PREV_INPTS", "PREV_INT",
    "PREV_OUTPTS", "PREV_OUTT", "INTERLACED", "POS", "RTCTIME", "RTCSTART", "S", "SR",
    "SAMPLE_RATE",
];
const SELECT_NAMES: [&str; 25] = [
    "n", "t", "pts", "TB", "selected_n", "prev_selected_n", "prev_pts", "prev_t",
    "prev_selected_pts", "prev_selected_t", "start_pts", "start_t", "key", "pict_type", "scene",
    "I", "P", "B", "PICT_TYPE_I", "PICT_TYPE_P", "PICT_TYPE_B", "interlace_type", "PROGRESSIVE",
    "pos", "concatdec_select",
];

impl Timing {
    pub fn set_pts(options: &Options) -> Result<Self, String> {
        Ok(Timing::SetPts(Box::new(options.expression("expr", "PTS", &SETPTS_NAMES)?)))
    }

    pub fn set_unit(options: &Options) -> Result<Self, String> {
        let names = ["intb", "AVTB", "default", "sr", "SR"];
        Ok(Timing::SetUnit(Box::new(options.expression("expr", "intb", &names)?)))
    }

    pub fn trim(options: &Options) -> Result<Self, String> {
        let number = |name| {
            let given = options.get(name).is_some();
            options.number(name, 0.0, f64::MIN, f64::MAX).map(|number| given.then_some(number))
        };
        let frame = |name| number(name).map(|number| number.map(|number| number.max(0.0) as u64));
        Ok(Timing::Trim(Trim {
            start: options.seconds("start")?,
            end: options.seconds("end")?,
            pts: (number("start_pts")?, number("end_pts")?),
            duration: options.seconds("duration")?.filter(|duration| *duration > 0.0),
            frames: (frame("start_frame")?, frame("end_frame")?),
        }))
    }

    pub fn select(options: &Options) -> Result<Self, String> {
        if options.number("outputs", 1.0, 1.0, 1e9)? != 1.0 {
            return Err(options.wrong("outputs", "there is one output here; use `split` before"));
        }
        Ok(Timing::Select(Box::new(options.expression("expr", "1", &SELECT_NAMES)?)))
    }

    pub fn repeat(options: &Options) -> Result<Self, String> {
        let times = options.number("loop", 0.0, -1.0, 2e9)?;
        Ok(Timing::Loop {
            times: (times >= 0.0).then_some(times as u64),
            size: options.number("size", 0.0, 0.0, 32767.0)? as u64,
            // As in ffmpeg the part starts one picture early, and the time only
            // counts when the number is -1.
            start: (options.number("start", 0.0, -1.0, 9e18)? - 1.0).max(0.0) as u64,
            time: match options.number("start", 0.0, -1.0, 9e18)? < 0.0 {
                true => Some(options.seconds("time")?.unwrap_or(f64::MAX)),
                false => None,
            },
        })
    }

    pub fn tile(options: &Options) -> Result<Self, String> {
        let layout = options.get("layout").unwrap_or("6x5");
        let sides = layout.split_once('x').and_then(|(across, down)| {
            Some((across.trim().parse().ok()?, down.trim().parse().ok()?))
        });
        let (across, down) = sides
            .filter(|sides: &(u32, u32)| (1..=MAX_SIDE).contains(&sides.0) && (1..=MAX_SIDE).contains(&sides.1))
            .ok_or_else(|| options.wrong("layout", &format!("`{layout}` is not a size like 6x5")))?;
        let places = f64::from(across) * f64::from(down);
        let count = match options.number("nb_frames", 0.0, 0.0, places)? {
            0.0 => places,
            count => count,
        };
        Ok(Timing::Tile(Tiles {
            across,
            down,
            count: count as u32,
            margin: options.number("margin", 0.0, 0.0, 1024.0)? as u32,
            padding: options.number("padding", 0.0, 0.0, 1024.0)? as u32,
            colour: options.colour("color", Colour::BLACK)?,
            overlap: options.number("overlap", 0.0, 0.0, count - 1.0)? as u32,
            empty: options.number("init_padding", 0.0, 0.0, count - 1.0)? as u32,
        }))
    }

    pub fn deinterlace(options: &Options, usual: bool) -> Result<Self, String> {
        let modes = [
            ("send_frame", false),
            ("send_field", true),
            ("send_frame_nospatial", false),
            ("send_field_nospatial", true),
            ("0", false),
            ("1", true),
            ("2", false),
            ("3", true),
        ];
        let is_double = options.choice("mode", usual, &modes)?;
        let parities =
            [("tff", true), ("bff", false), ("auto", true), ("0", true), ("1", false), ("-1", true)];
        let is_top_first = options.choice("parity", true, &parities)?;
        if !matches!(options.get("deint"), None | Some("all" | "0")) {
            let reason = "which pictures are interlaced is not known here; all of them is `all`";
            return Err(options.wrong("deint", reason));
        }
        Ok(Timing::Deinterlace { is_double, is_top_first })
    }

    /// Whether it looks at the pictures, or makes others of them.
    pub fn draws(&self) -> bool {
        match self {
            Timing::Tile(_) | Timing::Deinterlace { .. } => true,
            Timing::Select(expression) => expression.uses(&["scene"]),
            _ => false,
        }
    }

    /// Whether pictures come out for ever, by whether they come in like that.
    pub fn is_endless(&self, before: bool) -> Result<bool, String> {
        Ok(match self {
            Timing::Trim(trim) => before && !trim.has_end(),
            Timing::Loop { times: None, size, .. } => before || *size > 0,
            Timing::Reverse if before => {
                return Err("`reverse` starts with the last picture, and there is none".into());
            }
            _ => before,
        })
    }

    /// What it works like for pictures like those of `link`, and what comes out
    /// of it.
    pub fn stage(&self, link: Link) -> Result<(Box<dyn Stage>, Link), String> {
        Ok(match self {
            Timing::SetPts(expression) => (Box::new(SetPts::new((**expression).clone(), &link)), link),
            Timing::SetUnit(expression) => {
                let unit = expression.of(&[link.unit, 1e-6, link.unit, f64::NAN, f64::NAN]);
                if !(1e-9..=1e6).contains(&unit) {
                    return Err(format!("`settb`: {unit} is not a time base"));
                }
                (Box::new(Rounded(unit)), Link { unit, tick: unit, ..link })
            }
            Timing::Trim(trim) => (Box::new(Trimmed::new(*trim, link.unit)), link),
            Timing::Select(expression) => {
                let stage = Select {
                    uses_scene: expression.uses(&["scene"]),
                    expression: (**expression).clone(),
                    unit: link.unit,
                    count: 0,
                    selected: 0,
                    before: [f64::NAN; 3],
                    scene: SceneChange::default(),
                };
                (Box::new(stage), link)
            }
            Timing::Loop { times, size, start, time } => {
                let start = match time {
                    Some(time) => (u64::MAX, ((*time * SECOND as f64) as i64).saturating_sub(SLACK)),
                    None => (*start, i64::MAX),
                };
                (Box::new(Loop::new(*times, *size, start, link.step())), link)
            }
            Timing::Tile(tiles) => {
                let side = |count: u32, side: u32| {
                    u64::from(count) * u64::from(side)
                        + u64::from(count - 1) * u64::from(tiles.padding)
                        + 2 * u64::from(tiles.margin)
                };
                let (width, height) = link.shape.size;
                let (wide, high) = (side(tiles.across, width), side(tiles.down, height));
                let most = u64::from(MAX_SIDE);
                if wide > most || high > most {
                    return Err(format!("`tile`: {wide}x{high} is too large"));
                }
                let size = (wide as u32, high as u32);
                let colour = filter_yuv(tiles.colour, &link)?;
                let empty = Canvas::plain(PixelFormat::Yuv420p, size, colour).map_err(|e| e.to_string())?;
                let new = (tiles.count - tiles.overlap).max(1);
                let rate = link.rate.and_then(|(a, b)| Some((a, b.checked_mul(new)?)));
                let stage = Tile { tiles: *tiles, cell: (width, height), empty, held: VecDeque::new(), is_first: true, last: 0 };
                (Box::new(stage), Link { shape: Shape { size, ..link.shape }, rate, ..link })
            }
            Timing::Reverse => (Box::new(Reverse::default()), link),
            Timing::Deinterlace { is_double, is_top_first } => {
                let rate = match (link.rate, is_double) {
                    (Some((pictures, seconds)), true) => pictures.checked_mul(2).map(|n| (n, seconds)),
                    (rate, _) => rate,
                };
                let stage = Deinterlace {
                    is_double: *is_double,
                    is_top_first: *is_top_first,
                    before: None,
                    now: None,
                    step: link.step().unwrap_or(super::stage::USUAL_STEP),
                };
                (Box::new(stage), Link { rate, ..link })
            }
        })
    }
}

/// Y, U and V of a colour in pictures like those of `link`.
fn filter_yuv(colour: Colour, link: &Link) -> Result<[u8; 3], String> {
    lite_encoder::filter::yuv_of(colour.rgb, link.kind.matrix, link.kind.range)
        .map_err(|e| e.to_string())
}

/// Whether a time is there, which it isn't for infinity and for what is not a
/// number.
fn nanoseconds(seconds: f64) -> Option<i64> {
    let nanos = (seconds * SECOND as f64).round();
    (nanos.abs() < 9e18).then_some(nanos as i64)
}

// ------------------------------------------------------------------- times --

struct SetPts {
    expression: Expression,
    unit: f64,
    rate: f64,
    count: u64,
    first: Option<f64>,
    /// In and out.
    before: [f64; 2],
    /// Of what comes out.
    pace: Pace,
    last_step: i64,
    last: i64,
}

impl SetPts {
    fn new(expression: Expression, link: &Link) -> Self {
        SetPts {
            expression,
            unit: link.unit,
            rate: link.rate.map_or(f64::NAN, |(a, b)| f64::from(a) / f64::from(b)),
            count: 0,
            first: None,
            before: [f64::NAN; 2],
            pace: Pace::default(),
            last_step: 0,
            last: 0,
        }
    }
}

impl Stage for SetPts {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let (time, unit) = (shot.seconds(), self.unit);
        let first = *self.first.get_or_insert(time);
        let [before, before_out] = self.before;
        let new = self.expression.of(&[
            time / unit, self.count as f64, time, unit, first / unit, first, self.rate, self.rate,
            before / unit, before, before_out / unit, before_out, 0.0, f64::NAN, f64::NAN, f64::NAN,
            f64::NAN, f64::NAN, f64::NAN,
        ]) * unit;
        self.count += 1;
        let Some(nanos) = nanoseconds(new) else {
            return Err(Failure::usage(format!(
                "`setpts`: the picture at {time} s gets no time: the value is {new}"
            )));
        };
        self.before = [time, new];
        self.last_step = nanos.saturating_sub(self.last).max(0);
        self.last = nanos;
        self.pace.see(nanos);
        out.push_back(Shot { time: nanos, ..shot });
        Ok(())
    }

    fn finish(&mut self, end: i64, _: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        Ok(match self.pace.count {
            0 => end,
            1 => self.pace.end(),
            _ => self.last.saturating_add(self.last_step),
        })
    }
}

/// Times as whole numbers of a unit.
struct Rounded(f64);

impl Stage for Rounded {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let time = nanoseconds((shot.seconds() / self.0).round() * self.0).unwrap_or(shot.time);
        out.push_back(Shot { time, ..shot });
        Ok(())
    }
}

/// A constant rate.
pub struct Constant {
    fps: Fps<Shot>,
    /// This much is added to all times, so that none is negative. It is a whole
    /// number of steps.
    room: i64,
}

impl Constant {
    pub fn new(rate: (u32, u32), origin: i64) -> Self {
        // Whole multiples of the seconds in the rate are whole steps.
        let seconds = i64::from(rate.1.max(1));
        let room = (200_000 / seconds + 1) * seconds * SECOND;
        let origin = origin.clamp(-room, i64::MAX / 4) + room;
        Constant { fps: Fps::new(rate, Duration::from_nanos(origin as u64)), room }
    }

    fn time(&self, time: i64) -> Duration {
        Duration::from_nanos(time.saturating_add(self.room).max(0) as u64)
    }

    fn give(
        &self,
        given: Option<lite_encoder::filter::Repeated<Shot>>,
        out: &mut VecDeque<Shot>,
    ) -> Result<(), Failure> {
        let Some(given) = given else {
            return Ok(());
        };
        let time = |step| self.fps.time(step).as_nanos() as i64 - self.room;
        let pause = time(given.steps.end - 1) - time(given.steps.start);
        if pause > MAX_PAUSE {
            return Err(Failure::from(Error::Demux(format!(
                "there is no new picture for {} s, so the times must be wrong",
                pause / SECOND
            ))));
        }
        for step in given.steps {
            out.push_back(Shot { time: time(step), ..given.picture.clone() });
        }
        Ok(())
    }
}

impl Stage for Constant {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let time = self.time(shot.time);
        let given = self.fps.push(time, shot);
        self.give(given, out)
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        let given = self.fps.finish(self.time(end));
        let last = given.as_ref().map(|given| self.fps.time(given.steps.end).as_nanos() as i64 - self.room);
        self.give(given, out)?;
        Ok(last.unwrap_or(end))
    }
}

// --------------------------------------------------- which pictures there are --

struct Trimmed {
    trim: Trim,
    count: u64,
    first: Option<i64>,
    /// Where the part ends for sure.
    end: Option<i64>,
    is_over: bool,
}

impl Trimmed {
    fn new(trim: Trim, unit: f64) -> Self {
        let longer = |seconds: Option<f64>, pts: Option<f64>, is_first: bool| {
            let pts = pts.map(|pts| pts * unit);
            match (seconds, pts) {
                (Some(a), Some(b)) => Some(if is_first { a.min(b) } else { a.max(b) }),
                (a, b) => a.or(b),
            }
        };
        let trim = Trim {
            start: longer(trim.start, trim.pts.0, true),
            end: longer(trim.end, trim.pts.1, false),
            ..trim
        };
        Trimmed { trim, count: 0, first: None, end: None, is_over: false }
    }
}

impl Stage for Trimmed {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let Trim { start, end, duration, frames, .. } = self.trim;
        let count = self.count;
        self.count += 1;
        if self.is_over {
            return Ok(());
        }
        let limit = |seconds: f64| nanoseconds(seconds).unwrap_or(i64::MAX).saturating_sub(SLACK);
        let has_begun = (start.is_none() && frames.0.is_none())
            || start.is_some_and(|start| shot.time >= limit(start))
            || frames.0.is_some_and(|frame| count >= frame);
        if !has_begun {
            return Ok(());
        }
        let first = *self.first.get_or_insert(shot.time);
        let last = duration.map(|duration| first.saturating_add(limit(duration)));
        let goes_on = (end.is_none() && last.is_none() && frames.1.is_none())
            || end.is_some_and(|end| shot.time < limit(end))
            || last.is_some_and(|last| shot.time < last)
            || frames.1.is_some_and(|frame| count < frame);
        if !goes_on {
            self.is_over = true;
            self.end = Some(shot.time);
            return Ok(());
        }
        out.push_back(shot);
        Ok(())
    }

    fn finish(&mut self, end: i64, _: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        Ok(self.end.map_or(end, |own| own.min(end)))
    }

    fn is_full(&self) -> bool {
        self.is_over
    }
}

struct Select {
    expression: Expression,
    uses_scene: bool,
    unit: f64,
    count: u64,
    selected: u64,
    /// The times of the first picture, the last one and the last that passed.
    before: [f64; 3],
    scene: SceneChange,
}

impl Stage for Select {
    fn push(&mut self, mut shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let (time, unit) = (shot.seconds(), self.unit);
        if self.count == 0 {
            self.before[0] = time;
        }
        let scene = match &shot.layer {
            Some(layer) if self.uses_scene => {
                let score = self.scene.score(&layer.picture)?;
                shot.tag("lavfi.scene_score", format!("{score:.6}"));
                score
            }
            _ => f64::NAN,
        };
        let [first, last, chosen] = self.before;
        let number = self.selected as f64;
        let value = self.expression.of(&[
            self.count as f64,
            time,
            time / unit,
            unit,
            number,
            if self.selected == 0 { f64::NAN } else { number - 1.0 },
            last / unit,
            last,
            chosen / unit,
            chosen,
            first / unit,
            first,
            f64::from(u8::from(shot.is_key)),
            if shot.is_key { 1.0 } else { 2.0 },
            scene,
            1.0,
            2.0,
            3.0,
            1.0,
            2.0,
            3.0,
            0.0,
            0.0,
            f64::NAN,
            f64::NAN,
        ]);
        self.count += 1;
        self.before[1] = time;
        // Whatever is not 0 is a yes, but not what isn't a number.
        if value != 0.0 && !value.is_nan() {
            self.selected += 1;
            self.before[2] = time;
            out.push_back(shot);
        }
        Ok(())
    }

    fn looks_at_pictures(&self) -> bool {
        self.uses_scene
    }
}

fn check_weight(sum: u64, filter: &str) -> Result<(), Failure> {
    if sum <= MOST_KEPT {
        return Ok(());
    }
    Err(Failure::unsupported(format!(
        "`{filter}` has to keep all of its pictures, and these take more than {} GB: \
         give it a shorter part, or smaller pictures",
        MOST_KEPT >> 30
    )))
}

struct Loop {
    /// `None` for ever.
    left: Option<u64>,
    size: u64,
    start: (u64, i64),
    step: Option<i64>,
    count: u64,
    held: Vec<Shot>,
    held_bytes: u64,
    /// The next of the held pictures to give again, when they are all there.
    next: Option<usize>,
    /// What is added to the times of all that comes.
    moved: i64,
    pace: Pace,
}

impl Loop {
    fn new(times: Option<u64>, size: u64, start: (u64, i64), step: Option<i64>) -> Self {
        Loop {
            left: times,
            size,
            start,
            step,
            count: 0,
            held: Vec::new(),
            held_bytes: 0,
            next: None,
            moved: 0,
            pace: Pace::default(),
        }
    }

    /// The time that the held pictures take together.
    fn length(&self) -> i64 {
        let (Some(first), Some(last)) = (self.held.first(), self.held.last()) else {
            return 0;
        };
        let step = self.step.or(self.pace.step()).unwrap_or(super::stage::USUAL_STEP);
        last.time - first.time + step
    }

    fn begin(&mut self) {
        if self.next.is_none() && !self.held.is_empty() && self.left != Some(0) {
            self.next = Some(0);
            self.moved += self.length();
        }
    }
}

impl Stage for Loop {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        self.pace.see(shot.time);
        let is_part = (self.count >= self.start.0 || shot.time >= self.start.1)
            && (self.held.len() as u64) < self.size
            && self.left != Some(0);
        self.count += 1;
        if is_part {
            self.held_bytes += shot.weight();
            check_weight(self.held_bytes, "loop")?;
            self.held.push(shot.clone());
        }
        out.push_back(Shot { time: shot.time.saturating_add(self.moved), ..shot });
        if is_part && self.held.len() as u64 == self.size {
            self.begin();
        }
        Ok(())
    }

    fn go_on(&mut self, out: &mut VecDeque<Shot>) -> Result<bool, Failure> {
        let Some(next) = self.next.filter(|_| self.left != Some(0)) else {
            return Ok(false);
        };
        let Some(shot) = self.held.get(next) else {
            return Ok(false);
        };
        out.push_back(Shot { time: shot.time.saturating_add(self.moved), ..shot.clone() });
        if next + 1 < self.held.len() {
            self.next = Some(next + 1);
            return Ok(true);
        }
        self.next = Some(0);
        self.left = self.left.map(|left| left - 1);
        if self.left == Some(0) {
            self.held.clear();
            return Ok(false);
        }
        self.moved = self.moved.saturating_add(self.length());
        Ok(true)
    }

    fn finish(&mut self, end: i64, _: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        // Fewer pictures than were asked for are repeated all the same.
        self.begin();
        let more = self.left.map_or(0, |left| left.saturating_sub(1) as i64);
        let rest = if self.next.is_some() { self.length().saturating_mul(more) } else { 0 };
        Ok(end.saturating_add(self.moved).saturating_add(rest))
    }
}

#[derive(Default)]
struct Reverse {
    held: Vec<Shot>,
    bytes: u64,
    /// The times of those that have come out again.
    given: usize,
    times: Vec<i64>,
}

impl Stage for Reverse {
    fn push(&mut self, shot: Shot, _: &mut VecDeque<Shot>) -> Result<(), Failure> {
        self.bytes += shot.weight();
        check_weight(self.bytes, "reverse")?;
        self.times.push(shot.time);
        self.held.push(shot);
        Ok(())
    }

    fn go_on(&mut self, out: &mut VecDeque<Shot>) -> Result<bool, Failure> {
        if self.given == 0 {
            return Ok(false);
        }
        let (Some(shot), Some(&time)) = (self.held.pop(), self.times.get(self.given - 1)) else {
            return Ok(false);
        };
        self.given += 1;
        out.push_back(Shot { time, ..shot });
        Ok(!self.held.is_empty())
    }

    fn finish(&mut self, end: i64, _: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        self.given = 1;
        Ok(end)
    }
}

struct Tile {
    tiles: Tiles,
    cell: (u32, u32),
    empty: Canvas,
    held: VecDeque<Shot>,
    is_first: bool,
    /// How many of those that are held have been on a table before.
    last: usize,
}

impl Tile {
    fn give(&mut self, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let Some(first) = self.held.front().cloned() else {
            return Ok(());
        };
        let Tiles { across, margin, padding, overlap, empty, .. } = self.tiles;
        let skipped = if self.is_first { empty } else { 0 };
        self.is_first = false;
        let mut layer = None;
        if self.held.iter().all(|shot| shot.layer.is_some()) {
            let mut table = self.empty.clone();
            for (place, shot) in (skipped..).zip(&self.held) {
                let corner = |number: u32, side: u32| i64::from(margin + number * (side + padding));
                let x = corner(place % across, self.cell.0);
                let y = corner(place / across, self.cell.1);
                if let Some(layer) = &shot.layer {
                    table.put(&layer.picture, x, y)?;
                }
            }
            layer = Some(Arc::new(Layer::new(table.into_picture(), None)));
        }
        let kept = self.held.len().min(overlap as usize);
        self.held.drain(..self.held.len() - kept);
        self.last = kept;
        out.push_back(Shot { layer, ..first });
        Ok(())
    }
}

impl Stage for Tile {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        self.held.push_back(shot);
        let skipped = if self.is_first { self.tiles.empty } else { 0 };
        if self.held.len() as u32 + skipped >= self.tiles.count {
            self.give(out)?;
        }
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        if self.held.len() > self.last {
            self.give(out)?;
        }
        Ok(end)
    }
}

struct Deinterlace {
    is_double: bool,
    is_top_first: bool,
    before: Option<Arc<Layer>>,
    now: Option<Shot>,
    step: i64,
}

impl Deinterlace {
    fn give(&mut self, after: Option<&Shot>, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let Some(now) = self.now.take() else {
            return Ok(());
        };
        if let Some(after) = after {
            self.step = after.time.saturating_sub(now.time).max(0);
        }
        for is_second in [false, true] {
            if is_second && !self.is_double {
                continue;
            }
            let mut layer = None;
            if let Some(picture) = &now.layer {
                let before = self.before.as_ref().unwrap_or(picture);
                let after = after.and_then(|after| after.layer.as_ref()).unwrap_or(picture);
                let field = Field { is_top: self.is_top_first != is_second, is_second };
                let made = deinterlace([&before.picture, &picture.picture, &after.picture], field)?;
                layer = Some(Arc::new(Layer::new(made, picture.alpha.clone())));
            }
            let time = if is_second { now.time.saturating_add(self.step / 2) } else { now.time };
            let tags = now.tags.clone();
            out.push_back(Shot { time, layer, is_key: now.is_key && !is_second, tags });
        }
        self.before = now.layer;
        Ok(())
    }
}

impl Stage for Deinterlace {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        self.give(Some(&shot), out)?;
        self.now = Some(shot);
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        self.give(None, out)?;
        Ok(end)
    }
}
