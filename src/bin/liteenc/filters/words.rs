//! `drawtext`: letters on pictures.

use std::cell::RefCell;
use std::sync::Arc;

use lite_encoder::filter::{yuv_of, Picture};
use lite_encoder::text::{installed, Clip, Font, Ink, Layout, Line, Mask, Outline, Place, Setting};
use lite_encoder::Error;

use super::colours::Colour;
use super::stage::{Layer, Link};
use super::{rate, Options};
use crate::clock::{Moment, Zone};
use crate::expression::Expression;
use crate::say::caution;

const NAMES: [&str; 32] = [
    "main_w", "w", "W", "main_h", "h", "H", "sar", "dar", "hsub", "vsub", "n", "t", "text_w", "tw",
    "text_h", "th", "line_h", "lh", "max_glyph_a", "ascent", "max_glyph_d", "descent",
    "max_glyph_w", "max_glyph_h", "font_a", "font_d", "top_a", "bottom_d", "x", "y", "duration",
    "pict_type",
];
const WIDTH: usize = 0;
const COUNT: usize = 10;
const TEXT: usize = 12;
const X: usize = 28;
const Y: usize = 29;

/// What an unnamed font size stands for, with a font file and without.
const USUAL_SIZE: [&str; 2] = ["16", "12"];

/// The largest letters that anyone draws.
const MAX_FONT_SIZE: f64 = 8000.0;

/// `drawtext` as it was asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Words {
    font: Face,
    source: Source,
    timecode: Option<Timecode>,
    size: Expression,
    /// Of the letters. The second one is written anew for every picture.
    colour: Colour,
    colour_text: Option<Vec<Piece>>,
    alpha: Expression,
    corner: [Expression; 2],
    border: (f32, Colour),
    shadow: ([i32; 2], Colour),
    /// The colour behind the text, and how far it goes beyond it at the top, on
    /// the right, at the bottom and on the left.
    back: Option<(Colour, [i32; 4])>,
    /// The size of the box, or that of the text.
    room: [Option<f32>; 2],
    /// Where the lines are in it across and down: 0 to begin, 0.5, or 1 to end.
    align: [f32; 2],
    /// What `y` is the place of.
    level: Level,
    line_gap: f32,
    tab: u32,
    joins: bool,
    stays_inside: bool,
    /// The number of the first picture, except for a timecode.
    first: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    /// The top of the highest letter of the first line.
    Text,
    /// What the letters of the first line stand on.
    Baseline,
    /// What the font calls its top.
    Font,
}

/// A font that has been read.
#[derive(Clone)]
struct Face {
    name: String,
    font: Arc<Font>,
}

impl PartialEq for Face {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl std::fmt::Debug for Face {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Face({})", self.name)
    }
}

/// Where the text is from.
#[derive(Debug, Clone, PartialEq)]
struct Source {
    pieces: Vec<Piece>,
    /// The file to read again after so many pictures.
    file: Option<(String, u64)>,
    expands: bool,
}

/// A part of a text.
#[derive(Debug, Clone, PartialEq)]
enum Piece {
    Plain(String),
    /// The number of the picture.
    Number,
    /// Its time, moved by so many seconds.
    Time(TimeFormat, f64),
    /// What the clock says while it is drawn, here or in Greenwich.
    Now(bool, String),
    Value(Box<Expression>),
    /// A whole number, with at least so many digits.
    Whole(Box<Expression>, Radix, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Radix {
    Decimal,
    Unsigned,
    Hex,
    HexCapital,
}

#[derive(Debug, Clone, PartialEq)]
enum TimeFormat {
    Seconds,
    /// Hours, minutes and seconds, where the flag starts again after a day.
    Clock(bool),
    /// As the date it is after the start of 1970, here or in Greenwich.
    Date(bool, String),
}

/// The time of a picture as film editors write it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Timecode {
    start: u64,
    /// How many numbers a second has.
    base: u64,
    /// How many numbers are left out in most minutes, so that it keeps up with a
    /// rate like 29.97.
    drop: u64,
    is_one_day: bool,
}

/// What each picture needs to know.
#[derive(Clone, Copy)]
struct Moments<'a> {
    count: u64,
    time: f64,
    values: &'a [f64],
    zone: &'a Zone,
}

const USUAL_DATE: &str = "%Y-%m-%d %H:%M:%S";

impl Words {
    pub fn new(options: &Options) -> Result<Self, String> {
        for name in ["text_source", "basetime"] {
            if options.get(name).is_some() {
                return Err(options.wrong(name, "this is not done here"));
            }
        }
        if options.get("ft_load_flags").is_some_and(|flags| {
            flags.split('+').any(|flag| !["default", "no_hinting", "no_autohint", ""].contains(&flag))
        }) {
            return Err(options.wrong("ft_load_flags", "letters are always drawn without hints here"));
        }
        let expression = |name, usual| options.expression(name, usual, &NAMES);
        let colour = |name, usual: &str| options.colour(name, Colour::parse(usual)?);
        let whole = |name, usual| options.number(name, usual, -1e6, 1e6).map(|value| value as i32);
        let file = options.get("fontfile");
        let expands = options.choice(
            "expansion",
            Some(true),
            &[("none", Some(false)), ("normal", Some(true)), ("strftime", None), ("0", Some(false)), ("1", Some(true)), ("2", None)],
        )?;
        let expands = expands.ok_or_else(|| options.wrong("expansion", "write `%{localtime}` instead of strftime"))?;
        let timecode = Timecode::of(options)?;
        let source = match (options.get("text"), options.get("textfile")) {
            (Some(_), Some(_)) => return Err(options.wrong("textfile", "give this or `text`")),
            (Some(text), None) => Source { pieces: pieces(text, expands)?, file: None, expands },
            (None, Some(path)) => {
                let text = std::fs::read(path).map_err(|e| options.wrong("textfile", &format!("{path}: {e}")))?;
                let again = options.number("reload", 0.0, 0.0, 1e9)? as u64;
                let file = (again > 0).then(|| (path.to_string(), again));
                Source { pieces: pieces(&String::from_utf8_lossy(&text), expands)?, file, expands }
            }
            (None, None) if timecode.is_some() => Source { pieces: Vec::new(), file: None, expands },
            (None, None) => return Err(options.wrong("text", "say what to write, or give a `textfile`")),
        };
        let edge = {
            let text = options.get("boxborderw").unwrap_or("0");
            let sides: Option<Vec<i32>> = text.split('|').map(|side| side.trim().parse().ok()).collect();
            match sides.as_deref() {
                Some([all]) => Ok([*all; 4]),
                Some([down, across]) => Ok([*down, *across, *down, *across]),
                Some([top, across, bottom]) => Ok([*top, *across, *bottom, *across]),
                Some([top, right, bottom, left]) => Ok([*top, *right, *bottom, *left]),
                _ => Err(options.wrong("boxborderw", &format!("`{text}` is not a width, or up to four like 5|10"))),
            }?
        };
        let is_boxed = options.flag("box", false)?;
        let room = |name| -> Result<Option<f32>, String> {
            let size = options.number(name, 0.0, 0.0, 1e6)? as f32;
            Ok(Some(size).filter(|size| *size > 0.0))
        };
        let mut align = [0.0; 2];
        for word in options.get("text_align").unwrap_or("").split(['+', '|']) {
            match word {
                "" => {}
                "L" | "left" => align[0] = 0.0,
                "C" | "center" => align[0] = 0.5,
                "R" | "right" => align[0] = 1.0,
                "T" | "top" => align[1] = 0.0,
                "M" | "middle" => align[1] = 0.5,
                "B" | "bottom" => align[1] = 1.0,
                _ => return Err(options.wrong("text_align", &format!("`{word}` is not known; there are L, C, R, T, M and B"))),
            }
        }
        let levels = [
            ("text", Level::Text),
            ("baseline", Level::Baseline),
            ("font", Level::Font),
            ("0", Level::Text),
            ("1", Level::Baseline),
            ("2", Level::Font),
        ];
        Ok(Words {
            font: Face::new(file, options.get("font"))?,
            source,
            timecode,
            size: expression("fontsize", USUAL_SIZE[usize::from(file.is_none())])?,
            colour: colour("fontcolor", "black")?,
            colour_text: match options.get("fontcolor_expr").filter(|text| !text.is_empty()) {
                Some(text) => Some(pieces(text, true)?),
                None => None,
            },
            alpha: expression("alpha", "1")?,
            corner: [expression("x", "0")?, expression("y", "0")?],
            border: (options.number("borderw", 0.0, -1e6, 200.0)?.max(0.0) as f32, colour("bordercolor", "black")?),
            shadow: ([whole("shadowx", 0.0)?, whole("shadowy", 0.0)?], colour("shadowcolor", "black")?),
            back: is_boxed.then_some((colour("boxcolor", "white")?, edge)),
            room: [room("boxw")?, room("boxh")?],
            align,
            level: options.choice("y_align", Level::Text, &levels)?,
            line_gap: whole("line_spacing", 0.0)? as f32,
            tab: options.number("tabsize", 4.0, 0.0, 1000.0)? as u32,
            joins: options.flag("text_shaping", true)?,
            stays_inside: options.flag("fix_bounds", false)?,
            first: options.number("start_number", 0.0, 0.0, 4e9)? as u64,
        })
    }

    /// Whether the number of a picture says what is drawn on it.
    pub fn counts(&self) -> bool {
        let is_counted = |piece: &Piece| match piece {
            Piece::Number => true,
            Piece::Value(value) | Piece::Whole(value, ..) => value.uses(&["n"]),
            _ => false,
        };
        let pieces = self.source.pieces.iter().chain(self.colour_text.iter().flatten());
        self.timecode.is_some()
            || self.source.file.is_some()
            || pieces.into_iter().any(is_counted)
            || self.expressions().iter().any(|value| value.uses(&["n"]))
    }

    /// Whether it draws the same on all pictures.
    pub fn is_steady(&self) -> bool {
        let is_plain = |piece: &Piece| matches!(piece, Piece::Plain(_));
        self.timecode.is_none()
            && self.source.file.is_none()
            && self.colour_text.is_none()
            && self.source.pieces.iter().all(is_plain)
            && !self.expressions().iter().any(|value| value.changes(&["n", "t"]))
    }

    fn expressions(&self) -> [&Expression; 4] {
        [&self.size, &self.alpha, &self.corner[0], &self.corner[1]]
    }

    pub fn at_work(&self, link: &Link) -> Result<Writer, String> {
        let (width, height) = (f64::from(link.shape.size.0), f64::from(link.shape.size.1));
        let [sar, dar] = link.shape.aspects();
        let mut values = [f64::NAN; NAMES.len()];
        values[..10].copy_from_slice(&[width, width, width, height, height, height, sar, dar, 1.0, 1.0]);
        let kind = link.kind;
        let yuv = move |colour: Colour| yuv_of(colour.rgb, kind.matrix, kind.range).map_err(|e| e.to_string());
        // An unknown colour is better found now than in the middle of a film.
        yuv(self.colour)?;
        Ok(Writer { words: self.clone(), values, yuv: Arc::new(yuv), zone: Zone::local(), set: None, drawn: None })
    }
}

impl Face {
    fn new(file: Option<&str>, name: Option<&str>) -> Result<Self, String> {
        thread_local! {
            /// A command line is read more than once, and fonts can be large.
            static KNOWN: RefCell<Vec<Face>> = const { RefCell::new(Vec::new()) };
        }
        let key = file.map_or_else(|| format!("font {}", name.unwrap_or("Sans")), |file| format!("file {file}"));
        if let Some(face) = KNOWN.with_borrow(|known| known.iter().find(|face| face.name == key).cloned()) {
            return Ok(face);
        }
        let font = match (file, name) {
            (Some(file), _) => {
                let wrong = |e: String| format!("`drawtext`: fontfile: {file}: {e}");
                let data = std::fs::read(file).map_err(|e| wrong(e.to_string()))?;
                Font::new(data).map_err(|e| wrong(e.to_string()))?
            }
            (None, name) => {
                let name = name.unwrap_or("Sans");
                let (font, family) = installed(name).map_err(|e| format!("`drawtext`: font: {e}"))?;
                let asked = name.split([':', ',']).next().unwrap_or("").trim();
                let is_kind = ["", "sans", "serif", "mono", "monospace", "sans-serif", "sans serif"];
                if !asked.eq_ignore_ascii_case(&family) && !is_kind.contains(&asked.to_lowercase().as_str()) {
                    caution!("drawtext: `{asked}` is not installed, and `{family}` takes its place");
                }
                font
            }
        };
        let face = Face { name: key, font: Arc::new(font) };
        KNOWN.with_borrow_mut(|known| known.push(face.clone()));
        Ok(face)
    }
}

// ---------------------------------------------------------------- the text --

/// The parts of a text with `%{...}` in it. A backslash takes the meaning from
/// what is behind it.
fn pieces(text: &str, expands: bool) -> Result<Vec<Piece>, String> {
    if !expands {
        return Ok(vec![Piece::Plain(text.to_string())]);
    }
    let mut pieces = Vec::new();
    let mut plain = String::new();
    let mut rest = text.chars();
    while let Some(c) = rest.next() {
        match c {
            '\\' => plain.extend(rest.next()),
            '%' if rest.as_str().starts_with('{') => {
                rest.next();
                let words = arguments(&mut rest).ok_or_else(|| format!("`drawtext`: a `}}` is missing in `{text}`"))?;
                if !plain.is_empty() {
                    pieces.push(Piece::Plain(std::mem::take(&mut plain)));
                }
                pieces.push(Piece::new(&words)?);
            }
            '%' => {
                return Err(format!("`drawtext`: text: `%` begins something like `%{{pts}}` in `{text}`; write `\\\\%` for the sign, or `expansion=none`"));
            }
            c => plain.push(c),
        }
    }
    if !plain.is_empty() {
        pieces.push(Piece::Plain(plain));
    }
    Ok(pieces)
}

/// What is between the colons up to the closing bracket.
fn arguments(rest: &mut std::str::Chars) -> Option<Vec<String>> {
    let mut words = vec![String::new()];
    let mut is_quoted = false;
    loop {
        let word = words.last_mut()?;
        match rest.next()? {
            '\'' => is_quoted = !is_quoted,
            '\\' if !is_quoted => word.push(rest.next()?),
            ':' if !is_quoted => words.push(String::new()),
            '}' if !is_quoted => return Some(words),
            c => word.push(c),
        }
    }
}

impl Piece {
    fn new(words: &[String]) -> Result<Self, String> {
        let name = words[0].trim();
        let wrong = |reason: String| format!("`drawtext`: `%{{{}}}`: {reason}", words.join(":"));
        let word = |place: usize| words.get(place).map(String::as_str).filter(|word| !word.is_empty());
        let expression = |place| {
            let text = word(place).ok_or_else(|| wrong("a value is missing".into()))?;
            Expression::new(text, &NAMES).map(Box::new).map_err(wrong)
        };
        // Formats may have colons.
        let format = |from: usize| match words.get(from..).filter(|words| !words.is_empty()) {
            Some(words) => words.join(":"),
            None => USUAL_DATE.to_string(),
        };
        let most = match name {
            "n" | "frame_num" | "pict_type" => 1,
            "e" | "expr" => 2,
            "eif" => 4,
            _ => usize::MAX,
        };
        if words.len() > most {
            return Err(wrong(format!("there is too much behind `{name}`")));
        }
        Ok(match name {
            "n" | "frame_num" => Piece::Number,
            "e" | "expr" => Piece::Value(expression(1)?),
            "eif" => {
                let radix = match word(2) {
                    Some("d") => Radix::Decimal,
                    Some("u") => Radix::Unsigned,
                    Some("x") => Radix::Hex,
                    Some("X") => Radix::HexCapital,
                    _ => return Err(wrong("the format has to be d, u, x or X".into())),
                };
                let digits = word(3).map_or(Ok(0), |digits| {
                    digits.trim().parse().ok().filter(|digits| *digits < 100).ok_or_else(|| wrong(format!("`{digits}` is not a number of digits")))
                })?;
                Piece::Whole(expression(1)?, radix, digits)
            }
            "pts" => {
                let moved = word(2).map_or(Ok(0.0), |time| {
                    let (sign, time) = time.strip_prefix('-').map_or((1.0, time), |time| (-1.0, time));
                    let seconds = crate::args::read_time(time).map(|time| sign * time.as_secs_f64());
                    seconds.ok_or_else(|| wrong(format!("`{time}` is not a time")))
                })?;
                let format = match word(1).unwrap_or("flt") {
                    "flt" => TimeFormat::Seconds,
                    "hms" => TimeFormat::Clock(word(3) == Some("24HH")),
                    kind @ ("gmtime" | "localtime") => TimeFormat::Date(kind == "localtime", format(3)),
                    other => return Err(wrong(format!("`{other}` is not known; there are flt, hms, gmtime and localtime"))),
                };
                Piece::Time(format, moved)
            }
            "gmtime" | "localtime" => Piece::Now(name == "localtime", format(1)),
            "metadata" | "pict_type" => return Err(wrong(format!("`{name}` is not done here"))),
            _ => return Err(wrong(format!("`{name}` is not known; there are pts, n, localtime, gmtime, e and eif"))),
        })
    }

    fn write(&self, now: &Moments, text: &mut String) {
        let date = |is_here: bool, micros: i64, format: &str| {
            let ahead = if is_here { now.zone.ahead(micros.div_euclid(1_000_000)) } else { 0 };
            Moment::new(micros, ahead).text(format)
        };
        match self {
            Piece::Plain(plain) => *text += plain,
            Piece::Number => *text += &now.count.to_string(),
            Piece::Value(value) => *text += &format!("{:.6}", value.of(now.values)),
            Piece::Whole(value, radix, digits) => {
                let value = value.of(now.values) as i32;
                let digits = *digits;
                *text += &match radix {
                    // The sign is one of them.
                    Radix::Decimal => format!("{value:0digits$}"),
                    Radix::Unsigned => format!("{:0digits$}", value as u32),
                    Radix::Hex => format!("{:0digits$x}", value as u32),
                    Radix::HexCapital => format!("{:0digits$X}", value as u32),
                };
            }
            Piece::Time(format, moved) => {
                let time = now.time + moved;
                match format {
                    TimeFormat::Seconds => *text += &format!("{time:.6}"),
                    TimeFormat::Clock(is_one_day) => {
                        let millis = (time * 1000.0).round() as i64;
                        let sign = if millis < 0 { '-' } else { ' ' };
                        let millis = millis.unsigned_abs();
                        let hours = millis / 3_600_000;
                        let hours = if *is_one_day { hours % 24 } else { hours };
                        let (minutes, seconds) = (millis / 60_000 % 60, millis / 1000 % 60);
                        *text += &format!("{sign}{hours:02}:{minutes:02}:{seconds:02}.{:03}", millis % 1000);
                    }
                    TimeFormat::Date(is_here, format) => *text += &date(*is_here, (time * 1e6).round() as i64, format),
                }
            }
            Piece::Now(is_here, format) => {
                let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
                *text += &date(*is_here, since.map_or(0, |since| since.as_micros() as i64), format);
            }
        }
    }
}

impl Timecode {
    fn of(options: &Options) -> Result<Option<Self>, String> {
        let Some(text) = options.get("timecode") else {
            return Ok(None);
        };
        let wrong = || options.wrong("timecode", &format!("`{text}` is not a time like 01:02:03:04"));
        let given = options.get("timecode_rate").unwrap_or("0");
        let (pictures, rate_seconds) = rate(given).map_err(|_| options.wrong("rate", "a timecode needs a rate, such as 25 or 30000/1001"))?;
        let base = u64::from(pictures).div_ceil(u64::from(rate_seconds).max(1)).max(1);
        let numbers: Option<Vec<u64>> = text.split([':', ';', '.']).map(|part| part.parse().ok()).collect();
        let Some([hours, minutes, seconds, frames]) = numbers.as_deref().and_then(|numbers| <[u64; 4]>::try_from(numbers).ok()) else {
            return Err(wrong());
        };
        if minutes > 59 || seconds > 59 || frames >= base || hours > 99 {
            return Err(wrong());
        }
        let drops = text.contains([';', '.']);
        if drops && (base % 30 != 0 || pictures.is_multiple_of(rate_seconds)) {
            return Err(options.wrong("timecode", "only rates like 30000/1001 leave numbers out, which `;` asks for"));
        }
        let drop = if drops { base / 15 } else { 0 };
        let minute = hours * 60 + minutes;
        let start = (minute * 60 + seconds) * base + frames - drop * (minute - minute / 10);
        Ok(Some(Timecode { start, base, drop, is_one_day: options.flag("tc24hmax", false)? }))
    }

    fn text(&self, count: u64) -> String {
        let (base, drop) = (self.base, self.drop);
        let mut number = self.start + count;
        // Every minute but each tenth one starts with a higher number.
        let (ten, one) = (600 * base - 9 * drop, 60 * base - drop);
        if drop > 0 {
            let (tens, rest) = (number / ten, number % ten);
            number += 9 * drop * tens + if rest >= drop { drop * ((rest - drop) / one) } else { 0 };
        }
        let seconds = number / base;
        let hours = seconds / 3600;
        let hours = if self.is_one_day { hours % 24 } else { hours };
        let mark = if drop > 0 { ';' } else { ':' };
        format!("{hours:02}:{:02}:{:02}{mark}{:02}", seconds / 60 % 60, seconds % 60, number % base)
    }
}

// --------------------------------------------------------------- the letters --

type ToYuv = Arc<dyn Fn(Colour) -> Result<[u8; 3], String> + Send + Sync>;

/// Writes on one picture after the other.
#[derive(Clone)]
pub struct Writer {
    words: Words,
    values: [f64; NAMES.len()],
    yuv: ToYuv,
    zone: Zone,
    /// The text and the size that were set last, and how.
    set: Option<(String, f32, Arc<Layout>)>,
    drawn: Option<Drawn>,
}

/// Letters that can be put into more than one picture.
#[derive(Clone)]
struct Drawn {
    layout: Arc<Layout>,
    /// Where they are within a sample.
    part: [i64; 2],
    letters: Mask,
    /// The same with their border.
    edge: Option<Mask>,
}

/// Places are as fine as that part of a sample.
const FINE: f64 = 16.0;

impl Writer {
    pub fn run(&mut self, layer: &mut Layer, count: u64, time: f64) -> Result<(), Error> {
        let place = count;
        let count = count + self.words.first;
        (self.values[COUNT], self.values[COUNT + 1]) = (count as f64, time);
        let file = self.words.source.file.as_ref().filter(|(_, again)| count.is_multiple_of(*again));
        if let Some((path, _)) = file {
            // While somebody writes it there may be nothing to read.
            if let Some(text) = std::fs::read(path).ok().and_then(|text| String::from_utf8(text).ok()) {
                if let Ok(pieces) = pieces(&text, self.words.source.expands) {
                    self.words.source.pieces = pieces;
                }
            }
        }
        let words = &self.words;
        let now = Moments { count, time, values: &self.values, zone: &self.zone };
        let mut text = String::new();
        words.source.pieces.iter().for_each(|piece| piece.write(&now, &mut text));
        if let Some(timecode) = &words.timecode {
            text += &timecode.text(place);
        }
        let mut colour = words.colour;
        if let Some(pieces) = &words.colour_text {
            let mut name = String::new();
            pieces.iter().for_each(|piece| piece.write(&now, &mut name));
            colour = Colour::parse(&name).map_err(|e| Error::Spec(format!("`drawtext`: fontcolor_expr: {e}")))?;
        }
        let size = words.size.of(&self.values);
        if !(1.0..=MAX_FONT_SIZE).contains(&size) {
            return Ok(());
        }
        let layout = match &self.set {
            Some((before, known, layout)) if *before == text && *known == size as f32 => Arc::clone(layout),
            _ => {
                let setting = Setting { size: size as f32, tab: words.tab, joins: words.joins };
                let layout = Arc::new(Layout::new(&words.font.font, &text, &setting));
                self.set = Some((text, size as f32, Arc::clone(&layout)));
                layout
            }
        };
        let (Some(first), Some(last)) = (layout.lines.first(), layout.lines.last()) else {
            return Ok(());
        };
        let step = layout.step + words.line_gap;
        let above = if words.level == Level::Font { layout.font_above } else { first.above };
        let wide = layout.width().ceil();
        // The font's own lines have what is between them, too.
        let high = match words.level {
            Level::Font => layout.step + step * (layout.lines.len() - 1) as f32,
            _ => above + step * (layout.lines.len() - 1) as f32 + last.below,
        };
        let most = |of: fn(&Line) -> f32| layout.lines.iter().map(of).fold(f32::MIN, f32::max);
        let (highest, lowest) = (most(|line| line.above), -most(|line| line.below));
        let numbers = [
            wide, wide, high, high, layout.step, layout.step, highest, highest, lowest, lowest,
            layout.widest, layout.highest, layout.font_above, layout.font_below, first.above, last.below,
        ];
        for (value, number) in self.values[TEXT..].iter_mut().zip(numbers) {
            *value = number.into();
        }
        // Each may use the other one.
        self.values[X] = words.corner[0].of(&self.values);
        self.values[Y] = words.corner[1].of(&self.values);
        self.values[X] = words.corner[0].of(&self.values);
        let (mut x, mut y) = (self.values[X], self.values[Y]);
        if !(x.abs() < 1e6 && y.abs() < 1e6) {
            return Ok(());
        }
        let alpha = words.alpha.of(&self.values);
        let alpha = if alpha.is_nan() { 1.0 } else { alpha.clamp(0.0, 1.0) };
        let room = [words.room[0].unwrap_or(wide), words.room[1].unwrap_or(high)];
        // Where the top of the text is, going by what `y` is the place of.
        let rise = if words.level == Level::Baseline { f64::from(above) } else { 0.0 };
        if words.stays_inside {
            let edge = words.back.map_or([0; 4], |(_, edge)| edge);
            let (line, [right, down]) = (words.border.0.ceil() as i32, words.shadow.0);
            let least = [edge[3].max(line - right.min(0)), edge[0].max(line - down.min(0))];
            let most = [edge[1].max(line + right.max(0)), edge[2].max(line + down.max(0))];
            let fit = |place: f64, side: usize, whole: f64| {
                place.min(whole - f64::from(room[side]) - f64::from(most[side])).max(least[side].into())
            };
            x = fit(x, 0, self.values[WIDTH]);
            y = fit(y - rise, 1, self.values[WIDTH + 3]) + rise;
        }
        y -= rise;
        let corner = [x.floor() as i32, y.floor() as i32];
        let part = [x, y].map(|place| ((place - place.floor()) * FINE) as i64);
        if self.drawn.as_ref().is_none_or(|drawn| !Arc::ptr_eq(&drawn.layout, &layout) || drawn.part != part) {
            let (left, top) = (part[0] as f32 / FINE as f32, part[1] as f32 / FINE as f32);
            // Lines that stand between two rows would be blurred.
            let top = top + above + (words.align[1] * (room[1] - high)).floor();
            let mut whole = Outline::default();
            for (n, line) in layout.lines.iter().enumerate() {
                let across = words.align[0] * (room[0] - line.width);
                let place = (left + across, top + step * n as f32);
                whole.extend(&layout.outline(&words.font.font, line, place), &Place::SAME);
            }
            let letters = Mask::new(&whole);
            let edge = (words.border.0 > 0.0).then(|| Mask::with_edge(&whole, words.border.0));
            self.drawn = Some(Drawn { layout: Arc::clone(&layout), part, letters, edge });
        }
        let Some(Drawn { letters, edge, .. }) = &self.drawn else {
            return Ok(());
        };
        // Letters don't leave a box that has a size of its own.
        let clip = words.room.iter().any(Option::is_some).then(|| {
            let end = |side: usize| match words.room[side] {
                Some(size) => corner[side].saturating_add(size as i32),
                None => i32::MAX,
            };
            [corner[0], corner[1], end(0), end(1)]
        });
        let mut draw = |mask: &Mask, by: [i32; 2], colour: Colour, clip: Option<Clip>| -> Result<(), Error> {
            let opacity = (f64::from(colour.opacity) * alpha).round() as u8;
            let paint = |picture: &mut Picture, colour| mask.paint(picture, by, Ink { colour, opacity }, clip);
            paint(&mut layer.picture, (self.yuv)(colour).map_err(Error::Spec)?)?;
            layer.alpha.as_mut().map_or(Ok(()), |alpha| paint(alpha, [255; 3]))
        };
        if let Some((colour, [top, right, bottom, left])) = words.back {
            let side = |size: f32, more: i32| (size as i32).saturating_add(more).max(0) as usize;
            // No more of it than there is of the picture, however large it is.
            let whole = [self.values[WIDTH] as i32, self.values[WIDTH + 3] as i32];
            let from = [(corner[0] - left).clamp(0, whole[0]), (corner[1] - top).clamp(0, whole[1])];
            let to = [
                (corner[0] - left + side(room[0], left + right) as i32).clamp(from[0], whole[0]),
                (corner[1] - top + side(room[1], top + bottom) as i32).clamp(from[1], whole[1]),
            ];
            let back = Mask::rectangle(from[0], from[1], (to[0] - from[0]) as usize, (to[1] - from[1]) as usize);
            draw(&back, [0, 0], colour, None)?;
        }
        if words.shadow.0 != [0, 0] {
            let by = [corner[0] + words.shadow.0[0], corner[1] + words.shadow.0[1]];
            draw(edge.as_ref().unwrap_or(letters), by, words.shadow.1, clip)?;
        }
        if let Some(edge) = edge {
            draw(edge, corner, words.border.1, clip)?;
        }
        draw(letters, corner, colour, clip)
    }
}
