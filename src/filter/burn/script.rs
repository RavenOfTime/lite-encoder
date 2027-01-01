//! What subtitles in the format of Advanced SubStation Alpha say about how they
//! look: the header with its styles, and the changes within the text of a cue.
//!
//! The names and their meaning are those of the format's own description
//! ("Sub Station Alpha v4.00+ Script Format") and of the manual of Aegisub.
//! Numbers count samples of the picture that the script was written for.

use super::notes::{without_classes, Notes};
use crate::subtitle::ass::{behind_blocks, changes, colour, is_old, names, section, value};
use crate::subtitle::{Format, Place, SubtitleTrack};
use crate::Result;

/// No line has more letters, and no script that somebody wrote is that long.
const MOST_LETTERS: usize = 1 << 16;
/// Sizes and places beyond that are not on any picture.
const FAR: f64 = 1e6;
/// What a script says its picture measures is a whole number of 32 bits. Beyond
/// that, laying out its lines took seconds, or didn't end.
const MOST: f64 = 2_147_483_647.0;

/// A track of subtitles, ready to be drawn.
#[derive(Debug, Clone)]
pub struct Script {
    /// The picture that all numbers are for.
    pub(super) size: [f64; 2],
    pub(super) wrap: Wrap,
    /// Whether edges and shadows grow with the picture.
    pub(super) scales_edges: bool,
    pub(super) has_kerning: bool,
    /// Whether letters are set as the `ass` filter of ffmpeg does it by itself:
    /// each goes on by a whole number of 256ths of the size.
    pub is_rounded: bool,
    styles: Vec<Style>,
    /// In the order in which they are drawn.
    pub(super) events: Vec<Event>,
    /// The files of the fonts that came with it.
    pub(super) fonts: Vec<Vec<u8>>,
}

/// Where lines end that are too long.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Wrap {
    /// All are about as long, but the upper one may be longer.
    Even,
    /// Each as late as possible.
    Late,
    Never,
}

impl Wrap {
    fn new(number: f64) -> Option<Self> {
        Some(match number as i64 {
            // With 3 a lower line should be the longer one, and nobody does that.
            0 | 3 => Wrap::Even,
            1 => Wrap::Late,
            2 => Wrap::Never,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
struct Style {
    name: String,
    look: Look,
    /// As on a number pad.
    place: u8,
    /// On the left, on the right, and above or below.
    margins: [f64; 3],
}

/// How letters look. The four colours are those of the letters, of the letters
/// before they are sung, of the edge and of the shadow.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Look {
    pub font: String,
    pub is_bold: bool,
    pub is_slanted: bool,
    pub is_underlined: bool,
    pub is_struck: bool,
    pub size: f64,
    /// Across and down, where 1 is as usual.
    pub scale: [f64; 2],
    pub spacing: f64,
    /// In degrees, against the clock.
    pub angle: f64,
    /// How far each row and each column is moved for every sample.
    pub shear: [f64; 2],
    pub edge: [f64; 2],
    pub shadow: [f64; 2],
    pub blur: f64,
    /// How often the edges are made a little softer.
    pub softened: f64,
    pub colours: [[f64; 3]; 4],
    /// From 0 to 1.
    pub opacity: [f64; 4],
    pub back: Back,
    /// How far drawings are moved down.
    pub sinks: f64,
}

/// What is behind the letters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Back {
    /// An edge around them and a shadow.
    Edge,
    /// A box in the colour of the edge behind each part of a line.
    Boxes,
    /// One box in the colour of the shadow behind all.
    Box,
}

/// Something that is shown for a while.
#[derive(Debug, Clone)]
pub(super) struct Event {
    /// In milliseconds. The second is not part of it.
    pub time: [i64; 2],
    pub layer: i64,
    style: usize,
    margins: [f64; 3],
    text: String,
}

/// What an event looks like at some moment.
#[derive(Debug, Clone)]
pub(super) struct Set {
    pub parts: Vec<Part>,
    pub looks: Vec<Look>,
    pub place: u8,
    pub margins: [f64; 3],
    pub wrap: Wrap,
    /// The point where it is, if it does not go by the margins.
    pub at: Option<[f64; 2]>,
    /// What it turns around.
    pub hub: Option<[f64; 2]>,
    /// How much of it is seen, from 0 to 1.
    pub presence: f64,
    pub clip: Option<Clip>,
    /// Whether all of this but `presence` is the same at any time.
    pub is_steady: bool,
}

/// The only part where something is drawn, or with the flag the only one where
/// nothing is.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Clip {
    Rectangle([f64; 4], bool),
    Shape(Shape, bool),
}

/// A part of the text that looks the same from one end to the other.
#[derive(Debug, Clone)]
pub(super) struct Part {
    pub content: Content,
    /// Its number in [`Set::looks`].
    pub look: usize,
    pub sung: Option<Sung>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Content {
    Words(String),
    LineEnd,
    Shape(Shape),
}

/// How far a syllable has been sung.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Sung {
    /// The number of the syllable in the event.
    pub number: usize,
    /// From 0 to 1.
    pub part: f64,
    /// Whether it has no edge before that.
    pub hides_edge: bool,
}

/// Lines and curves.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Shape(pub Vec<Stroke>, Option<[f64; 4]>);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Stroke {
    Start([f64; 2]),
    Line([f64; 2]),
    Curve([[f64; 2]; 3]),
}

/// A number, or as much of one as there is at the start of a text.
fn number(text: &str) -> f64 {
    let text = text.trim();
    let is_part = |(at, c): &(usize, char)| c.is_ascii_digit() || *c == '.' || *at == 0 && matches!(c, '-' | '+');
    let end = text.char_indices().find(|part| !is_part(part)).map_or(text.len(), |(at, _)| at);
    text[..end].parse::<f64>().unwrap_or(0.0).clamp(-FAR, FAR)
}

/// The older numbers of places: 1 to 3 from left to right, 4 more at the top and
/// 8 more in the middle.
fn old_place(number: i64) -> u8 {
    let column = (number & 3).max(1) as u8;
    match number & 12 {
        4 => 6 + column,
        8 => 3 + column,
        _ => column,
    }
}

/// `&HAABBGGRR`: the colour, and how much it covers.
fn paint(text: &str) -> ([f64; 3], f64) {
    let digits = text.trim().trim_matches('&');
    let whole = match digits.strip_prefix(['H', 'h']) {
        Some(digits) => u64::from_str_radix(digits, 16).unwrap_or(0),
        None => digits.parse::<i64>().unwrap_or(0) as u64,
    };
    let own = colour(text).unwrap_or_default();
    (own.map(f64::from), 1.0 - f64::from((whole >> 24) as u8) / 255.0)
}

impl Style {
    fn usual() -> Self {
        let look = Look {
            font: "Arial".into(),
            is_bold: false,
            is_slanted: false,
            is_underlined: false,
            is_struck: false,
            size: 18.0,
            scale: [1.0; 2],
            spacing: 0.0,
            angle: 0.0,
            shear: [0.0; 2],
            edge: [2.0; 2],
            shadow: [3.0; 2],
            blur: 0.0,
            softened: 0.0,
            colours: [[255.0; 3], [0.0, 255.0, 255.0], [0.0; 3], [0.0; 3]],
            opacity: [1.0, 1.0, 1.0, 0.5],
            back: Back::Edge,
            sinks: 0.0,
        };
        Style { name: "Default".into(), look, place: 2, margins: [20.0; 3] }
    }

    /// Sets a field by its name in small letters. `is_old` says how places are
    /// counted.
    fn set(&mut self, name: &str, value: &str, is_old: bool) {
        let is_on = || number(value) != 0.0;
        let colour_at = |look: &mut Look, at: usize| {
            (look.colours[at], look.opacity[at]) = paint(value);
        };
        let look = &mut self.look;
        match name {
            "name" => self.name = value.trim_start_matches('*').to_string(),
            "fontname" => look.font = value.to_string(),
            "fontsize" => look.size = number(value).max(0.0),
            "primarycolour" => colour_at(look, 0),
            "secondarycolour" => colour_at(look, 1),
            "outlinecolour" | "tertiarycolour" => colour_at(look, 2),
            // The older format has one colour for both.
            "backcolour" if is_old => {
                colour_at(look, 2);
                colour_at(look, 3);
            }
            "backcolour" => colour_at(look, 3),
            "bold" => look.is_bold = is_on(),
            "italic" => look.is_slanted = is_on(),
            "underline" => look.is_underlined = is_on(),
            "strikeout" => look.is_struck = is_on(),
            "scalex" => look.scale[0] = number(value).max(0.0) / 100.0,
            "scaley" => look.scale[1] = number(value).max(0.0) / 100.0,
            "spacing" => look.spacing = number(value),
            "angle" => look.angle = number(value),
            "borderstyle" => {
                look.back = match number(value) as i64 {
                    3 => Back::Boxes,
                    4 => Back::Box,
                    _ => Back::Edge,
                };
            }
            "outline" => look.edge = [number(value).max(0.0); 2],
            "shadow" => look.shadow = [number(value).max(0.0); 2],
            "blur" => look.blur = number(value).max(0.0),
            "alignment" => {
                let number = number(value) as i64;
                self.place = match u8::try_from(number) {
                    Ok(place @ 1..=9) if !is_old => place,
                    _ if is_old => old_place(number),
                    _ => 2,
                };
            }
            "marginl" => self.margins[0] = number(value),
            "marginr" => self.margins[1] = number(value),
            "marginv" => self.margins[2] = number(value),
            _ => {}
        }
    }
}

/// The bytes of a font that is written as text: four letters for three bytes,
/// each with 33 more than its 6 bits.
fn font_bytes(lines: &str) -> Vec<u8> {
    let letters: Vec<u32> = lines.bytes().filter(|b| *b >= 33).map(|b| u32::from(b - 33) & 63).collect();
    let mut bytes = Vec::with_capacity(letters.len() * 3 / 4);
    for four in letters.chunks(4) {
        let bits = four.iter().enumerate().fold(0, |bits, (n, six)| bits | six << (18 - 6 * n));
        let whole = [(bits >> 16) as u8, (bits >> 8) as u8, bits as u8];
        bytes.extend_from_slice(&whole[..four.len() - 1]);
    }
    bytes
}

impl Script {
    /// A track in any format that has text.
    pub fn new(track: &SubtitleTrack) -> Result<Self> {
        let mut notes = Notes::default();
        let track = match track.format {
            Format::Srt => {
                let mut track = track.clone();
                for cue in &mut track.cues {
                    cue.data = notes.hide(&String::from_utf8_lossy(&cue.data)).into();
                }
                track.convert(&Format::Ass)?
            }
            Format::WebVtt => {
                // The colours of classes are not those that ffmpeg draws with.
                let mut track = track.clone();
                for cue in &mut track.cues {
                    cue.data = without_classes(&String::from_utf8_lossy(&cue.data)).into();
                }
                track.convert(&Format::Ass)?
            }
            _ => track.convert(&Format::Ass)?,
        };
        let header = String::from_utf8_lossy(&track.header);
        let mut script = Script {
            size: [0.0; 2],
            wrap: Wrap::Even,
            scales_edges: true,
            has_kerning: false,
            is_rounded: false,
            styles: Vec::new(),
            events: Vec::new(),
            fonts: Vec::new(),
        };
        script.read_header(&header);
        let ends = track.ends();
        let mut events = Vec::with_capacity(track.cues.len());
        for (cue, end) in track.cues.iter().zip(ends) {
            let data = String::from_utf8_lossy(&cue.data);
            let fields: Vec<&str> = data.splitn(9, ',').collect();
            let &[order, layer, style, _, left, right, down, _, text] = &fields[..] else {
                continue;
            };
            let millis = |time: std::time::Duration| i64::try_from(time.as_millis()).unwrap_or(i64::MAX);
            let event = Event {
                time: [millis(cue.start), millis(end)],
                layer: number(layer) as i64,
                style: script.style(style),
                margins: [left, right, down].map(number),
                text: notes.show(text).chars().take(MOST_LETTERS).collect(),
            };
            events.push((number(order) as i64, event));
        }
        events.sort_by_key(|(order, event)| (event.layer, *order));
        script.events = events.into_iter().map(|(_, event)| event).collect();
        script.settle_size();
        Ok(script)
    }

    /// Where only one side is known, or none, the picture is 4 by 3.
    fn settle_size(&mut self) {
        self.size = match self.size {
            [0.0, 0.0] => [384.0, 288.0],
            // The one shape of a screen that is not 4 by 3 in this rule.
            [0.0, 1024.0] => [1280.0, 1024.0],
            [0.0, high] => [(high * 4.0 / 3.0).max(1.0).floor(), high],
            [1280.0, 0.0] => [1280.0, 1024.0],
            [wide, 0.0] => [wide, (wide * 3.0 / 4.0).max(1.0).floor()],
            size => size,
        };
    }

    fn read_header(&mut self, header: &str) {
        let is_old = is_old(header);
        let mut part = String::new();
        let mut columns: Vec<String> = Vec::new();
        let mut font = String::new();
        for line in header.lines() {
            // Lines of a font can have brackets, too.
            let is_font = part == "fonts" && line.len() > 60;
            if let Some(name) = section(line).filter(|_| !is_font) {
                part = name;
                continue;
            }
            match &part[..] {
                "script info" => {
                    if let Some((name, value)) = line.split_once(':') {
                        self.set(name.trim(), value.trim());
                    }
                }
                "fonts" => {
                    if value(line, "fontname").is_some() {
                        self.fonts.push(font_bytes(&std::mem::take(&mut font)));
                    } else {
                        font.push_str(line);
                    }
                }
                name if name.ends_with("styles") || name.ends_with("styles+") => {
                    if let Some(format) = value(line, "format") {
                        columns = names(format);
                    } else if let Some(fields) = value(line, "style") {
                        let mut style = Style::usual();
                        for (name, value) in columns.iter().zip(fields.split(',')) {
                            style.set(name, value.trim(), is_old);
                        }
                        self.styles.push(style);
                    }
                }
                _ => {}
            }
        }
        self.fonts.push(font_bytes(&font));
        self.fonts.retain(|font| !font.is_empty());
        if self.styles.is_empty() {
            self.styles.push(Style::usual());
        }
    }

    /// Sets something that is true for all of the script.
    fn set(&mut self, name: &str, value: &str) -> bool {
        let is_yes = || value.eq_ignore_ascii_case("yes") || number(value) != 0.0;
        match &name.to_ascii_lowercase()[..] {
            "playresx" => self.size[0] = number(value).floor().clamp(0.0, MOST),
            "playresy" => self.size[1] = number(value).floor().clamp(0.0, MOST),
            "wrapstyle" => self.wrap = Wrap::new(number(value)).unwrap_or(Wrap::Even),
            "scaledborderandshadow" => self.scales_edges = is_yes(),
            "kerning" => self.has_kerning = is_yes(),
            _ => return false,
        }
        true
    }

    /// Changes all styles, or one if its name and a dot stand in front, such as
    /// `FontSize=30,Sign.Bold=1`. Returns the first name that says nothing.
    pub fn force(&mut self, text: &str) -> std::result::Result<(), String> {
        const FIELDS: [&str; 22] = [
            "fontname", "fontsize", "primarycolour", "secondarycolour", "outlinecolour", "backcolour", "bold",
            "italic", "underline", "strikeout", "scalex", "scaley", "spacing", "angle", "borderstyle",
            "outline", "shadow", "alignment", "marginl", "marginr", "marginv", "blur",
        ];
        /// Says something in other programs that has no meaning here.
        const OTHERS: [&str; 6] =
            ["encoding", "tertiarycolour", "justify", "timer", "ycbcr matrix", "language"];

        for field in text.split(',').filter(|field| !field.trim().is_empty()) {
            let (whole, value) = field.split_once('=').ok_or(field)?;
            let (whole, value) = (whole.trim(), value.trim());
            if self.set(whole, value) {
                continue;
            }
            let (style, name) = whole.rsplit_once('.').map_or((None, whole), |(style, name)| (Some(style), name));
            let mut name = name.to_ascii_lowercase();
            // Both ways to write the word are in use.
            if name.ends_with("color") {
                name.insert(name.len() - 1, 'u');
            }
            if OTHERS.contains(&&name[..]) {
                continue;
            }
            if !FIELDS.contains(&&name[..]) {
                return Err(whole.to_string());
            }
            // Places are counted in the older way here, whatever the script is.
            let is_old = name == "alignment";
            let named = |known: &&mut Style| style.is_none_or(|style| known.name.eq_ignore_ascii_case(style));
            self.styles.iter_mut().filter(named).for_each(|known| known.set(&name, value, is_old));
        }
        self.settle_size();
        Ok(())
    }

    /// The number of a style by its name, or that of the usual one.
    fn style(&self, name: &str) -> usize {
        let name = name.trim().trim_start_matches('*');
        let find = |name: &str| self.styles.iter().rposition(|style| style.name == name);
        find(name).or_else(|| find("Default")).unwrap_or(0)
    }

    /// The names of all fonts that styles ask for.
    pub fn font_names(&self) -> impl Iterator<Item = &str> {
        self.styles.iter().map(|style| &style.look.font[..])
    }

    /// What an event looks like so many milliseconds after its start.
    pub(super) fn set_at(&self, event: &Event, time: i64) -> Set {
        let style = &self.styles[event.style];
        let margins = [0, 1, 2].map(|n| if event.margins[n] == 0.0 { style.margins[n] } else { event.margins[n] });
        let mut reader = Reader {
            script: self,
            usual: event.style,
            time: time as f64,
            length: (event.time[1] - event.time[0]) as f64,
            look: style.look.clone(),
            is_placed: false,
            level: 0,
            syllable: None,
            syllables: 0,
            sung_until: 0.0,
            set: Set {
                parts: Vec::new(),
                looks: Vec::new(),
                place: style.place,
                margins,
                wrap: self.wrap,
                at: None,
                hub: None,
                presence: 1.0,
                clip: None,
                is_steady: true,
            },
        };
        reader.read(&event.text);
        reader.set
    }
}

/// Goes through the text of an event.
struct Reader<'a> {
    script: &'a Script,
    /// The style of the event.
    usual: usize,
    /// Since the start of the event, and how long that is.
    time: f64,
    length: f64,
    look: Look,
    /// Whether the place has been said. Only the first one counts.
    is_placed: bool,
    /// Between `\p1` and `\p0` are the lines of a drawing.
    level: u32,
    syllable: Option<Syllable>,
    syllables: usize,
    sung_until: f64,
    set: Set,
}

#[derive(Debug, Clone, Copy)]
struct Syllable {
    number: usize,
    time: [f64; 2],
    way: Way,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    /// All of it at once.
    Whole,
    /// From left to right.
    Sweep,
    /// As the first, with an edge from then on.
    Edge,
}

impl Reader<'_> {
    fn read(&mut self, text: &str) {
        let behind_blocks = behind_blocks(text);
        let mut words = String::new();
        let mut rest = text;
        while let Some(at) = rest.find(['{', '\\']) {
            words.push_str(&rest[..at]);
            rest = &rest[at..];
            let is_block = rest.starts_with('{') && rest.len() >= behind_blocks;
            if let Some(length) = is_block.then(|| rest.find('}')).flatten() {
                self.push(&mut words);
                for change in changes(&rest[1..length]) {
                    self.change(change, 1.0);
                }
                rest = &rest[length + 1..];
                continue;
            }
            let next = rest[1..].chars().next();
            let length = match (rest.starts_with('\\'), next) {
                (true, Some('N')) => 2,
                (true, Some('n')) if self.set.wrap == Wrap::Never => 2,
                (true, Some(letter @ ('n' | 'h' | '{' | '}'))) => {
                    words.push(match letter {
                        'n' => ' ',
                        'h' => '\u{a0}',
                        letter => letter,
                    });
                    rest = &rest[2..];
                    continue;
                }
                _ => {
                    words.push_str(&rest[..1]);
                    rest = &rest[1..];
                    continue;
                }
            };
            self.push(&mut words);
            self.add(Content::LineEnd);
            rest = &rest[length..];
        }
        words.push_str(rest);
        self.push(&mut words);
    }

    fn push(&mut self, words: &mut String) {
        let words = std::mem::take(words);
        if words.is_empty() {
            return;
        }
        if self.level == 0 {
            self.add(Content::Words(words));
            return;
        }
        let shape = Shape::new(&words, self.level);
        if !shape.0.is_empty() {
            self.add(Content::Shape(shape));
        }
    }

    fn add(&mut self, content: Content) {
        if self.set.looks.last() != Some(&self.look) {
            self.set.looks.push(self.look.clone());
        }
        let sung = self.syllable.map(|Syllable { number, time: [start, end], way }| {
            let part = match way {
                Way::Sweep if end > start => ((self.time - start) / (end - start)).clamp(0.0, 1.0),
                _ => f64::from(u8::from(self.time >= start)),
            };
            Sung { number, part, hides_edge: way == Way::Edge }
        });
        self.set.parts.push(Part { content, look: self.set.looks.len() - 1, sung });
    }

    /// Does what a tag says. `share` is how much of it has happened while it
    /// changes little by little.
    fn change(&mut self, change: &str, share: f64) {
        let script = self.script;
        let usual = &script.styles[self.usual].look;
        let (name, inside) = match change.split_once('(') {
            Some((name, rest)) => (name.trim(), Some(rest.strip_suffix(')').unwrap_or(rest))),
            None => (change, None),
        };
        if inside.is_some_and(|inside| self.change_event(name, inside)) {
            return;
        }
        // The names in an order in which none is the start of a later one.
        const NAMES: [&str; 40] = [
            "alpha", "xbord", "ybord", "xshad", "yshad", "bord", "shad", "blur", "fscx", "fscy", "fsc", "fsp", "frx",
            "fry", "frz", "fax", "fay", "pbo", "1c", "2c", "3c", "4c", "1a", "2a", "3a", "4a", "an", "be", "fn", "fr",
            "fs", "kf", "ko", "k", "K", "b", "i", "u", "s", "c",
        ];
        const MORE: [&str; 4] = ["r", "q", "p", "a"];
        let Some(tag) = NAMES.iter().chain(&MORE).find(|tag| change.starts_with(**tag)) else {
            return;
        };
        let value = change[tag.len()..].trim();
        let value = value.strip_prefix('(').map_or(value, |value| value.trim_end_matches(')').trim());
        let is_given = !value.is_empty();
        let number_or = |usual: f64| if is_given { number(value) } else { usual };
        let mixed = |now: f64, to: f64| now + (to - now) * share;
        let look = &mut self.look;
        let least = |value: f64| value.max(0.0);
        // What is either on or off changes at the start.
        let toggles = |now: bool, usual: bool| {
            if !is_given {
                return usual;
            }
            match value {
                "0" => false,
                "1" => true,
                _ => now,
            }
        };
        match *tag {
            "b" if is_given && !value.starts_with(|c: char| c.is_ascii_digit() || c == '-') => {}
            "b" => {
                let weight = number_or(f64::from(u8::from(usual.is_bold)));
                look.is_bold = weight == 1.0 || weight == -1.0 || weight >= 600.0;
            }
            "i" => look.is_slanted = toggles(look.is_slanted, usual.is_slanted),
            "u" => look.is_underlined = toggles(look.is_underlined, usual.is_underlined),
            "s" => look.is_struck = toggles(look.is_struck, usual.is_struck),
            "fn" => look.font = if is_given && value != "0" { value.to_string() } else { usual.font.clone() },
            "fs" => {
                // With a sign it is tenths of what it was.
                let to = match value.starts_with(['+', '-']) {
                    true => look.size * (1.0 + number(value) / 10.0),
                    false => number_or(usual.size),
                };
                look.size = if to > 0.0 { mixed(look.size, to) } else { usual.size };
            }
            "fscx" => look.scale[0] = mixed(look.scale[0], least(number_or(100.0 * usual.scale[0])) / 100.0),
            "fscy" => look.scale[1] = mixed(look.scale[1], least(number_or(100.0 * usual.scale[1])) / 100.0),
            "fsc" => look.scale = usual.scale,
            "fsp" => look.spacing = mixed(look.spacing, number_or(usual.spacing)),
            "frz" | "fr" => look.angle = mixed(look.angle, number_or(usual.angle)),
            "fax" => look.shear[0] = mixed(look.shear[0], number_or(0.0)).clamp(-100.0, 100.0),
            "fay" => look.shear[1] = mixed(look.shear[1], number_or(0.0)).clamp(-100.0, 100.0),
            "bord" => look.edge = [0, 1].map(|n| mixed(look.edge[n], least(number_or(usual.edge[n])))),
            "xbord" => look.edge[0] = mixed(look.edge[0], least(number_or(usual.edge[0]))),
            "ybord" => look.edge[1] = mixed(look.edge[1], least(number_or(usual.edge[1]))),
            "shad" => look.shadow = [0, 1].map(|n| mixed(look.shadow[n], least(number_or(usual.shadow[n])))),
            "xshad" => look.shadow[0] = mixed(look.shadow[0], number_or(usual.shadow[0])),
            "yshad" => look.shadow[1] = mixed(look.shadow[1], number_or(usual.shadow[1])),
            "blur" => look.blur = mixed(look.blur, least(number_or(0.0)).min(100.0)),
            "be" => look.softened = mixed(look.softened, least(number_or(0.0)).min(127.0)),
            "1c" | "2c" | "3c" | "4c" | "c" => {
                let at = if *tag == "c" { 0 } else { usize::from(tag.as_bytes()[0] - b'1') };
                let to = if is_given { paint(value).0 } else { usual.colours[at] };
                look.colours[at] = [0, 1, 2].map(|n| mixed(look.colours[at][n], to[n]));
            }
            "alpha" | "1a" | "2a" | "3a" | "4a" => {
                let opacity = 1.0 - paint(value).0[0] / 255.0;
                let all = if *tag == "alpha" { 0..4 } else { usize::from(tag.as_bytes()[0] - b'1')..usize::from(tag.as_bytes()[0] - b'0') };
                for at in all {
                    let to = if is_given { opacity } else { usual.opacity[at] };
                    look.opacity[at] = mixed(look.opacity[at], to);
                }
            }
            "pbo" => look.sinks = number(value),
            "p" => self.level = number(value).clamp(0.0, 30.0) as u32,
            "r" => {
                let style = match is_given {
                    true => self.script.styles.iter().rfind(|style| style.name == value),
                    false => None,
                };
                self.look = style.map_or(usual, |style| &style.look).clone();
            }
            "an" | "a" => {
                let place = number(value) as i64;
                let place = match *tag {
                    "an" => u8::try_from(place).ok().filter(|place| (1..=9).contains(place)),
                    _ => u8::try_from(place).ok().and_then(Place::from_old).map(Place::number),
                };
                if let Some(place) = place.filter(|_| !self.is_placed) {
                    (self.set.place, self.is_placed) = (place, true);
                }
            }
            "q" => self.set.wrap = Wrap::new(number(value)).filter(|_| is_given).unwrap_or(self.script.wrap),
            "k" | "K" | "kf" | "ko" => {
                let start = self.sung_until;
                // In hundredths of a second.
                self.sung_until += if is_given { 10.0 * number(value) } else { 1000.0 };
                let way = match *tag {
                    "k" => Way::Whole,
                    "ko" => Way::Edge,
                    _ => Way::Sweep,
                };
                self.syllable = Some(Syllable { number: self.syllables, time: [start, self.sung_until], way });
                self.syllables += 1;
                self.set.is_steady = false;
            }
            _ => {}
        }
    }

    /// Tags with something in brackets. Returns whether this was one of them.
    fn change_event(&mut self, name: &str, inside: &str) -> bool {
        let numbers: Vec<f64> = inside.split(',').map(number).collect();
        let set = &mut self.set;
        match (name, &numbers[..]) {
            ("pos", &[x, y, ..]) => {
                if set.at.is_none() {
                    set.at = Some([x, y]);
                }
            }
            ("move", &[x, y, to_x, to_y, ..]) => {
                let (from, to) = match numbers[4..] {
                    [from, to, ..] if from != 0.0 || to != 0.0 => (from.min(to), from.max(to)),
                    _ => (0.0, self.length),
                };
                let part = if to > from { ((self.time - from) / (to - from)).clamp(0.0, 1.0) } else { f64::from(u8::from(self.time >= to)) };
                if set.at.is_none() {
                    set.at = Some([x + (to_x - x) * part, y + (to_y - y) * part]);
                    set.is_steady = false;
                }
            }
            ("org", &[x, y, ..]) => {
                if set.hub.is_none() {
                    set.hub = Some([x, y]);
                }
            }
            ("fad" | "fade", &[before, now, after, from, there, until, end, ..]) => {
                let seen = |hidden: f64| 1.0 - hidden.clamp(0.0, 255.0) / 255.0;
                let (before, now, after) = (seen(before), seen(now), seen(after));
                let time = self.time;
                set.presence = if time < from {
                    before
                } else if time < there {
                    before + (now - before) * (time - from) / (there - from)
                } else if time < until {
                    now
                } else if time < end {
                    now + (after - now) * (time - until) / (end - until)
                } else {
                    after
                };
            }
            ("fad" | "fade", &[from, to, ..]) => {
                let left = self.length - self.time;
                let mut presence = if self.time < from { self.time / from } else { 1.0 };
                if left < to {
                    presence = presence.min(left / to);
                }
                set.presence = presence.clamp(0.0, 1.0);
            }
            ("clip" | "iclip", parts) => {
                let is_outside = name == "iclip";
                set.clip = Some(match *parts {
                    [left, top, right, bottom] if !inside.contains(['m', 'l']) => {
                        Clip::Rectangle([left.min(right), top.min(bottom), left.max(right), top.max(bottom)], is_outside)
                    }
                    _ => {
                        let (level, text) = match inside.split_once(',') {
                            Some((level, text)) => (number(level).clamp(1.0, 30.0) as u32, text),
                            None => (1, inside),
                        };
                        Clip::Shape(Shape::new(text, level), is_outside)
                    }
                });
            }
            ("t", _) => {
                let start = inside.find('\\').unwrap_or(inside.len());
                let given: Vec<f64> = inside[..start].split(',').filter(|text| !text.trim().is_empty()).map(number).collect();
                let (from, to, power) = match given[..] {
                    [from, to, power, ..] => (from, to, power),
                    [from, to] => (from, to, 1.0),
                    [power] => (0.0, 0.0, power),
                    [] => (0.0, 0.0, 1.0),
                };
                let to = if to == 0.0 { self.length } else { to };
                let share = if self.time < from {
                    0.0
                } else if self.time >= to {
                    1.0
                } else {
                    ((self.time - from) / (to - from)).powf(power)
                };
                self.set.is_steady = false;
                if share > 0.0 {
                    // Its own brackets cannot have another `\t` in them.
                    for change in changes(&inside[start..]).filter(|change| !change.starts_with('t')) {
                        self.change(change, share);
                    }
                }
            }
            _ => return false,
        }
        true
    }
}

impl Shape {
    /// `m 0 0 l 100 0 100 50`, where each level halves the numbers.
    fn new(text: &str, level: u32) -> Self {
        let scale = 0.5_f64.powi(level as i32 - 1);
        let mut strokes = Vec::new();
        let mut kind = ' ';
        // The coordinates since the last letter or the last stroke, and the last
        // points of a longer curve.
        let mut open: Vec<f64> = Vec::new();
        let mut bends: Vec<[f64; 2]> = Vec::new();
        let mut now = [0.0; 2];
        let mut bounds: Option<[f64; 4]> = None;
        for word in text.split_whitespace() {
            let first = word.chars().next().unwrap_or(' ');
            if first.is_ascii_alphabetic() {
                if matches!(kind, 's' | 'p') && first != 'p' || first == 'c' {
                    finish_spline(&mut strokes, &mut bends, first == 'c');
                }
                kind = first;
                open.clear();
                if word.len() > 1 {
                    open.push(number(&word[1..]) * scale);
                }
                continue;
            }
            open.push(number(word) * scale);
            let &[x, y, ..] = &open[..] else { continue };
            match (kind, open.len()) {
                ('m' | 'n', 2) => strokes.push(Stroke::Start([x, y])),
                ('l', 2) => strokes.push(Stroke::Line([x, y])),
                ('b', 6) => strokes.push(Stroke::Curve([[x, y], [open[2], open[3]], [open[4], open[5]]])),
                ('b', _) => continue,
                ('s' | 'p', 2) => {
                    if bends.is_empty() {
                        bends.push(now);
                    }
                    bends.push([x, y]);
                }
                _ => {}
            }
            for &point in open.as_chunks::<2>().0 {
                now = point;
                let [left, top, right, bottom] = bounds.unwrap_or([now[0], now[1], now[0], now[1]]);
                bounds = Some([left.min(now[0]), top.min(now[1]), right.max(now[0]), bottom.max(now[1])]);
            }
            open.clear();
        }
        finish_spline(&mut strokes, &mut bends, false);
        // What does not begin somewhere begins where the last one ended.
        if !matches!(strokes.first(), None | Some(Stroke::Start(_))) {
            strokes.insert(0, Stroke::Start([0.0; 2]));
        }
        Shape(strokes, bounds)
    }

    /// The least x and y and the greatest of all points that were given, on the
    /// lines or not.
    pub(super) fn bounds(&self) -> Option<[f64; 4]> {
        self.1
    }
}

/// Curves that go smoothly by all of `points`, as uniform cubic B-splines do.
fn finish_spline(strokes: &mut Vec<Stroke>, points: &mut Vec<[f64; 2]>, is_closed: bool) {
    let mut points = std::mem::take(points);
    if points.len() < 3 {
        strokes.extend(points.iter().skip(1).map(|point| Stroke::Line(*point)));
        return;
    }
    if is_closed {
        points.extend_from_within(..3);
    }
    let mix = |parts: [([f64; 2], f64); 3]| [0, 1].map(|n| parts.iter().map(|(point, share)| point[n] * share).sum::<f64>() / 6.0);
    for (n, four) in points.windows(4).enumerate() {
        let &[a, b, c, d] = four else { continue };
        if n == 0 {
            // Where nothing else was drawn before, it begins with the curve.
            let first = mix([(a, 1.0), (b, 4.0), (c, 1.0)]);
            match strokes.last_mut() {
                Some(Stroke::Start(at)) => *at = first,
                _ => strokes.push(Stroke::Line(first)),
            }
        }
        let none = ([0.0; 2], 0.0);
        strokes.push(Stroke::Curve([
            mix([(b, 4.0), (c, 2.0), none]),
            mix([(b, 2.0), (c, 4.0), none]),
            mix([(b, 1.0), (c, 4.0), (d, 1.0)]),
        ]));
    }
}
