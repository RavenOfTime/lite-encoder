//! Advanced SubStation Alpha, `.ass`, and the older `.ssa`. A header has styles, and each
//! cue names one and can change it within its text.
//!
//! A cue here has the form that Matroska gives it ("SSA/ASS Subtitles" in its codec
//! specifications): the fields of a `Dialogue:` line without the times, with the number of
//! the line in front.

use std::fmt::Write;
use std::time::Duration;

use bytes::Bytes;

use super::text::{Look, Place, Text};
use super::times::{self, Fraction};
use super::Cue;

/// For text that comes from a format without styles: white letters with a black edge at the
/// bottom, on a small picture that players scale to the real one.
const PLAIN_HEADER: &str = "\
[Script Info]
ScriptType: v4.00+
PlayResX: 384
PlayResY: 288
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, \
Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, \
Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,16,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,\
2,10,10,10,1
";

const WHITE: [u8; 3] = [255; 3];

/// The fields of an event in the order in which they are written.
const FIELDS: [&str; 10] =
    ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"];

/// What stands behind `name:` at the start of a line.
pub(crate) fn value<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let line = line.trim_start();
    let start = line.get(..name.len())?;
    if !start.eq_ignore_ascii_case(name) {
        return None;
    }
    Some(line[name.len()..].trim_start().strip_prefix(':')?.trim_start())
}

/// `[Name]`, in small letters.
pub(crate) fn section(line: &str) -> Option<String> {
    let name = line.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
    Some(name.strip_prefix('[')?.strip_suffix(']')?.trim().to_ascii_lowercase())
}

pub(crate) fn names(format: &str) -> Vec<String> {
    format.split(',').map(|name| name.trim().to_ascii_lowercase()).collect()
}

/// SubStation Alpha 4, which has other styles and no layers.
pub(crate) fn is_old(header: &str) -> bool {
    header.lines().filter_map(section).any(|name| name == "v4 styles")
}

/// Takes a file apart. The header has everything but the lines that are shown, with the
/// events at its end and their fields in the usual order. `None` if it has no events.
pub(super) fn read(text: &str) -> Option<(String, Vec<Cue>)> {
    let is_old = is_old(text);
    let mut header = String::with_capacity(1024);
    let mut others = String::new();
    let mut cues = Vec::new();
    // Which of its own fields has each of ours.
    let mut places: [Option<usize>; 10] = std::array::from_fn(Some);
    let mut count = FIELDS.len();
    let mut is_in_events = false;
    let mut has_events = false;
    for line in text.split('\n') {
        if let Some(name) = section(line) {
            is_in_events = name == "events";
            has_events |= is_in_events;
            if is_in_events {
                continue;
            }
        }
        if !is_in_events {
            // One empty line is enough between two parts.
            if !line.trim().is_empty() || !(header.is_empty() || header.ends_with("\n\n")) {
                header.push_str(line.trim_end());
                header.push('\n');
            }
            continue;
        }
        if let Some(format) = value(line, "format") {
            let names = names(format);
            count = names.len();
            places = FIELDS.map(|field| names.iter().position(|name| name == field));
            continue;
        }
        let (is_shown, fields) = match (value(line, "dialogue"), value(line, "comment")) {
            (Some(fields), _) => (true, fields),
            (_, Some(fields)) => (false, fields),
            // A few programs write their own lines. Nobody else can use them.
            _ => continue,
        };
        let fields: Vec<&str> = fields.splitn(count, ',').collect();
        let field = |n: usize| places[n].and_then(|place| fields.get(place)).copied();
        let time = |n: usize| Some(times::read(field(n)?, Fraction::Hundredths)?.0);
        let (Some(start), Some(end), Some(words)) = (time(1), time(2), field(9)) else {
            continue;
        };
        // The older format has `Marked=0` instead, and Matroska wants nothing for it.
        let layer = field(0).filter(|_| !is_old).unwrap_or_default().trim();
        let mut middle = String::new();
        for n in 3..9 {
            let _ = write!(middle, "{},", field(n).unwrap_or_default().trim());
        }
        if is_shown {
            let data = format!("{},{layer},{middle}{}", cues.len(), words.trim_end());
            cues.push(Cue { start, duration: end.checked_sub(start), data: Bytes::from(data) });
        } else {
            let layer = if is_old { "Marked=0" } else { layer };
            let (start, end) = (times::hundredths(start), times::hundredths(end));
            let _ = writeln!(others, "Comment: {layer},{start},{end},{middle}{}", words.trim_end());
        }
    }
    if !has_events {
        return None;
    }
    if !(header.is_empty() || header.ends_with("\n\n")) {
        header.push('\n');
    }
    header.push_str("[Events]\nFormat: ");
    header.push_str(if is_old { "Marked" } else { "Layer" });
    header.push_str(", Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n");
    header.push_str(&others);
    cues.sort_by_key(|cue| cue.start);
    Some((header, cues))
}

/// The header for text without styles.
pub(super) fn plain_header() -> String {
    complete(PLAIN_HEADER)
}

/// A header from another file as [`read`] gives it, whatever is missing.
fn complete(header: &str) -> String {
    match read(header) {
        Some((header, _)) => header,
        None => {
            let header = format!("{}\n\n[Events]\n", header.trim_end());
            read(&header).map(|(header, _)| header).unwrap_or(header)
        }
    }
}

/// A whole file. `ends` has the time at which each cue ends.
pub(super) fn write(header: &str, cues: &[Cue], ends: &[Duration]) -> String {
    let mut out = if header.trim().is_empty() { plain_header() } else { complete(header) };
    let is_old = is_old(&out);
    // The lines go back to the order they had: of two at the same time, the later one is
    // drawn over the other.
    let mut lines: Vec<(u64, &Cue, Duration, String)> = Vec::with_capacity(cues.len());
    for (cue, &end) in cues.iter().zip(ends) {
        let data = String::from_utf8_lossy(&cue.data).into_owned();
        let number = data.split(',').next().and_then(|number| number.trim().parse().ok());
        lines.push((number.unwrap_or(u64::MAX), cue, end, data));
    }
    lines.sort_by_key(|line| line.0);
    for (_, cue, end, data) in lines {
        let mut fields = data.splitn(3, ',').skip(1);
        let layer = if is_old { "Marked=0" } else { fields.next().unwrap_or_default().trim() };
        let layer = if layer.is_empty() { "0" } else { layer };
        let rest = if is_old { fields.nth(1) } else { fields.next() }.unwrap_or_default();
        let (start, end) = (times::hundredths(cue.start), times::hundredths(end));
        // A line end would end the event.
        let rest = rest.trim_end().replace("\r\n", "\\N").replace(['\n', '\r'], "\\N");
        let _ = writeln!(out, "Dialogue: {layer},{start},{end},{rest}");
    }
    out
}

/// What the header says about the text of cues.
#[derive(Debug, Default)]
pub(super) struct Styles(Vec<(String, Look, Option<Place>)>);

impl Styles {
    pub(super) fn read(header: &str) -> Self {
        let is_old = is_old(header);
        let mut styles = Vec::new();
        let mut columns: Vec<String> = Vec::new();
        let mut is_in_styles = false;
        for line in header.lines() {
            if let Some(name) = section(line) {
                is_in_styles = name.ends_with("styles") || name.ends_with("styles+");
            } else if !is_in_styles {
            } else if let Some(format) = value(line, "format") {
                columns = names(format);
            } else if let Some(style) = value(line, "style") {
                let fields: Vec<&str> = style.split(',').map(str::trim).collect();
                let field = |name: &str| {
                    let column = columns.iter().position(|column| column == name)?;
                    fields.get(column).copied()
                };
                // Yes is -1.
                let is_on = |name| field(name).is_some_and(|value| !matches!(value, "0" | ""));
                let number = field("alignment").and_then(|number| number.parse().ok());
                let look = Look {
                    bold: is_on("bold"),
                    italic: is_on("italic"),
                    underline: is_on("underline"),
                    strike: is_on("strikeout"),
                    colour: field("primarycolour").and_then(colour).filter(|&c| c != WHITE),
                };
                let place = number.and_then(if is_old { Place::from_old } else { Place::new });
                let name = field("name").unwrap_or_default().trim_start_matches('*');
                styles.push((name.to_string(), look, place));
            }
        }
        Styles(styles)
    }

    /// The style with this name, or else the usual one.
    fn get(&self, name: &str) -> (Look, Option<Place>) {
        let find = |name: &str| self.0.iter().rfind(|style| style.0 == name);
        let style = find(name.trim().trim_start_matches('*')).or_else(|| find("Default"));
        style.map(|&(_, look, place)| (look, place)).unwrap_or_default()
    }
}

/// `&HBBGGRR&`, with or without the transparency in front, or the same as a plain number.
pub(crate) fn colour(text: &str) -> Option<[u8; 3]> {
    let text = text.trim().trim_matches('&');
    let number = match text.strip_prefix(['H', 'h']) {
        Some(digits) => u64::from_str_radix(digits, 16).ok()?,
        None => text.parse::<i64>().ok()? as u64,
    };
    Some([number as u8, (number >> 8) as u8, (number >> 16) as u8])
}

/// How many bytes at the end of `text` have no `}` that a `{` before them could end with,
/// so that nobody has to look for it again and again.
pub(crate) fn behind_blocks(text: &str) -> usize {
    text.len() - text.rfind('}').unwrap_or(0)
}

/// The changes in a block, each without its backslash. Those within the brackets of another
/// are part of that: `\t(\b1)` makes text bold only bit by bit.
pub(crate) fn changes(block: &str) -> impl Iterator<Item = &str> {
    let mut depth = 0u32;
    let split = block.split(move |c| {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => (),
        }
        c == '\\' && depth == 0
    });
    // What stands before the first backslash is a comment.
    split.skip(1).map(str::trim)
}

/// Where the text goes with `an8`, or the older `a6`.
pub(super) fn place(change: &str) -> Option<Place> {
    match change.strip_prefix("an") {
        Some(number) => Place::new(number.trim().parse().ok()?),
        None => Place::from_old(change.strip_prefix('a')?.trim().parse().ok()?),
    }
}

/// Changes the look. `style` finds one by its name, and the one of the cue for "".
pub(super) fn change_look(look: &mut Look, change: &str, style: &dyn Fn(&str) -> Look) {
    if let Some(name) = change.strip_prefix('r') {
        *look = style(name);
        return;
    }
    let usual = style("");
    if let Some(value) = change.strip_prefix("1c").or_else(|| change.strip_prefix('c')) {
        if value.is_empty() {
            look.colour = usual.colour;
        } else if let Some(colour) = colour(value) {
            let is_plain = colour == WHITE && usual.colour.is_none();
            look.colour = (!is_plain).then_some(colour);
        }
        return;
    }
    let Some(value) = change.get(1..) else { return };
    let number: Option<u32> = value.trim().parse().ok();
    if number.is_none() && !value.is_empty() {
        // One of the many others that start with the same letter.
        return;
    }
    match change.as_bytes()[0] {
        // One, or how thick the letters are: 400 is usual and 700 is bold.
        b'b' => look.bold = number.map_or(usual.bold, |number| number == 1 || number >= 600),
        b'i' => look.italic = number.map_or(usual.italic, |number| number != 0),
        b'u' => look.underline = number.map_or(usual.underline, |number| number != 0),
        b's' => look.strike = number.map_or(usual.strike, |number| number != 0),
        _ => (),
    }
}

/// Stands behind a backslash that is only that. It takes no room.
const JOINER: char = '\u{2060}';

pub(super) fn text(styles: &Styles, data: &str) -> Text {
    let mut fields = data.splitn(9, ',');
    let name = fields.nth(2).unwrap_or_default();
    let data = fields.nth(5).unwrap_or_default();
    let (usual, place) = styles.get(name);
    let style = |name: &str| if name.is_empty() { usual } else { styles.get(name).0 };
    let mut look = usual;
    let mut text = Text::default();
    // Between `\p1` and `\p0` are the lines of a drawing.
    let mut is_drawing = false;
    let behind_blocks = behind_blocks(data);
    let mut rest = data;
    while let Some(at) = rest.find(['{', '\\']) {
        let mut push = |words: &str| {
            if !is_drawing {
                text.push(words, look);
            }
        };
        push(&rest[..at]);
        rest = &rest[at..];
        let is_block = rest.starts_with('{') && rest.len() >= behind_blocks;
        if let Some(length) = is_block.then(|| rest.find('}')).flatten() {
            for change in changes(&rest[1..length]) {
                change_look(&mut look, change, &style);
                text.place = text.place.or_else(|| self::place(change));
                if let Some(size) = change.strip_prefix('p').and_then(|n| n.trim().parse::<u32>().ok()) {
                    is_drawing = size > 0;
                }
            }
            rest = &rest[length + 1..];
            continue;
        }
        let next = rest[1..].chars().next();
        let (words, length) = match (rest.starts_with('\\'), next) {
            (true, Some('N')) => ("\n", 2),
            // A line may end here if it has to.
            (true, Some('n')) => (" ", 2),
            (true, Some('h')) => ("\u{a0}", 2),
            (true, Some('{')) => ("{", 2),
            (true, Some('}')) => ("}", 2),
            (true, Some(JOINER)) => ("\\", 1 + JOINER.len_utf8()),
            _ => (&rest[..1], 1),
        };
        push(words);
        rest = &rest[length..];
    }
    if !is_drawing {
        text.push(rest, look);
    }
    text.place = text.place.or(place).filter(|&place| place != Place::USUAL);
    text
}

/// The cue with this number, in the style of [`plain_header`].
pub(super) fn data(number: usize, text: &Text) -> String {
    let mut out = format!("{number},0,Default,,0,0,0,,");
    if let Some(place) = text.place.filter(|&place| place != Place::USUAL) {
        let _ = write!(out, "{{\\an{}}}", place.number());
    }
    let mut before = Look::default();
    for piece in &text.pieces {
        let look = piece.look;
        if look != before {
            out.push('{');
            for (name, was, is) in [
                ('b', before.bold, look.bold),
                ('i', before.italic, look.italic),
                ('u', before.underline, look.underline),
                ('s', before.strike, look.strike),
            ] {
                if was != is {
                    let _ = write!(out, "\\{name}{}", u8::from(is));
                }
            }
            match look.colour {
                same if same == before.colour => (),
                Some([r, g, b]) => {
                    let _ = write!(out, "\\c&H{b:02X}{g:02X}{r:02X}&");
                }
                None => out.push_str("\\c"),
            }
            out.push('}');
            before = look;
        }
        let mut letters = piece.text.chars().peekable();
        while let Some(letter) = letters.next() {
            match letter {
                '\n' => out.push_str("\\N"),
                '\u{a0}' => out.push_str("\\h"),
                '{' | '}' => out.extend(['\\', letter]),
                '\\' => {
                    out.push(letter);
                    if matches!(letters.peek(), None | Some('N' | 'n' | 'h' | '{' | '}' | '\u{a0}' | '\n')) {
                        out.push(JOINER);
                    }
                }
                _ => out.push(letter),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "\u{feff}[Script Info]
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, Bold, Italic, Underline, StrikeOut, Alignment
Style: Default,Arial,20,&H00FFFFFF,0,0,0,0,2
Style: Sign,Arial,20,&H000000FF,-1,0,0,0,8

[Events]
Format: Start, End, Layer, Style, Text
Comment: 0:00:00.00,0:00:01.00,0,Default,not shown
Dialogue: 0:00:05.00,0:00:06.50,3,Sign,later, with a comma
Dialogue: 0:00:01.00,0:00:02.00,0,Default,first

[Fonts]
fontname: x.ttf
";

    fn styled(event: &str) -> Text {
        text(&Styles::read(FILE), &format!("0,0,Default,,0,0,0,,{event}"))
    }

    #[test]
    fn a_file_is_taken_apart_and_put_together() {
        let (header, cues) = read(FILE).unwrap();
        assert!(header.contains("x.ttf\n\n[Events]\nFormat: Layer, Start, End, Style, Name, "));
        assert!(header.ends_with("\nComment: 0,0:00:00.00,0:00:01.00,Default,,,,,,not shown\n"));
        let all: Vec<_> = cues.iter().map(|cue| std::str::from_utf8(&cue.data).unwrap()).collect();
        assert_eq!(all, ["1,0,Default,,,,,,first", "0,3,Sign,,,,,,later, with a comma"]);
        assert_eq!(cues[1].duration, Some(Duration::from_millis(1500)));
        let ends = cues.iter().map(|cue| cue.start + cue.duration.unwrap()).collect::<Vec<_>>();
        let file = write(&header, &cues, &ends);
        assert!(file.starts_with(&header));
        assert!(file.ends_with(
            "Dialogue: 3,0:00:05.00,0:00:06.50,Sign,,,,,,later, with a comma\n\
             Dialogue: 0,0:00:01.00,0:00:02.00,Default,,,,,,first\n"
        ));
        assert_eq!(read(&file).unwrap(), (header, {
            let (_, cues) = read(&file).unwrap();
            cues
        }));
        assert_eq!(read("[Script Info]\n"), None);
    }

    #[test]
    fn a_header_that_is_not_complete_gets_what_is_missing() {
        for header in ["", "[Script Info]\nTitle: x", "[Script Info]\n[Events]\n"] {
            let cue = Cue {
                start: Duration::from_secs(1),
                duration: None,
                data: Bytes::from_static(b"0,,Default,,0,0,0,,a\nb"),
            };
            let file = write(header, &[cue], &[Duration::from_secs(2)]);
            assert!(file.contains("\n[Events]\nFormat: Layer, Start, "), "{file}");
            let line = "\nDialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,a\\Nb\n";
            assert!(file.ends_with(line), "{file}");
        }
        assert!(plain_header().ends_with(", Effect, Text\n"));
    }

    #[test]
    fn the_older_format_has_no_layers() {
        let file = "[Script Info]\n\n[V4 Styles]\nFormat: Name, PrimaryColour, Bold, Alignment\n\
                    Style: *Default,65535,0,6\n\n[Events]\nFormat: Marked, Start, End, Style, Name, \
                    MarginL, MarginR, MarginV, Effect, Text\n\
                    Dialogue: Marked=0,0:00:01.00,0:00:02.00,*Default,,0,0,0,,a\n";
        let (header, cues) = read(file).unwrap();
        assert_eq!(&cues[0].data[..], b"0,,*Default,,0,0,0,,a");
        assert_eq!(write(&header, &cues, &[Duration::from_secs(2)]), file);
        let text = text(&Styles::read(&header), "0,,*Default,,0,0,0,,a");
        assert_eq!(text.place, Place::new(8));
        assert_eq!(text.pieces[0].look.colour, Some([255, 255, 0]));
    }

    #[test]
    fn styles_and_changes_make_the_look() {
        let look = |bold, italic, colour| Look { bold, italic, colour, ..Look::default() };
        let red = Some([255, 0, 0]);
        for (event, all) in [
            ("a{\\b1}b{\\b0\\i1}c{\\i}d", vec![
                ("a", Look::default()),
                ("b", look(true, false, None)),
                ("c", look(false, true, None)),
                ("d", Look::default()),
            ]),
            ("{\\rSign}a{\\r}b", vec![("a", look(true, false, red)), ("b", Look::default())]),
            ("{\\c&H0000FF&}a{\\1c&HFFFFFF&}b", vec![("a", look(false, false, red)), ("b", Look::default())]),
            // None of these is bold, italic, a colour or a drawing.
            ("{\\be1\\bord2\\blur3\\shad1\\iclip(1,2)\\clip(m 0 0)\\pos(1,2)\\t(\\b1\\i1)\\alpha&HFF&}a", vec![("a", Look::default())]),
            ("{\\b700}a{\\b400}b", vec![("a", look(true, false, None)), ("b", Look::default())]),
        ] {
            let pieces: Vec<_> = styled(event).pieces.into_iter().map(|p| (p.text, p.look)).collect();
            let all: Vec<_> = all.into_iter().map(|(words, look)| (words.to_string(), look)).collect();
            assert_eq!(pieces, all, "{event}");
        }
    }

    #[test]
    fn only_words_are_shown() {
        for (event, plain) in [
            ("one\\Ntwo\\nthree\\hfour", "one\ntwo three\u{a0}four"),
            ("{a comment}a{\\k20}b{", "ab{"),
            ("{\\p1}m 0 0 l 100 0{\\p0}after", "after"),
            ("a\\{b\\}\\x\\", "a{b}\\x\\"),
            ("a, b", "a, b"),
        ] {
            assert_eq!(styled(event).plain(), plain, "{event}");
        }
        assert_eq!(styled("{\\an8\\an1}a").place, Place::new(8));
        assert_eq!(styled("{\\an2}a").place, None);
        assert_eq!(text(&Styles::read(FILE), "0,0,Sign,,0,0,0,,a").place, Place::new(8));
        assert_eq!(text(&Styles::default(), "0,0").plain(), "");
    }

    #[test]
    fn what_is_written_reads_back() {
        let styles = Styles::read(&plain_header());
        for words in ["C:\\New\\{x}\n\u{a0}\\", "a, {\\b1}", "\\"] {
            let mut before = Text { place: Place::new(7), ..Text::default() };
            before.push(words, Look { italic: true, ..Look::default() });
            before.push("b", Look { colour: Some([1, 2, 3]), strike: true, ..Look::default() });
            before.push("c", Look::default());
            assert_eq!(text(&styles, &data(3, &before)), before);
        }
    }
}
