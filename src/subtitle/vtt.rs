//! WebVTT, `.vtt` (W3C, "WebVTT: The Web Video Text Tracks Format").
//!
//! A cue here has its name on the first line, its settings on the second, and its text on
//! the others, as WebM stores it. The times that can be within the text count from the start
//! of the cue, as Matroska wants them, so that a cue can be moved as it is.

use std::fmt::Write;
use std::time::Duration;

use bytes::Bytes;

use super::text::{write_tagged, Open, Place, Tag, Text};
use super::times::{self, Fraction};
use super::Cue;

const SIGNATURE: &str = "WEBVTT";

/// The blocks before the first cue, and the cues in the order of their times. `None` if the
/// file is none of this format.
pub(super) fn read(text: &str) -> Option<(String, Vec<Cue>)> {
    let text = text.trim_start_matches('\u{feff}');
    let has_signature = text.starts_with(SIGNATURE);
    let mut header = String::new();
    let mut cues: Vec<Cue> = Vec::new();
    let mut lines = text.split('\n').peekable();
    while let Some(first) = lines.next() {
        if first.trim().is_empty() {
            continue;
        }
        // A cue can have a name on a line of its own before the times.
        let second = lines.peek().copied().unwrap_or_default();
        let (name, times) = match (times::read_exact_range(first), times::read_exact_range(second)) {
            (Some(times), _) => ("", Some(times)),
            (None, Some(times)) if !first.starts_with(SIGNATURE) => {
                lines.next();
                (first.trim(), Some(times))
            }
            _ => ("", None),
        };
        // The next cue can come without an empty line before it.
        let is_text = |line: &&str| !line.trim().is_empty() && times::read_exact_range(line).is_none();
        let mut words = String::new();
        while let Some(line) = lines.next_if(is_text) {
            words.push('\n');
            words.push_str(line);
        }
        if let Some((start, duration, settings)) = times {
            if !words.is_empty() {
                let words = move_times(&words, |time| time.saturating_sub(start));
                let data = Bytes::from(format!("{name}\n{}{words}", settings.trim()));
                cues.push(Cue { start, duration, data });
            }
        } else if cues.is_empty() {
            // The styles, and what is said about the file. Notes further down go.
            if !header.is_empty() {
                header.push_str("\n\n");
            }
            header.push_str(first);
            header.push_str(&words);
        }
    }
    if !has_signature && cues.is_empty() && !text.trim().is_empty() {
        return None;
    }
    cues.sort_by_key(|cue| cue.start);
    Some((complete(&header), cues))
}

/// Nothing if there is no more than the signature.
fn complete(header: &str) -> String {
    match header.trim() {
        SIGNATURE | "" => String::new(),
        header if header.starts_with(SIGNATURE) => header.to_string(),
        header => format!("{SIGNATURE}\n\n{header}"),
    }
}

/// A whole file. `ends` has the time at which each cue ends.
pub(super) fn write(header: &str, cues: &[Cue], ends: &[Duration]) -> String {
    let header = complete(header);
    let mut out = if header.is_empty() { SIGNATURE.to_string() } else { header };
    out.push_str("\n\n");
    for (cue, &end) in cues.iter().zip(ends) {
        let data = String::from_utf8_lossy(&cue.data);
        let (name, settings, words) = parts(&data);
        if !name.is_empty() {
            let _ = writeln!(out, "{name}");
        }
        let (start, end) = (times::thousandths(cue.start, '.'), times::thousandths(end, '.'));
        let space = if settings.is_empty() { "" } else { " " };
        let _ = writeln!(out, "{start} --> {end}{space}{settings}");
        super::push_lines(&move_times(words, |time| time + cue.start), &mut out);
        out.push('\n');
    }
    out
}

/// The name of a cue, its settings and its text.
fn parts(data: &str) -> (&str, &str, &str) {
    let mut parts = data.splitn(3, '\n').map(|part| part.trim_end_matches('\r'));
    let mut next = || parts.next().unwrap_or_default();
    (next().trim(), next().trim(), next())
}

/// A time as it is written in the head of a file.
pub(crate) fn time(text: &str) -> Option<Duration> {
    times::read(text, Fraction::Thousandths).map(|(time, _)| time)
}

/// A cue in which the times within the text count from `start`, when they count from the
/// start of the file.
pub(crate) fn counted_from(data: &Bytes, start: Duration) -> Bytes {
    match std::str::from_utf8(data) {
        Ok(text) if text.contains('<') => move_times(text, |time| time.saturating_sub(start)).into(),
        _ => data.clone(),
    }
}

/// The other way round.
pub(crate) fn counted_from_zero(data: &Bytes, start: Duration) -> Bytes {
    match std::str::from_utf8(data) {
        Ok(text) if text.contains('<') => move_times(text, |time| time + start).into(),
        _ => data.clone(),
    }
}

/// Changes the times within the text of a cue, at which its next words light up.
pub(super) fn move_times(data: &str, change: impl Fn(Duration) -> Duration) -> String {
    let mut out = String::with_capacity(data.len());
    let mut rest = data;
    while let Some(at) = rest.find('<') {
        let (before, tag) = rest.split_at(at + 1);
        out.push_str(before);
        rest = tag;
        if !tag.starts_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        if let Some((time, after)) = times::read(tag, Fraction::Thousandths) {
            if after.starts_with('>') {
                out.push_str(&times::thousandths(change(time), '.'));
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The colours that every player knows by the name of a class.
const CLASSES: [(&str, [u8; 3]); 8] = [
    ("white", [255, 255, 255]),
    ("lime", [0, 255, 0]),
    ("cyan", [0, 255, 255]),
    ("red", [255, 0, 0]),
    ("yellow", [255, 255, 0]),
    ("magenta", [255, 0, 255]),
    ("blue", [0, 0, 255]),
    ("black", [0, 0, 0]),
];

pub(super) fn text(data: &str) -> Text {
    let (_, settings, mut rest) = parts(data);
    let mut text = Text { place: place(settings), ..Text::default() };
    let mut open = Open::default();
    // Small letters above others say how to read those. Here they go behind them, in
    // brackets, as browsers do it that can't show them.
    let mut is_above = false;
    while let Some(at) = rest.find(['<', '&']) {
        text.push(&rest[..at], open.look());
        rest = &rest[at..];
        if let Some((letter, length)) = entity(rest) {
            text.push(letter.encode_utf8(&mut [0; 4]), open.look());
            rest = &rest[length..];
            continue;
        }
        let Some((tag, length)) = tag(rest) else {
            text.push(&rest[..1], open.look());
            rest = &rest[1..];
            continue;
        };
        rest = &rest[length..];
        let (is_end, tag) = match tag.strip_prefix('/') {
            Some(tag) => (true, tag),
            None => (false, tag),
        };
        // `c.first.second`, and behind a space who says it or in which language.
        let mut words = tag.split(char::is_whitespace).next().unwrap_or_default().split('.');
        let name = words.next().unwrap_or_default();
        if is_above && matches!((name, is_end), ("rt" | "ruby", true) | ("rt", false)) {
            text.push(")", open.look());
            is_above = false;
        }
        match (name, is_end) {
            ("rt", false) => {
                text.push("(", open.look());
                is_above = true;
            }
            ("c", false) => {
                let colour = words.find_map(|word| CLASSES.iter().find(|class| class.0 == word));
                // White is what there is without a colour.
                let colour = colour.map(|class| class.1).filter(|&colour| colour != [255; 3]);
                open.start_colour(colour);
            }
            ("c", true) => open.end_colour(),
            (name, false) => open.start(name),
            (name, true) => open.end(name),
        }
    }
    text.push(rest, open.look());
    if is_above {
        text.push(")", open.look());
    }
    text
}

/// What stands between the brackets of a tag, and the length with them. A `<` that was
/// meant as text is not, even though it shouldn't be there.
fn tag(text: &str) -> Option<(&str, usize)> {
    let inside = text.strip_prefix('<')?;
    let end = inside.find(['<', '>']).filter(|&end| inside[end..].starts_with('>'))?;
    let tag = &inside[..end];
    let name = tag.strip_prefix('/').unwrap_or(tag);
    let name = name.split(['.', ' ', '\t', '\n']).next()?;
    let is_name = !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_lowercase());
    let is_time = times::read(tag, Fraction::Thousandths).is_some_and(|(_, rest)| rest.is_empty());
    (is_name || is_time || tag == "/").then_some((tag, end + 2))
}

fn entity(text: &str) -> Option<(char, usize)> {
    let inside = text.strip_prefix('&')?;
    // The longest one is `&#x10ffff;`.
    let end = inside.bytes().take(10).position(|byte| byte == b';')?;
    let letter = match &inside[..end] {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "nbsp" => '\u{a0}',
        "lrm" => '\u{200e}',
        "rlm" => '\u{200f}',
        "quot" => '"',
        "apos" => '\'',
        number => {
            let number = number.strip_prefix('#')?;
            let number = match number.strip_prefix(['x', 'X']) {
                Some(digits) => u32::from_str_radix(digits, 16).ok()?,
                None => number.parse().ok()?,
            };
            char::from_u32(number).filter(|letter| !letter.is_control())?
        }
    };
    Some((letter, end + 2))
}

/// Where a cue stands with these settings, as near as nine places can say it.
fn place(settings: &str) -> Option<Place> {
    // From the left or the top: a third each for 0, 1 and 2.
    let third = |percent: f32| if percent < 33.4 { 0 } else { u8::from(percent > 66.6) + 1 };
    let percent = |value: &str| value.strip_suffix('%')?.parse::<f32>().ok();
    let (mut align, mut line, mut position) = (1, None, None);
    for setting in settings.split_whitespace() {
        let Some((name, value)) = setting.split_once(':') else { continue };
        let value = value.split(',').next().unwrap_or_default();
        match (name, value) {
            ("align", "start" | "left") => align = 0,
            ("align", "end" | "right") => align = 2,
            ("line", value) => {
                line = percent(value).map(third).or_else(|| {
                    // Lines are counted from the top, or with a minus from the bottom.
                    // There are about 18 of them.
                    let number: f32 = value.parse().ok()?;
                    let from_top = if number < 0.0 { 18.0 + number } else { number };
                    Some(third(from_top * 100.0 / 18.0))
                });
            }
            ("position", value) => position = percent(value).map(third),
            _ => (),
        }
    }
    // Text that starts in the middle of the picture is not at its left.
    let column = match (align, position) {
        (0, Some(from @ 1..)) => from.min(1),
        (2, Some(to @ ..=1)) => to.max(1),
        (1, Some(middle)) => middle,
        (align, _) => align,
    };
    Some(Place::at(column, 2 - line.unwrap_or(2))).filter(|&place| place != Place::USUAL)
}

pub(super) fn data(text: &Text) -> String {
    let open = |tag| {
        Some(match tag {
            Tag::Colour(colour) => {
                let class = CLASSES.iter().find(|class| class.1 == colour)?;
                format!("<c.{}>", class.0)
            }
            Tag::Bold => "<b>".to_string(),
            Tag::Italic => "<i>".to_string(),
            Tag::Underline => "<u>".to_string(),
            Tag::Strike => return None,
        })
    };
    let close = |tag| match tag {
        Tag::Colour(_) => "</c>",
        Tag::Bold => "</b>",
        Tag::Italic => "</i>",
        Tag::Underline => "</u>",
        Tag::Strike => "",
    };
    let escape = |words: &str, out: &mut String| {
        for letter in words.chars() {
            match letter {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '\u{a0}' => out.push_str("&nbsp;"),
                _ => out.push(letter),
            }
        }
    };
    let place = text.place.unwrap_or(Place::USUAL);
    let line = ["", "line:50% ", "line:0 "][usize::from(place.row())];
    let side = ["align:start position:0%", "", "align:end position:100%"];
    let settings = format!("{line}{}", side[usize::from(place.column())]);
    format!("\n{}\n{}", settings.trim_end(), write_tagged(text, open, close, escape))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subtitle::{Format, Look, SubtitleTrack};

    const FILE: &str = "WEBVTT - a title

NOTE a remark

STYLE
::cue { color: red }

first
00:01.000 --> 00:02.500 line:0 align:start
One <00:00:01.500>two
three

00:00:03.000 --> 00:00:04.000
four

NOTE
five

00:00:05.000 --> 00:00:06.000

";

    fn shown(words: &str) -> Text {
        text(&format!("\n\n{words}"))
    }

    #[test]
    fn a_file_is_taken_apart_and_put_together() {
        let (header, cues) = read(FILE).unwrap();
        assert_eq!(header, "WEBVTT - a title\n\nNOTE a remark\n\nSTYLE\n::cue { color: red }");
        let all: Vec<_> = cues.iter().map(|cue| std::str::from_utf8(&cue.data).unwrap()).collect();
        assert_eq!(all, ["first\nline:0 align:start\nOne <00:00:00.500>two\nthree", "\n\nfour"]);
        assert_eq!(cues[0].duration, Some(Duration::from_millis(1500)));
        let ends = [Duration::from_millis(2500), Duration::from_secs(4)];
        let file = format!(
            "{header}\n\nfirst\n00:00:01.000 --> 00:00:02.500 line:0 align:start\n\
             One <00:00:01.500>two\nthree\n\n00:00:03.000 --> 00:00:04.000\nfour\n\n"
        );
        assert_eq!(write(&header, &cues, &ends), file);
        assert_eq!(read(&file), Some((header, cues)));
    }

    #[test]
    fn broken_files_are_read() {
        assert_eq!(read("WEBVTT"), Some((String::new(), vec![])));
        assert_eq!(read(""), Some((String::new(), vec![])));
        assert_eq!(read("Some text\n\nand more"), None);
        // No signature, commas, no empty line between two cues, and the later one first.
        let (header, cues) = read("00:03,000 --> 00:04,000\na\n00:01,000 --> 00:02,000\nb").unwrap();
        assert_eq!(header, "");
        let all: Vec<_> = cues.iter().map(|cue| (cue.start.as_secs(), &cue.data[..])).collect();
        assert_eq!(all, [(1, &b"\n\nb"[..]), (3, b"\n\na")]);
    }

    #[test]
    fn only_a_whole_line_with_times_starts_a_cue() {
        let read = |file: &[u8]| {
            let track = SubtitleTrack::read(Format::WebVtt, file).unwrap();
            let words = |cue: &Cue| super::text(std::str::from_utf8(&cue.data).unwrap()).plain();
            track.cues.iter().map(words).collect::<Vec<_>>()
        };
        // Other arrows are for SRT files. Here one can be in a style, or the name of a cue.
        let style = "STYLE\n::cue { color: red } /*\n00:00.000 -- > 00:01.000\n*/\n\n";
        let cues = "-- >\n00:00.000 --> 00:01.000\na\n\n00:00.000 -> 00:01.000\nb\n";
        assert_eq!(read(format!("WEBVTT\n\n{style}{cues}").as_bytes()), ["a"]);
        // A zero in a time is damage. It is none in the text, and none behind a time.
        for (times, is_cue) in [
            ("00:00.000 --> 00:01.000", true),
            ("00:00.000 --> 00:01.000\0align:end", true),
            ("00:00.000 --> 00:01.000 \0", true),
            ("00:00.000 --> 00:01", true),
            ("00:00.000 --> 00:01\0.000", false),
            ("00:00.000 --> 00:01.0\x0000", false),
            ("00:0\x000.000 --> 00:01.000", false),
            ("00:00.000\0 --> 00:01.000", false),
            ("00:00.000 -\0-> 00:01.000", false),
        ] {
            let file = format!("WEBVTT\n\n00:00.000 --> 00:01.000\n1\n\n{times}\n2\x003\n");
            let expected: &[&str] = if is_cue { &["1", "2\u{fffd}3"] } else { &["1"] };
            assert_eq!(read(file.as_bytes()), expected, "{times:?}");
        }
    }

    #[test]
    fn tags_and_names_of_letters_are_understood() {
        for (words, plain) in [
            ("<v.loud Fred>Hi</v> <lang en-GB>you</lang>", "Hi you"),
            ("a &lt;b&gt; &amp;amp; &nbsp;&#228;&#xE4;&quot;&x; &", "a <b> &amp; \u{a0}ää\"&x; &"),
            ("<ruby>漢<rt>kan</rt>字<rt>ji</ruby>!", "漢(kan)字(ji)!"),
            ("<00:00:01.000>a <3 b < c", "a <3 b < c"),
        ] {
            assert_eq!(shown(words).plain(), plain, "{words}");
        }
        let text = shown("<c.big.red>a<c>b</c></c><c.white>c</c><i.x>d</i>");
        let red = Look { colour: Some([255, 0, 0]), ..Look::default() };
        let italic = Look { italic: true, ..Look::default() };
        let all: Vec<_> = text.pieces.iter().map(|piece| (&piece.text[..], piece.look)).collect();
        assert_eq!(all, [("ab", red), ("c", Look::default()), ("d", italic)]);
    }

    #[test]
    fn settings_give_one_of_nine_places() {
        for (settings, number) in [
            ("", 2),
            ("line:0", 8),
            ("line:-1", 2),
            ("line:-18", 8),
            ("line:84% position:50% align:middle", 2),
            ("line:10%,end", 8),
            ("line:50% align:left", 4),
            ("align:start position:0%", 1),
            ("align:start position:40%", 2),
            ("align:end position:60%", 2),
            ("align:right", 3),
            ("position:10%", 1),
            ("line:x region:a size:80% vertical:rl", 2),
        ] {
            let place = place(settings).unwrap_or(Place::USUAL);
            assert_eq!(place.number(), number, "{settings}");
        }
    }

    #[test]
    fn what_is_written_reads_back() {
        for number in 1..=9 {
            let place = Place::new(number).filter(|&place| place != Place::USUAL);
            let mut before = Text { place, ..Text::default() };
            before.push("a < b --> &amp;\n", Look::default());
            before.push("c", Look { colour: Some([255, 255, 0]), bold: true, ..Look::default() });
            assert_eq!(text(&data(&before)), before);
        }
        // A colour without a name, and a line through the text, can't be said.
        let mut before = Text::default();
        before.push("a", Look { colour: Some([1, 2, 3]), strike: true, ..Look::default() });
        assert_eq!(data(&before), "\n\na");
    }
}
