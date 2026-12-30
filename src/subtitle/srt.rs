//! SubRip, `.srt`. Nobody ever wrote down what such a file is, and most of them were typed
//! or put together by hand. So this reads whatever can be understood: numbers that are
//! wrong or missing, cues without an empty line between them, and times in any order.

use std::fmt::Write;
use std::time::Duration;

use bytes::Bytes;

use super::text::{write_tagged, Look, Open, Place, Tag, Text};
use super::{ass, colours, times, Cue};

/// The cues of a file in the order of their times. `None` if it has text but no times.
pub(super) fn read(text: &str) -> Option<Vec<Cue>> {
    let mut cues: Vec<Cue> = Vec::new();
    let mut add = |times: Option<(Duration, Option<Duration>)>, lines: &[&str]| {
        let is_blank = |line: &&str| line.trim().is_empty();
        let first = lines.iter().position(|line| !is_blank(line));
        let (Some((start, duration)), Some(first)) = (times, first) else { return };
        let last = lines.iter().rposition(|line| !is_blank(line)).unwrap_or(first);
        cues.push(Cue { start, duration, data: Bytes::from(lines[first..=last].join("\n")) });
    };
    let mut current = None;
    let mut lines: Vec<&str> = Vec::new();
    let mut number: Option<u64> = None;
    for line in text.split('\n') {
        let Some((start, duration, _)) = times::read_range(line) else {
            lines.push(line);
            continue;
        };
        // The number of this cue is on the line before. Other digits there are text: a cue
        // can end with "42", and then an empty line follows.
        if let Some(last) = lines.iter().rposition(|line| !line.trim().is_empty()) {
            let digits = lines[last].trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
            let found = digits.parse::<u64>().ok();
            let is_next = match number {
                Some(before) => found == before.checked_add(1),
                None => current.is_none(),
            };
            if found.is_some() && (last + 1 == lines.len() || is_next) {
                number = found;
                lines.truncate(last);
            }
        }
        add(current, &lines);
        lines.clear();
        current = Some((start, duration));
    }
    add(current, &lines);
    if current.is_none() && !text.trim().is_empty() {
        return None;
    }
    cues.sort_by_key(|cue| cue.start);
    Some(cues)
}

/// A whole file. `ends` has the time at which each cue ends.
pub(super) fn write(cues: &[Cue], ends: &[Duration]) -> String {
    let mut out = String::new();
    for (n, (cue, &end)) in cues.iter().zip(ends).enumerate() {
        let start = times::thousandths(cue.start, ',');
        let _ = writeln!(out, "{}\n{start} --> {}", n + 1, times::thousandths(end, ','));
        super::push_lines(&String::from_utf8_lossy(&cue.data), &mut out);
        out.push('\n');
    }
    out
}

pub(super) fn text(data: &str) -> Text {
    let mut text = Text::default();
    let mut open = Open::default();
    let behind_blocks = ass::behind_blocks(data);
    let mut rest = data;
    while let Some(at) = rest.find(['<', '{']) {
        text.push(&rest[..at], open.look());
        rest = &rest[at..];
        let is_block = rest.starts_with("{\\") && rest.len() >= behind_blocks;
        if let Some(length) = is_block.then(|| rest.find('}')).flatten() {
            // Players take these from ASS, and above all `{\an8}` is in many files.
            for change in ass::changes(&rest[1..length]) {
                ass::change_look(&mut open.base, change, &|_| Look::default());
                text.place = text.place.or_else(|| ass::place(change));
            }
            rest = &rest[length + 1..];
        } else if let Some(length) = tag(rest, &mut open, &mut text) {
            rest = &rest[length..];
        } else {
            text.push(&rest[..1], open.look());
            rest = &rest[1..];
        }
    }
    text.push(rest, open.look());
    text
}

/// Reads the tag that `text` starts with and gives its length. `None` if it is none, as in
/// `<3` or `<name@example.org>`.
fn tag(tag: &str, open: &mut Open, text: &mut Text) -> Option<usize> {
    let end = 1 + tag.get(1..)?.find(['<', '>', '\n'])?;
    let inside = tag[..end].trim_end_matches('/').strip_prefix('<')?;
    let (is_end, inside) = match inside.strip_prefix('/') {
        Some(name) => (true, name.trim_start()),
        None => (false, inside),
    };
    let name = inside.split(char::is_whitespace).next().unwrap_or_default();
    let is_name = !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_alphabetic());
    if !is_name || !tag[end..].starts_with('>') {
        return None;
    }
    // A tag that nobody knows isn't shown either.
    match (&name.to_ascii_lowercase()[..], is_end) {
        ("font", false) => open.start_colour(attribute(inside, "color").and_then(colours::read)),
        ("font", true) => open.end_colour(),
        ("br", _) => text.push("\n", open.look()),
        (name, false) => open.start(name),
        (name, true) => open.end(name),
    }
    Some(end + 1)
}

/// The value in `name="value"`, with or without quotes.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let at = tag.to_ascii_lowercase().find(name)?;
    let value = tag[at + name.len()..].trim_start().strip_prefix('=')?.trim_start();
    match value.chars().next()? {
        quote @ ('"' | '\'') => value[1..].split(quote).next(),
        _ => value.split(char::is_whitespace).next(),
    }
}

pub(super) fn data(text: &Text) -> String {
    let open = |tag| {
        Some(match tag {
            Tag::Colour([r, g, b]) => format!("<font color=\"#{r:02x}{g:02x}{b:02x}\">"),
            Tag::Bold => "<b>".to_string(),
            Tag::Italic => "<i>".to_string(),
            Tag::Underline => "<u>".to_string(),
            Tag::Strike => "<s>".to_string(),
        })
    };
    let close = |tag| match tag {
        Tag::Colour(_) => "</font>",
        Tag::Bold => "</b>",
        Tag::Italic => "</i>",
        Tag::Underline => "</u>",
        Tag::Strike => "</s>",
    };
    let words = write_tagged(text, open, close, |words, out| out.push_str(words));
    match text.place {
        Some(place) if place != Place::USUAL => format!("{{\\an{}}}{words}", place.number()),
        _ => words,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Start and length in milliseconds, and the text.
    fn cues(file: &str) -> Vec<(u128, Option<u128>, String)> {
        let as_text = |cue: Cue| {
            let text = String::from_utf8(cue.data.to_vec()).unwrap();
            (cue.start.as_millis(), cue.duration.map(|length| length.as_millis()), text)
        };
        read(file).unwrap().into_iter().map(as_text).collect()
    }

    fn cue(start: u128, length: u128, text: &str) -> (u128, Option<u128>, String) {
        (start, Some(length), text.to_string())
    }

    #[test]
    fn a_plain_file_is_read() {
        let file = "1\n00:00:01,000 --> 00:00:02,500\nOne\n<i>two</i>\n\n2\n00:00:03.000 --> \
                    00:00:04.000\nThree\n";
        assert_eq!(cues(file), [cue(1000, 1500, "One\n<i>two</i>"), cue(3000, 1000, "Three")]);
    }

    #[test]
    fn broken_files_are_read() {
        // Wrong and missing numbers, no empty lines, and one number too many.
        let file = "\n\n7\n00:00:01,000 --> 00:00:02,000\na\n7\n00:00:02,000 --> 00:00:03,000\nb\n\
                    00:00:03,000 --> 00:00:04,000\nc\n42\n\n00:00:04,000 --> 00:00:05,000\nd";
        let all = [cue(1000, 1000, "a"), cue(2000, 1000, "b"), cue(3000, 1000, "c\n42")];
        assert_eq!(cues(file)[..3], all);
        assert_eq!(cues(file)[3], cue(4000, 1000, "d"));
        // An empty line behind every line, and one inside of the text.
        let file = "1\n\n00:00:01,000 --> 00:00:02,000\n\na\n\nb\n\n2\n\n00:00:03,000 --> \
                    00:00:04,000\n\nc\n\n";
        assert_eq!(cues(file), [cue(1000, 1000, "a\n\nb"), cue(3000, 1000, "c")]);
        // Out of order, without text, and with an end before the start.
        let file = "1\n00:00:09,000 --> 00:00:10,000\nlast\n\n2\n00:00:05,000 --> 00:00:06,000\n\n\
                    3\n00:00:03,000 --> 00:00:01,000\nfirst\n";
        assert_eq!(cues(file), [(3000, None, "first".to_string()), cue(9000, 1000, "last")]);
        assert_eq!(read(""), Some(vec![]));
        assert_eq!(read(" \n\n"), Some(vec![]));
        assert_eq!(read("Dear Sir,\nthis is a letter.\n"), None);
    }

    #[test]
    fn tags_make_the_look() {
        let look = |bold, italic, colour| Look { bold, italic, colour, ..Look::default() };
        let read = text("<b>a <I>b</b></i> <font face=x color='Red'>c<font size=3>d</font></FONT>e");
        let pieces: Vec<_> = read.pieces.iter().map(|piece| (&piece.text[..], piece.look)).collect();
        let red = look(false, false, Some([255, 0, 0]));
        let all = [
            ("a ", look(true, false, None)),
            ("b", look(true, true, None)),
            (" ", look(false, false, None)),
            ("cd", red),
            ("e", Look::default()),
        ];
        assert_eq!(pieces, all);
    }

    #[test]
    fn only_tags_are_taken_for_tags() {
        for (data, plain) in [
            ("I <3 you > me", "I <3 you > me"),
            ("<a@b.c> <John:> < 3 >", "<a@b.c> <John:> < 3 >"),
            ("<whispering>a<br>b<br/>c</x>", "a\nb\nc"),
            ("<i", "<i"),
            ("<<i>a", "<a"),
            ("{i}a{note}", "{i}a{note}"),
            ("{\\an8}{\\pos(1,2)}a{\\b1}b", "ab"),
            ("{\\an8", "{\\an8"),
            ("C:\\New &amp; {", "C:\\New &amp; {"),
        ] {
            assert_eq!(text(data).plain(), plain, "{data}");
        }
        assert_eq!(text("{\\an8}{\\an1}a").place, Place::new(8));
        assert_eq!(text("{\\a6}a").place, Place::new(8));
    }

    #[test]
    fn what_is_written_reads_back() {
        for data in [
            "a",
            "{\\an8}<b>a <i>b</i></b>\n<u>c</u><s>d</s>",
            "<font color=\"#ff8000\">a</font> b",
        ] {
            assert_eq!(super::data(&text(data)), data);
        }
        let file = "1\n00:00:01,000 --> 00:00:02,500\nOne\ntwo\n\n2\n00:00:03,000 --> \
                    00:00:04,000\nThree\n\n";
        let all = read(file).unwrap();
        let ends = [Duration::from_millis(2500), Duration::from_secs(4)];
        assert_eq!(write(&all, &ends), file);
        let gap = [Cue { data: Bytes::from_static(b"a\n \n\nb\r\n"), ..all[0].clone() }];
        assert_eq!(write(&gap, &ends), "1\n00:00:01,000 --> 00:00:02,500\na\nb\n\n");
    }
}
