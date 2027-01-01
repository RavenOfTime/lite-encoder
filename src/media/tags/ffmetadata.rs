//! ffmpeg's text files with the tags and chapters of a film, to be changed in an
//! editor and put back:
//!
//! ```text
//! ;FFMETADATA1
//! title=Holidays
//! [CHAPTER]
//! TIMEBASE=1/1000
//! START=0
//! END=60000
//! title=On the way
//! ```
//!
//! `=`, `;`, `#`, `\` and the end of a line have a `\` in front of them where they
//! belong to a name or a value.

use std::fmt::Write;
use std::time::Duration;

use super::{close_chapters, Chapter, Metadata, MOST_CHAPTERS};

/// What every file starts with. A number follows, which is always 1.
pub const START: &str = ";FFMETADATA";

/// `None` for a file that is no such thing.
pub fn read(text: &str) -> Option<Metadata> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if !text.starts_with(START) {
        return None;
    }
    let mut about = Metadata::default();
    let mut section = Section::File;
    let mut base = NANOSECONDS;
    for line in lines(text) {
        let is_header = line.starts_with('[') && line.ends_with(']');
        if is_header {
            section = match line.as_str() {
                "[CHAPTER]" if about.chapters.len() < MOST_CHAPTERS => {
                    let title = String::new();
                    about.chapters.push(Chapter { start: Duration::ZERO, end: Duration::MAX, title });
                    base = NANOSECONDS;
                    Section::Chapter
                }
                // The tags of streams have no use without the streams.
                _ => Section::Other,
            };
            continue;
        }
        let Some((name, value)) = split(&line) else {
            continue;
        };
        match (section, about.chapters.last_mut()) {
            (Section::File, _) => about.tags.add(plain(name), plain(value)),
            (Section::Chapter, Some(chapter)) => match name {
                "TIMEBASE" => base = time_base(value).unwrap_or(base),
                "START" => chapter.start = time(value, base).unwrap_or(chapter.start),
                "END" => chapter.end = time(value, base).unwrap_or(chapter.end),
                _ if name.eq_ignore_ascii_case("title") => chapter.title = plain(value),
                _ => {}
            },
            _ => {}
        }
    }
    close_chapters(&mut about.chapters, None);
    Some(about)
}

pub fn write(about: &Metadata) -> String {
    let mut out = format!("{START}1\n");
    let tag = |out: &mut String, name: &str, value: &str| {
        escape(out, name);
        out.push('=');
        escape(out, value);
        out.push('\n');
    };
    for (name, value) in about.tags.iter() {
        tag(&mut out, name, value);
    }
    for chapter in &about.chapters {
        // One that goes on to an end that nobody knows has only a start.
        let end = if chapter.end == Duration::MAX { chapter.start } else { chapter.end };
        let (start, end) = (chapter.start.as_nanos(), end.as_nanos());
        let is_whole = [start, end].iter().all(|time| time % 1_000_000 == 0);
        let (per_second, unit) = if is_whole { (1_000, 1_000_000) } else { (1_000_000_000, 1) };
        let (start, end) = (start / unit, end / unit);
        // Writing into a string never fails.
        let _ = writeln!(out, "[CHAPTER]\nTIMEBASE=1/{per_second}\nSTART={start}\nEND={end}");
        if !chapter.title.is_empty() {
            tag(&mut out, "title", &chapter.title);
        }
    }
    out
}

#[derive(Clone, Copy)]
enum Section {
    File,
    Chapter,
    Other,
}

/// What a time is in when no `TIMEBASE` says so: a numerator and a denominator.
const NANOSECONDS: (u64, u64) = (1, 1_000_000_000);

/// The lines without comments. One goes on in the next behind a `\`.
fn lines(text: &str) -> impl Iterator<Item = String> + '_ {
    let mut rest = text.lines();
    std::iter::from_fn(move || {
        let mut line = rest.find(|line| !line.is_empty() && !line.starts_with([';', '#']))?.to_string();
        while line.chars().rev().take_while(|&c| c == '\\').count() % 2 == 1 {
            let Some(next) = rest.next() else {
                break;
            };
            line.push('\n');
            line.push_str(next);
        }
        Some(line)
    })
}

/// At the first `=` that has no `\` in front of it.
fn split(line: &str) -> Option<(&str, &str)> {
    let mut is_escaped = false;
    for (at, c) in line.char_indices() {
        match c {
            _ if is_escaped => is_escaped = false,
            '\\' => is_escaped = true,
            '=' => return Some((&line[..at], &line[at + 1..])),
            _ => {}
        }
    }
    None
}

fn plain(text: &str) -> String {
    let mut chars = text.chars();
    let next = || match chars.next()? {
        '\\' => chars.next(),
        c => Some(c),
    };
    std::iter::from_fn(next).collect()
}

fn escape(out: &mut String, text: &str) {
    for c in text.chars() {
        if matches!(c, '=' | ';' | '#' | '\\' | '\n') {
            out.push('\\');
        }
        out.push(c);
    }
}

fn time_base(text: &str) -> Option<(u64, u64)> {
    let (over, under) = text.split_once('/')?;
    let (over, under) = (over.trim().parse().ok()?, under.trim().parse().ok()?);
    (over > 0 && under > 0).then_some((over, under))
}

fn time(text: &str, (over, under): (u64, u64)) -> Option<Duration> {
    let count: u64 = text.trim().parse().ok()?;
    let nanos = u128::from(count).checked_mul(u128::from(over))?.checked_mul(1_000_000_000)?;
    u64::try_from(nanos / u128::from(under)).ok().map(Duration::from_nanos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_is_read_again() {
        let mut about = Metadata::default();
        about.tags.set("title", "a=b; #1 \\ c\nsecond line\\");
        about.tags.set("odd=name", "[CHAPTER]");
        about.chapters = vec![
            Chapter { start: Duration::ZERO, end: Duration::from_millis(1500), title: "One".into() },
            Chapter { start: Duration::from_millis(1500), end: Duration::from_nanos(2_000_000_001), title: "\n".into() },
        ];
        let text = write(&about);
        assert!(text.starts_with(";FFMETADATA1\ntitle=a\\=b\\; \\#1 \\\\ c\\\nsecond line\\\\\n"), "{text}");
        assert!(text.contains("[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1500\ntitle=One\n"), "{text}");
        assert_eq!(read(&text), Some(about));
    }

    #[test]
    fn files_from_an_editor_are_read() {
        let text = "\u{feff};FFMETADATA1\r\ntitle=T\r\n# no\r\n;no\r\nnothing\r\nempty=\r\n[STREAM]\r\ntitle=S\r\n\
                    [CHAPTER]\r\nSTART=2000000000\r\ntitle=B\r\n[CHAPTER]\r\nTIMEBASE=1/10\r\nSTART=5\r\nEND=x\r\ntitle=A\r\n";
        let about = read(text).unwrap();
        assert_eq!(about.tags.iter().collect::<Vec<_>>(), [("title", "T")]);
        let chapters: Vec<_> = about.chapters.iter().map(|c| (c.start, c.end, &c.title[..])).collect();
        let (half, two) = (Duration::from_millis(500), Duration::from_secs(2));
        assert_eq!(chapters, [(half, two, "A"), (two, Duration::MAX, "B")]);
        assert_eq!(read("title=T"), None);
    }

    #[test]
    fn numbers_that_make_no_sense_do_no_harm() {
        let text = format!(
            ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=0/0\nSTART={0}\nEND=-5\n[CHAPTER]\nTIMEBASE={0}/1\nSTART={0}\n\\",
            u64::MAX
        );
        assert_eq!(read(&text).unwrap().chapters.len(), 2);
    }
}
