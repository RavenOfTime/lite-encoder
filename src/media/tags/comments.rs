//! Vorbis comments: `NAME=value`, as FLAC, Vorbis and Opus have them, and the
//! picture block of FLAC (RFC 9639, sections 8.6 and 8.8; the Vorbis I
//! specification, section 5; RFC 7845, section 5.2).

use std::time::Duration;

use bytes::Bytes;

use super::{close_chapters, ours, theirs, Chapter, Cover, Metadata, MOST_CHAPTERS};

/// What programs put into files that they write.
const VENDOR: &str = "liteenc";

/// The names that are not the same as ours.
const NAMES: [(&str, &str); 4] = [
    ("ALBUMARTIST", "album_artist"),
    ("TRACKNUMBER", "track"),
    ("DISCNUMBER", "disc"),
    ("DESCRIPTION", "comment"),
];

/// Says which speakers the channels of a FLAC stream are for (RFC 9639, section
/// 8.6.2). It belongs to the sound.
pub(crate) const MASK: &str = "WAVEFORMATEXTENSIBLE_CHANNEL_MASK";
/// A FLAC picture block in Base64, for formats that have comments only.
const PICTURE: &str = "METADATA_BLOCK_PICTURE";
/// An older way: only the picture file, in Base64.
const COVER_ART: &str = "COVERART";

/// All comments. `end` is where the sound ends.
pub(crate) fn read(data: &[u8], end: Option<Duration>) -> Metadata {
    let mut metadata = Metadata::default();
    let mut chapters: Vec<(u32, Chapter, bool)> = Vec::new();
    for comment in comments(data) {
        let Some(at) = comment.iter().position(|&byte| byte == b'=') else {
            continue;
        };
        let Ok(name) = std::str::from_utf8(&comment[..at]) else {
            continue;
        };
        let value = &comment[at + 1..];
        if name.eq_ignore_ascii_case(MASK) {
            continue;
        }
        if name.eq_ignore_ascii_case(PICTURE) {
            let block = Bytes::from(from_base64(value));
            metadata.covers.extend(read_picture(&block));
            continue;
        }
        if name.eq_ignore_ascii_case(COVER_ART) {
            metadata.covers.extend(Cover::new(from_base64(value).into(), ""));
            continue;
        }
        let value = super::guess_text(value);
        if let Some((number, is_name)) = chapter_number(name) {
            let place = chapters.iter().position(|(other, ..)| *other == number);
            let place = match place {
                Some(place) => place,
                None if chapters.len() < MOST_CHAPTERS => {
                    let end = Duration::MAX;
                    chapters.push((
                        number,
                        Chapter { start: Duration::ZERO, end, title: String::new() },
                        false,
                    ));
                    chapters.len() - 1
                }
                None => continue,
            };
            let (_, chapter, has_time) = &mut chapters[place];
            if is_name {
                chapter.title = value;
            } else if let Some(time) = read_time(&value) {
                (chapter.start, *has_time) = (time, true);
            }
            continue;
        }
        let upper = name.to_ascii_uppercase();
        metadata.tags.add(ours(&NAMES, &upper.as_str()).unwrap_or(name), value);
    }
    // A name alone is no chapter.
    metadata.chapters =
        chapters.into_iter().filter(|(.., has_time)| *has_time).map(|(_, c, _)| c).collect();
    close_chapters(&mut metadata.chapters, end);
    metadata
}

/// Every comment, `NAME=` included, behind the name of the program that wrote
/// them.
pub(crate) fn comments(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = data;
    let _vendor = split_text(&mut rest);
    let count = rest.split_first_chunk().map_or(0, |(count, after)| {
        rest = after;
        u32::from_le_bytes(*count)
    });
    (0..count).map_while(move |_| split_text(&mut rest))
}

/// Takes a text with its length in front off `data`.
fn split_text<'a>(data: &mut &'a [u8]) -> Option<&'a [u8]> {
    let (length, rest) = data.split_first_chunk()?;
    let (text, rest) = rest.split_at_checked(u32::from_le_bytes(*length) as usize)?;
    *data = rest;
    Some(text)
}

/// The block for `metadata`, with `first` in front of its comments. Covers only
/// go in `with_covers`: a FLAC file has blocks of their own for them.
pub(crate) fn write(metadata: &Metadata, first: &[String], with_covers: bool) -> Vec<u8> {
    let mut list = first.to_vec();
    for (name, value) in metadata.tags.iter() {
        // Players look for COMMENT. DESCRIPTION is what the first proposal had.
        let name = match theirs(&NAMES, name) {
            _ if name.eq_ignore_ascii_case("comment") => name,
            Some(theirs) => theirs,
            None => name,
        };
        // The name can't have what stands behind it.
        let name: String =
            name.chars().map(|c| if matches!(c, ' '..='}' if c != '=') { c } else { '_' }).collect();
        list.push(format!("{name}={value}"));
    }
    // There are three digits, so 1000 chapters are all there can be, with number 0.
    let first = if metadata.chapters.len() < 1000 { 1 } else { 0 };
    for (chapter, number) in metadata.chapters.iter().zip(first..1000) {
        let ms = (chapter.start.as_micros() + 500) / 1000;
        let (hours, minutes) = (ms / 3_600_000, ms / 60_000 % 60);
        let (seconds, ms) = (ms / 1000 % 60, ms % 1000);
        list.push(format!("CHAPTER{number:03}={hours:02}:{minutes:02}:{seconds:02}.{ms:03}"));
        if !chapter.title.is_empty() {
            list.push(format!("CHAPTER{number:03}NAME={}", chapter.title));
        }
    }
    if with_covers {
        let covers = metadata.covers.iter().map(write_picture);
        list.extend(covers.map(|block| format!("{PICTURE}={}", to_base64(&block))));
    }
    let mut out = (VENDOR.len() as u32).to_le_bytes().to_vec();
    out.extend_from_slice(VENDOR.as_bytes());
    out.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for text in list {
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }
    out
}

/// `block` with what `old` says about who made the sound, which is still the same:
/// the name of the program in front, and the comments called `ENCODER`.
pub(crate) fn with_maker_of(old: &[u8], block: &[u8]) -> Vec<u8> {
    let (mut before, mut rest) = (old, block);
    let (Some(vendor), Some(_)) = (split_text(&mut before), split_text(&mut rest)) else {
        return block.to_vec();
    };
    let Some((count, rest)) = rest.split_first_chunk::<4>() else {
        return block.to_vec();
    };
    let mut count = u32::from_le_bytes(*count);
    let mut before = before.get(4..).unwrap_or_default();
    let mut makers = Vec::new();
    while let Some(comment) = split_text(&mut before) {
        if comment.get(..8).is_some_and(|name| name.eq_ignore_ascii_case(b"encoder=")) {
            makers.extend_from_slice(&(comment.len() as u32).to_le_bytes());
            makers.extend_from_slice(comment);
            count += 1;
        }
    }
    let length = (vendor.len() as u32).to_le_bytes();
    [&length, vendor, &count.to_le_bytes(), &makers, rest].concat()
}

/// `CHAPTER001` or `CHAPTER001NAME`: the number, and whether it is the latter.
fn chapter_number(name: &str) -> Option<(u32, bool)> {
    let upper = name.to_ascii_uppercase();
    let rest = upper.strip_prefix("CHAPTER")?;
    let digits = rest.strip_suffix("NAME").unwrap_or(rest);
    let is_number = digits.len() >= 2 && digits.bytes().all(|byte| byte.is_ascii_digit());
    is_number.then(|| digits.parse().ok())?.map(|number| (number, digits.len() < rest.len()))
}

/// `00:01:02.345`
fn read_time(text: &str) -> Option<Duration> {
    let mut seconds = 0.0;
    for part in text.trim().splitn(3, ':') {
        let part: f64 = part.parse().ok()?;
        seconds = seconds * 60.0 + part;
    }
    // Milliseconds are what the format has, and what others round to.
    Duration::try_from_secs_f64(seconds)
        .ok()
        .and_then(|time| Some(Duration::from_millis(u64::try_from((time.as_micros() + 500) / 1000).ok()?)))
}

/// The body of a FLAC picture block. The picture stays a part of `block`.
pub(crate) fn read_picture(block: &Bytes) -> Option<Cover> {
    let mut at = 0;
    let mut number = || {
        let bytes = block.get(at..at + 4)?;
        at += 4;
        Some(u32::from_be_bytes(bytes.try_into().ok()?) as usize)
    };
    let kind = number()?;
    let length = number()?;
    let mime = at..at.checked_add(length)?;
    at = mime.end;
    let mut number = || {
        let bytes = block.get(at..at.checked_add(4)?)?;
        at += 4;
        Some(u32::from_be_bytes(bytes.try_into().ok()?) as usize)
    };
    let length = number()?;
    let description = at..at.checked_add(length)?;
    // The size, and how many bits and colours it has: the picture knows.
    at = description.end.checked_add(16)?;
    let length = u32::from_be_bytes(block.get(at..at.checked_add(4)?)?.try_into().ok()?) as usize;
    at += 4;
    // Some programs count wrong. A picture that is cut short is better than none.
    let end = at.saturating_add(length).min(block.len());
    let mime = super::latin1(block.get(mime)?);
    let mut cover = Cover::new(block.slice(at..end), &mime)?;
    cover.description = super::guess_text(block.get(description)?);
    cover.kind = u8::try_from(kind).unwrap_or(0);
    Some(cover)
}

pub(crate) fn write_picture(cover: &Cover) -> Vec<u8> {
    let (width, height, depth) = cover.dimensions();
    let mut out = Vec::with_capacity(32 + cover.data.len());
    let mut push = |number: usize| out.extend_from_slice(&(number as u32).to_be_bytes());
    push(cover.kind.into());
    push(cover.mime.len());
    out.extend_from_slice(cover.mime.as_bytes());
    out.extend_from_slice(&(cover.description.len() as u32).to_be_bytes());
    out.extend_from_slice(cover.description.as_bytes());
    // The last one is for pictures with a palette.
    for number in [width, height, depth, 0, cover.data.len() as u32] {
        out.extend_from_slice(&number.to_be_bytes());
    }
    out.extend_from_slice(&cover.data);
    out
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn to_base64(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for part in data.chunks(3) {
        let bytes = [part[0], part.get(1).copied().unwrap_or(0), part.get(2).copied().unwrap_or(0)];
        let bits = u32::from_be_bytes([0, bytes[0], bytes[1], bytes[2]]);
        for n in 0..4 {
            let digit = BASE64[(bits >> (18 - 6 * n)) as usize & 63];
            out.push(if n <= part.len() { digit.into() } else { '=' });
        }
    }
    out
}

/// Up to the first sign that can't be in it.
fn from_base64(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut count) = (0u32, 0);
    for &sign in text.iter().filter(|sign| !sign.is_ascii_whitespace()) {
        let digit = match sign {
            b'A'..=b'Z' => sign - b'A',
            b'a'..=b'z' => sign - b'a' + 26,
            b'0'..=b'9' => sign - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => break,
        };
        bits = bits << 6 | u32::from(digit);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(list: &[&[u8]]) -> Vec<u8> {
        let mut out = 1u32.to_le_bytes().to_vec();
        out.push(b'x');
        out.extend_from_slice(&(list.len() as u32).to_le_bytes());
        for text in list {
            out.extend_from_slice(&(text.len() as u32).to_le_bytes());
            out.extend_from_slice(text);
        }
        out
    }

    #[test]
    fn comments_become_tags_and_back() {
        let data = block(&[
            b"TITLE=T\xc3\xaf", b"ARTIST=A", b"Artist=B", b"TRACKNUMBER=3", b"ALBUMARTIST=AA",
            b"DISCNUMBER=1/2", b"DESCRIPTION=d", b"COMMENT=c", b"no equals", b"=nameless",
            b"WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x4", b"OLD=\xe4", b"SUM=1=1",
        ]);
        let read_back = read(&data, None);
        let wanted = [
            ("TITLE", "Tï"), ("ARTIST", "A"), ("Artist", "B"), ("track", "3"),
            ("album_artist", "AA"), ("disc", "1/2"), ("comment", "d"), ("COMMENT", "c"),
            ("OLD", "ä"), ("SUM", "1=1"),
        ];
        assert_eq!(read_back.tags.iter().collect::<Vec<_>>(), wanted);
        let written = write(&read_back, &["FIRST=1".into()], false);
        let texts: Vec<&[u8]> = comments(&written).collect();
        assert_eq!(texts[0], b"FIRST=1");
        assert_eq!(texts[4], b"TRACKNUMBER=3");
        assert_eq!(texts[5], b"ALBUMARTIST=AA");
        let mut again = read(&written, None);
        again.tags.remove("first");
        assert_eq!(again, read_back);
    }

    #[test]
    fn chapters_and_covers_go_through_comments() {
        let mut cover = Cover::new(Bytes::from_static(b"\xff\xd8\xff\xe0 no more"), "").unwrap();
        cover.description = "Rück".into();
        cover.kind = 4;
        let time = Duration::from_millis;
        let chapter = |start, end, title: &str| Chapter { start, end, title: title.into() };
        let metadata = Metadata {
            chapters: vec![
                chapter(time(0), time(61_001), "One"),
                chapter(time(61_001), time(7_300_250), ""),
                chapter(time(7_300_250), time(9_000_000), "Three=3"),
            ],
            covers: vec![cover],
            ..Default::default()
        };
        let written = write(&metadata, &[], true);
        assert!(comments(&written).any(|text| text == b"CHAPTER003=02:01:40.250"));
        assert_eq!(read(&written, Some(time(9_000_000))), metadata);
        assert!(read(&write(&metadata, &[], false), None).covers.is_empty());
    }

    #[test]
    fn numbers_of_chapters_have_three_digits() {
        let chapter = |n: u64| Chapter {
            start: Duration::from_secs(n),
            end: Duration::from_secs(n + 1),
            title: format!("Name {n}"),
        };
        for (count, first, last) in [(999, "CHAPTER001=", "CHAPTER999="), (1100, "CHAPTER000=", "CHAPTER999=")] {
            let metadata = Metadata { chapters: (0..count).map(chapter).collect(), ..Default::default() };
            let written = write(&metadata, &[], true);
            let names: Vec<_> = comments(&written).filter(|text| !text.contains(&b'N')).collect();
            assert!(names[0].starts_with(first.as_bytes()), "{count}");
            assert!(names.last().unwrap().starts_with(last.as_bytes()), "{count}");
            let read_back = read(&written, None).chapters;
            assert_eq!(read_back.len() as u64, count.min(1000));
            // Only the last one doesn't say where it ends.
            assert!(read_back[..998] == metadata.chapters[..998], "{count}");
        }
    }

    #[test]
    fn base64_is_what_rfc_4648_has() {
        for (data, text) in
            [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foobar", "Zm9vYmFy")]
        {
            assert_eq!(to_base64(data.as_bytes()), text);
            assert_eq!(from_base64(text.as_bytes()), data.as_bytes());
        }
    }

    #[test]
    fn damaged_comments_are_read_as_far_as_they_go() {
        let data = block(&[b"TITLE=T", b"ARTIST=A"]);
        for length in 0..data.len() {
            assert!(read(&data[..length], None).tags.len() <= 1);
        }
        let mut huge = data.clone();
        huge[5..9].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(read(&huge, None).tags.len(), 2);
        let cover = Cover::new(Bytes::from_static(b"\xff\xd8\xff\xe0 no more"), "").unwrap();
        let picture = Bytes::from(write_picture(&cover));
        for length in 0..picture.len() {
            read_picture(&picture.slice(..length));
        }
        for at in 0..32 {
            let mut broken = picture.to_vec();
            broken[at] = 0xff;
            read_picture(&broken.into());
        }
    }
}
