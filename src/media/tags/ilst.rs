//! The `udta` box of MP4 and QuickTime files: the list of items that iTunes
//! made usual (`meta` with `ilst`), QuickTime's older texts next to it, and
//! Nero's chapters (`chpl`). Apple's QuickTime File Format has the first two.

use std::time::Duration;

use bytes::Bytes;

use super::id3::genre;
use super::{
    close_chapters, guess_text, joined, ours, theirs, Chapter, Cover, Metadata, Tags,
    MOST_CHAPTERS,
};

/// The items with a text, and our names for them. Of two for the same thing the
/// first one is written.
const TEXTS: [(&[u8; 4], &str); 43] = [
    (b"\xa9nam", "title"),
    (b"\xa9ART", "artist"),
    (b"\xa9aut", "artist"),
    (b"\xa9ope", "original_artist"),
    (b"\xa9src", "original_source"),
    (b"\xa9url", "URL"),
    (b"aART", "album_artist"),
    (b"\xa9wrt", "composer"),
    (b"\xa9com", "composer"),
    (b"\xa9alb", "album"),
    (b"\xa9day", "date"),
    (b"\xa9too", "encoder"),
    (b"\xa9swr", "encoder"),
    (b"\xa9cmt", "comment"),
    (b"\xa9gen", "genre"),
    (b"cprt", "copyright"),
    (b"\xa9cpy", "copyright"),
    (b"\xa9grp", "grouping"),
    (b"\xa9lyr", "lyrics"),
    (b"desc", "description"),
    (b"\xa9des", "description"),
    (b"ldes", "synopsis"),
    (b"tvsh", "show"),
    (b"tven", "episode_id"),
    (b"tvnn", "network"),
    (b"keyw", "keywords"),
    (b"\xa9key", "keywords"),
    (b"catg", "category"),
    (b"purd", "purchase_date"),
    (b"sonm", "sort_name"),
    (b"soar", "sort_artist"),
    (b"soal", "sort_album"),
    (b"soaa", "sort_album_artist"),
    (b"soco", "sort_composer"),
    (b"sosn", "sort_show"),
    (b"\xa9dir", "director"),
    (b"\xa9prd", "producer"),
    (b"\xa9prf", "performers"),
    (b"\xa9mak", "make"),
    (b"\xa9mod", "model"),
    (b"\xa9xyz", "location"),
    (b"\xa9st3", "subtitle"),
    (b"\xa9enc", "encoded_by"),
];

/// The items with a number, and how many bytes it takes.
const NUMBERS: [(&[u8; 4], &str, usize); 9] = [
    (b"cpil", "compilation", 1),
    (b"pgap", "gapless_playback", 1),
    (b"pcst", "podcast", 1),
    (b"hdvd", "hd_video", 1),
    (b"stik", "media_type", 1),
    (b"rtng", "rating", 1),
    (b"tvsn", "season_number", 4),
    (b"tves", "episode_sort", 4),
    (b"tmpo", "bpm", 2),
];

/// Seconds from 1904, where the dates of these files start, to 1970.
pub(crate) const EPOCH: i64 = 2_082_844_800;

/// What a `data` box says it holds.
const TYPE_NONE: u32 = 0;
const TYPE_UTF8: u32 = 1;
const TYPE_UTF16: u32 = 2;
const TYPE_JPEG: u32 = 13;
const TYPE_PNG: u32 = 14;
const TYPE_NUMBER: u32 = 21;
const TYPE_BMP: u32 = 27;

/// Who gave an item without a code of its own its name.
const ITUNES: &[u8] = b"com.apple.iTunes";

/// English, in the five bits a letter that QuickTime has. What the texts are
/// in isn't known.
const UNDETERMINED: [u8; 2] = [0x55, 0xc4];

/// Goes through boxes one behind the other, as long as they make sense.
struct Boxes(Bytes);

impl Iterator for Boxes {
    type Item = ([u8; 4], Bytes);

    fn next(&mut self) -> Option<Self::Item> {
        let head = self.0.first_chunk::<8>()?;
        let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let name = [head[4], head[5], head[6], head[7]];
        let end = match size {
            // To the end of what they are in. Some writers put four zeros at the
            // end of `udta`, but then there are less than eight bytes.
            0 => self.0.len(),
            _ => size.min(self.0.len()),
        };
        if end < 8 {
            return None;
        }
        let data = self.0.slice(8..end);
        self.0 = self.0.slice(end..);
        Some((name, data))
    }
}

/// The body of `udta`. Chapters of Nero's kind are read as well, for a file
/// that has no others; `end` is where the last one stops.
pub(crate) fn read(udta: &Bytes, end: Option<Duration>) -> Metadata {
    let mut metadata = Metadata::default();
    let mut texts = Tags::new();
    for (name, body) in Boxes(udta.clone()) {
        match &name {
            b"meta" => read_meta(&body, &mut metadata),
            b"chpl" => metadata.chapters = read_chapters(&body, end),
            b"loci" => {
                if let Some(place) = read_location(&body) {
                    texts.add("location", place);
                }
            }
            [0xa9, ..] => {
                let code = &name;
                if let (Some(name), Some(text)) = (ours(&TEXTS, &code), old_text(&body)) {
                    texts.add(name, text);
                }
            }
            _ => {}
        }
    }
    metadata.tags.fill_from(&texts);
    metadata
}

/// A `meta` box, which has a version in front in MP4 and none in QuickTime.
pub(crate) fn read_meta(body: &Bytes, metadata: &mut Metadata) {
    let has_version = body.get(4..8) != Some(b"hdlr");
    let body = body.slice(if has_version { 4 } else { 0 }.min(body.len())..);
    let mut keys = Vec::new();
    for (name, body) in Boxes(body) {
        match &name {
            // Names of any length, which the items count from 1.
            b"keys" => {
                let list = Boxes(body.slice(body.len().min(8)..));
                keys = list.map(|(_, name)| guess_text(&name)).collect();
            }
            b"ilst" => {
                for (code, body) in Boxes(body) {
                    read_item(code, body, &keys, metadata);
                }
            }
            _ => {}
        }
    }
}

fn read_item(code: [u8; 4], body: Bytes, keys: &[String], metadata: &mut Metadata) {
    let mut own_name = None;
    for (name, body) in Boxes(body) {
        if &name == b"name" {
            own_name = body.get(4..).map(guess_text);
        }
        // Its type and its language are in front.
        if &name != b"data" || body.len() < 8 {
            continue;
        }
        let kind = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) & 0xff_ffff;
        let value = body.slice(8..);
        let tags = &mut metadata.tags;
        match &code {
            b"covr" => metadata.covers.extend(Cover::new(value, "")),
            b"trkn" | b"disk" => {
                if let Some(text) = read_place(&value) {
                    tags.add(if &code == b"trkn" { "track" } else { "disc" }, text);
                }
            }
            b"gnre" => {
                let genre = read_number(&value).and_then(|number| genre(number.checked_sub(1)? as usize));
                tags.add("genre", genre.unwrap_or_default());
            }
            b"----" => {
                if let (Some(name), Some(text)) = (&own_name, read_value(kind, &value)) {
                    tags.add(name.as_str(), text);
                }
            }
            _ => {
                let number = NUMBERS.iter().find(|(other, ..)| **other == code);
                let key = (u32::from_be_bytes(code) as usize).checked_sub(1).and_then(|n| keys.get(n));
                if let Some((_, name, _)) = number {
                    tags.add(*name, read_number(&value).unwrap_or_default().to_string());
                } else if let Some(name) = ours(&TEXTS, &&code).or(key.map(String::as_str)) {
                    tags.add(name, read_value(kind, &value).unwrap_or_default());
                }
            }
        }
    }
}

/// `3/12`, or `3` when nobody says of how many.
fn read_place(value: &[u8]) -> Option<String> {
    let number = |at: usize| Some(u16::from_be_bytes([*value.get(at)?, *value.get(at + 1)?]));
    match (number(2)?, number(4).unwrap_or(0)) {
        (0, 0) => None,
        (number, 0) => Some(number.to_string()),
        (number, count) => Some(format!("{number}/{count}")),
    }
}

fn read_number(value: &[u8]) -> Option<u64> {
    let bytes = value.get(..value.len()).filter(|bytes| (1..=8).contains(&bytes.len()))?;
    Some(bytes.iter().fold(0, |sum, &byte| sum << 8 | u64::from(byte)))
}

/// A value of any type as a text. `None` for pictures and the like.
fn read_value(kind: u32, value: &[u8]) -> Option<String> {
    match kind {
        // With zeros in it, it is something of a program's own.
        TYPE_NONE if value.split(|&byte| byte == 0).skip(1).any(|rest| !rest.is_empty()) => None,
        TYPE_NONE | TYPE_UTF8 => Some(guess_text(value)),
        TYPE_UTF16 => {
            let units = value.as_chunks().0.iter().map(|&unit| u16::from_be_bytes(unit));
            Some(char::decode_utf16(units).map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)).collect())
        }
        // With a sign, and without one.
        TYPE_NUMBER => {
            let number = read_number(value)? as i64;
            let unused = 64 - 8 * value.len() as u32;
            Some((number << unused >> unused).to_string())
        }
        22 => read_number(value).map(|number| number.to_string()),
        23 => Some(f32::from_be_bytes(value.try_into().ok()?).to_string()),
        24 => Some(f64::from_be_bytes(value.try_into().ok()?).to_string()),
        _ => None,
    }
}

/// QuickTime's texts: a length, a language, and the text, for one or more
/// languages. Only the first counts.
fn old_text(body: &Bytes) -> Option<String> {
    // Some programs put items of the new kind here.
    if body.get(4..8) == Some(b"data") {
        return read_value(TYPE_UTF8, body.get(16..)?);
    }
    let length = usize::from(u16::from_be_bytes([*body.first()?, *body.get(1)?]));
    let rest = body.get(4..)?;
    Some(guess_text(&rest[..length.min(rest.len())])).filter(|text| !text.is_empty())
}

/// 3GPP's box for a place, in the form of ISO 6709 that the others have.
fn read_location(body: &[u8]) -> Option<String> {
    // Version, flags, language, then a name up to a zero, and what is there.
    let rest = body.get(6..)?;
    let end = rest.iter().position(|&byte| byte == 0)?;
    let number = |at: usize| {
        let bytes = rest.get(end + 2 + at..)?.first_chunk::<4>()?;
        Some(f64::from(i32::from_be_bytes(*bytes)) / 65536.0)
    };
    let (longitude, latitude) = (number(0)?, number(4)?);
    Some(format!("{latitude:+08.4}{longitude:+09.4}/"))
}

/// Nero's chapters: only where each starts, in units of 100 nanoseconds.
fn read_chapters(body: &[u8], end: Option<Duration>) -> Vec<Chapter> {
    // Version 1 has four more bytes in front of the count.
    let start = if body.first() == Some(&0) { 4 } else { 8 };
    let count = body.get(start).copied().unwrap_or(0);
    let mut rest = body.get(start + 1..).unwrap_or_default();
    let mut chapters = Vec::new();
    for _ in 0..count {
        let Some((time, behind)) = rest.split_first_chunk::<8>() else {
            break;
        };
        let Some((&length, behind)) = behind.split_first() else {
            break;
        };
        let title = &behind[..usize::from(length).min(behind.len())];
        rest = &behind[title.len()..];
        let start = Duration::from_nanos(u64::from_be_bytes(*time).saturating_mul(100));
        chapters.push(Chapter { start, end: Duration::MAX, title: guess_text(title) });
    }
    debug_assert!(chapters.len() <= MOST_CHAPTERS);
    close_chapters(&mut chapters, end);
    chapters
}

fn boxed(name: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let size: usize = 8 + parts.iter().map(|part| part.len()).sum::<usize>();
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&(size as u32).to_be_bytes());
    out.extend_from_slice(name);
    parts.iter().for_each(|part| out.extend_from_slice(part));
    out
}

fn data_box(kind: u32, value: &[u8]) -> Vec<u8> {
    boxed(b"data", &[&kind.to_be_bytes(), &[0; 4], value])
}

/// Whether this picture has a place in the list.
pub(crate) fn holds(cover: &Cover) -> bool {
    cover_type(cover).is_some()
}

fn cover_type(cover: &Cover) -> Option<u32> {
    // Sizes have 32 bits, and there are more boxes around it.
    match cover.mime.as_str() {
        _ if cover.data.len() > 1 << 31 => None,
        "image/jpeg" => Some(TYPE_JPEG),
        "image/png" => Some(TYPE_PNG),
        "image/bmp" => Some(TYPE_BMP),
        _ => None,
    }
}

/// A `udta` box for `metadata`, or nothing when there is nothing to say.
pub(crate) fn write(metadata: &Metadata) -> Vec<u8> {
    let mut items = Vec::new();
    let mut place = Vec::new();
    for (name, values) in metadata.tags.groups() {
        if name.eq_ignore_ascii_case("location") {
            // Phones put it next to the list, and look for it there.
            let text = values[0].as_bytes();
            let length = (text.len() as u16).to_be_bytes();
            if text.len() < 256 {
                place = boxed(b"\xa9xyz", &[&length, &UNDETERMINED, text]);
            }
        } else {
            items.extend(item(name, &values));
        }
    }
    let mut covers = Vec::new();
    for cover in &metadata.covers {
        covers.extend(cover_type(cover).map(|kind| data_box(kind, &cover.data)).unwrap_or_default());
    }
    if !covers.is_empty() {
        items.extend(boxed(b"covr", &[&covers]));
    }
    let mut body = Vec::new();
    if !items.is_empty() {
        // The handler: a version, a zero, `mdir`, who made it, and no name.
        let handler = boxed(b"hdlr", &[&[0; 8], b"mdirappl", &[0; 9]]);
        body.extend(boxed(b"meta", &[&[0; 4], &handler, &boxed(b"ilst", &[&items])]));
    }
    body.extend(place);
    if !metadata.chapters.is_empty() {
        body.extend(boxed(b"chpl", &[&chapters(&metadata.chapters)]));
    }
    if body.is_empty() { body } else { boxed(b"udta", &[&body]) }
}

fn item(name: &str, values: &[&str]) -> Vec<u8> {
    let lower = name.to_ascii_lowercase();
    if lower == "creation_time" {
        // `mvhd` has it.
        return Vec::new();
    }
    if let "track" | "disc" = lower.as_str() {
        let (number, count) = values[0].split_once('/').unwrap_or((values[0], ""));
        let Ok(number) = number.trim().parse::<u16>() else {
            return Vec::new();
        };
        let count = count.trim().parse::<u16>().unwrap_or(0);
        let [a, b] = number.to_be_bytes();
        let [c, d] = count.to_be_bytes();
        // Only the track has two more bytes behind it.
        return if lower == "track" {
            boxed(b"trkn", &[&data_box(TYPE_NONE, &[0, 0, a, b, c, d, 0, 0])])
        } else {
            boxed(b"disk", &[&data_box(TYPE_NONE, &[0, 0, a, b, c, d])])
        };
    }
    if let Some((code, _, width)) = NUMBERS.iter().find(|(_, other, _)| *other == lower) {
        if let Ok(number) = values[0].trim().parse::<u32>() {
            if u64::from(number) < 1 << (8 * width) {
                let bytes = number.to_be_bytes();
                return boxed(code, &[&data_box(TYPE_NUMBER, &bytes[4 - width..])]);
            }
        }
    }
    if let Some(code) = theirs(&TEXTS, name) {
        return boxed(code, &[&data_box(TYPE_UTF8, joined(values).as_bytes())]);
    }
    let values: Vec<u8> =
        values.iter().flat_map(|value| data_box(TYPE_UTF8, value.as_bytes())).collect();
    let mean = boxed(b"mean", &[&[0; 4], ITUNES]);
    let name = boxed(b"name", &[&[0; 4], name.as_bytes()]);
    boxed(b"----", &[&mean, &name, &values])
}

/// The body of `chpl`, which counts chapters with one byte. For more of them
/// there is the chapter track.
fn chapters(chapters: &[Chapter]) -> Vec<u8> {
    let count = chapters.len().min(255);
    let mut out = vec![1, 0, 0, 0, 0, 0, 0, 0, count as u8];
    for chapter in &chapters[..count] {
        let time = u64::try_from(chapter.start.as_nanos() / 100).unwrap_or(u64::MAX);
        out.extend_from_slice(&time.to_be_bytes());
        let title = shortened(&chapter.title, 255);
        out.push(title.len() as u8);
        out.extend_from_slice(title.as_bytes());
    }
    out
}

/// At most `most` bytes of a text, up to the end of a letter.
pub(crate) fn shortened(text: &str, most: usize) -> &str {
    let mut end = text.len().min(most);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(metadata: &Metadata) -> Vec<(&str, &str)> {
        metadata.tags.iter().collect()
    }

    /// `udta` without its header.
    fn body(udta: Vec<u8>) -> Bytes {
        Bytes::from(udta).slice(8..)
    }

    #[test]
    fn what_is_written_is_read_again() {
        let mut metadata = Metadata::default();
        let tags = [
            ("title", "Tïtle"), ("artist", "A"), ("track", "3/12"), ("disc", "1"),
            ("compilation", "1"), ("bpm", "120"), ("season_number", "300"), ("rating", "good"),
            ("MusicBrainz Track Id", "x"), ("MusicBrainz Track Id", "y"),
            ("location", "+12.3+045.6/"),
        ];
        for (name, value) in tags {
            metadata.tags.add(name, value);
        }
        for start in [&b"\xff\xd8\xff\xe0 jpeg"[..], b"\x89PNG\r\n\x1a\n png"] {
            metadata.covers.extend(Cover::new(Bytes::from_static(start), ""));
        }
        let time = Duration::from_millis;
        metadata.chapters = vec![
            Chapter { start: time(0), end: time(1500), title: "Öne".into() },
            Chapter { start: time(1500), end: time(2000), title: String::new() },
        ];
        let read_back = read(&body(write(&metadata)), Some(time(2000)));
        assert_eq!(list(&read_back), tags);
        assert_eq!(read_back, metadata);
        assert!(write(&Metadata::default()).is_empty());

        // Pictures of other kinds have no place, and what is no number neither.
        metadata.covers = Cover::new(Bytes::from_static(b"GIF89a"), "").into_iter().collect();
        assert!(!holds(&metadata.covers[0]));
        metadata.tags = Tags::new();
        metadata.tags.add("track", "three");
        metadata.tags.add("artist", "A");
        metadata.tags.add("artist", "B");
        let read_back = read(&body(write(&metadata)), None);
        assert_eq!((list(&read_back), read_back.covers.len()), (vec![("artist", "A;B")], 0));
    }

    #[test]
    fn items_of_other_programs() {
        let texts = |code: &[u8; 4], values: &[(u32, &[u8])]| {
            boxed(code, &[&values.iter().flat_map(|(kind, value)| data_box(*kind, value)).collect::<Vec<u8>>()])
        };
        let items = [
            texts(b"\xa9ART", &[(1, b"one"), (1, b"two")]),
            texts(b"\xa9ART", &[(1, b"three")]),
            texts(b"\xa9nam", &[(2, b"\0T\0\xef")]),
            texts(b"\xa9alb", &[(0, b"untyped\0")]),
            texts(b"gnre", &[(0, b"\0\x12")]),
            texts(b"abcd", &[(1, b"unknown")]),
            texts(b"cpil", &[(21, b"")]),
            texts(b"keyw", &[(0, b"vers\0\0\0\x01")]),
        ];
        let meta = boxed(b"meta", &[&[0; 4], &boxed(b"ilst", &[&items.concat()])]);
        // A QuickTime text next to them only counts for what isn't there yet.
        let old = [
            boxed(b"\xa9nam", &[&[0, 3, 0, 0], b"old"]),
            boxed(b"\xa9mak", &[&[0, 2, 0, 0], b"MK"]),
            boxed(b"loci", &[&[0; 6], b"x\0\0", &(-0x0002_8000i32).to_be_bytes(), &0x000c_4000i32.to_be_bytes()]),
        ];
        let read_back = read(&Bytes::from([meta, old.concat()].concat()), None);
        let wanted = [
            ("artist", "one"), ("artist", "two"), ("artist", "three"), ("title", "Tï"),
            ("album", "untyped"), ("genre", "Rock"), ("compilation", "0"), ("make", "MK"),
            ("location", "+12.2500-002.5000/"),
        ];
        assert_eq!(list(&read_back), wanted);
    }

    #[test]
    fn a_phone_names_its_items_in_a_list() {
        let key = |name: &str| boxed(b"mdta", &[name.as_bytes()]);
        let keys = [&[0; 4][..], &2u32.to_be_bytes(), &key("com.a.make"), &key("com.a.model")].concat();
        let item = |n: u32, text: &[u8]| boxed(&n.to_be_bytes(), &[&data_box(1, text)]);
        let items = [item(2, b"M"), item(1, b"A"), item(3, b"nothing")].concat();
        let handler = boxed(b"hdlr", &[&[0; 25]]);
        let meta = [handler, boxed(b"keys", &[&keys]), boxed(b"ilst", &[&items])].concat();
        let mut metadata = Metadata::default();
        read_meta(&meta.into(), &mut metadata);
        assert_eq!(list(&metadata), [("com.a.model", "M"), ("com.a.make", "A")]);
    }

    #[test]
    fn damaged_boxes_never_stop_anything() {
        let mut metadata = Metadata::default();
        for (name, value) in [("title", "T"), ("track", "3/12"), ("bpm", "120"), ("own", "x")] {
            metadata.tags.add(name, value);
        }
        metadata.covers.extend(Cover::new(Bytes::from_static(b"\xff\xd8\xff\xe0 data"), ""));
        let end = Duration::MAX;
        metadata.chapters.push(Chapter { start: Duration::ZERO, end, title: "C".into() });
        let data = write(&metadata);
        for at in 0..data.len() {
            for byte in [0, 0x7f, 0xff] {
                let mut broken = data.clone();
                broken[at] = byte;
                read(&body(broken), None);
            }
            read(&Bytes::copy_from_slice(&data[8.min(at)..at]), None);
        }
    }
}
