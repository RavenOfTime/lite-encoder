//! ID3 tags: versions 2.2, 2.3 and 2.4 in front of the sound, and version 1 at
//! the end of the file (<https://id3.org>). Version 2.4 is written, or 2.3 for
//! players that know nothing newer.
//!
//! The text of a frame can have several values with a zero between them. That
//! is how 2.4 has it, and programs wrote it into older tags as well.

use std::borrow::Cow;
use std::time::Duration;

use bytes::Bytes;

use super::{
    close_chapters, guess_text, latin1, ours, theirs, Chapter, Cover, Metadata, Tags,
    MOST_CHAPTERS,
};

/// The version of a tag that is written.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Id3Version {
    /// 2.3, of 1999: what Windows and old players read.
    V3,
    /// 2.4.
    #[default]
    V4,
}

/// The frames with a text, and our names for what is in them.
const FRAMES: [(&str, &str); 22] = [
    ("TIT2", "title"),
    ("TPE1", "artist"),
    ("TALB", "album"),
    ("TPE2", "album_artist"),
    ("TPE3", "performer"),
    ("TCOM", "composer"),
    ("TRCK", "track"),
    ("TPOS", "disc"),
    ("TDRC", "date"),
    ("TDRL", "date"),
    ("TDEN", "creation_time"),
    ("TCON", "genre"),
    ("TCOP", "copyright"),
    ("TPUB", "publisher"),
    ("TENC", "encoded_by"),
    ("TSSE", "encoder"),
    ("TLAN", "language"),
    ("TIT1", "grouping"),
    ("TCMP", "compilation"),
    ("TSOT", "title-sort"),
    ("TSOP", "artist-sort"),
    ("TSOA", "album-sort"),
];

/// What the frames of version 2.2 became in 2.3 where only a letter more would
/// not do.
const OLD_FRAMES: [(&str, &str); 44] = [
    ("BUF", "RBUF"), ("COM", "COMM"), ("PIC", "APIC"), ("TAL", "TALB"), ("TBP", "TBPM"),
    ("TCM", "TCOM"), ("TCO", "TCON"), ("TCP", "TCMP"), ("TCR", "TCOP"), ("TDA", "TDAT"),
    ("TDY", "TDLY"), ("TEN", "TENC"), ("TFT", "TFLT"), ("TIM", "TIME"), ("TKE", "TKEY"),
    ("TLA", "TLAN"), ("TLE", "TLEN"), ("TMT", "TMED"), ("TOA", "TOPE"), ("TOF", "TOFN"),
    ("TOL", "TOLY"), ("TOR", "TORY"), ("TOT", "TOAL"), ("TP1", "TPE1"), ("TP2", "TPE2"),
    ("TP3", "TPE3"), ("TP4", "TPE4"), ("TPA", "TPOS"), ("TPB", "TPUB"), ("TRC", "TSRC"),
    ("TRD", "TRDA"), ("TRK", "TRCK"), ("TS2", "TSO2"), ("TSA", "TSOA"), ("TSC", "TSOC"),
    ("TSP", "TSOP"), ("TST", "TSOT"), ("TSS", "TSSE"), ("TT1", "TIT1"), ("TT2", "TIT2"),
    ("TT3", "TIT3"), ("TXX", "TXXX"), ("TYE", "TYER"), ("ULT", "USLT"),
];

/// Private data has a name, which stands behind this.
const PRIVATE: &str = "id3v2_priv.";

/// The tags in front of `data`, one behind the other. Where two of them have the
/// same name, the first one counts.
pub(crate) fn read(data: &Bytes) -> Metadata {
    let mut all = Metadata::default();
    let mut start = 0;
    while let Some((header, end)) = Header::at(&data[start..]) {
        let tag = read_tag(&data.slice(start + 10..start + end), &header);
        start = (start + end + header.footer).min(data.len());
        all.tags.fill_from(&tag.tags);
        if all.chapters.is_empty() {
            all.chapters = tag.chapters;
        }
        if all.covers.is_empty() {
            all.covers = tag.covers;
        }
    }
    all
}

/// The same for a whole file, which can have a tag of version 1 at its end. That
/// only has room for the start of each text, so it counts when there is nothing
/// else.
pub(crate) fn read_file(data: &Bytes) -> Metadata {
    let mut metadata = read(data);
    if metadata.tags.is_empty() {
        let end = data.len().checked_sub(128).map(|start| &data[start..]);
        metadata.tags = end.and_then(read_v1).unwrap_or_default();
    }
    metadata
}

struct Header {
    version: u8,
    flags: u8,
    /// Its length, if it has one.
    footer: usize,
}

impl Header {
    /// Of the tag that `data` starts with, and where that ends.
    fn at(data: &[u8]) -> Option<(Self, usize)> {
        let head = data.first_chunk::<10>().filter(|head| head.starts_with(b"ID3"))?;
        let size = from_seven_bits(&head[6..])?;
        let (version, flags) = (head[3], head[5]);
        // One of a version that isn't known can still be stepped over.
        let footer = if flags & 0x10 != 0 { 10 } else { 0 };
        Some((Header { version, flags, footer }, (10 + size).min(data.len())))
    }
}

/// A number with seven bits in each byte. `None` if it isn't one.
fn from_seven_bits(bytes: &[u8]) -> Option<usize> {
    let is_one = bytes.iter().all(|&byte| byte < 0x80);
    is_one.then(|| bytes.iter().fold(0, |sum, &byte| sum << 7 | usize::from(byte)))
}

/// Takes out the zeros that a tag has behind 0xff, so that no part of it looks
/// like sound.
fn synchronised(data: &Bytes) -> Bytes {
    if !data.windows(2).any(|pair| pair == [0xff, 0]) {
        return data.clone();
    }
    let mut out = Vec::with_capacity(data.len());
    let mut last = 0;
    for &byte in data.iter() {
        if !(last == 0xff && byte == 0) {
            out.push(byte);
        }
        last = byte;
    }
    out.into()
}

/// What is read out of the frames before it is put together.
#[derive(Default)]
struct Found {
    metadata: Metadata,
    year: Option<String>,
    /// Day and month, and hour and minute, two digits each.
    day: Option<String>,
    time: Option<String>,
}

fn read_tag(body: &Bytes, header: &Header) -> Metadata {
    let version = header.version;
    if !(2..=4).contains(&version) {
        return Metadata::default();
    }
    // In 2.4 every frame has its own mark for this.
    let mut body =
        if header.flags & 0x80 != 0 && version < 4 { synchronised(body) } else { body.clone() };
    if header.flags & 0x40 != 0 && version > 2 {
        let size = body.get(..4).and_then(|size| match version {
            3 => Some(u32::from_be_bytes(size.try_into().ok()?) as usize + 4),
            _ => from_seven_bits(size),
        });
        body = body.slice(size.unwrap_or(0).min(body.len())..);
    }
    let mut found = Found::default();
    for frame in Frames::new(body, version) {
        found.add(frame);
    }
    found.finish()
}

struct Frame {
    id: String,
    data: Bytes,
}

/// Goes through the frames up to the filling behind them.
struct Frames {
    body: Bytes,
    version: u8,
    at: usize,
}

impl Frames {
    fn new(body: Bytes, version: u8) -> Self {
        Frames { body, version, at: 0 }
    }

    /// The name, the size and the flags of the frame at `at`.
    fn header(&self, at: usize) -> Option<(String, usize, u8)> {
        let id = |bytes: &[u8]| {
            let is_id = bytes.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b' ');
            (is_id && bytes[0] != b' ').then(|| latin1(bytes))
        };
        if self.version == 2 {
            let head = self.body.get(at..at + 6)?;
            let size = u32::from_be_bytes([0, head[3], head[4], head[5]]) as usize;
            let old = id(&head[..3])?;
            let new = theirs_of_old(&old).map_or(old.clone(), str::to_string);
            return Some((new, size, 0));
        }
        let head = self.body.get(at..at + 10)?;
        let id = id(&head[..4])?;
        let plain = u32::from_be_bytes(head[4..8].try_into().ok()?) as usize;
        let size = match (self.version, from_seven_bits(&head[4..8])) {
            // Early programs wrote 2.4 with sizes as in 2.3. Then it is only the
            // other one that leads to another frame, or to the end.
            (4, Some(size)) if size == plain || self.is_end(at + 10 + size) => size,
            (4, Some(size)) if !self.is_end(at + 10 + plain) => size,
            _ => plain,
        };
        Some((id, size, head[9]))
    }

    /// Whether the frames can go on or end here.
    fn is_end(&self, at: usize) -> bool {
        let Some(next) = self.body.get(at..) else {
            return false;
        };
        let next = &next[..next.len().min(4)];
        next.iter().all(|&byte| byte == 0)
            || next.len() == 4
                && next.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
    }
}

fn theirs_of_old(id: &str) -> Option<&'static str> {
    OLD_FRAMES.iter().find(|(old, _)| *old == id).map(|&(_, new)| new)
}

impl Iterator for Frames {
    type Item = Frame;

    fn next(&mut self) -> Option<Frame> {
        loop {
            let (id, size, flags) = self.header(self.at)?;
            let start = self.at + if self.version == 2 { 6 } else { 10 };
            let end = start.saturating_add(size).min(self.body.len());
            self.at = end;
            let mut data = self.body.slice(start..end);
            // Compressed and encrypted ones are stepped over. Others can have
            // something in front that isn't needed.
            let (is_hidden, in_front) = match self.version {
                3 => (flags & 0xc0 != 0, usize::from(flags & 0x20 != 0)),
                4 => {
                    let length = if flags & 1 != 0 { 4 } else { 0 };
                    (flags & 0x0c != 0, length + usize::from(flags & 0x40 != 0))
                }
                _ => (false, 0),
            };
            if is_hidden || in_front > data.len() {
                continue;
            }
            data = data.slice(in_front..);
            if self.version == 4 && flags & 2 != 0 {
                data = synchronised(&data);
            }
            return Some(Frame { id, data });
        }
    }
}

/// How a frame stores its texts.
#[derive(Clone, Copy, PartialEq)]
enum Encoding {
    Latin1,
    /// With a mark in front that says in which order the bytes are.
    Utf16,
    Utf16Be,
    Utf8,
}

impl Encoding {
    fn new(byte: u8) -> Option<Self> {
        [Self::Latin1, Self::Utf16, Self::Utf16Be, Self::Utf8].get(usize::from(byte)).copied()
    }

    /// Splits `data` behind the first zero, which ends a text in front of others.
    fn split(self, data: &Bytes) -> (Bytes, Bytes) {
        let is_wide = matches!(self, Self::Utf16 | Self::Utf16Be);
        let (width, at) = if is_wide {
            (2, data.as_chunks().0.iter().position(|unit| *unit == [0, 0]).map(|unit| unit * 2))
        } else {
            (1, data.iter().position(|&byte| byte == 0))
        };
        match at {
            Some(at) => (data.slice(..at), data.slice(at + width..)),
            None => (data.clone(), Bytes::new()),
        }
    }

    /// The texts in `data`, which have zeros between them.
    fn texts(self, data: &Bytes) -> Vec<String> {
        let mut out = Vec::new();
        let mut rest = data.clone();
        while !rest.is_empty() {
            let (text, behind) = self.split(&rest);
            let text = self.text(&text);
            if !text.is_empty() {
                out.push(text);
            }
            rest = behind;
        }
        out
    }

    fn text(self, data: &[u8]) -> String {
        match self {
            Self::Latin1 => latin1(data),
            Self::Utf8 => String::from_utf8_lossy(data).into_owned(),
            Self::Utf16Be => utf16(data, true),
            Self::Utf16 => match data {
                [0xff, 0xfe, rest @ ..] => utf16(rest, false),
                [0xfe, 0xff, rest @ ..] => utf16(rest, true),
                // Without the mark it is a guess: most letters of most
                // languages have the smaller half of their number in use more
                // than the larger one. Where that says nothing, it is what
                // Windows has.
                _ => {
                    let zeros = |from: usize| data[from.min(data.len())..].iter().step_by(2).filter(|b| **b == 0).count();
                    utf16(data, zeros(0) > zeros(1))
                }
            },
        }
        .trim_start_matches('\u{feff}')
        .to_string()
    }
}

pub(super) fn utf16(data: &[u8], is_big: bool) -> String {
    let units = data.as_chunks().0.iter().map(|&unit| {
        if is_big { u16::from_be_bytes(unit) } else { u16::from_le_bytes(unit) }
    });
    char::decode_utf16(units).map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
}

impl Found {
    fn add(&mut self, Frame { id, data }: Frame) {
        let tags = &mut self.metadata.tags;
        if id == "PRIV" {
            let (owner, content) = Encoding::Latin1.split(&data);
            // Some programs keep whole files in these.
            if content.len() <= 4096 {
                add_new(tags, &format!("{PRIVATE}{}", latin1(&owner)), vec![escaped(&content)]);
            }
            return;
        }
        if id == "CHAP" {
            if self.metadata.chapters.len() < MOST_CHAPTERS {
                self.metadata.chapters.extend(read_chapter(&data));
            }
            return;
        }
        // Everything else that counts starts with how its text is stored.
        let Some(encoding) = data.first().and_then(|&byte| Encoding::new(byte)) else {
            return;
        };
        let data = data.slice(1..);
        match id.as_str() {
            "TXXX" => {
                let (name, value) = encoding.split(&data);
                let name = encoding.text(&name);
                // ffmpeg names a text for which it has no frame after one.
                let name = match name.as_str() {
                    "USLT" => "lyrics",
                    name => ours(&FRAMES, &name).unwrap_or(name),
                };
                add_new(tags, name, encoding.texts(&value));
            }
            "COMM" | "USLT" if data.len() >= 3 => {
                let (name, value) = encoding.split(&data.slice(3..));
                let name = encoding.text(&name);
                let name = match id.as_str() {
                    "USLT" => "lyrics",
                    _ if name.is_empty() => "comment",
                    _ => &name,
                };
                add_new(tags, name, encoding.texts(&value));
            }
            "APIC" => self.metadata.covers.extend(read_picture(&data, encoding)),
            "TYER" => self.year = encoding.texts(&data).into_iter().next(),
            "TDAT" => self.day = encoding.texts(&data).into_iter().next(),
            "TIME" => self.time = encoding.texts(&data).into_iter().next(),
            "TCON" => {
                let genres = encoding.texts(&data).iter().flat_map(|text| genres(text)).collect();
                add_new(tags, "genre", genres);
            }
            _ if id.starts_with('T') => {
                let name = ours(&FRAMES, &id.as_str()).unwrap_or(&id);
                add_new(tags, name, encoding.texts(&data));
            }
            _ => {}
        }
    }

    fn finish(self) -> Metadata {
        let Found { mut metadata, year, day, time } = self;
        if let (Some(year), None) = (year, metadata.tags.get("date")) {
            let mut date = year;
            if let Some((day, month)) = pairs(day.as_deref()).filter(|_| date.len() == 4) {
                date += &format!("-{month}-{day}");
                if let Some((hour, minute)) = pairs(time.as_deref()) {
                    date += &format!(" {hour}:{minute}");
                }
            }
            metadata.tags.add("date", date);
        }
        close_chapters(&mut metadata.chapters, None);
        metadata
    }
}

/// Adds a name that isn't there yet. A tag has each frame once, so another one
/// is a leftover.
fn add_new(tags: &mut Tags, name: &str, values: Vec<String>) {
    if tags.get(name).is_none() {
        for value in values {
            tags.add(name, value);
        }
    }
}

/// `0405` as `04` and `05`.
fn pairs(text: Option<&str>) -> Option<(&str, &str)> {
    let text = text.filter(|text| text.len() == 4 && text.bytes().all(|b| b.is_ascii_digit()))?;
    Some(text.split_at(2))
}

/// Bytes as a text that has them all.
fn escaped(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len());
    for &byte in data {
        match byte {
            b' '..=b'~' if byte != b'\\' => out.push(byte.into()),
            _ => out += &format!("\\x{byte:02x}"),
        }
    }
    out
}

fn unescaped(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let code = rest.strip_prefix("\\x").and_then(|code| code.get(..2));
        if let Some(byte) = code.and_then(|code| u8::from_str_radix(code, 16).ok()) {
            out.push(byte);
            rest = &rest[4..];
        } else {
            out.extend_from_slice(&rest.as_bytes()[..c.len_utf8()]);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// The picture in an `APIC` frame, which stays a part of `data`. In version 2.2
/// three letters say what it is, and here the picture does.
fn read_picture(data: &Bytes, encoding: Encoding) -> Option<Cover> {
    let is_old = [b"JPG", b"PNG", b"BMP"].iter().any(|format| data.starts_with(*format));
    let (mime, rest) = if is_old && data.get(3) != Some(&0) {
        (Bytes::new(), data.slice(3..))
    } else {
        Encoding::Latin1.split(data)
    };
    let kind = *rest.first()?;
    let (description, picture) = encoding.split(&rest.slice(1..));
    // The description of some has another width than its text says.
    let picture = match Cover::new(picture.clone(), "") {
        None if picture.first() == Some(&0) => picture.slice(1..),
        _ => picture,
    };
    let mut cover = Cover::new(picture, &latin1(&mime))?;
    cover.description = encoding.text(&description);
    cover.kind = kind;
    Some(cover)
}

/// A `CHAP` frame: its name for other frames, when it starts and ends in
/// milliseconds, where that is in the file, and frames about it.
fn read_chapter(data: &Bytes) -> Option<Chapter> {
    let (_, rest) = Encoding::Latin1.split(data);
    let time = |at: usize| {
        let bytes = rest.get(at..at + 4)?;
        Some(u32::from_be_bytes(bytes.try_into().ok()?))
    };
    let (start, end) = (time(0)?, time(4)?);
    let frames = Frames::new(rest.slice(rest.len().min(16)..), 4);
    let title = frames.filter(|frame| frame.id == "TIT2").find_map(|frame| {
        let encoding = Encoding::new(*frame.data.first()?)?;
        encoding.texts(&frame.data.slice(1..)).into_iter().next()
    });
    let start = Duration::from_millis(start.into());
    let end = match end {
        u32::MAX => Duration::MAX,
        end => Duration::from_millis(end.into()).max(start),
    };
    Some(Chapter { start, end, title: title.unwrap_or_default() })
}

/// The tag of version 1 in the last 128 bytes of a file.
fn read_v1(data: &[u8]) -> Option<Tags> {
    let data = data.strip_prefix(b"TAG")?;
    let mut tags = Tags::new();
    let mut add = |name: &str, at: usize, length: usize| {
        tags.add(name, guess_text(&data[at..at + length]).trim_end());
    };
    add("title", 0, 30);
    add("artist", 30, 30);
    add("album", 60, 30);
    add("date", 90, 4);
    add("comment", 94, 30);
    // A zero, then a number, in place of the comment's end.
    if data[122] == 0 && data[123] != 0 {
        tags.add("track", data[123].to_string());
    }
    if let Some(genre) = GENRES.get(usize::from(data[124])) {
        tags.add("genre", *genre);
    }
    Some(tags)
}

/// The genres in a text such as `Rock`, `17`, `(17)`, `(17)(13)` or
/// `(4)Eurodisco`, where the last one is a more exact name for the number.
fn genres(text: &str) -> Vec<String> {
    let by_number = |number: &str| match number {
        "RX" => Some("Remix"),
        "CR" => Some("Cover"),
        _ => GENRES.get(number.parse::<usize>().ok()?).copied(),
    };
    if let Some(genre) = by_number(text) {
        return vec![genre.to_string()];
    }
    let mut numbered = Vec::new();
    let mut rest = text;
    while let Some((number, behind)) = rest.strip_prefix('(').and_then(|rest| rest.split_once(')')) {
        let Some(genre) = by_number(number) else {
            break;
        };
        numbered.push(genre.to_string());
        rest = behind;
    }
    // A bracket that belongs to the name is there twice.
    let rest = if rest.starts_with("((") { &rest[1..] } else { rest };
    if rest.trim().is_empty() && !numbered.is_empty() { numbered } else { vec![rest.to_string()] }
}

/// The body of a tag of version 2.4, with its header, or nothing when there is
/// nothing to say.
pub(crate) fn write(metadata: &Metadata, version: Id3Version) -> Vec<u8> {
    let mut out = Writer { frames: Vec::new(), version };
    for (name, values) in metadata.tags.groups() {
        out.tag(name, &values);
    }
    for (n, cover) in metadata.covers.iter().enumerate() {
        // No two of them may have the same kind and description.
        let is_same =
            |other: &&Cover| other.kind == cover.kind && other.description == cover.description;
        let before = metadata.covers[..n].iter().filter(is_same).count();
        let description: Cow<str> = match before {
            0 => (&cover.description).into(),
            _ => format!("{} {}", cover.description, before + 1).into(),
        };
        let encoding = out.encoding(&[&description]);
        let head = [&[encoding][..], cover.mime.as_bytes(), &[0, cover.kind]].concat();
        out.frame("APIC", &[&head, &ended(&description, encoding), &cover.data]);
    }
    out.chapters(&metadata.chapters);
    let number = match version {
        Id3Version::V3 => 3,
        Id3Version::V4 => 4,
    };
    // What is larger than the header can say isn't written.
    match seven_bits(out.frames.len()) {
        Some(size) if !out.frames.is_empty() => {
            [b"ID3", &[number, 0, 0][..], &size[..], &out.frames].concat()
        }
        _ => Vec::new(),
    }
}

/// The numbers that stand in front of a text for how it is stored.
const LATIN1: u8 = 0;
const UTF16: u8 = 1;
const UTF8: u8 = 3;

/// A text as it is stored. Each UTF-16 text starts with a byte order mark.
fn encoded(text: &str, encoding: u8) -> Vec<u8> {
    if encoding != UTF16 {
        return text.as_bytes().to_vec();
    }
    let units = std::iter::once(0xfeff).chain(text.encode_utf16());
    units.flat_map(u16::to_le_bytes).collect()
}

/// The same with a zero behind it.
fn ended(text: &str, encoding: u8) -> Vec<u8> {
    let mut text = encoded(text, encoding);
    text.extend_from_slice(if encoding == UTF16 { &[0, 0] } else { &[0] });
    text
}

/// The year, the day and the time, as version 2.3 has them in frames of their
/// own, of a date such as `2020-03-04 10:20`.
fn split_date(date: &str) -> Option<[Option<String>; 3]> {
    let digits = |from: usize, to: usize| {
        date.get(from..to).filter(|part| part.bytes().all(|byte| byte.is_ascii_digit()))
    };
    let is_dashed = date.len() == 4 || date.as_bytes().get(4) == Some(&b'-');
    let year = digits(0, 4).filter(|_| is_dashed)?.to_string();
    let pair = |a: Option<&str>, b: Option<&str>| Some([a?, b?].concat());
    Some([Some(year), pair(digits(8, 10), digits(5, 7)), pair(digits(11, 13), digits(14, 16))])
}

/// Frames that only version 2.4 has. In 2.3 their texts go under the names that
/// they have here.
const NEW_FRAMES: [&str; 5] = ["TDRL", "TDEN", "TSOT", "TSOP", "TSOA"];

/// The frames of a tag that is being written.
struct Writer {
    frames: Vec<u8>,
    version: Id3Version,
}

impl Writer {
    /// How these texts are stored. Version 2.3 has no UTF-8, and what isn't plain
    /// ASCII is read in the wrong way too often as Latin-1.
    fn encoding(&self, texts: &[&str]) -> u8 {
        match self.version {
            Id3Version::V4 => UTF8,
            Id3Version::V3 if texts.iter().all(|text| text.is_ascii()) => LATIN1,
            Id3Version::V3 => UTF16,
        }
    }

    fn tag(&mut self, name: &str, values: &[&str]) {
        let is_old = self.version == Id3Version::V3;
        // One text, with a zero between the values, or in 2.3 a slash.
        let text = values.join(if is_old { "/" } else { "\0" });
        if let Some(owner) = name.strip_prefix(PRIVATE) {
            let owner = [owner.as_bytes(), &[0]].concat();
            return self.frame("PRIV", &[&owner, &unescaped(&values.join("\0"))]);
        }
        // Neither the language nor a name for them is known.
        let id = match name.to_ascii_lowercase().as_str() {
            "comment" => "COMM",
            "lyrics" => "USLT",
            _ => {
                let is_frame = name.len() == 4
                    && name.starts_with('T')
                    && name != "TXXX"
                    && name.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit());
                let known = theirs(&FRAMES, name).copied().or(is_frame.then_some(name));
                match known {
                    Some("TDRC") if is_old => {
                        if let Some(parts) = split_date(&text) {
                            for (id, part) in ["TYER", "TDAT", "TIME"].into_iter().zip(parts) {
                                if let Some(part) = part {
                                    self.frame(id, &[&[LATIN1], part.as_bytes()]);
                                }
                            }
                            return;
                        }
                    }
                    Some(id) if !(is_old && NEW_FRAMES.contains(&id)) => {
                        let encoding = self.encoding(&[&text]);
                        return self.frame(id, &[&[encoding], &encoded(&text, encoding)]);
                    }
                    _ => {}
                }
                let encoding = self.encoding(&[name, &text]);
                let texts = [ended(name, encoding), encoded(&text, encoding)].concat();
                return self.frame("TXXX", &[&[encoding], &texts]);
            }
        };
        // These have one text, of any length.
        let text = values.join("\n");
        let encoding = self.encoding(&[&text]);
        let texts = [ended("", encoding), encoded(&text, encoding)].concat();
        self.frame(id, &[&[encoding], b"XXX", &texts]);
    }

    /// The chapters, and a frame that says which ones there are.
    fn chapters(&mut self, chapters: &[Chapter]) {
        if chapters.is_empty() {
            return;
        }
        let ms = |time: Duration| {
            u32::try_from((time.as_micros() + 500) / 1000).unwrap_or(u32::MAX).to_be_bytes()
        };
        // The list counts them with one byte.
        if let Ok(count) = u8::try_from(chapters.len()) {
            let mut list = b"toc\0\x03".to_vec();
            list.push(count);
            list.extend((0..count).flat_map(|n| format!("ch{n}\0").into_bytes()));
            self.frame("CTOC", &[&list]);
        }
        for (n, chapter) in chapters.iter().enumerate() {
            let mut title = Writer { frames: Vec::new(), version: self.version };
            let encoding = self.encoding(&[&chapter.title]);
            title.frame("TIT2", &[&[encoding], &encoded(&chapter.title, encoding)]);
            let id = format!("ch{n}\0");
            // All ones is for not saying where in the file it is.
            let times = [ms(chapter.start), ms(chapter.end), [0xff; 4], [0xff; 4]].concat();
            self.frame("CHAP", &[id.as_bytes(), &times, &title.frames]);
        }
    }

    fn frame(&mut self, id: &str, parts: &[&[u8]]) {
        let size = parts.iter().map(|part| part.len()).sum();
        // The size of a whole tag has the same limit in both versions.
        let Some(seven) = seven_bits(size) else {
            return;
        };
        self.frames.extend_from_slice(id.as_bytes());
        self.frames.extend_from_slice(&match self.version {
            Id3Version::V3 => (size as u32).to_be_bytes(),
            Id3Version::V4 => seven,
        });
        self.frames.extend_from_slice(&[0, 0]);
        for part in parts {
            self.frames.extend_from_slice(part);
        }
    }
}

fn seven_bits(number: usize) -> Option<[u8; 4]> {
    let part = |shift: u32| (number >> shift & 0x7f) as u8;
    (number < 1 << 28).then(|| [part(21), part(14), part(7), part(0)])
}

/// Those of version 1, by their numbers, with what Winamp added to them.
const GENRES: [&str; 192] = [
    "Blues", "Classic Rock", "Country", "Dance", "Disco", "Funk", "Grunge", "Hip-Hop", "Jazz",
    "Metal", "New Age", "Oldies", "Other", "Pop", "R&B", "Rap", "Reggae", "Rock", "Techno",
    "Industrial", "Alternative", "Ska", "Death Metal", "Pranks", "Soundtrack", "Euro-Techno",
    "Ambient", "Trip-Hop", "Vocal", "Jazz+Funk", "Fusion", "Trance", "Classical", "Instrumental",
    "Acid", "House", "Game", "Sound Clip", "Gospel", "Noise", "AlternRock", "Bass", "Soul", "Punk",
    "Space", "Meditative", "Instrumental Pop", "Instrumental Rock", "Ethnic", "Gothic", "Darkwave",
    "Techno-Industrial", "Electronic", "Pop-Folk", "Eurodance", "Dream", "Southern Rock", "Comedy",
    "Cult", "Gangsta", "Top 40", "Christian Rap", "Pop/Funk", "Jungle", "Native American",
    "Cabaret", "New Wave", "Psychedelic", "Rave", "Showtunes", "Trailer", "Lo-Fi", "Tribal",
    "Acid Punk", "Acid Jazz", "Polka", "Retro", "Musical", "Rock & Roll", "Hard Rock", "Folk",
    "Folk-Rock", "National Folk", "Swing", "Fast Fusion", "Bebop", "Latin", "Revival", "Celtic",
    "Bluegrass", "Avantgarde", "Gothic Rock", "Progressive Rock", "Psychedelic Rock",
    "Symphonic Rock", "Slow Rock", "Big Band", "Chorus", "Easy Listening", "Acoustic", "Humour",
    "Speech", "Chanson", "Opera", "Chamber Music", "Sonata", "Symphony", "Booty Bass", "Primus",
    "Porn Groove", "Satire", "Slow Jam", "Club", "Tango", "Samba", "Folklore", "Ballad",
    "Power Ballad", "Rhythmic Soul", "Freestyle", "Duet", "Punk Rock", "Drum Solo", "A Cappella",
    "Euro-House", "Dance Hall", "Goa", "Drum & Bass", "Club-House", "Hardcore Techno", "Terror",
    "Indie", "BritPop", "Afro-Punk", "Polsk Punk", "Beat", "Christian Gangsta Rap", "Heavy Metal",
    "Black Metal", "Crossover", "Contemporary Christian", "Christian Rock", "Merengue", "Salsa",
    "Thrash Metal", "Anime", "Jpop", "Synthpop", "Abstract", "Art Rock", "Baroque", "Bhangra",
    "Big Beat", "Breakbeat", "Chillout", "Downtempo", "Dub", "EBM", "Eclectic", "Electro",
    "Electroclash", "Emo", "Experimental", "Garage", "Global", "IDM", "Illbient", "Industro-Goth",
    "Jam Band", "Krautrock", "Leftfield", "Lounge", "Math Rock", "New Romantic", "Nu-Breakz",
    "Post-Punk", "Post-Rock", "Psytrance", "Shoegaze", "Space Rock", "Trop Rock", "World Music",
    "Neoclassical", "Audiobook", "Audio Theatre", "Neue Deutsche Welle", "Podcast", "Indie Rock",
    "G-Funk", "Dubstep", "Garage Rock", "Psybient",
];

/// The genre with a number of version 1.
pub(super) fn genre(number: usize) -> Option<&'static str> {
    GENRES.get(number).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(id: &str, data: &[u8]) -> Vec<u8> {
        let mut out = id.as_bytes().to_vec();
        if id.len() == 3 {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes()[1..]);
        } else {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(&[0, 0]);
        }
        out.extend_from_slice(data);
        out
    }

    fn tag(version: u8, flags: u8, frames: &[Vec<u8>]) -> Bytes {
        let frames = frames.concat();
        let size = seven_bits(frames.len()).unwrap();
        [b"ID3", &[version, 0, flags][..], &size, &frames].concat().into()
    }

    fn list(metadata: &Metadata) -> Vec<(&str, &str)> {
        metadata.tags.iter().collect()
    }

    fn wide(text: &str, is_big: bool) -> Vec<u8> {
        let bytes = |unit: u16| if is_big { unit.to_be_bytes() } else { unit.to_le_bytes() };
        text.encode_utf16().flat_map(bytes).collect()
    }

    #[test]
    fn texts_are_read_in_every_encoding() {
        let marked = |text: &str, is_big| wide(&format!("\u{feff}{text}"), is_big);
        let data = tag(3, 0, &[
            frame("TIT2", &[&[1][..], &marked("Tïtel", false)].concat()),
            frame("TPE1", &[&[1][..], &marked("Ärtist", true), &[0, 0], &marked("Zwei", false)].concat()),
            frame("TALB", &[&[1][..], &wide("No märk", false)].concat()),
            frame("TPE2", &[&[1][..], &wide("No märk", true)].concat()),
            frame("TCOM", b"\0L\xe4tin"),
            frame("TPUB", &[&[2][..], &wide("ωx", true)].concat()),
            frame("TENC", b"\x03\xc3\xa4\0"),
            frame("TOPE", b"\x07what"),
        ]);
        let wanted = [
            ("title", "Tïtel"), ("artist", "Ärtist"), ("artist", "Zwei"), ("album", "No märk"),
            ("album_artist", "No märk"), ("composer", "Lätin"), ("publisher", "ωx"),
            ("encoded_by", "ä"),
        ];
        assert_eq!(list(&read(&data)), wanted);
    }

    #[test]
    fn old_dates_and_genres_are_put_together() {
        let data = tag(3, 0, &[
            frame("TYER", b"\x002001"), frame("TDAT", b"\x000405"), frame("TIME", b"\x001122"),
            frame("TCON", b"\0(17)"),
        ]);
        assert_eq!(list(&read(&data)), [("genre", "Rock"), ("date", "2001-05-04 11:22")]);
        for (text, wanted) in [
            ("17", &["Rock"][..]), ("(4)(13)", &["Disco", "Pop"]), ("(4)Eurodisco", &["Eurodisco"]),
            ("(RX)", &["Remix"]), ("((Foo)", &["(Foo)"]), ("(999)", &["(999)"]), ("Pop", &["Pop"]),
            ("999", &["999"]), ("(live)", &["(live)"]),
        ] {
            assert_eq!(genres(text), wanted, "{text}");
        }
    }

    #[test]
    fn version_2_2_has_shorter_names() {
        let mut picture = b"\0PNG\x04d\0".to_vec();
        picture.extend_from_slice(b"\x89PNG\r\n\x1a\nrest");
        let data = tag(2, 0, &[
            frame("TT2", b"\0T"), frame("TCM", b"\0C"), frame("TYE", b"\x001995"),
            frame("COM", b"\0eng\0c"), frame("PIC", &picture),
        ]);
        let metadata = read(&data);
        let wanted = [("title", "T"), ("composer", "C"), ("comment", "c"), ("date", "1995")];
        assert_eq!(list(&metadata), wanted);
        let cover = &metadata.covers[0];
        assert_eq!((cover.kind, cover.description.as_str()), (4, "d"));
        assert_eq!(cover.data, &b"\x89PNG\r\n\x1a\nrest"[..]);
    }

    #[test]
    fn sizes_and_filling_that_go_wrong_are_seen_through() {
        assert_eq!(from_seven_bits(&[1, 0, 2, 3]), Some((1 << 21) + (2 << 7) + 3));
        assert_eq!(from_seven_bits(&[0, 0, 0x80, 0]), None);
        // 2.4 with a size as in 2.3, 200 bytes: as seven bits a byte it is none.
        let long = [&[3][..], &[b'x'; 199]].concat();
        let data = tag(4, 0, &[frame("TIT2", &long), frame("TPE1", b"\x03A"), vec![0; 20]]);
        assert_eq!(read(&data).tags.get("artist"), Some("A"));
        // 256 bytes: 128 as seven bits a byte, which leads into the text.
        let long = [&[3][..], &[b'x'; 255]].concat();
        let data = tag(4, 0, &[frame("TIT2", &long), frame("TPE1", b"\x03A")]);
        assert_eq!(read(&data).tags.get("title").unwrap().len(), 255);
        assert_eq!(read(&data).tags.get("artist"), Some("A"));

        // Zeros behind every 0xff, over the whole tag.
        let frames = frame("TIT2", b"\x01\xff\x00\xfe\xff\x00\x01");
        let mut frames = frames;
        frames[7] = 5;
        let data = tag(3, 0x80, &[frames]);
        assert_eq!(read(&data).tags.get("title"), Some("\u{1ff}"));

        // A longer header, and one that is compressed.
        let mut hidden = frame("TPE1", b"\0A");
        hidden[9] = 0x80;
        let data = tag(3, 0x40, &[vec![0, 0, 0, 6, 0, 0, 0, 0, 0, 0], hidden, frame("TIT2", b"\0T")]);
        assert_eq!(list(&read(&data)), [("title", "T")]);
    }

    #[test]
    fn the_first_of_two_tags_counts_and_version_1_only_alone() {
        let first = tag(4, 0, &[frame("TIT2", b"\x03New")]);
        let second = tag(3, 0, &[frame("TIT2", b"\0Old"), frame("TPE1", b"\0A")]);
        let mut old = b"TAGV1".to_vec();
        old.resize(33, 0);
        old.extend_from_slice(b"L\xe4nger   ");
        old.resize(93, b' ');
        old.extend_from_slice(b"1999words");
        old.resize(126, 0);
        old.extend_from_slice(&[7, 17]);
        let both = Bytes::from([&first[..], &second, b"sound", &old].concat());
        assert_eq!(list(&read_file(&both)), [("title", "New"), ("artist", "A")]);
        let wanted = [
            ("title", "V1"), ("artist", "Länger"), ("date", "1999"), ("comment", "words"),
            ("track", "7"), ("genre", "Rock"),
        ];
        assert_eq!(list(&read_file(&old.into())), wanted);
    }

    #[test]
    fn what_is_written_is_read_again() {
        let mut metadata = Metadata::default();
        for (name, value) in [
            ("title", "Tïtle"), ("artist", "A"), ("artist", "B"), ("comment", "one\ntwo"),
            ("lyrics", "la"), ("Custom Name", "x"), ("Custom Name", "y"), ("TSRC", "isrc"),
            ("date", "2021-05-06"), ("id3v2_priv.some one", "a\\x00\\xffb\\x5cx"),
        ] {
            metadata.tags.add(name, value);
        }
        for kind in [3, 3, 4] {
            let mut cover = Cover::new(Bytes::from_static(b"\xff\xd8\xff\xe0 data"), "").unwrap();
            cover.kind = kind;
            metadata.covers.push(cover);
        }
        let time = Duration::from_millis;
        metadata.chapters = vec![
            Chapter { start: time(0), end: time(1500), title: "Öne".into() },
            Chapter { start: time(1500), end: time(2000), title: String::new() },
        ];
        let data = Bytes::from(write(&metadata, Id3Version::V4));
        let read_back = read(&data);
        metadata.covers[1].description = " 2".into();
        assert_eq!(read_back, metadata);
        assert_eq!(crate::demux::id3v2_length(&data), data.len());
        assert!(write(&Metadata::default(), Id3Version::V4).is_empty());

        // More than a list can count still are chapters.
        let chapter = metadata.chapters[0].clone();
        let many = Metadata { chapters: vec![chapter; 1000], ..Default::default() };
        assert_eq!(read(&write(&many, Id3Version::V4).into()).chapters.len(), 1000);
    }

    #[test]
    fn version_2_3_says_the_same_in_its_own_way() {
        let mut metadata = Metadata::default();
        for (name, value) in [
            ("title", "Tïtle 日本"), ("artist", "A"), ("artist", "B"), ("comment", "öne"),
            ("date", "2020-03-04T10:20:30"), ("title-sort", "S"), ("Custom", "é"), ("album", "Plain"),
        ] {
            metadata.tags.add(name, value);
        }
        let mut cover = Cover::new(Bytes::from_static(b"\xff\xd8\xff\xe0 data"), "").unwrap();
        cover.description = "Größe".into();
        metadata.covers.push(cover);
        let time = Duration::from_millis;
        metadata.chapters.push(Chapter { start: time(0), end: time(9), title: "Ö".into() });
        // A frame of more than 127 bytes shows how sizes are written.
        metadata.tags.add("lyrics", "la ".repeat(100));
        let data = Bytes::from(write(&metadata, Id3Version::V3));
        assert_eq!(data[..6], *b"ID3\x03\0\0");
        for (id, content) in [
            ("TYER", &b"\x002020"[..]), ("TDAT", b"\x000403"), ("TIME", b"\x001020"),
            ("TALB", b"\0Plain"), ("TPE1", b"\0A/B"), ("TXXX", b"\0title-sort\0S"),
        ] {
            let frame = [id.as_bytes(), &(content.len() as u32).to_be_bytes(), &[0, 0], content].concat();
            assert!(data.windows(frame.len()).any(|at| at == frame), "{id}");
        }
        assert!(!data.windows(4).any(|at| at == b"TDRC" || at == b"TSOT"));
        let read_back = read(&data);
        assert_eq!((&read_back.covers, &read_back.chapters), (&metadata.covers, &metadata.chapters));
        let text = |name: &str| read_back.tags.get(name).map(String::from);
        for (name, value) in [("title", "Tïtle 日本"), ("comment", "öne"), ("Custom", "é"), ("artist", "A/B")] {
            assert_eq!(text(name).as_deref(), Some(value));
        }
        assert_eq!(text("lyrics").unwrap().trim_end().len(), 299);
        assert!(text("date").unwrap().starts_with("2020-03-04"), "{:?}", text("date"));
        for (date, parts) in [("1999", 1), ("2001-02-03", 2), ("20010203", 0), ("spring", 0), ("2001-1", 1)] {
            let found = split_date(date).map_or(0, |parts| parts.iter().flatten().count());
            assert_eq!(found, parts, "{date}");
        }
    }

    #[test]
    fn a_damaged_tag_never_stops_anything() {
        let mut metadata = Metadata::default();
        metadata.tags.add("title", "Title");
        metadata.tags.add("custom", "value");
        metadata.tags.add("comment", "value");
        metadata.covers.extend(Cover::new(Bytes::from_static(b"\xff\xd8\xff\xe0 data"), ""));
        metadata.chapters.push(Chapter {
            start: Duration::ZERO,
            end: Duration::MAX,
            title: "C".into(),
        });
        let data = write(&metadata, Id3Version::V4);
        for version in 2..=5 {
            for at in 0..data.len() {
                for byte in [0, 0x7f, 0xff] {
                    let mut broken = data.clone();
                    broken[at] = byte;
                    broken[3] = version;
                    read_file(&Bytes::from(broken));
                }
                let mut short = data[..at].to_vec();
                if let Some(old) = short.get_mut(3) {
                    *old = version;
                }
                read_file(&Bytes::from(short));
            }
        }
    }
}
