//! What a file says about itself besides its pictures and sound: titles,
//! names, languages, chapters and covers.
//!
//! Every format has its own way to store these, and its own names for them.
//! Here they have the names that ffmpeg shows, which is what the options of
//! `liteenc` take as well. [`crate::demux::Demuxer::metadata`] gives them, and
//! [`crate::mux::Muxer::set_metadata`] takes them.
//!
//! None of it is needed to play a file, so nothing here is ever a reason not
//! to read one. What makes no sense is left out.

use std::time::Duration;

use bytes::Bytes;

pub(crate) mod comments;
pub(crate) mod date;
pub mod ffmetadata;
pub(crate) mod id3;
pub(crate) mod ilst;
pub(crate) mod info;
pub mod language;
pub(crate) mod matroska;
pub mod timecode;

pub use id3::Id3Version;
pub use timecode::Timecode;

/// Everything a file says about itself.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Metadata {
    pub tags: Tags,
    /// One for each track, in the order of [`crate::demux::Demuxer::tracks`],
    /// and then one for each of [`crate::demux::Demuxer::skipped`]. A muxer
    /// takes them in the order of its own tracks. Empty, or shorter than that,
    /// when nothing is known.
    pub tracks: Vec<TrackInfo>,
    /// In the order of their times.
    pub chapters: Vec<Chapter>,
    pub covers: Vec<Cover>,
    /// Only Matroska has them.
    pub attachments: Vec<Attachment>,
}

impl Metadata {
    /// Whether there is nothing to write.
    pub fn is_empty(&self) -> bool {
        let Metadata { tags, tracks, chapters, covers, attachments } = self;
        tags.is_empty()
            && chapters.is_empty()
            && covers.is_empty()
            && attachments.is_empty()
            && tracks.iter().all(|track| *track == TrackInfo::default())
    }

    /// The same with chapters that come this much later.
    pub(crate) fn later(mut self, by: Duration) -> Self {
        for chapter in &mut self.chapters {
            chapter.start = chapter.start.saturating_add(by);
            chapter.end = chapter.end.saturating_add(by);
        }
        self
    }

    /// The same with chapters whose times count from `start`. Those that are over
    /// by then are left out.
    pub fn counted_from(mut self, start: Duration) -> Self {
        let moved = |time: Duration| match time.saturating_sub(start) {
            _ if time == Duration::MAX => time,
            // What was added and is taken off again may be a nanosecond off.
            time => Duration::from_micros((time.as_nanos() as u64).saturating_add(500) / 1000),
        };
        self.chapters.retain(|chapter| chapter.end > start || chapter.start >= start);
        for chapter in &mut self.chapters {
            (chapter.start, chapter.end) = (moved(chapter.start), moved(chapter.end));
        }
        self
    }
}

/// What a file says about one of its tracks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackInfo {
    /// Three letters as in ISO 639-2, such as `eng` or `deu`, or a longer tag
    /// as in BCP 47, such as `pt-BR`. `None` if it is not known.
    pub language: Option<String>,
    pub title: Option<String>,
    /// Played when nobody chooses.
    pub is_default: bool,
    /// Shown whatever is chosen, such as subtitles for signs.
    pub is_forced: bool,
    /// Somebody talks about the film.
    pub is_commentary: bool,
    /// What the first picture is counted as. A tag `timecode` of the file says it for
    /// all tracks, and comes before this one.
    pub timecode: Option<Timecode>,
}

/// A part of the file with a name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chapter {
    /// On the timeline of the packets.
    pub start: Duration,
    /// [`Duration::MAX`] if it is only known that it goes on to the end.
    pub end: Duration,
    pub title: String,
}

/// How many chapters are read at most.
pub(crate) const MOST_CHAPTERS: usize = 10_000;

/// Gives every chapter without an end the start of the next one, and puts them
/// in the order of their times.
pub(crate) fn close_chapters(chapters: &mut [Chapter], end_of_file: Option<Duration>) {
    chapters.sort_by_key(|chapter| chapter.start);
    let starts: Vec<Duration> = chapters.iter().skip(1).map(|chapter| chapter.start).collect();
    let last = end_of_file.unwrap_or(Duration::MAX);
    for (chapter, next) in chapters.iter_mut().zip(starts.into_iter().chain([last])) {
        if chapter.end == Duration::MAX {
            chapter.end = next.max(chapter.start);
        }
    }
}

/// A file that goes along with a film, such as a font for its subtitles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attachment {
    /// Whoever made the file chose this: it can be any text.
    pub name: String,
    /// Such as `application/x-truetype-font`.
    pub mime: String,
    pub description: String,
    pub data: Bytes,
}

/// A picture that belongs to the file as a whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cover {
    /// Such as `image/jpeg`.
    pub mime: String,
    pub description: String,
    /// What it shows, with the numbers that ID3 and FLAC share:
    /// [`Cover::FRONT`], 4 for the back, and so on up to 20.
    pub kind: u8,
    /// The whole picture file.
    pub data: Bytes,
}

impl Cover {
    pub const FRONT: u8 = 3;

    /// `None` for what is no picture, such as a link to one. `stated` is what
    /// the file calls its type, which is often wrong, and counts only when the
    /// picture's first bytes say nothing.
    pub fn new(data: Bytes, stated: &str) -> Option<Self> {
        let mime = match sniff(&data) {
            Some(mime) => mime.to_string(),
            None if stated.starts_with("image/") && data.len() > 16 => stated.to_string(),
            None => return None,
        };
        Some(Cover { mime, description: String::new(), kind: Self::FRONT, data })
    }

    /// Width, height and bits per pixel, or zeros where they aren't known.
    pub fn dimensions(&self) -> (u32, u32, u32) {
        dimensions(&self.data).unwrap_or_default()
    }

    /// What a file with this picture in it is called at its end.
    pub(crate) fn extension(&self) -> &str {
        match self.mime.as_str() {
            "image/jpeg" => "jpg",
            other => other.strip_prefix("image/").unwrap_or("bin"),
        }
    }
}

/// The type of a picture file, by its first bytes.
fn sniff(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        return Some("image/webp");
    }
    let known: [(&[u8], &str); 5] = [
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"GIF8", "image/gif"),
        (b"BM", "image/bmp"),
        (b"II*\0", "image/tiff"),
    ];
    known.iter().find(|(start, _)| data.starts_with(start)).map(|&(_, mime)| mime)
}

fn dimensions(data: &[u8]) -> Option<(u32, u32, u32)> {
    let be16 = |at: usize| {
        data.get(at..at + 2).map(|b| u32::from(u16::from_be_bytes([b[0], b[1]])))
    };
    let be32 = |at: usize| Some(be16(at)? << 16 | be16(at + 2)?);
    match sniff(data)? {
        "image/png" => {
            let (bits, colour) = (*data.get(24)?, *data.get(25)?);
            let samples = match colour {
                2 => 3,
                4 => 2,
                6 => 4,
                _ => 1,
            };
            Some((be32(16)?, be32(20)?, u32::from(bits) * samples))
        }
        "image/jpeg" => {
            let mut at = 2;
            loop {
                let marker = be16(at)?;
                match marker {
                    // The frame header, whatever the kind of coding. Three of
                    // the numbers in this range are for tables.
                    0xffc0..=0xffcf if !matches!(marker, 0xffc4 | 0xffc8 | 0xffcc) => {
                        let bits = u32::from(*data.get(at + 4)?) * u32::from(*data.get(at + 9)?);
                        return Some((be16(at + 7)?, be16(at + 5)?, bits));
                    }
                    // Filling between two segments.
                    0xffff => at += 1,
                    0xff01..=0xfffe => at += 2 + be16(at + 2)? as usize,
                    _ => return None,
                }
            }
        }
        _ => None,
    }
}

/// Names and their values, in the order of the file. A name can have several
/// values, and capital letters make no difference in it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tags {
    list: Vec<(String, String)>,
}

impl Tags {
    /// A file with more of them is damaged or made to be slow.
    const MOST: usize = 2_000;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// All names with their values. A name with several values comes several
    /// times.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.list.iter().map(|(name, value)| (name.as_str(), value.as_str()))
    }

    /// The first value of a name.
    pub fn get(&self, name: &str) -> Option<&str> {
        let found = self.list.iter().find(|(other, _)| other.eq_ignore_ascii_case(name));
        found.map(|(_, value)| value.as_str())
    }

    pub fn values<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        let matching = self.list.iter().filter(move |(other, _)| other.eq_ignore_ascii_case(name));
        matching.map(|(_, value)| value.as_str())
    }

    /// Every name once, with all its values.
    pub fn groups(&self) -> Vec<(&str, Vec<&str>)> {
        let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
        for (name, value) in &self.list {
            match groups.iter_mut().find(|(other, _)| other.eq_ignore_ascii_case(name)) {
                Some((_, values)) => values.push(value),
                None => groups.push((name, vec![value])),
            }
        }
        groups
    }

    /// Adds a value to those that the name has. Nothing happens if it has this
    /// one, or without a name or a value.
    pub fn add(&mut self, name: impl Into<String>, value: impl Into<String>) {
        let (name, value) = (name.into(), value.into());
        let is_new = !self.values(&name).any(|other| other == value);
        if is_new && !name.is_empty() && !value.is_empty() && self.list.len() < Self::MOST {
            self.list.push((name, value));
        }
    }

    /// Replaces the values of a name. An empty one takes the name away.
    pub fn set(&mut self, name: &str, value: &str) {
        let place = self.list.iter().position(|(other, _)| other.eq_ignore_ascii_case(name));
        self.remove(name);
        if !name.is_empty() && !value.is_empty() {
            let place = place.unwrap_or(self.list.len());
            self.list.insert(place, (name.to_string(), value.to_string()));
        }
    }

    pub fn remove(&mut self, name: &str) {
        self.list.retain(|(other, _)| !other.eq_ignore_ascii_case(name));
    }

    /// Keeps the names that `wants` is true for.
    pub fn retain(&mut self, mut wants: impl FnMut(&str) -> bool) {
        self.list.retain(|(name, _)| wants(name));
    }

    /// Takes over the names from `others` that aren't here.
    pub fn fill_from(&mut self, others: &Tags) {
        let missing: Vec<_> =
            others.iter().filter(|(name, _)| self.get(name).is_none()).collect();
        self.list.extend(missing.into_iter().map(|(n, v)| (n.to_string(), v.to_string())));
        self.list.truncate(Self::MOST);
    }
}

/// The values of a name as one, for formats that only have one. ffmpeg puts
/// this between them too.
pub(crate) fn joined(values: &[&str]) -> String {
    values.join(";")
}

/// The name that a format has for something, out of a list of its own names
/// with ours.
fn ours<'a, K: PartialEq>(names: &[(K, &'a str)], theirs: &K) -> Option<&'a str> {
    names.iter().find(|(other, _)| other == theirs).map(|&(_, name)| name)
}

/// The other way round.
fn theirs<'a, K>(names: &'a [(K, &str)], ours: &str) -> Option<&'a K> {
    names.iter().find(|(_, name)| name.eq_ignore_ascii_case(ours)).map(|(theirs, _)| theirs)
}

/// Text whose file doesn't say how it is stored: UTF-16 if it starts with a byte
/// order mark, UTF-8 if it can be that, and Latin-1 if not, as old programs wrote
/// it. It ends at the first zero.
pub(crate) fn guess_text(data: &[u8]) -> String {
    if let [mark @ (0xfe | 0xff), other @ (0xfe | 0xff), text @ ..] = data {
        if mark != other {
            let text = id3::utf16(text, *mark == 0xfe);
            return text.split('\0').next().unwrap_or_default().to_string();
        }
    }
    let data = data.split(|&byte| byte == 0).next().unwrap_or_default();
    match std::str::from_utf8(data) {
        Ok(text) => text.to_string(),
        Err(_) => latin1(data),
    }
}

/// The name in a sample of a chapter track: how many bytes, and then these.
pub(crate) fn chapter_text(sample: &[u8]) -> String {
    let Some((length, text)) = sample.split_first_chunk() else {
        return String::new();
    };
    guess_text(&text[..text.len().min(u16::from_be_bytes(*length).into())])
}

fn latin1(data: &[u8]) -> String {
    data.iter().map(|&byte| char::from(byte)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_found_whatever_their_letters() {
        let mut tags = Tags::new();
        tags.add("ARTIST", "One");
        tags.add("title", "T");
        tags.add("artist", "Two");
        tags.add("artist", "One");
        tags.add("empty", "");
        tags.add("", "nameless");
        assert_eq!(tags.len(), 3);
        assert_eq!(tags.get("Artist"), Some("One"));
        assert_eq!(tags.groups(), [("ARTIST", vec!["One", "Two"]), ("title", vec!["T"])]);

        tags.set("artist", "Three");
        assert_eq!(tags.iter().collect::<Vec<_>>(), [("artist", "Three"), ("title", "T")]);
        tags.set("TITLE", "");
        assert_eq!(tags.get("title"), None);

        let mut more = Tags::new();
        more.add("Artist", "Four");
        more.add("album", "A");
        tags.fill_from(&more);
        assert_eq!(tags.iter().collect::<Vec<_>>(), [("artist", "Three"), ("album", "A")]);
    }

    #[test]
    fn there_is_an_end_to_how_many_tags_are_kept() {
        let mut tags = Tags::new();
        for n in 0..Tags::MOST + 10 {
            tags.add(format!("name{n}"), "x");
        }
        assert_eq!(tags.len(), Tags::MOST);
    }

    #[test]
    fn chapters_end_where_the_next_one_starts() {
        let second = Duration::from_secs;
        let chapter = |start, end| Chapter { start, end, title: String::new() };
        let mut chapters =
            vec![chapter(second(5), Duration::MAX), chapter(second(0), Duration::MAX), chapter(second(2), second(3))];
        close_chapters(&mut chapters, Some(second(9)));
        let times: Vec<_> = chapters.iter().map(|c| (c.start.as_secs(), c.end.as_secs())).collect();
        assert_eq!(times, [(0, 2), (2, 3), (5, 9)]);
    }

    #[test]
    fn a_picture_says_itself_what_it_is() {
        let png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x40\0\0\0\x30\x08\x02\0\0\0";
        let cover = Cover::new(Bytes::from_static(png), "image/jpg").unwrap();
        assert_eq!((cover.mime.as_str(), cover.dimensions()), ("image/png", (64, 48, 24)));

        let jpeg = b"\xff\xd8\xff\xe0\0\x04ab\xff\xff\xc2\0\x11\x08\0\x30\0\x40\x03\0\0";
        let cover = Cover::new(Bytes::from_static(jpeg), "").unwrap();
        assert_eq!((cover.mime.as_str(), cover.dimensions()), ("image/jpeg", (64, 48, 24)));
        // Cut off at any place it is still a picture, of a size nobody knows.
        for length in 3..jpeg.len() - 3 {
            let cover = Cover::new(Bytes::copy_from_slice(&jpeg[..length]), "").unwrap();
            assert_eq!(cover.dimensions(), (0, 0, 0), "{length}");
        }
        assert_eq!(Cover::new(Bytes::from_static(b"http://a.b/c.jpg and more"), "-->"), None);
    }
}
