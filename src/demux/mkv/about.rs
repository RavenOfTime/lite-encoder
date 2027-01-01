//! What a Matroska file says about itself: `Tags`, `Chapters`, `Attachments`, and
//! the names, languages and flags in `Tracks`.
//!
//! Each of these is read as far as it makes sense. Nothing else needs them.

use std::ops::Range;
use std::time::Duration;

use super::super::source::Headers;
use super::super::Source;
use super::{file_child, read_child, read_float, read_int, read_uint};
use crate::media::tags::matroska::{id, EPOCH, LEVELS, NAMES, PICTURES};
use crate::media::tags::{close_chapters, date, language, MOST_CHAPTERS};
use crate::media::{Attachment, Chapter, Cover, Metadata, Tags, Timecode, TrackInfo};
use crate::media::time::WEBM_TIMESTAMP_SCALE_NS;
use crate::mux::ebml::id::{
    DURATION, INFO, TIMESTAMP_SCALE, TRACKS, TRACK_ENTRY, TRACK_NUMBER, TRACK_UID,
};
use crate::Error;

/// How many of these elements are looked at. Files have each of them once.
const MOST_ELEMENTS: usize = 50;
/// How long one of them can be. Attachments are read one by one.
const MOST_BYTES: u64 = 1 << 24;
/// How far tags in tags are read.
const DEEPEST: usize = 4;
/// Tags that a program made for the packets that were in the file.
const COUNTS: [&str; 6] =
    ["DURATION", "ENCODER", "BPS", "NUMBER_OF_FRAMES", "NUMBER_OF_BYTES", "ENCODER_OPTIONS"];

/// Where the elements are that say something.
#[derive(Debug, Default)]
pub(super) struct Places(Vec<(u32, Range<u64>)>);

/// What is known about a track.
struct Entry {
    number: u64,
    uid: u64,
    info: TrackInfo,
    tags: Tags,
}

impl Places {
    pub(super) fn note(&mut self, id: u32, body: &Range<u64>) {
        let is_one = matches!(id, INFO | TRACKS | id::TAGS | id::CHAPTERS | id::ATTACHMENTS);
        let is_short = id == id::ATTACHMENTS || body.end - body.start <= MOST_BYTES;
        if is_one && is_short && self.0.len() < MOST_ELEMENTS {
            self.0.push((id, body.clone()));
        }
    }

    /// `numbers` are those of the tracks, in the order they are wanted in, and
    /// `end` is where the last packet starts. If the last chapter doesn't say where
    /// it ends, it is there, or where the file says that it ends.
    pub(super) fn read(
        &self,
        source: &Source,
        numbers: impl Iterator<Item = u32>,
        mut end: Option<Duration>,
    ) -> Result<Metadata, Error> {
        let mut about = Metadata::default();
        let mut entries: Vec<Entry> = Vec::new();
        let mut tags = Vec::new();
        for (eid, body) in &self.0 {
            match *eid {
                INFO => end = end.max(read_info(&source.read(body.clone())?, &mut about.tags)),
                TRACKS => entries = read_tracks(&source.read(body.clone())?),
                id::CHAPTERS if about.chapters.is_empty() => {
                    about.chapters = read_chapters(&source.read(body.clone())?);
                }
                id::ATTACHMENTS => read_attachments(source, body, &mut about)?,
                // These belong to tracks, which may come later.
                id::TAGS => tags.push(source.read(body.clone())?),
                _ => {}
            }
        }
        for tags in tags {
            for (eid, body) in children(&tags) {
                if eid == id::TAG {
                    read_tag(body, &mut about.tags, &mut entries);
                }
            }
        }
        if let [entry] = &mut entries[..] {
            // Then what is said about the track is about the file. Programs differ
            // in where they put it.
            for name in COUNTS {
                entry.tags.remove(name);
            }
            // That one counts as the track's.
            entry.tags.remove("timecode");
            entry.tags.retain(|name| !name.starts_with('_'));
            about.tags.fill_from(&entry.tags);
        }
        close_chapters(&mut about.chapters, end);
        let info = |number: u32| {
            let entry = entries.iter().find(|entry| entry.number == u64::from(number));
            entry.map(|entry| entry.info.clone()).unwrap_or_default()
        };
        about.tracks = numbers.map(info).collect();
        Ok(about)
    }
}

/// The elements in `body`, up to one that makes no sense.
fn children(body: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    let mut position = 0;
    std::iter::from_fn(move || {
        let (eid, child, next) = read_child(body, position, body.len(), "").ok()?;
        position = next;
        Some((eid, child))
    })
}

/// Strings can be shorter than their element, with zeros behind them.
fn text(body: &[u8]) -> String {
    let text = body.split(|&byte| byte == 0).next().unwrap_or_default();
    String::from_utf8_lossy(text).into_owned()
}

/// Returns how long the file says it lasts.
fn read_info(info: &[u8], tags: &mut Tags) -> Option<Duration> {
    let mut ticks = None;
    let mut scale = WEBM_TIMESTAMP_SCALE_NS;
    for (eid, body) in children(info) {
        match eid {
            DURATION => ticks = read_float(body).ok(),
            TIMESTAMP_SCALE => scale = read_uint(body),
            id::TITLE => tags.add("title", text(body)),
            id::DATE_UTC if body.len() == 8 => {
                let seconds = read_int(body).div_euclid(1_000_000_000) + EPOCH;
                tags.set("creation_time", &date::write(seconds).unwrap_or_default());
            }
            _ => {}
        }
    }
    Duration::try_from_secs_f64(ticks? * scale as f64 / 1e9).ok()
}

fn read_tracks(tracks: &[u8]) -> Vec<Entry> {
    let entries = children(tracks).filter(|(eid, _)| *eid == TRACK_ENTRY);
    entries.map(|(_, entry)| read_entry(entry)).collect()
}

/// The names, the language and the flags of one track.
pub(super) fn read_info_of(entry: &[u8]) -> TrackInfo {
    read_entry(entry).info
}

fn read_entry(entry: &[u8]) -> Entry {
    // A track is one to start with unless it says otherwise, and its language is
    // English.
    let mut info = TrackInfo { is_default: true, ..TrackInfo::default() };
    let (mut number, mut uid) = (0, 0);
    let mut code = "eng".to_string();
    let mut tag = None;
    for (eid, body) in children(entry) {
        match eid {
            TRACK_NUMBER => number = read_uint(body),
            TRACK_UID => uid = read_uint(body),
            id::FLAG_DEFAULT => info.is_default = read_uint(body) != 0,
            id::FLAG_FORCED => info.is_forced = read_uint(body) != 0,
            id::FLAG_COMMENTARY => info.is_commentary = read_uint(body) != 0,
            id::NAME => info.title = Some(text(body)).filter(|name| !name.is_empty()),
            id::LANGUAGE => code = text(body),
            // This one counts if there are both.
            id::LANGUAGE_BCP47 => tag = Some(text(body)),
            _ => {}
        }
    }
    info.language = language::read(&tag.unwrap_or(code));
    Entry { number, uid, info, tags: Tags::new() }
}

/// Puts the tags of one `Tag` to those of the file or to those of a track. What is
/// said about chapters and attachments has no place here.
fn read_tag(tag: &[u8], of_file: &mut Tags, entries: &mut [Entry]) {
    let mut level = 50;
    let mut tracks = Vec::new();
    for (_, targets) in children(tag).filter(|(eid, _)| *eid == id::TARGETS) {
        for (eid, body) in children(targets) {
            match (eid, read_uint(body)) {
                (id::TARGET_TYPE_VALUE, value) => level = value,
                // 0 stands for all.
                (_, 0) => {}
                (id::TAG_TRACK_UID, uid) => tracks.push(uid),
                (id::TAG_EDITION_UID | id::TAG_CHAPTER_UID | id::TAG_ATTACHMENT_UID, _) => return,
                _ => {}
            }
        }
    }
    let mut tags = Tags::new();
    let prefix = LEVELS.iter().find(|(value, _)| *value == level && tracks.is_empty());
    let prefix = prefix.map_or(String::new(), |(_, name)| format!("{name}/"));
    read_simple_tags(tag, &prefix, 0, &mut tags);
    if tracks.is_empty() {
        // The title of the file has an element of its own, which counts.
        let has_title = of_file.get("title").is_some();
        for (name, value) in tags.iter() {
            if !(has_title && name.eq_ignore_ascii_case("title")) {
                of_file.add(name, value);
            }
        }
        return;
    }
    for entry in entries.iter_mut().filter(|entry| tracks.contains(&entry.uid)) {
        if let (None, Some(title)) = (&entry.info.title, tags.get("title")) {
            entry.info.title = Some(title.to_string());
        }
        let timecode = tags.get("timecode").and_then(Timecode::parse);
        entry.info.timecode = entry.info.timecode.or(timecode);
        for (name, value) in tags.iter() {
            entry.tags.add(name, value);
        }
    }
}

fn read_simple_tags(parent: &[u8], prefix: &str, depth: usize, tags: &mut Tags) {
    for (_, simple) in children(parent).filter(|(eid, _)| *eid == id::SIMPLE_TAG) {
        let (mut name, mut value, mut language) = (String::new(), String::new(), String::new());
        for (eid, body) in children(simple) {
            match eid {
                id::TAG_NAME => name = text(body),
                id::TAG_STRING => value = text(body),
                id::TAG_LANGUAGE => language = text(body),
                _ => {}
            }
        }
        if name.is_empty() {
            continue;
        }
        let known = NAMES.iter().find(|(theirs, _)| *theirs == name).map(|(_, ours)| *ours);
        let mut name = format!("{prefix}{}", known.unwrap_or(&name));
        if !matches!(language.as_str(), "" | "und") {
            name = format!("{name}-{language}");
        }
        tags.add(&name, &value);
        if depth < DEEPEST {
            read_simple_tags(simple, &format!("{name}/"), depth + 1, tags);
        }
    }
}

/// The chapters of the edition to play: the one that says it is that, or the first.
fn read_chapters(chapters: &[u8]) -> Vec<Chapter> {
    let mut chosen = None;
    for (_, edition) in children(chapters).filter(|(eid, _)| *eid == id::EDITION_ENTRY) {
        let is_default = children(edition)
            .any(|(eid, body)| eid == id::EDITION_FLAG_DEFAULT && read_uint(body) != 0);
        if is_default {
            chosen = Some(edition);
            break;
        }
        chosen.get_or_insert(edition);
    }
    let atoms = children(chosen.unwrap_or_default()).filter(|(eid, _)| *eid == id::CHAPTER_ATOM);
    atoms.filter_map(|(_, atom)| read_atom(atom)).take(MOST_CHAPTERS).collect()
}

/// `None` for one that is not to be shown. Those within it are parts of it.
fn read_atom(atom: &[u8]) -> Option<Chapter> {
    let (mut start, mut end, mut title) = (None, Duration::MAX, None);
    for (eid, body) in children(atom) {
        match eid {
            id::CHAPTER_TIME_START => start = Some(Duration::from_nanos(read_uint(body))),
            id::CHAPTER_TIME_END => end = Duration::from_nanos(read_uint(body)),
            id::CHAPTER_FLAG_HIDDEN if read_uint(body) != 0 => return None,
            // The first of several, which are for other languages.
            id::CHAPTER_DISPLAY if title.is_none() => {
                let name = children(body).find(|(eid, _)| *eid == id::CHAP_STRING);
                title = name.map(|(_, name)| text(name));
            }
            _ => {}
        }
    }
    let start = start?;
    Some(Chapter { start, end: end.max(start), title: title.unwrap_or_default() })
}

/// The attached files. The pictures among them are covers.
fn read_attachments(source: &Source, body: &Range<u64>, about: &mut Metadata) -> Result<(), Error> {
    let mut headers = Headers::new(source);
    let mut position = body.start;
    while let Some((eid, file)) = next(&mut headers, &mut position, body.end)? {
        if eid != id::ATTACHED_FILE {
            continue;
        }
        let (mut name, mut description, mut mime) = (String::new(), String::new(), String::new());
        let mut data = None;
        let mut position = file.start;
        while let Some((eid, body)) = next(&mut headers, &mut position, file.end)? {
            let length = (body.end - body.start).min(4096);
            let short = || Ok::<_, Error>(text(&source.read(body.start..body.start + length)?));
            match eid {
                id::FILE_NAME => name = short()?,
                id::FILE_DESCRIPTION => description = short()?,
                id::FILE_MEDIA_TYPE => mime = short()?,
                id::FILE_DATA => data = Some(body),
                _ => {}
            }
        }
        // `cover.jpg`, and `small_cover_land.jpg` as well.
        let stem = name.rsplit_once('.').map_or(&name[..], |(stem, _)| stem).to_lowercase();
        let is_front = stem.contains("cover") || stem == "folder";
        let kind = PICTURES.iter().find(|(_, name)| stem == *name).map(|(kind, _)| *kind);
        let kind = if is_front { Cover::FRONT } else { kind.unwrap_or(0) };
        let Some(data) = data else {
            continue;
        };
        let data = source.read(data)?;
        let is_picture = mime.starts_with("image/") || is_front;
        match Cover::new(data.clone(), &mime).filter(|_| is_picture) {
            Some(cover) => about.covers.push(Cover { kind, description, ..cover }),
            None => about.attachments.push(Attachment { name, mime, description, data }),
        }
    }
    Ok(())
}

/// The element at `position`, which moves behind it. `None` at the end, and where
/// nothing makes sense any more.
fn next(
    headers: &mut Headers,
    position: &mut u64,
    end: u64,
) -> Result<Option<(u32, Range<u64>)>, Error> {
    if *position >= end {
        return Ok(None);
    }
    match file_child(headers, *position, end, "") {
        Ok((eid, body)) => {
            *position = body.end;
            Ok(Some((eid, body)))
        }
        Err(Error::Io(error)) => Err(error.into()),
        Err(_) => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mux::ebml::{write_bytes, write_master, write_string, write_uint};

    type Element = (u32, Vec<u8>);

    fn master(children: &[Element]) -> Vec<u8> {
        let mut out = Vec::new();
        children.iter().for_each(|(eid, body)| write_bytes(&mut out, *eid, body));
        out
    }

    fn uint(eid: u32, value: u64) -> Element {
        let mut out = Vec::new();
        write_uint(&mut out, eid, value);
        let (_, body) = children(&out).next().unwrap();
        (eid, body.to_vec())
    }

    fn string(eid: u32, value: &str) -> Element {
        (eid, value.as_bytes().to_vec())
    }

    fn simple(name: &str, value: &str, more: &[Element]) -> Element {
        let own = [string(id::TAG_NAME, name), string(id::TAG_STRING, value)];
        (id::SIMPLE_TAG, master(&[&own, more].concat()))
    }

    fn tag(targets: &[Element], tags: &[Element]) -> Element {
        let targets = (id::TARGETS, master(targets));
        (id::TAG, master(&[&[targets], tags].concat()))
    }

    fn atom(start: u64, end: Option<u64>, more: &[Element]) -> Element {
        let mut all = vec![uint(id::CHAPTER_TIME_START, start * 1_000_000_000)];
        all.extend(end.map(|end| uint(id::CHAPTER_TIME_END, end * 1_000_000_000)));
        (id::CHAPTER_ATOM, master(&[&all, more].concat()))
    }

    fn display(title: &str) -> Element {
        (id::CHAPTER_DISPLAY, master(&[string(id::CHAP_STRING, title)]))
    }

    /// What a file with these elements says, for the tracks 1 to 3.
    fn read(elements: &[Element]) -> Metadata {
        let mut places = Places::default();
        let mut file = Vec::new();
        for (eid, body) in elements {
            write_master(&mut file, *eid, body);
            let end = file.len() as u64;
            places.note(*eid, &(end - body.len() as u64..end));
        }
        let end = Some(Duration::from_secs(20));
        places.read(&bytes::Bytes::from(file).into(), 1..=3, end).unwrap()
    }

    fn list(tags: &Tags) -> Vec<(&str, &str)> {
        tags.iter().collect()
    }

    fn track(number: u64, more: &[Element]) -> Element {
        let own = [uint(TRACK_NUMBER, number), uint(TRACK_UID, 100 + number)];
        (TRACK_ENTRY, master(&[&own, more].concat()))
    }

    #[test]
    fn tags_belong_to_the_file_or_to_a_track() {
        let tracks = (TRACKS, master(&[track(1, &[string(id::NAME, "Own")]), track(2, &[])]));
        let nested = simple("SORT_WITH", "Inner", &[]);
        let tags = [
            tag(&[], &[simple("ARTIST", "A", &[nested]), simple("PART_NUMBER", "3", &[])]),
            tag(&[uint(id::TARGET_TYPE_VALUE, 50)], &[simple("TITLE", "Not this", &[])]),
            tag(&[uint(id::TARGET_TYPE_VALUE, 30)], &[simple("TITLE", "Song", &[])]),
            tag(&[], &[simple("ARTIST", "B", &[]), simple("X", "1\0\0", &[string(id::TAG_LANGUAGE, "ger")])]),
            tag(&[uint(id::TAG_TRACK_UID, 101)], &[simple("TITLE", "Not this either", &[])]),
            tag(&[uint(id::TAG_TRACK_UID, 102)], &[simple("TITLE", "Second", &[]), simple("BPS", "9", &[])]),
            tag(&[uint(id::TAG_TRACK_UID, 0)], &[simple("ALL", "yes", &[])]),
            tag(&[uint(id::TAG_CHAPTER_UID, 7)], &[simple("OF_CHAPTER", "x", &[])]),
        ];
        let info = (INFO, master(&[string(id::TITLE, "Film"), (id::DATE_UTC, vec![0; 8])]));
        // Tags may come in front of what they are about.
        let about = read(&[(id::TAGS, master(&tags)), info, tracks]);
        let expected = [
            ("title", "Film"), ("creation_time", "2001-01-01T00:00:00.000000Z"),
            ("ARTIST", "A"), ("ARTIST/SORT_WITH", "Inner"), ("track", "3"), ("TRACK/TITLE", "Song"),
            ("ARTIST", "B"), ("X-ger", "1"), ("ALL", "yes"),
        ];
        assert_eq!(list(&about.tags), expected);
        let titles: Vec<_> = about.tracks.iter().map(|track| track.title.as_deref()).collect();
        assert_eq!(titles, [Some("Own"), Some("Second"), None]);
    }

    #[test]
    fn what_is_said_about_the_only_track_is_about_the_file() {
        let tracks = (TRACKS, master(&[track(1, &[])]));
        let of_track = [simple("ALBUM", "Of it", &[]), simple("ARTIST", "B", &[]), simple("BPS", "9", &[]),
            simple("_STATISTICS_TAGS", "x", &[]), simple("ENCODER", "x", &[])];
        let tags = [tag(&[], &[simple("ARTIST", "A", &[])]), tag(&[uint(id::TAG_TRACK_UID, 101)], &of_track)];
        let about = read(&[tracks, (id::TAGS, master(&tags))]);
        assert_eq!(list(&about.tags), [("ARTIST", "A"), ("ALBUM", "Of it")]);
    }

    #[test]
    fn tracks_have_defaults_for_what_they_do_not_say() {
        let old = string(id::LANGUAGE, "fre");
        let entries = [
            track(1, &[]),
            track(3, &[string(id::LANGUAGE_BCP47, "fr-CA"), old, uint(id::FLAG_DEFAULT, 0)]),
            track(2, &[string(id::LANGUAGE, "und"), uint(id::FLAG_FORCED, 1), uint(id::FLAG_COMMENTARY, 1)]),
        ];
        let about = read(&[(TRACKS, master(&entries))]);
        let info = TrackInfo { is_default: true, ..TrackInfo::default() };
        let expected = [
            TrackInfo { language: Some("eng".into()), ..info.clone() },
            TrackInfo { is_forced: true, is_commentary: true, ..info.clone() },
            TrackInfo { language: Some("fr-CA".into()), is_default: false, ..info },
        ];
        assert_eq!(about.tracks, expected);
    }

    #[test]
    fn the_chapters_of_one_edition_count() {
        let hidden = atom(1, Some(2), &[display("Hidden"), uint(id::CHAPTER_FLAG_HIDDEN, 1)]);
        let within = atom(6, Some(7), &[display("Within")]);
        let atoms = [
            atom(5, None, &[display("Last"), within]),
            hidden,
            atom(0, None, &[display("One"), display("Eins")]),
            atom(3, Some(4), &[]),
        ];
        let first = (id::EDITION_ENTRY, master(&[atom(0, None, &[display("Other")])]));
        let chosen = [&atoms[..], &[uint(id::EDITION_FLAG_DEFAULT, 1)]].concat();
        let editions = [first.clone(), (id::EDITION_ENTRY, master(&chosen))];
        let titles = |about: &Metadata| -> Vec<(u64, u64, String)> {
            let times = |c: &Chapter| (c.start.as_secs(), c.end.as_secs(), c.title.clone());
            about.chapters.iter().map(times).collect()
        };
        let about = read(&[(id::CHAPTERS, master(&editions))]);
        let mut expected = [(0, 3, "One".into()), (3, 4, String::new()), (5, 20, "Last".into())];
        assert_eq!(titles(&about), expected);
        // The last packet starts at 20 s, and may be a long one.
        for (ticks, end) in [(12_500.0f64, 25), (5_000.0, 20), (f64::NAN, 20), (f64::MAX, 20), (-1.0, 20)] {
            let length = (DURATION, ticks.to_be_bytes().to_vec());
            let info = (INFO, master(&[length, uint(TIMESTAMP_SCALE, 2_000_000)]));
            expected[2].1 = end;
            let about = read(&[info, (id::CHAPTERS, master(&editions))]);
            assert_eq!(titles(&about), expected, "{ticks}");
        }
        // Without a word about it, it is the first one.
        let editions = [first, (id::EDITION_ENTRY, master(&atoms))];
        let about = read(&[(id::CHAPTERS, master(&editions))]);
        assert_eq!(titles(&about), [(0, 20, "Other".into())]);
    }

    #[test]
    fn pictures_are_covers_and_other_files_are_not() {
        let png = b"\x89PNG\r\n\x1a\n and so on";
        let file = |name: &str, mime: &str, data: &[u8]| {
            let own = [string(id::FILE_NAME, name), string(id::FILE_MEDIA_TYPE, mime)];
            (id::ATTACHED_FILE, master(&[&own[..], &[(id::FILE_DATA, data.to_vec())]].concat()))
        };
        let files = [
            file("Cover_land.PNG", "image/png", png),
            file("font.ttf", "font/ttf", b"font"),
            file("back.png", "image/png", png),
            file("scene 1.png", "image/png", png),
            file("cover.jpg", "application/octet-stream", b"\xff\xd8\xff and so on"),
            file("cover.txt", "text/plain", b"cover"),
        ];
        let about = read(&[(id::ATTACHMENTS, master(&files))]);
        let covers: Vec<_> = about.covers.iter().map(|cover| (cover.kind, cover.mime.as_str())).collect();
        let png = "image/png";
        assert_eq!(covers, [(Cover::FRONT, png), (4, png), (0, png), (Cover::FRONT, "image/jpeg")]);
        let others: Vec<_> = about.attachments.iter().map(|file| (&file.name[..], &file.data[..])).collect();
        assert_eq!(others, [("font.ttf", &b"font"[..]), ("cover.txt", b"cover")]);
    }

    /// Elements that are cut off, or longer than what they are in, end the list.
    #[test]
    fn damaged_elements_are_left_out() {
        let tags = master(&[tag(&[], &[simple("ONE", "1", &[]), simple("TWO", "2", &[])])]);
        for length in 0..tags.len() {
            let about = read(&[(id::TAGS, tags[..length].to_vec())]);
            assert!(about.tags.is_empty(), "{length}");
        }
        let atoms = master(&[(id::EDITION_ENTRY, master(&[atom(1, None, &[]), atom(2, None, &[])]))]);
        let file = master(&[(id::ATTACHED_FILE, master(&[string(id::FILE_NAME, "cover.png")]))]);
        for (eid, whole) in [(id::TAGS, tags), (id::CHAPTERS, atoms), (id::ATTACHMENTS, file)] {
            for at in 0..whole.len() {
                for byte in [0, 1, 0x7f, 0xff] {
                    let mut broken = whole.clone();
                    broken[at] = byte;
                    read(&[(eid, broken)]);
                }
            }
        }
        let mut out = Vec::new();
        write_string(&mut out, id::TITLE, "x");
        assert!(read(&[(INFO, out[..2].to_vec())]).tags.is_empty());
    }
}
