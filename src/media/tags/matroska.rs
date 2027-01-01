//! How Matroska names things (RFC 9559, and <https://www.matroska.org/technical/tagging.html>),
//! and the elements with tags, chapters and covers.
//!
//! WebM has no attachments, and so no covers.

use std::time::Duration;

use super::{date, joined, language, theirs, Chapter, Cover, Metadata, Tags, TrackInfo};
use crate::mux::ebml::{self, write_bytes, write_master, write_string, write_uint};

/// Element IDs.
pub(crate) mod id {
    pub const TITLE: u32 = 0x7BA9;
    pub const DATE_UTC: u32 = 0x4461;

    pub const FLAG_DEFAULT: u32 = 0x88;
    pub const FLAG_FORCED: u32 = 0x55AA;
    pub const FLAG_COMMENTARY: u32 = 0x55AF;
    pub const NAME: u32 = 0x536E;
    pub const LANGUAGE: u32 = 0x0022_B59C;
    pub const LANGUAGE_BCP47: u32 = 0x0022_B59D;

    pub const CHAPTERS: u32 = 0x1043_A770;
    pub const EDITION_ENTRY: u32 = 0x45B9;
    pub const EDITION_UID: u32 = 0x45BC;
    pub const EDITION_FLAG_DEFAULT: u32 = 0x45DB;
    pub const CHAPTER_ATOM: u32 = 0xB6;
    pub const CHAPTER_UID: u32 = 0x73C4;
    pub const CHAPTER_TIME_START: u32 = 0x91;
    pub const CHAPTER_TIME_END: u32 = 0x92;
    pub const CHAPTER_FLAG_HIDDEN: u32 = 0x98;
    pub const CHAPTER_DISPLAY: u32 = 0x80;
    pub const CHAP_STRING: u32 = 0x85;
    pub const CHAP_LANGUAGE: u32 = 0x437C;

    pub const ATTACHMENTS: u32 = 0x1941_A469;
    pub const ATTACHED_FILE: u32 = 0x61A7;
    pub const FILE_DESCRIPTION: u32 = 0x467E;
    pub const FILE_NAME: u32 = 0x466E;
    pub const FILE_MEDIA_TYPE: u32 = 0x4660;
    pub const FILE_DATA: u32 = 0x465C;
    pub const FILE_UID: u32 = 0x46AE;

    pub const TAGS: u32 = 0x1254_C367;
    pub const TAG: u32 = 0x7373;
    pub const TARGETS: u32 = 0x63C0;
    pub const TARGET_TYPE_VALUE: u32 = 0x68CA;
    pub const TARGET_TYPE: u32 = 0x63CA;
    pub const TAG_TRACK_UID: u32 = 0x63C5;
    pub const TAG_EDITION_UID: u32 = 0x63C9;
    pub const TAG_CHAPTER_UID: u32 = 0x63C4;
    pub const TAG_ATTACHMENT_UID: u32 = 0x63C6;
    pub const SIMPLE_TAG: u32 = 0x67C8;
    pub const TAG_NAME: u32 = 0x45A3;
    pub const TAG_LANGUAGE: u32 = 0x447A;
    pub const TAG_STRING: u32 = 0x4487;
}

/// Theirs and ours, where they are not the same in capital letters.
pub(crate) const NAMES: [(&str, &str); 2] = [("LEAD_PERFORMER", "performer"), ("PART_NUMBER", "track")];

/// What a tag can be about besides the file as a whole, which is 50. As ffmpeg
/// does, the name of such a one has this in front: `TRACK/TITLE`.
pub(crate) const LEVELS: [(u64, &str); 6] = [
    (10, "SUBTRACK"),
    (20, "MOVEMENT"),
    (30, "TRACK"),
    (40, "PART"),
    (60, "SEASON"),
    (70, "COLLECTION"),
];

/// Pictures that aren't the front cover, by their kind, and what the files of them
/// are called.
pub(crate) const PICTURES: [(u8, &str); 3] = [(Cover::FRONT, "cover"), (4, "back"), (6, "media")];

/// Seconds from 1970 to 2001, where Matroska's dates start.
pub(crate) const EPOCH: i64 = 978_307_200;

/// What the `Info` element says.
pub(crate) fn write_info(out: &mut Vec<u8>, tags: &Tags) {
    let title: Vec<&str> = tags.values("title").collect();
    if !title.is_empty() {
        write_string(out, id::TITLE, &joined(&title));
    }
    if let Some(seconds) = tags.get("creation_time").and_then(date::read) {
        let time = (seconds - EPOCH).saturating_mul(1_000_000_000);
        write_bytes(out, id::DATE_UTC, &time.to_be_bytes());
    }
}

/// The part of a `TrackEntry` that is about its name, its language and its use.
pub(crate) fn write_track(out: &mut Vec<u8>, info: Option<&TrackInfo>) {
    let language = info.and_then(|info| info.language.as_deref());
    // Without this element, a track is English.
    let code = language.and_then(language::code).unwrap_or(*b"und");
    write_bytes(out, id::LANGUAGE, &code);
    if let Some(tag) = language.and_then(language::tag) {
        write_string(out, id::LANGUAGE_BCP47, tag);
    }
    let Some(info) = info else { return };
    if let Some(title) = &info.title {
        write_string(out, id::NAME, title);
    }
    // Without this one, it is to be played.
    write_uint(out, id::FLAG_DEFAULT, u64::from(info.is_default));
    for (flag, is_set) in
        [(id::FLAG_FORCED, info.is_forced), (id::FLAG_COMMENTARY, info.is_commentary)]
    {
        if is_set {
            write_uint(out, flag, 1);
        }
    }
}

/// The elements that stand on their own. `uids` are those of the tracks.
pub(crate) fn write(
    out: &mut Vec<u8>,
    about: &Metadata,
    uids: impl Iterator<Item = u64>,
    is_webm: bool,
) {
    if !about.chapters.is_empty() {
        write_chapters(out, &about.chapters);
    }
    if !(about.covers.is_empty() && about.attachments.is_empty() || is_webm) {
        write_attachments(out, about);
    }
    let mut tags = Vec::new();
    // Those about the file first.
    let levels = std::iter::once((50, "")).chain(LEVELS);
    for (value, prefix) in levels {
        write_tag(&mut tags, value, prefix, &about.tags);
    }
    for (uid, info) in uids.zip(&about.tracks) {
        if let Some(timecode) = info.timecode {
            let mut targets = Vec::new();
            write_uint(&mut targets, id::TAG_TRACK_UID, uid);
            let mut tag = Vec::new();
            write_master(&mut tag, id::TARGETS, &targets);
            write_simple(&mut tag, "TIMECODE", &timecode.to_string());
            write_master(&mut tags, id::TAG, &tag);
        }
    }
    if !tags.is_empty() {
        write_master(out, id::TAGS, &tags);
    }
}

/// The level that a name is for, and the name without it.
fn level(name: &str) -> (&str, &str) {
    let split = name.split_once('/');
    let known = |prefix: &str| LEVELS.iter().any(|(_, level)| *level == prefix);
    split.filter(|(prefix, _)| known(prefix)).unwrap_or(("", name))
}

/// The tags of one level.
fn write_tag(out: &mut Vec<u8>, value: u64, prefix: &str, tags: &Tags) {
    let mut body = Vec::new();
    for (name, text) in tags.iter() {
        let (level, name) = level(name);
        let is_elsewhere = ["title", "creation_time"].iter().any(|n| n.eq_ignore_ascii_case(name));
        if level != prefix || level.is_empty() && is_elsewhere {
            continue;
        }
        let name = match theirs(&NAMES, name) {
            Some(theirs) => theirs.to_string(),
            // Small letters are only for tags that nobody else knows.
            None => name.to_uppercase().replace(' ', "_"),
        };
        write_simple(&mut body, &name, text);
    }
    if body.is_empty() {
        return;
    }
    let mut targets = Vec::new();
    if !prefix.is_empty() {
        write_uint(&mut targets, id::TARGET_TYPE_VALUE, value);
        write_string(&mut targets, id::TARGET_TYPE, prefix);
    }
    let mut tag = Vec::new();
    write_master(&mut tag, id::TARGETS, &targets);
    tag.extend_from_slice(&body);
    write_master(out, id::TAG, &tag);
}

fn write_simple(out: &mut Vec<u8>, name: &str, text: &str) {
    let mut simple = Vec::new();
    write_string(&mut simple, id::TAG_NAME, name);
    write_string(&mut simple, id::TAG_STRING, text);
    write_master(out, id::SIMPLE_TAG, &simple);
}

fn write_chapters(out: &mut Vec<u8>, chapters: &[Chapter]) {
    let mut edition = Vec::new();
    write_uint(&mut edition, id::EDITION_UID, 1);
    write_uint(&mut edition, id::EDITION_FLAG_DEFAULT, 1);
    for (chapter, number) in chapters.iter().zip(1..) {
        let nanoseconds = |time: Duration| u64::try_from(time.as_nanos()).unwrap_or(u64::MAX);
        let mut atom = Vec::new();
        write_uint(&mut atom, id::CHAPTER_UID, number);
        write_uint(&mut atom, id::CHAPTER_TIME_START, nanoseconds(chapter.start));
        if chapter.end != Duration::MAX {
            write_uint(&mut atom, id::CHAPTER_TIME_END, nanoseconds(chapter.end));
        }
        if !chapter.title.is_empty() {
            let mut display = Vec::new();
            write_string(&mut display, id::CHAP_STRING, &chapter.title);
            write_string(&mut display, id::CHAP_LANGUAGE, "und");
            write_master(&mut atom, id::CHAPTER_DISPLAY, &display);
        }
        write_master(&mut edition, id::CHAPTER_ATOM, &atom);
    }
    let mut all = Vec::new();
    write_master(&mut all, id::EDITION_ENTRY, &edition);
    write_master(out, id::CHAPTERS, &all);
}

fn write_attachments(out: &mut Vec<u8>, about: &Metadata) {
    let mut all = Vec::new();
    let mut number = 0;
    let mut attach = |description: &str, name: &str, mime: &str, content: &[u8]| {
        number += 1;
        let mut file = Vec::new();
        if !description.is_empty() {
            write_string(&mut file, id::FILE_DESCRIPTION, description);
        }
        write_string(&mut file, id::FILE_NAME, name);
        write_string(&mut file, id::FILE_MEDIA_TYPE, mime);
        write_uint(&mut file, id::FILE_UID, number);
        // The file itself is copied once, not once for each element around it.
        let mut data = Vec::new();
        ebml::write_id(&mut data, id::FILE_DATA);
        ebml::write_size(&mut data, content.len() as u64);
        ebml::write_id(&mut all, id::ATTACHED_FILE);
        ebml::write_size(&mut all, (file.len() + data.len() + content.len()) as u64);
        for part in [&file[..], &data, content] {
            all.extend_from_slice(part);
        }
    };
    for cover in &about.covers {
        let name = PICTURES.iter().find(|(kind, _)| *kind == cover.kind);
        let name = name.map_or("picture", |(_, name)| name);
        attach(&cover.description, &format!("{name}.{}", cover.extension()), &cover.mime, &cover.data);
    }
    for file in &about.attachments {
        attach(&file.description, &file.name, &file.mime, &file.data);
    }
    write_master(out, id::ATTACHMENTS, &all);
}
