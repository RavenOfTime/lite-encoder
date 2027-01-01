//! What an MP4 file says about its tracks besides the samples, and the track with
//! the names of the chapters (ISO 14496-12 and Apple's QuickTime File Format).

use crate::media::tags::{date, ilst, language};
use crate::media::{Chapter, Display, Metadata, TrackInfo, TrackKind};

use super::boxes::{self, bx, Edit, TrakHeader};
use super::{chunk_offset_box, stsc_body, stsz_body, stts_body, Sample};

/// Ticks a second in the chapter track.
pub(super) const CHAPTER_TIMESCALE: u32 = 1000;

/// What a `trak` says about its track.
#[derive(Clone)]
pub(super) struct Naming {
    info: TrackInfo,
    /// Played when nobody chooses.
    pub(super) is_enabled: bool,
    /// The number of the track with the chapters.
    pub(super) chapters: Option<u32>,
    /// The number of the track with the timecode.
    pub(super) timecode: Option<u32>,
}

impl Naming {
    /// One for each track, in the order of the file. `are_sound` says which of
    /// them are.
    pub(super) fn of_all(
        about: &Metadata,
        are_sound: impl Iterator<Item = bool> + Clone,
        chapters: Option<u32>,
    ) -> Vec<Naming> {
        let info = |n: usize| about.tracks.get(n).cloned().unwrap_or_default();
        let is_default = |n: usize| about.tracks.is_empty() || info(n).is_default;
        let mut all: Vec<Naming> = Vec::new();
        for (n, is_sound) in are_sound.clone().enumerate() {
            let mut same = are_sound.clone().enumerate().filter(|(_, other)| *other == is_sound);
            // Something has to play. If nobody says what, it is the first.
            let is_first = same.clone().next().is_some_and(|(first, _)| first == n);
            let is_enabled = is_default(n) || is_first && !same.any(|(n, _)| is_default(n));
            all.push(Naming { info: info(n), is_enabled, chapters, timecode: None });
        }
        all
    }

    /// Of a track with subtitles. Nobody has to see them if nobody says so.
    pub(super) fn of_text(info: TrackInfo) -> Naming {
        Naming { is_enabled: info.is_default, info, chapters: None, timecode: None }
    }

    pub(super) fn language(&self) -> u16 {
        language::pack(self.info.language.as_deref())
    }

    /// The box `tref`, or nothing.
    pub(super) fn references(&self) -> Vec<u8> {
        let mut body = Vec::new();
        for (kind, track) in [(b"chap", self.chapters), (b"tmcd", self.timecode)] {
            body.extend(track.map(|track| bx(kind, &track.to_be_bytes())).unwrap_or_default());
        }
        if body.is_empty() { body } else { bx(b"tref", &body) }
    }

    /// The box `elng`, for a language that `mdhd` has no room for, or nothing.
    pub(super) fn long_language(&self) -> Vec<u8> {
        let Some(tag) = self.info.language.as_deref().and_then(language::tag) else {
            return Vec::new();
        };
        bx(b"elng", &[&[0; 4], tag.as_bytes(), &[0]].concat())
    }

    /// The box `udta`, or nothing.
    pub(super) fn user_data(&self) -> Vec<u8> {
        let mut body = Vec::new();
        if let Some(title) = &self.info.title {
            body.extend(bx(b"name", title.as_bytes()));
        }
        let roles = [(self.info.is_commentary, "commentary"), (self.info.is_forced, "forced-subtitle")];
        for (_, role) in roles.iter().filter(|(is_set, _)| *is_set) {
            let words = format!("\0\0\0\0urn:mpeg:dash:role:2011\0{role}\0");
            body.extend(bx(b"kind", words.as_bytes()));
        }
        if body.is_empty() { body } else { bx(b"udta", &body) }
    }
}

/// Seconds since 1904 when the file was made, or 0 if that isn't known.
pub(super) fn creation_time(about: &Metadata) -> u64 {
    let seconds = about.tags.get("creation_time").and_then(date::read);
    seconds.and_then(|seconds| u64::try_from(seconds + ilst::EPOCH).ok()).unwrap_or(0)
}

/// A sample of the chapter track: the length of the name, the name, and that it is
/// UTF-8.
pub(super) fn chapter_sample(chapter: &Chapter) -> Vec<u8> {
    let name = ilst::shortened(&chapter.title, usize::from(u16::MAX)).as_bytes();
    let encoding = bx(b"encd", &0x100u32.to_be_bytes());
    [&(name.len() as u16).to_be_bytes(), name, &encoding].concat()
}

/// The `trak` box of the chapter track with number `id`. `samples` are the names,
/// each with its start, and `end` is where the last one stops, both in ticks of the
/// track. The film lasts `duration` milliseconds.
pub(super) fn chapter_trak(id: u32, samples: &[Sample], end: u64, duration: u64) -> Vec<u8> {
    let starts = samples.iter().map(|sample| sample.pts_ticks);
    let first = starts.clone().next().unwrap_or(0);
    let ends = starts.clone().skip(1).chain([end]);
    let lasts = |(start, end): (u64, u64)| u32::try_from(end.saturating_sub(start)).unwrap_or(u32::MAX);
    let deltas: Vec<u32> = starts.zip(ends).map(lasts).collect();
    let media_duration = deltas.iter().map(|&delta| u64::from(delta)).sum();

    // Nothing plays after the end of the film. A tick of this track is one of the
    // movie as well.
    let played = duration.saturating_sub(first).min(media_duration);
    let mut edits = vec![Edit { duration: played, media_time: 0 }];
    if first > 0 {
        edits.insert(0, Edit { duration: first, media_time: -1 });
    }
    let header = TrakHeader { id, movie_duration: first + played, media_duration, edits };

    let mut entry = vec![0; 6]; // reserved
    entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    entry.extend_from_slice(&1u32.to_be_bytes()); // display flags: don't scale the text
    // Justification, background, box, font, colour, and the empty name of a font.
    entry.extend_from_slice(&[0; 4 + 6 + 8 + 8 + 2 + 2 + 1 + 2 + 6 + 1]);
    let entry = bx(b"text", &entry);
    let mut tables = bx(b"stts", &stts_body(&deltas));
    tables.extend(bx(b"stsc", &stsc_body(samples.len())));
    tables.extend(bx(b"stsz", &stsz_body(samples)));
    tables.extend(chunk_offset_box(samples));

    // Generic media: how to draw it (copy, in no colour), and a matrix for text.
    let gmin = [&[0; 4][..], &[0, 0x40], &[0x80, 0, 0x80, 0, 0x80, 0], &[0; 4]].concat();
    let gmhd = [bx(b"gmin", &gmin), bx(b"text", &boxes::unity_matrix())].concat();

    // It is there for its names, and not to be shown.
    let naming = Naming::of_text(TrackInfo::default());
    let kind = TrackKind::Video { width: 0, height: 0, display: Display::default() };
    let media = boxes::Media {
        kind: &kind,
        handler: b"text",
        header: bx(b"gmhd", &gmhd),
        timescale: CHAPTER_TIMESCALE,
        group: 0,
    };
    boxes::any_trak_box(&media, &header, &naming, &entry, &tables)
}
