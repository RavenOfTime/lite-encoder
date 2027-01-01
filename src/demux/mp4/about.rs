//! What an MP4 file says about itself: the boxes `udta` and `meta` in `moov`,
//! what each `trak` says about its track, and the tracks with the names of the
//! chapters and with timecodes (ISO 14496-12 and Apple's QuickTime File Format).

use std::time::Duration;

use bytes::Bytes;

use super::{
    all_boxes, duration_from_ticks, find_box, find_stbl, read_box, read_edit_list,
    read_chunks, read_sample_offsets, read_stsz, read_stts, ticks_to_ns, u16_at, u32_after_times, u32_at, u64_at,
};
use crate::demux::Source;
use crate::media::tags::{chapter_text, date, guess_text, ilst, language, MOST_CHAPTERS};
use crate::media::{Chapter, Metadata, Timecode, TrackInfo};
use crate::Error;

/// Where a box starts and ends.
type Place = (usize, usize);

/// Whose words the `kind` box of a track has.
const ROLES: &str = "urn:mpeg:dash:role:2011";

/// From the whole `moov` box. `ids` are those of the tracks, in the order they are
/// wanted in.
pub(super) fn read(
    source: &Source,
    moov: &Bytes,
    ids: impl Iterator<Item = u32>,
) -> Result<Metadata, Error> {
    let mut about = Metadata::default();
    let Ok((_, start, end)) = read_box(moov, 0, moov.len()) else {
        return Ok(about);
    };
    let mvhd = find_box(moov, start, end, b"mvhd").map(|(_, body, _)| body);
    let movie_end = mvhd.and_then(|body| duration(moov, body));
    for (_, body, end) in all_boxes(moov, start, end, b"udta") {
        let more = ilst::read(&moov.slice(body..end), movie_end);
        about.tags.fill_from(&more.tags);
        about.covers.extend(more.covers);
        if about.chapters.is_empty() {
            about.chapters = more.chapters;
        }
    }
    for (_, body, end) in all_boxes(moov, start, end, b"meta") {
        ilst::read_meta(&moov.slice(body..end), &mut about);
    }
    if let Some(time) = mvhd.and_then(|body| creation_time(moov, body)) {
        about.tags.set("creation_time", &time);
    }

    let timescale = mvhd.and_then(|body| u32_after_times(moov, body).ok()).map(u64::from);
    let traks: Vec<(u32, Place)> = traks(moov, (start, end)).collect();
    let trak = |id: u32| traks.iter().find(|(other, _)| *other == id).map(|(_, trak)| *trak);
    for place in ids.map(trak) {
        let mut info = place.map(|place| read_track(moov, place)).unwrap_or_default();
        let named = place.map(|place| named_tracks(moov, place, b"tmcd")).unwrap_or_default();
        if let Some(place) = named.first().and_then(|&id| trak(id)) {
            info.timecode = match read_timecode(source, moov, place, timescale) {
                Err(Error::Io(error)) => return Err(error.into()),
                timecode => timecode.ok().flatten(),
            };
        }
        about.tracks.push(info);
    }
    // The track has whole names, and says where the last chapter ends.
    for id in chapter_tracks(moov, (start, end)) {
        let Some(trak) = trak(id) else {
            continue;
        };
        match read_chapters(source, moov, trak, timescale) {
            Ok(chapters) if !chapters.is_empty() => {
                about.chapters = chapters;
                break;
            }
            Err(Error::Io(error)) => return Err(error.into()),
            _ => {}
        }
    }
    Ok(about)
}

/// The tracks in `moov` with their numbers.
fn traks(data: &[u8], moov: Place) -> impl Iterator<Item = (u32, Place)> + use<'_> {
    let traks = all_boxes(data, moov.0, moov.1, b"trak").into_iter();
    traks.filter_map(|(_, body, end)| {
        let (_, tkhd, _) = find_box(data, body, end, b"tkhd")?;
        Some((u32_after_times(data, tkhd).ok()?, (body, end)))
    })
}

/// The numbers of the tracks whose texts are the names of chapters.
pub(super) fn chapter_tracks(data: &[u8], moov: Place) -> Vec<u32> {
    let named = traks(data, moov).flat_map(|(_, trak)| named_tracks(data, trak, b"chap"));
    let named: Vec<u32> = named.collect();
    let is_text = |place: Place| {
        let handler = find_box(data, place.0, place.1, b"mdia")
            .and_then(|(_, body, end)| find_box(data, body, end, b"hdlr"))
            .and_then(|(_, body, _)| data.get(body + 8..body + 12));
        matches!(handler, Some(b"text" | b"sbtl" | b"subt"))
    };
    let texts = traks(data, moov).filter(|(id, place)| named.contains(id) && is_text(*place));
    texts.map(|(id, _)| id).collect()
}

/// The numbers of the tracks that a `trak` box needs for this.
fn named_tracks(data: &[u8], (start, end): Place, use_: &[u8; 4]) -> Vec<u32> {
    let Some((_, start, end)) = find_box(data, start, end, b"tref") else {
        return Vec::new();
    };
    let named = all_boxes(data, start, end, use_).into_iter();
    let ids = named.flat_map(|(_, body, end)| data[body..end].as_chunks().0);
    ids.map(|&id| u32::from_be_bytes(id)).collect()
}

/// What a `trak` box says about its track besides the samples.
pub(super) fn read_track(data: &Bytes, (start, end): Place) -> TrackInfo {
    let mut info = TrackInfo::default();
    if let Some((_, tkhd, _)) = find_box(data, start, end, b"tkhd") {
        // Whether the track is enabled is the last bit in front of the times.
        info.is_default = data.get(tkhd + 3).is_some_and(|flags| flags & 1 != 0);
    }
    if let Some((_, start, end)) = find_box(data, start, end, b"mdia") {
        let code = find_box(data, start, end, b"mdhd").and_then(|(_, mdhd, _)| {
            let is_long = data.get(mdhd) == Some(&1);
            u16_at(data, mdhd + if is_long { 32 } else { 20 }).ok()
        });
        info.language = code.and_then(language::unpack);
        // Says more than three letters can.
        if let Some((_, elng, end)) = find_box(data, start, end, b"elng") {
            let tag = data.get(elng + 4..end).map(guess_text);
            info.language = tag.and_then(|tag| language::read(&tag)).or(info.language);
        }
    }
    let Some((_, start, end)) = find_box(data, start, end, b"udta") else {
        return info;
    };
    let name = find_box(data, start, end, b"name").map(|(_, name, end)| guess_text(&data[name..end]));
    info.title = name.filter(|name| !name.is_empty());
    if info.title.is_none() {
        let more = ilst::read(&data.slice(start..end), None);
        info.title = more.tags.get("title").map(str::to_string);
    }
    for (_, kind, end) in all_boxes(data, start, end, b"kind") {
        let mut words = data.get(kind + 4..end).unwrap_or_default().split(|&byte| byte == 0);
        if words.next() != Some(ROLES.as_bytes()) {
            continue;
        }
        match words.next() {
            Some(b"commentary") => info.is_commentary = true,
            Some(b"forced-subtitle" | b"forced_subtitle") => info.is_forced = true,
            _ => {}
        }
    }
    info
}

/// One chapter for each sample of a text track.
fn read_chapters(
    source: &Source,
    data: &[u8],
    (start, end): Place,
    movie_timescale: Option<u64>,
) -> Result<Vec<Chapter>, Error> {
    let missing = || Error::Demux("the chapter track is not complete".into());
    let (_, mdia, mdia_end) = find_box(data, start, end, b"mdia").ok_or_else(missing)?;
    let (_, mdhd, _) = find_box(data, mdia, mdia_end, b"mdhd").ok_or_else(missing)?;
    let timescale = Some(u64::from(u32_after_times(data, mdhd)?));
    let timescale = timescale.filter(|&scale| scale > 0).ok_or_else(missing)?;
    let edits = read_edit_list(data, start, end, movie_timescale, timescale)?;
    let (stbl, stbl_end) = find_stbl(data, mdia, mdia_end)?;
    let sizes = read_stsz(data, stbl, stbl_end, source.len())?;
    let total: u64 = sizes.iter().map(|&size| u64::from(size)).sum();
    if total > source.len() {
        // Many samples out of the same bytes.
        return Err(missing());
    }
    let deltas = read_stts(data, stbl, stbl_end, sizes.len())?;
    let offsets = read_sample_offsets(data, stbl, stbl_end, &sizes)?;

    let time = |ticks: u64| {
        let played = i128::from(ticks) - i128::from(edits.media_time);
        let time = ticks_to_ns(played.max(0), timescale)?;
        let time = Duration::from_nanos(u64::try_from(time).map_err(|_| missing())?);
        Ok::<_, Error>(time.saturating_add(edits.delay))
    };
    let mut chapters = Vec::new();
    let mut ticks = 0u64;
    for ((offset, size), delta) in offsets.into_iter().zip(sizes).zip(deltas).take(MOST_CHAPTERS) {
        let start = time(ticks)?;
        ticks = ticks.checked_add(delta).ok_or_else(missing)?;
        let offset = offset as u64;
        let sample = match offset.checked_add(size.into()) {
            Some(end) if end <= source.len() => source.read(offset..end)?,
            _ => break,
        };
        chapters.push(Chapter { start, end: time(ticks)?, title: chapter_text(&sample) });
    }
    Ok(chapters)
}

/// What the first sample of a timecode track counts, where the track starts. `None`
/// if that is not a time.
fn read_timecode(
    source: &Source,
    data: &[u8],
    (start, end): Place,
    movie_timescale: Option<u64>,
) -> Result<Option<Timecode>, Error> {
    let missing = || Error::Demux("the timecode track is not complete".into());
    let (_, mdia, mdia_end) = find_box(data, start, end, b"mdia").ok_or_else(missing)?;
    let (_, mdhd, _) = find_box(data, mdia, mdia_end, b"mdhd").ok_or_else(missing)?;
    let timescale = u64::from(u32_after_times(data, mdhd)?);
    let (stbl, stbl_end) = find_stbl(data, mdia, mdia_end)?;
    let (_, stsd, stsd_end) = find_box(data, stbl, stbl_end, b"stsd").ok_or_else(missing)?;
    // Behind how many entries there are, and the start that all entries have.
    let Some((_, entry, entry_end)) = find_box(data, stsd + 8, stsd_end, b"tmcd") else {
        return Ok(None);
    };
    let entry = data[entry..entry_end].get(12..25).ok_or_else(missing)?;
    let numbers = entry.as_chunks().0;
    let [flags, scale, ticks] = [0, 1, 2].map(|n| u32::from_be_bytes(numbers[n]));
    // Reels that only count from 0 on have no time.
    let (is_counter, drops) = (flags & 8 != 0, flags & 1 != 0);
    let first_chunk = read_chunks(data, stbl, stbl_end)?.into_iter().next();
    let place = first_chunk.ok_or_else(missing)?.0 as u64;
    if is_counter || scale == 0 || ticks == 0 || place.saturating_add(4) > source.len() {
        return Ok(None);
    }
    let sample = source.read(place..place + 4)?;
    let first = sample.first_chunk().map(|&count| u32::from_be_bytes(count)).ok_or_else(missing)?;
    // What an editor cut off at the start still counts.
    let edits = read_edit_list(data, start, end, movie_timescale, timescale);
    let cut = edits.map_or(0, |edits| edits.media_time);
    let cut = u64::try_from(cut).unwrap_or(0) / u64::from(ticks);
    let count = first.saturating_add(u32::try_from(cut).unwrap_or(u32::MAX));
    Ok(Timecode::from_count(count, entry[12], drops))
}

/// When the file was made, if `mvhd` says so.
fn creation_time(data: &[u8], mvhd: usize) -> Option<String> {
    let seconds = if data.get(mvhd) == Some(&1) {
        u64_at(data, mvhd + 4).ok()?
    } else {
        u32_at(data, mvhd + 4).ok()?.into()
    };
    let seconds = i64::try_from(seconds).ok().filter(|&seconds| seconds > 0)?;
    // No such file is older than 1970, so an earlier date counts from there.
    let after_1970 = seconds - ilst::EPOCH;
    date::write(if after_1970 >= 0 { after_1970 } else { seconds })
}

/// The duration in an `mvhd` or `mdhd` box. `None` if it is 0, as in a file whose
/// samples are all in fragments.
fn duration(data: &[u8], body: usize) -> Option<Duration> {
    let ticks_per_second = u32_after_times(data, body).ok().filter(|&rate| rate > 0)?;
    let ticks = if data.get(body) == Some(&1) {
        u64_at(data, body + 24).ok()?
    } else {
        u32_at(data, body + 16).ok()?.into()
    };
    duration_from_ticks(ticks, ticks_per_second.into()).ok().filter(|time| !time.is_zero())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(kind: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
        let body = parts.concat();
        [&(body.len() as u32 + 8).to_be_bytes()[..], kind, &body].concat()
    }

    fn header(kind: &[u8; 4], time: u32, number: u32, more: &[u8]) -> Vec<u8> {
        let numbers = [0, time, 0, number];
        bx(kind, &[&numbers.map(u32::to_be_bytes).concat(), more])
    }

    fn trak(id: u32, mdia: &[&[u8]], more: &[&[u8]]) -> Vec<u8> {
        bx(b"trak", &[&header(b"tkhd", 0, id, &[]), &bx(b"mdia", mdia), &more.concat()])
    }

    fn mdhd(language: u16) -> Vec<u8> {
        let language = language.to_be_bytes();
        header(b"mdhd", 0, 1000, &[&[0; 4][..], &language, &[0; 2]].concat())
    }

    fn read_moov(parts: &[&[u8]], ids: &[u32], file: &[u8]) -> Metadata {
        let source = Bytes::copy_from_slice(file).into();
        read(&source, &bx(b"moov", parts).into(), ids.iter().copied()).unwrap()
    }

    #[test]
    fn languages_and_names_are_read_however_they_are_written() {
        let german = language::pack(Some("ger"));
        let utf16 = [&b"\xfe\xff"[..], &"Größe\0".encode_utf16().flat_map(u16::to_be_bytes).collect::<Vec<_>>()];
        let kind = |words: &str| bx(b"kind", &[&[0; 4], words.as_bytes()]);
        // The code, the boxes `elng` and in `udta`, and what comes of them.
        type Case<'a> = (u16, Vec<u8>, Vec<u8>, Option<&'a str>, Option<&'a str>);
        let cases: [Case; 8] = [
            (german, vec![], vec![], Some("ger"), None),
            (german, bx(b"elng", &[&[0; 4], b"de-CH\0"]), vec![], Some("de-CH"), None),
            // One that makes no sense doesn't hide the other.
            (german, bx(b"elng", &[&[0; 4], b"\xff\xfe-\0"]), vec![], Some("ger"), None),
            (german, bx(b"elng", &[&[0; 2]]), bx(b"name", &[]), Some("ger"), None),
            // Numbers from old Macintosh computers: 1 is French.
            (1, vec![], bx(b"name", &[b"Bild"]), Some("fre"), Some("Bild")),
            (0x3ff, vec![], bx(b"name", &[&utf16.concat()]), None, Some("Größe")),
            (language::pack(None), vec![], bx(b"name", &[b"Gr\xf6\xdfe"]), None, Some("Größe")),
            // QuickTime files have the length and the language in front.
            (0x7fff, vec![], bx(b"\xa9nam", &[&[0, 2, 0, 0], b"Ja"]), None, Some("Ja")),
        ];
        for (n, (code, elng, udta, language, title)) in cases.into_iter().enumerate() {
            let udta = bx(b"udta", &[&udta, &kind("urn:mpeg:dash:role:2011\0commentary\0")]);
            let about = read_moov(&[&trak(7, &[&mdhd(code), &elng], &[&udta])], &[7, 8], &[]);
            assert_eq!(about.tracks.len(), 2, "{n}");
            assert_eq!(about.tracks[1], TrackInfo::default(), "{n}");
            let info = &about.tracks[0];
            assert_eq!((info.language.as_deref(), info.title.as_deref()), (language, title), "{n}");
            assert!(info.is_commentary && !info.is_forced && !info.is_default, "{n}");
        }
        for words in ["", "urn:mpeg:dash:role:2011", "urn:mpeg:dash:role:2011\0main\0", "other\0commentary\0"] {
            let udta = bx(b"udta", &[&kind(words), &bx(b"kind", &[&[0; 3]])]);
            let about = read_moov(&[&trak(7, &[&mdhd(german)], &[&udta])], &[7], &[]);
            assert!(!about.tracks[0].is_commentary, "{words}");
        }
    }

    #[test]
    fn dates_count_from_1904() {
        let date = |time: u32| {
            let about = read_moov(&[&header(b"mvhd", time, 1000, &[0; 8])], &[], &[]);
            about.tags.get("creation_time").map(str::to_string)
        };
        assert_eq!(date(0), None);
        assert_eq!(date(3_660_779_045).unwrap(), "2020-01-02T03:04:05.000000Z");
        // Some programs count from 1970.
        assert_eq!(date(1_577_934_245).unwrap(), "2020-01-02T03:04:05.000000Z");
        // With 64 bits a year may have more than four digits.
        let long = [&[1, 0, 0, 0][..], &[0xff; 8], &[0; 20]].concat();
        assert_eq!(read_moov(&[&bx(b"mvhd", &[&long])], &[], &[]).tags.len(), 0);
    }

    /// A chapter track with the texts at the end of `file`, made of `sizes`.
    fn chapters(file: &[u8], sizes: &[u32], offset: u32, delta: u32) -> Vec<Chapter> {
        let words = |numbers: &[u32]| -> Vec<u8> {
            numbers.iter().flat_map(|number| number.to_be_bytes()).collect()
        };
        let count = sizes.len() as u32;
        let stbl = bx(b"stbl", &[
            &bx(b"stts", &[&words(&[0, 1, count, delta])]),
            &bx(b"stsc", &[&words(&[0, 1, 1, count, 1])]),
            &bx(b"stsz", &[&words(&[0, 0, count]), &words(sizes)]),
            &bx(b"stco", &[&words(&[0, 1, offset])]),
        ]);
        let hdlr = bx(b"hdlr", &[&[0; 8], b"text", &[0; 13]]);
        let list = bx(b"chpl", &[&[1, 0, 0, 0, 0, 0, 0, 0, 1], &[0; 8], &[3], b"Old"]);
        let parts = [
            header(b"mvhd", 0, 1000, &5000u32.to_be_bytes()),
            trak(1, &[&mdhd(0x7fff)], &[&bx(b"tref", &[&bx(b"chap", &[&words(&[9, 2])])])]),
            trak(2, &[&mdhd(0x7fff), &hdlr, &bx(b"minf", &[&stbl])], &[]),
            bx(b"udta", &[&list]),
        ];
        read_moov(&parts.each_ref().map(|part| &part[..]), &[1], file).chapters
    }

    #[test]
    fn a_chapter_track_wins_over_the_list_if_it_can_be_read() {
        let file = b"....\0\x03One\0\x04\xfe\xff\0Z";
        let one = |start, end, title: &str| Chapter {
            start: Duration::from_millis(start),
            end: Duration::from_millis(end),
            title: title.into(),
        };
        assert_eq!(chapters(file, &[5, 6], 4, 500), [one(0, 500, "One"), one(500, 1000, "Z")]);
        let list = [one(0, 5000, "Old")];
        // The texts are behind the end of the file, or would be all of it many times.
        assert_eq!(chapters(file, &[5, 6], 400, 500), list);
        assert_eq!(chapters(file, &[15; 100], 0, 500), list);
        assert_eq!(chapters(file, &[], 4, 500), list);
        // The last one is cut off.
        assert_eq!(chapters(&file[..12], &[5, 6], 4, 500), [one(0, 500, "One")]);
        // A length that is too large ends with the sample.
        assert_eq!(chapters(b"\0\xffAbc", &[5], 0, 500), [one(0, 500, "Abc")]);
    }
}
