//! Reading HTTP Live Streaming (RFC 8216) from a disk: a playlist (`.m3u8`)
//! and the segments it lists, of MPEG transport stream or fragmented MP4.
//!
//! Of a master playlist, [`HlsDemuxer`] reads the rendition with the highest
//! bandwidth. Nothing is ever loaded from the network. The playlist is read
//! once: of one that is still being written, what it lists at that moment.
//!
//! Segments up to a discontinuity are read at once, and those behind it when
//! they are needed. There the times go on from where the playlist says that
//! they do, or if that can't be, from where the packets ended.

mod playlist;

use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use bytes::Bytes;

use crate::audio::{decoded_rate, packet_frames};
use crate::media::{Codec, Packet, Track, TrackId};
use crate::mux::hls::aes;
use crate::mux::ts::nal::ParameterSets;
use crate::mux::ts::track::Framing;
use crate::Error;

use super::ts::packets::is_transport_stream;
use super::{Audible, Demuxer, Mp4Demuxer, SkippedKind, SkippedTrack, TsDemuxer};
use playlist::{Key, Playlist, Resource, Segment};

/// How [`HlsDemuxer`] reads.
#[derive(Clone, Default)]
pub struct HlsReadOptions {
    /// Also read files that are not in the folder of the playlist or below
    /// it. A playlist from somebody else could name any file of this computer.
    pub allow_outside: bool,
    /// The key of encrypted segments, instead of what the playlist names.
    pub key: Option<[u8; 16]>,
}

/// How far the playlist's lengths may be from those of the packets before they
/// are not believed: many round them to whole seconds.
const TOLERANCE: f64 = 0.05;

/// Finds the files that a playlist names.
struct Files {
    /// The folder of the playlist that was opened.
    root: PathBuf,
    options: HlsReadOptions,
}

/// The characters behind `%` and two hex digits: RFC 3986, 2.1.
fn percent_decoded(text: &str) -> Option<String> {
    let mut out = Vec::new();
    let mut rest = text.as_bytes();
    while let Some((&byte, tail)) = rest.split_first() {
        rest = tail;
        let digit = |at: usize| (*tail.get(at)? as char).to_digit(16);
        match (byte, digit(0), digit(1)) {
            (b'%', Some(high), Some(low)) => {
                out.push((high * 16 + low) as u8);
                rest = &tail[2..];
            }
            _ => out.push(byte),
        }
    }
    String::from_utf8(out).ok()
}

/// Whether a name begins with the letter of a drive, as `C:\films\a.ts` does.
fn has_drive(name: &str) -> bool {
    cfg!(windows) && name.starts_with(|c: char| c.is_ascii_alphabetic()) && name[1..].starts_with(':')
}

/// Whether `name`, seen from `depth` folders below the root, stays below it.
fn stays_inside(name: &str, depth: usize) -> bool {
    let mut depth = depth;
    // What is a separator on one system must not be a surprise on another.
    if name.starts_with(['/', '\\']) || name.contains('\0') || has_drive(name) {
        return false;
    }
    for part in name.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => match depth.checked_sub(1) {
                Some(less) => depth = less,
                None => return false,
            },
            _ => depth += 1,
        }
    }
    true
}

impl Files {
    /// The file that `uri` names in a playlist in the folder `base`.
    fn find(&self, base: &Path, uri: &str) -> Result<PathBuf, Error> {
        let scheme = uri.split(['/', '?', '#']).next().and_then(|start| start.split_once(':'));
        if let Some((scheme, _)) = scheme.filter(|_| !has_drive(uri)) {
            return Err(Error::Demux(format!(
                "the HLS playlist names {uri:?}, and nothing is read from {scheme} addresses"
            )));
        }
        // Programs write names as they are, though the standard wants what is
        // not allowed in a URI in the form of `%20`. So a file of just that
        // name comes first.
        let shorter = uri.split(['?', '#']).next().unwrap_or(uri);
        let decoded = percent_decoded(shorter).unwrap_or_else(|| shorter.to_owned());
        let depth = base.strip_prefix(&self.root).map_or(0, |below| {
            below.components().filter(|part| matches!(part, Component::Normal(_))).count()
        });
        for name in [uri, &decoded] {
            if !self.options.allow_outside && !stays_inside(name, depth) {
                return Err(self.outside(uri));
            }
            let path = base.join(name);
            if !path.exists() {
                continue;
            }
            if !self.options.allow_outside {
                // Links lead anywhere.
                let real = |path: &Path| path.canonicalize().map_err(|error| failed(path, &error));
                if !real(&path)?.starts_with(real(&self.root)?) {
                    return Err(self.outside(uri));
                }
            }
            if !path.is_file() {
                return Err(Error::Demux(format!("{} is not a file", path.display())));
            }
            return Ok(path);
        }
        Err(Error::Demux(format!("the HLS playlist names {uri:?}, which is not there")))
    }

    fn outside(&self, uri: &str) -> Error {
        Error::Demux(format!(
            "the HLS playlist names {uri:?}, which is outside of its folder {}",
            self.root.display()
        ))
    }

    /// The bytes of a segment, or of its setup data. `number` is where
    /// decryption starts from when the playlist doesn't say. Setup data may be
    /// readable although a key is given: programs differ on that.
    fn read(
        &self,
        base: &Path,
        resource: &Resource,
        number: u64,
        is_init: bool,
    ) -> Result<Vec<u8>, Error> {
        let path = self.find(base, &resource.uri)?;
        let fail = |error| failed(&path, &error);
        let mut file = std::fs::File::open(&path).map_err(fail)?;
        let mut data = Vec::new();
        match &resource.range {
            None => {
                file.read_to_end(&mut data).map_err(fail)?;
            }
            Some(range) => {
                file.seek(SeekFrom::Start(range.start)).map_err(fail)?;
                let length = range.end - range.start;
                file.take(length).read_to_end(&mut data).map_err(fail)?;
                if data.len() as u64 != length {
                    return Err(Error::Demux(format!(
                        "{} ends before the byte range of a segment does",
                        path.display()
                    )));
                }
            }
        }
        let Some(key) = &resource.key else {
            return Ok(data);
        };
        if is_init && is_mp4(&data) {
            return Ok(data);
        }
        let start = key.start.unwrap_or_else(|| u128::from(number).to_be_bytes());
        aes::decrypt(&self.key(base, key)?, &start, &mut data).ok_or_else(|| {
            Error::Demux(format!(
                "{} can't be decrypted: the key is wrong, or the file is damaged",
                path.display()
            ))
        })?;
        Ok(data)
    }

    fn key(&self, base: &Path, key: &Key) -> Result<[u8; 16], Error> {
        if let Some(key) = self.options.key {
            return Ok(key);
        }
        let path = self.find(base, &key.uri)?;
        let mut data = Vec::new();
        std::fs::File::open(&path)
            .and_then(|file| file.take(17).read_to_end(&mut data))
            .map_err(|error| failed(&path, &error))?;
        data.try_into()
            .map_err(|_| Error::Demux(format!("{} is not a key of 16 bytes", path.display())))
    }
}

fn failed(path: &Path, error: &std::io::Error) -> Error {
    Error::Demux(format!("cannot read {}: {error}", path.display()))
}

/// Whether `data` starts with a box that MP4 files and segments start with.
fn is_mp4(data: &[u8]) -> bool {
    const FIRST: [&[u8]; 9] = [
        b"ftyp", b"styp", b"moov", b"moof", b"sidx", b"emsg", b"prft", b"free", b"mdat",
    ];
    data.get(4..8).is_some_and(|kind| FIRST.contains(&kind))
}

/// Segments that go on from each other.
struct Group {
    segments: Vec<Segment>,
    /// When it starts and how long it is, in seconds, says the playlist.
    start: f64,
}

/// What becomes of a track of a group.
struct Place {
    id: TrackId,
    /// The track of the whole stream that it belongs to.
    track: Option<TrackId>,
    /// What goes in front of its key pictures.
    sets: Option<Bytes>,
}

/// The reader of a group, whose tracks are those of the whole stream.
struct Reader {
    demuxer: Box<dyn Demuxer>,
    places: Vec<Place>,
    /// Packets that were read to see when the group starts.
    ready: VecDeque<Packet>,
    /// What is added to its times, in nanoseconds.
    offset: i128,
}

/// The packets of one track so far.
#[derive(Debug, Clone, Copy, Default)]
struct Progress {
    last: Duration,
    end: Duration,
}

/// Reads an HLS playlist from a disk. See the [module documentation](self).
pub struct HlsDemuxer {
    files: Files,
    /// The folder of the media playlist.
    base: PathBuf,
    groups: VecDeque<Group>,
    reader: Reader,
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    audible: Vec<(TrackId, Audible)>,
    progress: Vec<Progress>,
    /// The time that the playlist's lengths are counted from: that of the
    /// first picture, or of the first sound if there are none.
    zero: Duration,
}

impl HlsDemuxer {
    /// Open a playlist whose segments are in its folder or below it.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_with(path, HlsReadOptions::default())
    }

    pub fn open_with(path: impl AsRef<Path>, options: HlsReadOptions) -> Result<Self, Error> {
        let path = path.as_ref();
        let folder = |path: &Path| path.parent().map(Path::to_path_buf).unwrap_or_default();
        let folder = |path: &Path| match folder(path) {
            here if here.as_os_str().is_empty() => PathBuf::from("."),
            other => other,
        };
        let files = Files {
            root: folder(path),
            options,
        };
        let mut base = files.root.clone();
        let mut sound = Vec::new();
        let segments = match read_playlist(path)? {
            Playlist::Media(segments) => segments,
            Playlist::Master(variants) => {
                // The first of equals, as the standard has the order mean
                // something.
                let best = variants.into_iter().rev().max_by_key(|variant| variant.bandwidth);
                let best = best.ok_or_else(|| Error::Demux("an empty HLS playlist".into()))?;
                let path = files.find(&base, &best.uri)?;
                base = folder(&path);
                sound = best.sound;
                match read_playlist(&path)? {
                    Playlist::Media(segments) => segments,
                    Playlist::Master(_) => {
                        return Err(Error::Demux(format!(
                            "{} is a master playlist inside of another one",
                            path.display()
                        )));
                    }
                }
            }
        };
        let mut groups = grouped(segments);
        let first =
            groups.pop_front().ok_or_else(|| Error::Demux("an empty HLS playlist".into()))?;
        let demuxer = open_group(&files, &base, &first)?;
        let tracks = demuxer.tracks().to_vec();
        let mut skipped = demuxer.skipped().to_vec();
        let ids = tracks.iter().map(|track| track.id.0).chain(skipped.iter().map(|track| track.id));
        let next = ids.max().unwrap_or(0) + 1;
        skipped.extend((next..).zip(sound).map(|(id, name)| SkippedTrack {
            id,
            kind: SkippedKind::Audio,
            format: format!("sound {name:?} in a playlist of its own"),
        }));
        let audible = tracks.iter().map(|track| (track.id, demuxer.audible(track.id))).collect();
        let places = tracks
            .iter()
            .map(|track| Place {
                id: track.id,
                track: Some(track.id),
                sets: None,
            })
            .collect();
        let is_only = groups.is_empty();
        let mut hls = HlsDemuxer {
            files,
            base,
            groups,
            reader: Reader {
                demuxer,
                places,
                ready: VecDeque::new(),
                offset: 0,
            },
            progress: vec![Progress::default(); tracks.len()],
            tracks,
            skipped,
            audible,
            zero: Duration::ZERO,
        };
        // Segments from the middle of a stream have the times they had there.
        let seen = hls.look_ahead(|seen, tracks| {
            tracks.iter().all(|track| seen.iter().any(|packet| packet.track == track.id))
        })?;
        let start = seen.unwrap_or_default();
        hls.reader.offset = -(start.as_nanos() as i128);
        hls.zero = hls.first_of_lead().unwrap_or_default().saturating_sub(start);
        for (_, audible) in &mut hls.audible {
            audible.from = audible.from.saturating_sub(start);
            // Padding at the end of the first group is in the middle.
            audible.to = audible.to.filter(|_| is_only).map(|to| to.saturating_sub(start));
        }
        Ok(hls)
    }

    /// Read packets into `ready` until there are enough of them, says
    /// `is_enough`. Returns the earliest time.
    fn look_ahead(
        &mut self,
        is_enough: impl Fn(&VecDeque<Packet>, &[Track]) -> bool,
    ) -> Result<Option<Duration>, Error> {
        // A track may have nothing at all.
        const MOST: usize = 1000;
        while !is_enough(&self.reader.ready, &self.tracks) && self.reader.ready.len() < MOST {
            match self.reader.read()? {
                Some(packet) => self.reader.ready.push_back(packet),
                None => break,
            }
        }
        Ok(self.reader.ready.iter().map(|packet| packet.pts).min())
    }

    /// The track that everything goes by: the pictures, or the first sound.
    fn lead(&self) -> usize {
        self.tracks.iter().position(|track| track.codec.is_video()).unwrap_or(0)
    }

    /// When the first of its packets starts, of those that were read ahead.
    fn first_of_lead(&self) -> Option<Duration> {
        let id = self.tracks[self.lead()].id;
        let own = self.reader.ready.iter().filter(|packet| packet.track == id);
        own.map(|packet| packet.pts).min()
    }

    fn open_next(&mut self, group: &Group) -> Result<(), Error> {
        let demuxer = open_group(&self.files, &self.base, group)?;
        let places = self.places(&*demuxer)?;
        self.reader = Reader {
            demuxer,
            places,
            ready: VecDeque::new(),
            offset: 0,
        };
        let lead = self.lead();
        let id = self.tracks[lead].id;
        let any = self.look_ahead(|seen, _| seen.iter().any(|packet| packet.track == id))?;
        let first = self.first_of_lead().or(any).unwrap_or_default();
        let ended = self.progress[lead].end;
        let stated = Duration::try_from_secs_f64(group.start)
            .ok()
            .and_then(|start| start.checked_add(self.zero))
            .unwrap_or(ended);
        let is_believed = ended.abs_diff(stated).as_secs_f64() <= TOLERANCE;
        let start = if is_believed { stated } else { ended };
        self.reader.offset = start.as_nanos() as i128 - first.as_nanos() as i128;
        Ok(())
    }

    /// Which of the tracks each track of another group belongs to.
    fn places(&self, demuxer: &dyn Demuxer) -> Result<Vec<Place>, Error> {
        let mut free: Vec<&Track> = self.tracks.iter().collect();
        let mut places = Vec::new();
        for track in demuxer.tracks() {
            let place = free.iter().position(|own| own.codec == track.codec);
            let Some(own) = place.map(|place| free.remove(place)) else {
                places.push(Place {
                    id: track.id,
                    track: None,
                    sets: None,
                });
                continue;
            };
            let mut sets = None;
            if own.extra_data != track.extra_data {
                let changes = |what: &str| {
                    Error::Demux(format!(
                        "the {} track changes {what} at a discontinuity",
                        track.codec.name()
                    ))
                };
                match track.codec {
                    Codec::H264 | Codec::H265 => match (Framing::of(own)?, Framing::of(track)?) {
                        // The pictures bring their parameter sets.
                        (Framing::AnnexB, Framing::AnnexB) => {}
                        (Framing::Lengths(4), Framing::Lengths(4)) => sets = Some(set_units(track)?),
                        _ => return Err(changes("how its pictures are stored")),
                    },
                    codec if codec.is_video() => {}
                    _ => return Err(changes("its format")),
                }
            }
            places.push(Place {
                id: track.id,
                track: Some(own.id),
                sets,
            });
        }
        Ok(places)
    }
}

/// The parameter sets of a track, each behind its length in four bytes.
fn set_units(track: &Track) -> Result<Bytes, Error> {
    let sets = ParameterSets::from_extra_data(track.codec, &track.extra_data)?;
    let mut out = Vec::new();
    for nal in ParameterSets::kinds(track.codec).iter().flat_map(|&kind| sets.of_kind(kind)) {
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    Ok(out.into())
}

fn read_playlist(path: &Path) -> Result<Playlist, Error> {
    let data = std::fs::read(path).map_err(|error| failed(path, &error))?;
    let text = String::from_utf8(data)
        .map_err(|_| Error::Demux(format!("{} is not a text in UTF-8", path.display())))?;
    Playlist::parse(&text)
}

/// Split the segments where a new reader has to start.
fn grouped(segments: Vec<Segment>) -> VecDeque<Group> {
    let mut groups: VecDeque<Group> = VecDeque::new();
    let mut time = 0.0;
    for segment in segments {
        let length = segment.length;
        match groups.back_mut() {
            Some(group)
                if !segment.is_discontinuous && group.segments[0].init == segment.init =>
            {
                group.segments.push(segment);
            }
            _ => groups.push_back(Group {
                segments: vec![segment],
                start: time,
            }),
        }
        time += length;
    }
    groups
}

fn open_group(files: &Files, base: &Path, group: &Group) -> Result<Box<dyn Demuxer>, Error> {
    let mut data = Vec::new();
    let mut parts = Vec::new();
    if let Some(init) = &group.segments[0].init {
        data = files.read(base, init, group.segments[0].number, true)?;
    }
    for segment in &group.segments {
        let start = data.len();
        let mut more = files.read(base, &segment.resource, segment.number, false)?;
        if start == 0 {
            data = more;
        } else {
            data.append(&mut more);
        }
        parts.push(start..data.len());
    }
    let first = &data[parts[0].clone()];
    if is_mp4(first) {
        return Ok(Box::new(Mp4Demuxer::from_bytes(data.into())?));
    }
    if first.first() == Some(&0x47) || is_transport_stream(first) {
        return Ok(Box::new(TsDemuxer::from_parts(bytes::Bytes::from(data).into(), &parts)?));
    }
    Err(Error::Demux(format!(
        "the HLS segment {:?} is neither an MPEG transport stream nor a fragmented MP4",
        group.segments[0].resource.uri
    )))
}

impl Reader {
    /// The next packet that belongs to a track, with its time in the group.
    fn read(&mut self) -> Result<Option<Packet>, Error> {
        while let Some(mut packet) = self.demuxer.read_packet()? {
            let place = self.places.iter().find(|place| place.id == packet.track);
            if let Some((track, place)) = place.and_then(|place| Some((place.track?, place))) {
                packet.track = track;
                if let Some(sets) = place.sets.as_ref().filter(|_| packet.keyframe) {
                    packet.data = [&sets[..], &packet.data].concat().into();
                }
                return Ok(Some(packet));
            }
        }
        Ok(None)
    }
}

impl Demuxer for HlsDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let mut packet = loop {
            if let Some(packet) = self.reader.ready.pop_front() {
                break packet;
            }
            if let Some(packet) = self.reader.read()? {
                break packet;
            }
            let Some(group) = self.groups.pop_front() else {
                return Ok(None);
            };
            self.open_next(&group)?;
        };
        let nanos = (packet.pts.as_nanos() as i128 + self.reader.offset).max(0);
        packet.pts = Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX));
        let place = self.tracks.iter().position(|track| track.id == packet.track);
        if let Some(i) = place {
            let progress = &mut self.progress[i];
            // Sound says how long it is. A picture lasts as long as the one
            // that was shown before it.
            let rate = decoded_rate(&self.tracks[i]);
            let length = match packet_frames(&self.tracks[i], &packet.data) {
                Some(samples) if rate > 0 => crate::audio::frames_to_time(samples.into(), rate),
                _ => packet.pts.saturating_sub(progress.last),
            };
            if packet.pts >= progress.last {
                progress.last = packet.pts;
                progress.end = packet.pts + length;
            } else {
                // Shown between the last one and the one before that.
                progress.end = progress.end.min(progress.last + (progress.last - packet.pts));
            }
        }
        Ok(Some(packet))
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn audible(&self, track: TrackId) -> Audible {
        let own = self.audible.iter().find(|(id, _)| *id == track);
        own.map_or(Audible::ALL, |&(_, audible)| audible)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_that_lead_out_of_the_folder() {
        for name in ["a.ts", "a/b.ts", "a/../b.ts", "./a", "a/b/../../c", "..a", "a..", "a//b"] {
            assert!(stays_inside(name, 0), "{name}");
        }
        for name in ["../a", "a/../../b", "/a", "\\a", "..\\a", "a\\..\\..\\b", "..", "a\0b", "a/../.."] {
            assert!(!stays_inside(name, 0), "{name}");
        }
        assert!(stays_inside("../a", 1) && !stays_inside("../../a", 1));
    }

    #[test]
    fn percent_signs() {
        assert_eq!(percent_decoded("a%20b%2e%2E%c3%a4").unwrap(), "a b..\u{e4}");
        assert_eq!(percent_decoded("100%").unwrap(), "100%");
        assert_eq!(percent_decoded("%4").unwrap(), "%4");
        assert_eq!(percent_decoded("%zz%").unwrap(), "%zz%");
        assert_eq!(percent_decoded("%ff"), None);
    }
}
