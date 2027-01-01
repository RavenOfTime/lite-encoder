//! Reading HTTP Live Streaming (RFC 8216) and DASH (ISO/IEC 23009-1) from a disk: a
//! playlist (`.m3u8`) or a manifest (`.mpd`) and the segments it lists, of MPEG
//! transport stream, fragmented MP4, WebM or bare sound.
//!
//! Of a master playlist, [`HlsDemuxer`] reads the rendition with the highest
//! bandwidth, and all sound and all subtitles that go with it in playlists of
//! their own. Of a DASH manifest it is the largest pictures with the highest
//! bandwidth, and of each set of sound and of subtitles the best. Nothing is ever loaded from the network. A playlist is read
//! once: of one that is still being written, what it lists at that moment.
//!
//! Segments up to a discontinuity are read at once, and those behind it when
//! they are needed. There the times go on from where the playlist says that
//! they do, or if that can't be, from where the packets ended.

mod files;
mod manifest;
mod playlist;
mod stream;
mod words;
mod xml;

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::media::tags::language;
use crate::media::{Metadata, Packet, Track, TrackId, TrackInfo};
use crate::subtitle::SubtitleTrack;
use crate::Error;

use super::{Audible, Demuxer, SkippedKind, SkippedTrack};
use files::{failed, Files};
use manifest::{Listed, Manifest};
use playlist::{Playlist, Rendition, Segment};
use stream::Stream;

/// How [`HlsDemuxer`] reads.
#[derive(Clone, Default)]
pub struct HlsReadOptions {
    /// Also read files that are not in the folder of the playlist or below
    /// it. A playlist from somebody else could name any file of this computer.
    pub allow_outside: bool,
    /// The key of encrypted segments, instead of what the playlist names.
    pub key: Option<[u8; 16]>,
}

/// Two playlists whose clocks are further apart than this at their starts don't
/// have the same clock, whatever the standard says.
const MOST_APART: Duration = Duration::from_secs(60);

/// A playlist, and what of its packets is still to come.
struct Lane {
    stream: Stream,
    /// How much later than the earliest playlist it starts.
    delay: Duration,
    next: Option<Packet>,
    /// The highest time so far. Pictures don't come in the order of theirs.
    time: Duration,
    is_over: bool,
}

/// Segments, and the folder that their names are seen from.
struct List {
    base: PathBuf,
    segments: Vec<Segment>,
}

/// What is read together: the same for a playlist and for a manifest.
struct Plan {
    /// The pictures, or whatever there is without any.
    first: List,
    /// What is said about them.
    about: Option<Rendition>,
    sound: Vec<(Rendition, Result<List, Error>)>,
    subtitles: Vec<(Rendition, Result<List, Error>)>,
}

/// Reads an HLS playlist or a DASH manifest from a disk. See the [module documentation](self).
pub struct HlsDemuxer {
    files: Files,
    /// The pictures, or whatever the playlist that was opened has, and then the
    /// sound that goes with them.
    lanes: Vec<Lane>,
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    audible: Vec<(TrackId, Audible)>,
    infos: Vec<TrackInfo>,
    /// Without their cues.
    listed: Vec<SubtitleTrack>,
    subtitles: Vec<SubtitleTrack>,
}

impl HlsDemuxer {
    /// Open a playlist or a manifest whose segments are in its folder or below it.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_with(path, HlsReadOptions::default())
    }

    pub fn open_with(path: impl AsRef<Path>, options: HlsReadOptions) -> Result<Self, Error> {
        let path = path.as_ref();
        let files = Files {
            root: folder(path),
            options,
        };
        let plan = Plan::read(path, &files)?;
        let mut first = Stream::open(&files, plan.first.base, plan.first.segments, 0)?;
        if let Some(about) = &plan.about {
            first.describe(about);
        }
        let mut above = first.highest_id(0);
        let mut streams = vec![first];
        let mut lost = Vec::new();
        for (rendition, list) in plan.sound {
            match list.and_then(|list| Stream::open(&files, list.base, list.segments, above)) {
                Ok(mut stream) => {
                    above = stream.highest_id(above);
                    stream.describe(&rendition);
                    streams.push(stream);
                }
                Err(error) => lost.push((SkippedKind::Audio, "sound", rendition.name, error)),
            }
        }
        let delays = delays(&streams);
        // What the clock shows when the timeline of all of them is at 0.
        let zero = streams[0].start.map(|start| start.earlier(delays[0]));
        let mut words = Vec::new();
        for (rendition, list) in plan.subtitles {
            let info = described(&rendition, TrackInfo::default());
            let read = list
                .and_then(|list| words::read(&files, &list.base, &list.segments, zero, above + 1, info));
            match read {
                Ok(track) => {
                    above += 1;
                    words.push(track);
                }
                Err(error) => lost.push((SkippedKind::Other, "subtitles", rendition.name, error)),
            }
        }

        let mut hls = HlsDemuxer {
            files,
            tracks: Vec::new(),
            skipped: Vec::new(),
            audible: Vec::new(),
            infos: Vec::new(),
            listed: words.iter().map(without_cues).collect(),
            subtitles: words,
            lanes: Vec::new(),
        };
        let mut skipped_infos = Vec::new();
        for (mut stream, delay) in streams.into_iter().zip(delays) {
            let mut infos = std::mem::take(&mut stream.infos);
            skipped_infos.extend(infos.split_off(stream.tracks.len()));
            hls.infos.extend(infos);
            hls.tracks.extend(stream.tracks.iter().cloned());
            hls.skipped.append(&mut stream.skipped);
            let later = |(id, audible): (TrackId, Audible)| {
                let to = audible.to.map(|to| to + delay);
                (id, Audible { from: audible.from + delay, to })
            };
            hls.audible.extend(stream.audible.drain(..).map(later));
            hls.lanes.push(Lane {
                stream,
                delay,
                next: None,
                time: Duration::ZERO,
                is_over: false,
            });
        }
        hls.infos.append(&mut skipped_infos);
        hls.skipped.extend((above + 1..).zip(lost).map(|(id, (kind, what, name, error))| SkippedTrack {
            id,
            kind,
            format: format!("{what} {name:?} in a playlist of its own ({error})"),
        }));
        Ok(hls)
    }
}

impl Plan {
    fn read(path: &Path, files: &Files) -> Result<Plan, Error> {
        let text = read_text(path)?;
        if manifest::is_manifest(&text) {
            return Self::of_manifest(manifest::read(&text)?, files);
        }
        let variants = match Playlist::parse(&text)? {
            Playlist::Media(segments) => {
                let first = List { base: folder(path), segments };
                return Ok(Plan { first, about: None, sound: Vec::new(), subtitles: Vec::new() });
            }
            Playlist::Master(variants) => variants,
        };
        // The first of equals, as the standard has the order mean something.
        let best = variants.into_iter().rev().max_by_key(|variant| variant.bandwidth);
        let best = best.ok_or_else(|| Error::Demux("an empty HLS playlist".into()))?;
        let own = files.find(&files.root, &best.uri)?;
        let first = read_media_playlist(&own)?;
        let mut seen = vec![own];
        let mut sound = Vec::new();
        for rendition in best.sound {
            let list = match files.find(&files.root, &rendition.uri) {
                // A stream of sound alone has it in both places.
                Ok(path) if seen.contains(&path) => continue,
                Ok(path) => {
                    let list = read_media_playlist(&path);
                    seen.push(path);
                    list
                }
                Err(error) => Err(error),
            };
            sound.push((rendition, list));
        }
        let words = best.subtitles.into_iter().map(|rendition| {
            let path = files.find(&files.root, &rendition.uri);
            (rendition, path.and_then(|path| read_media_playlist(&path)))
        });
        Ok(Plan { first, about: None, sound, subtitles: words.collect() })
    }

    fn of_manifest(manifest: Manifest, files: &Files) -> Result<Plan, Error> {
        let mut sound: Vec<_> = manifest.sound.into_iter().map(|listed| there(listed, files)).collect();
        // More than one stream of pictures doesn't come out of a manifest.
        let first = match manifest.pictures.into_iter().next() {
            Some(pictures) => there(pictures, files),
            None => sound.remove(0),
        };
        let subtitles = manifest.subtitles.into_iter().map(|listed| there(listed, files));
        let subtitles = subtitles.map(|(about, list)| (about, Ok(list))).collect();
        let sound = sound.into_iter().map(|(about, list)| (about, Ok(list))).collect();
        Ok(Plan { first: first.1, about: Some(first.0), sound, subtitles })
    }
}

/// A stream of a manifest without the segments that are not there after all.
fn there(listed: Listed, files: &Files) -> (Rendition, List) {
    let mut segments = listed.segments;
    for range in listed.doubtful.into_iter().rev() {
        let is_missing =
            |segment: &Segment| files.find(&files.root, &segment.resource.uri).is_err();
        // Without any at all, the first one is what the error is about.
        let from = range.start.max(1);
        if let Some(at) = (from..range.end).find(|&at| is_missing(&segments[at])) {
            segments.drain(at..range.end);
        }
    }
    (listed.about, List { base: files.root.clone(), segments })
}

/// How much later than the earliest each of them starts.
fn delays(streams: &[Stream]) -> Vec<Duration> {
    let first = streams[0].start;
    let apart = streams.iter().map(|stream| {
        let apart = stream.start.zip(first).map(|(own, first)| own.since(first));
        apart.filter(|apart| apart.unsigned_abs() <= MOST_APART.as_nanos()).unwrap_or(0)
    });
    let apart: Vec<i128> = apart.collect();
    let earliest = apart.iter().copied().min().unwrap_or(0);
    // Two minutes at most.
    apart.iter().map(|apart| Duration::from_nanos((apart - earliest) as u64)).collect()
}

fn folder(path: &Path) -> PathBuf {
    match path.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// What a master playlist says about a track, before what its segments say.
fn described(rendition: &Rendition, own: TrackInfo) -> TrackInfo {
    let name = Some(rendition.name.clone()).filter(|name| !name.is_empty());
    TrackInfo {
        language: rendition.language.as_deref().and_then(language::read).or(own.language),
        title: name.or(own.title),
        is_default: rendition.is_default,
        is_forced: rendition.is_forced,
        ..own
    }
}

fn without_cues(track: &SubtitleTrack) -> SubtitleTrack {
    SubtitleTrack {
        id: track.id,
        format: track.format.clone(),
        header: track.header.clone(),
        info: track.info.clone(),
        cues: Vec::new(),
    }
}

fn read_text(path: &Path) -> Result<String, Error> {
    let data = std::fs::read(path).map_err(|error| failed(path, &error))?;
    String::from_utf8(data)
        .map_err(|_| Error::Demux(format!("{} is not a text in UTF-8", path.display())))
}

fn read_media_playlist(path: &Path) -> Result<List, Error> {
    match Playlist::parse(&read_text(path)?)? {
        Playlist::Media(segments) => Ok(List { base: folder(path), segments }),
        Playlist::Master(_) => Err(Error::Demux(format!(
            "{} is a master playlist inside of another one",
            path.display()
        ))),
    }
}

impl Stream {
    /// Puts what a playlist says about its tracks before what they say.
    fn describe(&mut self, rendition: &Rendition) {
        for info in &mut self.infos[..self.tracks.len()] {
            *info = described(rendition, std::mem::take(info));
        }
    }
}

impl Lane {
    fn read(&mut self, files: &Files) -> Result<Option<Packet>, Error> {
        let mut packet = self.stream.read_packet(files)?;
        if let Some(packet) = &mut packet {
            packet.pts = packet.pts.saturating_add(self.delay);
        }
        Ok(packet)
    }
}

impl Demuxer for HlsDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        if let [only] = &mut self.lanes[..] {
            return only.read(&self.files);
        }
        for lane in self.lanes.iter_mut().filter(|lane| lane.next.is_none() && !lane.is_over) {
            lane.next = lane.read(&self.files)?;
            lane.is_over = lane.next.is_none();
            lane.time = lane.next.as_ref().map_or(lane.time, |packet| lane.time.max(packet.pts));
        }
        let waiting = self.lanes.iter_mut().filter(|lane| lane.next.is_some());
        Ok(waiting.min_by_key(|lane| lane.time).and_then(|lane| lane.next.take()))
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn subtitle_tracks(&self) -> &[SubtitleTrack] {
        &self.listed
    }

    fn read_subtitles(&mut self, id: u32) -> Result<SubtitleTrack, Error> {
        let track = self.subtitles.iter().find(|track| track.id == id);
        track
            .cloned()
            .ok_or_else(|| Error::Demux(format!("there are no subtitles with the number {id}")))
    }

    fn audible(&self, track: TrackId) -> Audible {
        let own = self.audible.iter().find(|(id, _)| *id == track);
        own.map_or(Audible::ALL, |&(_, audible)| audible)
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        Ok(Metadata {
            tracks: self.infos.clone(),
            ..Metadata::default()
        })
    }
}
