//! MPEG-DASH (ISO/IEC 23009-1): a manifest (`.mpd`), and for each track a file with its
//! setup data and media segments, which are fragments of an MP4 file.
//!
//! [`DashMuxer`] never changes a picture or a frame of sound. Each track is cut on its own:
//! pictures in front of key pictures, sound anywhere.

mod manifest;

use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::hls::package::{setup_length, Shared};
use super::hls::playlist::{Playlist, Segment as Listed};
use super::hls::{failed, replace_file, safe_stem, HlsOptions, PlaylistKind, SegmentNames};
use super::{FragmentOptions, FragmentedMp4Muxer, Muxer};
use crate::media::{Metadata, Packet, Track};
use crate::Error;

/// Key pictures may be this much too early for the target: times that were rounded to
/// milliseconds often are, by less.
const TOLERANCE: Duration = Duration::from_millis(2);

/// How far one track may be ahead before the others have begun. After that time the start
/// is taken from those that have.
const LONGEST_WAIT: Duration = Duration::from_secs(10);

/// What is in front of each segment: the `styp` box of a media segment, 8.16.2 of
/// ISO/IEC 14496-12 and 6.3.4.2 of 23009-1.
const SEGMENT_TYPE: &[u8] = b"\0\0\0\x18stypmsdh\0\0\0\0msdhmsix";

/// The tracks that players can choose from, or that belong together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdaptationSet {
    pub id: u32,
    pub tracks: Vec<TrackChoice>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackChoice {
    AllPictures,
    AllSound,
    /// Counted from 0.
    Number(usize),
}

impl AdaptationSet {
    /// Read what ffmpeg's `-adaptation_sets` takes: `id=0,streams=v id=1,streams=1,2`.
    pub fn parse_all(text: &str) -> Option<Vec<AdaptationSet>> {
        let sets = text.split_whitespace().map(|set| {
            let (id, tracks) = set.strip_prefix("id=")?.split_once(",streams=")?;
            let tracks = tracks.split(',').map(|track| {
                Some(match track {
                    "v" => TrackChoice::AllPictures,
                    "a" => TrackChoice::AllSound,
                    number => TrackChoice::Number(number.parse().ok()?),
                })
            });
            Some(AdaptationSet { id: id.parse().ok()?, tracks: tracks.collect::<Option<_>>()? })
        });
        sets.collect::<Option<Vec<_>>>().filter(|sets| !sets.is_empty())
    }
}

/// How [`DashMuxer`] writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DashOptions {
    /// A segment ends in front of the first key picture that comes this long after its
    /// start, or later.
    pub target: Duration,
    /// The names of the files, as seen from the manifest's folder. `$RepresentationID$`
    /// stands for the number of the track, `$Number$` or `$Number%05d$` for that of the
    /// segment, `$Time$` for when it starts, and `$ext$` for `m4s`.
    pub init_name: String,
    pub media_name: String,
    /// List only so many segments of each track, for a stream without an end. Those that
    /// are older by [`Self::extra`] more are deleted.
    pub window: Option<usize>,
    pub extra: usize,
    /// Whether the manifest says when each segment starts. Without that all have to be as
    /// long as the target.
    pub has_timeline: bool,
    /// One file for each track, of which players ask for parts.
    pub is_single_file: bool,
    /// Empty puts each track into a set of its own.
    pub sets: Vec<AdaptationSet>,
    /// Also write `master.m3u8` and `media_0.m3u8` and so on, for players that know HLS.
    pub has_playlists: bool,
}

impl Default for DashOptions {
    fn default() -> Self {
        DashOptions {
            target: Duration::from_secs(5),
            init_name: "init-stream$RepresentationID$.$ext$".into(),
            media_name: "chunk-stream$RepresentationID$-$Number%05d$.$ext$".into(),
            window: None,
            extra: 5,
            has_timeline: true,
            is_single_file: false,
            sets: Vec::new(),
            has_playlists: false,
        }
    }
}

/// A segment that is written.
struct Segment {
    name: String,
    /// In ticks of the track.
    start: u64,
    length: u64,
    /// Where it is in the one file.
    offset: u64,
    bytes: u64,
}

/// One track, which players know as a representation.
struct Representation {
    track: Track,
    muxer: FragmentedMp4Muxer<Shared>,
    output: Shared,
    init_name: String,
    init_bytes: u64,
    /// The name that the codec has in a manifest.
    codec: Option<String>,
    /// Ticks per second.
    scale: u32,
    /// Those that are listed, and those that are not any more but still there.
    segments: VecDeque<Segment>,
    old: VecDeque<Segment>,
    /// How many there were before those that are listed.
    removed: u64,
    playlist: Playlist,
    /// The one file, if there is only one, and how long it is.
    file: Option<File>,
    position: u64,
    /// From when on a packet may start the next segment.
    due: Option<Duration>,
    pictures: u64,
    /// When the first and the last picture are shown.
    first: Duration,
    last: Duration,
}

/// Writes a manifest and its segments. See the [module documentation](self).
pub struct DashMuxer {
    path: PathBuf,
    options: DashOptions,
    tracks: Vec<Representation>,
    /// Indices into `tracks`, for each set.
    sets: Vec<(u32, Vec<usize>)>,
    about: Metadata,
    /// Packets that came before all tracks had one.
    waiting: Option<Vec<(usize, Packet)>>,
    started: SystemTime,
    bytes: u64,
}

/// The name that a pattern stands for.
fn file_name(pattern: &str, track: usize, number: u64, time: u64) -> Result<String, Error> {
    let mut name = String::new();
    let mut parts = pattern.split('$');
    name.push_str(parts.next().unwrap_or_default());
    while let Some(key) = parts.next() {
        let rest = parts
            .next()
            .ok_or_else(|| Error::Mux(format!("`{pattern}` has a `$` without another")))?;
        let (key, width) = match key.split_once("%0") {
            Some((key, width)) => (key, width.strip_suffix('d').and_then(|w| w.parse().ok())),
            None => (key, Some(0)),
        };
        let value = match key {
            "" => {
                name.push('$');
                name.push_str(rest);
                continue;
            }
            "RepresentationID" => track as u64,
            "Number" => number,
            "Time" => time,
            "ext" => {
                name.push_str("m4s");
                name.push_str(rest);
                continue;
            }
            _ => return Err(Error::Mux(format!("`${key}$` can't be in the name of a segment"))),
        };
        let width: usize = width
            .filter(|&width| width <= 20)
            .ok_or_else(|| Error::Mux(format!("`{pattern}` has a number of an unknown form")))?;
        name.push_str(&format!("{value:0width$}{rest}"));
    }
    Ok(name)
}

/// What a set's list stands for, with every track in one set.
fn grouped(wanted: &[AdaptationSet], tracks: &[Track]) -> Result<Vec<(u32, Vec<usize>)>, Error> {
    if wanted.is_empty() {
        return Ok((0..tracks.len()).map(|track| (track as u32, vec![track])).collect());
    }
    let mut sets = Vec::new();
    let mut is_taken = vec![false; tracks.len()];
    for set in wanted {
        let is_in = |index: usize, choice: &TrackChoice| match choice {
            TrackChoice::AllPictures => tracks[index].codec.is_video(),
            TrackChoice::AllSound => !tracks[index].codec.is_video(),
            TrackChoice::Number(number) => *number == index,
        };
        let own: Vec<usize> =
            (0..tracks.len()).filter(|&i| set.tracks.iter().any(|choice| is_in(i, choice))).collect();
        let is_mixed = own.iter().any(|&i| tracks[i].codec.is_video() != tracks[own[0]].codec.is_video());
        if own.is_empty() || is_mixed || own.iter().any(|&i| std::mem::replace(&mut is_taken[i], true)) {
            return Err(Error::Mux(format!(
                "adaptation set {} needs tracks of one kind that are in no other set",
                set.id
            )));
        }
        sets.push((set.id, own));
    }
    match is_taken.iter().position(|is_taken| !is_taken) {
        Some(left) => Err(Error::Mux(format!("track {left} is in no adaptation set"))),
        None => Ok(sets),
    }
}

impl DashMuxer {
    /// Start a manifest at `path`, whose folder has to exist, as has that of any other
    /// file. Files of the same names are written over.
    pub fn create(
        path: impl AsRef<Path>,
        tracks: Vec<Track>,
        options: DashOptions,
    ) -> Result<Self, Error> {
        let path = path.as_ref().to_path_buf();
        let name = path.file_name().map(|name| name.to_string_lossy().into_owned());
        let stem = safe_stem(&name.ok_or_else(|| {
            Error::Mux(format!("{} is not a name for a manifest", path.display()))
        })?);
        if tracks.is_empty() {
            return Err(Error::Mux("a DASH stream needs at least one track".into()));
        }
        if options.window.is_some() && options.is_single_file {
            return Err(Error::Mux("segments in one file can't be deleted one by one".into()));
        }
        let differs = |a: (usize, u64), b: (usize, u64)| {
            let name = |(track, number)| file_name(&options.media_name, track, number, number * 90);
            Ok::<_, Error>(name(a)? != name(b)?)
        };
        if !options.is_single_file
            && !(differs((0, 1), (0, 2))? && (tracks.len() == 1 || differs((0, 1), (1, 1))?))
        {
            return Err(Error::Mux(format!(
                "`{}` is the same for several segments: it needs `$Number$` and, for several \
                 tracks, `$RepresentationID$`",
                options.media_name
            )));
        }
        let sets = grouped(&options.sets, &tracks)?;
        let kind = match options.window {
            Some(segments) => PlaylistKind::Live { segments, delete: false },
            None => PlaylistKind::OnDemand,
        };
        let as_playlist = HlsOptions {
            target: options.target,
            kind,
            names: SegmentNames { first: 1, ..SegmentNames::default() },
            ..HlsOptions::default()
        };
        // Where they end is decided here.
        let endless = FragmentOptions {
            min_duration: Duration::MAX,
            max_duration: Duration::MAX,
            ..FragmentOptions::default()
        };
        let new = |(index, track): (usize, Track)| {
            let output = Shared::default();
            let init_name = if options.is_single_file {
                format!("{stem}-stream{index}.mp4")
            } else {
                file_name(&options.init_name, index, 0, 0)?
            };
            Ok(Representation {
                muxer: FragmentedMp4Muxer::new(output.clone(), vec![track.clone()], endless)?,
                track,
                output,
                init_name,
                init_bytes: 0,
                codec: None,
                scale: 1,
                segments: VecDeque::new(),
                old: VecDeque::new(),
                removed: 0,
                playlist: Playlist::new(&as_playlist, None),
                file: None,
                position: 0,
                due: None,
                pictures: 0,
                first: Duration::MAX,
                last: Duration::ZERO,
            })
        };
        Ok(DashMuxer {
            tracks: tracks.into_iter().enumerate().map(new).collect::<Result<_, Error>>()?,
            path,
            sets,
            options,
            about: Metadata::default(),
            waiting: Some(Vec::new()),
            started: SystemTime::now(),
            bytes: 0,
        })
    }

    /// Add a packet, and write the segment before it if it starts a new one. The packets
    /// of a track come in decode order.
    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        let index = self
            .tracks
            .iter()
            .position(|own| own.track.id == packet.track)
            .ok_or_else(|| Error::Mux(format!("unknown track {:?}", packet.track)))?;
        let Some(waiting) = &mut self.waiting else {
            return self.add(index, packet);
        };
        waiting.push((index, packet.clone()));
        let has_all = (0..self.tracks.len()).all(|own| waiting.iter().any(|(i, _)| *i == own));
        let first = waiting[0].1.pts;
        if has_all || packet.pts.saturating_sub(first) >= LONGEST_WAIT {
            self.start()?;
        }
        Ok(())
    }

    /// Now that it is known when the first track starts, write what came so far.
    fn start(&mut self) -> Result<(), Error> {
        let waiting = self.waiting.take().unwrap_or_default();
        let audible = waiting
            .iter()
            .map(|(index, packet)| packet.pts.saturating_add(self.tracks[*index].muxer.pre_skip()));
        let start = audible.min().unwrap_or_default();
        self.tracks.iter_mut().for_each(|own| own.muxer.share_start(start));
        waiting.iter().try_for_each(|(index, packet)| self.add(*index, packet))
    }

    fn add(&mut self, index: usize, packet: &Packet) -> Result<(), Error> {
        let own = &mut self.tracks[index];
        let target = self.options.target;
        let is_start = packet.keyframe || !own.track.codec.is_video();
        match own.due {
            Some(due) if is_start && packet.pts.saturating_add(TOLERANCE) >= due => {
                own.muxer.end_before_next();
                own.due = Some(if self.options.has_timeline {
                    packet.pts.saturating_add(target)
                } else {
                    // Players work out where each one is, so that a long one doesn't make
                    // the next one late.
                    due.saturating_add(target)
                });
            }
            Some(_) => {}
            None => own.due = Some(packet.pts.saturating_add(target)),
        }
        own.pictures += 1;
        own.first = own.first.min(packet.pts);
        own.last = own.last.max(packet.pts);
        own.muxer.write_packet(packet)?;
        self.collect(index)
    }

    /// Write the segment that a track has made, if there is one.
    fn collect(&mut self, index: usize) -> Result<(), Error> {
        let own = &mut self.tracks[index];
        let mut data = own.output.take();
        if data.is_empty() {
            return Ok(());
        }
        if own.codec.is_none() && own.position == 0 && own.init_bytes == 0 {
            let fragment = data.split_off(setup_length(&data));
            let init = std::mem::replace(&mut data, fragment);
            own.codec = manifest::codec_name(&own.track, &init);
            own.init_bytes = init.len() as u64;
            self.bytes += own.init_bytes;
            let path = self.path.with_file_name(&own.init_name);
            if self.options.is_single_file {
                let create = File::create(&path).and_then(|mut file| {
                    file.write_all(&init)?;
                    Ok(file)
                });
                own.file = Some(create.map_err(|error| failed("write", &path, &error))?);
                own.position = own.init_bytes;
            } else {
                replace_file(&path, &init)?;
            }
        }
        let (start, end, scale) = own.muxer.last_fragment();
        own.scale = scale;
        let number = own.removed + own.segments.len() as u64 + 1;
        let mut segment = Segment {
            name: String::new(),
            start,
            length: end - start,
            offset: own.position,
            bytes: data.len() as u64,
        };
        if let Some(file) = &mut own.file {
            segment.name.clone_from(&own.init_name);
            let path = self.path.with_file_name(&own.init_name);
            file.write_all(&data).map_err(|error| failed("write", &path, &error))?;
            own.position += segment.bytes;
        } else {
            data.splice(..0, SEGMENT_TYPE.iter().copied());
            segment.bytes = data.len() as u64;
            segment.name = file_name(&self.options.media_name, index, number, start)?;
            replace_file(&self.path.with_file_name(&segment.name), &data)?;
        }
        self.bytes += segment.bytes;
        let micros = |ticks: u64| ticks * 1_000_000 / u64::from(scale);
        // The files that it gives back are those that go below.
        own.playlist.add(Listed {
            name: segment.name.clone(),
            init: Some(own.init_name.clone()),
            micros: micros(end) - micros(start),
            bytes: segment.bytes,
            is_discontinuous: false,
            is_independent: true,
        });
        own.segments.push_back(segment);
        if let Some(window) = self.options.window {
            while own.segments.len() > window.max(1) {
                own.old.extend(own.segments.pop_front());
                own.removed += 1;
            }
            while own.old.len() > self.options.extra {
                let Some(old) = own.old.pop_front() else { break };
                let path = self.path.with_file_name(&old.name);
                match std::fs::remove_file(&path) {
                    Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                        return Err(failed("delete", &path, &error));
                    }
                    _ => {}
                }
            }
        }
        // Players can start before all of it is there.
        if self.tracks.iter().all(|own| !own.segments.is_empty()) {
            self.write_lists(false)?;
        }
        Ok(())
    }

    fn write_lists(&self, is_over: bool) -> Result<(), Error> {
        replace_file(&self.path, manifest::text(self, is_over).as_bytes())?;
        if !self.options.has_playlists || (!is_over && self.options.window.is_none()) {
            return Ok(());
        }
        for (index, own) in self.tracks.iter().enumerate() {
            let path = self.path.with_file_name(format!("media_{index}.m3u8"));
            replace_file(&path, own.playlist.text(is_over).as_bytes())?;
        }
        replace_file(&self.path.with_file_name("master.m3u8"), manifest::master(self).as_bytes())
    }

    /// Write the last segments, and the manifest with all of them. Returns how many bytes
    /// the segments have.
    pub fn finalize(mut self) -> Result<u64, Error> {
        if self.waiting.is_some() {
            self.start()?;
        }
        for index in 0..self.tracks.len() {
            self.tracks[index].muxer.flush()?;
            self.collect(index)?;
        }
        // A track without a single packet can't be played, and has no files.
        let is_there: Vec<bool> = self.tracks.iter().map(|own| !own.segments.is_empty()).collect();
        self.sets.iter_mut().for_each(|(_, tracks)| tracks.retain(|&index| is_there[index]));
        self.sets.retain(|(_, tracks)| !tracks.is_empty());
        self.write_lists(true)?;
        Ok(self.bytes)
    }
}

impl Muxer for DashMuxer {
    fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        DashMuxer::write_packet(self, packet)
    }

    /// Nothing can be handed on before a segment is over.
    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        self.about = metadata;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_segments() {
        let name = |pattern: &str| file_name(pattern, 1, 23, 4500).unwrap();
        assert_eq!(name("chunk-stream$RepresentationID$-$Number%05d$.$ext$"), "chunk-stream1-00023.m4s");
        assert_eq!(name("$Time$_$Number$$$.mp4"), "4500_23$.mp4");
        for wrong in ["a$Number", "$Bandwidth$", "$Number%5d$", "$Number%0xd$", "$Number%099d$"] {
            assert!(file_name(wrong, 0, 0, 0).is_err(), "{wrong}");
        }
    }

    #[test]
    fn sets_as_in_ffmpeg() {
        use TrackChoice::{AllPictures, AllSound, Number};
        let sets = AdaptationSet::parse_all("id=0,streams=v id=7,streams=a").unwrap();
        assert_eq!((sets[0].id, &sets[0].tracks), (0, &vec![AllPictures]));
        assert_eq!((sets[1].id, &sets[1].tracks), (7, &vec![AllSound]));
        let sets = AdaptationSet::parse_all("id=2,streams=0,3").unwrap();
        assert_eq!(sets[0].tracks, [Number(0), Number(3)]);
        for wrong in ["", "id=0", "streams=v", "id=x,streams=v", "id=0,streams=s"] {
            assert_eq!(AdaptationSet::parse_all(wrong), None, "{wrong}");
        }
    }
}
