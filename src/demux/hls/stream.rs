//! One media playlist of a stream: its segments, read as one file.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Duration;

use bytes::Bytes;

use crate::audio::{decoded_rate, packet_frames};
use crate::demux::ts::packets::is_transport_stream;
use crate::demux::{
    id3v2_length, Ac3Demuxer, AdtsDemuxer, Audible, Demuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer,
    SkippedTrack, Source, TsDemuxer,
};
use crate::media::time::mpegts_pts_to_duration;
use crate::media::{Codec, Packet, Track, TrackId, TrackInfo};
use crate::mux::ts::nal::ParameterSets;
use crate::mux::ts::packet::CLOCK_BITS;
use crate::mux::ts::track::Framing;
use crate::probe::{self, Container};
use crate::Error;

use super::files::{is_matroska, is_mp4, Files};
use super::playlist::Segment;

/// How far the playlist's lengths may be from those of the packets before they
/// are not believed: many round them to whole seconds.
const TOLERANCE: f64 = 0.05;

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

/// A time on the clock that all playlists of a stream have in common.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ClockTime {
    pub(super) time: Duration,
    /// It is the clock of a transport stream, which starts again every 26.5 hours.
    pub(super) starts_again: bool,
}

impl ClockTime {
    /// How much later this is than `other`, in nanoseconds.
    pub(super) fn since(self, other: ClockTime) -> i128 {
        let apart = self.time.as_nanos() as i128 - other.time.as_nanos() as i128;
        if !(self.starts_again || other.starts_again) {
            return apart;
        }
        let round = mpegts_pts_to_duration(1 << CLOCK_BITS).as_nanos() as i128;
        (apart + round / 2).rem_euclid(round) - round / 2
    }

    /// What the clock showed this much earlier.
    pub(super) fn earlier(self, by: Duration) -> ClockTime {
        let round = mpegts_pts_to_duration(if self.starts_again { 1 << CLOCK_BITS } else { 0 });
        let time = if self.time < by { self.time + round } else { self.time };
        ClockTime {
            time: time.saturating_sub(by),
            ..self
        }
    }
}

/// A media playlist, or a stream of a DASH manifest, that is read.
pub(super) struct Stream {
    /// The folder of the playlist.
    base: PathBuf,
    groups: VecDeque<Group>,
    reader: Reader,
    pub(super) tracks: Vec<Track>,
    pub(super) skipped: Vec<SkippedTrack>,
    pub(super) audible: Vec<(TrackId, Audible)>,
    /// What the segments say about the tracks, and then about what is skipped.
    pub(super) infos: Vec<TrackInfo>,
    progress: Vec<Progress>,
    /// The time that the playlist's lengths are counted from: that of the
    /// first picture, or of the first sound if there are none.
    zero: Duration,
    /// What the clock shows at time 0, if that is known.
    pub(super) start: Option<ClockTime>,
}

impl Stream {
    /// Read the `segments` of a playlist in the folder `base`. The numbers of
    /// its tracks are larger than `above`.
    pub(super) fn open(
        files: &Files,
        base: PathBuf,
        segments: Vec<Segment>,
        above: u32,
    ) -> Result<Self, Error> {
        let mut groups = grouped(segments);
        let first =
            groups.pop_front().ok_or_else(|| Error::Demux("an empty playlist".into()))?;
        let (mut demuxer, clock) = open_group(files, &base, &first)?;
        let above = |id: TrackId| TrackId(id.0.saturating_add(above));
        let mut tracks = demuxer.tracks().to_vec();
        let mut places = Vec::new();
        let mut audible = Vec::new();
        for track in &mut tracks {
            let id = track.id;
            track.id = above(id);
            audible.push((track.id, demuxer.audible(id)));
            places.push(Place {
                id,
                track: Some(track.id),
                sets: None,
            });
        }
        let mut skipped = demuxer.skipped().to_vec();
        for track in &mut skipped {
            track.id = above(TrackId(track.id)).0;
        }
        // A stream without names is still a stream.
        let mut infos = demuxer.metadata().unwrap_or_default().tracks;
        infos.resize(tracks.len() + skipped.len(), TrackInfo::default());
        let is_only = groups.is_empty();
        let mut stream = Stream {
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
            infos,
            zero: Duration::ZERO,
            start: None,
        };
        // Segments from the middle of a stream have the times they had there.
        let seen = stream.look_ahead(|seen, tracks| {
            tracks.iter().all(|track| seen.iter().any(|packet| packet.track == track.id))
        })?;
        let start = seen.unwrap_or_default();
        stream.start = clock.map(|clock| ClockTime {
            time: clock.time + start,
            ..clock
        });
        stream.reader.offset = -(start.as_nanos() as i128);
        stream.zero = stream.first_of_lead().unwrap_or_default().saturating_sub(start);
        for (_, audible) in &mut stream.audible {
            audible.from = audible.from.saturating_sub(start);
            // Padding at the end of the first group is in the middle.
            audible.to = audible.to.filter(|_| is_only).map(|to| to.saturating_sub(start));
        }
        Ok(stream)
    }

    /// The highest number of its tracks, or `above` if it has none.
    pub(super) fn highest_id(&self, above: u32) -> u32 {
        let skipped = self.skipped.iter().map(|track| track.id);
        self.tracks.iter().map(|track| track.id.0).chain(skipped).fold(above, u32::max)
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

    fn open_next(&mut self, files: &Files, group: &Group) -> Result<(), Error> {
        let (demuxer, _) = open_group(files, &self.base, group)?;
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

    /// The next packet, whose times count from the first one of this playlist.
    pub(super) fn read_packet(&mut self, files: &Files) -> Result<Option<Packet>, Error> {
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
            self.open_next(files, &group)?;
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

/// The clock of files whose times are those of the stream.
const FROM_ZERO: ClockTime = ClockTime {
    time: Duration::ZERO,
    starts_again: false,
};

/// A reader for a group that is one whole file, which may be large and isn't read into
/// memory. `None` if it is anything else.
fn open_whole(files: &Files, base: &Path, group: &Group) -> Result<Option<Box<dyn Demuxer>>, Error> {
    let [Segment { resource, init: None, .. }] = &group.segments[..] else {
        return Ok(None);
    };
    if resource.range.is_some() || resource.key.is_some() {
        return Ok(None);
    }
    let (path, start) = files.begin(base, &resource.uri)?;
    Ok(if is_mp4(&start) {
        Some(Box::new(Mp4Demuxer::from_source(Source::open(&path)?)?))
    } else if is_matroska(&start) {
        Some(Box::new(MkvDemuxer::from_source(Source::open(&path)?)?))
    } else {
        None
    })
}

/// A reader for the segments of a group, and what the clock shows when that says 0.
fn open_group(
    files: &Files,
    base: &Path,
    group: &Group,
) -> Result<(Box<dyn Demuxer>, Option<ClockTime>), Error> {
    if let Some(demuxer) = open_whole(files, base, group)? {
        return Ok((demuxer, Some(FROM_ZERO)));
    }
    let mut data = Vec::new();
    let mut parts = Vec::new();
    if let Some(init) = &group.segments[0].init {
        data = files.read(base, init, group.segments[0].number, true)?;
    }
    let mut bare = None;
    for segment in &group.segments {
        let start = data.len();
        let mut more = files.read(base, &segment.resource, segment.number, false)?;
        if start == 0 {
            bare = BareSound::of(&more);
        }
        if bare.is_some() {
            // Each starts with a tag that tells the time.
            more.drain(..id3v2_length(&more));
        }
        if start == 0 {
            data = more;
        } else {
            data.append(&mut more);
        }
        parts.push(start..data.len());
    }
    if let Some(bare) = bare {
        let data = data.into();
        let demuxer: Box<dyn Demuxer> = match bare.container {
            Container::Adts => Box::new(AdtsDemuxer::from_bytes(data)?),
            Container::Ac3 => Box::new(Ac3Demuxer::from_bytes(data)?),
            _ => Box::new(MpegAudioDemuxer::from_bytes(data)?),
        };
        return Ok((demuxer, bare.start));
    }
    let first = &data[parts[0].clone()];
    if is_mp4(first) {
        return Ok((Box::new(Mp4Demuxer::from_bytes(data.into())?), Some(FROM_ZERO)));
    }
    // The setup data has the header, and the segments have none.
    if is_matroska(&data) {
        return Ok((Box::new(MkvDemuxer::from_bytes(data.into())?), Some(FROM_ZERO)));
    }
    if first.first() == Some(&0x47) || is_transport_stream(first) {
        let demuxer = TsDemuxer::from_parts(Bytes::from(data).into(), &parts)?;
        let start = ClockTime {
            time: demuxer.start_time(),
            starts_again: true,
        };
        return Ok((Box::new(demuxer), Some(start)));
    }
    Err(Error::Demux(format!(
        "the segment {:?} is neither an MPEG transport stream, nor a fragmented MP4, nor WebM, nor \
         sound in AAC, MP3 or AC-3",
        group.segments[0].resource.uri
    )))
}

/// Segments that are nothing but frames of sound: RFC 8216, 3.4.
struct BareSound {
    container: Container,
    start: Option<ClockTime>,
}

impl BareSound {
    /// `None` if `segment` is something else.
    fn of(segment: &[u8]) -> Option<Self> {
        /// The owner of the private frame in the ID3 tag that has the time of the
        /// first sample, in 33 bits as a transport stream has it.
        const OWNER: &[u8] = b"com.apple.streaming.transportStreamTimestamp\0";
        let (tag, sound) = segment.split_at(id3v2_length(segment));
        if is_mp4(sound) || sound.first() == Some(&0x47) {
            return None;
        }
        let container = probe::probe(sound, None).ok()?;
        if !matches!(container, Container::Adts | Container::Ac3 | Container::Mp3) {
            return None;
        }
        let owner = tag.windows(OWNER.len()).position(|part| part == OWNER);
        let ticks = owner.and_then(|at| tag[at + OWNER.len()..].first_chunk::<8>());
        let start = ticks.map(|&ticks| ClockTime {
            time: mpegts_pts_to_duration(u64::from_be_bytes(ticks) & ((1 << CLOCK_BITS) - 1)),
            starts_again: true,
        });
        Some(BareSound { container, start })
    }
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
