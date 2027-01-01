//! Reading Ogg files (`.ogg`, `.oga`, `.opus`, `.ogv`): RFC 3533 for the
//! container, RFC 7845 for Opus in it, the Vorbis I specification for Vorbis,
//! <https://xiph.org/flac/ogg_mapping.html> for FLAC, and appendix A of the
//! Theora specification for Theora.
//!
//! Pages say where the last packet that ends on them ends, in samples from the
//! start of the stream. The time of every other packet comes from counting the
//! samples in the packets, which their first bytes tell. Of Theora each packet is
//! a picture, and pictures are what positions count. A packet without a byte shows
//! the last picture once more. Such packets are not given out, and time passes.
//!
//! # Several streams
//!
//! Streams at the same time are tracks, or [`OggDemuxer::skipped`] if this crate
//! has no use for them. Files can also have several parts, one after the other,
//! each with streams of its own (*chained* files, such as a recording of a radio
//! station, which starts a new part for each song). The tracks are those of the
//! first part with something to play. In a later part each of them goes on with a
//! stream of the same codec and rate, right after the end of the part before.
//! Pictures may also come at another rate then.
//! There, in front of the others, come its header packets, which take no time:
//! decoders of this crate switch to the new stream with them. Vorbis and Theora
//! have three, Opus has one, an `OpusHead`, and FLAC has what [`super::flac::setup_data`]
//! gives.

pub(crate) mod page;
pub(crate) mod stream;

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Duration;

use bytes::Bytes;

use crate::codec::flac::metadata::MARKER;
use crate::codec::theora;
use crate::media::tags::{comments, language};
use crate::media::{Codec, Metadata, Packet, Track, TrackId, TrackInfo};
use crate::Error;

use super::{flac, no_usable_track, Audible, Demuxer, SkippedKind, SkippedTrack, Source};
use page::{Page, Pages, FIRST};
use stream::{kind_of, nanos_to_time, Placed, Rate, Setup, State, Stream, Timed};

/// Whether `packet` is setup data for the packets after it instead of sound or a
/// picture, as [every part but the first](self) starts with. No other packet looks
/// like it.
pub fn is_setup(codec: Codec, packet: &[u8]) -> bool {
    match codec {
        Codec::Opus => packet.starts_with(b"OpusHead"),
        Codec::Vorbis => packet.first().is_some_and(|first| first & 1 == 1),
        Codec::Flac => packet.starts_with(MARKER),
        Codec::THEORA => theora::is_setup(packet),
        _ => false,
    }
}

/// Reads the sound and pictures of an Ogg file. The whole file is read once in
/// advance, for where its sound ends, and only the page in use is kept.
pub struct OggDemuxer {
    walk: Walk,
    lanes: Vec<Lane>,
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    audible: Vec<Audible>,
    /// What each track's first stream says about itself; see [`Setup`].
    about: Vec<Bytes>,
    /// The part that is read now, the one that the tracks are from, and how many
    /// there are.
    part: usize,
    first_part: usize,
    parts: usize,
    queue: VecDeque<Packet>,
    /// What [`OggDemuxer::note_skipped`] has told.
    noted: HashSet<String>,
}

/// Goes through the streams of a file.
struct Walk {
    pages: Pages,
    /// Those of this part, and their places by serial number.
    streams: Vec<Stream>,
    places: HashMap<u32, usize>,
    /// Whether the first pages of the streams are over.
    has_started: bool,
    /// The first page of the next part.
    next: Option<Page>,
}

enum Found {
    /// Packets of a stream, by its place in [`Walk::streams`].
    Packets(usize, Vec<Placed>),
    /// These streams are over. More of them follow, or nothing.
    End(Vec<Stream>, bool),
}

impl Walk {
    fn new(source: Source) -> Self {
        Walk {
            pages: Pages::new(source),
            streams: Vec::new(),
            places: HashMap::new(),
            has_started: false,
            next: None,
        }
    }

    fn next(&mut self) -> Result<Found, Error> {
        loop {
            let page = match self.next.take() {
                Some(page) => Some(page),
                None => self.pages.next()?,
            };
            let Some(page) = page else {
                return Ok(self.end(false));
            };
            if page.has(FIRST) {
                if self.has_started {
                    self.next = Some(page);
                    return Ok(self.end(true));
                }
                self.places.insert(page.serial, self.streams.len());
                self.streams.push(Stream::new(&page));
            } else if let Some(&place) = self.places.get(&page.serial) {
                self.has_started = true;
                let packets = self.streams[place].take(&page);
                if !packets.is_empty() {
                    return Ok(Found::Packets(place, packets));
                }
            }
        }
    }

    fn end(&mut self, has_more: bool) -> Found {
        self.has_started = false;
        self.places.clear();
        Found::End(std::mem::take(&mut self.streams), has_more)
    }
}

/// A track's way through the parts of the file.
#[derive(Clone)]
struct Lane {
    setup: Setup,
    /// The time of its first packet. Samples are counted from there.
    time: Duration,
    /// The stream it is now on.
    serial: Option<u32>,
    /// Where the sound of this part starts that is heard, and the earliest place
    /// for a packet: what is not heard takes no time in later parts.
    start: i64,
    earliest: i64,
    /// The end of what is heard so far, and whether the packets go on behind it.
    end: i64,
    is_trimmed: bool,
}

impl Lane {
    /// On `stream`, in the first part.
    fn new(serial: u32, sound: &Timed) -> Self {
        let start = sound.start().map_or(0, |start| start.heard.saturating_sub(start.packets));
        Lane {
            setup: sound.setup.clone(),
            time: Duration::ZERO,
            serial: Some(serial),
            start,
            earliest: 0,
            end: start,
            is_trimmed: false,
        }
    }

    fn time_of(&self, sample: i64) -> Duration {
        let samples = u64::try_from(sample).unwrap_or(0);
        self.time.saturating_add(self.setup.rate.time_of(samples))
    }

    /// From here on positions count at this rate.
    fn set_rate(&mut self, rate: Rate) {
        if self.setup.rate != rate {
            self.time = self.time_of(self.start);
            (self.start, self.earliest, self.end) = (0, 0, 0);
            self.setup.rate = rate;
        }
    }

    /// What is heard as long as the end is not known.
    fn audible(&self) -> Audible {
        let from = if self.start > 0 { self.time_of(self.start) } else { Duration::ZERO };
        Audible { from, to: None }
    }

    /// Where in this lane something is that is at `position` in `sound`.
    fn place(&self, sound: &Timed, position: i64) -> i64 {
        let heard = sound.start().map_or(0, |start| start.heard);
        self.start.saturating_add(position.saturating_sub(heard)).max(self.earliest)
    }
}

impl OggDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with the bytes of most packets a slice of it.
    pub fn from_bytes(data: Bytes) -> Result<Self, Error> {
        Self::from_source(data.into())
    }

    /// Read from `source` as the packets are asked for.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        let mut demuxer = OggDemuxer {
            walk: Walk::new(source.clone()),
            lanes: Vec::new(),
            tracks: Vec::new(),
            skipped: Vec::new(),
            audible: Vec::new(),
            about: Vec::new(),
            part: 0,
            first_part: 0,
            parts: 0,
            queue: VecDeque::new(),
            noted: HashSet::new(),
        };
        // The tracks.
        let (mut streams, mut has_more) = demuxer.skip_part()?;
        demuxer.add_tracks(&streams);
        while demuxer.tracks.is_empty() && has_more {
            demuxer.first_part += 1;
            (streams, has_more) = demuxer.skip_part()?;
            demuxer.add_tracks(&streams);
        }
        if demuxer.tracks.is_empty() {
            return Err(match &demuxer.skipped[..] {
                [] => Error::Demux("the file has no whole page of an Ogg stream".into()),
                skipped => no_usable_track(skipped),
            });
        }
        demuxer.audible = demuxer.lanes.iter().map(Lane::audible).collect();
        let lanes = demuxer.lanes.clone();

        // The rest of the file, for the end of their sound.
        demuxer.part = demuxer.first_part;
        demuxer.end_part(&streams);
        while has_more {
            (streams, has_more) = demuxer.skip_part()?;
            demuxer.note_skipped(&streams);
            demuxer.end_part(&streams);
        }
        demuxer.parts = demuxer.part;
        for (audible, lane) in demuxer.audible.iter_mut().zip(&demuxer.lanes) {
            audible.to = lane.is_trimmed.then(|| lane.time_of(lane.end));
        }

        demuxer.walk = Walk::new(source);
        demuxer.lanes = lanes;
        demuxer.part = 0;
        Ok(demuxer)
    }

    /// Goes to the end of this part. Returns its streams, and whether there is
    /// another part.
    fn skip_part(&mut self) -> Result<(Vec<Stream>, bool), Error> {
        loop {
            match self.walk.next()? {
                Found::Packets(place, packets) => self.add_packets(place, packets),
                Found::End(streams, has_more) => return Ok((streams, has_more)),
            }
            self.queue.clear();
        }
    }

    /// The tracks of the first part with sound.
    fn add_tracks(&mut self, streams: &[Stream]) {
        for stream in streams {
            let id = self.next_id();
            match &stream.state {
                State::Timed(sound) => {
                    self.lanes.push(Lane::new(stream.serial, sound));
                    self.about.push(sound.setup.about.clone());
                    self.tracks.push(Track {
                        id: TrackId(id),
                        codec: sound.setup.codec,
                        kind: sound.setup.kind.clone(),
                        extra_data: sound.setup.extra_data.clone(),
                    });
                }
                State::Headers(codec, _) => self.skipped.push(SkippedTrack {
                    id,
                    kind: kind_of(*codec),
                    format: match kind_of(*codec) {
                        SkippedKind::Video => format!("{} (without pictures)", codec.name()),
                        _ => format!("{} (without sound)", codec.name()),
                    },
                }),
                State::Skipped(Some(kind), format) => {
                    self.skipped.push(SkippedTrack { id, kind: *kind, format: format.clone() });
                }
                State::Skipped(None, _) => {}
            }
        }
        // The packet that starts first of all is at 0.
        let nanos = |sound: &Timed| {
            // What isn't heard comes before the time that positions count from.
            let samples = i128::from(sound.start()?.packets) - i128::from(sound.setup.skip);
            let rate = sound.setup.rate;
            let nanos = samples * i128::from(rate.seconds) * 1_000_000_000;
            Some(nanos.div_euclid(rate.count.into()))
        };
        let sounds = streams.iter().filter_map(|stream| match &stream.state {
            State::Timed(sound) => Some(sound),
            _ => None,
        });
        let times: Vec<Option<i128>> = sounds.map(|sound| nanos(sound)).collect();
        let first = times.iter().flatten().min().copied().unwrap_or(0);
        for (lane, time) in self.lanes.iter_mut().zip(times) {
            let time = time.map_or(0, |time| time - first);
            lane.time = nanos_to_time(time.unsigned_abs());
        }
    }

    /// Streams have numbers in the order of their first pages, whether they are
    /// carried or not.
    fn next_id(&self) -> u32 {
        (self.tracks.len() + self.skipped.len()) as u32 + 1
    }

    /// What a later part has that no track can go on with. Each format is told
    /// once.
    fn note_skipped(&mut self, streams: &[Stream]) {
        for stream in streams {
            let (kind, format) = match &stream.state {
                State::Timed(sound) => {
                    let has_lane = |lane: &Lane| lane.serial == Some(stream.serial);
                    if sound.start().is_none() || self.lanes.iter().any(has_lane) {
                        continue;
                    }
                    let what = sound.setup.describe();
                    (kind_of(sound.setup.codec), format!("{what} in a later part"))
                }
                State::Skipped(Some(kind), format) => (*kind, format.clone()),
                _ => continue,
            };
            if !self.noted.contains(&format) {
                self.noted.insert(format.clone());
                let id = self.next_id();
                self.skipped.push(SkippedTrack { id, kind, format });
            }
        }
    }

    /// Moves the tracks on to the next part, which starts when the last of them
    /// ends.
    fn end_part(&mut self, streams: &[Stream]) {
        self.part += 1;
        for lane in &mut self.lanes {
            let serial = lane.serial.take();
            let stream = streams.iter().rfind(|stream| Some(stream.serial) == serial);
            if let Some(State::Timed(sound)) = stream.map(|stream| &stream.state) {
                if sound.start().is_some() {
                    lane.end = lane.place(sound, sound.end()).max(lane.start);
                    lane.is_trimmed = sound.is_trimmed();
                }
            }
        }
        let ends = self.lanes.iter().map(|lane| lane.time_of(lane.end));
        let end = ends.max().unwrap_or_default();
        for lane in &mut self.lanes {
            // The one that ends last goes on where it is, without rounding.
            lane.start = if lane.time_of(lane.end) == end {
                lane.end
            } else {
                lane.setup.rate.count_in(end - lane.time)
            };
            lane.earliest = lane.start;
        }
    }

    /// Queues packets that were found.
    fn add_packets(&mut self, place: usize, packets: Vec<Placed>) {
        let stream = &self.walk.streams[place];
        let State::Timed(sound) = &stream.state else {
            return;
        };
        let lanes = &mut self.lanes;
        let mut number = lanes.iter().position(|lane| lane.serial == Some(stream.serial));
        let mut headers = Vec::new();
        if number.is_none() {
            // The start of a stream in a later part.
            number = lanes.iter().position(|lane| {
                lane.serial.is_none()
                    && lane.setup.codec == sound.setup.codec
                    && (lane.setup.rate == sound.setup.rate || lane.setup.codec.is_video())
            });
            headers = sound.setup.packets();
        }
        let Some(number) = number else {
            return;
        };
        let lane = &mut lanes[number];
        lane.serial = Some(stream.serial);
        lane.set_rate(sound.setup.rate);
        let track = self.tracks[number].id;
        let packet = |sample, data: Bytes| Packet {
            track,
            pts: lane.time_of(sample),
            keyframe: lane.setup.codec != Codec::THEORA || theora::is_key_frame(&data) == Some(true),
            data,
        };
        self.queue.extend(headers.into_iter().map(|header| packet(lane.start, header)));
        // What comes behind the end is in the way of the next part. Behind the
        // last one, readers may want to see it.
        let is_last = self.part + 1 == self.parts;
        let end = if is_last || !sound.is_trimmed() { i64::MAX } else { sound.end() };
        let packets = packets.into_iter().filter(|placed| placed.start < end && !placed.data.is_empty());
        self.queue.extend(packets.map(|placed| packet(lane.place(sound, placed.start), placed.data)));
    }
}

impl Demuxer for OggDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        loop {
            if let Some(packet) = self.queue.pop_front() {
                return Ok(Some(packet));
            }
            if self.part == self.parts {
                return Ok(None);
            }
            match self.walk.next()? {
                Found::Packets(place, packets) => self.add_packets(place, packets),
                Found::End(streams, _) if self.part >= self.first_part => self.end_part(&streams),
                Found::End(..) => self.part += 1,
            }
        }
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn audible(&self, track: TrackId) -> Audible {
        let number = self.tracks.iter().position(|other| other.id == track);
        number.map_or(Audible::ALL, |number| self.audible[number])
    }

    /// The comments of the first track stand for the whole file. Of the others
    /// only the title and the language are read.
    fn metadata(&mut self) -> Result<Metadata, Error> {
        let mut all = self.tracks.iter().zip(&self.about).map(|(track, about)| {
            let Audible { from, to } = self.audible(track.id);
            let end = to.map(|to| to.saturating_sub(from));
            let about = match track.codec {
                Codec::Flac => flac::read_about(about, end),
                _ => comments::read(about, end),
            };
            about.later(from)
        });
        let mut first = all.next().unwrap_or_default();
        let others: Vec<Metadata> = all.collect();
        let info = |about: &Metadata| TrackInfo {
            title: about.tags.get("title").filter(|_| !others.is_empty()).map(str::to_string),
            language: about.tags.get("language").and_then(language::read),
            ..TrackInfo::default()
        };
        first.tracks = std::iter::once(&first).chain(&others).map(info).collect();
        Ok(first)
    }
}
