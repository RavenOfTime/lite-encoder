//! Reading an MPEG transport stream (`.ts`, `.m2ts`): ISO/IEC 13818-1.
//!
//! [`TsDemuxer`] reads the pictures (H.264, H.265, MPEG-1, MPEG-2) and the sound (AAC in ADTS
//! frames, MP3, MP2, Opus, AC-3, E-AC-3) of one program, the first that has
//! any. Whatever else is in it is listed by [`Demuxer::skipped`].
//!
//! Transport streams are made for recording from the air, so a file may start
//! and end anywhere, and pieces may be missing. What was hit by that is left
//! out, and so is every picture that can't be decoded without it, up to the
//! next key picture. [`TsDemuxer::losses`] tells how much that was.
//!
//! Times start at 0 with the first picture or sound. They go on when the
//! stream's 33-bit clock starts again, and when it jumps.
//!
//! Packets hold a whole frame each: pictures as Annex B, just as they are in
//! the stream, and sound without its ADTS or Opus control header.

mod clock;
mod dts;
pub(super) mod mpeg;
pub(crate) mod packets;
pub(super) mod pes;
pub(super) mod sound;
pub(super) mod tables;
mod video;

use std::collections::VecDeque;
use std::ops::Range;
use std::time::Duration;

use bytes::Bytes;

use crate::audio::frames_to_time;
use crate::codec::h264::annexb::{sps_colour, sps_dimensions, sps_pixel_aspect};
use crate::codec::h265::info as hevc_info;
use crate::codec::mpeg4::stream as mpeg4;
use crate::media::time::mpegts_pts_to_duration;
use crate::media::{
    Codec, Display, Metadata, Packet, Rotation, Track, TrackId, TrackInfo, TrackKind,
};
use crate::Error;

use super::{no_usable_track, Audible, Demuxer, SkippedTrack, Source};
use clock::Clock;
use packets::{Counter, Cursor, Follows, TsPacket};
use pes::{Gatherer, Pes};
use sound::{Description, Frames, Kind, Opus, Time};
use tables::{Directory, Format, Listed, Program};
use video::{Stamp, Traits, Video};

/// What is missing from a transport stream, or damaged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Losses {
    /// Transport packets that never came, as far as the counters tell, which
    /// start again after 16.
    pub packets: u64,
    /// Bytes that belong to no transport packet.
    pub bytes: u64,
    /// Pictures that were left out: those that were hit, and those that can't
    /// be decoded because an earlier picture is missing. That includes the
    /// ones in front of the first key picture.
    pub pictures: u64,
    /// Frames of sound that are missing, as far as the times tell.
    pub sound_frames: u64,
}

/// How the packets of a stream are read.
pub(super) enum Reader {
    Video(Box<Video>),
    Mpeg(Box<mpeg::Pictures>),
    /// Only in programme streams.
    Lpcm(super::ps::Lpcm),
    Frames(Frames),
    Opus(Opus),
}

/// A stream of the program, and what of it is on the way.
pub(super) struct Stream {
    pid: u16,
    until: usize,
    reader: Reader,
    counter: Counter,
    gatherer: Gatherer,
}

impl Stream {
    fn new(listed: &Listed, reader: Reader) -> Self {
        Stream {
            pid: listed.pid,
            until: listed.until,
            reader,
            counter: Counter::default(),
            gatherer: Gatherer::default(),
        }
    }
}

/// A packet for a track, by the track's place in the list of streams.
pub(super) struct Ready {
    stream: usize,
    time: Time,
    keyframe: bool,
    data: Bytes,
}

/// Goes through the stream once.
struct Machine {
    source: Source,
    /// What to read, one after the other. Between two parts the packets may
    /// count from anywhere, and nothing is lost.
    parts: VecDeque<Range<usize>>,
    cursor: Cursor,
    state: State,
}

/// What the packets so far have left behind.
pub(super) struct State {
    streams: Vec<Stream>,
    clock_pids: Vec<u16>,
    pub(super) clock: Clock,
    pub(super) losses: Losses,
}

/// Goes through a stream of whichever kind.
pub(super) trait Walk {
    /// Take the next packet. `false` when there is none.
    fn step(&mut self, ready: &mut VecDeque<Ready>) -> Result<bool, Error>;

    fn state(&self) -> &State;

    fn into_state(self) -> State;
}

impl Machine {
    fn new(
        source: Source,
        parts: &[Range<usize>],
        program: &Program,
        readers: Vec<Reader>,
    ) -> Self {
        let mut parts: VecDeque<_> = parts.iter().cloned().collect();
        Machine {
            cursor: Cursor::new(&source, parts.pop_front().unwrap_or(0..0)),
            source,
            parts,
            state: State::new(program, readers),
        }
    }

    /// Read `source` in place of its first bytes, which is all there was when
    /// this was made. Nothing has been read yet.
    fn go_on(&mut self, source: Source) {
        let end = usize::try_from(source.len()).unwrap_or(usize::MAX / 2);
        self.cursor = Cursor::new(&source, 0..end);
        self.source = source;
    }

}

impl Walk for Machine {
    fn state(&self) -> &State {
        &self.state
    }

    fn into_state(self) -> State {
        self.state
    }

    fn step(&mut self, ready: &mut VecDeque<Ready>) -> Result<bool, Error> {
        if let Some((at, packet)) = self.cursor.next()? {
            self.state.take(at, &packet, self.cursor.payload(at, &packet), ready);
            return Ok(true);
        }
        self.state.finish_part(std::mem::take(&mut self.cursor.skipped), ready);
        let Some(part) = self.parts.pop_front() else {
            self.state.finish(ready);
            return Ok(false);
        };
        self.cursor = Cursor::new(&self.source, part);
        Ok(true)
    }
}

impl State {
    /// For the streams of `program` that can be read, each with its reader.
    pub(super) fn new(program: &Program, readers: Vec<Reader>) -> Self {
        let known = program.streams.iter().filter(|stream| stream.format.is_known());
        let streams: Vec<Stream> =
            known.zip(readers).map(|(listed, reader)| Stream::new(listed, reader)).collect();
        State {
            clock: Clock::new(streams.len()),
            streams,
            clock_pids: program.clock_pids.clone(),
            losses: Losses::default(),
        }
    }

    /// The place of a stream among those that are read.
    pub(super) fn index(&self, pid: u16) -> Option<usize> {
        self.streams.iter().position(|stream| stream.pid == pid)
    }

    /// Nothing more comes.
    pub(super) fn finish(&mut self, ready: &mut VecDeque<Ready>) {
        for index in 0..self.streams.len() {
            self.finish_stream(index, ready);
        }
    }

    /// Take the packet at `at`.
    fn take(&mut self, at: usize, packet: &TsPacket, payload: &[u8], ready: &mut VecDeque<Ready>) {
        if let Some(pcr) = packet.pcr {
            if self.clock_pids.contains(&packet.pid) {
                self.clock.tick(pcr, packet.is_discontinuous);
            }
        }
        if payload.is_empty() {
            return;
        }
        let index = self.streams.iter().position(|stream| stream.pid == packet.pid);
        let Some(index) = index.filter(|&index| at < self.streams[index].until) else {
            return;
        };
        let stream = &mut self.streams[index];
        match stream.counter.follow(packet, payload) {
            Follows::Directly => {}
            Follows::Again => return,
            Follows::After(missing) => {
                self.losses.packets += u64::from(missing);
                stream.gatherer.gap();
            }
        }
        if packet.is_scrambled {
            stream.gatherer.gap();
            return;
        }
        if packet.starts_unit {
            self.finish_pes(index, ready);
            self.streams[index].gatherer.start();
        }
        let stream = &mut self.streams[index];
        stream.gatherer.push(payload, packet.is_filled_up);
        // Sound says how long its packets are. Pictures wait for the next.
        if !matches!(stream.reader, Reader::Video(_) | Reader::Mpeg(_)) && stream.gatherer.is_complete() {
            self.finish_pes(index, ready);
        }
    }

    /// At the end of a part, in which `skipped` bytes belonged to no packet.
    fn finish_part(&mut self, skipped: u64, ready: &mut VecDeque<Ready>) {
        for index in 0..self.streams.len() {
            self.finish_pes(index, ready);
            self.streams[index].counter.reset();
        }
        self.losses.bytes += skipped;
    }

    fn finish_pes(&mut self, index: usize, ready: &mut VecDeque<Ready>) {
        if let Some(pes) = self.streams[index].gatherer.take() {
            self.read(index, pes, ready);
        }
    }

    /// Turn a PES packet into packets.
    pub(super) fn read(&mut self, index: usize, pes: Pes, ready: &mut VecDeque<Ready>) {
        let place = |clock: &mut Clock, stamp| clock.place(index, stamp);
        let mut frames = Vec::new();
        let picture_stamp = |clock: &mut Clock, pes: &Pes| {
            pes.pts.or(pes.dts).map(|pts| {
                let raw = pes.dts.unwrap_or(pts);
                let dts = place(clock, raw);
                // How long the picture is kept, which is not long.
                let kept = (pts - raw) & ((1 << crate::mux::ts::packet::CLOCK_BITS) - 1);
                let is_possible = kept <= 10 * crate::mux::ts::timing::CLOCK;
                Stamp {
                    pts: dts + if is_possible { kept } else { 0 },
                    dts,
                }
            })
        };
        let end = match &mut self.streams[index].reader {
            Reader::Mpeg(pictures) => {
                let stamp = picture_stamp(&mut self.clock, &pes);
                let mut units = Vec::new();
                pictures.push(pes, stamp, &mut units);
                push_mpeg_pictures(index, units, ready);
                return;
            }
            Reader::Video(video) => {
                let stamp = picture_stamp(&mut self.clock, &pes);
                let mut units = Vec::new();
                video.push(pes, stamp, &mut units);
                push_pictures(index, units, ready);
                return;
            }
            Reader::Lpcm(reader) => {
                let stamp = pes.pts.map(|pts| place(&mut self.clock, pts));
                reader.push(pes, stamp, &mut frames);
                reader.end()
            }
            Reader::Frames(reader) => {
                let stamp = pes.pts.map(|pts| place(&mut self.clock, pts));
                reader.push(pes, stamp, &mut frames);
                reader.end()
            }
            Reader::Opus(reader) => {
                let stamp = pes.pts.map(|pts| place(&mut self.clock, pts));
                reader.push(pes, stamp, &mut frames);
                reader.end()
            }
        };
        if let Some(end) = end {
            self.clock.set_end(index, end);
        }
        push_sound(index, frames, ready);
    }

    /// Nothing more comes for this stream.
    fn finish_stream(&mut self, index: usize, ready: &mut VecDeque<Ready>) {
        let stream = &mut self.streams[index];
        match &mut stream.reader {
            Reader::Mpeg(pictures) => {
                let mut units = Vec::new();
                pictures.finish(&mut units);
                push_mpeg_pictures(index, units, ready);
                self.losses.pictures += pictures.lost();
            }
            Reader::Video(video) => {
                let mut units = Vec::new();
                video.finish(&mut units);
                push_pictures(index, units, ready);
                self.losses.pictures += video.lost();
            }
            Reader::Frames(reader) => {
                let mut frames = Vec::new();
                reader.finish(&mut frames);
                self.losses.sound_frames += reader.lost();
                push_sound(index, frames, ready);
            }
            Reader::Opus(reader) => self.losses.sound_frames += reader.lost(),
            Reader::Lpcm(_) => {}
        }
    }
}

fn push_sound(stream: usize, frames: Vec<sound::Frame>, ready: &mut VecDeque<Ready>) {
    ready.extend(frames.into_iter().map(|frame| Ready {
        stream,
        time: frame.time,
        keyframe: true,
        data: frame.data,
    }));
}

fn push_pictures(stream: usize, units: Vec<video::Unit>, ready: &mut VecDeque<Ready>) {
    ready.extend(units.into_iter().filter_map(|unit| {
        Some(Ready {
            stream,
            time: Time {
                ticks: unit.stamp?.pts,
                samples: 0,
            },
            keyframe: unit.is_key,
            data: unit.data,
        })
    }));
}

fn push_mpeg_pictures(stream: usize, units: Vec<mpeg::Picture>, ready: &mut VecDeque<Ready>) {
    ready.extend(units.into_iter().map(|unit| Ready {
        stream,
        time: Time { ticks: unit.pts, samples: 0 },
        keyframe: unit.is_key,
        data: unit.data,
    }));
}

/// What going through the whole stream once tells about each part of it.
pub(super) struct Survey {
    streams: Vec<Stream>,
    losses: Losses,
    /// The first time of each stream, in the order they are shown.
    starts: Vec<Option<i64>>,
}

/// Reads an MPEG transport stream. See the [module documentation](self).
pub struct TsDemuxer {
    machine: Machine,
    inner: Programme,
}

/// The tracks of a programme, and what turns its units into packets.
pub(super) struct Programme {
    ready: VecDeque<Ready>,
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    /// For each stream the machine reads: its place in `tracks`, and the rate
    /// its samples are counted in.
    places: Vec<Option<(usize, u32)>>,
    pids: Vec<u16>,
    /// Of each stream of the program. Tracks are numbered by their place there.
    languages: Vec<Option<String>>,
    audible: Vec<Audible>,
    start: i64,
    losses: Losses,
}

impl TsDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(Bytes::copy_from_slice(data))
    }

    /// Read from `data` without copying all of it.
    pub fn from_bytes(data: Bytes) -> Result<Self, Error> {
        Self::from_source(data.into())
    }

    /// Read from `source` as packets are asked for. Before that it goes
    /// through all of it, more than once: only the whole stream tells what is
    /// in it, when it starts and what is missing. For a [`Pipe`](super::Pipe)
    /// what has come so far has to do.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        if let Some(start) = source.start_of_pipe() {
            let mut demuxer = Self::from_source(start)?;
            demuxer.machine.go_on(source);
            return Ok(demuxer);
        }
        let length = usize::try_from(source.len())
            .map_err(|_| Error::Demux("the file is too large for this computer".into()))?;
        let whole = 0..length;
        Self::from_parts(source, &[whole])
    }

    /// Read `parts` of `source`, which follow each other without a loss, though
    /// each may count its packets anew: segments of an HLS stream.
    pub(crate) fn from_parts(source: Source, parts: &[Range<usize>]) -> Result<Self, Error> {
        let program = find_program(&source, parts)?;
        let survey = survey(&program, |readers| {
            Machine::new(source.clone(), parts, &program, readers)
        })?;
        let (inner, readers) = Programme::new(&program, survey)?;
        Ok(TsDemuxer { machine: Machine::new(source, parts, &program, readers), inner })
    }

    /// What is missing from the whole file, or damaged. It is known from the
    /// start on, for a [`Pipe`](super::Pipe) only for what had come by then.
    pub fn losses(&self) -> Losses {
        self.inner.losses
    }

    /// What the stream's own clock says at time 0.
    pub fn start_time(&self) -> Duration {
        mpegts_pts_to_duration(self.inner.start_ticks())
    }

    /// The PID of a track.
    pub fn pid(&self, track: TrackId) -> Option<u16> {
        let index = self.inner.tracks.iter().position(|other| other.id == track)?;
        self.inner.pids.get(index).copied()
    }
}

impl Programme {
    /// The tracks of `program` after a first look at all of it, and the readers
    /// for the second one.
    pub(super) fn new(program: &Program, survey: Survey) -> Result<(Self, Vec<Reader>), Error> {
        let mut tracks = Vec::new();
        let mut skipped = Vec::new();
        let mut places = Vec::new();
        let mut pids = Vec::new();
        let mut audible = Vec::new();
        let mut readers = Vec::new();
        let mut read = survey.streams.into_iter().zip(survey.starts);
        for (id, listed) in (1..).zip(&program.streams) {
            let mut skip = |format: String| {
                skipped.push(SkippedTrack {
                    id,
                    kind: listed.format.kind(),
                    format,
                });
            };
            let next = if listed.format.is_known() { read.next() } else { None };
            let Some((stream, start)) = next else {
                skip(listed.format.name());
                continue;
            };
            let described = describe(&listed.format, &stream.reader);
            let described = described.and_then(|track| match start {
                Some(start) => Ok((track, start)),
                None if listed.has_data => Err(format!("damaged {}", listed.format.name())),
                None => Err(format!("{} without any data", listed.format.name())),
            });
            readers.push(stream.reader.renewed());
            match described {
                Ok((track, start)) => {
                    let rate = match track.kind {
                        _ if track.codec == Codec::Opus => Opus::RATE,
                        TrackKind::Audio { sample_rate, .. } => sample_rate,
                        TrackKind::Video { .. } => 1,
                    };
                    places.push(Some((tracks.len(), rate)));
                    audible.push((start, stream.reader));
                    pids.push(listed.pid);
                    tracks.push(Track {
                        id: TrackId(id),
                        ..track
                    });
                }
                Err(why) => {
                    places.push(None);
                    skip(why);
                }
            }
        }
        if tracks.is_empty() {
            return Err(no_usable_track(&skipped));
        }
        let start = audible.iter().map(|&(start, _)| start).min().unwrap_or(0);
        let audible = audible.iter().map(|(first, reader)| reader.audible(first - start)).collect();
        let programme = Programme {
            ready: VecDeque::new(),
            tracks,
            skipped,
            places,
            pids,
            languages: program.streams.iter().map(|listed| listed.language.clone()).collect(),
            audible,
            start,
            losses: survey.losses,
        };
        Ok((programme, readers))
    }

    /// The next packet that is ready.
    fn next(&mut self) -> Option<Packet> {
        while let Some(packet) = self.ready.pop_front() {
            let Some((track, rate)) = self.places[packet.stream] else {
                continue;
            };
            let Time { ticks, samples } = packet.time;
            let ticks = mpegts_pts_to_duration((ticks - self.start).max(0) as u64);
            let offset = frames_to_time(samples.unsigned_abs(), rate);
            let pts = if samples < 0 {
                ticks.saturating_sub(offset)
            } else {
                ticks + offset
            };
            return Some(Packet {
                track: self.tracks[track].id,
                pts,
                keyframe: packet.keyframe,
                data: packet.data,
            });
        }
        None
    }

    /// The next packet of a stream that `machine` goes through.
    pub(super) fn read_packet(&mut self, machine: &mut impl Walk) -> Result<Option<Packet>, Error> {
        loop {
            if let Some(packet) = self.next() {
                return Ok(Some(packet));
            }
            if !machine.step(&mut self.ready)? && self.ready.is_empty() {
                return Ok(None);
            }
        }
    }

    pub(super) fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    pub(super) fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    /// What the stream's own clock says at time 0.
    pub(super) fn start_ticks(&self) -> u64 {
        (self.start & ((1 << crate::mux::ts::packet::CLOCK_BITS) - 1)) as u64
    }

    pub(super) fn losses(&self) -> Losses {
        self.losses
    }

    pub(super) fn metadata(&self) -> Metadata {
        let tracks = self.tracks.iter().map(|track| track.id.0);
        let ids = tracks.chain(self.skipped.iter().map(|track| track.id));
        let languages = ids.map(|id| self.languages.get(id as usize - 1).cloned().flatten());
        let tracks = languages.map(|language| TrackInfo { language, ..TrackInfo::default() });
        Metadata { tracks: tracks.collect(), ..Metadata::default() }
    }

    pub(super) fn audible(&self, track: TrackId) -> Audible {
        let index = self.tracks.iter().position(|other| other.id == track);
        index.map_or(Audible::ALL, |index| self.audible[index])
    }
}

/// A look at every packet's header, and at the tables.
fn find_program(source: &Source, parts: &[Range<usize>]) -> Result<Program, Error> {
    let mut directory = Directory::default();
    let mut has_packets = false;
    for part in parts {
        let mut cursor = Cursor::new(source, part.clone());
        while let Some((at, packet)) = cursor.next()? {
            has_packets = true;
            directory.push(at, &packet, cursor.payload(at, &packet));
        }
    }
    if !has_packets {
        return Err(Error::Demux("no MPEG transport stream packets found".into()));
    }
    let mut program = directory.program().ok_or_else(|| {
        Error::Demux("the transport stream doesn't say what is in it (no program map table)".into())
    })?;
    for stream in &mut program.streams {
        if matches!(stream.format, Format::Unnamed(_)) {
            if let Some(format) = recognise(source, parts, stream.pid)? {
                stream.format = format;
            }
        }
    }
    Ok(program)
}

/// What a stream holds that the tables have no name for. Some writers of
/// `.m2ts` files put sound under a type that only means private data.
fn recognise(
    source: &Source,
    parts: &[Range<usize>],
    pid: u16,
) -> Result<Option<Format>, Error> {
    // Three frames of the longest kind.
    const ENOUGH: usize = 3 * 8192;
    let mut found = Vec::new();
    let mut gatherer = Gatherer::default();
    for part in parts {
        let mut cursor = Cursor::new(source, part.clone());
        while let Some((at, packet)) = cursor.next()? {
            let payload = cursor.payload(at, &packet);
            if packet.pid != pid || payload.is_empty() || packet.is_scrambled {
                continue;
            }
            if packet.starts_unit {
                if let Some(pes) = gatherer.take() {
                    found.extend_from_slice(&pes.data);
                }
                gatherer.start();
            }
            gatherer.push(payload, packet.is_filled_up);
            if found.len() > ENOUGH {
                break;
            }
        }
    }
    if let Some(pes) = gatherer.take() {
        found.extend_from_slice(&pes.data);
    }
    Ok(sound::recognise(&found).map(|kind| match kind {
        Kind::Adts => Format::Adts,
        Kind::Mpeg => Format::MpegAudio,
        Kind::Ac3 => Format::Ac3,
        Kind::Dts => Format::Dts,
    }))
}

/// Go through the whole stream to find out about each part of it, with what
/// `walk` makes for a set of readers.
pub(super) fn survey<W: Walk>(
    program: &Program,
    walk: impl Fn(Vec<Reader>) -> W,
) -> Result<Survey, Error> {
    let mut readers: Vec<Reader> =
        program.streams.iter().filter_map(|stream| Reader::of(&stream.format)).collect();
    loop {
        let mut machine = walk(readers);
        let mut starts = vec![None; machine.state().streams.len()];
        let mut ready = VecDeque::new();
        loop {
            let goes_on = machine.step(&mut ready)?;
            for packet in ready.drain(..) {
                let start: &mut Option<i64> = &mut starts[packet.stream];
                let rate = machine.state().streams[packet.stream].reader.rate();
                let ticks = packet.time.to_ticks(rate);
                *start = Some(start.map_or(ticks, |start| start.min(ticks)));
            }
            if !goes_on {
                break;
            }
        }
        // A stream that isn't as expected takes another look.
        let State { streams, losses, .. } = machine.into_state();
        if !streams.iter().any(|stream| stream.reader.is_unexpected()) {
            return Ok(Survey {
                streams,
                losses,
                starts,
            });
        }
        readers = streams.iter().map(|stream| stream.reader.renewed()).collect();
    }
}

impl Reader {
    /// One for a stream of which nothing is known but its format.
    fn of(format: &Format) -> Option<Reader> {
        // As nearly all streams are.
        let usual = Traits {
            has_keys: true,
            has_untimed: false,
        };
        Some(match format {
            Format::H264 => Reader::Video(Box::new(Video::new(Codec::H264, usual))),
            Format::H265 => Reader::Video(Box::new(Video::new(Codec::H265, usual))),
            Format::Mpeg4 => Reader::Video(Box::new(Video::new(Codec::Mpeg4, usual))),
            Format::MpegVideo => Reader::Mpeg(Box::default()),
            Format::Adts => Reader::Frames(Frames::new(Kind::Adts, None)),
            Format::MpegAudio => Reader::Frames(Frames::new(Kind::Mpeg, None)),
            Format::Ac3 => Reader::Frames(Frames::new(Kind::Ac3, None)),
            Format::Dts => Reader::Frames(Frames::new(Kind::Dts, None)),
            Format::Lpcm => Reader::Lpcm(super::ps::Lpcm::default()),
            Format::Opus(_) => Reader::Opus(Opus::default()),
            Format::Other(..) | Format::Unnamed(_) => return None,
        })
    }

    /// The rate that samples are counted in.
    fn rate(&self) -> u32 {
        match self {
            Reader::Video(_) | Reader::Mpeg(_) => 1,
            Reader::Frames(frames) => frames.first.map_or(1, |first| first.rate()),
            Reader::Opus(_) => Opus::RATE,
            Reader::Lpcm(samples) => samples.rate(),
        }
    }

    /// Whether the stream is another kind than it was read as.
    fn is_unexpected(&self) -> bool {
        matches!(self, Reader::Video(video) if video.traits != video.settled_traits())
    }

    /// A reader for the same stream from its start on, which knows what this
    /// one found out.
    fn renewed(&self) -> Reader {
        match self {
            Reader::Video(video) => {
                Reader::Video(Box::new(Video::new(video.codec, video.settled_traits())))
            }
            Reader::Mpeg(_) => Reader::Mpeg(Box::default()),
            Reader::Lpcm(_) => Reader::Lpcm(super::ps::Lpcm::default()),
            Reader::Frames(frames) => Reader::Frames(Frames::new(frames.kind, frames.first)),
            Reader::Opus(_) => Reader::Opus(Opus::default()),
        }
    }

    /// The part that is meant to be heard of a track that starts at `first`.
    fn audible(&self, first: i64) -> Audible {
        let Reader::Opus(opus) = self else {
            return Audible::ALL;
        };
        if opus.start_trim == 0 && opus.end_trim == 0 {
            return Audible::ALL;
        }
        let start = mpegts_pts_to_duration(first.max(0) as u64);
        let samples = |samples: u32| frames_to_time(samples.into(), Opus::RATE);
        let end = opus.end().zip(opus.first()).filter(|_| opus.end_trim > 0);
        Audible {
            from: start + samples(opus.start_trim),
            to: end.map(|(end, first)| {
                let length = mpegts_pts_to_duration((end - first).max(0) as u64);
                (start + length).saturating_sub(samples(opus.end_trim))
            }),
        }
    }
}

/// The track that a stream makes, with no id yet, or why it makes none.
fn describe(format: &Format, reader: &Reader) -> Result<Track, String> {
    let sound = |sound: Description| Track {
        id: TrackId(0),
        codec: sound.codec,
        kind: TrackKind::Audio {
            sample_rate: sound.sample_rate,
            channels: sound.channels,
        },
        extra_data: sound.extra_data,
    };
    match reader {
        Reader::Video(video) => describe_video(video),
        Reader::Mpeg(pictures) => describe_mpeg_video(pictures),
        Reader::Lpcm(samples) => match samples.describe() {
            Some(description) => Ok(sound(description)),
            None => Err(format!("{} without any samples", format.name())),
        },
        Reader::Frames(frames) => match frames.describe() {
            Some(description) => description.map(sound),
            None => Err(format!("{} without any frames", format.name())),
        },
        Reader::Opus(opus) => {
            let Format::Opus(head) = format else {
                return Err(format.name());
            };
            let mut head = head.clone();
            head.pre_skip = opus.start_trim.try_into().unwrap_or(u16::MAX);
            Ok(sound(Description {
                codec: Codec::Opus,
                sample_rate: head.input_sample_rate,
                channels: head.channels,
                extra_data: head.to_bytes(),
            }))
        }
    }
}

pub(super) fn describe_mpeg_video(pictures: &mpeg::Pictures) -> Result<Track, String> {
    // Without a sequence header there is no telling more.
    let (sequence, extra_data) = pictures.first().ok_or(Codec::Mpeg2Video.name())?;
    Ok(Track {
        id: TrackId(0),
        codec: if sequence.is_mpeg1 { Codec::Mpeg1Video } else { Codec::Mpeg2Video },
        kind: TrackKind::Video {
            width: sequence.width,
            height: sequence.height,
            display: Display {
                rotation: Rotation::None,
                colour: sequence.colour,
                pixel_aspect: sequence.pixel_aspect(),
            },
        },
        extra_data: extra_data.to_vec(),
    })
}

fn describe_video(video: &Video) -> Result<Track, String> {
    let extra_data = video.parameter_sets();
    let missing = || format!("{} without usable parameter sets", video.codec.name());
    let (width, height, colour, pixel_aspect) = if video.codec == Codec::H265 {
        let info = hevc_info::from_extra_data(&extra_data).ok_or_else(missing)?;
        (info.width, info.height, info.colour, info.pixel_aspect)
    } else if video.codec == Codec::Mpeg4 {
        let info = mpeg4::Info::read(&extra_data).ok_or_else(missing)?;
        (info.width, info.height, info.colour, info.pixel_aspect)
    } else {
        let (width, height) = sps_dimensions(&extra_data).ok_or_else(missing)?;
        (width, height, sps_colour(&extra_data), sps_pixel_aspect(&extra_data))
    };
    Ok(Track {
        id: TrackId(0),
        codec: video.codec,
        kind: TrackKind::Video {
            width,
            height,
            display: Display {
                rotation: Rotation::None,
                colour,
                pixel_aspect: pixel_aspect.unwrap_or_default(),
            },
        },
        extra_data,
    })
}

impl Demuxer for TsDemuxer {
    fn tracks(&self) -> &[Track] {
        self.inner.tracks()
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.inner.read_packet(&mut self.machine)
    }

    fn skipped(&self) -> &[SkippedTrack] {
        self.inner.skipped()
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        Ok(self.inner.metadata())
    }

    fn audible(&self, track: TrackId) -> Audible {
        self.inner.audible(track)
    }
}
