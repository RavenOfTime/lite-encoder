//! Reading an MPEG programme stream (`.mpg`, `.vob`): ISO/IEC 13818-1, 2.5,
//! and the older kind of ISO/IEC 11172-1.
//!
//! [`PsDemuxer`] reads the pictures (MPEG-1, MPEG-2, H.264, H.265) and the sound
//! (MP2, MP3, AAC, AC-3, DTS and the plain samples of DVDs). Whatever else is in
//! it, such as the pictures of subtitles, is listed by [`Demuxer::skipped`].
//!
//! A file may start and end anywhere, and pieces may be missing. Pictures and
//! sound that were hit by that are left out, or the decoder fills their holes.
//! Times start at 0 with the first picture or sound, and go on when the stream's
//! clock starts again, as it does between the parts of a DVD.

use std::collections::VecDeque;
use std::time::Duration;

use bytes::{Bytes, BytesMut};

use crate::audio::format::SampleFormat;
use crate::codec::h264::annexb::find_start_code;
use crate::codec::mpeg2::header::start;
use crate::media::time::mpegts_pts_to_duration;
use crate::media::{Codec, Display, Metadata, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::ts::mpeg::{Picture, Pictures};
use super::ts::pes::{time_stamp, Pes};
use super::ts::sound::{self, Description, Frame, Kind, Time};
use super::ts::tables::{Format, Listed, Program};
use super::ts::{describe_mpeg_video, survey, Losses, Programme, Reader, Ready, State, Walk};
use super::{Audible, Demuxer, SkippedKind, SkippedTrack, Source};

/// The last byte of the start codes that are not in the video itself.
mod code {
    pub const END: u8 = 0xb9;
    pub const PACK: u8 = 0xba;
    pub const SYSTEM: u8 = 0xbb;
    pub const MAP: u8 = 0xbc;
    /// Sound of DVDs and subtitles. The first byte says which.
    pub const PRIVATE: u8 = 0xbd;
}

/// Whether a start code is that of a packet or a pack, and not one in a picture.
fn is_of_system(code: u8) -> bool {
    code >= code::END
}

/// Private streams are numbered from here on by their first byte.
const PRIVATE: u16 = 0x100;

/// What a piece of the file is.
#[derive(Debug)]
enum Piece {
    Clock(i64),
    /// What each stream is, by its code: `stream_type`.
    Map(Vec<(u8, u8)>),
    Packet { code: u8, pes: Pes },
}

/// Goes through the packets of a file.
#[derive(Debug)]
struct Cursor {
    source: Source,
    at: u64,
    /// What was read last, and where it begins.
    room: Bytes,
    room_at: u64,
    /// Bytes that belong to nothing.
    skipped: u64,
    /// Something is missing before the next packet.
    is_after_gap: bool,
}

impl Cursor {
    /// How much is read at once.
    const PIECE: u64 = 1 << 18;

    fn new(source: Source) -> Self {
        Cursor {
            source,
            at: 0,
            room: Bytes::new(),
            room_at: 0,
            skipped: 0,
            is_after_gap: false,
        }
    }

    /// `length` bytes from `at` on, or fewer at the end of the file.
    fn bytes(&mut self, at: u64, length: usize) -> Result<Bytes, Error> {
        let end = at + length as u64;
        if at < self.room_at || end > self.room_at + self.room.len() as u64 {
            self.room = self.source.read_some(at, length as u64, Self::PIECE.max(length as u64))?;
            self.room_at = at;
        }
        let from = ((at - self.room_at) as usize).min(self.room.len());
        Ok(self.room.slice(from..self.room.len().min(from + length)))
    }

    /// The next piece that is of use.
    fn next(&mut self) -> Result<Option<Piece>, Error> {
        loop {
            let head = self.bytes(self.at, 14)?;
            if head.len() < 4 {
                self.skipped += head.len() as u64;
                self.at += head.len() as u64;
                return Ok(None);
            }
            let code = head[3];
            if !head.starts_with(&[0, 0, 1]) || !is_of_system(code) {
                self.find_start()?;
                continue;
            }
            match code {
                code::END => self.at += 4,
                code::PACK => {
                    let (clock, length) = match pack_header(&head) {
                        Some(pack) => pack,
                        None if head.len() < 14 => {
                            self.at += head.len() as u64;
                            return Ok(None);
                        }
                        // Damaged.
                        None => (None, 4),
                    };
                    self.at += length;
                    if let Some(clock) = clock {
                        return Ok(Some(Piece::Clock(clock)));
                    }
                }
                _ => {
                    if let Some(piece) = self.packet(code, &head)? {
                        return Ok(Some(piece));
                    }
                }
            }
        }
    }

    /// Go to the next start code of a pack or packet.
    fn find_start(&mut self) -> Result<(), Error> {
        let from = self.at;
        let mut is_filler = true;
        loop {
            let data = self.bytes(self.at, 1 << 16)?;
            let found = (0..data.len().saturating_sub(3)).find(|&at| {
                data[at..].starts_with(&[0, 0, 1]) && is_of_system(data[at + 3])
            });
            let step = found.unwrap_or(match data.len() {
                0..=3 => data.len(),
                length => length - 3,
            });
            is_filler &= data[..step].iter().all(|&byte| byte == 0);
            self.at += step as u64;
            if found.is_some() || data.len() <= 3 {
                break;
            }
        }
        // Zeros between packs are allowed to nobody, but harmless.
        if !is_filler {
            self.skipped += self.at - from;
            self.is_after_gap = true;
        }
        Ok(())
    }

    /// The packet with this code at the present place.
    fn packet(&mut self, code: u8, head: &[u8]) -> Result<Option<Piece>, Error> {
        let Some(&[high, low]) = head.get(4..6) else {
            self.at += head.len() as u64;
            return Ok(None);
        };
        let length = usize::from(high) << 8 | usize::from(low);
        let is_open = length == 0 && code & 0xf0 == 0xe0;
        let whole = if is_open { self.open_length()? } else { length };
        let data = self.bytes(self.at + 6, whole)?;
        let after = self.bytes(self.at + 6 + data.len() as u64, 4)?;
        let is_followed = after.len() < 4 || after.starts_with(&[0, 0, 1]) || after[..] == [0; 4];
        let mut is_cut = data.len() < whole;
        let mut end = data.len();
        if !is_followed || is_cut {
            // Bytes are missing in it. Then the next packet begins inside.
            let next = (0..data.len().saturating_sub(3)).find(|&at| {
                let is_packet = |code| matches!(code, code::PACK | code::PRIVATE | 0xc0..=0xef);
                data[at..].starts_with(&[0, 0, 1]) && is_packet(data[at + 3])
            });
            if let Some(next) = next {
                end = next;
                is_cut = true;
            }
        }
        self.at += 6 + end as u64;
        let data = data.slice(..end);
        if code == code::MAP {
            return Ok((!is_cut).then(|| Piece::Map(stream_map(&data))));
        }
        let is_of_use = matches!(code, code::PRIVATE | 0xc0..=0xef | 0xfd);
        let pes = if is_of_use { packet(&data) } else { None };
        let gap = std::mem::replace(&mut self.is_after_gap, is_cut);
        let Some(mut pes) = pes else {
            // What was lost before this may belong to the packets behind it.
            self.is_after_gap |= gap;
            return Ok(None);
        };
        pes.is_after_gap = gap;
        if is_cut {
            pes.gaps.push(pes.data.len());
        }
        Ok(Some(Piece::Packet { code, pes }))
    }

    /// How long a packet of video is that doesn't say so.
    fn open_length(&mut self) -> Result<usize, Error> {
        let mut length = 0;
        loop {
            let data = self.bytes(self.at + 6 + length as u64, 1 << 16)?;
            let mut from = 0;
            while let Some(at) = find_start_code(&data, from) {
                if data.get(at + 3).is_some_and(|&code| is_of_system(code)) {
                    return Ok(length + at);
                }
                from = at + 3;
            }
            if data.len() < 1 << 16 || length > 1 << 24 {
                return Ok(length + data.len());
            }
            length += data.len() - 3;
        }
    }
}

/// The clock in a pack header, and how long the header is. `None` if there is
/// neither.
fn pack_header(head: &[u8]) -> Option<(Option<i64>, u64)> {
    let &byte = head.get(4)?;
    if byte >> 6 == 0b01 {
        // 33 bits in three parts, with a 1 behind each.
        let fields = head.get(4..14)?;
        let bits = fields[..5].iter().fold(0i64, |bits, &byte| bits << 8 | i64::from(byte));
        let clock = (bits >> 35 & 7) << 30 | (bits >> 19 & 0x7fff) << 15 | bits >> 3 & 0x7fff;
        let is_marked = [bits >> 34, bits >> 18, bits >> 2].iter().all(|bit| bit & 1 == 1);
        return Some((is_marked.then_some(clock), 14 + u64::from(fields[9] & 7)));
    }
    // MPEG-1 writes it like any time stamp.
    (byte >> 4 == 0b0010).then(|| (time_stamp(&head[4..]), 12))
}

/// What the streams are that a programme stream map lists, 2.5.4.
fn stream_map(data: &[u8]) -> Vec<(u8, u8)> {
    let length = |data: &[u8]| Some(usize::from(*data.first()?) << 8 | usize::from(*data.get(1)?));
    let mut streams = Vec::new();
    let mut read = || {
        let about = length(data.get(2..)?)?;
        let mut rest = data.get(4 + about..)?;
        let entries = length(rest)?;
        rest = rest.get(2..2 + entries)?;
        while let Some(&[kind, code]) = rest.first_chunk::<2>() {
            streams.push((code, kind));
            rest = rest.get(4 + length(&rest[2..])?..)?;
        }
        Some(())
    };
    read();
    streams
}

/// A packet's times and what it holds, without its header.
fn packet(data: &[u8]) -> Option<Pes> {
    let mut pes = Pes::default();
    let from = if data.first()? >> 6 == 0b10 {
        let &[flags, stamps, header] = data.first_chunk::<3>()?;
        if flags & 0x30 != 0 {
            // Scrambled, as most DVDs are.
            return None;
        }
        let from = 3 + usize::from(header);
        let field = data.get(3..from)?;
        if stamps & 0x80 != 0 {
            pes.pts = time_stamp(field);
        }
        if stamps & 0xc0 == 0xc0 {
            pes.dts = field.get(5..).and_then(time_stamp);
        }
        from
    } else {
        // ISO/IEC 11172-1, 2.4.3.3: stuffing, a buffer size, and the times.
        let mut from = data.iter().take(17).take_while(|&&byte| byte == 0xff).count();
        if data.get(from)? >> 6 == 0b01 {
            from += 2;
        }
        match data.get(from)? >> 4 {
            0b0010 => {
                pes.pts = time_stamp(&data[from..]);
                from += 5;
            }
            0b0011 => {
                pes.pts = time_stamp(&data[from..]);
                pes.dts = data.get(from + 5..).and_then(time_stamp);
                from += 10;
            }
            _ if data[from] == 0x0f => from += 1,
            _ => return None,
        }
        from
    };
    pes.data = BytesMut::from(data.get(from..)?);
    Some(pes)
}

/// Whether sound in private packets has the header there that DVDs have.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Private {
    #[default]
    AsOnDvds,
    /// It is AC-3 without anything in front of it.
    Bare,
}

impl Private {
    /// The number of the stream that a packet belongs to, without the header of
    /// a private stream. `None` for one that is damaged.
    fn sort(self, code: u8, pes: &mut Pes) -> Option<u16> {
        if code != code::PRIVATE {
            return Some(code.into());
        }
        if self == Private::Bare {
            return Some(PRIVATE | 0x80);
        }
        let id = *pes.data.first()?;
        let header = match id {
            // How many frames start here, and where the first one does. Only
            // plain samples need that.
            0x80..=0x9f | 0xb0..=0xcf => 4,
            _ => 1,
        };
        if pes.data.len() < header {
            return None;
        }
        // Lost bytes are only noted at the end.
        let _ = pes.data.split_to(header);
        for gap in &mut pes.gaps {
            *gap = gap.saturating_sub(header);
        }
        Some(PRIVATE | u16::from(id))
    }
}

/// Goes through the file once.
struct Machine {
    cursor: Cursor,
    private: Private,
    state: State,
}

impl Machine {
    fn new(source: Source, private: Private, program: &Program, readers: Vec<Reader>) -> Self {
        Machine { cursor: Cursor::new(source), private, state: State::new(program, readers) }
    }
}

impl Walk for Machine {
    fn step(&mut self, ready: &mut VecDeque<Ready>) -> Result<bool, Error> {
        match self.cursor.next()? {
            Some(Piece::Clock(clock)) => self.state.clock.tick(clock, false),
            Some(Piece::Map(_)) => {}
            Some(Piece::Packet { code, mut pes }) => {
                let is_after_gap = pes.is_after_gap;
                let stream = self.private.sort(code, &mut pes);
                match stream.and_then(|stream| self.state.index(stream)) {
                    Some(index) => self.state.read(index, pes, ready),
                    None => self.cursor.is_after_gap |= is_after_gap,
                }
            }
            None => {
                self.state.losses.bytes = self.cursor.skipped;
                self.state.finish(ready);
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn state(&self) -> &State {
        &self.state
    }

    fn into_state(self) -> State {
        self.state
    }
}

/// A stream that the first look found.
struct Found {
    stream: u16,
    /// Its first bytes.
    start: Vec<u8>,
}

/// Enough to tell what a stream holds.
const ENOUGH: usize = 3 * 8192;

/// Finds out which streams there are, in the order they first come in.
fn find_program(source: &Source) -> Result<(Program, Private), Error> {
    let mut cursor = Cursor::new(source.clone());
    let mut found: Vec<Found> = Vec::new();
    let mut map = Vec::new();
    let mut private = None;
    let mut has_any = false;
    while let Some(piece) = cursor.next()? {
        has_any = true;
        match piece {
            Piece::Clock(_) => {}
            Piece::Map(streams) => map.extend(streams),
            Piece::Packet { code, mut pes } => {
                if code == code::PRIVATE {
                    let is_bare = pes.data.starts_with(&[0x0b, 0x77]);
                    private.get_or_insert(if is_bare { Private::Bare } else { Private::AsOnDvds });
                }
                let Some(stream) = private.unwrap_or_default().sort(code, &mut pes) else {
                    continue;
                };
                let index = found.iter().position(|found| found.stream == stream);
                let index = index.unwrap_or_else(|| {
                    found.push(Found { stream, start: Vec::new() });
                    found.len() - 1
                });
                let start = &mut found[index].start;
                if start.len() < ENOUGH {
                    start.extend_from_slice(&pes.data);
                }
            }
        }
    }
    if !has_any {
        return Err(Error::Demux("no MPEG programme stream packets found".into()));
    }
    let streams = found.into_iter().map(|Found { stream, start }| {
        let listed = map.iter().find(|&&(code, _)| u16::from(code) == stream);
        Listed {
            pid: stream,
            format: format_of(stream, listed.map(|&(_, kind)| kind), &start),
            until: usize::MAX,
            has_data: !start.is_empty(),
            language: None,
        }
    });
    let program = Program { streams: streams.collect(), clock_pids: Vec::new() };
    Ok((program, private.unwrap_or_default()))
}

/// What a stream holds, by its number, its type in the map, and its first bytes.
fn format_of(stream: u16, listed: Option<u8>, data: &[u8]) -> Format {
    let other = |kind, name: &str| Format::Other(kind, name.into());
    if stream >= PRIVATE {
        return match stream & 0xff {
            0x20..=0x3f => other(SkippedKind::Other, "dvd subtitles"),
            0x80..=0x87 | 0xc0..=0xcf => Format::Ac3,
            0x88..=0x8f | 0x98..=0x9f => Format::Dts,
            0xa0..=0xaf => Format::Lpcm,
            0xb0..=0xbf => other(SkippedKind::Audio, "truehd"),
            id => other(SkippedKind::Other, &format!("private stream {id:02x}")),
        };
    }
    if let Some(format) = listed.map(|kind| Format::of(kind, &[], &[])) {
        if !matches!(format, Format::Unnamed(_)) {
            return format;
        }
    }
    match stream {
        0xc0..=0xdf => match sound::recognise(data) {
            Some(Kind::Adts) => Format::Adts,
            Some(Kind::Ac3) => Format::Ac3,
            _ => Format::MpegAudio,
        },
        0xe0..=0xef => video_format(data),
        _ => other(SkippedKind::Other, &format!("stream {stream:02x}")),
    }
}

/// Which video it is, by the first header that only one kind has.
fn video_format(data: &[u8]) -> Format {
    let mut from = 0;
    while let Some(at) = find_start_code(data, from) {
        match data.get(at + 3) {
            Some(&(start::SEQUENCE | start::GROUP)) => return Format::MpegVideo,
            // A sequence parameter set.
            Some(0x27 | 0x47 | 0x67) => return Format::H264,
            // A video parameter set.
            Some(0x40) if data.get(at + 4) == Some(&1) => return Format::H265,
            Some(0xb0) => return Format::Other(SkippedKind::Video, "mpeg4".into()),
            _ => {}
        }
        from = at + 3;
    }
    Format::MpegVideo
}

/// The plain samples of DVDs: 16, 20 or 24 bits, the high bytes first.
#[derive(Debug, Clone, Default)]
pub(super) struct Lpcm {
    shape: Option<LpcmShape>,
    /// The time of the next sample.
    next: Option<Time>,
    /// Where the last samples end, in ticks.
    end: Option<i64>,
    /// What is left of samples that go on in the next packet.
    rest: BytesMut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LpcmShape {
    bits: usize,
    rate: u32,
    channels: u8,
}

impl LpcmShape {
    /// Samples that belong together: one of each channel, or two when the low
    /// bits come behind the high ones of both.
    fn group(self) -> (usize, usize) {
        let samples = usize::from(self.channels) * if self.bits == 16 { 1 } else { 2 };
        (samples, samples * self.bits / 8)
    }

    fn format(self) -> SampleFormat {
        if self.bits == 16 { SampleFormat::S16 } else { SampleFormat::S24 }
    }
}

impl Lpcm {
    /// Behind the stream's number: how many frames start here, where the first
    /// of them does, and three bytes about the samples.
    const HEADER: usize = 6;

    pub(super) fn rate(&self) -> u32 {
        self.shape.map_or(1, |shape| shape.rate)
    }

    pub(super) fn end(&self) -> Option<i64> {
        self.end
    }

    pub(super) fn describe(&self) -> Option<Description> {
        let shape = self.shape?;
        Some(Description {
            codec: Codec::Pcm(shape.format()),
            sample_rate: shape.rate,
            channels: shape.channels,
            extra_data: Vec::new(),
        })
    }

    /// Take a packet. `stamp` is the time of the first frame that starts in it.
    pub(super) fn push(&mut self, mut pes: Pes, stamp: Option<i64>, out: &mut Vec<Frame>) {
        if pes.is_after_gap {
            self.rest.clear();
            self.next = None;
        }
        if pes.data.len() < Self::HEADER {
            return;
        }
        let header = pes.data.split_to(Self::HEADER);
        let shape = LpcmShape {
            bits: match header[4] >> 6 {
                0 => 16,
                1 => 20,
                2 => 24,
                _ => return,
            },
            rate: [48_000, 96_000, 44_100, 32_000][usize::from(header[4] >> 4 & 3)],
            channels: (header[4] & 7) + 1,
        };
        // A track stays as it began.
        if *self.shape.get_or_insert(shape) != shape {
            return;
        }
        let (samples, bytes) = shape.group();
        let per_channel = samples / usize::from(shape.channels);
        if let Some(ticks) = stamp {
            // Counted from the last byte of the number itself.
            let first = usize::from(header[1]) << 8 | usize::from(header[2]);
            let before = first.saturating_sub(4) / bytes * per_channel;
            let rest = self.rest.len().div_ceil(bytes) * per_channel;
            self.next = Some(Time { ticks, samples: -((before + rest) as i64) });
        }
        self.rest.extend_from_slice(&pes.data);
        let whole = self.rest.len() / bytes * bytes;
        let data = self.rest.split_to(whole);
        if !pes.gaps.is_empty() {
            self.rest.clear();
        }
        let Some(time) = self.next.filter(|_| whole > 0) else { return };
        out.push(Frame { time, data: little_endian(&data, shape).into() });
        let count = (whole / bytes * per_channel) as i64;
        let next = Time { samples: time.samples + count, ..time };
        self.end = Some(next.to_ticks(shape.rate));
        self.next = Some(next);
    }
}

/// The samples as they are everywhere else here: the low byte first.
fn little_endian(data: &[u8], shape: LpcmShape) -> Vec<u8> {
    let (samples, bytes) = shape.group();
    if shape.bits == 16 {
        return data.as_chunks::<2>().0.iter().flat_map(|&[high, low]| [low, high]).collect();
    }
    let mut out = Vec::with_capacity(data.len() * 24 / shape.bits);
    for group in data.chunks_exact(bytes) {
        let (high, low) = group.split_at(2 * samples);
        for (i, &[top, middle]) in high.as_chunks::<2>().0.iter().enumerate() {
            let bottom = match shape.bits {
                24 => low[i],
                // Four bits each.
                _ if i % 2 == 0 => low[i / 2] & 0xf0,
                _ => low[i / 2] << 4,
            };
            out.extend_from_slice(&[bottom, middle, top]);
        }
    }
    out
}

/// Reads an MPEG programme stream. See the [module documentation](self).
pub struct PsDemuxer {
    machine: Machine,
    inner: Programme,
}

impl PsDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(Bytes::copy_from_slice(data))
    }

    /// Read from `data` without copying all of it.
    pub fn from_bytes(data: Bytes) -> Result<Self, Error> {
        Self::from_source(data.into())
    }

    /// Read from `source` as packets are asked for. Before that it goes through
    /// all of it, more than once: only the whole stream tells what is in it and
    /// when it starts. For a [`Pipe`](super::Pipe) what has come so far has to
    /// do.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        if let Some(start) = source.start_of_pipe() {
            let mut demuxer = Self::from_source(start)?;
            demuxer.machine.cursor = Cursor::new(source);
            return Ok(demuxer);
        }
        let (program, private) = find_program(&source)?;
        let machine = |readers| Machine::new(source.clone(), private, &program, readers);
        let (inner, readers) = Programme::new(&program, survey(&program, machine)?)?;
        Ok(PsDemuxer { machine: machine(readers), inner })
    }

    /// What is missing from the whole file, or damaged, as far as that can be
    /// told: packets have no numbers here.
    pub fn losses(&self) -> Losses {
        self.inner.losses()
    }

    /// What the stream's own clock says at time 0.
    pub fn start_time(&self) -> Duration {
        mpegts_pts_to_duration(self.inner.start_ticks())
    }
}

/// Reads bare MPEG-1 or MPEG-2 video (`.m2v`, `.m1v`). Its times start at 0 and
/// follow from the frame rate and the fields that are repeated.
pub struct MpegVideoDemuxer {
    source: Source,
    at: u64,
    pictures: Pictures,
    ready: VecDeque<Picture>,
    track: Track,
    /// The time of the first frame.
    start: i64,
}

impl MpegVideoDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_source(Bytes::copy_from_slice(data).into())
    }

    /// Read from `source` as packets are asked for.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        let mut demuxer = MpegVideoDemuxer {
            source,
            at: 0,
            pictures: Pictures::from_zero(),
            ready: VecDeque::new(),
            track: Track {
                id: TrackId(1),
                codec: Codec::Mpeg2Video,
                kind: TrackKind::Video { width: 0, height: 0, display: Display::default() },
                extra_data: Vec::new(),
            },
            start: 0,
        };
        // Frames that are shown before the first one of the file come right
        // behind it.
        while demuxer.ready.len() < 16 {
            if !demuxer.read_on()? {
                break;
            }
        }
        let first = demuxer.ready.iter().map(|picture| picture.pts).min();
        let described = describe_mpeg_video(&demuxer.pictures);
        let (Some(start), Ok(track)) = (first, described) else {
            return Err(Error::Demux("no MPEG video found".into()));
        };
        demuxer.start = start;
        demuxer.track = Track { id: TrackId(1), ..track };
        Ok(demuxer)
    }

    /// Read some more. `false` at the end.
    fn read_on(&mut self) -> Result<bool, Error> {
        let data = self.source.read_some(self.at, 1, 1 << 17)?;
        self.at += data.len() as u64;
        let mut pictures = Vec::new();
        if data.is_empty() {
            self.pictures.finish(&mut pictures);
        } else {
            let pes = Pes { data: BytesMut::from(&data[..]), ..Pes::default() };
            self.pictures.push(pes, None, &mut pictures);
        }
        self.ready.extend(pictures);
        Ok(!data.is_empty())
    }
}

impl Demuxer for MpegVideoDemuxer {
    fn tracks(&self) -> &[Track] {
        std::slice::from_ref(&self.track)
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        loop {
            if let Some(Picture { pts, is_key, data }) = self.ready.pop_front() {
                let pts = mpegts_pts_to_duration((pts - self.start).max(0) as u64);
                return Ok(Some(Packet { track: self.track.id, pts, keyframe: is_key, data }));
            }
            if !self.read_on()? && self.ready.is_empty() {
                return Ok(None);
            }
        }
    }
}

/// Whether `data` starts like a programme stream: with a pack, or with a packet
/// that another pack or packet follows.
pub(crate) fn is_programme_stream(data: &[u8]) -> bool {
    if data.starts_with(&[0, 0, 1, code::PACK]) {
        return data.get(4).is_none_or(|&byte| byte >> 6 == 0b01 || byte >> 4 == 0b0010);
    }
    let Some(&[0, 0, 1, code, high, low]) = data.first_chunk::<6>() else { return false };
    let next = 6 + (usize::from(high) << 8 | usize::from(low));
    matches!(code, code::SYSTEM | code::MAP | code::PRIVATE | 0xbe | 0xbf | 0xc0..=0xef)
        && data.get(next..next + 3) == Some(&[0, 0, 1])
        && data.get(next + 3).is_some_and(|&code| is_of_system(code))
}

impl Demuxer for PsDemuxer {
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
