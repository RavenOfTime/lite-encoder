//! Reading AVI (Microsoft's "AVI RIFF File Reference", with the "OpenDML AVI
//! File Format Extensions" for files over 1 GB).
//!
//! The file says how long a picture is shown and how fast sound is played,
//! and its chunks follow each other without any times. They are read in the
//! order of the file. The index at the end isn't used: it is what is missing
//! in a recording that broke off, and the codecs say themselves which pictures
//! are key pictures.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::time::Duration;

use bytes::{Bytes, BytesMut};

use super::ts::pes::Pes;
use super::ts::{describe_mpeg_video, mpeg};
use super::ts::sound::{Frame, Frames, Kind};
use super::wav::{format_name, parse_format};
use super::{av1, hvcc_colour, Demuxer, PacketInfo, SkippedKind, SkippedTrack, Source};
use crate::audio::frames_to_time;
use crate::audio::hear_aac;
use crate::codec::aac::AudioSpecificConfig;
use crate::codec::ffv1;
use crate::codec::flac::metadata::{self, StreamInfo};
use crate::codec::h264::{annexb, avcc};
use crate::codec::h265::{annexb as hevc_annexb, info as hevc_info};
use crate::codec::mpeg4::header::{start, Maker};
use crate::codec::mpeg4::stream::{self as mpeg4, Slots, Timed};
use crate::codec::prores;
use crate::codec::vp9::header::is_key_frame;
use crate::filter::{Picture, PixelFormat};
use crate::media::tags::{info, Tags};
use crate::media::{
    Codec, Colour, Display, Metadata, Packet, PixelAspect, Track, TrackId, TrackKind,
};
use crate::Error;

/// The most bytes that the description of the streams may have.
const MAX_HEADER: u64 = 1 << 24;

/// Streams are looked for in this many chunks. One that has nothing in them is
/// left out.
const SEARCH_CHUNKS: usize = 5000;

/// Pictures that are looked at to see whether any is shown after the one that
/// follows it.
const ORDER_SAMPLE: usize = 150;

fn bad(message: impl Into<String>) -> Error {
    Error::Demux(message.into())
}

fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    data.get(at..at + 2).map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// The chunks inside of one.
fn children(data: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    let mut rest = data;
    std::iter::from_fn(move || {
        let size = u32_at(rest, 4)? as usize;
        let id = &rest[..4];
        let end = (8 + size).min(rest.len());
        let body = &rest[8..end];
        // They start at even places.
        rest = rest.get(end + (size & 1)..).unwrap_or(&[]);
        Some((id, body))
    })
}

/// What the file says about a stream.
struct About {
    is_video: bool,
    /// Units take `scale / rate` seconds each: a picture, some bytes of sound,
    /// or a chunk of it.
    scale: u32,
    rate: u32,
    /// How many of them pass before it starts.
    start: u32,
    fourcc: [u8; 4],
    format: Vec<u8>,
    /// The shape of the whole picture, across and down, if it is stated.
    shape: Option<(u16, u16)>,
}

/// How raw pictures are stored.
#[derive(Clone, Copy, PartialEq)]
enum Raw {
    AsTheyAre,
    /// V in front of U.
    Swapped,
    /// Rows that start at multiples of 4 bytes, the lowest first or last.
    Rows { is_upside_down: bool },
}

enum Reader {
    Pictures {
        /// How many there were, those counted that are only the last one again.
        count: u64,
        raw: Option<(Raw, PixelFormat, (u32, u32))>,
        /// The place of each in the order they are shown in, where that is
        /// not the order of the file.
        order: Option<Vec<u32>>,
        /// How many there were, without those that are the last one again.
        coded: usize,
        /// The times of those that `order` has, counted as `count`.
        shown: Vec<u32>,
    },
    /// MPEG-4 Part 2, of which several pictures may share a chunk. `count` has
    /// every chunk.
    Slots { count: u64, slots: Box<Slots> },
    /// MPEG-1 or MPEG-2. `group` is the last picture that others are made from and
    /// the B pictures behind it, which are shown before it.
    Mpeg { count: u64, group: Vec<Packet> },
    /// Samples of this many bytes.
    Samples { size: usize, count: u64 },
    /// Frames that have to be found, as chunks may end within one.
    Frames { frames: Box<Frames>, has_started: bool },
    /// A frame in each chunk.
    Chunks { count: u64 },
}

struct Stream {
    about: About,
    track: Track,
    reader: Reader,
}

struct Chunk {
    stream: usize,
    data: Range<u64>,
}

/// Reads an AVI file.
pub struct AviDemuxer {
    source: Source,
    tracks: Vec<Track>,
    /// By number. `None` for those that are left out.
    streams: Vec<Option<Stream>>,
    skipped: Vec<SkippedTrack>,
    position: u64,
    ready: VecDeque<Packet>,
    is_over: bool,
    damage: Option<String>,
    /// Titles and the like.
    tags: Tags,
}

impl AviDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_source(Bytes::copy_from_slice(data).into())
    }

    /// Reads a file as it goes, each packet when it is wanted.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        let start = source.read_up_to(0, 12)?;
        if start.len() < 12 || !start.starts_with(b"RIFF") || &start[8..11] != b"AVI" {
            return Err(bad("not an AVI file"));
        }
        let mut demuxer = AviDemuxer {
            source,
            tracks: Vec::new(),
            streams: Vec::new(),
            skipped: Vec::new(),
            position: 12,
            ready: VecDeque::new(),
            is_over: false,
            damage: None,
            tags: Tags::new(),
        };
        let abouts = demuxer.read_header()?;
        let first = demuxer.position;
        demuxer.find_tracks(abouts)?;
        demuxer.position = first;
        demuxer.find_order()?;
        demuxer.position = first;
        demuxer.damage = None;
        if demuxer.tracks.is_empty() {
            return Err(if demuxer.skipped.is_empty() {
                bad("the AVI file has neither pictures nor sound")
            } else {
                super::no_usable_track(&demuxer.skipped)
            });
        }
        Ok(demuxer)
    }

    /// Read what stands in front of the packets, and leave `position` there.
    fn read_header(&mut self) -> Result<Vec<About>, Error> {
        let mut abouts = Vec::new();
        loop {
            let head = self.source.read_up_to(self.position, 12)?;
            let (Some(size), Some(id)) = (u32_at(&head, 4), head.get(..4)) else {
                return Err(bad("the AVI file ends before its first packet"));
            };
            let body = self.position + 8;
            let end = body + u64::from(size);
            match (id, head.get(8..12)) {
                (b"LIST", Some(b"movi")) => {
                    self.position = body + 4;
                    return Ok(abouts);
                }
                (b"LIST", Some(b"hdrl")) => {
                    let header = self.source.read_up_to(body + 4, (end - body).min(MAX_HEADER))?;
                    let size = (size as usize).saturating_sub(4).min(header.len());
                    for (id, body) in children(&header[..size]) {
                        if id == b"LIST" && body.starts_with(b"strl") {
                            abouts.push(About::read(&body[4..]));
                        }
                    }
                }
                (b"LIST", Some(b"INFO")) => {
                    let list = self.source.read_up_to(body + 4, (end - body).min(MAX_HEADER))?;
                    let size = (size as usize).saturating_sub(4).min(list.len());
                    self.tags = info::read(&list[..size]);
                }
                _ => {}
            }
            self.position = end + (end & 1);
        }
    }

    fn find_tracks(&mut self, abouts: Vec<About>) -> Result<(), Error> {
        let mut waiting: Vec<Option<About>> = abouts.into_iter().map(Some).collect();
        self.streams.resize_with(waiting.len(), || None);
        // Frames of sound may take several chunks before one can be read.
        let mut frames: Vec<Option<Frames>> = waiting.iter().map(|_| None).collect();
        // MPEG video without the headers that say how to read it.
        let mut nameless = BTreeMap::new();
        for _ in 0..SEARCH_CHUNKS {
            if waiting.iter().all(Option::is_none) {
                break;
            }
            let Some(chunk) = self.next_chunk()? else { break };
            let number = chunk.stream;
            let Some(about) = &waiting[number] else { continue };
            if chunk.data.is_empty() {
                continue;
            }
            let data = self.source.read(chunk.data)?;
            let found = if about.is_video {
                about.pictures(&data)
            } else {
                about.sound(&data, &mut frames[number])
            };
            let (track, reader) = match found {
                Ok(None) => {
                    let name = about.name();
                    let upper = name.to_ascii_uppercase();
                    if about.is_video && (is_mpeg4(&upper) || is_mpeg2(&upper)) {
                        nameless.insert(number, name_of_video(&name));
                    }
                    continue;
                }
                Ok(Some(found)) => found,
                Err(format) => {
                    let kind = if about.is_video { SkippedKind::Video } else { SkippedKind::Audio };
                    self.skipped.push(SkippedTrack { id: number as u32 + 1, kind, format });
                    waiting[number] = None;
                    continue;
                }
            };
            nameless.remove(&number);
            if let Some(about) = waiting[number].take() {
                let track = Track { id: TrackId(number as u32 + 1), ..track };
                self.streams[number] = Some(Stream { about, track, reader });
            }
        }
        for (number, format) in nameless {
            let id = number as u32 + 1;
            self.skipped.push(SkippedTrack { id, kind: SkippedKind::Video, format });
        }
        self.skipped.sort_by_key(|track| track.id);
        self.tracks = self.streams.iter().flatten().map(|stream| stream.track.clone()).collect();
        Ok(())
    }

    /// See whether H.264 or H.265 pictures are shown in another order than
    /// that of the file, which has no place to say so.
    fn find_order(&mut self) -> Result<(), Error> {
        let first = self.position;
        for number in 0..self.streams.len() {
            let codec = match &self.streams[number] {
                Some(stream) if matches!(stream.track.codec, Codec::H264 | Codec::H265) => {
                    stream.track.codec
                }
                _ => continue,
            };
            for most in [ORDER_SAMPLE, usize::MAX] {
                self.position = first;
                let mut heads = Vec::new();
                let mut times = Vec::new();
                let mut count = 0;
                while heads.len() < most {
                    let Some(chunk) = self.next_chunk()? else { break };
                    if chunk.stream != number {
                        continue;
                    }
                    if !chunk.data.is_empty() {
                        heads.push(head_of_picture(codec, &self.source.read(chunk.data)?));
                        times.push(count);
                    }
                    count += 1;
                }
                let units: Vec<&[u8]> = heads.iter().map(Vec::as_slice).collect();
                let places = if codec == Codec::H264 {
                    annexb::presentation_order(&units)
                } else {
                    hevc_annexb::presentation_order(&units)
                };
                // A stream that can't be read is copied as it is.
                let Ok(places) = places else { break };
                if places.iter().enumerate().all(|(place, &shown)| place == shown) {
                    break;
                }
                if let Some(Stream { reader: Reader::Pictures { order, shown, .. }, .. }) =
                    &mut self.streams[number]
                {
                    *order = Some(places.iter().map(|&place| place as u32).collect());
                    *shown = times;
                }
            }
        }
        Ok(())
    }

    fn note_damage(&mut self, what: impl FnOnce() -> String) {
        self.damage.get_or_insert_with(what);
    }

    /// The next chunk that belongs to a stream, whatever its kind.
    fn next_chunk(&mut self) -> Result<Option<Chunk>, Error> {
        let length = self.source.len();
        while self.position < length {
            let head = self.source.read_up_to(self.position, 8)?;
            let Some(size) = u32_at(&head, 4) else {
                // Up to seven bytes, which mean nothing.
                break;
            };
            let start = self.position + 8;
            let end = start + u64::from(size);
            let next = end + (end & 1);
            match &head[..4] {
                // What is inside follows, and a list says no more than that.
                b"RIFF" | b"LIST" => {
                    let kind = self.source.read_up_to(start, 4)?;
                    let is_open = matches!(&kind[..], b"movi" | b"rec " | b"AVIX" | b"AVI ");
                    self.position = if is_open { start + 4 } else { next };
                }
                b"JUNK" | b"idx1" | b"odml" | b"PAD " => self.position = next,
                // An index in the middle, for the stream with this number.
                [b'i', b'x', b'0'..=b'9', b'0'..=b'9'] => self.position = next,
                id => {
                    let Some(stream) = stream_number(id).filter(|&n| n < self.streams.len()) else {
                        self.find_chunk()?;
                        continue;
                    };
                    if end > length {
                        self.note_damage(|| "it was cut short: its end is missing".into());
                        break;
                    }
                    self.position = next;
                    return Ok(Some(Chunk { stream, data: start..end }));
                }
            }
        }
        self.position = length;
        Ok(None)
    }

    /// Go on to the next place that looks like a chunk.
    fn find_chunk(&mut self) -> Result<(), Error> {
        const STEP: u64 = 1 << 16;
        let from = self.position;
        let mut start = from + 1;
        while start < self.source.len() {
            let bytes = self.source.read_up_to(start, STEP + 8)?;
            let found = bytes.windows(8).take(STEP as usize).position(|head| {
                let is_known = matches!(&head[..4], b"LIST" | b"idx1" | b"RIFF");
                let is_stream = stream_number(&head[..4]).is_some_and(|n| n < self.streams.len());
                let size = u64::from(u32_at(head, 4).unwrap_or(0));
                (is_known || is_stream) && size <= self.source.len() - start
            });
            if let Some(at) = found {
                self.position = start + at as u64;
                let lost = self.position - from;
                self.note_damage(|| format!("{lost} bytes from byte {from} on make no sense"));
                return Ok(());
            }
            start += STEP;
        }
        self.note_damage(|| format!("nothing from byte {from} on makes sense"));
        self.position = self.source.len();
        Ok(())
    }

    /// Make packets of a chunk, for `ready`.
    fn take(
        &mut self,
        chunk: Chunk,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<(), Error> {
        let Some(stream) = &mut self.streams[chunk.stream] else {
            return Ok(());
        };
        let id = stream.track.id;
        let about = &stream.about;
        let size = chunk.data.end - chunk.data.start;
        let (pts, keyframe) = match &mut stream.reader {
            Reader::Pictures { count, raw, order, coded, shown } => {
                let number = *count;
                *count += 1;
                // Nothing: the last picture is shown for longer.
                if size == 0 {
                    return Ok(());
                }
                let shown = order.as_ref().and_then(|order| order.get(*coded)).map(|&place| {
                    shown.get(place as usize).copied().map_or(number, u64::from)
                });
                *coded += 1;
                let pts = about.time(shown.unwrap_or(number));
                if let Some((raw, format, size)) = *raw {
                    let data = self.source.read(chunk.data)?;
                    let info = PacketInfo { track: id, pts, keyframe: true, size: data.len() as u64 };
                    let data = if !wants(&info) {
                        Bytes::new()
                    } else if let Some(data) = raw_picture(data, raw, format, size)? {
                        data
                    } else {
                        self.note_damage(|| format!("the picture at {pts:?} is not all there"));
                        return Ok(());
                    };
                    self.ready.push_back(Packet { track: id, pts, keyframe: true, data });
                    return Ok(());
                }
                // Only the codec knows, and those that do have it near the
                // front.
                (pts, None)
            }
            Reader::Slots { count, slots } => {
                let time = about.time(*count);
                *count += 1;
                let mut out = Vec::new();
                slots.push(time, self.source.read(chunk.data)?, &mut out);
                self.ready.extend(out.into_iter().map(|picture| timed(picture, id)));
                return Ok(());
            }
            Reader::Mpeg { count, group } => {
                let mut pts = about.time(*count);
                *count += 1;
                if size == 0 {
                    return Ok(());
                }
                let data = self.source.read(chunk.data)?;
                let kind = picture_type(&data);
                match group.first_mut() {
                    Some(ahead) if kind == 3 => std::mem::swap(&mut ahead.pts, &mut pts),
                    _ => self.ready.extend(group.drain(..)),
                }
                group.push(Packet { track: id, pts, keyframe: kind == 1, data });
                return Ok(());
            }
            Reader::Samples { size: each, count } => {
                let pts = about.start_time() + frames_to_time(*count, rate_of(&stream.track));
                *count += size / *each as u64;
                (pts, Some(true))
            }
            Reader::Chunks { count } => {
                let pts = about.time(*count);
                *count += 1;
                (pts, Some(true))
            }
            Reader::Frames { frames, has_started } => {
                let data = BytesMut::from(&self.source.read(chunk.data)?[..]);
                let stamp = (!std::mem::replace(has_started, true)).then_some(0);
                let mut out = Vec::new();
                frames.push(Pes { data, ..Pes::default() }, stamp, &mut out);
                let (start, rate) = (about.start_time(), rate_of(&stream.track));
                self.ready.extend(out.into_iter().map(|frame| packet(frame, id, start, rate)));
                return Ok(());
            }
        };
        if size == 0 {
            return Ok(());
        }
        let codec = stream.track.codec;
        let keyframe = match keyframe {
            Some(keyframe) => keyframe,
            None => is_key(codec, &self.source.read(chunk.data.clone())?),
        };
        let info = PacketInfo { track: id, pts, keyframe, size };
        let data = if wants(&info) { self.source.read(chunk.data)? } else { Bytes::new() };
        self.ready.push_back(Packet { track: id, pts, keyframe, data });
        Ok(())
    }

    /// Frames of sound that waited for more, and pictures.
    fn finish(&mut self) {
        for stream in self.streams.iter_mut().flatten() {
            if let Reader::Slots { slots, .. } = &mut stream.reader {
                let mut out = Vec::new();
                slots.finish(stream.about.time(1) - stream.about.time(0), &mut out);
                let id = stream.track.id;
                self.ready.extend(out.into_iter().map(|picture| timed(picture, id)));
            }
            if let Reader::Mpeg { group, .. } = &mut stream.reader {
                self.ready.extend(group.drain(..));
            }
            if let Reader::Frames { frames, .. } = &mut stream.reader {
                let mut out = Vec::new();
                frames.finish(&mut out);
                let (start, rate) = (stream.about.start_time(), rate_of(&stream.track));
                let id = stream.track.id;
                self.ready.extend(out.into_iter().map(|frame| packet(frame, id, start, rate)));
            }
        }
    }
}

fn rate_of(track: &Track) -> u32 {
    match track.kind {
        TrackKind::Audio { sample_rate, .. } => sample_rate,
        TrackKind::Video { .. } => 1,
    }
}

fn timed(picture: Timed, track: TrackId) -> Packet {
    Packet { track, pts: picture.pts, keyframe: picture.is_key, data: picture.data }
}

fn packet(frame: Frame, track: TrackId, start: Duration, rate: u32) -> Packet {
    // The first one is stamped with 0, and the others count from there.
    let pts = start + frames_to_time(frame.time.samples.max(0) as u64, rate);
    Packet { track, pts, keyframe: true, data: frame.data }
}

/// `01wb` is sound of the second stream, `00dc` a picture of the first.
fn stream_number(id: &[u8]) -> Option<usize> {
    match id {
        [tens @ b'0'..=b'9', ones @ b'0'..=b'9', b'd', b'b' | b'c' | b'x' | b's']
        | [tens @ b'0'..=b'9', ones @ b'0'..=b'9', b'w', b'b'] => {
            Some(usize::from(tens - b'0') * 10 + usize::from(ones - b'0'))
        }
        _ => None,
    }
}

fn is_key(codec: Codec, data: &[u8]) -> bool {
    match codec {
        Codec::H264 => {
            let kinds = |nal: &[u8]| match nal.first().map(|byte| byte & 0x1f) {
                Some(5) => true,
                Some(6) => annexb::is_recovery_point(nal),
                _ => false,
            };
            if starts_with_code(data) {
                annexb::nal_units(data).any(kinds)
            } else {
                // Sizes of four bytes, which `avc1` nearly always has.
                avcc::access_unit_to_annexb(data, 4)
                    .is_ok_and(|unit| annexb::nal_units(&unit).any(kinds))
            }
        }
        Codec::H265 => hevc_annexb::is_keyframe(data),
        Codec::Vp9 => is_key_frame(data),
        // RFC 6386, 9.1: the first bit is 0 in a key frame.
        Codec::Vp8 => data.first().is_some_and(|byte| byte & 1 == 0),
        Codec::Av1 => av1::is_key(data),
        Codec::FFV1 => ffv1::is_key(data),
        _ => true,
    }
}

/// Of the first picture in `data`: 1 for I, 2 for P and 3 for B. ISO/IEC 13818-2,
/// 6.2.3: it stands behind ten bits with the picture's place.
fn picture_type(data: &[u8]) -> u8 {
    let start = data.windows(6).find(|bytes| bytes.starts_with(&[0, 0, 1, 0]));
    start.map_or(0, |bytes| bytes[5] >> 3 & 7)
}

fn starts_with_code(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

/// The units of a picture up to its first slice, each cut to what its header
/// can take, which is all that its place in the order depends on.
fn head_of_picture(codec: Codec, data: &[u8]) -> Vec<u8> {
    const ENOUGH: usize = 512;
    let mut head = Vec::new();
    for nal in annexb::nal_units(data) {
        let kind = nal.first().copied().unwrap_or(0);
        let (is_slice, is_message) = if codec == Codec::H264 {
            (matches!(kind & 0x1f, 1 | 5), kind & 0x1f == 6)
        } else {
            (kind >> 1 & 0x3f < 32, matches!(kind >> 1 & 0x3f, 39 | 40))
        };
        if is_message {
            continue;
        }
        head.extend([0, 0, 0, 1]);
        head.extend(&nal[..nal.len().min(if is_slice { 64 } else { ENOUGH })]);
        if is_slice {
            break;
        }
    }
    head
}

/// A picture as the crate has them, without padding and from the top down.
/// `None` when some of it is missing.
fn raw_picture(
    data: Bytes,
    raw: Raw,
    format: PixelFormat,
    (width, height): (u32, u32),
) -> Result<Option<Bytes>, Error> {
    let size = Picture::raw_size(format, width, height)?;
    Ok(match raw {
        Raw::AsTheyAre => (data.len() >= size).then(|| data.slice(..size)),
        Raw::Swapped => (data.len() >= size).then(|| {
            let (columns, rows) = format.plane_size(0, width, height);
            let luma = columns * rows;
            let (v, u) = data[luma..size].split_at((size - luma) / 2);
            [&data[..luma], u, v].concat().into()
        }),
        Raw::Rows { is_upside_down } => {
            let row = size / height.max(1) as usize;
            let padded = row.next_multiple_of(4);
            if data.len() < padded * height as usize {
                return Ok(None);
            }
            let rows = data.chunks_exact(padded).take(height as usize).map(|line| &line[..row]);
            let rows: Vec<&[u8]> = if is_upside_down { rows.rev().collect() } else { rows.collect() };
            Some(rows.concat().into())
        }
    })
}

impl About {
    /// Read a `strl` list. What is missing counts as 0.
    fn read(list: &[u8]) -> About {
        let find = |wanted: &[u8]| {
            children(list).find(|(id, _)| *id == wanted).map_or(&[][..], |(_, body)| body)
        };
        let header = find(b"strh");
        let number = |at| u32_at(header, at).unwrap_or(0);
        About {
            is_video: header.starts_with(b"vids"),
            scale: number(20).max(1),
            rate: number(24).max(1),
            start: number(28),
            fourcc: number(4).to_le_bytes(),
            format: find(b"strf").to_vec(),
            shape: u16_at(find(b"vprp"), 22).zip(u16_at(find(b"vprp"), 20)),
        }
    }

    /// What the file calls the codec of pictures.
    fn name(&self) -> [u8; 4] {
        match u32_at(&self.format, 16).unwrap_or(0).to_le_bytes() {
            [0, 0, 0, 0] => self.fourcc,
            name => name,
        }
    }

    /// The shape of a pixel, if the file states that of the picture.
    fn pixels(&self, (width, height): (u32, u32)) -> Option<PixelAspect> {
        let (across, down) = self.shape?;
        PixelAspect::new(
            u64::from(across) * u64::from(height),
            u64::from(down) * u64::from(width),
        )
    }

    /// When unit `number` starts.
    fn time(&self, number: u64) -> Duration {
        let units = u128::from(number) + u128::from(self.start);
        let nanos = units * u128::from(self.scale) * 1_000_000_000 / u128::from(self.rate);
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }

    fn start_time(&self) -> Duration {
        self.time(0)
    }

    /// The track of pictures of which `data` is the first. `Ok(None)` when a
    /// later one may say more, and an error with its name when it can't be
    /// carried.
    fn pictures(&self, data: &[u8]) -> Result<Option<(Track, Reader)>, String> {
        // A BITMAPINFOHEADER, with the codec's own data behind it.
        let format = &self.format;
        let number = |at| u32_at(format, at).unwrap_or(0);
        let (width, height) = (number(4), number(8) as i32);
        let mut size = (width, height.unsigned_abs());
        let bits = u16_at(format, 14).unwrap_or(0);
        let extra = format.get(40..).unwrap_or(&[]);
        let name = self.name();
        let mut display = Display::default();
        let mut raw = None;
        let mut extra_data = Vec::new();
        let mut describe = |colour: Colour, shape: Option<PixelAspect>| {
            display.colour = colour;
            display.pixel_aspect = shape.unwrap_or_default();
        };
        let sniffed = starts_with_code(data).then(|| hevc_annexb::detect_codec(data));
        let codec = match &name.to_ascii_uppercase()[..] {
            b"H264" | b"X264" | b"AVC1" | b"DAVC" | b"VSSH" => {
                if !starts_with_code(data) && avcc::is_avcc_record(extra) {
                    extra_data = extra.to_vec();
                } else {
                    extra_data = annexb::parameter_sets(data);
                }
                let sets = avcc::annexb_parameter_sets(&extra_data).ok();
                let sets = sets.as_deref().unwrap_or(&extra_data);
                let Some(stated) = annexb::sps_dimensions(sets) else {
                    return Ok(None);
                };
                size = stated;
                describe(annexb::sps_colour(sets), annexb::sps_pixel_aspect(sets));
                Codec::H264
            }
            // Some write no name at all.
            b"HEVC" | b"H265" | b"X265" | b"HVC1" | b"HEV1" | b"\0\0\0\0"
                if sniffed == Some(Codec::H265) =>
            {
                extra_data = hevc_annexb::parameter_sets(data);
                let Some(info) = hevc_info::from_extra_data(&extra_data) else {
                    return Ok(None);
                };
                size = (info.width, info.height);
                describe(hvcc_colour(&extra_data), info.pixel_aspect);
                Codec::H265
            }
            b"MJPG" | b"JPEG" | b"LJPG" | b"MJPA" | b"DMB1" | b"AVRN" => Codec::Mjpeg,
            b"VP90" => Codec::Vp9,
            b"VP80" => Codec::Vp8,
            b"MPNG" | b"PNG " => Codec::Png,
            upper if is_mpeg2(upper) => {
                let mut pictures = mpeg::Pictures::from_zero();
                let pes = Pes { data: data.into(), ..Pes::default() };
                pictures.push(pes, None, &mut Vec::new());
                pictures.finish(&mut Vec::new());
                let track = describe_mpeg_video(&pictures).ok();
                return Ok(track.map(|track| (track, Reader::Mpeg { count: 0, group: Vec::new() })));
            }
            b"FFV1" => {
                // The header counts what is behind it, and the chunk what fills it up
                // to an even size as well.
                let count = (number(0) as usize).saturating_sub(40);
                extra_data = extra[..count.min(extra.len())].to_vec();
                Codec::FFV1
            }
            _ if prores::is_name(&name.to_ascii_lowercase()) => {
                extra_data = name.to_ascii_lowercase();
                Codec::ProRes
            }
            b"AV01" => {
                let Some((sequence, record)) = av1::setup(data) else {
                    return Ok(None);
                };
                size = (sequence.max_frame_width, sequence.max_frame_height);
                describe(sequence.colour, None);
                extra_data = record;
                Codec::Av1
            }
            upper if is_mpeg4(upper) => {
                let own = [extra, data].into_iter().find_map(|data| {
                    let headers = mpeg4::headers(data)?;
                    Some((headers, mpeg4::Info::read(headers)?))
                });
                let Some((headers, info)) = own else {
                    return Ok(None);
                };
                size = (info.width, info.height);
                describe(info.colour, info.pixel_aspect);
                extra_data = headers.to_vec();
                if upper == b"XVID" && info.maker == Maker::Unknown {
                    // Only the first versions did not say who they are, and
                    // decoders have to know.
                    extra_data.extend([0, 0, 1, start::USER_DATA]);
                    extra_data.extend(b"XviD0000");
                }
                Codec::Mpeg4
            }
            upper => {
                let rows = Raw::Rows { is_upside_down: height > 0 };
                let (order, format) = match (upper, bits) {
                    (b"I420" | b"IYUV", _) => (Raw::AsTheyAre, PixelFormat::Yuv420p),
                    (b"YV12", _) => (Raw::Swapped, PixelFormat::Yuv420p),
                    (b"NV12", _) => (Raw::AsTheyAre, PixelFormat::Nv12),
                    (b"Y800" | b"GREY" | b"Y8  ", _) => (Raw::AsTheyAre, PixelFormat::Gray),
                    (b"\0\0\0\0" | b"DIB " | b"RGB ", 24) => (rows, PixelFormat::Bgr24),
                    (b"\0\0\0\0" | b"DIB " | b"RGB ", 32) => (rows, PixelFormat::Bgra),
                    (b"\0\0\0\0" | b"DIB " | b"RGB ", _) => {
                        return Err(format!("raw pictures with {bits} bits"));
                    }
                    _ => return Err(name_of_video(&name)),
                };
                raw = Some((order, format, size));
                Codec::RawVideo(format)
            }
        };
        if size.0 == 0 || size.1 == 0 {
            return Err(format!("{} of {}x{}", codec.name(), size.0, size.1));
        }
        // What the codec says itself is exact.
        let has_own = matches!(codec, Codec::H264 | Codec::H265);
        if display.pixel_aspect.is_square() && !has_own {
            display.pixel_aspect = self.pixels(size).unwrap_or_default();
        }
        let kind = TrackKind::Video { width: size.0, height: size.1, display };
        let track = Track { id: TrackId(0), codec, kind, extra_data };
        if codec == Codec::Mpeg4 {
            let slots = Box::new(Slots::new(&track.extra_data));
            return Ok(Some((track, Reader::Slots { count: 0, slots })));
        }
        let reader = Reader::Pictures { count: 0, raw, order: None, coded: 0, shown: Vec::new() };
        Ok(Some((track, reader)))
    }

    /// The same for sound. `frames` is for what one chunk alone can't show.
    fn sound(
        &self,
        data: &[u8],
        frames: &mut Option<Frames>,
    ) -> Result<Option<(Track, Reader)>, String> {
        // A WAVEFORMATEX.
        let format = &self.format;
        let tag = u16_at(format, 0).unwrap_or(0);
        let extra = format.get(18..).unwrap_or(&[]);
        let track = |codec, sample_rate, channels, extra_data| Track {
            id: TrackId(0),
            codec,
            kind: TrackKind::Audio { sample_rate, channels },
            extra_data,
        };
        let kind = match tag {
            0x50 | 0x55 => Kind::Mpeg,
            0x2000 => Kind::Ac3,
            // With a header in front of each frame, whatever the tag says.
            0xff | 0x1600 | 0x706d if data[0] == 0xff && data.get(1).is_some_and(|b| b & 0xf6 == 0xf0) => {
                Kind::Adts
            }
            0xff | 0x1600 | 0x706d => {
                let config = AudioSpecificConfig::parse(extra).map_err(|_| "aac".to_owned())?;
                let channels = config.channels.ok_or("aac with a layout of its own")?;
                let mut track = track(Codec::Aac, config.sample_rate, channels, extra.to_vec());
                hear_aac(&mut track, data);
                return Ok(Some((track, Reader::Chunks { count: 0 })));
            }
            0xf1ac => {
                let info = metadata::read(extra).map(|metadata| metadata.stream_info);
                let info = info.or_else(|_| StreamInfo::parse(extra)).map_err(|_| "flac")?;
                let mut setup = metadata::MARKER.to_vec();
                setup.extend([0x80, 0, 0, metadata::STREAMINFO_LEN as u8]);
                setup.extend(info.to_bytes());
                let track = track(Codec::Flac, info.sample_rate, info.channels, setup);
                return Ok(Some((track, Reader::Chunks { count: 0 })));
            }
            _ => {
                let (wave, _) = parse_format(format, format.len() as u32).map_err(|_| format_name(tag))?;
                let channels = u8::try_from(wave.channels).map_err(|_| "pcm of 256 channels")?;
                let codec = wave.codec();
                let reader = Reader::Samples { size: wave.block_align(), count: 0 };
                let speakers = wave.channel_mask.map_or(Vec::new(), |mask| mask.to_le_bytes().to_vec());
                return Ok(Some((track(codec, wave.sample_rate, channels, speakers), reader)));
            }
        };
        let frames = frames.get_or_insert_with(|| Frames::new(kind, None));
        let mut out = Vec::new();
        frames.push(Pes { data: data.into(), ..Pes::default() }, Some(0), &mut out);
        if out.is_empty() {
            return Ok(None);
        }
        let sound = match frames.describe() {
            None => return Ok(None),
            Some(sound) => sound?,
        };
        let track = track(sound.codec, sound.sample_rate, sound.channels, sound.extra_data);
        let frames = Box::new(Frames::new(kind, None));
        Ok(Some((track, Reader::Frames { frames, has_started: false })))
    }
}

/// The names that encoders gave to their MPEG-4 Part 2, in capital letters.
/// `name` can also be that in a Matroska file with an AVI header.
pub(super) fn is_mpeg4(name: &[u8]) -> bool {
    const NAMES: &[u8] = b"XVIDDIVXDX50FMP4MP4VMP4SM4S23IV2DIV1BLZ0UMP4WV1FSEDGRMP4WAWVFFDSFVFW\
        DCODMVXMPM4VSMP4DXGMVIDMM4T3GEOXHDX4DM4VDMK2DYM4DIGIEPHVEM4AM4CCSN40VSPXULDXGEOV\
        SIPPSM4VXVIXDREXQMP4PLV1GLV4GMP4MNM4GTM4ZMP4";
    NAMES.chunks(4).any(|known| known == name)
}

/// The same for MPEG-1 and MPEG-2.
fn is_mpeg2(name: &[u8]) -> bool {
    matches!(name, b"MPG1" | b"MPG2" | b"MPEG" | b"M1V " | b"M2V1" | b"PIM1" | b"\x01\0\0\x10" | b"\x02\0\0\x10")
}

pub(super) fn name_of_video(name: &[u8; 4]) -> String {
    let kind = match &name.to_ascii_uppercase()[..] {
        upper if is_mpeg4(upper) => "MPEG-4 Part 2",
        b"DIV3" | b"DIV4" | b"DIV5" | b"DIV6" | b"MP43" | b"COL0" | b"COL1" | b"AP41" => {
            "Microsoft MPEG-4 version 3"
        }
        b"DIV2" | b"MP42" => "Microsoft MPEG-4 version 2",
        b"MP41" | b"MPG4" => "Microsoft MPEG-4 version 1",
        b"WMV1" | b"WMV2" | b"WMV3" | b"WVC1" => "Windows Media Video",
        b"DVSD" | b"DV25" | b"DV50" | b"DVC " => "DV",
        b"MPG1" | b"MPG2" | b"MPEG" => "MPEG-2",
        b"YUY2" | b"UYVY" | b"YVYU" => "raw 4:2:2",
        _ => return name.escape_ascii().to_string(),
    };
    format!("{kind} ({})", name.escape_ascii())
}

impl Demuxer for AviDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        loop {
            if let Some(packet) = self.ready.pop_front() {
                return Ok(Some(packet));
            }
            if self.is_over {
                return Ok(None);
            }
            match self.next_chunk()? {
                Some(chunk) => self.take(chunk, wants)?,
                None => {
                    self.is_over = true;
                    self.finish();
                }
            }
        }
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn damage(&self) -> Option<&str> {
        self.damage.as_deref()
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        Ok(Metadata { tags: self.tags.clone(), ..Metadata::default() })
    }
}
