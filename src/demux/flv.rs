//! Reading FLV (Adobe's "Flash Video File Format Specification", version
//! 10.1, annex E): what streaming programs record.
//!
//! The file is a row of tags, each with a time in milliseconds: pictures,
//! sound, or data about the file. Codecs that Adobe never gave a number, such
//! as H.265, AV1 and Opus, are there by a four-character code, as "Enhanced
//! RTMP" has it. One track of either kind is read.

use std::time::Duration;

use bytes::Bytes;

use super::{
    av1, avcc_colour, avcc_pixel_aspect, Audible, Demuxer, PacketInfo, SkippedKind, SkippedTrack,
    Source,
};
use crate::audio::format::SampleFormat;
use crate::audio::frames_to_time;
use crate::audio::hear_aac;
use crate::codec::aac::AudioSpecificConfig;
use crate::codec::ac3;
use crate::codec::flac::metadata::{self, StreamInfo, STREAMINFO_LEN};
use crate::codec::h264::{annexb, avcc};
use crate::codec::h265::{hvcc, info as h265_info};
use crate::codec::mp3::FrameHeader;
use crate::codec::opus::OpusHead;
use crate::codec::vp9::header::{parse_uncompressed_header, HeaderOutcome, HeaderState};
use crate::media::{Codec, Display, Packet, PixelAspect, Track, TrackId, TrackKind};
use crate::mux::mp4::vp9::read_vpcc;
use crate::Error;

pub(crate) const SOUND: u8 = 8;
pub(crate) const PICTURES: u8 = 9;
pub(crate) const DATA: u8 = 18;
/// In front of the bytes of each tag. Behind them are four more, with the
/// length of both together.
pub(crate) const TAG_HEADER: u64 = 11;
const TAG_END: u64 = 4;

/// How many bytes of a tag are looked at to see what it is.
const HEAD: u64 = 64;
const LONG_HEAD: u64 = 1 << 18;

/// The tracks are looked for in this many tags, and in this many milliseconds:
/// the file may say that it has sound and have none.
const SEARCH_TAGS: usize = 1000;
const SEARCH_TIME: i64 = 20_000;

/// Pictures that are looked at for the earliest time. More can't be shown
/// before the first one.
const REORDER: usize = 17;

const NANOS: i64 = 1_000_000;

struct Tag {
    kind: u8,
    is_encrypted: bool,
    /// Where its bytes are.
    start: u64,
    end: u64,
    /// In milliseconds.
    time: i64,
    /// The first of its bytes.
    head: Bytes,
}

/// What the start of a tag says about the rest.
#[derive(Debug, PartialEq)]
enum Content {
    /// The codec's setup record, from this byte on.
    Setup(Codec, usize),
    Packet { codec: Codec, at: usize, is_key: bool, delay: i64 },
    /// Nothing to play: a command, the end of a stream.
    Nothing,
    /// Something this crate has no codec for.
    Unknown(String),
}

/// One track, and what it takes to go on with it.
struct Lane {
    track: Track,
    is_video: bool,
    /// The setup record that packets are for now.
    record: Bytes,
    /// Parameter sets that the next key picture has to bring along.
    new_sets: Option<Vec<u8>>,
    /// The sound became of another kind, which a track can't.
    is_lost: bool,
    /// The earliest time of a packet, in nanoseconds.
    first: Option<i64>,
    packets: usize,
}

/// Reads an FLV file.
pub struct FlvDemuxer {
    source: Source,
    tracks: Vec<Track>,
    lanes: Vec<Lane>,
    skipped: Vec<SkippedTrack>,
    position: u64,
    /// The time in the file that is 0 for the packets.
    origin: i64,
    damage: Option<String>,
}

impl FlvDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_source(Bytes::copy_from_slice(data).into())
    }

    /// Reads a file as it goes, each packet when it is wanted.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        let header = source.read_up_to(0, 9)?;
        if header.len() < 9 || !header.starts_with(b"FLV") {
            return Err(Error::Demux("not an FLV file".into()));
        }
        let length = u32::from_be_bytes([header[5], header[6], header[7], header[8]]);
        let first = u64::from(length.max(9)) + TAG_END;
        let mut demuxer = FlvDemuxer {
            source,
            tracks: Vec::new(),
            lanes: Vec::new(),
            skipped: Vec::new(),
            position: first,
            origin: 0,
            damage: None,
        };
        demuxer.find_tracks()?;
        demuxer.position = first;
        demuxer.damage = None;
        demuxer.origin = demuxer.lanes.iter().filter_map(|lane| lane.first).min().unwrap_or(0);
        demuxer.tracks = demuxer.lanes.iter().map(|lane| lane.track.clone()).collect();
        for lane in &mut demuxer.lanes {
            (lane.new_sets, lane.is_lost) = (None, false);
            lane.record = Bytes::new();
        }
        if demuxer.tracks.is_empty() {
            return Err(if demuxer.skipped.is_empty() {
                Error::Demux("the FLV file has neither pictures nor sound".into())
            } else {
                super::no_usable_track(&demuxer.skipped)
            });
        }
        Ok(demuxer)
    }

    /// Look through the start of the file for a track of each kind.
    fn find_tracks(&mut self) -> Result<(), Error> {
        let mut begin = None;
        let mut records = [Bytes::new(), Bytes::new()];
        let mut is_video_first = None;
        for number in 0.. {
            let is_done = |lane: &Lane| lane.packets >= if lane.is_video { REORDER } else { 1 };
            if self.lanes.len() == 2 && self.lanes.iter().all(is_done) {
                break;
            }
            let Some(tag) = self.next_tag()? else { break };
            if tag.kind == DATA {
                continue;
            }
            let begin = *begin.get_or_insert(tag.time);
            if number > SEARCH_TAGS && tag.time - begin > SEARCH_TIME {
                break;
            }
            let is_video = tag.kind == PICTURES;
            let is_video_first = *is_video_first.get_or_insert(is_video);
            let record = &mut records[usize::from(is_video)];
            let time = tag.time * NANOS;
            let (track, first) = match self.content(&tag)? {
                Content::Nothing => continue,
                Content::Unknown(format) => (Err(format), None),
                Content::Packet { at, delay, .. } if self.lane(is_video).is_some() => {
                    let data = match is_video {
                        true => Bytes::new(),
                        false => self.source.read(tag.start + at as u64..tag.end)?,
                    };
                    if let Some(lane) = self.lane(is_video) {
                        if lane.packets == 0 {
                            hear_aac(&mut lane.track, &data);
                        }
                        lane.first = Some(lane.first.map_or(time + delay, |t| t.min(time + delay)));
                        lane.packets += 1;
                    }
                    continue;
                }
                Content::Setup(codec, at) => {
                    *record = self.source.read(tag.start + at as u64..tag.end)?;
                    (describe(codec, record, &[], &tag), None)
                }
                Content::Packet { codec, at, delay, .. } => {
                    let data = self.source.read(tag.start + at as u64..tag.end)?;
                    (describe(codec, record, &data, &tag), Some(time + delay))
                }
            };
            match track {
                Ok(Some(track)) if self.lane(is_video).is_none() => {
                    // In the order that their setup records are in, not that
                    // in which all is known about them.
                    let id = TrackId(1 + u32::from(is_video != is_video_first));
                    self.lanes.push(Lane {
                        track: Track { id, ..track },
                        is_video,
                        record: Bytes::new(),
                        new_sets: None,
                        is_lost: false,
                        first,
                        packets: usize::from(first.is_some()),
                    });
                }
                Ok(_) => {}
                Err(format) => self.skip(is_video, format),
            }
        }
        self.lanes.sort_by_key(|lane| lane.track.id);
        // One that turned out to be there after all.
        let has = |is_video| self.lanes.iter().any(|lane| lane.is_video == is_video);
        let (has_video, has_sound) = (has(true), has(false));
        self.skipped.retain(|track| match track.kind {
            SkippedKind::Video => !has_video,
            _ => !has_sound,
        });
        Ok(())
    }

    fn lane(&mut self, is_video: bool) -> Option<&mut Lane> {
        self.lanes.iter_mut().find(|lane| lane.is_video == is_video)
    }

    fn skip(&mut self, is_video: bool, format: String) {
        let kind = if is_video { SkippedKind::Video } else { SkippedKind::Audio };
        if self.skipped.iter().all(|track| track.kind != kind) {
            let id = if is_video { u32::from(PICTURES) } else { u32::from(SOUND) };
            self.skipped.push(SkippedTrack { id, kind, format });
        }
    }

    fn note_damage(&mut self, what: impl FnOnce() -> String) {
        self.damage.get_or_insert_with(what);
    }

    /// The tag whose header is at `position`, if there can be one.
    fn tag_at(&self, position: u64) -> Result<Option<Tag>, Error> {
        let bytes = self.source.read_up_to(position, TAG_HEADER + HEAD)?;
        let Some(header) = bytes.first_chunk::<{ TAG_HEADER as usize }>() else {
            return Ok(None);
        };
        // Two bits that are always 0, and one that says that it is encrypted.
        let kind = header[0] & 0x1f;
        if header[0] & 0xc0 != 0 || !matches!(kind, SOUND | PICTURES | DATA) {
            return Ok(None);
        }
        let start = position + TAG_HEADER;
        let end = start + u64::from(u32::from_be_bytes([0, header[1], header[2], header[3]]));
        // The highest byte of the time is behind the other three.
        let time = u32::from_be_bytes([header[7], header[4], header[5], header[6]]);
        let head = bytes.slice(TAG_HEADER as usize..);
        let length = usize::try_from(end - start).unwrap_or(usize::MAX).min(head.len());
        Ok(Some(Tag {
            kind,
            is_encrypted: header[0] & 0x20 != 0,
            start,
            end,
            // Some programs write a time before 0 as if it were a large one.
            time: i64::from(time as i32),
            head: head.slice(..length),
        }))
    }

    fn content(&self, tag: &Tag) -> Result<Content, Error> {
        if let Some(content) = tag.content(&tag.head) {
            return Ok(content);
        }
        // There may be up to 64 KB of extra data in front.
        let more = self.source.read(tag.start..tag.end.min(tag.start + LONG_HEAD))?;
        Ok(tag.content(&more).unwrap_or(Content::Nothing))
    }

    fn next_tag(&mut self) -> Result<Option<Tag>, Error> {
        loop {
            // The length of the last tag may be missing.
            if !self.source.reaches(self.position + 1)? {
                return Ok(None);
            }
            if let Some(tag) = self.tag_at(self.position)? {
                if self.source.reaches(tag.end)? {
                    self.position = tag.end + TAG_END;
                    return Ok(Some(tag));
                }
            }
            match self.find_tag(self.position + 1)? {
                Some(next) => {
                    let from = self.position;
                    self.note_damage(|| {
                        format!("{} bytes from byte {from} on make no sense", next - from)
                    });
                    self.position = next;
                }
                None => {
                    self.note_damage(|| "it was cut short: its last tag is not all there".into());
                    self.position = self.source.len();
                }
            }
        }
    }

    /// Where the next tag is that has its length behind it, after damage.
    fn find_tag(&self, from: u64) -> Result<Option<u64>, Error> {
        const STEP: u64 = 1 << 16;
        let mut start = from;
        while self.source.reaches(start + 1)? {
            let bytes = self.source.read_up_to(start, STEP + TAG_HEADER)?;
            for (at, header) in bytes.windows(TAG_HEADER as usize).enumerate().take(STEP as usize) {
                // The number of a stream is always 0.
                if !matches!(header[0], SOUND | PICTURES | DATA) || header[8..] != [0, 0, 0] {
                    continue;
                }
                let size = u32::from_be_bytes([0, header[1], header[2], header[3]]);
                let end = start + at as u64 + TAG_HEADER + u64::from(size);
                let behind = self.source.read_up_to(end, TAG_END)?;
                if behind[..] == (size + TAG_HEADER as u32).to_be_bytes() {
                    return Ok(Some(start + at as u64));
                }
            }
            start += STEP;
        }
        Ok(None)
    }

    /// A new setup record for a track that has one already.
    fn set_up(&mut self, tag: &Tag, at: usize) -> Result<(), Error> {
        let record = self.source.read(tag.start + at as u64..tag.end)?;
        let is_video = tag.kind == PICTURES;
        let Some(lane) = self.lane(is_video) else {
            return Ok(());
        };
        if lane.track.codec == Codec::Aac {
            lane.is_lost = !record.is_empty() && record[..] != lane.track.extra_data[..];
        }
        let before = if lane.record.is_empty() { &lane.track.extra_data[..] } else { &lane.record };
        if record.is_empty() || record[..] == *before {
            return Ok(());
        }
        // The packets of all others say it themselves.
        if let codec @ (Codec::H264 | Codec::H265) = lane.track.codec {
            match sets_in_packet(codec, &record, before) {
                Some(sets) => {
                    lane.new_sets = Some(sets);
                    lane.record = record;
                }
                None => lane.is_lost = true,
            }
        }
        if lane.is_lost {
            let what = if is_video { "pictures" } else { "sound" };
            let time = tag.time as f64 / 1000.0;
            self.note_damage(|| {
                format!("the {what} change to another format at {time:.1} s and are left out there")
            });
        }
        Ok(())
    }
}

impl Tag {
    /// `None` when `head` is too short to say.
    fn content(&self, head: &[u8]) -> Option<Content> {
        if self.is_encrypted {
            return Some(Content::Unknown("encrypted".into()));
        }
        let content = if self.kind == PICTURES { pictures(head)? } else { sound(head)? };
        Some(match content {
            // The codec's bytes start behind the tag's, if there are any.
            Content::Packet { at, .. } | Content::Setup(_, at)
                if at as u64 >= self.end - self.start =>
            {
                Content::Nothing
            }
            content => content,
        })
    }
}

fn i24(bytes: &[u8], at: usize) -> Option<i64> {
    let bytes = bytes.get(at..at + 3)?;
    Some(i64::from(i32::from_be_bytes([bytes[0], bytes[1], bytes[2], 0]) >> 8))
}

/// Annex E.4.3.1 of the specification, and Enhanced RTMP's additions. `None`
/// when `head` is too short.
fn pictures(head: &[u8]) -> Option<Content> {
    let first = *head.first()?;
    // 5 is a command to the player, whatever else is said.
    const COMMAND: u8 = 5;
    if first & 0x80 != 0 {
        let is_key = first >> 4 & 7 == 1;
        if first >> 4 & 7 == COMMAND {
            return Some(Content::Nothing);
        }
        let (kind, at, nanos) = extended(head, first & 0xf)?;
        let name = head.get(at..at + 4)?;
        let codec = match name {
            b"avc1" => Codec::H264,
            b"hvc1" => Codec::H265,
            b"av01" => Codec::Av1,
            b"vp09" => Codec::Vp9,
            _ => return Some(Content::Unknown(four_letters(name))),
        };
        let at = at + 4;
        let has_delay = matches!(codec, Codec::H264 | Codec::H265);
        return Some(match kind {
            0 => Content::Setup(codec, at),
            1 if has_delay => {
                let delay = i24(head, at)? * NANOS + nanos;
                Content::Packet { codec, at: at + 3, is_key, delay }
            }
            1 | 3 => Content::Packet { codec, at, is_key, delay: nanos },
            6 => Content::Unknown("several tracks in one".into()),
            _ => Content::Nothing,
        });
    }
    let is_key = matches!(first >> 4, 1 | 4);
    if first >> 4 == COMMAND {
        return Some(Content::Nothing);
    }
    Some(match first & 0xf {
        7 => match head.get(1)? {
            0 => Content::Setup(Codec::H264, 5),
            1 => {
                let delay = i24(head, 2)? * NANOS;
                Content::Packet { codec: Codec::H264, at: 5, is_key, delay }
            }
            _ => Content::Nothing,
        },
        2 => Content::Unknown("Sorenson H.263".into()),
        3 | 6 => Content::Unknown("Flash screen video".into()),
        4 | 5 => Content::Unknown("VP6".into()),
        other => Content::Unknown(format!("codec {other}")),
    })
}

/// Annex E.4.2.1, and Enhanced RTMP's additions.
fn sound(head: &[u8]) -> Option<Content> {
    let first = *head.first()?;
    let plain = |codec| Content::Packet { codec, at: 1, is_key: true, delay: 0 };
    Some(match first >> 4 {
        0 | 3 if first & 2 == 0 => plain(Codec::Pcm(SampleFormat::U8)),
        0 | 3 => plain(Codec::Pcm(SampleFormat::S16)),
        2 | 14 => plain(Codec::Mp3),
        10 => match head.get(1)? {
            0 => Content::Setup(Codec::Aac, 2),
            _ => Content::Packet { codec: Codec::Aac, at: 2, is_key: true, delay: 0 },
        },
        9 => {
            let (kind, at, delay) = extended(head, first & 0xf)?;
            let name = head.get(at..at + 4)?;
            let codec = match name {
                b"mp4a" => Codec::Aac,
                b".mp3" => Codec::Mp3,
                b"Opus" => Codec::Opus,
                b"fLaC" => Codec::Flac,
                b"ac-3" => Codec::Ac3,
                b"ec-3" => Codec::Eac3,
                _ => return Some(Content::Unknown(four_letters(name))),
            };
            match kind {
                0 => Content::Setup(codec, at + 4),
                1 => Content::Packet { codec, at: at + 4, is_key: true, delay },
                5 => Content::Unknown("several tracks in one".into()),
                _ => Content::Nothing,
            }
        }
        1 => Content::Unknown("Flash ADPCM".into()),
        4..=6 => Content::Unknown("Nellymoser".into()),
        7 => plain(Codec::Pcma),
        8 => plain(Codec::Pcmu),
        11 => Content::Unknown("Speex".into()),
        other => Content::Unknown(format!("codec {other}")),
    })
}

fn four_letters(name: &[u8]) -> String {
    name.escape_ascii().to_string()
}

/// Enhanced RTMP's packets can have extra data in front. `kind` is that of the
/// packet, as its first byte has it. Returns the kind of what is behind the
/// extra data, where that starts, and what is added to its time, in
/// nanoseconds.
fn extended(head: &[u8], mut kind: u8) -> Option<(u8, usize, i64)> {
    const EXTRA: u8 = 7;
    const EXTRA_NANOS: u8 = 0;
    let (mut at, mut nanos) = (1, 0);
    while kind == EXTRA {
        let mut size = usize::from(*head.get(at)?) + 1;
        at += 1;
        if size == 256 {
            size = usize::from(u16::from_be_bytes([*head.get(at)?, *head.get(at + 1)?])) + 1;
            at += 2;
        }
        let what = *head.get(at + size)?;
        if what >> 4 == EXTRA_NANOS && size >= 3 {
            nanos = i24(head, at)? & 0xff_ffff;
        }
        at += size + 1;
        kind = what & 0xf;
    }
    Some((kind, at, nanos))
}

/// The track that a setup record and, for codecs without one, a packet are
/// for. `Ok(None)` when it takes more than this to know, and an error with its
/// name when it can't be carried.
fn describe(codec: Codec, record: &[u8], data: &[u8], tag: &Tag) -> Result<Option<Track>, String> {
    let video = |size: (u32, u32), colour, shape: Option<PixelAspect>| {
        let display = Display { colour, pixel_aspect: shape.unwrap_or_default(), ..Display::default() };
        (TrackKind::Video { width: size.0, height: size.1, display }, record.to_vec())
    };
    let sound = |sample_rate, channels| TrackKind::Audio { sample_rate, channels };
    let damaged = |_| format!("{} with a damaged setup record", codec.name());
    if record.is_empty() && data.is_empty() {
        return Ok(None);
    }
    let (kind, extra_data) = match codec {
        Codec::H264 | Codec::H265 | Codec::Av1 | Codec::Aac | Codec::Opus | Codec::Flac
            if record.is_empty() =>
        {
            return Ok(None);
        }
        Codec::H264 => {
            let sets = avcc::annexb_parameter_sets(record).map_err(damaged)?;
            let size = annexb::sps_dimensions(&sets).ok_or("H.264 without its size")?;
            video(size, avcc_colour(record), avcc_pixel_aspect(record))
        }
        Codec::H265 => {
            let info = h265_info::from_extra_data(record).ok_or("H.265 without its size")?;
            video((info.width, info.height), info.colour, info.pixel_aspect)
        }
        Codec::Av1 => {
            let sequence = record.get(4..).and_then(av1::setup).ok_or("AV1 without its size")?.0;
            let size = (sequence.max_frame_width, sequence.max_frame_height);
            video(size, sequence.colour, None)
        }
        Codec::Vp9 => {
            let Some(size) = vp9_size(data) else {
                return Ok(None);
            };
            let (features, colour) = read_vpcc(record).unwrap_or_default();
            (video(size, colour, None).0, features)
        }
        Codec::Aac => {
            let config = AudioSpecificConfig::parse(record).map_err(damaged)?;
            let channels = config.channels.ok_or("AAC with a layout of its own")?;
            (sound(config.sample_rate, channels), record.to_vec())
        }
        Codec::Opus => {
            let head = OpusHead::parse(record).map_err(damaged)?;
            (sound(48_000, head.channels), record.to_vec())
        }
        Codec::Flac => {
            // Some leave out what stands in front of the block, or all but
            // the marker.
            let body = record.strip_prefix(metadata::MARKER).unwrap_or(record);
            let info = match <&[u8; STREAMINFO_LEN]>::try_from(body) {
                Ok(body) => StreamInfo::parse(body),
                Err(_) => metadata::read(record).map(|metadata| metadata.stream_info),
            };
            let info = info.map_err(damaged)?;
            let mut setup = metadata::MARKER.to_vec();
            setup.extend([0x80, 0, 0, STREAMINFO_LEN as u8]);
            setup.extend(info.to_bytes());
            (sound(info.sample_rate, info.channels), setup)
        }
        // Their packets say it all.
        _ if data.is_empty() => return Ok(None),
        Codec::Ac3 | Codec::Eac3 => match ac3::PacketInfo::read(data) {
            Some(info) => (sound(info.sample_rate, info.channels()), Vec::new()),
            None => return Ok(None),
        },
        Codec::Mp3 => match FrameHeader::parse(data) {
            Some(header) => (sound(header.sample_rate, header.channels), Vec::new()),
            None => return Ok(None),
        },
        _ => {
            let about = tag.head[0];
            let rate = match codec {
                // Always that of a telephone, for which there is no number.
                Codec::Pcma | Codec::Pcmu => 8_000,
                _ => [5_512, 11_025, 22_050, 44_100][usize::from(about >> 2 & 3)],
            };
            (sound(rate, 1 + (about & 1)), Vec::new())
        }
    };
    Ok(Some(Track { id: TrackId(0), codec, kind, extra_data }))
}

fn vp9_size(data: &[u8]) -> Option<(u32, u32)> {
    match parse_uncompressed_header(data, &HeaderState::default(), &[None; 8]).ok()? {
        HeaderOutcome::Frame(header) => Some((header.width, header.height)),
        HeaderOutcome::ShowExisting(_) => None,
    }
}

/// The parameter sets of `record` in the form of a packet that goes with the
/// record `before`: each behind its size. `None` when the sizes are not as
/// long, so that packets for the one don't go with the other.
fn sets_in_packet(codec: Codec, record: &[u8], before: &[u8]) -> Option<Vec<u8>> {
    let (sets, sizes) = if codec == Codec::H264 {
        let size = |record| avcc::nal_length_size(record).ok();
        (avcc::annexb_parameter_sets(record).ok()?, [size(record)?, size(before)?])
    } else {
        let size = |record| hvcc::nal_length_size(record).ok();
        (hvcc::annexb_parameter_sets(record).ok()?, [size(record)?, size(before)?])
    };
    if sizes[0] != sizes[1] {
        return None;
    }
    let mut out = Vec::new();
    for set in annexb::nal_units(&sets) {
        let length = u32::try_from(set.len()).ok()?.to_be_bytes();
        let (left_out, length) = length.split_at(4 - sizes[0]);
        if left_out.iter().any(|&byte| byte != 0) {
            return None;
        }
        out.extend(length);
        out.extend(set);
    }
    Some(out)
}

impl Demuxer for FlvDemuxer {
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
        while let Some(tag) = self.next_tag()? {
            if tag.kind == DATA {
                continue;
            }
            let (found, at, is_key, delay) = match self.content(&tag)? {
                Content::Setup(_, at) => {
                    self.set_up(&tag, at)?;
                    continue;
                }
                Content::Packet { codec, at, is_key, delay } => (codec, at, is_key, delay),
                Content::Nothing | Content::Unknown(_) => continue,
            };
            let origin = self.origin;
            let Some(lane) = self.lane(tag.kind == PICTURES) else {
                continue;
            };
            if lane.is_lost || found != lane.track.codec {
                continue;
            }
            let start = tag.start + at as u64;
            let sets = lane.new_sets.take_if(|_| is_key);
            let time = tag.time * NANOS + delay - origin;
            let info = PacketInfo {
                track: lane.track.id,
                pts: Duration::from_nanos(time.max(0) as u64),
                keyframe: is_key,
                size: tag.end - start + sets.as_ref().map_or(0, |sets| sets.len() as u64),
            };
            let data = match (wants(&info), sets) {
                (false, _) => Bytes::new(),
                (true, None) => self.source.read(start..tag.end)?,
                (true, Some(mut sets)) => {
                    sets.extend_from_slice(&self.source.read(start..tag.end)?);
                    sets.into()
                }
            };
            let PacketInfo { track, pts, keyframe, .. } = info;
            return Ok(Some(Packet { track, pts, keyframe, data }));
        }
        Ok(None)
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn damage(&self) -> Option<&str> {
        self.damage.as_deref()
    }

    fn audible(&self, track: TrackId) -> Audible {
        let lane = self.lanes.iter().find(|lane| lane.track.id == track);
        let head = lane.filter(|lane| lane.track.codec == Codec::Opus).and_then(|lane| {
            Some((lane.first?, OpusHead::parse(&lane.track.extra_data).ok()?.pre_skip))
        });
        let Some((first, pre_skip)) = head.filter(|(_, pre_skip)| *pre_skip > 0) else {
            return Audible::ALL;
        };
        let start = Duration::from_nanos((first - self.origin).max(0) as u64);
        Audible { from: start + frames_to_time(pre_skip.into(), 48_000), to: None }
    }
}
