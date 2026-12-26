//! Matroska (`.mkv`) and WebM demux.
//!
//! Reads `SimpleBlock`s (any number of tracks) and `BlockGroup`/`Block`
//! elements inside known-size `Cluster`s, under an unknown-size `Segment`
//! (our muxers never know the final size up front, so the reader has to
//! accept that shape too). ffmpeg writes a packet into a `BlockGroup` when it
//! has something to add to it, such as a `BlockDuration`, so ignoring those
//! loses real packets. Tracks whose CodecID is not known here are reported through
//! [`Demuxer::skipped`]. Laced blocks and non-default `TimestampScale` are out of
//! scope — the whole file is parsed into memory rather than streamed, which
//! matches the "cheap remux" scope this reader exists for.

use std::collections::HashMap;
use std::time::Duration;

use crate::audio::format::SampleFormat;
use crate::audio::{frames_to_time, PacketCounter};
use crate::media::time::{from_webm_ticks, WEBM_TIMESTAMP_SCALE_NS};
use crate::media::{
    Codec, Colour, Display, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use crate::mux::ebml::id;
use crate::mux::matroska::DISCARD_PADDING;
use crate::mux::mp4::opus::{self, OpusConfig};
use crate::Error;

use super::{
    avcc_colour, avcc_pixel_aspect, hvcc_colour, hvcc_pixel_aspect, no_usable_track, Audible,
    Demuxer, SkippedKind, SkippedTrack,
};

/// Bits in an uncompressed sample. A child of `Audio`.
const BIT_DEPTH: u32 = 0x6264;

pub struct MkvDemuxer {
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    audible: HashMap<TrackId, Audible>,
    packets: std::vec::IntoIter<Packet>,
}

struct RawPacket {
    track: u32,
    ticks: i64,
    keyframe: bool,
    /// Nanoseconds of padding at the end of what the block decodes to.
    discard_ns: i64,
    data: bytes::Bytes,
}

/// What a `TrackEntry` describes.
enum Entry {
    /// A track, and its `CodecDelay` in nanoseconds.
    Usable(Track, u64),
    Skipped(SkippedTrack),
}

impl MkvDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(bytes::Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(source: bytes::Bytes) -> Result<Self, Error> {
        let data: &[u8] = &source;
        let (header_id, header_size, header_body_start) = read_element(data, 0)?;
        if header_id != id::EBML {
            return Err(Error::Demux("not an EBML file".into()));
        }
        // DocType isn't load-bearing: both webm and matroska parse the same.
        let header_size =
            header_size.ok_or_else(|| Error::Demux("EBML header has unknown size".into()))?;
        let after_header = header_body_start
            .checked_add(header_size)
            .ok_or_else(|| Error::Demux("EBML header size overflows".into()))?;

        let (seg_id, seg_size, seg_body_start) = read_element(data, after_header)?;
        if seg_id != id::SEGMENT {
            return Err(Error::Demux("expected a Segment element".into()));
        }
        let seg_end = match seg_size {
            Some(size) => seg_body_start
                .checked_add(size)
                .ok_or_else(|| Error::Demux("Segment size overflows".into()))?,
            // Unknown size: our own muxers only use this for Segment, and
            // Segment is the last top-level element, so it runs to EOF.
            None => data.len(),
        };
        if seg_end > data.len() {
            return Err(Error::Demux("Segment size overruns the file".into()));
        }

        let mut entries = Vec::new();
        let mut scale_ns = WEBM_TIMESTAMP_SCALE_NS;
        let mut raw_packets = Vec::new();

        let mut pos = seg_body_start;
        while pos < seg_end {
            let (eid, body, next) = read_child(data, pos, seg_end, "Segment")?;
            match eid {
                id::INFO => scale_ns = read_timestamp_scale(body)?,
                id::TRACKS => entries = read_tracks(body)?,
                id::CLUSTER => read_cluster(&source, body, scale_ns, &mut raw_packets)?,
                // Cues, Attachments, Tags, Chapters, SeekHead: not needed to
                // recover packets, so skipped rather than rejected.
                _ => {}
            }
            pos = next;
        }

        if entries.is_empty() {
            return Err(Error::Demux("no Tracks element found".into()));
        }
        let mut tracks = Vec::new();
        let mut skipped = Vec::new();
        // In ticks for the packets, and exact for the samples.
        let mut delay_ticks: HashMap<u32, i64> = HashMap::new();
        let mut delays: HashMap<u32, u64> = HashMap::new();
        for entry in entries {
            match entry {
                Entry::Usable(track, delay) => {
                    delay_ticks.insert(track.id.0, codec_delay_to_ticks(delay)?);
                    delays.insert(track.id.0, delay);
                    tracks.push(track);
                }
                Entry::Skipped(track) => skipped.push(track),
            }
        }
        if tracks.is_empty() {
            return Err(no_usable_track(&skipped));
        }
        raw_packets.retain(|raw| !skipped.iter().any(|track| track.id == raw.track));
        // File order is decode order: packets travel as stored, and their
        // `pts` values may go up and down. Each track's delay is taken off
        // its packets now, once every Tracks element (wherever it sits) has
        // been read, and time below zero moves every track up together.
        let mut delayed = Vec::with_capacity(raw_packets.len());
        for raw in raw_packets {
            let delay = delay_ticks.get(&raw.track).copied().unwrap_or(0);
            let ticks = raw
                .ticks
                .checked_sub(delay)
                .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
            delayed.push(RawPacket { ticks, ..raw });
        }
        let smallest = delayed.iter().map(|p| p.ticks).min().unwrap_or(0);
        let shift = if smallest < 0 {
            smallest
                .checked_neg()
                .ok_or_else(|| Error::Demux("timestamp overflow".into()))?
        } else {
            0
        };
        let mut packets = Vec::with_capacity(delayed.len());
        // Padding only counts at the end, so the last block has the last say.
        let mut discards = HashMap::new();
        for raw in delayed {
            discards.insert(raw.track, raw.discard_ns);
            let ticks = raw
                .ticks
                .checked_add(shift)
                .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
            packets.push(Packet {
                track: TrackId(raw.track),
                pts: webm_ticks_to_duration(ticks)?,
                keyframe: raw.keyframe,
                data: raw.data,
            });
        }

        Ok(MkvDemuxer {
            audible: find_audible(&tracks, &delays, &discards, &packets),
            tracks,
            skipped,
            packets: packets.into_iter(),
        })
    }
}

/// What each sound track's `CodecDelay` and its last `DiscardPadding` leave
/// to be heard.
fn find_audible(
    tracks: &[Track],
    delays: &HashMap<u32, u64>,
    discards: &HashMap<u32, i64>,
    packets: &[Packet],
) -> HashMap<TrackId, Audible> {
    let of_sound: HashMap<TrackId, &Track> = tracks
        .iter()
        .filter(|track| !track.codec.is_video())
        .map(|track| (track.id, track))
        .collect();
    let mut counters: HashMap<TrackId, PacketCounter> = HashMap::new();
    for packet in packets {
        let Some(track) = of_sound.get(&packet.track) else {
            continue;
        };
        counters
            .entry(packet.track)
            .and_modify(|counter| counter.add(track, packet))
            .or_insert_with(|| PacketCounter::new(track, packet));
    }
    counters
        .into_iter()
        .map(|(id, counter)| {
            let clock = counter.clock();
            let mut delay = Duration::from_nanos(delays.get(&id.0).copied().unwrap_or(0));
            // Files from before Matroska had `CodecDelay` say it in the
            // Opus header only.
            if let (Codec::Opus, true) = (of_sound[&id].codec, delay.is_zero()) {
                let head = OpusConfig::from_head(&of_sound[&id].extra_data);
                let pre_skip = head.map_or(0, |head| u64::from(head.pre_skip));
                delay = frames_to_time(pre_skip, opus::RATE);
            }
            let from = if delay.is_zero() {
                Duration::ZERO
            } else {
                clock.time(0).saturating_add(delay)
            };
            let discard = discards.get(&id.0).copied().unwrap_or(0);
            let to = u64::try_from(discard).ok().filter(|&discard| discard > 0).map(|discard| {
                clock.time(clock.count()).saturating_sub(Duration::from_nanos(discard))
            });
            (id, Audible { from, to })
        })
        .collect()
}

impl Demuxer for MkvDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        Ok(self.packets.next())
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn audible(&self, track: TrackId) -> Audible {
        self.audible.get(&track).copied().unwrap_or(Audible::ALL)
    }
}

fn read_timestamp_scale(info: &[u8]) -> Result<u64, Error> {
    let mut pos = 0;
    while pos < info.len() {
        let (eid, body, next) = read_child(info, pos, info.len(), "Info")?;
        if eid == id::TIMESTAMP_SCALE {
            return Ok(read_uint(body));
        }
        pos = next;
    }
    Ok(WEBM_TIMESTAMP_SCALE_NS)
}

fn read_tracks(tracks_body: &[u8]) -> Result<Vec<Entry>, Error> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < tracks_body.len() {
        let (eid, body, next) = read_child(tracks_body, pos, tracks_body.len(), "Tracks")?;
        if eid == id::TRACK_ENTRY {
            out.push(read_track_entry(body)?);
        }
        pos = next;
    }
    Ok(out)
}

fn read_track_entry(entry: &[u8]) -> Result<Entry, Error> {
    let mut number: Option<u32> = None;
    let mut codec_id: Option<String> = None;
    let mut extra_data = Vec::new();
    let mut video: Option<(u32, u32, Display, Option<PixelAspect>)> = None;
    let mut audio: Option<Audio> = None;
    let mut codec_delay: Option<u64> = None;

    let mut pos = 0;
    while pos < entry.len() {
        let (eid, body, next) = read_child(entry, pos, entry.len(), "TrackEntry")?;

        match eid {
            id::TRACK_NUMBER => number = Some(read_uint(body) as u32),
            id::CODEC_ID => {
                codec_id = Some(
                    std::str::from_utf8(body)
                        .map_err(|_| Error::Demux("CodecID is not valid UTF-8".into()))?
                        .to_string(),
                )
            }
            id::CODEC_PRIVATE => extra_data = body.to_vec(),
            id::CODEC_DELAY => codec_delay = Some(read_uint(body)),
            id::VIDEO => video = Some(read_video(body)?),
            id::AUDIO => audio = Some(read_audio(body)?),
            _ => {}
        }
        pos = next;
    }

    let number = number.ok_or_else(|| Error::Demux("TrackEntry missing TrackNumber".into()))?;
    let codec_id = codec_id.ok_or_else(|| Error::Demux("TrackEntry missing CodecID".into()))?;
    let bit_depth = audio.as_ref().and_then(|audio| audio.bit_depth);
    let Some(codec) = codec_from_matroska_id(&codec_id, bit_depth) else {
        let kind = match (&video, &audio) {
            (Some(_), _) => SkippedKind::Video,
            (None, Some(_)) => SkippedKind::Audio,
            (None, None) => SkippedKind::Other,
        };
        return Ok(Entry::Skipped(SkippedTrack {
            id: number,
            kind,
            format: codec_id,
        }));
    };

    let kind = if let Some((width, height, mut display, stated_aspect)) = video {
        if let Some(pixel_aspect) = stated_aspect {
            display.pixel_aspect = pixel_aspect;
        } else if codec == Codec::H264 {
            display.pixel_aspect = avcc_pixel_aspect(&extra_data).unwrap_or_default();
        } else if codec == Codec::H265 {
            display.pixel_aspect = hvcc_pixel_aspect(&extra_data).unwrap_or_default();
        }
        if codec == Codec::H264 {
            display.colour = display.colour.or(avcc_colour(&extra_data));
        } else if codec == Codec::H265 {
            display.colour = display.colour.or(hvcc_colour(&extra_data));
        }
        TrackKind::Video {
            width,
            height,
            display,
        }
    } else if let Some(audio) = audio {
        TrackKind::Audio {
            sample_rate: audio.sample_rate,
            channels: audio.channels,
        }
    } else {
        return Err(Error::Demux(format!(
            "TrackEntry {number} has neither Video nor Audio"
        )));
    };

    let track = Track {
        id: TrackId(number),
        codec,
        kind,
        extra_data,
    };
    Ok(Entry::Usable(track, codec_delay.unwrap_or(0)))
}

fn read_video(body: &[u8]) -> Result<(u32, u32, Display, Option<PixelAspect>), Error> {
    let mut width = None;
    let mut height = None;
    let mut display = Display::default();
    let mut display_width = None;
    let mut display_height = None;
    let mut display_unit = None;
    let mut pos = 0;
    while pos < body.len() {
        let (eid, child, next) = read_child(body, pos, body.len(), "Video")?;
        match eid {
            id::PIXEL_WIDTH => width = Some(read_uint(child) as u32),
            id::PIXEL_HEIGHT => height = Some(read_uint(child) as u32),
            id::DISPLAY_WIDTH => display_width = Some(read_uint(child)),
            id::DISPLAY_HEIGHT => display_height = Some(read_uint(child)),
            id::DISPLAY_UNIT => display_unit = Some(read_uint(child)),
            id::COLOUR => display.colour = read_colour(child)?,
            id::PROJECTION => display.rotation = read_projection(child)?,
            _ => {}
        }
        pos = next;
    }
    let (w, h) = match (width, height) {
        (Some(w), Some(h)) => (w, h),
        _ => return Err(Error::Demux("Video element missing dimensions".into())),
    };
    // With DisplayUnit 0 to 3 the defaults fill a missing display size with
    // the stored size, which makes square pixels. Any other unit states
    // nothing, so the caller may fall back to the SPS.
    let pixel_aspect = if display_unit.unwrap_or(0) <= 3 {
        let display_width = display_width.unwrap_or(u64::from(w));
        let display_height = display_height.unwrap_or(u64::from(h));
        let wide = u128::from(h) * u128::from(display_width);
        let high = u128::from(w) * u128::from(display_height);
        u64::try_from(wide)
            .ok()
            .zip(u64::try_from(high).ok())
            .and_then(|(wide, high)| PixelAspect::new(wide, high))
    } else {
        None
    };
    Ok((w, h, display, pixel_aspect))
}

fn read_colour(body: &[u8]) -> Result<Colour, Error> {
    let mut colour = Colour::default();
    let mut pos = 0;
    while pos < body.len() {
        let (eid, child, next) = read_child(body, pos, body.len(), "Colour")?;
        match eid {
            id::MATRIX_COEFFICIENTS => colour.matrix = Colour::code(read_uint(child)),
            id::RANGE => {
                colour.full_range = match read_uint(child) {
                    1 => Some(false),
                    2 => Some(true),
                    _ => None,
                }
            }
            id::TRANSFER_CHARACTERISTICS => colour.transfer = Colour::code(read_uint(child)),
            id::PRIMARIES => colour.primaries = Colour::code(read_uint(child)),
            _ => {}
        }
        pos = next;
    }
    Ok(colour)
}

fn read_projection(body: &[u8]) -> Result<Rotation, Error> {
    let mut kind = 0u64;
    let mut yaw = 0.0f64;
    let mut pitch = 0.0f64;
    let mut roll = 0.0f64;
    let mut pos = 0;
    while pos < body.len() {
        let (eid, child, next) = read_child(body, pos, body.len(), "Projection")?;
        match eid {
            id::PROJECTION_TYPE => kind = read_uint(child),
            id::PROJECTION_POSE_YAW => yaw = read_float(child)?,
            id::PROJECTION_POSE_PITCH => pitch = read_float(child)?,
            id::PROJECTION_POSE_ROLL => roll = read_float(child)?,
            _ => {}
        }
        pos = next;
    }
    if kind != 0 || yaw != 0.0 || pitch != 0.0 {
        return Ok(Rotation::Unsupported);
    }
    // Matroska roll counts the opposite way to our clockwise turn.
    const HALF: f64 = 0.5;
    Ok(if (roll - 90.0).abs() <= HALF {
        Rotation::Clockwise270
    } else if (roll + 90.0).abs() <= HALF {
        Rotation::Clockwise90
    } else if (roll - 180.0).abs() <= HALF || (roll + 180.0).abs() <= HALF {
        Rotation::Half
    } else if roll.abs() <= HALF {
        Rotation::None
    } else {
        Rotation::Unsupported
    })
}

struct Audio {
    sample_rate: u32,
    channels: u8,
    bit_depth: Option<u64>,
}

fn read_audio(body: &[u8]) -> Result<Audio, Error> {
    let mut sample_rate = None;
    let mut channels = None;
    let mut bit_depth = None;
    let mut pos = 0;
    while pos < body.len() {
        let (eid, child, next) = read_child(body, pos, body.len(), "Audio")?;
        match eid {
            id::SAMPLING_FREQUENCY => sample_rate = Some(read_float(child)? as u32),
            id::CHANNELS => channels = Some(read_uint(child) as u8),
            BIT_DEPTH => bit_depth = Some(read_uint(child)),
            _ => {}
        }
        pos = next;
    }
    match (sample_rate, channels) {
        (Some(sample_rate), Some(channels)) => Ok(Audio {
            sample_rate,
            channels,
            bit_depth,
        }),
        _ => Err(Error::Demux(
            "Audio element missing sample rate or channels".into(),
        )),
    }
}

fn read_cluster(
    source: &bytes::Bytes,
    cluster: &[u8],
    scale_ns: u64,
    packets: &mut Vec<RawPacket>,
) -> Result<(), Error> {
    if scale_ns != WEBM_TIMESTAMP_SCALE_NS {
        return Err(Error::Demux(format!(
            "TimestampScale {scale_ns} ns is not supported; only {WEBM_TIMESTAMP_SCALE_NS} (1 ms) is"
        )));
    }

    let mut base_ticks: Option<u64> = None;
    let mut pos = 0;
    while pos < cluster.len() {
        let (eid, body, next) = read_child(cluster, pos, cluster.len(), "Cluster")?;

        match eid {
            id::TIMESTAMP => base_ticks = Some(read_uint(body)),
            id::SIMPLE_BLOCK => {
                let base = base_ticks
                    .ok_or_else(|| Error::Demux("SimpleBlock before Cluster Timestamp".into()))?;
                packets.push(read_simple_block(source, body, base)?);
            }
            id::BLOCK_GROUP => {
                let base = base_ticks
                    .ok_or_else(|| Error::Demux("BlockGroup before Cluster Timestamp".into()))?;
                packets.push(read_block_group(source, body, base)?);
            }
            _ => {}
        }
        pos = next;
    }
    Ok(())
}

fn read_simple_block(
    source: &bytes::Bytes,
    block: &[u8],
    base_ticks: u64,
) -> Result<RawPacket, Error> {
    let (track, ticks, flags, data) = parse_block_header(block, base_ticks, "SimpleBlock")?;
    Ok(RawPacket {
        track,
        ticks,
        keyframe: flags & 0x80 != 0,
        discard_ns: 0,
        data: source.slice_ref(data),
    })
}

/// A `BlockGroup`: exactly one `Block`, whose keyframe flag comes from the
/// absence of a `ReferenceBlock` rather than from the block header.
fn read_block_group(
    source: &bytes::Bytes,
    group: &[u8],
    base_ticks: u64,
) -> Result<RawPacket, Error> {
    let mut block: Option<&[u8]> = None;
    let mut has_reference = false;
    let mut discard_ns = 0;
    let mut pos = 0;
    while pos < group.len() {
        let (eid, body, next) = read_child(group, pos, group.len(), "BlockGroup")?;
        match eid {
            id::BLOCK => {
                if block.is_some() {
                    return Err(Error::Demux("BlockGroup has more than one Block".into()));
                }
                block = Some(body);
            }
            id::REFERENCE_BLOCK => has_reference = true,
            DISCARD_PADDING => discard_ns = read_int(body),
            // BlockDuration, ReferencePriority and codec state do not affect
            // packet bytes or timestamps here; PTS suffices for remux.
            _ => {}
        }
        pos = next;
    }
    let block = block.ok_or_else(|| Error::Demux("BlockGroup has no Block".into()))?;
    let (track, ticks, _flags, data) = parse_block_header(block, base_ticks, "Block")?;
    Ok(RawPacket {
        track,
        ticks,
        keyframe: !has_reference,
        discard_ns,
        data: source.slice_ref(data),
    })
}

/// Parses the common `Block`/`SimpleBlock` header:
/// `(track number, absolute ticks as a signed number, flags, payload)`.
fn parse_block_header<'a>(
    block: &'a [u8],
    base_ticks: u64,
    what: &str,
) -> Result<(u32, i64, u8, &'a [u8]), Error> {
    let (track, n) = read_vint_size(block, 0)
        .ok_or_else(|| Error::Demux(format!("{what}: truncated track number")))?;
    let rest = &block[n..];
    if rest.len() < 3 {
        return Err(Error::Demux(format!("{what} shorter than its header")));
    }
    let rel_ts = i16::from_be_bytes([rest[0], rest[1]]);
    let flags = rest[2];
    if flags & 0x06 != 0 {
        return Err(Error::Demux(format!("laced {what} is not supported")));
    }
    let base = i64::try_from(base_ticks)
        .map_err(|_| Error::Demux(format!("{what}: timestamp overflow")))?;
    let ticks = base
        .checked_add(i64::from(rel_ts))
        .ok_or_else(|| Error::Demux(format!("{what}: timestamp overflow")))?;
    Ok((track as u32, ticks, flags, &rest[3..]))
}

/// Codec delay in ticks: `CodecDelay` rounded to the nearest whole
/// millisecond, halves up.
fn codec_delay_to_ticks(delay_ns: u64) -> Result<i64, Error> {
    let ms = delay_ns
        .checked_add(500_000)
        .ok_or_else(|| Error::Demux("CodecDelay overflows".into()))?
        / 1_000_000;
    i64::try_from(ms).map_err(|_| Error::Demux("CodecDelay overflows".into()))
}

/// Convert non-negative WebM ticks to a job-timeline duration, checking
/// the multiplication `from_webm_ticks` does without a check.
fn webm_ticks_to_duration(ticks: i64) -> Result<Duration, Error> {
    let ticks =
        u64::try_from(ticks).map_err(|_| Error::Demux("timestamp overflow".into()))?;
    if ticks.checked_mul(WEBM_TIMESTAMP_SCALE_NS).is_none() {
        return Err(Error::Demux("timestamp overflow".into()));
    }
    Ok(from_webm_ticks(ticks))
}

/// The codec behind a CodecID, or `None` for one this crate does not know.
/// For raw samples the ID leaves the width open, and `bit_depth` says it.
fn codec_from_matroska_id(codec_id: &str, bit_depth: Option<u64>) -> Option<Codec> {
    Some(match codec_id {
        "V_MPEG4/ISO/AVC" => Codec::H264,
        "V_MPEGH/ISO/HEVC" => Codec::H265,
        "V_AV1" => Codec::Av1,
        "V_VP9" => Codec::Vp9,
        "V_MJPEG" => Codec::Mjpeg,
        "V_VP8" => Codec::Vp8,
        "A_AAC" => Codec::Aac,
        "A_OPUS" => Codec::Opus,
        "A_VORBIS" => Codec::Vorbis,
        "A_FLAC" => Codec::Flac,
        "A_MPEG/L3" => Codec::Mp3,
        "A_MPEG/L2" | "A_MPEG/L1" => Codec::Mp2,
        "A_PCM/INT/LIT" => Codec::Pcm(match bit_depth? {
            8 => SampleFormat::U8,
            16 => SampleFormat::S16,
            24 => SampleFormat::S24,
            32 => SampleFormat::S32,
            _ => return None,
        }),
        "A_PCM/FLOAT/IEEE" => Codec::Pcm(match bit_depth? {
            32 => SampleFormat::F32,
            64 => SampleFormat::F64,
            _ => return None,
        }),
        _ => return None,
    })
}

/// An unsigned integer. EBML allows at most 8 bytes, so of a longer one only
/// the last 8 count.
fn read_uint(body: &[u8]) -> u64 {
    let start = body.len().saturating_sub(8);
    body[start..]
        .iter()
        .fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
}

/// A signed integer, whose first bit is its sign.
fn read_int(body: &[u8]) -> i64 {
    let unused = 64 - 8 * body.len().min(8) as u32;
    // Shifting by all 64 bits, for an empty body, gives 0.
    let top = read_uint(body).checked_shl(unused).unwrap_or(0) as i64;
    top.checked_shr(unused).unwrap_or(0)
}

/// One child element at `pos`: `(id, body, offset just past it)`.
///
/// Everything that reads children goes through here, so one that claims to
/// run past `parent_end` is an error everywhere.
fn read_child<'a>(
    data: &'a [u8],
    pos: usize,
    parent_end: usize,
    parent: &str,
) -> Result<(u32, &'a [u8], usize), Error> {
    let (eid, size, body_start) = read_element(data, pos)?;
    let size = size.ok_or_else(|| Error::Demux(format!("{parent} child has unknown size")))?;
    let body_end = body_start
        .checked_add(size)
        .ok_or_else(|| Error::Demux(format!("{parent} child size overflows")))?;
    if body_end > parent_end {
        return Err(Error::Demux(format!("{parent} child overruns parent")));
    }
    Ok((eid, &data[body_start..body_end], body_end))
}

fn read_float(body: &[u8]) -> Result<f64, Error> {
    match body.len() {
        0 => Ok(0.0),
        4 => Ok(f32::from_be_bytes(body.try_into().unwrap()) as f64),
        8 => Ok(f64::from_be_bytes(body.try_into().unwrap())),
        n => Err(Error::Demux(format!("float element has odd length {n}"))),
    }
}

/// Read one element at `pos`: `(id, size, body_start)`. `size` is `None` for
/// an EBML "unknown size" marker.
fn read_element(data: &[u8], pos: usize) -> Result<(u32, Option<usize>, usize), Error> {
    let (id, id_len) = read_vint_id(data, pos)
        .ok_or_else(|| Error::Demux(format!("truncated element ID at offset {pos}")))?;
    let size_pos = pos
        .checked_add(id_len)
        .ok_or_else(|| Error::Demux(format!("element ID overflows at offset {pos}")))?;
    let (size, size_len) = read_vint_size(data, size_pos)
        .ok_or_else(|| Error::Demux(format!("truncated element size at offset {pos}")))?;
    let body_start = size_pos
        .checked_add(size_len)
        .ok_or_else(|| Error::Demux(format!("element size overflows at offset {pos}")))?;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    Ok((
        id,
        if unknown { None } else { Some(size as usize) },
        body_start,
    ))
}

/// Read an EBML ID VINT: length bytes, marker bit kept as part of the value
/// (element IDs are matched against their raw on-wire form).
fn read_vint_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = (1..=4).find(|&l| first & (0x80 >> (l - 1)) != 0)?;
    let bytes = data.get(pos..pos + len)?;
    let mut value = 0u32;
    for &b in bytes {
        value = (value << 8) | b as u32;
    }
    Some((value, len))
}

/// Read an EBML size VINT: length bytes, marker bit masked off.
fn read_vint_size(data: &[u8], pos: usize) -> Option<(u64, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = (1..=8).find(|&l| first & (0x80 >> (l - 1)) != 0)?;
    let bytes = data.get(pos..pos + len)?;
    let mut value = (first & (0xFFu16 >> len) as u8) as u64;
    for &b in &bytes[1..] {
        value = (value << 8) | b as u64;
    }
    Some((value, len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mux::MkvMuxer;
    use std::time::Duration;

    const CODEC_DELAY_FIXTURE: &[u8] =
        include_bytes!("../../tests/fixtures/x264-aac-352x288-codecdelay.mkv");

    fn display_elements(
        width: Option<u64>,
        height: Option<u64>,
        unit: Option<u64>,
    ) -> Vec<u8> {
        use crate::mux::ebml;
        let mut out = Vec::new();
        if let Some(width) = width {
            ebml::write_uint(&mut out, id::DISPLAY_WIDTH, width);
        }
        if let Some(height) = height {
            ebml::write_uint(&mut out, id::DISPLAY_HEIGHT, height);
        }
        if let Some(unit) = unit {
            ebml::write_uint(&mut out, id::DISPLAY_UNIT, unit);
        }
        out
    }

    fn sps_private(aspect: Option<(u16, u16)>) -> Vec<u8> {
        use crate::codec::h264::{annexb::test_sps::sps_stream_with_aspect, avcc};
        use crate::mux::ebml;
        let mut parameter_sets = sps_stream_with_aspect(
            Some((false, Some((1, 1, 1)))),
            aspect,
        );
        parameter_sets.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE]);
        let record = avcc::parameter_set_record(&parameter_sets).unwrap();
        let mut private = Vec::new();
        ebml::write_bytes(&mut private, id::CODEC_PRIVATE, &record);
        private
    }

    fn h264_track() -> Track {
        Track {
            id: TrackId(1),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 1920,
                height: 1080,
                display: Display::default(),
            },
            extra_data: vec![0, 0, 0, 1, 0x67, 0x64],
        }
    }

    #[test]
    fn parses_track_and_packets_from_our_own_muxer() {
        let mut m = MkvMuxer::new(Vec::new(), vec![h264_track()]).unwrap();
        m.write_packet(&Packet {
            track: TrackId(1),
            pts: Duration::from_millis(0),
            keyframe: true,
            data: bytes::Bytes::from_static(&[1, 2, 3]),
        })
        .unwrap();
        m.write_packet(&Packet {
            track: TrackId(1),
            pts: Duration::from_millis(40),
            keyframe: false,
            data: bytes::Bytes::from_static(&[4, 5]),
        })
        .unwrap();
        m.flush().unwrap();
        let bytes = m.into_writer_for_test();

        let mut demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(demux.tracks().len(), 1);
        assert_eq!(demux.tracks()[0].codec, Codec::H264);
        assert_eq!(demux.tracks()[0].extra_data, h264_track().extra_data);

        let p0 = demux.read_packet().unwrap().unwrap();
        assert_eq!(p0.pts, Duration::from_millis(0));
        assert!(p0.keyframe);
        assert_eq!(&p0.data[..], &[1, 2, 3]);

        let p1 = demux.read_packet().unwrap().unwrap();
        assert_eq!(p1.pts, Duration::from_millis(40));
        assert!(!p1.keyframe);
        assert_eq!(&p1.data[..], &[4, 5]);

        assert!(demux.read_packet().unwrap().is_none());
    }

    /// A minimal Matroska file with room for extra bytes in its Info,
    /// TrackEntry and Video children, built with the EBML writer primitives
    /// rather than `MkvMuxer` so the tests can produce shapes our own muxer
    /// never emits.
    fn raw_mkv(
        info_extra: &[u8],
        entry_extra: &[u8],
        video_extra: &[u8],
        cluster_children: &[u8],
    ) -> Vec<u8> {
        use crate::mux::ebml;
        let mut out = Vec::new();
        let mut header = Vec::new();
        ebml::write_string(&mut header, id::DOC_TYPE, "matroska");
        ebml::write_master(&mut out, id::EBML, &header);

        let mut info = Vec::new();
        info.extend_from_slice(info_extra);
        ebml::write_uint(&mut info, id::TIMESTAMP_SCALE, 1_000_000);

        let mut entry = Vec::new();
        ebml::write_uint(&mut entry, id::TRACK_NUMBER, 1);
        ebml::write_uint(&mut entry, id::TRACK_TYPE, 1);
        ebml::write_string(&mut entry, id::CODEC_ID, "V_MPEG4/ISO/AVC");
        entry.extend_from_slice(entry_extra);
        let mut video = Vec::new();
        ebml::write_uint(&mut video, id::PIXEL_WIDTH, 16);
        ebml::write_uint(&mut video, id::PIXEL_HEIGHT, 16);
        video.extend_from_slice(video_extra);
        ebml::write_master(&mut entry, id::VIDEO, &video);
        let mut tracks = Vec::new();
        ebml::write_master(&mut tracks, id::TRACK_ENTRY, &entry);

        let mut cluster = Vec::new();
        cluster.extend_from_slice(cluster_children);

        let mut segment = Vec::new();
        ebml::write_master(&mut segment, id::INFO, &info);
        ebml::write_master(&mut segment, id::TRACKS, &tracks);
        ebml::write_master(&mut segment, id::CLUSTER, &cluster);
        ebml::write_master(&mut out, id::SEGMENT, &segment);
        out
    }

    /// A minimal Matroska file whose cluster contains the given children.
    fn mkv_with_cluster_children(cluster_children: &[u8]) -> Vec<u8> {
        raw_mkv(&[], &[], &[], cluster_children)
    }

    fn track_display(tracks: &[Track]) -> Display {
        match tracks[0].kind {
            TrackKind::Video { display, .. } => display,
            TrackKind::Audio { .. } => panic!("expected video"),
        }
    }

    fn block_body(rel_ts: i16, flags: u8, data: &[u8]) -> Vec<u8> {
        use crate::mux::ebml;
        let mut body = Vec::new();
        ebml::write_size(&mut body, 1);
        body.extend_from_slice(&rel_ts.to_be_bytes());
        body.push(flags);
        body.extend_from_slice(data);
        body
    }

    #[test]
    fn keeps_decode_order_with_non_monotonic_timestamps() {
        let mut m = MkvMuxer::new(Vec::new(), vec![h264_track()]).unwrap();
        for (i, ms) in [0u64, 120, 40, 80].into_iter().enumerate() {
            m.write_packet(&Packet {
                track: TrackId(1),
                pts: Duration::from_millis(ms),
                keyframe: i == 0,
                data: bytes::Bytes::copy_from_slice(&[i as u8]),
            })
            .unwrap();
        }
        m.flush().unwrap();
        let bytes = m.into_writer_for_test();

        let mut demux = MkvDemuxer::new(&bytes).unwrap();
        for (i, ms) in [0u64, 120, 40, 80].into_iter().enumerate() {
            let pkt = demux.read_packet().unwrap().unwrap();
            assert_eq!(pkt.pts, Duration::from_millis(ms));
            assert_eq!(&pkt.data[..], &[i as u8]);
        }
        assert!(demux.read_packet().unwrap().is_none());
    }

    #[test]
    fn reads_block_groups_without_dropping_packets() {
        use crate::mux::ebml;
        let mut cluster = Vec::new();
        ebml::write_uint(&mut cluster, id::TIMESTAMP, 100);
        let simple = block_body(0, 0x80, &[1, 2, 3]);
        ebml::write_bytes(&mut cluster, id::SIMPLE_BLOCK, &simple);
        // A picture in a BlockGroup, for its BlockDuration. The ReferenceBlock
        // says that it is not a key picture.
        let grouped = block_body(40, 0x00, &[4, 5]);
        let mut group = Vec::new();
        ebml::write_bytes(&mut group, id::BLOCK, &grouped);
        ebml::write_uint(&mut group, id::BLOCK_DURATION, 40);
        ebml::write_uint(&mut group, id::REFERENCE_BLOCK, 0);
        ebml::write_master(&mut cluster, id::BLOCK_GROUP, &group);
        // A trailing plain block makes sure the group does not disturb the
        // cluster walk either.
        let tail = block_body(80, 0x00, &[6]);
        ebml::write_bytes(&mut cluster, id::SIMPLE_BLOCK, &tail);

        let bytes = mkv_with_cluster_children(&cluster);
        let mut demux = MkvDemuxer::new(&bytes).unwrap();
        let p0 = demux.read_packet().unwrap().unwrap();
        assert_eq!(p0.pts, Duration::from_millis(100));
        assert!(p0.keyframe);
        assert_eq!(&p0.data[..], &[1, 2, 3]);

        let p1 = demux.read_packet().unwrap().unwrap();
        assert_eq!(p1.pts, Duration::from_millis(140));
        assert!(!p1.keyframe, "a ReferenceBlock makes the picture non-key");
        assert_eq!(&p1.data[..], &[4, 5]);

        let p2 = demux.read_packet().unwrap().unwrap();
        assert_eq!(p2.pts, Duration::from_millis(180));
        assert_eq!(&p2.data[..], &[6]);
        assert!(demux.read_packet().unwrap().is_none());
    }

    #[test]
    fn a_block_group_without_references_is_a_keyframe() {
        use crate::mux::ebml;
        let mut cluster = Vec::new();
        ebml::write_uint(&mut cluster, id::TIMESTAMP, 0);
        let grouped = block_body(0, 0x00, &[9, 8, 7]);
        let mut group = Vec::new();
        ebml::write_bytes(&mut group, id::BLOCK, &grouped);
        ebml::write_master(&mut cluster, id::BLOCK_GROUP, &group);

        let bytes = mkv_with_cluster_children(&cluster);
        let mut demux = MkvDemuxer::new(&bytes).unwrap();
        let pkt = demux.read_packet().unwrap().unwrap();
        assert!(pkt.keyframe);
        assert_eq!(pkt.pts, Duration::from_millis(0));
        assert_eq!(&pkt.data[..], &[9, 8, 7]);
    }

    #[test]
    fn a_block_group_without_a_block_is_rejected() {
        use crate::mux::ebml;
        let mut cluster = Vec::new();
        ebml::write_uint(&mut cluster, id::TIMESTAMP, 0);
        let mut group = Vec::new();
        ebml::write_uint(&mut group, id::BLOCK_DURATION, 40);
        ebml::write_master(&mut cluster, id::BLOCK_GROUP, &group);
        let bytes = mkv_with_cluster_children(&cluster);
        assert!(MkvDemuxer::new(&bytes).is_err());
    }

    #[test]
    fn rejects_non_ebml_input() {
        assert!(MkvDemuxer::new(&[0xff; 16]).is_err());
    }

    /// WebM differs from Matroska only in DocType and its codec list, so this
    /// reader covers both — which is what `registry::support` claims for
    /// `Container::WebM`'s read cell, and what lets `liteenc probe` open a
    /// `.webm` this crate just wrote.
    #[test]
    fn reads_back_a_webm_written_by_the_webm_muxer() {
        let track = Track {
            id: TrackId(1),
            codec: Codec::Av1,
            kind: TrackKind::Video {
                width: 640,
                height: 360,
                display: Display::default(),
            },
            extra_data: vec![0x81, 0x00, 0x0c, 0x00],
        };

        let mut bytes = Vec::new();
        let mut m = crate::mux::WebmMuxer::new(&mut bytes, vec![track]).unwrap();
        m.write_packet(&Packet {
            track: TrackId(1),
            pts: Duration::from_millis(0),
            keyframe: true,
            data: bytes::Bytes::from_static(&[7, 7, 7]),
        })
        .unwrap();
        m.finalize().unwrap();

        let mut demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(demux.tracks().len(), 1);
        assert_eq!(demux.tracks()[0].codec, Codec::Av1);
        let pkt = demux.read_packet().unwrap().unwrap();
        assert_eq!(&pkt.data[..], &[7, 7, 7]);
        assert!(demux.read_packet().unwrap().is_none());
    }

    #[test]
    fn reads_projection_roll_in_the_opposite_clockwise_direction() {
        use crate::mux::ebml;
        let cases = [
            (90.0, Rotation::Clockwise270),
            (-90.0, Rotation::Clockwise90),
            (180.0, Rotation::Half),
            (-180.0, Rotation::Half),
            (90.4, Rotation::Clockwise270),
            (-89.6, Rotation::Clockwise90),
            (0.0, Rotation::None),
            (45.0, Rotation::Unsupported),
        ];
        for (roll, expected) in cases {
            let mut proj = Vec::new();
            ebml::write_float(&mut proj, id::PROJECTION_POSE_ROLL, roll);
            let mut video_extra = Vec::new();
            ebml::write_master(&mut video_extra, id::PROJECTION, &proj);
            let bytes = raw_mkv(&[], &[], &video_extra, &[]);
            let demux = MkvDemuxer::new(&bytes).unwrap();
            assert_eq!(
                track_display(demux.tracks()).rotation,
                expected,
                "roll {roll}"
            );
        }

        let mut proj = Vec::new();
        ebml::write_float(&mut proj, id::PROJECTION_POSE_ROLL, 90.0);
        ebml::write_float(&mut proj, id::PROJECTION_POSE_YAW, 5.0);
        let mut video_extra = Vec::new();
        ebml::write_master(&mut video_extra, id::PROJECTION, &proj);
        let demux = MkvDemuxer::new(&raw_mkv(&[], &[], &video_extra, &[])).unwrap();
        assert_eq!(track_display(demux.tracks()).rotation, Rotation::Unsupported);

        let mut proj = Vec::new();
        ebml::write_uint(&mut proj, id::PROJECTION_TYPE, 1);
        let mut video_extra = Vec::new();
        ebml::write_master(&mut video_extra, id::PROJECTION, &proj);
        let demux = MkvDemuxer::new(&raw_mkv(&[], &[], &video_extra, &[])).unwrap();
        assert_eq!(track_display(demux.tracks()).rotation, Rotation::Unsupported);
    }

    #[test]
    fn reads_colour_elements_and_reports_unknown_values() {
        use crate::mux::ebml;
        let mut colour = Vec::new();
        ebml::write_uint(&mut colour, id::MATRIX_COEFFICIENTS, 9);
        ebml::write_uint(&mut colour, id::RANGE, 2);
        ebml::write_uint(&mut colour, id::TRANSFER_CHARACTERISTICS, 18);
        ebml::write_uint(&mut colour, id::PRIMARIES, 9);
        let mut video_extra = Vec::new();
        ebml::write_master(&mut video_extra, id::COLOUR, &colour);
        let demux = MkvDemuxer::new(&raw_mkv(&[], &[], &video_extra, &[])).unwrap();
        assert_eq!(
            track_display(demux.tracks()).colour,
            Colour {
                primaries: 9,
                transfer: 18,
                matrix: 9,
                full_range: Some(true),
            }
        );

        let mut colour = Vec::new();
        ebml::write_uint(&mut colour, id::MATRIX_COEFFICIENTS, 300);
        ebml::write_uint(&mut colour, id::RANGE, 7);
        let mut video_extra = Vec::new();
        ebml::write_master(&mut video_extra, id::COLOUR, &colour);
        let demux = MkvDemuxer::new(&raw_mkv(&[], &[], &video_extra, &[])).unwrap();
        assert_eq!(
            track_display(demux.tracks()).colour,
            Colour {
                matrix: 2,
                ..Colour::default()
            }
        );
    }

    #[test]
    fn the_sps_fills_in_what_the_colour_element_does_not_say() {
        use crate::codec::h264::{annexb::test_sps::sps_stream, avcc};
        use crate::mux::ebml;
        let mut parameter_sets = sps_stream(Some((true, Some((1, 1, 1)))));
        parameter_sets.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE]);
        let record = avcc::parameter_set_record(&parameter_sets).unwrap();
        let mut private = Vec::new();
        ebml::write_bytes(&mut private, id::CODEC_PRIVATE, &record);
        let from_sps = Colour {
            primaries: 1,
            transfer: 1,
            matrix: 1,
            full_range: Some(true),
        };

        let bytes = raw_mkv(&[], &private, &[], &[]);
        let demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(track_display(demux.tracks()).colour, from_sps);

        let mut colour = Vec::new();
        ebml::write_uint(&mut colour, id::MATRIX_COEFFICIENTS, 6);
        let mut video_extra = Vec::new();
        ebml::write_master(&mut video_extra, id::COLOUR, &colour);
        let bytes = raw_mkv(&[], &private, &video_extra, &[]);
        let demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(
            track_display(demux.tracks()).colour,
            Colour {
                matrix: 6,
                ..from_sps
            }
        );
    }

    #[test]
    fn a_child_element_claiming_more_than_its_parent_is_an_error() {
        use crate::mux::ebml;
        // A size of 126 bytes, with nothing after it.
        const TOO_LONG: u8 = 0xFE;
        let timestamp_scale = [0x2A, 0xD7, 0xB1, TOO_LONG];
        let track_number = [id::TRACK_NUMBER as u8, TOO_LONG];
        let pixel_width = [id::PIXEL_WIDTH as u8, TOO_LONG];
        let simple_block = [id::SIMPLE_BLOCK as u8, TOO_LONG];
        let mut block_group = Vec::new();
        ebml::write_uint(&mut block_group, id::TIMESTAMP, 0);
        ebml::write_master(&mut block_group, id::BLOCK_GROUP, &[id::BLOCK as u8, TOO_LONG]);
        for bytes in [
            raw_mkv(&timestamp_scale, &[], &[], &[]),
            raw_mkv(&[], &track_number, &[], &[]),
            raw_mkv(&[], &[], &pixel_width, &[]),
            raw_mkv(&[], &[], &[], &simple_block),
            raw_mkv(&[], &[], &[], &block_group),
        ] {
            let error = MkvDemuxer::new(&bytes).err().expect("an error");
            assert!(error.to_string().contains("overruns"), "{error}");
        }
    }

    #[test]
    fn an_integer_longer_than_8_bytes_keeps_its_last_8() {
        assert_eq!(read_uint(&[9, 9, 0, 0, 0, 0, 0, 0, 1, 2]), 0x0102);
        assert_eq!(read_uint(&[]), 0);
    }

    #[test]
    fn keeps_packets_on_their_own_track_across_multiple_tracks() {
        let audio_track = Track {
            id: TrackId(2),
            codec: Codec::Aac,
            kind: TrackKind::Audio {
                sample_rate: 48_000,
                channels: 2,
            },
            extra_data: vec![0x12, 0x10],
        };

        let mut m = MkvMuxer::new(Vec::new(), vec![h264_track(), audio_track.clone()]).unwrap();
        m.write_packet(&Packet {
            track: TrackId(1),
            pts: Duration::from_millis(0),
            keyframe: true,
            data: bytes::Bytes::from_static(&[1, 2, 3]),
        })
        .unwrap();
        m.write_packet(&Packet {
            track: TrackId(2),
            pts: Duration::from_millis(10),
            keyframe: false,
            data: bytes::Bytes::from_static(&[9, 9]),
        })
        .unwrap();
        m.flush().unwrap();
        let bytes = m.into_writer_for_test();

        let mut demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(demux.tracks().len(), 2);
        assert!(demux.tracks().iter().any(|t| t.codec == Codec::H264));
        assert!(demux.tracks().iter().any(|t| t.codec == Codec::Aac));

        let p0 = demux.read_packet().unwrap().unwrap();
        assert_eq!(p0.track, TrackId(1));
        let p1 = demux.read_packet().unwrap().unwrap();
        assert_eq!(p1.track, TrackId(2));
        assert_eq!(&p1.data[..], &[9, 9]);
        assert!(demux.read_packet().unwrap().is_none());
    }

    #[test]
    fn display_unit_and_dimensions_give_the_pixel_shape() {
        // Stored 16x16, shown 16x9: 16*16 to 16*9 is 16:9.
        let bytes = raw_mkv(&[], &[], &display_elements(Some(16), Some(9), Some(3)), &[]);
        let demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(
            track_display(demux.tracks()).pixel_aspect,
            PixelAspect::new(16, 9).unwrap()
        );

        // Unit 0 with 512 and 288 gives the same shape.
        let bytes = raw_mkv(
            &[],
            &[],
            &display_elements(Some(512), Some(288), Some(0)),
            &[],
        );
        let demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(
            track_display(demux.tracks()).pixel_aspect,
            PixelAspect::new(16, 9).unwrap()
        );
    }

    #[test]
    fn no_display_size_is_square_even_with_a_16_11_sps() {
        let bytes = raw_mkv(&[], &sps_private(Some((16, 11))), &[], &[]);
        let demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(
            track_display(demux.tracks()).pixel_aspect,
            PixelAspect::SQUARE
        );
    }

    #[test]
    fn an_unknown_display_unit_falls_back_to_the_sps() {
        let bytes = raw_mkv(
            &[],
            &sps_private(Some((16, 11))),
            &display_elements(Some(512), Some(288), Some(4)),
            &[],
        );
        let demux = MkvDemuxer::new(&bytes).unwrap();
        assert_eq!(
            track_display(demux.tracks()).pixel_aspect,
            PixelAspect::new(16, 11).unwrap()
        );
    }

    fn simple_block(rel_ts: i16, data: &[u8]) -> Vec<u8> {
        use crate::mux::ebml;
        let mut cluster = Vec::new();
        ebml::write_uint(&mut cluster, id::TIMESTAMP, 100);
        let block = block_body(rel_ts, 0x80, data);
        ebml::write_bytes(&mut cluster, id::SIMPLE_BLOCK, &block);
        cluster
    }

    fn codec_delay_extra(ns: u64) -> Vec<u8> {
        use crate::mux::ebml;
        let mut extra = Vec::new();
        ebml::write_uint(&mut extra, id::CODEC_DELAY, ns);
        extra
    }

    #[test]
    fn codec_delay_fixture_matches_ffprobe_shifted_by_23_ms() {
        let mut demux = MkvDemuxer::new(CODEC_DELAY_FIXTURE).unwrap();
        let video_id = demux
            .tracks()
            .iter()
            .find(|t| t.codec == Codec::H264)
            .unwrap()
            .id;
        let audio_id = demux
            .tracks()
            .iter()
            .find(|t| t.codec == Codec::Aac)
            .unwrap()
            .id;
        let mut video = Vec::new();
        let mut audio = Vec::new();
        let mut video_count = 0;
        let mut audio_count = 0;
        while let Some(pkt) = demux.read_packet().unwrap() {
            if pkt.track == video_id {
                video_count += 1;
                if video.len() < 5 {
                    video.push(pkt.pts);
                }
            } else if pkt.track == audio_id {
                audio_count += 1;
                if audio.len() < 5 {
                    audio.push(pkt.pts);
                }
            }
        }
        assert_eq!(video_count, 25);
        assert_eq!(audio_count, 45);
        // ffprobe: video 0, 120, 40, 80, 200 ms; audio -23, 0, 23, 46, 70 ms.
        assert_eq!(
            video,
            [23, 143, 63, 103, 223].map(Duration::from_millis)
        );
        assert_eq!(audio, [0, 23, 46, 69, 93].map(Duration::from_millis));
    }

    #[test]
    fn a_delay_that_makes_nothing_negative_moves_nothing() {
        // Block time 100 ticks minus a 20 ms delay is 80 ms, not 0.
        let cluster = simple_block(0, &[1, 2, 3]);
        let bytes = raw_mkv(&[], &codec_delay_extra(20_000_000), &[], &cluster);
        let mut demux = MkvDemuxer::new(&bytes).unwrap();
        let pkt = demux.read_packet().unwrap().unwrap();
        assert_eq!(pkt.pts, Duration::from_millis(80));
    }

    #[test]
    fn codec_delay_rounds_halves_up_to_whole_milliseconds() {
        // 6.5 ms rounds to 7: 100 - 7 = 93 ms.
        let cluster = simple_block(0, &[1, 2, 3]);
        let bytes = raw_mkv(&[], &codec_delay_extra(6_500_000), &[], &cluster);
        let mut demux = MkvDemuxer::new(&bytes).unwrap();
        let pkt = demux.read_packet().unwrap().unwrap();
        assert_eq!(pkt.pts, Duration::from_millis(93));
    }

    #[test]
    fn an_overflowing_codec_delay_is_an_error() {
        let bytes = raw_mkv(&[], &codec_delay_extra(u64::MAX), &[], &[]);
        assert!(MkvDemuxer::new(&bytes).is_err());
    }

    #[test]
    fn from_bytes_slices_packet_data_out_of_the_input() {
        let source = bytes::Bytes::from(CODEC_DELAY_FIXTURE.to_vec());
        let start = source.as_ptr() as usize;
        let end = start + source.len();
        let mut demux = MkvDemuxer::from_bytes(source.clone()).unwrap();
        let pkt = demux.read_packet().unwrap().unwrap();
        let data_start = pkt.data.as_ptr() as usize;
        assert!(data_start >= start);
        assert!(data_start + pkt.data.len() <= end);
    }
    /// A file with one sound track of `codec_id`, whose `Audio` element and
    /// `TrackEntry` get more children.
    fn sound_mkv(
        codec_id: &str,
        audio_extra: &[u8],
        entry_extra: &[u8],
        cluster: &[u8],
    ) -> Vec<u8> {
        use crate::mux::ebml;
        let mut out = Vec::new();
        let mut header = Vec::new();
        ebml::write_string(&mut header, id::DOC_TYPE, "matroska");
        ebml::write_master(&mut out, id::EBML, &header);
        let mut entry = Vec::new();
        ebml::write_uint(&mut entry, id::TRACK_NUMBER, 1);
        ebml::write_string(&mut entry, id::CODEC_ID, codec_id);
        entry.extend_from_slice(entry_extra);
        let mut audio = Vec::new();
        ebml::write_float(&mut audio, id::SAMPLING_FREQUENCY, 48_000.0);
        ebml::write_uint(&mut audio, id::CHANNELS, 2);
        audio.extend_from_slice(audio_extra);
        ebml::write_master(&mut entry, id::AUDIO, &audio);
        let mut tracks = Vec::new();
        ebml::write_master(&mut tracks, id::TRACK_ENTRY, &entry);
        let mut segment = Vec::new();
        ebml::write_master(&mut segment, id::TRACKS, &tracks);
        ebml::write_master(&mut segment, id::CLUSTER, cluster);
        ebml::write_master(&mut out, id::SEGMENT, &segment);
        out
    }

    #[test]
    fn sound_codecs_are_known_by_their_id_and_bit_depth() {
        use crate::mux::ebml;
        let codec = |codec_id: &str, bits: Option<u64>| {
            let mut extra = Vec::new();
            if let Some(bits) = bits {
                ebml::write_uint(&mut extra, BIT_DEPTH, bits);
            }
            MkvDemuxer::new(&sound_mkv(codec_id, &extra, &[], &[]))
                .map(|demuxer| demuxer.tracks()[0].codec)
                .map_err(|error| error.to_string())
        };
        assert_eq!(codec("A_FLAC", Some(16)), Ok(Codec::Flac));
        assert_eq!(codec("A_MPEG/L3", None), Ok(Codec::Mp3));
        assert_eq!(codec("A_MPEG/L2", None), Ok(Codec::Mp2));
        let int = "A_PCM/INT/LIT";
        assert_eq!(codec(int, Some(8)), Ok(Codec::Pcm(SampleFormat::U8)));
        assert_eq!(codec(int, Some(16)), Ok(Codec::Pcm(SampleFormat::S16)));
        assert_eq!(codec(int, Some(24)), Ok(Codec::Pcm(SampleFormat::S24)));
        assert_eq!(codec(int, Some(32)), Ok(Codec::Pcm(SampleFormat::S32)));
        let float = "A_PCM/FLOAT/IEEE";
        assert_eq!(codec(float, Some(32)), Ok(Codec::Pcm(SampleFormat::F32)));
        assert_eq!(codec(float, Some(64)), Ok(Codec::Pcm(SampleFormat::F64)));
        for (codec_id, bits) in [
            (int, Some(20)),
            (int, None),
            ("A_PCM/INT/BIG", Some(16)),
            ("A_AC3", None),
        ] {
            let error = codec(codec_id, bits).unwrap_err();
            let expected = format!("no usable track (found {codec_id} audio)");
            assert!(error.contains(&expected), "{error}");
        }
    }

    #[test]
    fn a_track_of_an_unknown_codec_is_skipped_with_its_packets() {
        use crate::mux::ebml;
        // A subtitle track with a block at 0 that would shift the picture.
        let mut entry = Vec::new();
        ebml::write_uint(&mut entry, id::TRACK_NUMBER, 2);
        ebml::write_string(&mut entry, id::CODEC_ID, "S_TEXT/UTF8");
        let mut second = Vec::new();
        ebml::write_master(&mut second, id::TRACK_ENTRY, &entry);

        let mut cluster = simple_block(0, &[1, 2, 3]);
        let mut subtitle = block_body(-100, 0x80, b"text");
        subtitle[0] = 0x82;
        ebml::write_bytes(&mut cluster, id::SIMPLE_BLOCK, &subtitle);
        let plain = raw_mkv(&[], &[], &[], &cluster);
        // Put the second entry behind the first one: Tracks and Segment are
        // written again around it.
        let find = |data: &[u8], id: &[u8]| data.windows(id.len()).position(|w| w == id).unwrap();
        let tracks_at = find(&plain, &[0x16, 0x54, 0xAE, 0x6B]);
        let (_, size, body) = read_element(&plain, tracks_at).unwrap();
        let tracks_end = body + size.unwrap();
        let mut tracks = Vec::new();
        ebml::write_master(&mut tracks, id::TRACKS, &[&plain[body..tracks_end], &second].concat());
        let segment_at = find(&plain, &[0x18, 0x53, 0x80, 0x67]);
        let (.., segment_body) = read_element(&plain, segment_at).unwrap();
        let mut out = plain[..segment_at].to_vec();
        let segment = [&plain[segment_body..tracks_at], &tracks, &plain[tracks_end..]].concat();
        ebml::write_master(&mut out, id::SEGMENT, &segment);

        let mut demuxer = MkvDemuxer::new(&out).unwrap();
        assert_eq!(demuxer.tracks().len(), 1);
        let skipped = SkippedTrack {
            id: 2,
            kind: SkippedKind::Other,
            format: "S_TEXT/UTF8".into(),
        };
        assert_eq!(demuxer.skipped(), [skipped]);
        let packet = demuxer.read_packet().unwrap().unwrap();
        assert_eq!(packet.pts, Duration::from_millis(100));
        assert!(demuxer.read_packet().unwrap().is_none());
    }

    /// Ten Opus packets of 20 ms, the last with `DiscardPadding`.
    fn opus_cluster(discard_ns: i64) -> Vec<u8> {
        use crate::mux::ebml;
        let mut cluster = Vec::new();
        ebml::write_uint(&mut cluster, id::TIMESTAMP, 0);
        for n in 0..10 {
            let block = block_body(n * 20, 0x80, &[0xfc, 0]);
            if n < 9 {
                ebml::write_bytes(&mut cluster, id::SIMPLE_BLOCK, &block);
                continue;
            }
            let mut group = Vec::new();
            ebml::write_bytes(&mut group, id::BLOCK, &block);
            ebml::write_bytes(&mut group, DISCARD_PADDING, &discard_ns.to_be_bytes());
            ebml::write_master(&mut cluster, id::BLOCK_GROUP, &group);
        }
        cluster
    }

    #[test]
    fn codec_delay_and_discard_padding_say_what_is_heard() {
        // 312 samples of delay, and 648 of padding.
        let delay = codec_delay_extra(6_500_000);
        let bytes = sound_mkv("A_OPUS", &[], &delay, &opus_cluster(13_500_000));
        let mut demuxer = MkvDemuxer::new(&bytes).unwrap();
        let audible = demuxer.audible(TrackId(1));
        let first = demuxer.read_packet().unwrap().unwrap().pts;
        // The delay moved the packet to -7 ms and then up to 0.
        assert_eq!(first, Duration::ZERO);
        assert_eq!(audible.from, Duration::from_nanos(6_500_000));
        assert_eq!(audible.to, Some(Duration::from_nanos(200_000_000 - 13_500_000)));
        // Padding of the negative kind, at the start, is not known here.
        let bytes = sound_mkv("A_OPUS", &[], &[], &opus_cluster(-1));
        assert_eq!(MkvDemuxer::new(&bytes).unwrap().audible(TrackId(1)), Audible::ALL);
    }

    #[test]
    fn the_opus_header_gives_the_delay_when_nothing_else_does() {
        use crate::mux::ebml;
        let mut head = b"OpusHead\x01\x02".to_vec();
        head.extend_from_slice(&312u16.to_le_bytes());
        head.extend_from_slice(&[0x80, 0xbb, 0, 0, 0, 0, 0]);
        let mut private = Vec::new();
        ebml::write_bytes(&mut private, id::CODEC_PRIVATE, &head);
        let audible = |entry: &[u8]| {
            let bytes = sound_mkv("A_OPUS", &[], entry, &opus_cluster(0));
            MkvDemuxer::new(&bytes).unwrap().audible(TrackId(1))
        };
        assert_eq!(audible(&private).from, Duration::from_nanos(6_500_000));
        assert_eq!(audible(&private).to, None);
        private.extend(codec_delay_extra(2_000_000));
        assert_eq!(audible(&private).from, Duration::from_nanos(2_000_000));
    }

    #[test]
    fn signed_integers_take_their_sign_from_the_first_bit() {
        assert_eq!(read_int(&[]), 0);
        assert_eq!(read_int(&[0xff]), -1);
        assert_eq!(read_int(&[0x00, 0xff]), 255);
        assert_eq!(read_int(&[0x80, 0, 0, 0, 0, 0, 0, 0]), i64::MIN);
    }
}
