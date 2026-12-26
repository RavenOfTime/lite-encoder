//! Matroska (`.mkv`) and WebM demux.
//!
//! Reads `SimpleBlock`s (any number of tracks) and `BlockGroup`/`Block`
//! elements inside known-size `Cluster`s, under an unknown-size `Segment`
//! (our muxers never know the final size up front, so the reader has to
//! accept that shape too). ffmpeg writes a packet into a `BlockGroup` when it
//! has something to add to it, such as a `BlockDuration`, so ignoring those
//! loses real packets. Laced blocks and non-default `TimestampScale` are out of
//! scope — the whole file is parsed into memory rather than streamed, which
//! matches the "cheap remux" scope this reader exists for.

use std::collections::HashMap;
use std::time::Duration;

use crate::media::time::{from_webm_ticks, WEBM_TIMESTAMP_SCALE_NS};
use crate::media::{
    Codec, Colour, Display, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use crate::mux::ebml::id;
use crate::Error;

use super::{avcc_colour, avcc_pixel_aspect, hvcc_colour, hvcc_pixel_aspect, Demuxer};

pub struct MkvDemuxer {
    tracks: Vec<Track>,
    packets: std::vec::IntoIter<Packet>,
}

struct RawPacket {
    track: u32,
    ticks: i64,
    keyframe: bool,
    data: bytes::Bytes,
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

        let mut tracks = Vec::new();
        let mut delays: HashMap<u32, i64> = HashMap::new();
        let mut scale_ns = WEBM_TIMESTAMP_SCALE_NS;
        let mut raw_packets = Vec::new();

        let mut pos = seg_body_start;
        while pos < seg_end {
            let (eid, body, next) = read_child(data, pos, seg_end, "Segment")?;
            match eid {
                id::INFO => scale_ns = read_timestamp_scale(body)?,
                id::TRACKS => {
                    let (read, track_delays) = read_tracks(body)?;
                    tracks = read;
                    delays = track_delays;
                }
                id::CLUSTER => read_cluster(&source, body, scale_ns, &mut raw_packets)?,
                // Cues, Attachments, Tags, Chapters, SeekHead: not needed to
                // recover packets, so skipped rather than rejected.
                _ => {}
            }
            pos = next;
        }

        if tracks.is_empty() {
            return Err(Error::Demux("no Tracks element found".into()));
        }
        // File order is decode order: packets travel as stored, and their
        // `pts` values may go up and down. Each track's delay is taken off
        // its packets now, once every Tracks element (wherever it sits) has
        // been read, and time below zero moves every track up together.
        let mut delayed = Vec::with_capacity(raw_packets.len());
        for raw in raw_packets {
            let delay = delays.get(&raw.track).copied().unwrap_or(0);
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
        for raw in delayed {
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
            tracks,
            packets: packets.into_iter(),
        })
    }
}

impl Demuxer for MkvDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        Ok(self.packets.next())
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

fn read_tracks(tracks_body: &[u8]) -> Result<(Vec<Track>, HashMap<u32, i64>), Error> {
    let mut out = Vec::new();
    let mut delays = HashMap::new();
    let mut pos = 0;
    while pos < tracks_body.len() {
        let (eid, body, next) = read_child(tracks_body, pos, tracks_body.len(), "Tracks")?;
        if eid == id::TRACK_ENTRY {
            let (track, delay) = read_track_entry(body)?;
            delays.insert(track.id.0, delay);
            out.push(track);
        }
        pos = next;
    }
    Ok((out, delays))
}

fn read_track_entry(entry: &[u8]) -> Result<(Track, i64), Error> {
    let mut number: Option<u32> = None;
    let mut codec_id: Option<String> = None;
    let mut extra_data = Vec::new();
    let mut video: Option<(u32, u32, Display, Option<PixelAspect>)> = None;
    let mut audio: Option<(u32, u8)> = None;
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
    let codec = codec_from_matroska_id(&codec_id)?;
    let delay = codec_delay_to_ticks(codec_delay.unwrap_or(0))?;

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
    } else if let Some((sample_rate, channels)) = audio {
        TrackKind::Audio {
            sample_rate,
            channels,
        }
    } else {
        return Err(Error::Demux(format!(
            "TrackEntry {number} has neither Video nor Audio"
        )));
    };

    Ok((
        Track {
            id: TrackId(number),
            codec,
            kind,
            extra_data,
        },
        delay,
    ))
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

fn read_audio(body: &[u8]) -> Result<(u32, u8), Error> {
    let mut sample_rate = None;
    let mut channels = None;
    let mut pos = 0;
    while pos < body.len() {
        let (eid, child, next) = read_child(body, pos, body.len(), "Audio")?;
        match eid {
            id::SAMPLING_FREQUENCY => sample_rate = Some(read_float(child)? as u32),
            id::CHANNELS => channels = Some(read_uint(child) as u8),
            _ => {}
        }
        pos = next;
    }
    match (sample_rate, channels) {
        (Some(r), Some(c)) => Ok((r, c)),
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

fn codec_from_matroska_id(codec_id: &str) -> Result<Codec, Error> {
    Ok(match codec_id {
        "V_MPEG4/ISO/AVC" => Codec::H264,
        "V_MPEGH/ISO/HEVC" => Codec::H265,
        "V_AV1" => Codec::Av1,
        "V_VP9" => Codec::Vp9,
        "V_VP8" => Codec::Vp8,
        "A_AAC" => Codec::Aac,
        "A_OPUS" => Codec::Opus,
        "A_VORBIS" => Codec::Vorbis,
        other => return Err(Error::Demux(format!("unsupported CodecID {other:?}"))),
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
}
