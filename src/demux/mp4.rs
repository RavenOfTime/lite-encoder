//! MP4 (ISOBMFF) demux: H.264 video and AAC audio, mirroring
//! [`super::super::mux::Mp4Muxer`].
//!
//! Samples are addressed by absolute file offset (`stco`), so `mdat` never
//! needs to be located explicitly — every sample slices straight out of the
//! file regardless of which box notionally contains it. `co64` (64-bit chunk
//! offsets, for files over 4 GiB) is rejected outright rather than silently
//! mishandled. `ctts` and `edts/elst` are understood: samples travel in
//! decode order with their presentation time derived from composition
//! offsets and any edit list. Tracks this demuxer cannot carry are reported
//! through [`Demuxer::skipped`] rather than rejected.

use crate::codec::aac::AudioSpecificConfig;
use crate::media::{Codec, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::{Demuxer, SkippedKind, SkippedTrack};

pub struct Mp4Demuxer {
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    packets: std::vec::IntoIter<Packet>,
}

struct RawPacket {
    sort_key: i128,
    pts_ns: i128,
    packet: Packet,
}

enum ReadTrak {
    Supported {
        track: Track,
        packets: Vec<RawPacket>,
    },
    Skipped(SkippedTrack),
}

impl Mp4Demuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        let (_, moov_body, moov_end) = find_box(data, 0, data.len(), b"moov")
            .ok_or_else(|| Error::Demux("no moov box".into()))?;

        let movie_timescale = match find_box(data, moov_body, moov_end, b"mvhd") {
            Some((_, body, _)) => Some(u32_after_times(data, body)? as u64),
            None => None,
        };

        let mut tracks = Vec::new();
        let mut skipped = Vec::new();
        let mut packets = Vec::new();
        for (_, trak_body, trak_end) in all_boxes(data, moov_body, moov_end, b"trak") {
            match read_trak(data, trak_body, trak_end, movie_timescale)? {
                ReadTrak::Supported {
                    track,
                    packets: track_packets,
                } => {
                    tracks.push(track);
                    packets.extend(track_packets);
                }
                ReadTrak::Skipped(track) => skipped.push(track),
            }
        }
        if tracks.is_empty() {
            if skipped.is_empty() {
                return Err(Error::Demux("moov has no trak".into()));
            }
            let found: Vec<String> = skipped
                .iter()
                .map(|s| {
                    let kind = match s.kind {
                        SkippedKind::Video => "video",
                        SkippedKind::Audio => "audio",
                        SkippedKind::Other => "other",
                    };
                    format!("{} {kind}", s.format)
                })
                .collect();
            return Err(Error::Demux(format!(
                "no usable track (found {})",
                found.join(", ")
            )));
        }

        // Every track's samples share one zero point: the earliest packet in
        // the file. A negative earliest time moves all tracks up together.
        let smallest = packets.iter().map(|p| p.pts_ns).min().unwrap_or(0);
        let shift = if smallest < 0 {
            smallest
                .checked_neg()
                .ok_or_else(|| Error::Demux("timestamp overflow".into()))?
        } else {
            0
        };
        let mut ordered = Vec::with_capacity(packets.len());
        for raw in packets {
            let pts_ns = raw
                .pts_ns
                .checked_add(shift)
                .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
            let pts = u64::try_from(pts_ns)
                .map_err(|_| Error::Demux("timestamp overflow".into()))?;
            let mut packet = raw.packet;
            packet.pts = std::time::Duration::from_nanos(pts);
            ordered.push((raw.sort_key, packet));
        }
        // Stable sort keeps packets of one track in table order and breaks
        // ties between tracks by the order their `trak` boxes appear.
        ordered.sort_by_key(|(key, _)| *key);
        let packets: Vec<Packet> = ordered.into_iter().map(|(_, packet)| packet).collect();

        Ok(Mp4Demuxer {
            tracks,
            skipped,
            packets: packets.into_iter(),
        })
    }
}

impl Demuxer for Mp4Demuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        Ok(self.packets.next())
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }
}

fn find_stbl(
    data: &[u8],
    mdia_body: usize,
    mdia_end: usize,
) -> Result<(usize, usize), Error> {
    let (_, minf_body, minf_end) = find_box(data, mdia_body, mdia_end, b"minf")
        .ok_or_else(|| Error::Demux("mdia missing minf".into()))?;
    let (_, stbl_body, stbl_end) = find_box(data, minf_body, minf_end, b"stbl")
        .ok_or_else(|| Error::Demux("minf missing stbl".into()))?;
    Ok((stbl_body, stbl_end))
}

fn find_stsd(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
) -> Result<(usize, usize), Error> {
    let (_, body, end) = find_box(data, stbl_body, stbl_end, b"stsd")
        .ok_or_else(|| Error::Demux("stbl missing stsd".into()))?;
    Ok((body, end))
}

fn fourcc_string(fourcc: [u8; 4]) -> String {
    fourcc
        .iter()
        .map(|&b| {
            if b.is_ascii_graphic() || b == b' ' {
                b as char
            } else {
                '?'
            }
        })
        .collect()
}

/// First sample entry's four-character code inside an `stsd` box.
fn first_entry_fourcc(data: &[u8], stsd_body: usize, stsd_end: usize) -> Option<[u8; 4]> {
    let start = stsd_body.checked_add(8)?;
    if start >= stsd_end {
        return None;
    }
    read_box(data, start).ok().map(|(fourcc, _, _)| fourcc)
}

fn skipped_format(data: &[u8], mdia_body: usize, mdia_end: usize) -> String {
    let Some((_, minf_body, minf_end)) = find_box(data, mdia_body, mdia_end, b"minf") else {
        return "????".into();
    };
    let Some((_, stbl_body, stbl_end)) = find_box(data, minf_body, minf_end, b"stbl") else {
        return "????".into();
    };
    let Some((_, stsd_body, stsd_end)) = find_box(data, stbl_body, stbl_end, b"stsd") else {
        return "????".into();
    };
    first_entry_fourcc(data, stsd_body, stsd_end)
        .map(fourcc_string)
        .unwrap_or_else(|| "????".into())
}

fn read_trak(
    data: &[u8],
    trak_body: usize,
    trak_end: usize,
    movie_timescale: Option<u64>,
) -> Result<ReadTrak, Error> {
    let (_, tkhd_body, _) = find_box(data, trak_body, trak_end, b"tkhd")
        .ok_or_else(|| Error::Demux("trak missing tkhd".into()))?;
    let track_id = u32_after_times(data, tkhd_body)?;

    let (_, mdia_body, mdia_end) = find_box(data, trak_body, trak_end, b"mdia")
        .ok_or_else(|| Error::Demux("trak missing mdia".into()))?;

    let (_, hdlr_body, _) = find_box(data, mdia_body, mdia_end, b"hdlr")
        .ok_or_else(|| Error::Demux("mdia missing hdlr".into()))?;
    let handler_start = hdlr_body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("hdlr box offset overflows".into()))?;
    let handler_end = handler_start
        .checked_add(4)
        .ok_or_else(|| Error::Demux("hdlr box offset overflows".into()))?;
    let handler: [u8; 4] = data
        .get(handler_start..handler_end)
        .ok_or_else(|| Error::Demux("truncated hdlr box".into()))?
        .try_into()
        .unwrap();

    let skipped = |kind, format| {
        Ok(ReadTrak::Skipped(SkippedTrack {
            id: track_id,
            kind,
            format,
        }))
    };
    let skipped_kind = match &handler {
        b"vide" => SkippedKind::Video,
        b"soun" => SkippedKind::Audio,
        _ => return skipped(SkippedKind::Other, skipped_format(data, mdia_body, mdia_end)),
    };

    let (stbl_body, stbl_end) = find_stbl(data, mdia_body, mdia_end)?;
    let (stsd_body, stsd_end) = find_stsd(data, stbl_body, stbl_end)?;
    let entries_start = stsd_body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("stsd box offset overflows".into()))?;
    let wanted = if skipped_kind == SkippedKind::Video { b"avc1" } else { b"mp4a" };
    let Some((_, entry_body, entry_end)) = find_box(data, entries_start, stsd_end, wanted) else {
        let format = first_entry_fourcc(data, stsd_body, stsd_end)
            .ok_or_else(|| Error::Demux("stsd has no sample entries".into()))?;
        return skipped(skipped_kind, fourcc_string(format));
    };
    let (codec, kind, extra_data) = if skipped_kind == SkippedKind::Video {
        let (kind, extra_data) = parse_avc1(data, entry_body, entry_end)?;
        (Codec::H264, kind, extra_data)
    } else {
        match parse_mp4a(data, entry_body, entry_end)? {
            Mp4a::Aac {
                config,
                channels,
                extra_data,
            } => {
                let kind = TrackKind::Audio {
                    sample_rate: config.sample_rate,
                    channels,
                };
                (Codec::Aac, kind, extra_data)
            }
            Mp4a::NotAac(object_type) => {
                let format = match object_type {
                    0x69 | 0x6b => "mp3".into(),
                    other => format!("mp4a.{other:02x}"),
                };
                return skipped(skipped_kind, format);
            }
        }
    };

    let (_, mdhd_body, _) = find_box(data, mdia_body, mdia_end, b"mdhd")
        .ok_or_else(|| Error::Demux("mdia missing mdhd".into()))?;
    let timescale = u32_after_times(data, mdhd_body)? as u64;
    if timescale == 0 {
        return Err(Error::Demux("mdhd timescale is zero".into()));
    }

    if find_box(data, stbl_body, stbl_end, b"co64").is_some() {
        return Err(Error::Demux(
            "64-bit chunk offsets (co64) are not supported".into(),
        ));
    }

    let sizes = read_stsz(data, stbl_body, stbl_end)?;
    // Every sample is copied out of the file, so without this a small file
    // whose samples all point at the same bytes could ask for any amount.
    if sizes.iter().map(|&size| u64::from(size)).sum::<u64>() > data.len() as u64 {
        return Err(Error::Demux("stsz sizes add up to more than the file".into()));
    }
    let deltas = read_stts(data, stbl_body, stbl_end, sizes.len())?;
    if deltas.len() != sizes.len() {
        return Err(Error::Demux(format!(
            "stts covers {} samples, stsz declares {}",
            deltas.len(),
            sizes.len()
        )));
    }
    let offsets = read_sample_offsets(data, stbl_body, stbl_end, &sizes)?;
    let sync = read_stss(data, stbl_body, stbl_end, sizes.len())?;
    let composition_offsets = read_ctts(data, stbl_body, stbl_end, sizes.len())?;
    let (delay, media_time) = read_edit_list(data, trak_body, trak_end, movie_timescale)?;
    let delay_ns = i128::try_from(delay.as_nanos())
        .map_err(|_| Error::Demux("timestamp overflow".into()))?;

    // Decode time is the sum of earlier `stts` deltas; composition time
    // adds this sample's `ctts` offset. Subtract the edit list's
    // `media_time` (the point in the track that plays first) and add the
    // edit list's delay, all in signed nanoseconds. The file-wide zero
    // point is chosen once every track has been read.
    let mut decode_ticks = 0u64;
    let mut decode_times = Vec::with_capacity(sizes.len());
    let mut composition = Vec::with_capacity(sizes.len());
    for (i, &delta) in deltas.iter().enumerate() {
        decode_times.push(decode_ticks);
        let composed = i128::from(decode_ticks)
            .checked_add(i128::from(composition_offsets[i]))
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
        composition.push(composed);
        decode_ticks = decode_ticks
            .checked_add(delta)
            .ok_or_else(|| Error::Demux("stts decode time overflows".into()))?;
    }

    let mut packets = Vec::with_capacity(sizes.len());
    for i in 0..sizes.len() {
        let relative_ticks = composition[i]
            .checked_sub(i128::from(media_time))
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
        let relative_ns = ticks_to_ns(relative_ticks, timescale)?;
        let pts_ns = relative_ns
            .checked_add(delay_ns)
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
        let decode_ticks_relative = i128::from(decode_times[i])
            .checked_sub(i128::from(media_time))
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
        let sort_key = ticks_to_ns(decode_ticks_relative, timescale)?
            .checked_add(delay_ns)
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;

        let (offset, size) = (offsets[i], sizes[i]);
        let end = offset
            .checked_add(size as usize)
            .ok_or_else(|| Error::Demux("sample offset+size overflows".into()))?;
        let bytes = data
            .get(offset..end)
            .ok_or_else(|| Error::Demux(format!("sample {i} at 0x{offset:x} overruns the file")))?;
        packets.push(RawPacket {
            sort_key,
            pts_ns,
            packet: Packet {
                track: TrackId(track_id),
                pts: std::time::Duration::ZERO,
                keyframe: sync[i],
                data: bytes::Bytes::copy_from_slice(bytes),
            },
        });
    }

    Ok(ReadTrak::Supported {
        track: Track {
            id: TrackId(track_id),
            codec,
            kind,
            extra_data,
        },
        packets,
    })
}

fn ticks_to_ns(ticks: i128, timescale: u64) -> Result<i128, Error> {
    let ns = ticks
        .checked_mul(1_000_000_000)
        .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
    Ok(ns / i128::from(timescale))
}

fn duration_from_ticks(ticks: u64, timescale: u64) -> Result<std::time::Duration, Error> {
    let ns = (ticks as u128)
        .checked_mul(1_000_000_000)
        .and_then(|n| n.checked_div(timescale as u128))
        .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
    Ok(std::time::Duration::from_nanos(ns as u64))
}

fn parse_avc1(
    data: &[u8],
    avc1_body: usize,
    avc1_end: usize,
) -> Result<(TrackKind, Vec<u8>), Error> {
    let width_pos = avc1_body
        .checked_add(24)
        .ok_or_else(|| Error::Demux("avc1 box offset overflows".into()))?;
    let height_pos = avc1_body
        .checked_add(26)
        .ok_or_else(|| Error::Demux("avc1 box offset overflows".into()))?;
    let width = u16_at(data, width_pos)? as u32;
    let height = u16_at(data, height_pos)? as u32;

    let child_start = avc1_body
        .checked_add(78)
        .ok_or_else(|| Error::Demux("avc1 box offset overflows".into()))?;
    let (_, avcc_body, avcc_end) = find_box(data, child_start, avc1_end, b"avcC")
        .ok_or_else(|| Error::Demux("avc1 sample entry has no avcC box".into()))?;
    let extra_data = data
        .get(avcc_body..avcc_end)
        .ok_or_else(|| Error::Demux("truncated avcC box".into()))?
        .to_vec();
    Ok((TrackKind::Video { width, height }, extra_data))
}

enum Mp4a {
    Aac {
        config: AudioSpecificConfig,
        channels: u8,
        extra_data: Vec<u8>,
    },
    /// Another format, named by its `esds` object type.
    NotAac(u8),
}

fn parse_mp4a(data: &[u8], body: usize, end: usize) -> Result<Mp4a, Error> {
    let version_pos = body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("mp4a box offset overflows".into()))?;
    if version_pos
        .checked_add(2)
        .is_none_or(|stop| stop > end)
    {
        return Err(Error::Demux("truncated mp4a sample entry".into()));
    }
    let version = u16_at(data, version_pos)?;
    let child_start = match version {
        0 => body.checked_add(28),
        1 => body.checked_add(44),
        other => {
            return Err(Error::Demux(format!(
                "mp4a sample entry version {other} is not supported"
            )));
        }
    }
    .ok_or_else(|| Error::Demux("mp4a box offset overflows".into()))?;
    if child_start > end {
        return Err(Error::Demux("truncated mp4a sample entry".into()));
    }
    let channels_pos = body
        .checked_add(16)
        .ok_or_else(|| Error::Demux("mp4a box offset overflows".into()))?;
    if channels_pos
        .checked_add(2)
        .is_none_or(|stop| stop > end)
    {
        return Err(Error::Demux("truncated mp4a sample entry".into()));
    }
    let entry_channels = u8::try_from(u16_at(data, channels_pos)?)
        .map_err(|_| Error::Demux("mp4a channel count overflows u8".into()))?;

    let esds = find_box(data, child_start, end, b"esds").or_else(|| {
        let (_, wave_body, wave_end) = find_box(data, child_start, end, b"wave")?;
        find_box(data, wave_body, wave_end, b"esds")
    });
    let (_, esds_body, esds_end) =
        esds.ok_or_else(|| Error::Demux("mp4a sample entry has no esds box".into()))?;
    match parse_esds(data, esds_body, esds_end)? {
        Esds::NotAac(object_type) => Ok(Mp4a::NotAac(object_type)),
        Esds::Aac { config, extra_data } => {
            let channels = config.channels.unwrap_or(entry_channels);
            Ok(Mp4a::Aac {
                config,
                channels,
                extra_data,
            })
        }
    }
}

enum Esds {
    Aac {
        config: AudioSpecificConfig,
        extra_data: Vec<u8>,
    },
    NotAac(u8),
}

fn parse_esds(data: &[u8], esds_body: usize, esds_end: usize) -> Result<Esds, Error> {
    let start = esds_body
        .checked_add(4)
        .ok_or_else(|| Error::Demux("esds box offset overflows".into()))?;
    if start > esds_end {
        return Err(Error::Demux("truncated esds box".into()));
    }
    let (tag, tag3_start, tag3_end) = read_descriptor(data, start, esds_end, "esds")?;
    if tag != 0x03 {
        return Err(Error::Demux(
            "esds missing ES_Descriptor (tag 3)".into(),
        ));
    }
    if tag3_start
        .checked_add(3)
        .is_none_or(|stop| stop > tag3_end)
    {
        return Err(Error::Demux("truncated ES_Descriptor".into()));
    }
    let flags = *data
        .get(tag3_start + 2)
        .ok_or_else(|| Error::Demux("truncated ES_Descriptor".into()))?;
    let mut pos = tag3_start + 3;
    if flags & 0x80 != 0 {
        pos = add_within(pos, 2, tag3_end, "truncated ES_Descriptor")?;
    }
    if flags & 0x40 != 0 {
        let len = *data
            .get(pos)
            .ok_or_else(|| Error::Demux("truncated ES_Descriptor".into()))?;
        pos = add_within(pos, 1 + len as usize, tag3_end, "truncated ES_Descriptor")?;
    }
    if flags & 0x20 != 0 {
        pos = add_within(pos, 2, tag3_end, "truncated ES_Descriptor")?;
    }

    let (tag4, tag4_start, tag4_end) = read_descriptor(data, pos, tag3_end, "esds")?;
    if tag4 != 0x04 {
        return Err(Error::Demux(
            "esds missing DecoderConfigDescriptor (tag 4)".into(),
        ));
    }
    // Object type indication plus twelve more bytes precede tag 5.
    let tag5_pos = add_within(
        tag4_start,
        13,
        tag4_end,
        "truncated DecoderConfigDescriptor",
    )?;
    let object_type = *data
        .get(tag4_start)
        .ok_or_else(|| Error::Demux("truncated DecoderConfigDescriptor".into()))?;
    if !matches!(object_type, 0x40 | 0x66 | 0x67 | 0x68) {
        return Ok(Esds::NotAac(object_type));
    }
    if tag5_pos >= tag4_end {
        return Err(Error::Demux(
            "esds missing AudioSpecificConfig (tag 5)".into(),
        ));
    }
    let (tag5, config_start, config_end) =
        read_descriptor(data, tag5_pos, tag4_end, "esds")?;
    if tag5 != 0x05 {
        return Err(Error::Demux(
            "esds missing AudioSpecificConfig (tag 5)".into(),
        ));
    }
    let bytes = data
        .get(config_start..config_end)
        .ok_or_else(|| Error::Demux("truncated AudioSpecificConfig".into()))?;
    let config = AudioSpecificConfig::parse(bytes)?;
    Ok(Esds::Aac {
        config,
        extra_data: bytes.to_vec(),
    })
}

/// One descriptor: `(tag, content_start, content_end)`. The length is 1 to 4
/// bytes of 7 bits each, with the top bit set when another byte follows.
fn read_descriptor(
    data: &[u8],
    pos: usize,
    end: usize,
    what: &str,
) -> Result<(u8, usize, usize), Error> {
    let tag = *data
        .get(pos)
        .ok_or_else(|| Error::Demux(format!("truncated {what} descriptor")))?;
    let mut p = pos
        .checked_add(1)
        .ok_or_else(|| Error::Demux(format!("{what} descriptor overflows")))?;
    let mut len = 0u64;
    let mut done = false;
    for _ in 0..4 {
        let byte = *data
            .get(p)
            .ok_or_else(|| Error::Demux(format!("truncated {what} descriptor")))?;
        p = p
            .checked_add(1)
            .ok_or_else(|| Error::Demux(format!("{what} descriptor overflows")))?;
        len = (len << 7) | u64::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            done = true;
            break;
        }
    }
    if !done {
        return Err(Error::Demux(format!(
            "{what} descriptor length exceeds four bytes"
        )));
    }
    let len = usize::try_from(len)
        .map_err(|_| Error::Demux(format!("{what} descriptor length overflows")))?;
    let content_end = p
        .checked_add(len)
        .ok_or_else(|| Error::Demux(format!("{what} descriptor overflows")))?;
    if content_end > end {
        return Err(Error::Demux(format!(
            "{what} descriptor overruns its box"
        )));
    }
    Ok((tag, p, content_end))
}

fn add_within(pos: usize, n: usize, end: usize, message: &str) -> Result<usize, Error> {
    let next = pos
        .checked_add(n)
        .ok_or_else(|| Error::Demux(message.into()))?;
    if next > end {
        return Err(Error::Demux(message.into()));
    }
    Ok(next)
}

/// Per-sample composition offsets from `ctts`, in track ticks.
///
/// Version 0 and version 1 both store the offset as signed 32-bit, because
/// some writers store negative offsets in version 0. A missing `ctts` means
/// every offset is zero.
fn read_ctts(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
    sample_count: usize,
) -> Result<Vec<i64>, Error> {
    let Some((_, body, end)) = find_box(data, stbl_body, stbl_end, b"ctts") else {
        return Ok(vec![0; sample_count]);
    };
    let version = *data
        .get(body)
        .ok_or_else(|| Error::Demux("truncated ctts box".into()))?;
    if version != 0 && version != 1 {
        return Err(Error::Demux(format!(
            "ctts version {version} is not supported"
        )));
    }
    if body.checked_add(8).is_none_or(|stop| stop > end) {
        return Err(Error::Demux("truncated ctts box".into()));
    }
    let entry_count = u32_at(data, body + 4)? as usize;
    let mut offsets = Vec::with_capacity(sample_count);
    for i in 0..entry_count {
        let off = body
            .checked_add(8)
            .and_then(|b| b.checked_add(i.checked_mul(8)?))
            .ok_or_else(|| Error::Demux("ctts entry overflows".into()))?;
        let entry_end = off
            .checked_add(8)
            .ok_or_else(|| Error::Demux("ctts entry overflows".into()))?;
        if entry_end > end {
            return Err(Error::Demux("ctts entry overruns its box".into()));
        }
        let count = u32_at(data, off)? as usize;
        let offset = i64::from(i32_at(data, off + 4)?);
        let new_len = offsets
            .len()
            .checked_add(count)
            .ok_or_else(|| Error::Demux("ctts sample count overflows".into()))?;
        if new_len > sample_count {
            return Err(Error::Demux(format!(
                "ctts covers {new_len} samples, stsz declares {sample_count}"
            )));
        }
        offsets.extend(std::iter::repeat_n(offset, count));
    }
    if offsets.len() != sample_count {
        return Err(Error::Demux(format!(
            "ctts covers {} samples, stsz declares {sample_count}",
            offsets.len()
        )));
    }
    Ok(offsets)
}

/// The edit list's delay and starting media time: `(delay, media_time)`.
///
/// A first entry with `media_time == -1` is a delay; its duration is in the
/// movie timescale, not the track timescale. The next entry's `media_time`
/// is the point in the track that plays first, in track ticks.
fn read_edit_list(
    data: &[u8],
    trak_body: usize,
    trak_end: usize,
    movie_timescale: Option<u64>,
) -> Result<(std::time::Duration, i64), Error> {
    let Some((_, edts_body, edts_end)) = find_box(data, trak_body, trak_end, b"edts") else {
        return Ok((std::time::Duration::ZERO, 0));
    };
    let Some((_, body, end)) = find_box(data, edts_body, edts_end, b"elst") else {
        return Ok((std::time::Duration::ZERO, 0));
    };
    let version = *data
        .get(body)
        .ok_or_else(|| Error::Demux("truncated elst box".into()))?;
    if version != 0 && version != 1 {
        return Err(Error::Demux(format!(
            "elst version {version} is not supported"
        )));
    }
    if body.checked_add(8).is_none_or(|stop| stop > end) {
        return Err(Error::Demux("truncated elst box".into()));
    }
    let entry_count = u32_at(data, body + 4)? as usize;
    let entry_size = if version == 0 { 12 } else { 20 };
    if entry_count > 2 {
        return Err(Error::Demux(
            "edit lists with more than one segment are not supported".into(),
        ));
    }
    let mut entries = Vec::with_capacity(entry_count);
    for i in 0..entry_count {
        let off = body
            .checked_add(8)
            .and_then(|b| b.checked_add(i.checked_mul(entry_size)?))
            .ok_or_else(|| Error::Demux("elst entry overflows".into()))?;
        let entry_end = off
            .checked_add(entry_size)
            .ok_or_else(|| Error::Demux("elst entry overflows".into()))?;
        if entry_end > end {
            return Err(Error::Demux("elst entry overruns its box".into()));
        }
        let (duration, media_time) = if version == 0 {
            (u64::from(u32_at(data, off)?), i64::from(i32_at(data, off + 4)?))
        } else {
            (u64_at(data, off)?, i64_at(data, off + 8)?)
        };
        let rate_integer = i16_at(data, off + entry_size - 4)?;
        let rate_fraction = i16_at(data, off + entry_size - 2)?;
        entries.push((duration, media_time, rate_integer, rate_fraction));
    }
    if entries
        .iter()
        .any(|&(_, _, rate_integer, rate_fraction)| rate_integer != 1 || rate_fraction != 0)
    {
        return Err(Error::Demux(
            "edit lists with more than one segment are not supported".into(),
        ));
    }
    let has_delay = entries.first().is_some_and(|entry| entry.1 == -1);
    if entries.len() > usize::from(has_delay) + 1 {
        return Err(Error::Demux(
            "edit lists with more than one segment are not supported".into(),
        ));
    }
    let (delay_ticks, media_time) = if has_delay {
        let delay = entries[0].0;
        let media_time = entries.get(1).map_or(0, |entry| entry.1);
        (delay, media_time)
    } else {
        let media_time = entries.first().map_or(0, |entry| entry.1);
        (0, media_time)
    };
    let delay = if delay_ticks == 0 {
        std::time::Duration::ZERO
    } else {
        let scale = movie_timescale
            .filter(|&scale| scale != 0)
            .ok_or_else(|| Error::Demux("elst delay needs an mvhd timescale".into()))?;
        duration_from_ticks(delay_ticks, scale)?
    };
    Ok((delay, media_time))
}

/// Per-sample decode-time deltas (in track ticks), expanded from `stts` runs.
fn read_stts(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
    sample_count: usize,
) -> Result<Vec<u64>, Error> {
    let (_, body, end) = find_box(data, stbl_body, stbl_end, b"stts")
        .ok_or_else(|| Error::Demux("stbl missing stts".into()))?;
    let entries_start = body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("stts box offset overflows".into()))?;
    if entries_start > end {
        return Err(Error::Demux("truncated stts box".into()));
    }
    let entry_count = u32_at(data, body + 4)?;
    let mut out = Vec::new();
    for i in 0..entry_count {
        let off = entries_start
            .checked_add((i as usize).checked_mul(8).ok_or_else(|| {
                Error::Demux("stts entry overflows".into())
            })?)
            .ok_or_else(|| Error::Demux("stts entry overflows".into()))?;
        let entry_end = off
            .checked_add(8)
            .ok_or_else(|| Error::Demux("stts entry overflows".into()))?;
        if entry_end > end {
            return Err(Error::Demux("stts entry overruns its box".into()));
        }
        let count = u32_at(data, off)? as usize;
        let delta = u32_at(data, off + 4)? as u64;
        let new_len = out
            .len()
            .checked_add(count)
            .ok_or_else(|| Error::Demux("stts sample count overflows".into()))?;
        if new_len > sample_count {
            return Err(Error::Demux(format!(
                "stts covers {new_len} samples, stsz declares {sample_count}"
            )));
        }
        out.extend(std::iter::repeat_n(delta, count));
    }
    Ok(out)
}

fn read_stsz(data: &[u8], stbl_body: usize, stbl_end: usize) -> Result<Vec<u32>, Error> {
    let (_, body, end) = find_box(data, stbl_body, stbl_end, b"stsz")
        .ok_or_else(|| Error::Demux("stbl missing stsz".into()))?;
    let header_end = body
        .checked_add(12)
        .ok_or_else(|| Error::Demux("stsz box offset overflows".into()))?;
    if header_end > end {
        return Err(Error::Demux("truncated stsz box".into()));
    }
    let uniform_size = u32_at(data, body + 4)?;
    let sample_count = u32_at(data, body + 8)? as usize;
    if uniform_size != 0 {
        if sample_count > data.len() {
            return Err(Error::Demux(
                "stsz sample_count is larger than the file".into(),
            ));
        }
        return Ok(vec![uniform_size; sample_count]);
    }
    let available = end - header_end;
    if sample_count > available / 4 {
        return Err(Error::Demux("stsz entry count overruns its box".into()));
    }
    let mut out = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        let off = header_end + i * 4;
        out.push(u32_at(data, off)?);
    }
    Ok(out)
}

/// Absolute file offset of every sample, walking `stsc` chunk groups against
/// `stco` chunk offsets and `stsz` sizes (samples within a chunk are packed
/// back-to-back with no gap, per spec).
fn read_sample_offsets(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
    sizes: &[u32],
) -> Result<Vec<usize>, Error> {
    let sample_count = sizes.len();
    let (_, stco_body, stco_end) = find_box(data, stbl_body, stbl_end, b"stco")
        .ok_or_else(|| Error::Demux("stbl missing stco".into()))?;
    let stco_start = stco_body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("stco box offset overflows".into()))?;
    if stco_start > stco_end {
        return Err(Error::Demux("truncated stco box".into()));
    }
    let chunk_count = u32_at(data, stco_body + 4)? as usize;
    if chunk_count > (stco_end - stco_start) / 4 {
        return Err(Error::Demux("stco entry_count overruns its box".into()));
    }
    let mut chunk_offsets = Vec::with_capacity(chunk_count);
    for i in 0..chunk_count {
        let off = stco_start + i * 4;
        chunk_offsets.push(u32_at(data, off)? as usize);
    }

    let (_, stsc_body, stsc_end) = find_box(data, stbl_body, stbl_end, b"stsc")
        .ok_or_else(|| Error::Demux("stbl missing stsc".into()))?;
    let stsc_start = stsc_body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("stsc box offset overflows".into()))?;
    if stsc_start > stsc_end {
        return Err(Error::Demux("truncated stsc box".into()));
    }
    let stsc_entries = u32_at(data, stsc_body + 4)?;
    if stsc_entries as usize > (stsc_end - stsc_start) / 12 {
        return Err(Error::Demux("stsc entry_count overruns its box".into()));
    }
    // (first_chunk, samples_per_chunk), 1-based chunk numbers, spec-sorted.
    let mut runs = Vec::with_capacity(stsc_entries as usize);
    for i in 0..stsc_entries as usize {
        let off = stsc_start + i * 12;
        runs.push((u32_at(data, off)? as usize, u32_at(data, off + 4)? as usize));
    }

    let mut offsets = Vec::with_capacity(sample_count);
    let mut sample = 0usize;
    for (run_idx, &(first_chunk, samples_per_chunk)) in runs.iter().enumerate() {
        if first_chunk == 0 {
            return Err(Error::Demux("stsc first_chunk is zero".into()));
        }
        let last_chunk = match runs.get(run_idx + 1) {
            Some(&(next, _)) => next
                .checked_sub(1)
                .ok_or_else(|| Error::Demux("stsc chunk numbers decrease".into()))?,
            None => chunk_count,
        };
        if last_chunk < first_chunk {
            return Err(Error::Demux("stsc chunk numbers decrease".into()));
        }
        for chunk in first_chunk..=last_chunk {
            let mut pos = *chunk_offsets
                .get(chunk - 1)
                .ok_or_else(|| Error::Demux(format!("stsc references chunk {chunk} past stco")))?;
            for _ in 0..samples_per_chunk {
                if sample >= sample_count {
                    return Err(Error::Demux("stsc describes more samples than stsz".into()));
                }
                offsets.push(pos);
                pos = pos
                    .checked_add(sizes[sample] as usize)
                    .ok_or_else(|| Error::Demux("sample offset overflows".into()))?;
                sample += 1;
            }
        }
    }
    if sample != sample_count {
        return Err(Error::Demux(format!(
            "stsc covers {sample} samples, stsz declares {sample_count}"
        )));
    }
    Ok(offsets)
}

/// Keyframe flag per sample. Absent `stss` means every sample is a sync
/// sample, per spec.
fn read_stss(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
    sample_count: usize,
) -> Result<Vec<bool>, Error> {
    let Some((_, body, end)) = find_box(data, stbl_body, stbl_end, b"stss") else {
        return Ok(vec![true; sample_count]);
    };
    let entries_start = body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("stss box offset overflows".into()))?;
    if entries_start > end {
        return Err(Error::Demux("truncated stss box".into()));
    }
    let entry_count = u32_at(data, body + 4)?;
    let mut sync = vec![false; sample_count];
    for i in 0..entry_count as usize {
        let off = entries_start
            .checked_add(i.checked_mul(4).ok_or_else(|| {
                Error::Demux("stss entry overflows".into())
            })?)
            .ok_or_else(|| Error::Demux("stss entry overflows".into()))?;
        let entry_end = off
            .checked_add(4)
            .ok_or_else(|| Error::Demux("stss entry overflows".into()))?;
        if entry_end > end {
            return Err(Error::Demux("stss entry overruns its box".into()));
        }
        let sample_number = u32_at(data, off)? as usize;
        let index = sample_number
            .checked_sub(1)
            .ok_or_else(|| Error::Demux("stss sample_number is 0".into()))?;
        *sync
            .get_mut(index)
            .ok_or_else(|| Error::Demux("stss references a sample past stsz".into()))? = true;
    }
    Ok(sync)
}

fn u32_at(data: &[u8], pos: usize) -> Result<u32, Error> {
    data.get(pos..pos + 4)
        .map(|b| u32::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| Error::Demux(format!("truncated u32 at offset {pos}")))
}

fn i32_at(data: &[u8], pos: usize) -> Result<i32, Error> {
    data.get(pos..pos + 4)
        .map(|b| i32::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| Error::Demux(format!("truncated i32 at offset {pos}")))
}

fn u64_at(data: &[u8], pos: usize) -> Result<u64, Error> {
    data.get(pos..pos + 8)
        .map(|b| u64::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| Error::Demux(format!("truncated u64 at offset {pos}")))
}

fn i64_at(data: &[u8], pos: usize) -> Result<i64, Error> {
    data.get(pos..pos + 8)
        .map(|b| i64::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| Error::Demux(format!("truncated i64 at offset {pos}")))
}

fn i16_at(data: &[u8], pos: usize) -> Result<i16, Error> {
    data.get(pos..pos + 2)
        .map(|b| i16::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| Error::Demux(format!("truncated i16 at offset {pos}")))
}

/// The `u32` that follows the creation and modification times in a `tkhd`
/// (track ID) or `mdhd` (timescale) body.
///
/// Version 0 boxes store those times in 32 bits each, version 1 boxes in 64.
/// Writers switch to version 1 once the duration no longer fits in 32 bits.
fn u32_after_times(data: &[u8], body: usize) -> Result<u32, Error> {
    match data.get(body) {
        Some(0) => u32_at(data, body + 12),
        Some(1) => u32_at(data, body + 20),
        Some(version) => Err(Error::Demux(format!(
            "box version {version} is not supported"
        ))),
        None => Err(Error::Demux(format!("truncated box at offset {body}"))),
    }
}

fn u16_at(data: &[u8], pos: usize) -> Result<u16, Error> {
    data.get(pos..pos + 2)
        .map(|b| u16::from_be_bytes(b.try_into().unwrap()))
        .ok_or_else(|| Error::Demux(format!("truncated u16 at offset {pos}")))
}

/// One box at `pos`: `(fourcc, body_start, box_end)`.
fn read_box(data: &[u8], pos: usize) -> Result<([u8; 4], usize, usize), Error> {
    if pos + 8 > data.len() {
        return Err(Error::Demux(format!(
            "truncated box header at offset {pos}"
        )));
    }
    let size = u32_at(data, pos)? as usize;
    let fourcc: [u8; 4] = data[pos + 4..pos + 8].try_into().unwrap();
    if size < 8 {
        return Err(Error::Demux(format!(
            "box {fourcc:?} has impossible size {size}"
        )));
    }
    let end = pos
        .checked_add(size)
        .ok_or_else(|| Error::Demux("box size overflows".into()))?;
    if end > data.len() {
        return Err(Error::Demux(format!("box {fourcc:?} overruns the buffer")));
    }
    Ok((fourcc, pos + 8, end))
}

/// The first child box named `want` inside `[start, end)`: `(fourcc,
/// body_start, box_end)`.
fn find_box(data: &[u8], start: usize, end: usize, want: &[u8; 4]) -> Option<(u32, usize, usize)> {
    all_boxes(data, start, end, want).into_iter().next()
}

/// Every child box named `want` inside `[start, end)`.
fn all_boxes(data: &[u8], start: usize, end: usize, want: &[u8; 4]) -> Vec<(u32, usize, usize)> {
    let mut pos = start;
    let mut out = Vec::new();
    while pos < end {
        let Ok((fourcc, body, box_end)) = read_box(data, pos) else {
            break;
        };
        if &fourcc == want {
            out.push((u32::from_be_bytes(fourcc), body, box_end));
        }
        pos = box_end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::avcc;
    use crate::demux::AnnexBDemuxer;
    use crate::mux::Mp4Muxer;

    const FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/tapo-1080p-cabac-8x8.h264");

    /// `Mp4Muxer` only writes bytes inside `finalize`, which consumes the
    /// muxer — there is no `self` left afterward to hand a writer back from.
    /// A shared buffer lets this test read the bytes anyway.
    #[derive(Clone)]
    struct SharedBuf(std::rc::Rc<std::cell::RefCell<Vec<u8>>>);

    impl std::io::Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn muxed_fixture() -> Vec<u8> {
        let mut demux = AnnexBDemuxer::new(FIXTURE, 22).unwrap();
        let tracks: Vec<Track> = demux
            .tracks()
            .iter()
            .cloned()
            .map(|mut t| {
                t.extra_data = avcc::parameter_set_record(&t.extra_data).unwrap();
                t
            })
            .collect();

        let buf = SharedBuf(std::rc::Rc::new(std::cell::RefCell::new(Vec::new())));
        let mut mux = Mp4Muxer::new(buf.clone(), tracks).unwrap();
        while let Some(pkt) = demux.read_packet().unwrap() {
            mux.write_packet(&Packet {
                data: bytes::Bytes::from(avcc::access_unit_to_avcc(&pkt.data)),
                ..pkt
            })
            .unwrap();
        }
        mux.finalize().unwrap();
        let bytes = buf.0.borrow().clone();
        bytes
    }

    #[test]
    fn parses_track_and_samples_from_our_own_muxer() {
        let bytes = muxed_fixture();
        let mut demux = Mp4Demuxer::new(&bytes).unwrap();

        assert_eq!(demux.tracks().len(), 1);
        assert_eq!(demux.tracks()[0].codec, Codec::H264);
        assert!(matches!(
            demux.tracks()[0].kind,
            TrackKind::Video {
                width: 1920,
                height: 1080
            }
        ));

        let mut count = 0;
        let mut last_pts = None;
        while let Some(pkt) = demux.read_packet().unwrap() {
            if let Some(prev) = last_pts {
                assert!(pkt.pts >= prev);
            }
            last_pts = Some(pkt.pts);
            count += 1;
        }
        assert_eq!(count, 4);
    }

    #[test]
    fn reads_the_field_after_the_times_in_both_box_versions() {
        let mut v0 = vec![0, 0, 0, 0];
        v0.extend_from_slice(&[0xAA; 8]);
        v0.extend_from_slice(&90_000u32.to_be_bytes());
        assert_eq!(u32_after_times(&v0, 0).unwrap(), 90_000);

        let mut v1 = vec![1, 0, 0, 0];
        v1.extend_from_slice(&[0xAA; 16]);
        v1.extend_from_slice(&90_000u32.to_be_bytes());
        assert_eq!(u32_after_times(&v1, 0).unwrap(), 90_000);
    }

    #[test]
    fn rejects_unknown_and_truncated_box_versions() {
        assert!(u32_after_times(&[2; 32], 0).is_err());
        assert!(u32_after_times(&[1, 0, 0, 0], 0).is_err());
        assert!(u32_after_times(&[], 0).is_err());
    }

    #[test]
    fn rejects_a_file_with_no_moov() {
        assert!(Mp4Demuxer::new(&[0, 0, 0, 8, b'f', b't', b'y', b'p']).is_err());
    }

    fn mk_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(body);
        out
    }

    fn full_box(payload: &[u8]) -> Vec<u8> {
        let mut b = vec![0u8; 4];
        b.extend_from_slice(payload);
        b
    }

    type CttsEntry = (u32, i32);
    type ElstEntry = (u64, i64, i16, i16);

    /// A minimal one-track MP4 with `samples` samples and the requested
    /// `stts`, `ctts` and `elst` boxes. The track timescale and the movie
    /// timescale are both 1000.
    fn synthetic_mp4(
        deltas: &[u32],
        ctts: Option<(u8, &[CttsEntry])>,
        elst: Option<(u8, &[ElstEntry])>,
    ) -> Vec<u8> {
        let make_moov = |payload_start: usize| {
            let samples = deltas.len();

            let mut mvhd = full_box(&[]);
            mvhd.extend_from_slice(&[0; 8]);
            mvhd.extend_from_slice(&1000u32.to_be_bytes());
            mvhd.extend_from_slice(&0u32.to_be_bytes());
            let mvhd = mk_box(b"mvhd", &mvhd);

            let mut tkhd = full_box(&[]);
            tkhd.extend_from_slice(&[0; 8]);
            tkhd.extend_from_slice(&1u32.to_be_bytes());
            let tkhd = mk_box(b"tkhd", &tkhd);

            let edts = elst.map(|(version, entries)| {
                let mut body = vec![version, 0, 0, 0];
                body.extend_from_slice(&(entries.len() as u32).to_be_bytes());
                for &(duration, media_time, rate_integer, rate_fraction) in entries {
                    if version == 0 {
                        body.extend_from_slice(&(duration as u32).to_be_bytes());
                        body.extend_from_slice(&(media_time as i32).to_be_bytes());
                    } else {
                        body.extend_from_slice(&duration.to_be_bytes());
                        body.extend_from_slice(&media_time.to_be_bytes());
                    }
                    body.extend_from_slice(&rate_integer.to_be_bytes());
                    body.extend_from_slice(&rate_fraction.to_be_bytes());
                }
                mk_box(b"edts", &mk_box(b"elst", &body))
            });

            let mut mdhd = full_box(&[]);
            mdhd.extend_from_slice(&[0; 8]);
            mdhd.extend_from_slice(&1000u32.to_be_bytes());
            mdhd.extend_from_slice(&0u32.to_be_bytes());
            let mdhd = mk_box(b"mdhd", &mdhd);

            let mut hdlr = full_box(&[0; 4]);
            hdlr.extend_from_slice(b"vide");
            let hdlr = mk_box(b"hdlr", &hdlr);

            let mut avc1 = vec![0u8; 78];
            avc1[24..26].copy_from_slice(&352u16.to_be_bytes());
            avc1[26..28].copy_from_slice(&288u16.to_be_bytes());
            avc1.extend_from_slice(&mk_box(b"avcC", &[1, 0x64, 0, 0]));
            let mut stsd = full_box(&1u32.to_be_bytes());
            stsd.extend_from_slice(&mk_box(b"avc1", &avc1));
            let stsd = mk_box(b"stsd", &stsd);

            let mut stts = full_box(&(deltas.len() as u32).to_be_bytes());
            for &delta in deltas {
                stts.extend_from_slice(&1u32.to_be_bytes());
                stts.extend_from_slice(&delta.to_be_bytes());
            }
            let stts = mk_box(b"stts", &stts);

            let ctts = ctts.map(|(version, entries)| {
                let mut body = vec![version, 0, 0, 0];
                body.extend_from_slice(&(entries.len() as u32).to_be_bytes());
                for &(count, offset) in entries {
                    body.extend_from_slice(&count.to_be_bytes());
                    body.extend_from_slice(&offset.to_be_bytes());
                }
                mk_box(b"ctts", &body)
            });

            let mut stsc = full_box(&1u32.to_be_bytes());
            stsc.extend_from_slice(&1u32.to_be_bytes());
            stsc.extend_from_slice(&1u32.to_be_bytes());
            stsc.extend_from_slice(&1u32.to_be_bytes());
            let stsc = mk_box(b"stsc", &stsc);

            let mut stsz = full_box(&0u32.to_be_bytes());
            stsz.extend_from_slice(&(samples as u32).to_be_bytes());
            for _ in 0..samples {
                stsz.extend_from_slice(&1u32.to_be_bytes());
            }
            let stsz = mk_box(b"stsz", &stsz);

            let mut stco = full_box(&(samples as u32).to_be_bytes());
            for i in 0..samples {
                stco.extend_from_slice(&((payload_start + i) as u32).to_be_bytes());
            }
            let stco = mk_box(b"stco", &stco);

            let mut stbl = stsd;
            stbl.extend_from_slice(&stts);
            if let Some(ctts) = &ctts {
                stbl.extend_from_slice(ctts);
            }
            stbl.extend_from_slice(&stsc);
            stbl.extend_from_slice(&stsz);
            stbl.extend_from_slice(&stco);
            let stbl = mk_box(b"stbl", &stbl);

            let mut minf = mk_box(b"vmhd", &full_box(&[0; 8]));
            minf.extend_from_slice(&mk_box(b"dinf", &[]));
            minf.extend_from_slice(&stbl);
            let minf = mk_box(b"minf", &minf);

            let mut mdia = mdhd;
            mdia.extend_from_slice(&hdlr);
            mdia.extend_from_slice(&minf);
            let mdia = mk_box(b"mdia", &mdia);

            let mut trak = tkhd;
            if let Some(edts) = &edts {
                trak.extend_from_slice(edts);
            }
            trak.extend_from_slice(&mdia);
            let trak = mk_box(b"trak", &trak);

            let mut moov = mvhd;
            moov.extend_from_slice(&trak);
            mk_box(b"moov", &moov)
        };

        let ftyp = mk_box(b"ftyp", b"isom\0\0\0\0isom");
        // Building the moov twice with a placeholder keeps its size fixed,
        // so the second pass knows where the sample payloads start.
        let placeholder = ftyp.len() + make_moov(0).len();
        let moov = make_moov(placeholder);
        let mut out = ftyp;
        out.extend_from_slice(&moov);
        out.extend(std::iter::repeat_n(0u8, deltas.len()));
        out
    }

    fn all_pts(bytes: &[u8]) -> Result<Vec<std::time::Duration>, Error> {
        let mut demux = Mp4Demuxer::new(bytes)?;
        let mut pts = Vec::new();
        while let Some(pkt) = demux.read_packet()? {
            pts.push(pkt.pts);
        }
        Ok(pts)
    }

    #[test]
    fn accepts_negative_ctts_offsets() {
        let bytes = synthetic_mp4(
            &[1000, 1000, 1000],
            Some((0, &[(1, -500), (2, 0)])),
            None,
        );
        assert_eq!(
            all_pts(&bytes).unwrap(),
            [
                std::time::Duration::ZERO,
                std::time::Duration::from_millis(1500),
                std::time::Duration::from_millis(2500),
            ]
        );
    }

    #[test]
    fn adds_a_leading_empty_edit_to_every_pts() {
        let bytes = synthetic_mp4(
            &[1000, 1000, 1000],
            None,
            Some((0, &[(500, -1, 1, 0), (3000, 0, 1, 0)])),
        );
        assert_eq!(
            all_pts(&bytes).unwrap(),
            [
                std::time::Duration::from_millis(500),
                std::time::Duration::from_millis(1500),
                std::time::Duration::from_millis(2500),
            ]
        );
    }

    #[test]
    fn rejects_a_ctts_that_covers_too_few_samples() {
        let bytes = synthetic_mp4(&[1000, 1000, 1000], Some((0, &[(2, 0)])), None);
        assert!(Mp4Demuxer::new(&bytes).is_err());
    }

    #[test]
    fn rejects_an_edit_list_with_two_segments() {
        let bytes = synthetic_mp4(
            &[1000, 1000],
            None,
            Some((0, &[(1000, 0, 1, 0), (1000, 0, 1, 0)])),
        );
        let error = Mp4Demuxer::new(&bytes).err().expect("must be rejected");
        assert!(
            error
                .to_string()
                .contains("edit lists with more than one segment are not supported"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn media_time_later_than_the_first_picture_starts_at_zero() {
        let bytes = synthetic_mp4(
            &[1000, 1000, 1000],
            None,
            Some((0, &[(3000, 2000, 1, 0)])),
        );
        assert_eq!(
            all_pts(&bytes).unwrap(),
            [
                std::time::Duration::ZERO,
                std::time::Duration::from_millis(1000),
                std::time::Duration::from_millis(2000),
            ]
        );
    }
}
