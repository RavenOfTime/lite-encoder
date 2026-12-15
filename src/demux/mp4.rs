//! MP4 (ISOBMFF) demux: H.264 video only, mirroring [`super::super::mux::Mp4Muxer`].
//!
//! Samples are addressed by absolute file offset (`stco`), so `mdat` never
//! needs to be located explicitly — every sample slices straight out of the
//! file regardless of which box notionally contains it. `co64` (64-bit chunk
//! offsets, for files over 4 GiB) is rejected outright rather than silently
//! mishandled. `ctts` and `edts/elst` are understood: samples travel in
//! decode order with their presentation time derived from composition
//! offsets and any edit list.

use crate::media::{Codec, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::Demuxer;

pub struct Mp4Demuxer {
    tracks: Vec<Track>,
    packets: std::vec::IntoIter<Packet>,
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
        let mut packets = Vec::new();
        for (_, trak_body, trak_end) in all_boxes(data, moov_body, moov_end, b"trak") {
            let (track, track_packets) =
                read_trak(data, trak_body, trak_end, movie_timescale)?;
            tracks.push(track);
            packets.extend(track_packets);
        }
        if tracks.is_empty() {
            return Err(Error::Demux("moov has no trak".into()));
        }
        // Stable sort keeps packets of one track in table order and breaks
        // ties between tracks by the order their `trak` boxes appear.
        packets.sort_by_key(|(decode_time, _)| *decode_time);
        let packets: Vec<Packet> = packets.into_iter().map(|(_, packet)| packet).collect();

        Ok(Mp4Demuxer {
            tracks,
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
}

fn read_trak(
    data: &[u8],
    trak_body: usize,
    trak_end: usize,
    movie_timescale: Option<u64>,
) -> Result<(Track, Vec<(std::time::Duration, Packet)>), Error> {
    let (_, tkhd_body, _) = find_box(data, trak_body, trak_end, b"tkhd")
        .ok_or_else(|| Error::Demux("trak missing tkhd".into()))?;
    let track_id = u32_after_times(data, tkhd_body)?;

    let (_, mdia_body, mdia_end) = find_box(data, trak_body, trak_end, b"mdia")
        .ok_or_else(|| Error::Demux("trak missing mdia".into()))?;

    let (_, hdlr_body, _) = find_box(data, mdia_body, mdia_end, b"hdlr")
        .ok_or_else(|| Error::Demux("mdia missing hdlr".into()))?;
    let handler = &data[hdlr_body + 8..hdlr_body + 12];
    if handler != b"vide" {
        return Err(Error::Demux(format!(
            "handler {:?} is not supported (video only)",
            std::str::from_utf8(handler).unwrap_or("?")
        )));
    }

    let (_, mdhd_body, _) = find_box(data, mdia_body, mdia_end, b"mdhd")
        .ok_or_else(|| Error::Demux("mdia missing mdhd".into()))?;
    let timescale = u32_after_times(data, mdhd_body)? as u64;
    if timescale == 0 {
        return Err(Error::Demux("mdhd timescale is zero".into()));
    }

    let (_, minf_body, minf_end) = find_box(data, mdia_body, mdia_end, b"minf")
        .ok_or_else(|| Error::Demux("mdia missing minf".into()))?;
    let (_, stbl_body, stbl_end) = find_box(data, minf_body, minf_end, b"stbl")
        .ok_or_else(|| Error::Demux("minf missing stbl".into()))?;

    if find_box(data, stbl_body, stbl_end, b"co64").is_some() {
        return Err(Error::Demux(
            "64-bit chunk offsets (co64) are not supported".into(),
        ));
    }

    let (codec, kind, extra_data) = read_stsd(data, stbl_body, stbl_end)?;
    let deltas = read_stts(data, stbl_body, stbl_end)?;
    let sizes = read_stsz(data, stbl_body, stbl_end)?;
    if deltas.len() != sizes.len() {
        return Err(Error::Demux(format!(
            "stts covers {} samples, stsz declares {}",
            deltas.len(),
            sizes.len()
        )));
    }
    let offsets = read_sample_offsets(data, stbl_body, stbl_end, sizes.len())?;
    let sync = read_stss(data, stbl_body, stbl_end, sizes.len())?;
    let composition_offsets = read_ctts(data, stbl_body, stbl_end, sizes.len())?;
    let (delay, media_time) = read_edit_list(data, trak_body, trak_end, movie_timescale)?;

    // Decode time is the sum of earlier `stts` deltas; composition time adds
    // this sample's `ctts` offset. The edit list's `media_time` is the point
    // in the track that plays first, so subtract it. Taking the smaller of
    // it and the smallest composition time keeps every `pts` at or above
    // zero; it also means a file trimmed to start between keyframes shows a
    // few extra pictures at the beginning, as it does today.
    let mut decode_ticks = 0u64;
    let mut decode_times = Vec::with_capacity(sizes.len());
    let mut composition = Vec::with_capacity(sizes.len());
    for (i, &delta) in deltas.iter().enumerate() {
        decode_times.push(decode_ticks);
        composition.push(
            i128::from(decode_ticks) + i128::from(composition_offsets[i]),
        );
        decode_ticks = decode_ticks
            .checked_add(delta)
            .ok_or_else(|| Error::Demux("stts decode time overflows".into()))?;
    }
    let smallest_composition = composition.iter().copied().min().unwrap_or(0);
    let start = i128::from(media_time).min(smallest_composition);

    let mut packets = Vec::with_capacity(sizes.len());
    for i in 0..sizes.len() {
        let relative = composition[i]
            .checked_sub(start)
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
        let relative = u64::try_from(relative)
            .map_err(|_| Error::Demux("timestamp overflow".into()))?;
        let pts = duration_from_ticks(relative, timescale)?
            .checked_add(delay)
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
        let decode_time = duration_from_ticks(decode_times[i], timescale)?;
        let (offset, size) = (offsets[i], sizes[i]);
        let end = offset
            .checked_add(size as usize)
            .ok_or_else(|| Error::Demux("sample offset+size overflows".into()))?;
        let bytes = data
            .get(offset..end)
            .ok_or_else(|| Error::Demux(format!("sample {i} at 0x{offset:x} overruns the file")))?;
        packets.push((
            decode_time,
            Packet {
                track: TrackId(track_id),
                pts,
                keyframe: sync[i],
                data: bytes::Bytes::copy_from_slice(bytes),
            },
        ));
    }

    Ok((
        Track {
            id: TrackId(track_id),
            codec,
            kind,
            extra_data,
        },
        packets,
    ))
}

fn duration_from_ticks(ticks: u64, timescale: u64) -> Result<std::time::Duration, Error> {
    let ns = (ticks as u128)
        .checked_mul(1_000_000_000)
        .and_then(|n| n.checked_div(timescale as u128))
        .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
    Ok(std::time::Duration::from_nanos(ns as u64))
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

fn read_stsd(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
) -> Result<(Codec, TrackKind, Vec<u8>), Error> {
    let (_, stsd_body, stsd_end) = find_box(data, stbl_body, stbl_end, b"stsd")
        .ok_or_else(|| Error::Demux("stbl missing stsd".into()))?;
    // version+flags(4) + entry_count(4) precede the sample entries.
    let (_, avc1_body, avc1_end) =
        find_box(data, stsd_body + 8, stsd_end, b"avc1").ok_or_else(|| {
            Error::Demux("stsd has no avc1 sample entry (video codec unsupported)".into())
        })?;

    let width = u16_at(data, avc1_body + 24)? as u32;
    let height = u16_at(data, avc1_body + 26)? as u32;

    let (_, avcc_body, avcc_end) = find_box(data, avc1_body + 78, avc1_end, b"avcC")
        .ok_or_else(|| Error::Demux("avc1 sample entry has no avcC box".into()))?;
    let extra_data = data[avcc_body..avcc_end].to_vec();

    Ok((Codec::H264, TrackKind::Video { width, height }, extra_data))
}

/// Per-sample decode-time deltas (in track ticks), expanded from `stts` runs.
fn read_stts(data: &[u8], stbl_body: usize, stbl_end: usize) -> Result<Vec<u64>, Error> {
    let (_, body, end) = find_box(data, stbl_body, stbl_end, b"stts")
        .ok_or_else(|| Error::Demux("stbl missing stts".into()))?;
    let entry_count = u32_at(data, body + 4)?;
    let mut out = Vec::new();
    for i in 0..entry_count {
        let off = body + 8 + i as usize * 8;
        if off + 8 > end {
            return Err(Error::Demux("stts entry overruns its box".into()));
        }
        let count = u32_at(data, off)?;
        let delta = u32_at(data, off + 4)? as u64;
        out.extend(std::iter::repeat_n(delta, count as usize));
    }
    Ok(out)
}

fn read_stsz(data: &[u8], stbl_body: usize, stbl_end: usize) -> Result<Vec<u32>, Error> {
    let (_, body, end) = find_box(data, stbl_body, stbl_end, b"stsz")
        .ok_or_else(|| Error::Demux("stbl missing stsz".into()))?;
    let uniform_size = u32_at(data, body + 4)?;
    let sample_count = u32_at(data, body + 8)? as usize;
    if uniform_size != 0 {
        return Ok(vec![uniform_size; sample_count]);
    }
    let mut out = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        let off = body + 12 + i * 4;
        if off + 4 > end {
            return Err(Error::Demux("stsz entry overruns its box".into()));
        }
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
    sample_count: usize,
) -> Result<Vec<usize>, Error> {
    let (_, stco_body, stco_end) = find_box(data, stbl_body, stbl_end, b"stco")
        .ok_or_else(|| Error::Demux("stbl missing stco".into()))?;
    let chunk_count = u32_at(data, stco_body + 4)? as usize;
    let mut chunk_offsets = Vec::with_capacity(chunk_count);
    for i in 0..chunk_count {
        let off = stco_body + 8 + i * 4;
        if off + 4 > stco_end {
            return Err(Error::Demux("stco entry overruns its box".into()));
        }
        chunk_offsets.push(u32_at(data, off)? as usize);
    }

    let (_, stsc_body, stsc_end) = find_box(data, stbl_body, stbl_end, b"stsc")
        .ok_or_else(|| Error::Demux("stbl missing stsc".into()))?;
    let stsc_entries = u32_at(data, stsc_body + 4)?;
    // (first_chunk, samples_per_chunk), 1-based chunk numbers, spec-sorted.
    let mut runs = Vec::with_capacity(stsc_entries as usize);
    for i in 0..stsc_entries {
        let off = stsc_body + 8 + i as usize * 12;
        if off + 12 > stsc_end {
            return Err(Error::Demux("stsc entry overruns its box".into()));
        }
        runs.push((u32_at(data, off)? as usize, u32_at(data, off + 4)? as usize));
    }

    let sizes = read_stsz(data, stbl_body, stbl_end)?;
    let mut offsets = Vec::with_capacity(sample_count);
    let mut sample = 0usize;
    for (run_idx, &(first_chunk, samples_per_chunk)) in runs.iter().enumerate() {
        let last_chunk = runs
            .get(run_idx + 1)
            .map(|&(next, _)| next - 1)
            .unwrap_or(chunk_count);
        for chunk in first_chunk..=last_chunk {
            let mut pos = *chunk_offsets
                .get(chunk - 1)
                .ok_or_else(|| Error::Demux(format!("stsc references chunk {chunk} past stco")))?;
            for _ in 0..samples_per_chunk {
                if sample >= sample_count {
                    return Err(Error::Demux("stsc describes more samples than stsz".into()));
                }
                offsets.push(pos);
                pos += sizes[sample] as usize;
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
    let entry_count = u32_at(data, body + 4)?;
    let mut sync = vec![false; sample_count];
    for i in 0..entry_count {
        let off = body + 8 + i as usize * 4;
        if off + 4 > end {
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
