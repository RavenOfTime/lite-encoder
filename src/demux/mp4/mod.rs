//! MP4 (ISOBMFF) demux: H.264, H.265, AV1 and VP9 video, AAC, Opus, FLAC and
//! MP3 audio, mirroring [`super::super::mux::Mp4Muxer`].
//!
//! Samples are addressed by absolute file offset (`stco`, `co64` or a
//! fragment's `trun`), so `mdat` never needs to be located explicitly — every
//! sample is read straight out of the file regardless of which box notionally
//! contains it. Only the boxes that describe the samples are kept in memory;
//! a packet's bytes are read when it is its turn. `co64` (64-bit chunk offsets, for files over 4 GiB), 64-bit
//! box sizes and size-0 boxes that run to the end of their parent are
//! understood. `ctts` and `edts/elst` are understood: samples travel in decode
//! order with their presentation time derived from composition offsets and any
//! edit list. Tracks this demuxer cannot carry are reported through
//! [`Demuxer::skipped`] rather than rejected.
//!
//! A fragmented file keeps some or all of its samples in `moof` boxes after
//! `moov`; [`fragments`] reads those onto the end of each track.
//!
//! Packets of all tracks come out sorted by decode time, on the timeline that
//! the edit lists give. Packets of one track keep the order the file lists
//! them in, and at equal times the track whose `trak` comes first goes first.

mod about;
mod edits;
mod fragments;
mod in_band;
mod pcm;
mod texts;

use texts::Texts;

use crate::audio::{decoded_rate, packet_frames};
use crate::codec::aac::AudioSpecificConfig;
use crate::codec::flac::metadata;
use crate::codec::mpeg4::stream as mpeg4;
use crate::codec::prores;
use crate::media::{
    Carried, Codec, Colour, Display, Metadata, Packet, PixelAspect, Rotation, Track, TrackId,
    TrackKind,
};
use crate::mux::mp4::{av1, opus, vp9};
use crate::subtitle::SubtitleTrack;
use crate::Error;

use super::samples::Recast;
use super::source::{Headers, Listed};
use super::{
    avcc_colour, avcc_pixel_aspect, hvcc_colour, hvcc_pixel_aspect, no_usable_track, Audible,
    Demuxer, PacketInfo, SkippedKind, SkippedTrack, Source,
};

/// The longest header of a box: size, name and a 64-bit size.
const BOX_HEADER: usize = 16;

pub struct Mp4Demuxer {
    source: Source,
    /// Where `moov` is.
    moov: std::ops::Range<u64>,
    /// How much later packets are here than in the file, where the first may be
    /// before 0.
    shift: std::time::Duration,
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    texts: Vec<Texts>,
    /// The same without their samples.
    subtitles: Vec<SubtitleTrack>,
    audible: Vec<(TrackId, Audible)>,
    packets: std::vec::IntoIter<Listed>,
    /// The tracks whose bytes aren't as packets have them.
    changes: Vec<(TrackId, Recast)>,
    damage: Option<String>,
}

struct RawPacket {
    sort_key: i128,
    pts_ns: i128,
    packet: Listed,
}

/// One sample, as `moov`'s tables or a fragment's `trun` describe it.
struct Sample {
    /// Where its bytes start in the file.
    offset: usize,
    size: u32,
    /// Decode time, in track ticks.
    decode: u64,
    /// Presentation time minus decode time, in track ticks.
    composition: i64,
    keyframe: bool,
}

/// A track this demuxer can carry, while its samples are being collected.
struct TrackReader {
    track: Track,
    /// Where the body of its sample entry is.
    entry: (usize, usize),
    timescale: u64,
    /// The edit list's delay, in nanoseconds.
    delay_ns: i128,
    /// The point in the track that plays first, from the edit list, in track
    /// ticks.
    media_time: i64,
    /// What is played one after the other, if that isn't all in one go.
    parts: Vec<edits::Part>,
    /// The point in the track where the edit list stops, in track ticks, and
    /// how far off its rounding may be. `None` when it plays to the end.
    edit_end: Option<(i64, i64)>,
    /// How many of the samples `moov` lists, and not a fragment.
    samples_in_moov: usize,
    samples: Vec<Sample>,
    /// Sum of the samples' sizes.
    total_size: u64,
    /// Where decode time has got to: the end of the last sample.
    next_decode: u64,
    /// How many samples `moov` lists that aren't in the file.
    missing: usize,
    /// For a track of subtitles, whose `track` is only there for its number.
    subtitles: Option<Box<SubtitleTrack>>,
    /// For samples that are stored in another way than packets have them.
    recast: Recast,
}

enum ReadTrak {
    Supported(Box<TrackReader>),
    Skipped(SkippedTrack),
}

impl TrackReader {
    /// End the track before the first sample that isn't all in the file, which
    /// was cut short then: a download that broke off, a disk that was full.
    fn leave_out_what_is_missing(&mut self, file_length: u64) {
        let is_missing = |sample: &Sample| {
            (sample.offset as u64)
                .checked_add(u64::from(sample.size))
                .is_none_or(|end| end > file_length)
        };
        let Some(first) = self.samples.iter().position(is_missing) else {
            return;
        };
        self.next_decode = self.samples[first].decode;
        self.missing = self.samples.len() - first;
        self.samples.truncate(first);
        self.samples_in_moov = first;
        self.edit_end = None;
    }

    /// Turn the samples into packets. `length` is that of the file, and all
    /// of them have to be in it.
    ///
    /// Subtract the edit list's `media_time` (the point in the track that
    /// plays first) and add the edit list's delay, all in signed nanoseconds.
    /// The file-wide zero point is chosen once every track has been read.
    fn add_packets(
        self,
        length: u64,
        packets: &mut Vec<RawPacket>,
    ) -> Result<(), Error> {
        let overflow = || Error::Demux("timestamp overflow".into());
        if !self.parts.is_empty() {
            for placed in self.placed()? {
                let sample = &self.samples[placed.sample];
                let packet = Listed {
                    track: self.track.id,
                    pts: std::time::Duration::ZERO,
                    keyframe: sample.keyframe,
                    bytes: sample.range(length, placed.sample)?,
                };
                packets.push(RawPacket { sort_key: placed.key, pts_ns: placed.time, packet });
            }
            return Ok(());
        }
        // Fragments may overlap in time. Holding the key at the largest so
        // far keeps this track's packets in the order the file lists them.
        let mut last_key = i128::MIN;
        packets.reserve(self.samples.len());
        for (i, sample) in self.samples.iter().enumerate() {
            let decode = i128::from(sample.decode)
                .checked_sub(i128::from(self.media_time))
                .ok_or_else(overflow)?;
            let composed = decode
                .checked_add(i128::from(sample.composition))
                .ok_or_else(overflow)?;
            let pts_ns = ticks_to_ns(composed, self.timescale)?
                .checked_add(self.delay_ns)
                .ok_or_else(overflow)?;
            let sort_key = ticks_to_ns(decode, self.timescale)?
                .checked_add(self.delay_ns)
                .ok_or_else(overflow)?
                .max(last_key);
            last_key = sort_key;
            packets.push(RawPacket {
                sort_key,
                pts_ns,
                packet: Listed {
                    track: self.track.id,
                    pts: std::time::Duration::ZERO,
                    keyframe: sample.keyframe,
                    bytes: sample.range(length, i)?,
                },
            });
        }
        Ok(())
    }

    /// Where the samples are if the edit list has several parts.
    fn placed(&self) -> Result<Vec<edits::Placed>, Error> {
        if self.track.codec.is_video() && self.subtitles.is_none() {
            edits::pictures(&self.samples, self.timescale, &self.parts)
        } else {
            edits::sound(&self.samples, self.next_decode, self.timescale, &self.parts)
        }
    }

    /// From when on and up to when something is seen or heard then, on the timeline
    /// that `add_packets` puts the packets on.
    fn heard_in_parts(&self) -> Result<(Option<i128>, Option<i128>), Error> {
        let (Some(first), Some(last)) = (self.parts.first(), self.parts.last()) else {
            return Ok((None, None));
        };
        let length = i128::from(last.to) - i128::from(last.from);
        let is_open = last.to == i64::MAX || self.track.codec.is_video();
        let end = if is_open { None } else { Some(last.start + ticks_to_ns(length, self.timescale)?) };
        Ok((Some(first.start), end))
    }

    /// When the first picture is shown, in track ticks, if there are others
    /// before the point that the edit list starts at. A millisecond is for
    /// writers that round.
    fn first_shown_ticks(&self) -> Option<i64> {
        let slack = i64::try_from(self.timescale / 1000).unwrap_or(i64::MAX);
        let start = self.media_time.saturating_sub(slack);
        let times = self.samples.iter().map(|sample| {
            let decode = i64::try_from(sample.decode).unwrap_or(i64::MAX);
            decode.saturating_add(sample.composition)
        });
        let first = times.clone().filter(|&time| time >= start).min()?;
        times.min().filter(|&earliest| earliest < first)?;
        Some(first)
    }

    /// The first and the last point in a sound track that is heard, in track
    /// ticks. `None` for one that hides nothing.
    fn heard_ticks(&self, source: &Source) -> Result<(Option<i64>, Option<i64>), Error> {
        let rate = i64::from(decoded_rate(&self.track));
        let (Some(first), Some(last)) = (self.samples.first(), self.samples.last()) else {
            return Ok((None, None));
        };
        if rate == 0 {
            return Ok((None, None));
        }
        let timescale = i64::try_from(self.timescale).unwrap_or(i64::MAX);
        let ticks = |samples: u32| i64::from(samples).saturating_mul(timescale) / rate;

        let from = if self.media_time > 0 {
            Some(self.media_time)
        } else if self.track.codec == Codec::Opus {
            // An edit list should have said it, but not every writer knows.
            let head = opus::OpusConfig::from_head(&self.track.extra_data)?;
            let first = i64::try_from(first.decode).unwrap_or(i64::MAX);
            (head.pre_skip > 0)
                .then(|| first.saturating_add(ticks(u32::from(head.pre_skip))))
        } else {
            None
        };

        // An edit list is written before the fragments are, so it can't know
        // where they end.
        let is_whole = self.samples.len() == self.samples_in_moov;
        let Some((edit_end, slack)) = self.edit_end.filter(|_| is_whole) else {
            return Ok((from, None));
        };
        // The sample table's end is as exact as the track's ticks, so where
        // the two agree it is the better one.
        let table_end = i64::try_from(self.next_decode).unwrap_or(i64::MAX);
        let end = if edit_end.abs_diff(table_end) <= slack.unsigned_abs() {
            table_end
        } else {
            edit_end
        };
        // The table may cut the last packet short, but decoding it gives all
        // of its samples.
        let bytes = last.bytes(source, self.samples.len() - 1)?;
        let length = packet_frames(&self.track, &bytes).map_or(0, ticks);
        let decoded_end = i64::try_from(last.decode).unwrap_or(i64::MAX).saturating_add(length);
        Ok((from, Some(end).filter(|&end| end < decoded_end)))
    }

    /// A point in the track on the timeline that `add_packets` puts its
    /// packets on.
    fn ticks_to_timeline(&self, ticks: i64) -> Result<i128, Error> {
        if let Some(part) = self.parts.iter().rev().find(|part| part.from <= ticks) {
            let apart = i128::from(ticks.min(part.to)) - i128::from(part.from);
            return Ok(part.start + ticks_to_ns(apart, self.timescale)?);
        }
        ticks_to_ns(i128::from(ticks) - i128::from(self.media_time), self.timescale)?
            .checked_add(self.delay_ns)
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))
    }
}

impl Sample {
    /// Where its bytes are in a file of `length` bytes. `index` only names it
    /// in the error.
    fn range(&self, length: u64, index: usize) -> Result<std::ops::Range<u64>, Error> {
        let start = self.offset as u64;
        let end = start
            .checked_add(u64::from(self.size))
            .ok_or_else(|| Error::Demux("sample offset+size overflows".into()))?;
        if end > length {
            return Err(Error::Demux(format!(
                "sample {index} at 0x{start:x} overruns the file"
            )));
        }
        Ok(start..end)
    }

    fn bytes(&self, source: &Source, index: usize) -> Result<bytes::Bytes, Error> {
        source.read(self.range(source.len(), index)?)
    }
}

impl Mp4Demuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(bytes::Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(data: bytes::Bytes) -> Result<Self, Error> {
        Self::from_source(data.into())
    }

    /// Read from `source`, each packet's bytes when it is its turn.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        let moov = find_moov(&source)?.ok_or_else(|| Error::Demux("no moov box".into()))?;
        // Offsets into `moov` from here on, not into the file.
        let after_moov = moov.end;
        let moov_place = moov.clone();
        let moov = source.read(moov)?;
        let whole = &moov;
        let data: &[u8] = &moov;
        let (_, moov_body, moov_end) = read_box(data, 0, data.len())?;

        let movie_timescale = match find_box(data, moov_body, moov_end, b"mvhd") {
            Some((_, body, _)) => Some(u32_after_times(data, body)? as u64),
            None => None,
        };

        let mut readers = Vec::new();
        let mut skipped = Vec::new();
        let mut chapters = None;
        for (_, trak_body, trak_end) in all_boxes(data, moov_body, moov_end, b"trak") {
            let mut track = match read_trak(data, trak_body, trak_end, movie_timescale, source.len())? {
                ReadTrak::Supported(reader) => {
                    readers.push(*reader);
                    continue;
                }
                ReadTrak::Skipped(track) => track,
            };
            let place = (moov_body, moov_end);
            if chapters.get_or_insert_with(|| about::chapter_tracks(data, place)).contains(&track.id) {
                track.kind = SkippedKind::Chapters;
            } else if track.kind == SkippedKind::Other {
                let place = (trak_body, trak_end);
                if let Some(reader) = read_text(whole, place, track.id, movie_timescale, source.len()) {
                    readers.push(reader);
                    continue;
                }
            }
            skipped.push(track);
        }
        if readers.is_empty() {
            if skipped.is_empty() {
                return Err(Error::Demux("moov has no trak".into()));
            }
            return Err(no_usable_track(&skipped));
        }

        let trex = fragments::read_mvex(data, (moov_body, moov_end))?;
        let damage = fragments::read(&source, after_moov, trex, &mut readers, &skipped)?;
        let missing: usize = readers.iter().map(|reader| reader.missing).sum();
        let damage = match (missing, damage) {
            (0, damage) => damage.map(|reason| format!("a fragment is damaged: {reason}")),
            _ => Some(format!("the file has been cut short; its last {missing} packets are missing")),
        };
        if readers.iter().all(|reader| reader.samples.is_empty()) {
            let reason = damage.map_or(String::new(), |reason| format!(" ({reason})"));
            return Err(Error::Demux(format!(
                "the file has no samples: its tracks are empty, in moov and in any fragments{reason}"
            )));
        }
        let mut texts = Vec::new();
        for reader in readers.extract_if(.., |reader| reader.subtitles.is_some()) {
            if let Some(track) = reader.subtitles.clone() {
                texts.push(Texts::new(*track, reader, source.len())?);
            }
        }
        let mut tracks = Vec::with_capacity(readers.len());
        let mut packets = Vec::new();
        let mut heard = Vec::new();
        let mut changes = Vec::new();
        for mut reader in readers {
            if reader.recast.is_needed() {
                changes.push((reader.track.id, std::mem::take(&mut reader.recast)));
            }
            in_band::complete_extra_data(data, &source, &mut reader)?;
            in_band::read_mpeg_audio_header(&source, &mut reader)?;
            in_band::read_aac_packet(&source, &mut reader)?;
            in_band::read_ac3_header(&source, &mut reader)?;
            in_band::read_dts_header(&source, &mut reader)?;
            let track = reader.track.clone();
            if !reader.parts.is_empty() {
                let (from, to) = reader.heard_in_parts()?;
                heard.push((track.id, from, to));
            } else if track.codec.is_video() {
                if let Some(from) = reader.first_shown_ticks() {
                    heard.push((track.id, Some(reader.ticks_to_timeline(from)?), None));
                }
            } else {
                let (from, to) = reader.heard_ticks(&source)?;
                let from = from.map(|from| reader.ticks_to_timeline(from)).transpose()?;
                let to = to.map(|to| reader.ticks_to_timeline(to)).transpose()?;
                heard.push((track.id, from, to));
            }
            tracks.push(track);
            reader.add_packets(source.len(), &mut packets)?;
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
        let packets: Vec<Listed> = ordered.into_iter().map(|(_, packet)| packet).collect();

        let shifted = |ns: i128| {
            let ns = ns.saturating_add(shift).clamp(0, i128::from(u64::MAX));
            std::time::Duration::from_nanos(ns as u64)
        };
        let audible = heard
            .into_iter()
            .map(|(id, from, to)| {
                let from = from.map_or(std::time::Duration::ZERO, shifted);
                (id, Audible { from, to: to.map(shifted) })
            })
            .collect();

        Ok(Mp4Demuxer {
            source,
            moov: moov_place,
            shift: std::time::Duration::from_nanos(u64::try_from(shift).unwrap_or(0)),
            tracks,
            skipped,
            subtitles: texts.iter().map(|texts| texts.track.clone()).collect(),
            texts,
            audible,
            packets: packets.into_iter(),
            changes,
            damage,
        })
    }

    /// The packet as its codec has it.
    fn changed(&self, packet: Packet) -> Packet {
        match self.changes.iter().find(|(track, _)| *track == packet.track) {
            Some((_, recast)) => Packet { data: recast.apply(packet.data), ..packet },
            None => packet,
        }
    }
}

impl Demuxer for Mp4Demuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let packet = self.packets.next().map(|packet| packet.read(&self.source)).transpose()?;
        Ok(packet.map(|packet| self.changed(packet)))
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let packet =
            self.packets.next().map(|packet| packet.read_if(&self.source, wants)).transpose()?;
        Ok(packet.map(|packet| self.changed(packet)))
    }

    fn upcoming(&self, count: usize) -> Option<Vec<PacketInfo>> {
        Some(self.packets.as_slice().iter().take(count).map(Listed::info).collect())
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn subtitle_tracks(&self) -> &[SubtitleTrack] {
        &self.subtitles
    }

    fn read_subtitles(&mut self, id: u32) -> Result<SubtitleTrack, Error> {
        let texts = self.texts.iter().find(|texts| texts.track.id == id);
        let texts = texts
            .ok_or_else(|| Error::Demux(format!("there are no subtitles with the number {id}")))?;
        texts.read(&self.source, self.shift)
    }

    fn damage(&self) -> Option<&str> {
        self.damage.as_deref()
    }

    fn audible(&self, track: TrackId) -> Audible {
        self.audible
            .iter()
            .find(|(id, _)| *id == track)
            .map_or(Audible::ALL, |(_, audible)| *audible)
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        let tracks = self.tracks.iter().map(|track| track.id.0);
        let ids = tracks.chain(self.skipped.iter().map(|track| track.id));
        let moov = self.source.read(self.moov.clone())?;
        Ok(about::read(&self.source, &moov, ids)?.later(self.shift))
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
    read_box(data, start, stsd_end)
        .ok()
        .map(|(fourcc, _, _)| fourcc)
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
    file_length: u64,
) -> Result<ReadTrak, Error> {
    let (_, tkhd_body, tkhd_end) = find_box(data, trak_body, trak_end, b"tkhd")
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
        // The second is what sequences of pictures in HEIF and AVIF files have.
        b"vide" | b"pict" => SkippedKind::Video,
        b"soun" => SkippedKind::Audio,
        _ => return skipped(SkippedKind::Other, skipped_format(data, mdia_body, mdia_end)),
    };

    let (stbl_body, stbl_end) = find_stbl(data, mdia_body, mdia_end)?;
    let (stsd_body, stsd_end) = find_stsd(data, stbl_body, stbl_end)?;
    let entries_start = stsd_body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("stsd box offset overflows".into()))?;
    let mut chosen: Option<([u8; 4], usize, usize)> = None;
    let mut first_entry = None;
    let mut pos = entries_start;
    while pos < stsd_end {
        let Ok((fourcc, body, end)) = read_box(data, pos, stsd_end) else {
            break;
        };
        if is_encrypted(data, skipped_kind, &fourcc, body, end) {
            return Err(Error::Demux(format!(
                "track {track_id} is encrypted, and reading encrypted tracks is not supported"
            )));
        }
        if first_entry.is_none() {
            first_entry = Some(fourcc);
        }
        let wanted = if skipped_kind == SkippedKind::Video {
            matches!(
                &fourcc,
                b"avc1"
                    | b"avc3"
                    | b"hvc1"
                    | b"hev1"
                    | b"av01"
                    | b"vp09"
                    | b"jpeg"
                    | b"mjpa"
                    | b"png "
                    | b"mp4v"
                    | b"FFV1"
            ) || prores::is_name(&fourcc)
        } else {
            pcm::is_name(&fourcc) || matches!(
                &fourcc,
                b"mp4a" | b"Opus" | b"fLaC" | b"ac-3" | b"ec-3" | b"alac" | b"dtsc" | b"dtsh"
                    | b"dtsl"
                    | b"dtse"
            )
        };
        if wanted && chosen.is_none() {
            chosen = Some((fourcc, body, end));
        }
        pos = end;
    }
    let Some((fourcc, entry_body, entry_end)) = chosen else {
        let format = first_entry
            .or_else(|| first_entry_fourcc(data, stsd_body, stsd_end))
            .ok_or_else(|| Error::Demux("stsd has no sample entries".into()))?;
        return skipped(skipped_kind, fourcc_string(format));
    };
    let without = |child: &str| format!("{} (no {child})", fourcc_string(fourcc));
    let mut recast = Recast::default();
    let (codec, mut kind, extra_data) = match &fourcc {
        b"avc1" | b"avc3" => {
            let (kind, extra_data) = parse_avc1(data, entry_body, entry_end)?;
            (Codec::H264, kind, extra_data)
        }
        b"hvc1" | b"hev1" => match parse_hvc1(data, entry_body, entry_end)? {
            Some((kind, extra_data)) => (Codec::H265, kind, extra_data),
            None => return skipped(skipped_kind, without("hvcC")),
        },
        b"av01" => match parse_av01(data, entry_body, entry_end)? {
            Some((kind, extra_data)) => (Codec::Av1, kind, extra_data),
            None => return skipped(skipped_kind, without("av1C")),
        },
        b"vp09" => match parse_vp09(data, entry_body, entry_end)? {
            Some((kind, extra_data)) => (Codec::Vp9, kind, extra_data),
            None => return skipped(skipped_kind, without("vpcC")),
        },
        b"FFV1" => {
            let (kind, record) = parse_studio(data, entry_body, entry_end)?;
            (Codec::FFV1, kind, record)
        }
        name if prores::is_name(name) => {
            let (kind, _) = parse_studio(data, entry_body, entry_end)?;
            (Codec::ProRes, kind, name.to_vec())
        }
        b"jpeg" | b"mjpa" | b"png " | b"mp4v" => match parse_mjpeg(data, &fourcc, entry_body, entry_end)? {
            Ok((codec, kind, extra_data)) => (codec, kind, extra_data),
            Err(object_type) => {
                return skipped(skipped_kind, format!("mp4v.{object_type:02x}"));
            }
        },
        b"Opus" => match parse_opus(data, entry_body, entry_end)? {
            Some((kind, extra_data)) => (Codec::Opus, kind, extra_data),
            None => return skipped(skipped_kind, without("dOps")),
        },
        b"fLaC" => match parse_flac(data, entry_body, entry_end)? {
            Some((kind, extra_data)) => (Codec::Flac, kind, extra_data),
            None => return skipped(skipped_kind, without("dfLa")),
        },
        b"alac" => match parse_alac(data, entry_body, entry_end)? {
            Some((kind, extra_data)) => (Codec::Alac, kind, extra_data),
            None => return skipped(skipped_kind, without("alac")),
        },
        name if pcm::is_name(name) => {
            let timescale = read_timescale(data, mdia_body, mdia_end)?;
            match pcm::parse(data, name, (entry_body, entry_end), timescale)? {
                Some(entry) => {
                    recast = entry.recast;
                    (entry.codec, entry.kind, entry.extra_data)
                }
                None => return skipped(skipped_kind, fourcc_string(fourcc)),
            }
        }
        b"dtsc" | b"dtsh" | b"dtsl" | b"dtse" => {
            (Codec::Carried(Carried::Dts), parse_plain_audio(data, entry_body)?, Vec::new())
        }
        // The first packet says more than `dac3` and `dec3` do.
        b"ac-3" | b"ec-3" => {
            let kind = parse_plain_audio(data, entry_body)?;
            (Codec::ac3(&fourcc == b"ec-3"), kind, Vec::new())
        }
        _ => match parse_mp4a(data, entry_body, entry_end)? {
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
            // MPEG-2 and MPEG-1 audio, of any layer. The first packet says
            // which, and more reliably than the sample entry how it sounds.
            Mp4a::NotAac {
                object_type: 0x69 | 0x6b,
                sample_rate,
                channels,
            } => {
                let kind = TrackKind::Audio {
                    sample_rate,
                    channels,
                };
                (Codec::Mp3, kind, Vec::new())
            }
            Mp4a::NotAac { object_type: 0xa9, sample_rate, channels } => {
                let kind = TrackKind::Audio { sample_rate, channels };
                (Codec::Carried(Carried::Dts), kind, Vec::new())
            }
            Mp4a::NotAac { object_type, .. } => {
                return skipped(skipped_kind, format!("mp4a.{object_type:02x}"));
            }
        },
    };
    if let TrackKind::Video { display, .. } = &mut kind {
        display.rotation = read_tkhd_rotation(data, tkhd_body, tkhd_end)?;
    }

    let track = Track { id: TrackId(track_id), codec, kind, extra_data };
    let trak = (trak_body, trak_end);
    let reader =
        read_samples(data, trak, track, (entry_body, entry_end), movie_timescale, file_length)?;
    Ok(ReadTrak::Supported(Box::new(TrackReader { recast, ..reader })))
}

/// A track with subtitles. `None` if it has something else, or can't be read: a film plays
/// without them.
fn read_text(
    moov: &bytes::Bytes,
    trak: (usize, usize),
    id: u32,
    movie_timescale: Option<u64>,
    file_length: u64,
) -> Option<TrackReader> {
    let data: &[u8] = moov;
    let (_, mdia, mdia_end) = find_box(data, trak.0, trak.1, b"mdia")?;
    let (stbl, stbl_end) = find_stbl(data, mdia, mdia_end).ok()?;
    let stsd = find_stsd(data, stbl, stbl_end).ok()?;
    let subtitles = texts::track(data, id, stsd, about::read_track(moov, trak))?;
    let track = Track {
        id: TrackId(id),
        codec: Codec::Pcm(crate::audio::format::SampleFormat::U8),
        kind: TrackKind::Audio { sample_rate: 0, channels: 0 },
        extra_data: Vec::new(),
    };
    let reader = read_samples(data, trak, track, stsd, movie_timescale, file_length).ok()?;
    Some(TrackReader { subtitles: Some(Box::new(subtitles)), ..reader })
}

/// The samples that `moov` lists for `track`, whose sample entry is at `entry`.
fn read_samples(
    data: &[u8],
    (trak_body, trak_end): (usize, usize),
    track: Track,
    entry: (usize, usize),
    movie_timescale: Option<u64>,
    file_length: u64,
) -> Result<TrackReader, Error> {
    let (_, mdia_body, mdia_end) = find_box(data, trak_body, trak_end, b"mdia")
        .ok_or_else(|| Error::Demux("trak missing mdia".into()))?;
    let (stbl_body, stbl_end) = find_stbl(data, mdia_body, mdia_end)?;
    let timescale = read_timescale(data, mdia_body, mdia_end)?;
    let edits = read_edit_list(data, trak_body, trak_end, movie_timescale, timescale)?;
    let delay_ns = i128::try_from(edits.delay.as_nanos())
        .map_err(|_| Error::Demux("timestamp overflow".into()))?;
    let (samples, decode) = match raw_sample_count(data, (stbl_body, stbl_end), &track)? {
        Some((count, width)) => {
            let chunks = read_chunks(data, stbl_body, stbl_end)?;
            let runs = read_stts_runs(data, stbl_body, stbl_end)?;
            pcm::packets(count, width, &chunks, &runs)?
        }
        None => read_tables(data, (stbl_body, stbl_end), file_length)?,
    };

    let mut reader = TrackReader {
        track,
        entry,
        timescale,
        delay_ns,
        media_time: edits.media_time,
        parts: edits.parts,
        edit_end: edits.end,
        samples_in_moov: samples.len(),
        samples,
        total_size: 0,
        next_decode: decode,
        missing: 0,
        subtitles: None,
        recast: Recast::default(),
    };
    reader.leave_out_what_is_missing(file_length);
    // Samples may share bytes, but a copy or a decode handles each one
    // separately, so without this a small file whose samples all point at
    // the same bytes could ask for any amount of work and output.
    reader.total_size = reader.samples.iter().map(|sample| u64::from(sample.size)).sum();
    if reader.total_size > file_length {
        return Err(Error::Demux("stsz sizes add up to more than the file".into()));
    }
    Ok(reader)
}

/// The ticks in a second of a track.
fn read_timescale(data: &[u8], mdia_body: usize, mdia_end: usize) -> Result<u64, Error> {
    let (_, mdhd_body, _) = find_box(data, mdia_body, mdia_end, b"mdhd")
        .ok_or_else(|| Error::Demux("mdia missing mdhd".into()))?;
    match u32_after_times(data, mdhd_body)? {
        0 => Err(Error::Demux("mdhd timescale is zero".into())),
        timescale => Ok(timescale.into()),
    }
}

/// Where the tables count single samples of sound, how many there are and how many
/// bytes one takes, over all channels. Then the size that they give is often not true:
/// QuickTime files have 1 there.
fn raw_sample_count(
    data: &[u8],
    (stbl_body, stbl_end): (usize, usize),
    track: &Track,
) -> Result<Option<(usize, usize)>, Error> {
    let (Some(bytes), TrackKind::Audio { channels, .. }) = (track.codec.sample_bytes(), &track.kind)
    else {
        return Ok(None);
    };
    let width = bytes * usize::from(*channels);
    let (_, body, _) = find_box(data, stbl_body, stbl_end, b"stsz")
        .ok_or_else(|| Error::Demux("stbl missing stsz".into()))?;
    let (size, count) = (u32_at(data, body + 4)? as usize, u32_at(data, body + 8)? as usize);
    // In others each is a packet.
    Ok((1..=width).contains(&size).then_some((count, width)))
}

/// Every sample that the tables list, and the time behind the last one.
fn read_tables(
    data: &[u8],
    (stbl_body, stbl_end): (usize, usize),
    file_length: u64,
) -> Result<(Vec<Sample>, u64), Error> {
    let sizes = read_stsz(data, stbl_body, stbl_end, file_length)?;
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

    // Decode time is the sum of earlier `stts` deltas.
    let mut decode = 0u64;
    let mut samples = Vec::with_capacity(sizes.len());
    for (i, &delta) in deltas.iter().enumerate() {
        samples.push(Sample {
            offset: offsets[i],
            size: sizes[i],
            decode,
            composition: composition_offsets[i],
            keyframe: sync[i],
        });
        decode = decode
            .checked_add(delta)
            .ok_or_else(|| Error::Demux("stts decode time overflows".into()))?;
    }
    Ok((samples, decode))
}

/// Whether a sample entry's track is encrypted: its name says so, or it
/// holds a `sinf` box, which says how it is protected.
fn is_encrypted(
    data: &[u8],
    kind: SkippedKind,
    fourcc: &[u8; 4],
    body: usize,
    end: usize,
) -> bool {
    if matches!(fourcc, b"encv" | b"enca") {
        return true;
    }
    // The fixed fields before the first child box. A QuickTime sound entry
    // has more of them in versions 1 and 2.
    let fixed = match kind {
        SkippedKind::Video => 78,
        _ => match body.checked_add(8).map(|pos| u16_at(data, pos)) {
            Some(Ok(1)) => 44,
            Some(Ok(2)) => 64,
            _ => 28,
        },
    };
    body.checked_add(fixed)
        .is_some_and(|children| find_box(data, children, end, b"sinf").is_some())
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

/// The fixed fields of a video sample entry: `(width, height, children)`,
/// where `children` is the start of the boxes inside it.
fn video_entry(
    data: &[u8],
    entry_body: usize,
    name: &str,
) -> Result<(u32, u32, usize), Error> {
    let field = |offset: usize| {
        entry_body
            .checked_add(offset)
            .ok_or_else(|| Error::Demux(format!("{name} box offset overflows")))
    };
    let width = u16_at(data, field(24)?)? as u32;
    let height = u16_at(data, field(26)?)? as u32;
    Ok((width, height, field(78)?))
}

/// The body of the first `want` box in a sample entry, if there is one.
fn entry_child<'a>(
    data: &'a [u8],
    children: usize,
    entry_end: usize,
    want: &[u8; 4],
) -> Option<&'a [u8]> {
    let (_, body, end) = find_box(data, children, entry_end, want)?;
    data.get(body..end)
}

/// How to show the pictures of a video sample entry.
///
/// `colr` overrides the colour that the stream's own setup data gives, field
/// by field, and `pasp` overrides its pixel shape. The turn is held by
/// `tkhd`, which the caller reads.
fn video_display(
    data: &[u8],
    children: usize,
    entry_end: usize,
    stream_colour: Colour,
    stream_aspect: Option<PixelAspect>,
) -> Display {
    let colour = all_boxes(data, children, entry_end, b"colr")
        .into_iter()
        .find_map(|(_, body, end)| parse_colr(data.get(body..end)?))
        .unwrap_or_default()
        .or(stream_colour);
    let pixel_aspect = all_boxes(data, children, entry_end, b"pasp")
        .into_iter()
        .find_map(|(_, body, end)| parse_pasp(data.get(body..end)?))
        .or(stream_aspect)
        .unwrap_or_default();
    Display {
        rotation: Rotation::None,
        colour,
        pixel_aspect,
    }
}

/// Parse an `hvc1` or `hev1` sample entry.
///
/// `None` when the entry has no `hvcC` box, so the caller can skip the
/// track and say why. The record becomes `extra_data`; `colr` and `pasp`
/// override the SPS inside it exactly as for `avc1`.
fn parse_hvc1(
    data: &[u8],
    entry_body: usize,
    entry_end: usize,
) -> Result<Option<(TrackKind, Vec<u8>)>, Error> {
    let (width, height, children) = video_entry(data, entry_body, "hvc1")?;
    let Some(record) = entry_child(data, children, entry_end, b"hvcC") else {
        return Ok(None);
    };
    let display = video_display(
        data,
        children,
        entry_end,
        hvcc_colour(record),
        hvcc_pixel_aspect(record),
    );
    let kind = TrackKind::Video {
        width,
        height,
        display,
    };
    Ok(Some((kind, record.to_vec())))
}

fn parse_avc1(
    data: &[u8],
    avc1_body: usize,
    avc1_end: usize,
) -> Result<(TrackKind, Vec<u8>), Error> {
    let (width, height, children) = video_entry(data, avc1_body, "avc1")?;
    let record = entry_child(data, children, avc1_end, b"avcC")
        .ok_or_else(|| Error::Demux("avc1 sample entry has no avcC box".into()))?;
    let display = video_display(
        data,
        children,
        avc1_end,
        avcc_colour(record),
        avcc_pixel_aspect(record),
    );
    let kind = TrackKind::Video {
        width,
        height,
        display,
    };
    Ok((kind, record.to_vec()))
}

/// A codec, and what its track is like, with its setup data.
type Described = (Codec, TrackKind, Vec<u8>);

/// Parse a sample entry of Motion JPEG or PNG: `jpeg`, `mjpa` and `png ` of
/// QuickTime, or `mp4v`, which holds either or MPEG-1, 2 or 4 video. Of any other `mp4v` this
/// is the object type.
fn parse_mjpeg(
    data: &[u8],
    fourcc: &[u8; 4],
    entry_body: usize,
    entry_end: usize,
) -> Result<std::result::Result<Described, u8>, Error> {
    let mut codec = if fourcc == b"png " { Codec::Png } else { Codec::Mjpeg };
    let mut extra_data = Vec::new();
    let (width, height, children) = video_entry(data, entry_body, "mjpeg")?;
    if fourcc == b"mp4v" {
        let (_, body, end) = find_box(data, children, entry_end, b"esds")
            .ok_or_else(|| Error::Demux("mp4v sample entry has no esds box".into()))?;
        match parse_esds(data, body, end)? {
            Esds::NotAac(object_type, setup) => {
                codec = match object_type {
                    0x20 => Codec::Mpeg4,
                    0x60..=0x65 => Codec::Mpeg2Video,
                    0x6a => Codec::Mpeg1Video,
                    0x6c => Codec::Mjpeg,
                    0x6d => Codec::Png,
                    _ => return Ok(Err(object_type)),
                };
                extra_data = setup;
            }
            Esds::Aac { .. } => return Ok(Err(0x40)),
        }
    }
    let stated = mpeg4::Info::read(&extra_data).filter(|_| codec == Codec::Mpeg4);
    let (colour, pixel_aspect) = stated.map_or_else(Default::default, |info| (info.colour, info.pixel_aspect));
    let display = video_display(data, children, entry_end, colour, pixel_aspect);
    Ok(Ok((codec, TrackKind::Video { width, height, display }, extra_data)))
}

/// Parse the sample entry of ProRes or FFV1. The setup data of a codec that has no
/// box of its own is in `glbl`, and there may be none.
fn parse_studio(data: &[u8], entry_body: usize, entry_end: usize) -> Result<(TrackKind, Vec<u8>), Error> {
    let (width, height, children) = video_entry(data, entry_body, "ProRes or FFV1")?;
    let display = video_display(data, children, entry_end, Colour::default(), None);
    let setup = entry_child(data, children, entry_end, b"glbl").unwrap_or(&[]);
    Ok((TrackKind::Video { width, height, display }, setup.to_vec()))
}

/// Parse an `alac` sample entry. `None` without the box of the same name,
/// whose content, but for version and flags, is what a decoder needs.
fn parse_alac(
    data: &[u8],
    entry_body: usize,
    entry_end: usize,
) -> Result<Option<(TrackKind, Vec<u8>)>, Error> {
    // Version 1 and 2 of QuickTime's entry have more fields.
    let children = entry_body + match u16_at(data, entry_body + 8)? {
        0 => 28,
        1 => 44,
        _ => 64,
    };
    let find = |start, end, name| find_box(data, start, end, name);
    let inside = find(children, entry_end, b"wave").map(|(_, start, end)| (start, end));
    let (start, end) = inside.unwrap_or((children, entry_end));
    let Some((_, start, end)) = find(start, end, b"alac") else {
        return Ok(None);
    };
    let Some(setup) = data.get(start + 4..end).filter(|setup| setup.len() >= 24) else {
        return Ok(None);
    };
    let sample_rate = u32::from_be_bytes([setup[20], setup[21], setup[22], setup[23]]);
    Ok(Some((TrackKind::Audio { sample_rate, channels: setup[9] }, setup.to_vec())))
}

/// Parse an `av01` sample entry. `None` when it has no `av1C` box, whose
/// record becomes `extra_data`.
fn parse_av01(
    data: &[u8],
    entry_body: usize,
    entry_end: usize,
) -> Result<Option<(TrackKind, Vec<u8>)>, Error> {
    let (width, height, children) = video_entry(data, entry_body, "av01")?;
    let Some(record) = entry_child(data, children, entry_end, b"av1C") else {
        return Ok(None);
    };
    if !av1::is_record(record) {
        return Err(Error::Demux("av1C box holds no AV1 setup record".into()));
    }
    let display = video_display(data, children, entry_end, Colour::default(), None);
    let kind = TrackKind::Video {
        width,
        height,
        display,
    };
    Ok(Some((kind, record.to_vec())))
}

/// Parse a `vp09` sample entry. `None` when it has no `vpcC` box we can read.
///
/// What `vpcC` says becomes `extra_data` in the form Matroska keeps it, and
/// its colour fills in what `colr` leaves open.
fn parse_vp09(
    data: &[u8],
    entry_body: usize,
    entry_end: usize,
) -> Result<Option<(TrackKind, Vec<u8>)>, Error> {
    let (width, height, children) = video_entry(data, entry_body, "vp09")?;
    let Some((features, colour)) =
        entry_child(data, children, entry_end, b"vpcC").and_then(vp9::read_vpcc)
    else {
        return Ok(None);
    };
    let display = video_display(data, children, entry_end, colour, None);
    let kind = TrackKind::Video {
        width,
        height,
        display,
    };
    Ok(Some((kind, features)))
}

/// What the fixed fields of a sound sample entry say.
fn parse_plain_audio(data: &[u8], body: usize) -> Result<TrackKind, Error> {
    let field = |offset: usize| {
        let position = body.checked_add(offset);
        u16_at(data, position.ok_or_else(|| Error::Demux("box offset overflows".into()))?)
    };
    Ok(TrackKind::Audio {
        channels: u8::try_from(field(16)?).unwrap_or(0),
        // The upper half of a 16.16 fixed-point number.
        sample_rate: field(24)?.into(),
    })
}

/// Parse an `Opus` sample entry. `None` when it has no `dOps` box, which
/// becomes an `OpusHead` in `extra_data`.
fn parse_opus(
    data: &[u8],
    entry_body: usize,
    entry_end: usize,
) -> Result<Option<(TrackKind, Vec<u8>)>, Error> {
    let children = entry_body
        .checked_add(28)
        .ok_or_else(|| Error::Demux("Opus box offset overflows".into()))?;
    let Some(dops) = entry_child(data, children, entry_end, b"dOps") else {
        return Ok(None);
    };
    let config = opus::OpusConfig::from_dops(dops)?;
    let kind = TrackKind::Audio {
        sample_rate: opus::RATE,
        channels: config.channels,
    };
    Ok(Some((kind, config.to_head())))
}

/// Parse a `fLaC` sample entry. `None` when it has no `dfLa` box, whose
/// metadata blocks become `extra_data`, behind the marker they have in a file.
fn parse_flac(
    data: &[u8],
    entry_body: usize,
    entry_end: usize,
) -> Result<Option<(TrackKind, Vec<u8>)>, Error> {
    let children = entry_body
        .checked_add(28)
        .ok_or_else(|| Error::Demux("fLaC box offset overflows".into()))?;
    let Some(blocks) = entry_child(data, children, entry_end, b"dfLa") else {
        return Ok(None);
    };
    let blocks = match blocks.split_at_checked(4) {
        // Version and flags.
        Some(([0, 0, 0, 0], blocks)) => blocks,
        _ => return Err(Error::Demux("dfLa box is not of version 0".into())),
    };
    let extra_data = [metadata::MARKER, blocks].concat();
    let info = metadata::read(&extra_data)
        .map_err(|error| Error::Demux(format!("invalid dfLa box: {error}")))?
        .stream_info;
    if info.sample_rate == 0 {
        return Err(Error::Demux("dfLa box gives a sample rate of 0".into()));
    }
    let kind = TrackKind::Audio {
        sample_rate: info.sample_rate,
        channels: info.channels,
    };
    Ok(Some((kind, extra_data)))
}

/// Pixel shape from one `pasp` box body. A body shorter than 8 bytes, or a
/// 0 in either spacing, states nothing.
fn parse_pasp(body: &[u8]) -> Option<PixelAspect> {
    let horizontal = u32::from_be_bytes(body.get(..4)?.try_into().ok()?);
    let vertical = u32::from_be_bytes(body.get(4..8)?.try_into().ok()?);
    PixelAspect::new(u64::from(horizontal), u64::from(vertical))
}

/// Colour from one `colr` box body, or `None` when it is of another type, such
/// as an ICC profile, or too short.
fn parse_colr(body: &[u8]) -> Option<Colour> {
    let code = |pos: usize| -> Option<u8> {
        let value = u16::from_be_bytes(body.get(pos..pos + 2)?.try_into().ok()?);
        Some(Colour::code(u64::from(value)))
    };
    let full_range = match body.get(..4)? {
        b"nclx" => Some(body.get(10)? & 0x80 != 0),
        // QuickTime's older layout ends before the range.
        b"nclc" => None,
        _ => return None,
    };
    Some(Colour {
        primaries: code(4)?,
        transfer: code(6)?,
        matrix: code(8)?,
        full_range,
    })
}

/// The turn a `tkhd` box's matrix asks for.
fn read_tkhd_rotation(data: &[u8], body: usize, end: usize) -> Result<Rotation, Error> {
    const ONE: i32 = 0x0001_0000;
    const NEGATIVE_ONE: i32 = -ONE;
    let tkhd = data
        .get(body..end)
        .ok_or_else(|| Error::Demux("truncated tkhd box".into()))?;
    // Version 1 has 8-byte times and duration.
    let start = if tkhd.first() == Some(&1) { 52 } else { 40 };
    let matrix = tkhd
        .get(start..start + 36)
        .ok_or_else(|| Error::Demux("tkhd is too short to hold a matrix".into()))?;
    let (a, b) = (i32_at(matrix, 0)?, i32_at(matrix, 4)?);
    let (c, d) = (i32_at(matrix, 12)?, i32_at(matrix, 16)?);
    Ok(match (a, b, c, d) {
        // Some writers leave the matrix empty.
        (ONE, 0, 0, ONE) | (0, 0, 0, 0) => Rotation::None,
        (0, ONE, NEGATIVE_ONE, 0) => Rotation::Clockwise90,
        (NEGATIVE_ONE, 0, 0, NEGATIVE_ONE) => Rotation::Half,
        (0, NEGATIVE_ONE, ONE, 0) => Rotation::Clockwise270,
        _ => Rotation::Unsupported,
    })
}

enum Mp4a {
    Aac {
        config: AudioSpecificConfig,
        channels: u8,
        extra_data: Vec<u8>,
    },
    /// Another format, named by its `esds` object type.
    NotAac {
        object_type: u8,
        /// What the sample entry says about it.
        sample_rate: u32,
        channels: u8,
    },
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
        Esds::NotAac(object_type, _) => Ok(Mp4a::NotAac {
            object_type,
            // The upper half of a 16.16 fixed-point number.
            sample_rate: u32::from(u16_at(data, body + 24)?),
            channels: entry_channels,
        }),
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
    /// The object type, and what the decoder needs, if there is anything.
    NotAac(u8, Vec<u8>),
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
        let setup = (tag5_pos < tag4_end)
            .then(|| read_descriptor(data, tag5_pos, tag4_end, "esds").ok())
            .flatten()
            .filter(|(tag, ..)| *tag == 0x05)
            .and_then(|(_, start, end)| data.get(start..end));
        return Ok(Esds::NotAac(object_type, setup.unwrap_or(&[]).to_vec()));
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

/// What a track's edit list says.
struct Edits {
    /// How long nothing plays at first.
    delay: std::time::Duration,
    /// The point in the track that plays first, in track ticks.
    media_time: i64,
    /// The point where it stops, and how far off that may be.
    end: Option<(i64, i64)>,
    /// All parts, if there are several that don't play like one.
    parts: Vec<edits::Part>,
}

/// Read a track's edit list.
///
/// A first entry with `media_time == -1` is a delay; its duration is in the
/// movie timescale, not the track timescale. The next entry's `media_time`
/// is the point in the track that plays first, in track ticks.
///
/// Later segments that start in the media where the one before them ends play
/// like one with it. The last segment's duration says where the track stops,
/// and 0, which a fragmented file writes, means "at the end".
fn read_edit_list(
    data: &[u8],
    trak_body: usize,
    trak_end: usize,
    movie_timescale: Option<u64>,
    timescale: u64,
) -> Result<Edits, Error> {
    const NONE: Edits = Edits {
        delay: std::time::Duration::ZERO,
        media_time: 0,
        end: None,
        parts: Vec::new(),
    };
    let Some((_, edts_body, edts_end)) = find_box(data, trak_body, trak_end, b"edts") else {
        return Ok(NONE);
    };
    let Some((_, body, end)) = find_box(data, edts_body, edts_end, b"elst") else {
        return Ok(NONE);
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
    let mut entries = Vec::new();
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
    // One that stands still shows a single picture. Other speeds are not played, by
    // hardly any program, and neither is a film that stands still as a whole.
    let has_several = entries.iter().filter(|entry| entry.1 >= 0).count() > 1;
    let is_still = |entry: &(u64, i64, i16, i16)| has_several && entry.1 >= 0 && (entry.2, entry.3) == (0, 0);
    let has_delay = entries.first().is_some_and(|entry| entry.1 == -1);
    let segments = &entries[usize::from(has_delay)..];
    let one_segment = segments.windows(2).all(|pair| {
        let (duration, media_time, ..) = pair[0];
        segment_continues(duration, media_time, pair[1].1, movie_timescale, timescale)
    });
    if !one_segment || entries.iter().any(is_still) {
        let film = movie_timescale
            .filter(|&scale| scale != 0)
            .ok_or_else(|| Error::Demux("an edit list with several parts needs an mvhd timescale".into()))?;
        let entries: Vec<_> = entries.iter().map(|entry| (entry.0, entry.1, !is_still(entry))).collect();
        let parts = edits::parts(&entries, film, timescale)?;
        let Some(first) = parts.first() else { return Ok(NONE) };
        let delay = std::time::Duration::from_nanos(u64::try_from(first.start).unwrap_or(u64::MAX));
        return Ok(Edits { delay, media_time: first.from, end: None, parts });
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
    let end = segments
        .last()
        .zip(movie_timescale)
        .and_then(|(&(duration, media_time, ..), movie_timescale)| {
            edit_end(duration, media_time, movie_timescale, timescale)
        });
    Ok(Edits {
        delay,
        media_time,
        end,
        parts: Vec::new(),
    })
}

/// Where an edit that plays `duration` movie ticks from `media_time` stops,
/// in track ticks, and how far off that may be: a movie tick, when it is the
/// longer of the two.
fn edit_end(
    duration: u64,
    media_time: i64,
    movie_timescale: u64,
    timescale: u64,
) -> Option<(i64, i64)> {
    if duration == 0 || media_time < 0 || movie_timescale == 0 {
        return None;
    }
    let scaled = u128::from(duration) * u128::from(timescale);
    let ticks = scaled.div_ceil(u128::from(movie_timescale));
    let end = i64::try_from(ticks).ok()?.checked_add(media_time)?;
    let slack = if movie_timescale < timescale {
        timescale.div_ceil(movie_timescale)
    } else {
        0
    };
    Some((end, i64::try_from(slack).ok()?))
}

/// Whether an edit that plays `duration` movie ticks from `media_time` ends
/// where the next one starts, at `next`.
///
/// The duration is rounded to the movie's ticks and the media times to the
/// track's, so they may differ by one of the longer of the two.
fn segment_continues(
    duration: u64,
    media_time: i64,
    next: i64,
    movie_timescale: Option<u64>,
    timescale: u64,
) -> bool {
    let Some(movie_timescale) = movie_timescale.filter(|&scale| scale != 0) else {
        return false;
    };
    if duration == 0 || media_time < 0 || next < 0 {
        return false;
    }
    let played = i128::from(next - media_time) * i128::from(movie_timescale);
    let stated = i128::from(duration) * i128::from(timescale);
    (played - stated).abs() <= i128::from(movie_timescale.max(timescale))
}

/// Per-sample decode-time deltas (in track ticks), expanded from `stts` runs.
fn read_stts(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
    sample_count: usize,
) -> Result<Vec<u64>, Error> {
    let mut out = Vec::new();
    for (count, delta) in read_stts_runs(data, stbl_body, stbl_end)? {
        let count = count as usize;
        let new_len = out
            .len()
            .checked_add(count)
            .ok_or_else(|| Error::Demux("stts sample count overflows".into()))?;
        if new_len > sample_count {
            return Err(Error::Demux(format!(
                "stts covers {new_len} samples, stsz declares {sample_count}"
            )));
        }
        out.extend(std::iter::repeat_n(u64::from(delta), count));
    }
    Ok(out)
}

/// How many samples last how long, as it is written.
fn read_stts_runs(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
) -> Result<Vec<(u32, u32)>, Error> {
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
        out.push((u32_at(data, off)?, u32_at(data, off + 4)?));
    }
    Ok(out)
}

fn read_stsz(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
    file_length: u64,
) -> Result<Vec<u32>, Error> {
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
        if sample_count as u64 > file_length {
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
    let mut offsets = Vec::with_capacity(sample_count);
    let mut sample = 0usize;
    for (mut pos, samples_per_chunk) in read_chunks(data, stbl_body, stbl_end)? {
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
    if sample != sample_count {
        return Err(Error::Demux(format!(
            "stsc covers {sample} samples, stsz declares {sample_count}"
        )));
    }
    Ok(offsets)
}

/// Where each chunk starts in the file, and how many samples are in it.
fn read_chunks(
    data: &[u8],
    stbl_body: usize,
    stbl_end: usize,
) -> Result<Vec<(usize, usize)>, Error> {
    let stco = find_box(data, stbl_body, stbl_end, b"stco");
    let co64 = find_box(data, stbl_body, stbl_end, b"co64");
    let (wide, table_body, table_end) = match (stco, co64) {
        (Some(_), Some(_)) => {
            return Err(Error::Demux("stbl has both stco and co64".into()));
        }
        (Some((_, body, end)), None) => (false, body, end),
        (None, Some((_, body, end))) => (true, body, end),
        (None, None) => {
            return Err(Error::Demux("stbl missing stco or co64".into()));
        }
    };
    let table_start = table_body
        .checked_add(8)
        .ok_or_else(|| Error::Demux("chunk offset table offset overflows".into()))?;
    if table_start > table_end {
        return Err(Error::Demux("truncated chunk offset table".into()));
    }
    let chunk_count = u32_at(data, table_body + 4)? as usize;
    let entry_size = if wide { 8 } else { 4 };
    if chunk_count > (table_end - table_start) / entry_size {
        return Err(Error::Demux(
            "chunk offset table entry_count overruns its box".into(),
        ));
    }
    let mut chunk_offsets = Vec::with_capacity(chunk_count);
    for i in 0..chunk_count {
        let off = table_start + i * entry_size;
        let offset = if wide {
            let offset = u64_at(data, off)?;
            usize::try_from(offset)
                .map_err(|_| Error::Demux("chunk offset does not fit usize".into()))?
        } else {
            u32_at(data, off)? as usize
        };
        chunk_offsets.push(offset);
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

    let mut chunks = Vec::with_capacity(chunk_count);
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
            let offset = *chunk_offsets
                .get(chunk - 1)
                .ok_or_else(|| Error::Demux(format!("stsc references chunk {chunk} past stco")))?;
            chunks.push((offset, samples_per_chunk));
        }
    }
    Ok(chunks)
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

/// One box at `pos` inside `[pos, end)`: `(fourcc, body_start, box_end)`.
///
/// A 32-bit size of 1 means the real size follows the four letters as a
/// 64-bit number; a size of 0 means the box runs to `end`, the end of the
/// box that holds it.
fn read_box(data: &[u8], pos: usize, end: usize) -> Result<([u8; 4], usize, usize), Error> {
    let head = data.get(pos..end).unwrap_or_default();
    let (fourcc, body, box_end) = box_header(head, pos as u64, end as u64)?;
    // Neither is past `end`.
    Ok((fourcc, body as usize, box_end as usize))
}

/// The same from the first [`BOX_HEADER`] bytes at `pos`, or fewer at `end`,
/// for a box that may not be in memory.
fn box_header(head: &[u8], pos: u64, end: u64) -> Result<([u8; 4], u64, u64), Error> {
    if head.len() < 8 {
        return Err(Error::Demux(format!("truncated box header at offset {pos}")));
    }
    let declared = u32_at(head, 0)?;
    let fourcc: [u8; 4] = head[4..8].try_into().unwrap();
    let (header, size) = match declared {
        0 => (8, None),
        1 => {
            if head.len() < BOX_HEADER {
                return Err(Error::Demux(format!(
                    "truncated 64-bit box header at offset {pos}"
                )));
            }
            (16, Some(u64_at(head, 8)?))
        }
        _ => (8, Some(u64::from(declared))),
    };
    if let Some(size) = size.filter(|&size| size < header) {
        return Err(Error::Demux(format!("box {fourcc:?} has impossible size {size}")));
    }
    let box_end = match size {
        Some(size) => pos
            .checked_add(size)
            .ok_or_else(|| Error::Demux(format!("box {fourcc:?} size overflows")))?,
        None => end,
    };
    if box_end > end {
        return Err(Error::Demux(format!("box {fourcc:?} overruns the buffer")));
    }
    Ok((fourcc, pos + header, box_end))
}

/// Where the first `moov` is in the file, its header included. `None` if there
/// is none before the first thing that isn't a box.
fn find_moov(source: &Source) -> Result<Option<std::ops::Range<u64>>, Error> {
    let mut headers = Headers::new(source);
    let mut pos = 0;
    while pos < source.len() {
        let head = headers.at(pos, BOX_HEADER)?;
        let Ok((fourcc, _, end)) = box_header(head, pos, source.len()) else {
            break;
        };
        if &fourcc == b"moov" {
            return Ok(Some(pos..end));
        }
        pos = end;
    }
    Ok(None)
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
        let Ok((fourcc, body, box_end)) = read_box(data, pos, end) else {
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

    const FIXTURE: &[u8] = include_bytes!("../../../tests/fixtures/tapo-1080p-cabac-8x8.h264");
    const AUDIO_FIXTURE: &[u8] = include_bytes!("../../../tests/fixtures/x264-aac-352x288.mp4");
    const SAR_FIXTURE: &[u8] =
        include_bytes!("../../../tests/fixtures/x264-aac-352x288-sar16x11.mp4");
    const CO64_FIXTURE: &[u8] = include_bytes!("../../../tests/fixtures/x264-aac-352x288-co64.mp4");
    const BFRAME_FIXTURE: &[u8] = include_bytes!("../../../tests/fixtures/x264-352x288-bframes.mp4");

    fn find_bytes(data: &[u8], needle: &[u8]) -> usize {
        data.windows(needle.len())
            .position(|w| w == needle)
            .expect("needle present")
    }

    fn video_pixel_aspect(bytes: &[u8]) -> PixelAspect {
        let demux = Mp4Demuxer::new(bytes).unwrap();
        match &demux.tracks()[0].kind {
            TrackKind::Video { display, .. } => display.pixel_aspect,
            TrackKind::Audio { .. } => panic!("expected video"),
        }
    }

    fn assert_same_packets(a: &[u8], b: &[u8]) {
        let mut left = Mp4Demuxer::new(a).unwrap();
        let mut right = Mp4Demuxer::new(b).unwrap();
        assert_eq!(left.tracks().len(), right.tracks().len());
        let mut count = 0;
        loop {
            match (
                left.read_packet().unwrap(),
                right.read_packet().unwrap(),
            ) {
                (Some(one), Some(two)) => {
                    assert_eq!(one.track, two.track, "packet {count} track");
                    assert_eq!(one.pts, two.pts, "packet {count} pts");
                    assert_eq!(one.keyframe, two.keyframe, "packet {count} keyframe");
                    assert_eq!(one.data, two.data, "packet {count} bytes");
                    count += 1;
                }
                (None, None) => break,
                _ => panic!("packet counts differ at {count}"),
            }
        }
        assert!(count > 0);
    }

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
                height: 1080,
                ..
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
            tkhd.extend_from_slice(&[0; 24]); // reserved, duration, layer, volume
            let mut matrix = [0u8; 36];
            matrix[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
            matrix[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
            matrix[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
            tkhd.extend_from_slice(&matrix);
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
    fn plays_an_edit_list_with_several_segments() {
        let second = |count: u64| std::time::Duration::from_secs(count);
        let times = |entries| all_pts(&synthetic_mp4(&[1000, 1000], None, Some((0, entries)))).unwrap();
        // The first picture twice, nothing for two seconds, and the second one.
        let entries = [(1000, 0, 1, 0), (1000, 0, 1, 0), (2000, -1, 1, 0), (1000, 1000, 1, 0)];
        assert_eq!(times(&entries), [second(0), second(1), second(4)]);
        // One picture for three seconds.
        assert_eq!(times(&[(3000, 0, 0, 0), (1000, 1000, 1, 0)]), [second(0), second(3)]);
        // Hardly any program plays at half the speed.
        assert_eq!(times(&[(2000, 0, 0, 0x4000)]), [second(0), second(1)]);
    }

    #[test]
    fn tkhd_matrix_maps_every_row_in_both_versions() {
        const ONE: i32 = 0x0001_0000;
        let cases: [((i32, i32, i32, i32), Rotation); 7] = [
            ((ONE, 0, 0, ONE), Rotation::None),
            ((0, ONE, -ONE, 0), Rotation::Clockwise90),
            ((-ONE, 0, 0, -ONE), Rotation::Half),
            ((0, -ONE, ONE, 0), Rotation::Clockwise270),
            ((0, 0, 0, 0), Rotation::None),
            ((ONE, 0, 0, 0), Rotation::Unsupported),
            ((0, 0, ONE, 0), Rotation::Unsupported),
        ];
        for version in [0u8, 1u8] {
            let offset = if version == 0 { 40 } else { 52 };
            for ((a, b, c, d), expected) in cases {
                let mut body = vec![0u8; offset + 36];
                body[0] = version;
                let entries: [i32; 9] = [a, b, 0, c, d, 0, 0, 0, 0];
                for (i, value) in entries.into_iter().enumerate() {
                    body[offset + i * 4..offset + i * 4 + 4]
                        .copy_from_slice(&value.to_be_bytes());
                }
                assert_eq!(
                    read_tkhd_rotation(&body, 0, body.len()).unwrap(),
                    expected,
                    "version {version} matrix ({a},{b},{c},{d})"
                );
            }
        }
        // One byte short of a whole matrix, with more of the file behind it.
        assert!(read_tkhd_rotation(&[0u8; 100], 0, 75).is_err());
        assert!(read_tkhd_rotation(&[0u8; 100], 0, 76).is_ok());
    }

    fn colr_body_nclx(p: u16, t: u16, m: u16, full: bool) -> Vec<u8> {
        let mut body = b"nclx".to_vec();
        body.extend_from_slice(&p.to_be_bytes());
        body.extend_from_slice(&t.to_be_bytes());
        body.extend_from_slice(&m.to_be_bytes());
        body.push(if full { 0x80 } else { 0 });
        body
    }

    fn colr_body_nclc(p: u16, t: u16, m: u16) -> Vec<u8> {
        let mut body = b"nclc".to_vec();
        body.extend_from_slice(&p.to_be_bytes());
        body.extend_from_slice(&t.to_be_bytes());
        body.extend_from_slice(&m.to_be_bytes());
        body
    }

    #[test]
    fn colr_boxes_read_nclx_and_nclc() {
        let body = colr_body_nclx(1, 2, 300, true);
        assert_eq!(
            parse_colr(&body),
            Some(Colour {
                primaries: 1,
                transfer: 2,
                matrix: 2,
                full_range: Some(true),
            })
        );
        let body = colr_body_nclx(6, 6, 6, false);
        assert_eq!(
            parse_colr(&body),
            Some(Colour {
                primaries: 6,
                transfer: 6,
                matrix: 6,
                full_range: Some(false),
            })
        );
        let body = colr_body_nclc(1, 18, 9);
        assert_eq!(
            parse_colr(&body),
            Some(Colour {
                primaries: 1,
                transfer: 18,
                matrix: 9,
                full_range: None,
            })
        );
        assert_eq!(parse_colr(b"profwhatever"), None);
        for cut in 0..11 {
            assert_eq!(parse_colr(&colr_body_nclx(1, 1, 1, true)[..cut]), None);
        }
    }

    fn avcc_fixture_with_sps(sps_stream: &[u8]) -> Vec<u8> {
        let mut annexb = sps_stream.to_vec();
        annexb.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE]);
        avcc::parameter_set_record(&annexb).unwrap()
    }

    fn avc1_entry(avcc_record: &[u8], colour_boxes: &[Vec<u8>]) -> Vec<u8> {
        let mut entry = vec![0u8; 78];
        entry[24..26].copy_from_slice(&16u16.to_be_bytes());
        entry[26..28].copy_from_slice(&8u16.to_be_bytes());
        entry.extend_from_slice(&mk_box(b"avcC", avcc_record));
        for colr in colour_boxes {
            entry.extend_from_slice(colr);
        }
        entry
    }

    #[test]
    fn container_colr_wins_over_the_sps_and_skips_prof() {
        let sps = crate::codec::h264::annexb::test_sps::sps_stream(Some((false, Some((1, 1, 1)))));
        let avcc_record = avcc_fixture_with_sps(&sps);
        let prof = mk_box(b"colr", b"profwhatever");
        let nclx = mk_box(b"colr", &colr_body_nclx(6, 6, 6, true));
        let entry = avc1_entry(&avcc_record, &[prof, nclx]);
        let (kind, _) = parse_avc1(&entry, 0, entry.len()).unwrap();
        let TrackKind::Video { display, .. } = kind else {
            panic!("expected video");
        };
        assert_eq!(
            display.colour,
            Colour {
                primaries: 6,
                transfer: 6,
                matrix: 6,
                full_range: Some(true),
            }
        );

        // `nclc` does not say the range, so that comes from the SPS.
        let nclc = mk_box(b"colr", &colr_body_nclc(6, 6, 6));
        let entry = avc1_entry(&avcc_record, &[nclc]);
        let (kind, _) = parse_avc1(&entry, 0, entry.len()).unwrap();
        let TrackKind::Video { display, .. } = kind else {
            panic!("expected video");
        };
        assert_eq!(
            display.colour,
            Colour {
                primaries: 6,
                transfer: 6,
                matrix: 6,
                full_range: Some(false),
            }
        );

        // Without a colr the SPS supplies the labels.
        let entry = avc1_entry(&avcc_record, &[]);
        let (kind, _) = parse_avc1(&entry, 0, entry.len()).unwrap();
        let TrackKind::Video { display, .. } = kind else {
            panic!("expected video");
        };
        assert_eq!(
            display.colour,
            Colour {
                primaries: 1,
                transfer: 1,
                matrix: 1,
                full_range: Some(false),
            }
        );
    }

    fn fixture_track_with_display(display: Display) -> Track {
        let demux = AnnexBDemuxer::new(FIXTURE, 22).unwrap();
        let mut track = demux.tracks()[0].clone();
        if let TrackKind::Video {
            display: track_display,
            ..
        } = &mut track.kind
        {
            *track_display = display;
        }
        track.extra_data = avcc::parameter_set_record(&track.extra_data).unwrap();
        track
    }

    #[test]
    fn mp4_mkv_mp4_keeps_each_turn_and_full_colour() {
        let colour = Colour {
            primaries: 1,
            transfer: 18,
            matrix: 9,
            full_range: Some(true),
        };
        for rotation in [
            Rotation::Clockwise90,
            Rotation::Half,
            Rotation::Clockwise270,
        ] {
            let display = Display {
                rotation,
                colour,
                pixel_aspect: PixelAspect::SQUARE,
            };
            let mut demux = AnnexBDemuxer::new(FIXTURE, 22).unwrap();
            let buf = SharedBuf(std::rc::Rc::new(std::cell::RefCell::new(Vec::new())));
            let mut mp4 = Mp4Muxer::new(
                buf.clone(),
                vec![fixture_track_with_display(display)],
            )
            .unwrap();
            while let Some(pkt) = demux.read_packet().unwrap() {
                mp4.write_packet(&Packet {
                    data: bytes::Bytes::from(avcc::access_unit_to_avcc(&pkt.data)),
                    ..pkt
                })
                .unwrap();
            }
            mp4.finalize().unwrap();
            let first_mp4 = buf.0.borrow().clone();
            assert!(first_mp4.windows(4).any(|w| w == b"colr"));

            let mut mp4_demux = Mp4Demuxer::new(&first_mp4).unwrap();
            assert_eq!(mp4_demux.tracks()[0].kind_display(), display);

            let mut mkv_bytes = Vec::new();
            let mut mkv = crate::mux::MkvMuxer::new(
                &mut mkv_bytes,
                mp4_demux.tracks().to_vec(),
            )
            .unwrap();
            while let Some(pkt) = mp4_demux.read_packet().unwrap() {
                mkv.write_packet(&pkt).unwrap();
            }
            mkv.finalize().unwrap();
            assert!(
                mkv_bytes
                    .windows(4)
                    .any(|w| w == [0x42, 0x87, 0x81, 0x04]),
                "DocTypeVersion 4"
            );

            let mut mkv_demux = crate::demux::MkvDemuxer::new(&mkv_bytes).unwrap();
            assert_eq!(mkv_demux.tracks()[0].kind_display(), display);

            let second_buf = SharedBuf(std::rc::Rc::new(std::cell::RefCell::new(Vec::new())));
            let mut second_mp4 = Mp4Muxer::new(
                second_buf.clone(),
                mkv_demux.tracks().to_vec(),
            )
            .unwrap();
            while let Some(pkt) = mkv_demux.read_packet().unwrap() {
                second_mp4.write_packet(&pkt).unwrap();
            }
            second_mp4.finalize().unwrap();
            let bytes = second_buf.0.borrow().clone();
            let back = Mp4Demuxer::new(&bytes).unwrap();
            assert_eq!(back.tracks()[0].kind_display(), display);
        }
    }

    trait KindDisplay {
        fn kind_display(&self) -> Display;
    }

    impl KindDisplay for Track {
        fn kind_display(&self) -> Display {
            match self.kind {
                TrackKind::Video { display, .. } => display,
                TrackKind::Audio { .. } => panic!("expected video"),
            }
        }
    }

    #[test]
    fn a_file_with_no_colour_or_turn_writes_no_colr() {
        let mut demux = AnnexBDemuxer::new(FIXTURE, 22).unwrap();
        let buf = SharedBuf(std::rc::Rc::new(std::cell::RefCell::new(Vec::new())));
        let mut mp4 = Mp4Muxer::new(buf.clone(), vec![fixture_track_with_display(Display::default())])
            .unwrap();
        while let Some(pkt) = demux.read_packet().unwrap() {
            mp4.write_packet(&Packet {
                data: bytes::Bytes::from(avcc::access_unit_to_avcc(&pkt.data)),
                ..pkt
            })
            .unwrap();
        }
        mp4.finalize().unwrap();
        let bytes = buf.0.borrow().clone();
        assert!(!bytes.windows(4).any(|w| w == b"colr"));
    }

    #[test]
    fn container_pasp_wins_over_the_sps_and_a_zero_or_short_pasp_states_nothing() {
        let mut bytes = SAR_FIXTURE.to_vec();
        let pasp = find_bytes(&bytes, b"pasp");
        bytes[pasp + 4..pasp + 8].copy_from_slice(&12u32.to_be_bytes());
        assert_eq!(
            video_pixel_aspect(&bytes),
            PixelAspect::new(12, 11).unwrap()
        );

        // Renaming the pasp box leaves the SPS's 16:11.
        let mut bytes = SAR_FIXTURE.to_vec();
        let pasp = find_bytes(&bytes, b"pasp");
        bytes[pasp..pasp + 4].copy_from_slice(b"free");
        assert_eq!(
            video_pixel_aspect(&bytes),
            PixelAspect::new(16, 11).unwrap()
        );

        // A 0 in either spacing states nothing, so the SPS's 16:11 stays.
        let mut bytes = SAR_FIXTURE.to_vec();
        let pasp = find_bytes(&bytes, b"pasp");
        bytes[pasp + 4..pasp + 8].copy_from_slice(&0u32.to_be_bytes());
        assert_eq!(
            video_pixel_aspect(&bytes),
            PixelAspect::new(16, 11).unwrap()
        );

        assert_eq!(
            parse_pasp(&[0, 0, 0, 16, 0, 0, 0, 11]),
            PixelAspect::new(16, 11)
        );
        assert_eq!(parse_pasp(&[0; 7]), None);
        assert_eq!(parse_pasp(&[0; 8]), None);
    }

    #[test]
    fn co64_fixture_gives_the_same_packets_as_the_original() {
        assert_same_packets(AUDIO_FIXTURE, CO64_FIXTURE);
    }

    #[test]
    fn a_size_zero_box_runs_to_the_end_of_its_parent() {
        // A direct read to the end of the range.
        let mut boxed = vec![0u8; 16];
        boxed[4..8].copy_from_slice(b"free");
        let (_, body, end) = read_box(&boxed, 0, boxed.len()).unwrap();
        assert_eq!((body, end), (8, boxed.len()));

        // Inside a parent that ends before the file does, it stops at the
        // parent's end, not the file's.
        let (_, body, end) = read_box(&boxed, 0, 12).unwrap();
        assert_eq!((body, end), (8, 12));

        // `moov` is last in the audio fixture; a size of 0 means to EOF.
        let mut bytes = AUDIO_FIXTURE.to_vec();
        let moov = find_bytes(&bytes, b"moov");
        bytes[moov - 4..moov].copy_from_slice(&0u32.to_be_bytes());
        assert_same_packets(AUDIO_FIXTURE, &bytes);

        // `mdat` is last in the B-frame fixture; a size of 0 means to EOF.
        let mut bytes = BFRAME_FIXTURE.to_vec();
        let mdat = find_bytes(&bytes, b"mdat");
        bytes[mdat - 4..mdat].copy_from_slice(&0u32.to_be_bytes());
        assert_same_packets(BFRAME_FIXTURE, &bytes);
    }

    #[test]
    fn a_64_bit_box_size_below_16_is_an_error() {
        let mut data = vec![0u8; 16];
        data[0..4].copy_from_slice(&1u32.to_be_bytes());
        data[4..8].copy_from_slice(b"mdat");
        data[8..16].copy_from_slice(&15u64.to_be_bytes());
        assert!(read_box(&data, 0, data.len()).is_err());

        data[8..16].copy_from_slice(&16u64.to_be_bytes());
        assert_eq!(read_box(&data, 0, data.len()).unwrap().2, 16);
    }

    #[test]
    fn chunk_tables_need_exactly_one_of_stco_and_co64() {
        let mut stbl = Vec::new();
        assert!(read_sample_offsets(&stbl, 0, stbl.len(), &[]).is_err());

        stbl.extend(mk_box(b"stco", &full_box(&0u32.to_be_bytes())));
        stbl.extend(mk_box(b"stsc", &full_box(&0u32.to_be_bytes())));
        assert!(read_sample_offsets(&stbl, 0, stbl.len(), &[])
            .unwrap()
            .is_empty());

        stbl.extend(mk_box(b"co64", &full_box(&0u32.to_be_bytes())));
        let error = read_sample_offsets(&stbl, 0, stbl.len(), &[])
            .expect_err("both tables must be rejected");
        assert!(error.to_string().contains("both"), "{error}");
    }

    #[test]
    fn from_bytes_slices_packet_data_out_of_the_input() {
        let source = bytes::Bytes::from(AUDIO_FIXTURE.to_vec());
        let start = source.as_ptr() as usize;
        let end = start + source.len();
        let mut demux = Mp4Demuxer::from_bytes(source.clone()).unwrap();
        let pkt = demux.read_packet().unwrap().unwrap();
        let data_start = pkt.data.as_ptr() as usize;
        assert!(data_start >= start);
        assert!(data_start + pkt.data.len() <= end);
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

    /// The numbers of the first and last sample that are heard, and how many
    /// the packets hold.
    fn heard(data: &[u8], track: u32) -> (i64, Option<i64>, u64) {
        use crate::audio::PacketCounter;
        let mut demuxer = Mp4Demuxer::new(data).unwrap();
        let id = TrackId(track);
        let track = demuxer.tracks().iter().find(|t| t.id == id).unwrap().clone();
        let mut counter: Option<PacketCounter> = None;
        while let Some(packet) = demuxer.read_packet().unwrap() {
            if packet.track == id {
                match &mut counter {
                    Some(counter) => counter.add(&track, &packet),
                    None => counter = Some(PacketCounter::new(&track, &packet)),
                }
            }
        }
        let counter = counter.unwrap();
        let clock = counter.clock();
        let audible = demuxer.audible(id);
        (clock.sample_at(audible.from), audible.to.map(|to| clock.sample_at(to)), clock.count())
    }

    #[test]
    fn the_edit_list_says_what_is_heard() {
        // One second at 44.1 kHz behind 1024 samples of delay, in 45 packets.
        assert_eq!(heard(AUDIO_FIXTURE, 2), (1024, Some(1024 + 44_100), 46_080));
        // Pictures have no such thing.
        let demuxer = Mp4Demuxer::new(AUDIO_FIXTURE).unwrap();
        assert_eq!(demuxer.audible(TrackId(1)), Audible::ALL);

        // Without the edit list, everything is.
        let mut plain = AUDIO_FIXTURE.to_vec();
        let mut from = 0;
        while let Some(at) = plain[from..].windows(4).position(|w| w == b"elst") {
            plain[from + at..from + at + 4].copy_from_slice(b"free");
            from += at + 4;
        }
        assert_eq!(Mp4Demuxer::new(&plain).unwrap().audible(TrackId(2)), Audible::ALL);
    }

    #[test]
    fn mp3_and_flac_tracks_are_read() {
        const MP3: &[u8] = include_bytes!("../../../tests/fixtures/mp4-mp3-44k.mp4");
        const BARE_MP3: &[u8] = include_bytes!("../../../tests/fixtures/mp3-stereo-44k.mp3");
        const FLAC: &[u8] = include_bytes!("../../../tests/fixtures/mp4-flac-32k.mp4");
        let read = |demuxer: &mut dyn Demuxer| -> (Track, Vec<Packet>) {
            let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
            (demuxer.tracks()[0].clone(), packets)
        };

        let (track, packets) = read(&mut Mp4Demuxer::new(MP3).unwrap());
        assert_eq!(track.codec, Codec::Mp3);
        assert!(matches!(track.kind, TrackKind::Audio { sample_rate: 44_100, channels: 2 }));
        let (_, frames) = read(&mut crate::demux::MpegAudioDemuxer::new(BARE_MP3).unwrap());
        assert_eq!(packets.len(), 28);
        assert!(packets.iter().zip(&frames).all(|(a, b)| a.data == b.data));
        assert_eq!(heard(MP3, 1), (1105, None, 32_256));

        let (track, packets) = read(&mut Mp4Demuxer::new(FLAC).unwrap());
        assert_eq!(track.codec, Codec::Flac);
        assert!(matches!(track.kind, TrackKind::Audio { sample_rate: 32_000, channels: 2 }));
        let info = crate::codec::flac::metadata::read(&track.extra_data).unwrap().stream_info;
        assert_eq!((info.sample_rate, info.bits_per_sample), (32_000, 16));
        assert_eq!(packets.len(), 7);
        assert_eq!(heard(FLAC, 1).2, 16_000);
    }
}
