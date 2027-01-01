//! Matroska (`.mkv`) and WebM demux.
//!
//! Reads `SimpleBlock`s (any number of tracks) and `BlockGroup`/`Block`
//! elements, laced or not. A `Segment` and its `Cluster`s may have no size,
//! as in what browsers and our own muxers write. ffmpeg writes a packet into
//! a `BlockGroup` when it has something to add to it, such as a
//! `BlockDuration`, so ignoring those loses real packets. Tracks whose CodecID
//! is not known here are reported through [`Demuxer::skipped`]. Opening a file
//! looks at the header of every block in it, since the first time and the end
//! of the sound depend on all of them, but keeps only where each one is. A
//! packet's bytes are read when it is its turn.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::time::Duration;

use crate::audio::format::SampleFormat;
use crate::audio::{frames_to_time, hear_aac, PacketCounter};
use crate::codec::mpeg4::stream::{self as mpeg4, Slots, Timed};
use crate::media::time::WEBM_TIMESTAMP_SCALE_NS;
use crate::media::{
    Carried, Codec, Colour, Display, Metadata, Packet, PixelAspect, Rotation, Track, TrackId,
    TrackKind,
};
use crate::mux::ebml::id;
use crate::mux::mp4::opus::{self, OpusConfig};
use crate::subtitle::SubtitleTrack;
use crate::Error;

use super::avi::{is_mpeg4, name_of_video};
use super::source::{Headers, Listed};
use super::wav;
use super::{
    avcc_colour, avcc_pixel_aspect, hvcc_colour, hvcc_pixel_aspect, no_usable_track, Audible,
    Demuxer, PacketInfo, SkippedKind, SkippedTrack, Source,
};

mod about;
mod clusters;
mod live;
mod packing;
mod subtitles;

use about::Places;
use clusters::{next_element, read_cluster, spread_laces, Damage, RawPacket};
use live::{Live, Timing};
use packing::{Packed, Packing};
use subtitles::Subtitles;

/// The packets that are looked at for the headers of MPEG-4 Part 2.
const MPEG4_LOOK_AT: usize = 50;

/// How long a picture lasts if nothing says so.
const USUAL_FRAME: Duration = Duration::from_millis(40);

/// How the frames of a track are packed.
const CONTENT_ENCODINGS: u32 = 0x6D80;

pub struct MkvDemuxer {
    source: Source,
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    audible: HashMap<TrackId, Audible>,
    packets: std::vec::IntoIter<Listed>,
    packings: HashMap<TrackId, Packing>,
    /// The MPEG-4 tracks with packets as in an AVI file.
    slots: HashMap<TrackId, Slots>,
    /// Packets that are ready, from such tracks.
    ready: VecDeque<Packet>,
    subtitles: Subtitles,
    damage: Option<String>,
    timing: Timing,
    /// Reads the packets of a pipe, in place of `packets`.
    live: Option<Live>,
    about: Places,
    /// How much later the packets are than the file says.
    shift: Duration,
    /// The latest time of a packet.
    end: Option<Duration>,
}

/// What a `TrackEntry` describes.
enum Entry {
    Usable(Track, Extras),
    Subtitles(subtitles::Entry),
    Skipped(SkippedTrack),
}

/// What else a file says about a track.
#[derive(Default)]
struct Extras {
    /// `CodecDelay`, in nanoseconds.
    delay: u64,
    /// `DefaultDuration`: how long a frame lasts, in nanoseconds.
    frame: Option<u64>,
    packing: Option<Packing>,
    /// Packets come as in an AVI file: with the time of their place in it, and
    /// perhaps with several pictures.
    has_slots: bool,
}

impl MkvDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(bytes::Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(data: bytes::Bytes) -> Result<Self, Error> {
        Self::from_source(data.into())
    }

    /// Read from `source`, each packet's bytes when it is its turn. What has
    /// come so far of a [`Pipe`](super::Pipe) has to have all tracks.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        if let Some(start) = source.start_of_pipe() {
            let mut demuxer = Self::from_source(start)?;
            let tracks = demuxer.tracks.iter().map(|track| track.id).collect();
            demuxer.live = Some(Live::new(demuxer.timing.clone(), tracks, &source));
            demuxer.damage = None;
            // Their cues are all wanted at the start, and here they are still to come.
            demuxer.skipped.extend(std::mem::take(&mut demuxer.subtitles).into_skipped());
            demuxer.source = source;
            return Ok(demuxer);
        }
        let mut file = Headers::new(&source);
        let (header_id, header_size, header_body_start) = file_element(&mut file, 0)?;
        if header_id != id::EBML {
            return Err(Error::Demux("not an EBML file".into()));
        }
        // DocType isn't load-bearing: both webm and matroska parse the same.
        let header_size =
            header_size.ok_or_else(|| Error::Demux("EBML header has unknown size".into()))?;
        let after_header = header_body_start
            .checked_add(header_size)
            .ok_or_else(|| Error::Demux("EBML header size overflows".into()))?;

        let (seg_id, seg_size, seg_body_start) = file_element(&mut file, after_header)?;
        if seg_id != id::SEGMENT {
            return Err(Error::Demux("expected a Segment element".into()));
        }
        let mut damage = Damage::default();
        // Unknown when the file was written in one go, or not to its end.
        let stated_end = seg_size.map(|size| seg_body_start.saturating_add(size));
        let seg_end = stated_end.unwrap_or(source.len()).min(source.len());

        let mut entries = Vec::new();
        let mut scale = WEBM_TIMESTAMP_SCALE_NS;
        let mut raw_packets = Vec::new();
        let mut about = Places::default();

        let mut timing = Timing::default();

        let mut pos = seg_body_start;
        while pos < seg_end {
            let (eid, size, start) = match file_element(&mut file, pos) {
                Ok(element) => element,
                Err(Error::Io(error)) => return Err(error.into()),
                Err(error) => {
                    // Nothing after the tracks is needed for them.
                    let next = next_element(&source, pos + 1, seg_end, entries.is_empty());
                    damage.lost(next.unwrap_or(seg_end) - pos, error);
                    pos = next.unwrap_or(seg_end);
                    continue;
                }
            };
            if eid == id::CLUSTER {
                timing.clusters.get_or_insert(pos..stated_end.unwrap_or(u64::MAX));
                let body = (start, size.map(|size| start.saturating_add(size)));
                let packets = &mut raw_packets;
                pos = read_cluster(&mut file, &source, body, seg_end, scale, packets, &mut damage)?;
                continue;
            }
            let body = child_body(size, start, u64::MAX, "Segment")?;
            if body.end > seg_end {
                if matches!(eid, id::INFO | id::TRACKS) || entries.is_empty() {
                    return Err(Error::Demux("Segment child overruns parent".into()));
                }
                damage.ends_early();
                break;
            }
            pos = body.end;
            about.note(eid, &body);
            match eid {
                id::INFO => scale = read_timestamp_scale(&source.read(body)?)?,
                id::TRACKS => entries = read_tracks(&source.read(body)?)?,
                // Cues, Attachments, Tags, Chapters, SeekHead: not needed to
                // recover packets, so skipped rather than rejected.
                _ => {}
            }
        }
        if stated_end.is_some_and(|end| end > source.len()) {
            damage.ends_early();
        }

        if entries.is_empty() {
            return Err(damage.error.unwrap_or_else(|| {
                Error::Demux("no Tracks element found".into())
            }));
        }
        let mut tracks = Vec::new();
        let mut subtitles = Subtitles::default();
        let mut skipped = Vec::new();
        // In ticks for the packets, and exact for the samples.
        let mut rounded_delays: HashMap<u32, i64> = HashMap::new();
        let mut delays: HashMap<u32, u64> = HashMap::new();
        let mut frames: HashMap<u32, u64> = HashMap::new();
        let mut packings = HashMap::new();
        let mut with_slots = Vec::new();
        for entry in entries {
            match entry {
                Entry::Usable(track, extras) => {
                    rounded_delays.insert(track.id.0, round_delay(extras.delay, scale)?);
                    delays.insert(track.id.0, extras.delay);
                    frames.extend(extras.frame.map(|frame| (track.id.0, frame)));
                    packings.extend(extras.packing.map(|packing| (track.id, packing)));
                    with_slots.extend(extras.has_slots.then_some(track.id));
                    tracks.push(track);
                }
                Entry::Subtitles(entry) => subtitles.add(entry),
                Entry::Skipped(track) => skipped.push(track),
            }
        }
        if tracks.is_empty() && subtitles.tracks().is_empty() {
            return Err(no_usable_track(&skipped));
        }
        let is_packet = |raw: &RawPacket| tracks.iter().any(|track| track.id.0 == raw.track);
        subtitles.take_blocks(raw_packets.iter().filter(|raw| !is_packet(raw)));
        raw_packets.retain(is_packet);
        if raw_packets.is_empty() && subtitles.is_empty() {
            if let Some(error) = damage.error {
                return Err(error);
            }
        }
        spread_laces(&mut raw_packets, &frames)?;
        timing.frames = frames;
        timing.learn_frames(&raw_packets);
        // File order is decode order: packets travel as stored, and their
        // `pts` values may go up and down. Each track's delay is taken off
        // its packets now, once every Tracks element (wherever it sits) has
        // been read, and time below zero moves every track up together.
        for raw in &mut raw_packets {
            let delay = rounded_delays.get(&raw.track).copied().unwrap_or(0);
            raw.time = raw
                .time
                .checked_sub(delay)
                .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
        }
        let smallest = raw_packets.iter().map(|packet| packet.time).min().unwrap_or(0);
        let shift = if smallest < 0 {
            smallest
                .checked_neg()
                .ok_or_else(|| Error::Demux("timestamp overflow".into()))?
        } else {
            0
        };
        let mut packets = Vec::with_capacity(raw_packets.len());
        // Padding only counts at the end, so the last block has the last say.
        let mut discards = HashMap::new();
        for raw in raw_packets {
            discards.insert(raw.track, raw.discard);
            let time = raw
                .time
                .checked_add(shift)
                .and_then(|time| u64::try_from(time).ok())
                .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
            packets.push(Listed {
                track: TrackId(raw.track),
                pts: Duration::from_nanos(time),
                keyframe: raw.keyframe,
                bytes: raw.bytes,
            });
        }

        for track in tracks.iter_mut().filter(|track| track.codec == Codec::Mpeg4) {
            find_mpeg4_headers(&source, track, &packets, packings.get(&track.id))?;
        }
        for track in tracks.iter_mut().filter(|track| track.codec == Codec::Aac) {
            if let Some(first) = packets.iter().find(|packet| packet.track == track.id) {
                let data = first.clone().read(&source)?.data;
                let packing = packings.get(&track.id);
                hear_aac(track, &packing.map_or(Ok(data.clone()), |packing| packing.unpack(&data))?);
            }
        }
        let slots_of = |track: &Track| (track.id, Slots::new(&track.extra_data));
        let slots = tracks.iter().filter(|track| with_slots.contains(&track.id)).map(slots_of);

        Ok(MkvDemuxer {
            slots: slots.collect(),
            ready: VecDeque::new(),
            audible: find_audible(&source, &tracks, &delays, &discards, &packets, &packings)?,
            source,
            tracks,
            subtitles,
            skipped,
            about,
            shift: Duration::from_nanos(shift.unsigned_abs()),
            end: packets.iter().map(|packet| packet.pts).max(),
            packets: packets.into_iter(),
            packings,
            damage: damage.describe(),
            timing: Timing { scale, delays: rounded_delays, shift, ..timing },
            live: None,
        })
    }
}

/// What each sound track's `CodecDelay` and its last `DiscardPadding` leave
/// to be heard.
fn find_audible(
    source: &Source,
    tracks: &[Track],
    delays: &HashMap<u32, u64>,
    discards: &HashMap<u32, i64>,
    packets: &[Listed],
    packings: &HashMap<TrackId, Packing>,
) -> Result<HashMap<TrackId, Audible>, Error> {
    let mut audible = HashMap::new();
    let read = |listed: &Listed| {
        let mut packet = listed.clone().read(source)?;
        if let Some(packing) = packings.get(&packet.track) {
            packet.data = packing.unpack(&packet.data)?;
        }
        Ok::<_, Error>(packet)
    };
    for track in tracks.iter().filter(|track| !track.codec.is_video()) {
        let mut own = packets.iter().filter(|packet| packet.track == track.id);
        let Some(first) = own.next() else {
            continue;
        };
        let mut delay = Duration::from_nanos(delays.get(&track.id.0).copied().unwrap_or(0));
        // Files from before Matroska had `CodecDelay` say it in the
        // Opus header only.
        if let (Codec::Opus, true) = (track.codec, delay.is_zero()) {
            let head = OpusConfig::from_head(&track.extra_data);
            let pre_skip = head.map_or(0, |head| u64::from(head.pre_skip));
            delay = frames_to_time(pre_skip, opus::RATE);
        }
        let from = if delay.is_zero() {
            Duration::ZERO
        } else {
            first.pts.saturating_add(delay)
        };
        let discard = discards.get(&track.id.0).copied().unwrap_or(0);
        let to = match u64::try_from(discard) {
            Ok(discard) if discard > 0 => {
                // Where the sound ends is only known once every packet has
                // been counted.
                let mut counter = PacketCounter::new(track, &read(first)?);
                for packet in own {
                    counter.add(track, &read(packet)?);
                }
                let end = counter.clock().time(counter.clock().count());
                Some(end.saturating_sub(Duration::from_nanos(discard)))
            }
            _ => None,
        };
        audible.insert(track.id, Audible { from, to });
    }
    Ok(audible)
}

/// Some files leave out the setup data of MPEG-4 Part 2, and those with an AVI
/// header have it in the first packet.
fn find_mpeg4_headers(
    source: &Source,
    track: &mut Track,
    packets: &[Listed],
    packing: Option<&Packing>,
) -> Result<(), Error> {
    if mpeg4::headers(&track.extra_data).is_none() {
        for listed in packets.iter().filter(|packet| packet.track == track.id).take(MPEG4_LOOK_AT) {
            let mut data = listed.clone().read(source)?.data;
            if let Some(packing) = packing {
                data = packing.unpack(&data)?;
            }
            if let Some(headers) = mpeg4::headers(&data) {
                track.extra_data = headers.to_vec();
                break;
            }
        }
    }
    let info = mpeg4::Info::read(&track.extra_data);
    if let (Some(info), TrackKind::Video { display, .. }) = (info, &mut track.kind) {
        display.colour = display.colour.or(info.colour);
        // The file has the last word, if it says anything.
        if let (true, Some(aspect)) = (display.pixel_aspect.is_square(), info.pixel_aspect) {
            display.pixel_aspect = aspect;
        }
    }
    Ok(())
}

fn timed(picture: Timed, track: TrackId) -> Packet {
    Packet { track, pts: picture.pts, keyframe: picture.is_key, data: picture.data }
}

impl MkvDemuxer {
    fn finish_slots(&mut self) {
        for (&track, slots) in &mut self.slots {
            let step = self.timing.frames.get(&track.0).map_or(USUAL_FRAME, |&frame| Duration::from_nanos(frame));
            let mut pictures = Vec::new();
            slots.finish(step, &mut pictures);
            self.ready.extend(pictures.into_iter().map(|picture| timed(picture, track)));
        }
    }
}

impl Demuxer for MkvDemuxer {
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
            let next = match &mut self.live {
                Some(live) => {
                    let next = live.next(&self.source)?;
                    self.damage = live.damage.describe();
                    next
                }
                None => self.packets.next(),
            };
            let Some(listed) = next else {
                self.finish_slots();
                return Ok(self.ready.pop_front());
            };
            let packing = self.packings.get(&listed.track);
            let mut slots = self.slots.get_mut(&listed.track);
            let mut is_read = false;
            let mut packet = listed.read_if(&self.source, &mut |info| {
                is_read = slots.is_some() || wants(info);
                is_read
            })?;
            if let (Some(packing), true) = (packing, is_read) {
                packet.data = packing.unpack(&packet.data)?;
            }
            let Some(slots) = &mut slots else {
                return Ok(Some(packet));
            };
            let mut pictures = Vec::new();
            slots.push(packet.pts, packet.data, &mut pictures);
            self.ready.extend(pictures.into_iter().map(|picture| timed(picture, packet.track)));
        }
    }

    fn upcoming(&self, count: usize) -> Option<Vec<PacketInfo>> {
        let is_known = self.live.is_none();
        is_known.then(|| self.packets.as_slice().iter().take(count).map(Listed::info).collect())
    }

    fn damage(&self) -> Option<&str> {
        self.damage.as_deref()
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn subtitle_tracks(&self) -> &[SubtitleTrack] {
        self.subtitles.tracks()
    }

    fn read_subtitles(&mut self, id: u32) -> Result<SubtitleTrack, Error> {
        self.subtitles.read(id, &self.source, self.timing.shift)
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        let tracks = self.tracks.iter().map(|track| track.id.0);
        let numbers = tracks.chain(self.skipped.iter().map(|track| track.id));
        let end = self.end.map(|end| end.saturating_sub(self.shift));
        Ok(self.about.read(&self.source, numbers, end)?.later(self.shift))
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
            return Some(read_uint(body))
                .filter(|&scale| scale > 0)
                .ok_or_else(|| Error::Demux("a TimestampScale of 0".into()));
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
    let mut extras = Extras::default();
    let mut packed = Ok(Packed::default());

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
            id::CODEC_DELAY => extras.delay = read_uint(body),
            id::DEFAULT_DURATION => extras.frame = Some(read_uint(body)).filter(|&frame| frame > 0),
            CONTENT_ENCODINGS => packed = Packed::read(body)?,
            id::VIDEO => video = Some(read_video(body)?),
            id::AUDIO => audio = Some(read_audio(body)?),
            _ => {}
        }
        pos = next;
    }

    let number = number.ok_or_else(|| Error::Demux("TrackEntry missing TrackNumber".into()))?;
    let codec_id = codec_id.ok_or_else(|| Error::Demux("TrackEntry missing CodecID".into()))?;
    let bit_depth = audio.as_ref().and_then(|audio| audio.bit_depth);
    let kind = match (&video, &audio) {
        (Some(_), _) => SkippedKind::Video,
        (None, Some(_)) => SkippedKind::Audio,
        (None, None) => SkippedKind::Other,
    };
    let skip = |format| Ok(Entry::Skipped(SkippedTrack { id: number, kind, format }));
    let packed = match packed {
        Ok(packed) => packed,
        Err(reason) => return skip(format!("{codec_id} ({reason})")),
    };
    let format = subtitles::format(&codec_id).filter(|_| kind == SkippedKind::Other);
    // Windows' way to say it, for all that has no name here.
    let wave = (codec_id == "A_MS/ACM")
        .then(|| wav::parse_format(&extra_data, extra_data.len() as u32).map_err(|_| ()))
        .transpose();
    // Its way for pictures, a BITMAPINFOHEADER with the codec's data behind it.
    let fourcc: Option<[u8; 4]> = (codec_id == "V_MS/VFW/FOURCC")
        .then(|| extra_data.get(16..20)?.try_into().ok())
        .flatten();
    let codec = match &wave {
        _ if fourcc.is_some_and(|name| is_mpeg4(&name.to_ascii_uppercase())) => Some(Codec::Mpeg4),
        _ if fourcc == Some(*b"FFV1") => Some(Codec::FFV1),
        _ if fourcc.is_some() => {
            return skip(name_of_video(&fourcc.unwrap_or_default()));
        }
        Ok(Some((wave, _))) => Some(wave.codec()),
        Ok(None) => codec_from_matroska_id(&codec_id, bit_depth),
        Err(()) => {
            let tag = extra_data.first_chunk().map_or(0, |&tag| u16::from_le_bytes(tag));
            return skip(wav::format_name(tag));
        }
    };
    if codec.is_none() && format.is_none() {
        return skip(codec_id);
    }
    if let Some(packing) = &packed.private {
        extra_data = packing.unpack(&extra_data)?.to_vec();
    }
    let codec = match (codec, format) {
        (_, Some(format)) => {
            let info = about::read_info_of(entry);
            let (header, packing) = (extra_data, packed.frames);
            let entry = subtitles::Entry { number, codec_id, format, header, info, packing };
            return Ok(Entry::Subtitles(entry));
        }
        (Some(codec), None) => codec,
        (None, None) => return skip(codec_id),
    };
    extras.packing = packed.frames;
    if codec == Codec::ProRes {
        extras.packing = Some(Packing::ProRes(extras.packing.map(Box::new)));
    }
    if fourcc.is_some() {
        extras.has_slots = codec == Codec::Mpeg4;
        extra_data = extra_data.split_off(extra_data.len().min(40));
    }
    if let ("A_PCM/INT/BIG", None, Some(bytes)) = (&codec_id[..], &extras.packing, codec.sample_bytes()) {
        extras.packing = Some(Packing::HighestFirst(bytes));
    }
    if let Ok(Some((wave, _))) = wave {
        extra_data = wave.channel_mask.map_or(Vec::new(), |mask| mask.to_le_bytes().to_vec());
    }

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
    Ok(Entry::Usable(track, extras))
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
    // What RFC 9559 has for a file that doesn't say it.
    let mut sample_rate = 8000;
    let mut channels = 1;
    let mut bit_depth = None;
    let mut pos = 0;
    while pos < body.len() {
        let (eid, child, next) = read_child(body, pos, body.len(), "Audio")?;
        match eid {
            id::SAMPLING_FREQUENCY => sample_rate = read_float(child)? as u32,
            id::CHANNELS => channels = read_uint(child) as u8,
            id::BIT_DEPTH => bit_depth = Some(read_uint(child)),
            _ => {}
        }
        pos = next;
    }
    if sample_rate == 0 || channels == 0 {
        return Err(Error::Demux("sound without a sample rate or channels".into()));
    }
    Ok(Audio { sample_rate, channels, bit_depth })
}

/// Codec delay rounded to a whole tick of `scale` nanoseconds, halves up,
/// which is what the times in the file are rounded to.
fn round_delay(delay: u64, scale: u64) -> Result<i64, Error> {
    delay
        .checked_add(scale / 2)
        .and_then(|delay| i64::try_from(delay / scale * scale).ok())
        .ok_or_else(|| Error::Demux("CodecDelay overflows".into()))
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
        "V_PRORES" => Codec::ProRes,
        "V_VP8" => Codec::Vp8,
        "V_MPEG4/ISO/ASP" | "V_MPEG4/ISO/SP" | "V_MPEG4/ISO/AP" => Codec::Mpeg4,
        "V_MPEG1" => Codec::Mpeg1Video,
        "V_MPEG2" => Codec::Mpeg2Video,
        "A_AAC" => Codec::Aac,
        "A_OPUS" => Codec::Opus,
        "A_VORBIS" => Codec::Vorbis,
        "A_FLAC" => Codec::Flac,
        "A_ALAC" => Codec::Alac,
        "A_MPEG/L3" => Codec::Mp3,
        "A_MPEG/L2" | "A_MPEG/L1" => Codec::Mp2,
        // Older files name the version of the format as well.
        "A_AC3" | "A_AC3/BSID9" | "A_AC3/BSID10" => Codec::Ac3,
        "A_EAC3" => Codec::Eac3,
        "A_PCM/INT/LIT" | "A_PCM/INT/BIG" => Codec::Pcm(match bit_depth? {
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
        other => Codec::Carried(Carried::from_matroska_id(other)?),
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
fn read_child<'a>(
    data: &'a [u8],
    pos: usize,
    parent_end: usize,
    parent: &str,
) -> Result<(u32, &'a [u8], usize), Error> {
    let (eid, size, body_start) = read_element(data, pos)?;
    let body = child_body(size, body_start as u64, parent_end as u64, parent)?;
    let body = body.start as usize..body.end as usize;
    let next = body.end;
    Ok((eid, &data[body], next))
}

/// The same for a child that may not be in memory: `(id, body)`.
fn file_child(
    file: &mut Headers,
    pos: u64,
    parent_end: u64,
    parent: &str,
) -> Result<(u32, Range<u64>), Error> {
    let (eid, size, body_start) = file_element(file, pos)?;
    Ok((eid, child_body(size, body_start, parent_end, parent)?))
}

/// Everything that reads children goes through here, so one that claims to
/// run past `parent_end` is an error everywhere.
fn child_body(
    size: Option<u64>,
    start: u64,
    parent_end: u64,
    parent: &str,
) -> Result<Range<u64>, Error> {
    let size = size.ok_or_else(|| Error::Demux(format!("{parent} child has unknown size")))?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| Error::Demux(format!("{parent} child size overflows")))?;
    if end > parent_end {
        return Err(Error::Demux(format!("{parent} child overruns parent")));
    }
    Ok(start..end)
}

/// The bytes that count of a number, see [`read_uint`].
fn last_bytes<'a>(file: &'a mut Headers, body: &Range<u64>) -> Result<&'a [u8], Error> {
    let length = (body.end - body.start).min(8);
    file.at(body.end - length, length as usize)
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
fn read_element(data: &[u8], pos: usize) -> Result<(u32, Option<u64>, usize), Error> {
    let head = data.get(pos..).unwrap_or_default();
    let (id, size, length) = element_header(head, pos as u64)?;
    Ok((id, size, pos + length))
}

/// The same for an element that may not be in memory.
fn file_element(file: &mut Headers, pos: u64) -> Result<(u32, Option<u64>, u64), Error> {
    // Four bytes of ID and eight of size at most.
    let (id, size, length) = element_header(file.at(pos, 12)?, pos)?;
    Ok((id, size, pos + length as u64))
}

/// `(id, size, length of both)` from the first bytes of the element at `pos`.
fn element_header(head: &[u8], pos: u64) -> Result<(u32, Option<u64>, usize), Error> {
    let (id, id_len) = read_vint_id(head, 0)
        .ok_or_else(|| Error::Demux(format!("truncated element ID at offset {pos}")))?;
    let (size, size_len) = read_vint_size(head, id_len)
        .ok_or_else(|| Error::Demux(format!("truncated element size at offset {pos}")))?;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    Ok((id, (!unknown).then_some(size), id_len + size_len))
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
    use crate::mux::matroska::DISCARD_PADDING;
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
                ebml::write_uint(&mut extra, id::BIT_DEPTH, bits);
            }
            MkvDemuxer::new(&sound_mkv(codec_id, &extra, &[], &[]))
                .map(|demuxer| demuxer.tracks()[0].codec)
                .map_err(|error| error.to_string())
        };
        assert_eq!(codec("A_FLAC", Some(16)), Ok(Codec::Flac));
        assert_eq!(codec("A_MPEG/L3", None), Ok(Codec::Mp3));
        assert_eq!(codec("A_MPEG/L2", None), Ok(Codec::Mp2));
        assert_eq!(codec("A_AC3/BSID9", None), Ok(Codec::Ac3));
        assert_eq!(codec("A_EAC3", None), Ok(Codec::Eac3));
        assert_eq!(codec("A_DTS/LOSSLESS", None), Ok(Codec::Carried(Carried::Dts)));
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
            ("A_PCM/INT/BIG", Some(12)),
            ("A_REAL/COOK", None),
        ] {
            let error = codec(codec_id, bits).unwrap_err();
            let expected = format!("no usable track (found {codec_id} audio)");
            assert!(error.contains(&expected), "{error}");
        }
    }

    #[test]
    fn a_track_of_an_unknown_codec_is_skipped_with_its_packets() {
        let mut demuxer = MkvDemuxer::new(&picture_and("B_VOBBTN")).unwrap();
        let skipped = SkippedTrack { id: 2, kind: SkippedKind::Other, format: "B_VOBBTN".into() };
        assert_eq!(demuxer.skipped(), [skipped]);
        assert!(demuxer.subtitle_tracks().is_empty() && demuxer.read_subtitles(2).is_err());
        only_the_picture_comes(demuxer);
    }

    #[test]
    fn subtitles_are_no_packets_and_not_skipped() {
        let mut demuxer = MkvDemuxer::new(&picture_and("S_TEXT/UTF8")).unwrap();
        assert!(demuxer.skipped().is_empty());
        assert!(demuxer.subtitle_tracks()[0].cues.is_empty());
        let track = demuxer.read_subtitles(2).unwrap();
        // It starts 100 ms before the file does.
        assert_eq!((track.cues.len(), track.cues[0].start), (1, Duration::ZERO));
        assert_eq!((track.cues[0].duration, &track.cues[0].data[..]), (None, &b"text"[..]));
        only_the_picture_comes(demuxer);
    }

    fn only_the_picture_comes(mut demuxer: MkvDemuxer) {
        assert_eq!(demuxer.tracks().len(), 1);
        let packet = demuxer.read_packet().unwrap().unwrap();
        assert_eq!(packet.pts, Duration::from_millis(100));
        assert!(demuxer.read_packet().unwrap().is_none());
    }

    /// A picture, and a track of this codec with a block at 0 that would shift it.
    fn picture_and(codec: &str) -> Vec<u8> {
        use crate::mux::ebml;
        let mut entry = Vec::new();
        ebml::write_uint(&mut entry, id::TRACK_NUMBER, 2);
        ebml::write_string(&mut entry, id::CODEC_ID, codec);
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
        let tracks_end = body + size.unwrap() as usize;
        let mut tracks = Vec::new();
        ebml::write_master(&mut tracks, id::TRACKS, &[&plain[body..tracks_end], &second].concat());
        let segment_at = find(&plain, &[0x18, 0x53, 0x80, 0x67]);
        let (.., segment_body) = read_element(&plain, segment_at).unwrap();
        let mut out = plain[..segment_at].to_vec();
        let segment = [&plain[segment_body..tracks_at], &tracks, &plain[tracks_end..]].concat();
        ebml::write_master(&mut out, id::SEGMENT, &segment);
        out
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

    /// A block of `sound_mkv`'s track at `at` ticks, laced as `flags` says.
    fn laced(at: i16, flags: u8, head: &[u8], frames: &[&[u8]]) -> Vec<u8> {
        use crate::mux::ebml;
        let mut out = Vec::new();
        ebml::write_bytes(
            &mut out,
            id::SIMPLE_BLOCK,
            &block_body(at, 0x80 | flags, &[head, &frames.concat()].concat()),
        );
        out
    }

    fn all_packets(file: &[u8]) -> Vec<(u64, Vec<u8>)> {
        let mut demuxer = MkvDemuxer::new(file).unwrap();
        std::iter::from_fn(|| demuxer.read_packet().unwrap())
            .map(|packet| (packet.pts.as_micros() as u64, packet.data.to_vec()))
            .collect()
    }

    #[test]
    fn frames_that_share_a_block_are_packets_of_their_own() {
        use crate::mux::ebml;
        let long = [7u8; 300];
        let frames: [&[u8]; 3] = [&long, &[1; 5], &[2; 9]];
        let mut cluster = Vec::new();
        ebml::write_uint(&mut cluster, id::TIMESTAMP, 0);
        // Sizes of 300 and 5; then as an EBML number and a difference of -295.
        cluster.extend(laced(0, 0x02, &[2, 255, 45, 5], &frames));
        cluster.extend(laced(60, 0x06, &[2, 0x41, 0x2C, 0x5E, 0xD8], &frames));
        cluster.extend(laced(120, 0x04, &[2], &[&[3; 4], &[4; 4], &[5; 4]]));

        let expected: Vec<Vec<u8>> = [&frames[..], &frames, &[&[3; 4], &[4; 4], &[5; 4]]]
            .concat()
            .iter()
            .map(|frame| frame.to_vec())
            .collect();
        let mut duration = Vec::new();
        ebml::write_uint(&mut duration, id::DEFAULT_DURATION, 21_000_000);
        // With the time a frame lasts, and with only the next block to go by.
        for (extra, times) in [
            (&duration[..], [0, 21_000, 42_000, 60_000, 81_000, 102_000, 120_000, 141_000, 162_000]),
            (&[], [0, 20_000, 40_000, 60_000, 80_000, 100_000, 120_000, 140_000, 160_000]),
        ] {
            let packets = all_packets(&sound_mkv("A_AC3", &[], extra, &cluster));
            assert_eq!(packets.iter().map(|packet| packet.0).collect::<Vec<_>>(), times);
            assert!(packets.iter().map(|packet| &packet.1).eq(&expected));
        }

        // Sizes that are more than the block has.
        let mut cluster = Vec::new();
        ebml::write_uint(&mut cluster, id::TIMESTAMP, 0);
        cluster.extend(laced(0, 0x02, &[1, 200], &[&[0; 9]]));
        let error = MkvDemuxer::new(&sound_mkv("A_AC3", &[], &[], &cluster)).err().unwrap();
        assert!(error.to_string().contains("damaged lacing"), "{error}");
    }

    #[test]
    fn a_tick_lasts_as_long_as_the_file_says() {
        use crate::mux::ebml;
        let mut scale = Vec::new();
        ebml::write_uint(&mut scale, id::TIMESTAMP_SCALE, 100_000);
        let mut file = raw_mkv(&scale, &[], &[], &simple_block(25, &[1]));
        // The first one of the two counts here, as `raw_mkv` adds the usual one.
        assert_eq!(all_packets(&file)[0].0, 12_500);
        let at = file.windows(3).position(|bytes| bytes == [0x2A, 0xD7, 0xB1]).unwrap();
        file[at + 4..at + 7].fill(0);
        assert!(MkvDemuxer::new(&file).is_err());
    }

    #[test]
    fn frames_get_back_the_bytes_that_were_left_out() {
        use crate::mux::ebml;
        let encoding = |algorithm: u64, settings: &[u8], kind: u64| {
            let mut compression = Vec::new();
            ebml::write_uint(&mut compression, 0x4254, algorithm);
            ebml::write_bytes(&mut compression, 0x4255, settings);
            let mut one = Vec::new();
            ebml::write_uint(&mut one, 0x5032, 1);
            ebml::write_uint(&mut one, 0x5033, kind);
            ebml::write_master(&mut one, 0x5034, &compression);
            let (mut all, mut out) = (Vec::new(), Vec::new());
            ebml::write_master(&mut all, 0x6240, &one);
            ebml::write_master(&mut out, CONTENT_ENCODINGS, &all);
            out
        };
        let zlib = crate::codec::deflate::zlib_compress(
            &[9; 100],
            crate::codec::deflate::Effort::Fast,
        );
        for (algorithm, settings, stored, expected) in [
            (3, &[0x0B, 0x77][..], &[1, 2, 3][..], &[0x0B, 0x77, 1, 2, 3][..]),
            (0, &[], &zlib, &[9; 100]),
        ] {
            let extra = encoding(algorithm, settings, 0);
            let file = sound_mkv("A_AC3", &[], &extra, &simple_block(0, stored));
            assert_eq!(all_packets(&file)[0].1, expected);
        }
        for (extra, reason) in
            [(encoding(2, &[], 0), "LZO"), (encoding(3, &[], 1), "encrypted")]
        {
            let file = sound_mkv("A_AC3", &[], &extra, &simple_block(0, &[1]));
            let error = MkvDemuxer::new(&file).err().unwrap().to_string();
            assert!(error.contains(reason), "{error}");
        }
    }

    /// Three clusters of two packets each.
    fn three_clusters() -> Vec<u8> {
        let mut muxer = MkvMuxer::new(Vec::new(), vec![h264_track()]).unwrap();
        for n in 0..6u64 {
            muxer
                .write_packet(&Packet {
                    track: TrackId(1),
                    pts: Duration::from_secs(n * 3),
                    keyframe: n % 2 == 0,
                    data: vec![n as u8; 50].into(),
                })
                .unwrap();
        }
        muxer.flush().unwrap();
        muxer.into_writer_for_test()
    }

    fn first_bytes(file: &[u8]) -> (Vec<u8>, String) {
        let demuxer = MkvDemuxer::new(file).unwrap();
        let damage = demuxer.damage().unwrap_or_default().to_string();
        (all_packets(file).iter().map(|packet| packet.1[0]).collect(), damage)
    }

    #[test]
    fn a_damaged_or_shorter_file_is_read_as_far_as_it_makes_sense() {
        let file = three_clusters();
        assert_eq!(first_bytes(&file), (vec![0, 1, 2, 3, 4, 5], String::new()));
        let clusters: Vec<usize> = (0..file.len())
            .filter(|&at| file[at..].starts_with(&id::CLUSTER.to_be_bytes()))
            .collect();
        assert!(clusters.len() >= 3);
        let place = |n: u8| file.windows(9).position(|bytes| bytes == [n; 9]).unwrap();

        // In the middle of the last packet.
        let (left, damage) = first_bytes(&file[..place(5) + 20]);
        assert_eq!(left, [0, 1, 2, 3, 4]);
        assert!(damage.contains("cut short"), "{damage}");

        // The ID and size of a block, or of a whole cluster.
        let mut broken = file.clone();
        broken[place(2) - 6..place(2)].fill(0);
        let (left, damage) = first_bytes(&broken);
        assert!(left.starts_with(&[0, 1]) && left.ends_with(&[4, 5]), "{left:?}");
        assert!(damage.contains("bytes of the file are damaged"), "{damage}");
        let mut broken = file.clone();
        broken[place(1) - 4..place(1) + 60].fill(0xFF);
        let (left, damage) = first_bytes(&broken);
        assert!(left.starts_with(&[0]) && left.ends_with(&[4, 5]), "{left:?}");
        assert!(!damage.is_empty());
    }

    /// Browsers write their recordings as they go, and never say how large a
    /// cluster is.
    #[test]
    fn a_cluster_without_a_size_ends_where_the_next_one_starts() {
        use crate::mux::ebml;
        let mut file = raw_mkv(&[], &[], &[], &simple_block(0, &[1]));
        let segment = file.windows(4).position(|b| b == id::SEGMENT.to_be_bytes()).unwrap();
        file.truncate(file.windows(4).position(|b| b == id::CLUSTER.to_be_bytes()).unwrap());
        // A size of four bytes becomes one that says nothing.
        let (_, _, body) = read_element(&file, segment).unwrap();
        file.splice(segment + 4..body, ebml::UNKNOWN_SIZE);
        for n in 0..3u8 {
            file.extend(id::CLUSTER.to_be_bytes());
            file.extend(ebml::UNKNOWN_SIZE);
            ebml::write_uint(&mut file, id::TIMESTAMP, u64::from(n) * 100);
            ebml::write_bytes(&mut file, id::SIMPLE_BLOCK, &block_body(5, 0x80, &[n]));
        }
        ebml::write_master(&mut file, id::CUES, &[]);
        let packets = all_packets(&file);
        assert_eq!(packets, [(5_000, vec![0]), (105_000, vec![1]), (205_000, vec![2])]);
        assert!(MkvDemuxer::new(&file).unwrap().damage().is_none());
    }

    #[test]
    fn signed_integers_take_their_sign_from_the_first_bit() {
        assert_eq!(read_int(&[]), 0);
        assert_eq!(read_int(&[0xff]), -1);
        assert_eq!(read_int(&[0x00, 0xff]), 255);
        assert_eq!(read_int(&[0x80, 0, 0, 0, 0, 0, 0, 0]), i64::MIN);
    }
}
