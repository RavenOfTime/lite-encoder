//! Frames of sound out of PES packets. Only the first frame that starts in
//! one has a time; the others follow it by their lengths.

use bytes::{Bytes, BytesMut};

use crate::codec::aac::adts::AdtsHeader;
use crate::codec::aac::{self, AudioSpecificConfig};
use crate::codec::ac3::{FrameHeader as Ac3Header, PacketInfo};
use crate::codec::dts;
use crate::codec::mp3::{FrameHeader, Layer};
use crate::media::Codec;
use crate::mux::mp4::opus::packet_duration;
use crate::mux::ts::opus::Control;
use crate::mux::ts::timing::CLOCK;

use super::dts::DtsHeader;
use super::pes::Pes;

/// A time in ticks, and samples from there on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::demux) struct Time {
    pub(in crate::demux) ticks: i64,
    pub(in crate::demux) samples: i64,
}

impl Time {
    /// To the nearest tick.
    pub(in crate::demux) fn to_ticks(self, rate: u32) -> i64 {
        let rate = i128::from(rate.max(1));
        let ticks = (i128::from(self.samples) * i128::from(CLOCK) * 2 + rate).div_euclid(rate * 2);
        self.ticks + ticks as i64
    }
}

/// A frame, without what only the transport stream puts around it.
#[derive(Debug, Clone)]
pub(in crate::demux) struct Frame {
    pub(in crate::demux) time: Time,
    pub(in crate::demux) data: Bytes,
}

/// What the frames are that a stream is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::demux) enum Kind {
    Adts,
    /// MPEG audio of any layer.
    Mpeg,
    /// AC-3 or E-AC-3, of which several frames can be one packet.
    Ac3,
    /// DTS, of which a core and the extensions behind it are one packet.
    Dts,
}

impl Kind {
    /// Bytes enough to read a header from.
    fn header_size(self) -> usize {
        match self {
            Kind::Adts | Kind::Mpeg => 7,
            Kind::Ac3 => 8,
            Kind::Dts => DtsHeader::SIZE,
        }
    }
}

/// The header of a frame, of any kind.
#[derive(Debug, Clone, Copy)]
pub(in crate::demux) enum Header {
    Adts(AdtsHeader),
    Mpeg(FrameHeader),
    Ac3(Ac3Header),
    Dts(DtsHeader),
}

impl Header {
    /// The header at the start of `data`, and how long the frame is.
    fn parse(kind: Kind, data: &[u8]) -> Option<(Header, usize)> {
        match kind {
            Kind::Adts => {
                // The two bits for the layer are 0 in AAC, and never in MP3.
                let header = AdtsHeader::parse(data).ok().filter(|_| data[1] & 6 == 0)?;
                Some((Header::Adts(header), header.frame_length))
            }
            Kind::Mpeg => {
                let header = FrameHeader::parse(data)?;
                Some((Header::Mpeg(header), header.frame_length()?))
            }
            Kind::Ac3 => {
                let header = Ac3Header::parse(data)?;
                Some((Header::Ac3(header), header.length))
            }
            Kind::Dts => {
                let header = DtsHeader::parse(data)?;
                Some((Header::Dts(header), header.length))
            }
        }
    }

    /// Whether a packet can start with this frame.
    fn starts_packet(&self) -> bool {
        match self {
            Header::Adts(_) | Header::Mpeg(_) | Header::Dts(_) => true,
            Header::Ac3(header) => header.starts_packet(),
        }
    }

    /// Whether `other` can follow in the same track.
    fn is_like(&self, other: &Header) -> bool {
        match (self, other) {
            (Header::Adts(a), Header::Adts(b)) => {
                a.profile == b.profile
                    && a.sampling_frequency_index == b.sampling_frequency_index
                    && a.channel_configuration == b.channel_configuration
                    && (a.raw_data_blocks > 1) == (b.raw_data_blocks > 1)
            }
            (Header::Mpeg(a), Header::Mpeg(b)) => {
                a.same_stream(b) && (a.channels == 1) == (b.channels == 1)
            }
            // Broadcasts change the number of channels between programmes, and
            // the decoder goes along with that.
            (Header::Ac3(a), Header::Ac3(b)) => {
                a.sample_rate == b.sample_rate && (!b.starts_packet() || a.enhanced == b.enhanced)
            }
            (Header::Dts(a), Header::Dts(b)) => a.is_like(b),
            _ => false,
        }
    }

    fn samples(&self) -> u32 {
        match self {
            Header::Adts(header) => 1024 * u32::from(header.raw_data_blocks),
            Header::Mpeg(header) => header.samples,
            Header::Dts(header) => header.samples,
            // The others are played at the same time as the one before.
            Header::Ac3(header) => if header.starts_packet() { header.samples() } else { 0 },
        }
    }

    pub(super) fn rate(&self) -> u32 {
        self.describe().map_or(0, |sound| sound.sample_rate)
    }

    /// What a track of such frames is like, or why there can't be one.
    pub(super) fn describe(&self) -> Result<Description, String> {
        match self {
            Header::Adts(header) if header.channel_configuration == 0 => {
                Err("aac with channel configuration 0".into())
            }
            Header::Adts(header) if header.raw_data_blocks > 1 => {
                Err(format!("aac with {} raw data blocks in a frame", header.raw_data_blocks))
            }
            Header::Adts(header) => {
                let describe = || {
                    let extra_data = header.audio_specific_config()?;
                    let config = AudioSpecificConfig::parse(&extra_data)?;
                    Ok(Description {
                        codec: Codec::Aac,
                        sample_rate: config.sample_rate,
                        channels: config.channels.unwrap_or(0),
                        extra_data,
                    })
                };
                describe().map_err(|error: crate::Error| format!("aac ({error})"))
            }
            Header::Mpeg(header) => Ok(Description {
                codec: if header.layer == Layer::III { Codec::Mp3 } else { Codec::Mp2 },
                sample_rate: header.sample_rate,
                channels: header.channels,
                extra_data: Vec::new(),
            }),
            Header::Ac3(header) => Ok(Description {
                codec: Codec::ac3(header.enhanced),
                sample_rate: header.sample_rate,
                channels: header.channels(),
                extra_data: Vec::new(),
            }),
            Header::Dts(header) => Ok(Description {
                codec: Codec::DTS,
                sample_rate: header.sample_rate,
                channels: header.channels,
                extra_data: Vec::new(),
            }),
        }
    }
}

#[derive(Debug, Clone)]
pub(in crate::demux) struct Description {
    pub(in crate::demux) codec: Codec,
    pub(in crate::demux) sample_rate: u32,
    pub(in crate::demux) channels: u8,
    pub(in crate::demux) extra_data: Vec<u8>,
}

/// The time of the frames that follow, and what was lost.
#[derive(Debug, Clone, Default)]
struct Line {
    /// The time of the next frame, if it is known.
    next: Option<Time>,
    /// Where the first frame started and the last one ended that were handed
    /// out.
    start: Option<i64>,
    end: Option<i64>,
    is_after_gap: bool,
    /// Frames that are missing, by the time they would take.
    lost: u64,
    /// Frames and their samples, whose time isn't known before that of the
    /// next one is.
    held: Vec<(Bytes, u32)>,
}

impl Line {
    /// More than a PES packet of sound can hold: the smallest frame has 24
    /// bytes.
    const MAX_HELD: usize = 4000;

    /// Something is missing here.
    fn gap(&mut self) {
        self.next = None;
        self.is_after_gap = true;
        self.held.clear();
    }

    /// The next frame starts at `ticks`, so those that were held start before.
    fn set_time(&mut self, ticks: i64, rate: u32, out: &mut Vec<Frame>) {
        let held = std::mem::take(&mut self.held);
        let before: i64 = held.iter().map(|&(_, samples)| i64::from(samples)).sum();
        self.next = Some(Time {
            ticks,
            samples: -before,
        });
        for (data, samples) in held {
            self.push(data, samples, rate, out);
        }
        self.next = Some(Time { ticks, samples: 0 });
    }

    /// Take the next frame.
    fn push(&mut self, data: Bytes, samples: u32, rate: u32, out: &mut Vec<Frame>) {
        let Some(time) = self.next else {
            if self.held.len() < Line::MAX_HELD {
                self.held.push((data, samples));
            }
            return;
        };
        let start = time.to_ticks(rate);
        if std::mem::take(&mut self.is_after_gap) {
            let length = (Time { ticks: 0, samples: samples.into() }).to_ticks(rate).max(1);
            let missing = self.end.map_or(0, |end| (start - end + length / 2) / length);
            self.lost += u64::try_from(missing).unwrap_or(0);
        }
        self.start = self.start.or(Some(start));
        out.push(Frame { time, data });
        self.advance(samples, rate);
    }

    fn advance(&mut self, samples: u32, rate: u32) {
        if let Some(time) = &mut self.next {
            time.samples += i64::from(samples);
            self.end = Some(time.to_ticks(rate));
        }
    }
}

/// AAC in ADTS, MPEG audio or AC-3: frames that start with a header.
#[derive(Debug, Clone)]
pub(in crate::demux) struct Frames {
    pub(super) kind: Kind,
    /// The first frame, which all others are like.
    pub(super) first: Option<Header>,
    /// The packet of AC-3 or DTS that the next frame may still belong to.
    open: Option<Frame>,
    /// What the first whole packet of these says, or of AAC.
    packet: Option<Description>,
    /// The start of a frame that goes on in the next PES packet.
    rest: BytesMut,
    /// Times, each for the first frame that starts at this place in `rest` or
    /// behind it.
    stamps: Vec<(usize, i64)>,
    in_step: bool,
    line: Line,
    /// Frames of another kind.
    unlike: u64,
}

impl Frames {
    /// The most bytes a frame has.
    const LARGEST: usize = 8191;

    pub(in crate::demux) fn new(kind: Kind, first: Option<Header>) -> Self {
        Frames {
            kind,
            first,
            open: None,
            packet: None,
            rest: BytesMut::new(),
            stamps: Vec::new(),
            in_step: false,
            line: Line::default(),
            unlike: 0,
        }
    }

    pub(super) fn lost(&self) -> u64 {
        self.line.lost + self.unlike
    }

    /// Where the sound so far ends, in ticks.
    pub(super) fn end(&self) -> Option<i64> {
        self.line.end
    }

    /// What a track of these frames is like, or why there can't be one.
    pub(in crate::demux) fn describe(&self) -> Option<Result<Description, String>> {
        let description = self.first?.describe();
        Some(match &self.packet {
            Some(packet) => description.map(|_| packet.clone()),
            None => description,
        })
    }

    /// Whether a packet can start with this frame.
    fn starts_packet(&self, header: &Header) -> bool {
        match (header, &self.first) {
            // Extensions belong to the core in front, if the stream has one.
            (Header::Dts(header), Some(Header::Dts(first))) => {
                first.is_substream || !header.is_substream
            }
            _ => header.starts_packet(),
        }
    }

    /// Something is missing here.
    fn gap(&mut self) {
        self.rest.clear();
        self.stamps.clear();
        self.in_step = false;
        self.line.gap();
    }

    /// Take a PES packet, and add the frames that are complete now to `out`.
    /// `stamp` is the time of the first frame that starts in it.
    pub(in crate::demux) fn push(&mut self, pes: Pes, stamp: Option<i64>, out: &mut Vec<Frame>) {
        if !matches!(self.kind, Kind::Ac3 | Kind::Dts) {
            self.push_frames(pes, stamp, out);
            return;
        }
        let mut frames = Vec::new();
        self.push_frames(pes, stamp, &mut frames);
        for frame in frames {
            let header = Header::parse(self.kind, &frame.data);
            let starts_packet = header.is_some_and(|(header, _)| self.starts_packet(&header));
            match &mut self.open {
                Some(open) if !starts_packet => {
                    let mut data = open.data.to_vec();
                    if self.kind == Kind::Dts {
                        data.resize(data.len().next_multiple_of(4), 0);
                    }
                    open.data = [&data[..], &frame.data].concat().into();
                }
                _ => {
                    self.finish(out);
                    self.open = Some(frame);
                }
            }
        }
    }

    /// Hand out the last packet: nothing follows that belongs to it.
    pub(in crate::demux) fn finish(&mut self, out: &mut Vec<Frame>) {
        if let Some(packet) = self.open.take() {
            if self.packet.is_none() {
                self.packet = describe_packet(self.kind, &packet.data);
            }
            out.push(packet);
        }
    }

    fn push_frames(&mut self, mut pes: Pes, stamp: Option<i64>, out: &mut Vec<Frame>) {
        if pes.is_after_gap {
            self.gap();
        }
        let mut stamp = stamp;
        let mut start = 0;
        for gap in std::mem::take(&mut pes.gaps) {
            let piece = pes.data.split_to(gap - start);
            self.read(piece, stamp.take(), out);
            self.gap();
            start = gap;
        }
        self.read(pes.data, stamp, out);
    }

    /// How far from the start of `data` a frame is that another one follows,
    /// or the end of the data. The sync word turns up in any data by chance.
    fn synchronise(&self, data: &[u8]) -> Option<usize> {
        (0..data.len()).find(|&at| {
            let Some((header, length)) = Header::parse(self.kind, &data[at..]) else {
                return false;
            };
            let is_like = self.first.is_none_or(|first| first.is_like(&header));
            if !is_like || !self.starts_packet(&header) {
                return false;
            }
            match data.get(at + length..) {
                // The core that these belong to may have been cut off.
                Some([]) if matches!(header, Header::Dts(header) if header.is_substream) => {
                    self.first.is_some()
                }
                Some([]) => true,
                Some(next) => Header::parse(self.kind, next)
                    .is_some_and(|(next, _)| header.is_like(&next)),
                None => false,
            }
        })
    }

    fn read(&mut self, piece: BytesMut, stamp: Option<i64>, out: &mut Vec<Frame>) {
        self.stamps.extend(stamp.map(|ticks| (self.rest.len(), ticks)));
        let mut data = std::mem::take(&mut self.rest);
        if data.is_empty() {
            data = piece;
        } else {
            data.extend_from_slice(&piece);
        }
        let data = data.freeze();
        let mut at = 0;
        loop {
            if !self.in_step {
                let Some(skipped) = self.synchronise(&data[at..]) else {
                    // Maybe with more behind it.
                    let largest = if self.kind == Kind::Dts { DtsHeader::LARGEST } else { Self::LARGEST };
                    at = at.max(data.len().saturating_sub(largest));
                    break;
                };
                if skipped > 0 {
                    self.line.gap();
                }
                at += skipped;
                self.in_step = true;
            }
            if self.kind == Kind::Dts {
                // Extensions start at a multiple of four bytes.
                at += data[at..].iter().take(3).take_while(|&&byte| byte == 0).count();
            }
            if data.len() - at < self.kind.header_size() {
                break;
            }
            let Some((header, length)) = Header::parse(self.kind, &data[at..]) else {
                self.in_step = false;
                continue;
            };
            if at + length > data.len() {
                break;
            }
            let due = self.stamps.iter().take_while(|&&(place, _)| place <= at).count();
            let stamp = self.stamps.drain(..due).next_back();
            // What belongs to the packet before has the same time as that.
            if let Some((_, ticks)) = stamp.filter(|_| self.starts_packet(&header)) {
                let rate = self.first.map_or(1, |first| first.rate());
                self.line.set_time(ticks, rate, out);
            }
            self.take_frame(header, data.slice(at..at + length), out);
            at += length;
        }
        self.rest = BytesMut::from(&data[at..]);
        for (place, _) in &mut self.stamps {
            *place = place.saturating_sub(at);
        }
    }

    fn take_frame(&mut self, header: Header, data: Bytes, out: &mut Vec<Frame>) {
        let first = *self.first.get_or_insert(header);
        let rate = first.rate();
        if !first.is_like(&header) {
            // It takes its time all the same.
            self.unlike += 1;
            self.line.advance(header.samples(), header.rate());
            return;
        }
        let data = match header {
            Header::Adts(adts) => {
                let data = data.slice(adts.header_length()..);
                if let (None, Ok(mut sound)) = (&self.packet, header.describe()) {
                    // More than the header says, if it is HE-AAC.
                    if let Some(format) = aac::output_format(&sound.extra_data, &data) {
                        (sound.sample_rate, sound.channels) = format;
                    }
                    self.packet = Some(sound);
                }
                data
            }
            Header::Mpeg(_) | Header::Ac3(_) | Header::Dts(_) => data,
        };
        let samples = if self.starts_packet(&header) { header.samples() } else { 0 };
        self.line.push(data, samples, rate, out);
    }
}

/// What a whole packet of AC-3 or DTS says about its sound.
fn describe_packet(kind: Kind, data: &[u8]) -> Option<Description> {
    let (codec, sample_rate, channels) = if kind == Kind::Dts {
        let info = dts::PacketInfo::read(data)?;
        (Codec::DTS, info.sample_rate, info.channels())
    } else {
        let info = PacketInfo::read(data)?;
        (Codec::ac3(info.enhanced), info.sample_rate, info.channels())
    };
    Some(Description { codec, sample_rate, channels, extra_data: Vec::new() })
}

/// Whether `data` from some PES packets holds frames of sound, for streams
/// whose tables don't say.
pub(in crate::demux) fn recognise(data: &[u8]) -> Option<Kind> {
    // This many in a row are no accident.
    const COUNT: usize = 3;
    [Kind::Adts, Kind::Mpeg, Kind::Ac3, Kind::Dts].into_iter().find(|&kind| {
        let mut at = Frames::new(kind, None).synchronise(data);
        let mut count = 0;
        while let Some((_, length)) = at.and_then(|at| Header::parse(kind, &data[at..])) {
            count += 1;
            at = at.map(|at| at + length).filter(|&at| at < data.len());
        }
        count >= COUNT
    })
}

/// Opus packets behind control headers.
#[derive(Debug, Clone, Default)]
pub(in crate::demux) struct Opus {
    line: Line,
    has_started: bool,
    /// Samples at the start and the end that are not meant to be heard.
    pub(super) start_trim: u32,
    pub(super) end_trim: u32,
}

impl Opus {
    /// Opus is always decoded at this rate.
    pub(super) const RATE: u32 = 48_000;

    pub(super) fn lost(&self) -> u64 {
        self.line.lost
    }

    pub(super) fn end(&self) -> Option<i64> {
        self.line.end
    }

    /// Where the first packet starts, in ticks.
    pub(super) fn first(&self) -> Option<i64> {
        self.line.start
    }

    pub(super) fn push(&mut self, pes: Pes, stamp: Option<i64>, out: &mut Vec<Frame>) {
        if pes.is_after_gap {
            self.line.gap();
        }
        if let Some(ticks) = stamp {
            self.line.set_time(ticks, Self::RATE, out);
        }
        let data = pes.data.freeze();
        let end = pes.gaps.first().copied().unwrap_or(data.len());
        let mut at = 0;
        while at < end {
            let Some((control, samples, packet)) = Control::parse(&data[at..end])
                .and_then(|control| {
                    let start = at + control.header;
                    let packet = start..start + control.size;
                    let samples = packet_duration(data[..end].get(packet.clone())?)?;
                    Some((control, samples, packet))
                })
            else {
                self.line.gap();
                break;
            };
            at = packet.end;
            // The delay may take several packets from the start on.
            if !self.has_started {
                self.start_trim += control.start_trim;
                self.has_started = control.start_trim < samples;
            }
            self.end_trim = control.end_trim;
            self.line.push(data.slice(packet), samples, Self::RATE, out);
        }
        if !pes.gaps.is_empty() {
            self.line.gap();
        }
    }
}
