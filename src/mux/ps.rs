//! Writing an MPEG programme stream (`.mpg`, `.vob`): ISO/IEC 13818-1, 2.5, and
//! the older kind of ISO/IEC 11172-1. MPEG-1, MPEG-2, H.264 or H.265 pictures,
//! and MP2, MP3, AC-3, DTS or plain samples as sound.
//!
//! Such a file is a row of packs. Each says when it is sent by the stream's own
//! clock and how fast, and holds a piece of one track. The standard describes a
//! decoder that gets them at just these times: it has a buffer of a known size
//! for each track, and takes a picture or a frame of sound out of it all at once
//! when it is due to be decoded. [`PsMuxer`] keeps account of these buffers. A
//! pack is sent once there is room for it, and of several tracks that have room
//! the one goes first whose data is due first. No other order gets everything
//! there in time if this one doesn't.
//!
//! [`PsMuxer`] writes as it goes and never back, so its output can be a pipe. It
//! holds back a second of all tracks, for as long may data wait in a buffer.

use std::collections::VecDeque;
use std::io::Write;
use std::time::Duration;

use bytes::{Buf, BytesMut};

use crate::audio::format::SampleFormat;
use crate::codec::mpeg2::header::{start, Sequence};
use crate::media::{Codec, Packet, Track, TrackKind};
use crate::Error;

use super::ts::packet::time_stamp;
use super::ts::timing::{samples_to_ticks, Interleaver, Unit, CLOCK};
use super::ts::track::Carriage;
use super::Muxer;

/// Ticks of the system clock in one of the 90 kHz clock.
const FINE: i64 = 300;
/// Ticks of the system clock in a second.
const SECOND: i64 = FINE * CLOCK;

/// No byte may wait in a decoder's buffer for longer.
const MAX_STAY: i64 = SECOND;
/// How much time the data in one pack may span, for tracks with so little of it
/// that packs would not get full.
const MAX_SPAN: i64 = CLOCK / 2;
/// How far apart the clock times in a file are at most. The standard wants one
/// every 700 ms.
const MAX_CLOCK_GAP: i64 = SECOND * 6 / 10;
/// Longer gaps than this are left as they are.
const MAX_FILLED_GAP: i64 = 60 * SECOND;

/// The rate of a file for which none is asked: far more than its tracks need,
/// so that packs can come when they are due. In bits a second.
const USUAL_RATE: u32 = 50_000_000;
/// Rates are given in units of 400 bits a second, with 22 bits.
const MAX_RATE: u32 = ((1 << 22) - 1) * 400;

/// What a decoder keeps free beyond what an encoder of pictures counts with, for
/// data that comes earlier than it has to because packs are sent whole.
const SPARE: usize = 6 * 1024;
/// The buffer for H.264 and H.265, which every level of use in such files can do
/// with.
const PICTURE_BUFFER: usize = 4 << 20;
/// The buffer for MPEG audio, and that of DVDs for all other sound.
const SOUND_BUFFER: usize = 4 * 1024;
const PRIVATE_BUFFER: usize = 58 * 1024;

/// The last byte of the start codes.
mod code {
    pub const END: u8 = 0xb9;
    pub const PACK: u8 = 0xba;
    pub const SYSTEM: u8 = 0xbb;
    /// Sound that is not MPEG audio. The first byte says which.
    pub const PRIVATE: u8 = 0xbd;
    pub const PADDING: u8 = 0xbe;
    /// What DVD players find their way with.
    pub const NAVIGATION: u8 = 0xbf;
}

/// The kinds of programme streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PsKind {
    /// The one of MPEG-1, which `.mpg` files are.
    #[default]
    Mpeg1,
    /// That of MPEG-2.
    Vob,
    /// With room for navigation in front of every key picture, which a program
    /// that makes discs fills in.
    Dvd,
    /// Super Video CD.
    Svcd,
    /// Video CD, which is of the older kind again.
    Vcd,
}

impl PsKind {
    /// By the name of ffmpeg's format.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "mpeg" => PsKind::Mpeg1,
            "vob" => PsKind::Vob,
            "dvd" => PsKind::Dvd,
            "svcd" => PsKind::Svcd,
            "vcd" => PsKind::Vcd,
            _ => return None,
        })
    }

    fn is_mpeg1(self) -> bool {
        matches!(self, PsKind::Mpeg1 | PsKind::Vcd)
    }

    /// Whether players of a disc read it, which all have the same buffers.
    fn is_on_disc(self) -> bool {
        matches!(self, PsKind::Dvd | PsKind::Svcd | PsKind::Vcd)
    }

    fn pack_header(self) -> usize {
        if self.is_mpeg1() { 12 } else { 14 }
    }
}

/// How a programme stream is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsOptions {
    pub kind: PsKind,
    /// How fast it is read, in bits a second. Without it, as fast as it takes.
    pub mux_rate: Option<u32>,
    /// How long after the first pack the first picture or sound is decoded. Without
    /// it, [`Self::PRELOAD`], or longer if it takes longer to fill the buffer of a
    /// video at its own rate, and the stream has a fixed one.
    pub preload: Option<Duration>,
    /// Bytes in a pack.
    pub pack_size: usize,
}

impl PsOptions {
    /// Sectors of a DVD, and what other files have as well.
    pub const PACK_SIZE: usize = 2048;
    pub const PRELOAD: Duration = Duration::from_millis(500);

    pub fn new(kind: PsKind) -> Self {
        PsOptions { kind, mux_rate: None, preload: None, pack_size: Self::PACK_SIZE }
    }
}

/// What did not go as the clock of a file says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Shortfall {
    /// Pictures and frames of sound that came later than they are due. The rate
    /// is too low for them.
    pub late: u64,
    /// Those that are too large for the buffer.
    pub oversized: u64,
}

/// A picture or a frame of sound.
#[derive(Debug, Clone, Copy)]
struct Mark {
    /// Where it is in the track, in bytes.
    start: u64,
    end: u64,
    /// In 90 kHz ticks.
    pts: i64,
    dts: i64,
    is_key: bool,
}

/// What a track holds, and what has to be done to its packets.
enum Content {
    /// MPEG-1 or MPEG-2.
    MpegVideo { carriage: Carriage, lead: Option<Lead> },
    Pictures(Carriage),
    MpegAudio(Carriage),
    /// AC-3 or DTS.
    Private(Carriage),
    Samples(Samples),
}

/// How much later than it is decoded a picture is shown.
struct Lead {
    /// At least this, in ticks.
    least: i64,
    last: i64,
}

/// Goes through a track.
struct Lane {
    content: Content,
    stream_id: u8,
    /// Which one it is of the private streams.
    number: Option<u8>,
    /// How much a decoder has room for, and how long that takes to fill, in ticks.
    buffer: usize,
    fill_time: i64,
    /// What was not sent yet, and how much was.
    data: BytesMut,
    sent: u64,
    waiting: VecDeque<Mark>,
    /// What is in the decoder's buffer.
    held: VecDeque<Mark>,
    has_begun: bool,
}

/// The pack that a track could go on with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Offer {
    /// When there is room for it, and when it is due.
    ready: i64,
    due: i64,
    lane: usize,
    length: usize,
}

/// Makes packs from units that come in the order of their decode times.
struct Packer {
    options: PsOptions,
    lanes: Vec<Lane>,
    /// In units of 400 bits a second.
    rate: u32,
    /// What is added to all times.
    origin: Option<i64>,
    /// When the next pack can start, and when the last one did, in ticks of the
    /// system clock.
    clock: i64,
    last: i64,
    /// The decode time that the units have come to.
    known: i64,
    /// The next pack is to have a system header.
    has_news: bool,
    shortfall: Shortfall,
}

impl Lane {
    fn is_picture(&self) -> bool {
        matches!(self.content, Content::MpegVideo { .. } | Content::Pictures(_))
    }

    /// Bytes that belong together, between which no pack ends.
    fn grain(&self) -> usize {
        match &self.content {
            Content::Samples(samples) => samples.group(),
            _ => 1,
        }
    }

    /// Bytes between the packet's header and the track's data.
    fn inner_header(&self) -> usize {
        match &self.content {
            Content::Samples(_) => 7,
            Content::Private(_) => 4,
            _ => 0,
        }
    }

    fn push(&mut self, unit: &Unit) -> Result<(), Error> {
        let mut dts = unit.dts;
        match &mut self.content {
            Content::Samples(samples) => {
                samples.push(unit, &mut self.data, self.sent, &mut self.waiting);
                return Ok(());
            }
            Content::MpegVideo { carriage, lead } => {
                let data = carriage.convert(unit)?;
                if self.sent == 0 && self.waiting.is_empty() {
                    if unit.pts == unit.dts {
                        *lead = Lead::of(&data, unit.dts);
                    }
                    (self.buffer, self.fill_time) = video_buffer(&data).unwrap_or((self.buffer, 0));
                }
                if let Some(lead) = lead {
                    dts = lead.shift(dts);
                }
                self.data.extend_from_slice(&data);
            }
            Content::Pictures(carriage)
            | Content::MpegAudio(carriage)
            | Content::Private(carriage) => {
                self.data.extend_from_slice(&carriage.convert(unit)?);
            }
        }
        let start = self.waiting.back().map_or(self.sent, |last| last.end.max(self.sent));
        self.waiting.push_back(Mark {
            start,
            end: self.sent + self.data.len() as u64,
            pts: unit.pts,
            dts,
            is_key: unit.packet.keyframe && self.is_picture(),
        });
        Ok(())
    }

    /// What of this track goes into a pack that has room for `capacity` bytes.
    /// Times are in ticks, without the origin. `ends_at_keys` is whether a key
    /// picture has to be the first thing in a pack.
    fn offer(&self, lane: usize, capacity: usize, ends_at_keys: bool, is_over: bool) -> Option<Offer> {
        let first = self.waiting.front()?;
        let mut length = 0;
        let mut last = first.dts;
        let mut is_whole = is_over;
        for mark in &self.waiting {
            if ends_at_keys && mark.is_key && mark.start > self.sent {
                is_whole = true;
                break;
            }
            if mark.dts > first.dts + MAX_SPAN {
                break;
            }
            last = last.max(mark.dts);
            length = (mark.end - self.sent) as usize;
            if length >= capacity {
                length = capacity - capacity % self.grain();
                is_whole = true;
                break;
            }
        }
        let mut ready = last * FINE - MAX_STAY;
        if !is_whole {
            // More may come that belongs in it.
            ready = ready.max((first.dts + MAX_SPAN) * FINE - MAX_STAY);
        }
        // Something larger than the buffer gets a larger one.
        let size = (first.end - first.start) as usize;
        let buffer = if self.is_oversized(size) { 2 * size + capacity } else { self.buffer };
        let needed = (self.sent + length as u64).saturating_sub(buffer as u64);
        if self.held.front().is_some_and(|held| held.start < needed) {
            let gone = self.held.iter().find(|held| held.end >= needed).or(self.held.back());
            ready = ready.max(gone.map_or(i64::MIN, |held| held.dts * FINE));
        }
        Some(Offer { ready, due: first.dts * FINE, lane, length })
    }

    /// Whether something of this size and the rest of a pack don't fit in the
    /// buffer.
    fn is_oversized(&self, size: usize) -> bool {
        size > self.buffer
    }
}

impl Lead {
    /// Every decoder of MPEG-2 waits a picture's time before it shows one that
    /// others can be made from, even where no other picture comes in between,
    /// unless the stream says that it need not.
    fn of(data: &[u8], dts: i64) -> Option<Self> {
        let header = Sequence::find(data)?;
        let (count, seconds) = header.frame_rate()?;
        let least = samples_to_ticks(seconds.into(), count);
        (!header.low_delay).then_some(Lead { least, last: dts - least - 1 })
    }

    fn shift(&mut self, dts: i64) -> i64 {
        self.last = (dts - self.least).max(self.last + 1);
        self.last
    }
}

/// What stands behind the start code of the sequence extension, which MPEG-1
/// doesn't have.
fn sequence_extension(data: &[u8]) -> Option<&[u8; 5]> {
    let mut extensions = data.windows(4).enumerate().take(4096);
    let (at, _) = extensions.find(|(at, four)| {
        *four == [0, 0, 1, start::EXTENSION] && data.get(at + 4).is_some_and(|byte| byte >> 4 == 1)
    })?;
    data.get(at + 4..)?.first_chunk()
}

/// How large a decoder's buffer has to be by the sequence header of a video, with
/// what the packs take on top, and in how many ticks the video fills it.
fn video_buffer(data: &[u8]) -> Option<(usize, i64)> {
    if !data.starts_with(&[0, 0, 1, start::SEQUENCE]) {
        return None;
    }
    let fields = data.get(4..12)?;
    let low = usize::from(fields[6] & 0x1f) << 5 | usize::from(fields[7] >> 3);
    let extension = sequence_extension(data);
    let high = extension.map_or(0, |fields| usize::from(fields[4]));
    // In units of 16 kbit. All ones is what a file says that has no such size.
    let size = (high << 10 | low) * 2048;
    if size == 0 || high == 0 && low == 0x3ff {
        return None;
    }
    let low = i64::from(fields[4]) << 10 | i64::from(fields[5]) << 2 | i64::from(fields[6] >> 6);
    let high = extension.map_or(0, |fields| i64::from(fields[2] & 0x1f) << 7 | i64::from(fields[3] >> 1));
    // In units of 400 bits a second. All ones is a rate that changes.
    let rate = 400 * (high << 18 | low);
    let is_known = rate > 0 && !(high == 0 && low == 0x3ffff);
    Some((size + SPARE, if is_known { size as i64 * 8 * CLOCK / rate } else { 0 }))
}

/// The plain samples of DVDs. They come in frames of 1/600 s, whose first
/// samples a packet says the place of.
struct Samples {
    format: SampleFormat,
    channels: u8,
    rate: u32,
    /// Samples of each channel that belong to no whole frame yet, as they are
    /// stored, and when the first of them is heard.
    rest: Vec<u8>,
    from: i64,
    /// Samples of each channel since then.
    count: u64,
    /// The frames that were sent, of which every twentieth has the number 0.
    frames: u64,
}

impl Samples {
    fn new(track: &Track) -> Result<Self, Error> {
        let (Codec::Pcm(format @ (SampleFormat::S16 | SampleFormat::S24)),
            TrackKind::Audio { sample_rate, channels }) = (track.codec, &track.kind)
        else {
            return Err(Error::Mux(format!(
                "a programme stream holds samples of 16 or 24 bits, not {}",
                track.codec.name()
            )));
        };
        let samples = Samples {
            format,
            channels: *channels,
            rate: *sample_rate,
            rest: Vec::new(),
            from: 0,
            count: 0,
            frames: 0,
        };
        if samples.rate_code().is_none() || !(1..=8).contains(channels) {
            return Err(Error::Mux(format!(
                "a programme stream holds samples of up to 8 channels at 48000, 96000, 44100 or \
                 32000 Hz, not {channels} at {sample_rate}"
            )));
        }
        Ok(samples)
    }

    fn rate_code(&self) -> Option<u8> {
        [48_000, 96_000, 44_100, 32_000].iter().position(|&rate| rate == self.rate).map(|at| at as u8)
    }

    /// Bytes for one sample of each channel, or two where the low bytes stand
    /// behind the high ones of both.
    fn group(&self) -> usize {
        let samples = if self.format == SampleFormat::S16 { 1 } else { 2 };
        samples * self.width()
    }

    fn width(&self) -> usize {
        usize::from(self.channels) * if self.format == SampleFormat::S16 { 2 } else { 3 }
    }

    /// Samples of each channel in a frame.
    fn per_frame(&self) -> usize {
        if self.rate == 96_000 { 160 } else { 80 }
    }

    fn push(&mut self, unit: &Unit, data: &mut BytesMut, sent: u64, waiting: &mut VecDeque<Mark>) {
        let expected = self.from + samples_to_ticks(self.count, self.rate);
        if self.count == 0 || (unit.pts - expected).abs() > 1 {
            self.end(data, sent, waiting);
            self.from = unit.pts;
            self.count = 0;
        }
        let (width, per_frame) = (self.width(), self.per_frame());
        let whole = unit.packet.data.len() / width;
        let before = self.rest.len() / width;
        self.rest.extend_from_slice(&unit.packet.data[..whole * width]);
        let first = self.count - before as u64;
        self.count += whole as u64;
        let rest = std::mem::take(&mut self.rest);
        let frames = rest.chunks_exact(per_frame * width);
        self.rest = frames.remainder().to_vec();
        for (i, frame) in frames.enumerate() {
            self.send(frame, first + (i * per_frame) as u64, data, sent, waiting);
        }
    }

    /// Send what is too little for a frame.
    fn end(&mut self, data: &mut BytesMut, sent: u64, waiting: &mut VecDeque<Mark>) {
        let mut rest = std::mem::take(&mut self.rest);
        if rest.is_empty() {
            return;
        }
        let first = self.count - (rest.len() / self.width()) as u64;
        rest.resize(rest.len().next_multiple_of(self.group()), 0);
        self.send(&rest, first, data, sent, waiting);
    }

    fn send(&self, frame: &[u8], first: u64, data: &mut BytesMut, sent: u64, waiting: &mut VecDeque<Mark>) {
        let start = sent + data.len() as u64;
        if self.format == SampleFormat::S16 {
            data.extend(frame.as_chunks::<2>().0.iter().flat_map(|&[low, high]| [high, low]));
        } else {
            for group in frame.chunks_exact(self.group()) {
                let samples = group.as_chunks::<3>().0;
                data.extend(samples.iter().flat_map(|&[_, middle, high]| [high, middle]));
                data.extend(samples.iter().map(|&[low, _, _]| low));
            }
        }
        let pts = self.from + samples_to_ticks(first, self.rate);
        waiting.push_back(Mark { start, end: sent + data.len() as u64, pts, dts: pts, is_key: false });
    }

    /// What says how the samples are stored.
    fn description(&self) -> [u8; 3] {
        let bits = if self.format == SampleFormat::S16 { 0 } else { 2 };
        [
            (self.frames % 20) as u8,
            bits << 6 | self.rate_code().unwrap_or(0) << 4 | (self.channels - 1),
            // No change in loudness.
            0x80,
        ]
    }
}

/// How many tracks of each kind there are so far.
#[derive(Default)]
struct Numbers {
    pictures: u8,
    h264: u8,
    mpeg_audio: u8,
    ac3: u8,
    dts: u8,
    samples: u8,
}

/// The next number of `most`.
fn next(count: &mut u8, most: u8) -> Result<u8, Error> {
    *count += 1;
    if *count > most {
        return Err(Error::Mux(format!("a programme stream holds {most} such tracks at most")));
    }
    Ok(*count - 1)
}

impl Lane {
    fn new(track: &Track, numbers: &mut Numbers) -> Result<Self, Error> {
        let carriage = || Carriage::new(track).map(|(carriage, _)| carriage);
        let (content, stream_id, number, buffer) = match track.codec {
            Codec::Mpeg1Video | Codec::Mpeg2Video => {
                let content = Content::MpegVideo { carriage: carriage()?, lead: None };
                (content, 0xe0 | next(&mut numbers.pictures, 2)?, None, 224 * 1024 + SPARE)
            }
            // Two numbers further, as other programs have it.
            Codec::H264 | Codec::H265 => {
                let id = 0xe2 + next(&mut numbers.h264, 14)?;
                (Content::Pictures(carriage()?), id, None, PICTURE_BUFFER)
            }
            Codec::Mp2 | Codec::Mp3 => {
                let id = 0xc0 | next(&mut numbers.mpeg_audio, 32)?;
                (Content::MpegAudio(carriage()?), id, None, SOUND_BUFFER)
            }
            // The numbers are those of DVDs.
            Codec::Ac3 => {
                let number = 0x80 | next(&mut numbers.ac3, 8)?;
                (Content::Private(carriage()?), code::PRIVATE, Some(number), PRIVATE_BUFFER)
            }
            Codec::DTS => {
                let number = 0x88 | next(&mut numbers.dts, 8)?;
                (Content::Private(carriage()?), code::PRIVATE, Some(number), PRIVATE_BUFFER)
            }
            Codec::Pcm(_) => {
                let number = 0xa0 | next(&mut numbers.samples, 8)?;
                (Content::Samples(Samples::new(track)?), code::PRIVATE, Some(number), PRIVATE_BUFFER)
            }
            other => {
                return Err(Error::Mux(format!(
                    "a programme stream cannot hold {} (MPEG-1, MPEG-2, H.264 or H.265 video and MP2, \
                     MP3, AC-3, DTS or PCM audio only)",
                    other.name()
                )));
            }
        };
        Ok(Lane {
            content,
            stream_id,
            number,
            buffer,
            fill_time: 0,
            data: BytesMut::new(),
            sent: 0,
            waiting: VecDeque::new(),
            held: VecDeque::new(),
            has_begun: false,
        })
    }
}

impl Packer {
    fn new(options: PsOptions, tracks: &[Track]) -> Result<Self, Error> {
        if tracks.is_empty() {
            return Err(Error::Mux("a programme stream needs at least one track".into()));
        }
        if !(512..=65_000).contains(&options.pack_size) {
            return Err(Error::Mux(format!("packs of {} bytes are not possible", options.pack_size)));
        }
        let mut numbers = Numbers::default();
        let lanes: Result<_, _> = tracks.iter().map(|track| Lane::new(track, &mut numbers)).collect();
        Ok(Packer {
            options,
            lanes: lanes?,
            rate: options.mux_rate.unwrap_or(USUAL_RATE).clamp(400, MAX_RATE).div_ceil(400),
            origin: None,
            clock: 0,
            last: 0,
            known: i64::MIN / 1000,
            has_news: true,
            shortfall: Shortfall::default(),
        })
    }

    fn push(&mut self, unit: &Unit) -> Result<(), Error> {
        self.known = self.known.max(unit.dts);
        self.lanes[unit.track].push(unit)
    }

    /// Write all packs whose content is certain by now.
    fn drain(&mut self, is_over: bool, out: &mut Vec<u8>) {
        if is_over {
            for lane in &mut self.lanes {
                if let Content::Samples(samples) = &mut lane.content {
                    samples.end(&mut lane.data, lane.sent, &mut lane.waiting);
                }
            }
        }
        loop {
            let first = self.lanes.iter().filter_map(|lane| lane.waiting.front()).map(|mark| mark.dts);
            let Some(first) = first.min() else { return };
            let origin = match self.origin {
                Some(origin) => origin,
                None if !is_over && (self.known - first) * FINE < MAX_STAY => return,
                None => *self.origin.insert(self.preload() - first),
            };
            let clock = self.clock - origin * FINE;
            let capacity = self.options.pack_size - self.options.kind.pack_header() - self.packet_header();
            let is_dvd = self.options.kind == PsKind::Dvd;
            let offers = self.lanes.iter().enumerate().filter_map(|(index, lane)| {
                let mut offer = lane.offer(index, capacity - lane.inner_header(), is_dvd, is_over)?;
                offer.ready = offer.ready.max(clock);
                Some(offer)
            });
            let offers: Vec<Offer> = offers.collect();
            let Some(start) = offers.iter().map(|offer| offer.ready).min() else { return };
            if !is_over && start + MAX_STAY > self.known * FINE {
                return;
            }
            let ready = offers.iter().filter(|offer| offer.ready == start);
            let Some(offer) = ready.min_by_key(|offer| offer.due).copied() else { return };
            self.fill_gap(start + origin * FINE, out);
            self.clock = self.clock.max(start + origin * FINE);
            if self.options.mux_rate.is_none() {
                self.keep_up(start);
            }
            self.write_packs(offer, origin, out);
        }
    }

    /// How long before the first data is decoded the first pack comes, in ticks.
    fn preload(&self) -> i64 {
        let ticks = |time: Duration| (time.as_nanos() * CLOCK as u128 / 1_000_000_000) as i64;
        if let Some(preload) = self.options.preload {
            return ticks(preload);
        }
        // An encoder of pictures counts with a buffer that is full, or nearly.
        let has_rate = self.options.mux_rate.is_some();
        let times = self.lanes.iter().filter(|_| has_rate).map(|lane| lane.fill_time.min(MAX_STAY / FINE));
        times.fold(ticks(PsOptions::PRELOAD), i64::max)
    }

    /// The size of a packet's header without times.
    fn packet_header(&self) -> usize {
        if self.options.kind.is_mpeg1() { 7 } else { 9 }
    }

    /// Raise the rate if something would be late, `now` in ticks of the system
    /// clock without the origin.
    fn keep_up(&mut self, now: i64) {
        let mut due: Vec<(i64, u64)> = Vec::new();
        for lane in &self.lanes {
            let sizes = lane.waiting.iter().map(|mark| (mark.dts, mark.end - mark.start.max(lane.sent)));
            due.extend(sizes);
        }
        due.sort_unstable();
        let mut bytes = 2 * self.options.pack_size as u64;
        let mut needed = 0;
        for (dts, size) in due {
            // With a little for the headers.
            bytes += size + size / 32;
            let time = (dts * FINE - now).max(SECOND / 1000) as u128;
            needed = needed.max((u128::from(bytes) * 8 * SECOND as u128 / time / 400) as u32);
        }
        if needed > self.rate {
            self.rate = (needed + needed / 2).min(MAX_RATE / 400);
            self.has_news = true;
        }
    }

    /// Say what time it is while there is nothing else to send until `start`.
    fn fill_gap(&mut self, start: i64, out: &mut Vec<u8>) {
        if start - self.last > MAX_FILLED_GAP {
            return;
        }
        while start - self.last > MAX_CLOCK_GAP {
            self.clock = self.clock.max(self.last + MAX_CLOCK_GAP);
            let end = self.start_pack(out);
            self.pad(end, out);
        }
    }

    /// Write the header of a pack. Gives where the pack ends in `out`.
    fn start_pack(&mut self, out: &mut Vec<u8>) -> usize {
        let is_mpeg1 = self.options.kind.is_mpeg1();
        if is_mpeg1 {
            // Its clock has no finer ticks.
            self.clock += (-self.clock).rem_euclid(FINE);
        }
        let (base, fine) = (self.clock / FINE, self.clock % FINE);
        self.last = self.clock;
        let end = out.len() + self.options.pack_size;
        out.extend_from_slice(&[0, 0, 1, code::PACK]);
        let rate = self.rate;
        if is_mpeg1 {
            out.extend_from_slice(&time_stamp(2, base));
            out.extend_from_slice(&(1 << 23 | rate << 1 | 1).to_be_bytes()[1..]);
        } else {
            let base = base as u64;
            let bits = 1 << 46
                | (base >> 30 & 7) << 43
                | 1 << 42
                | (base >> 15 & 0x7fff) << 27
                | 1 << 26
                | (base & 0x7fff) << 11
                | 1 << 10
                | (fine as u64) << 1
                | 1;
            out.extend_from_slice(&bits.to_be_bytes()[2..]);
            out.extend_from_slice(&(rate << 2 | 3).to_be_bytes()[1..]);
            out.push(0xf8);
        }
        // A rate is given rounded up, and so is the time that a pack takes.
        let bytes = self.options.pack_size as i64;
        self.clock += (bytes * SECOND + i64::from(rate) * 50 - 1) / (i64::from(rate) * 50);
        end
    }

    /// Fill the rest of a pack up to `end` with nothing.
    fn pad(&self, end: usize, out: &mut Vec<u8>) {
        let room = end - out.len();
        if room < 7 {
            // Allowed to nobody, but harmless. It doesn't come to this, for packets
            // leave more or nothing.
            out.resize(end, 0);
            return;
        }
        out.extend_from_slice(&[0, 0, 1, code::PADDING]);
        out.extend_from_slice(&((room - 6) as u16).to_be_bytes());
        if self.options.kind.is_mpeg1() {
            out.push(0x0f);
        }
        out.resize(end, 0xff);
    }

    /// The header that says how large the buffers are, for `lanes`.
    fn system_header(&self, picks: fn(&Lane) -> bool) -> Vec<u8> {
        let kind = self.options.kind;
        let lanes: Vec<&Lane> = self.lanes.iter().filter(|lane| picks(lane)).collect();
        let pictures = lanes.iter().filter(|lane| lane.is_picture()).count() as u8;
        let sounds = lanes.len() as u8 - pictures;
        let mut header = vec![0, 0, 1, code::SYSTEM, 0, 0];
        header.extend_from_slice(&(1 << 23 | self.rate << 1 | 1).to_be_bytes()[1..]);
        // On a disc, tracks run by the stream's own clock.
        let locks = if kind.is_on_disc() { 0xc0 } else { 0 };
        header.push(sounds << 2 | u8::from(kind == PsKind::Vcd));
        header.push(locks | 0x20 | pictures);
        header.push(if kind == PsKind::Dvd { 0x7f } else { 0xff });
        let mut add = |id: u8, size: usize| {
            header.push(id);
            header.extend_from_slice(&buffer_size(size, 3, id));
        };
        if kind == PsKind::Dvd {
            // Always the same ones: all video, all MPEG audio, and private streams.
            add(0xb9, 232 * 1024);
            add(0xb8, SOUND_BUFFER);
            add(code::PRIVATE, PRIVATE_BUFFER);
            add(code::NAVIGATION, 2 * 1024);
        } else {
            let mut ids: Vec<u8> = lanes.iter().map(|lane| lane.stream_id).collect();
            ids.sort_unstable();
            ids.dedup();
            for id in ids {
                let sizes = lanes.iter().filter(|lane| lane.stream_id == id).map(|lane| lane.buffer);
                add(id, sizes.max().unwrap_or(0));
            }
        }
        let length = (header.len() - 6) as u16;
        header[4..6].copy_from_slice(&length.to_be_bytes());
        header
    }

    /// Write what the file says about itself, in packs of its own where a disc has
    /// it so. What isn't written yet has to go into the next pack.
    fn write_news(&mut self, out: &mut Vec<u8>) -> Option<Vec<u8>> {
        if !std::mem::take(&mut self.has_news) {
            return None;
        }
        let picks: &[fn(&Lane) -> bool] = match self.options.kind {
            // It stands in every pack for navigation. Sound alone has none.
            PsKind::Dvd if self.lanes.iter().any(Lane::is_picture) => return None,
            PsKind::Mpeg1 | PsKind::Vob | PsKind::Dvd => return Some(self.system_header(|_| true)),
            PsKind::Svcd => &[|_| true],
            PsKind::Vcd => &[|lane| lane.is_picture(), |lane| !lane.is_picture()],
        };
        for &picks in picks {
            if self.lanes.iter().any(picks) {
                let end = self.start_pack(out);
                out.extend_from_slice(&self.system_header(picks));
                self.pad(end, out);
            }
        }
        None
    }

    /// The pack that stands in front of a key picture on a DVD. The two packets in
    /// it are empty: where the pictures around are, and which part of the disc
    /// this is, only the program knows that makes the disc.
    fn write_navigation(&mut self, out: &mut Vec<u8>) {
        let end = self.start_pack(out);
        out.extend_from_slice(&self.system_header(|_| true));
        for (kind, length) in [(0, 980), (1, 1018)] {
            out.extend_from_slice(&[0, 0, 1, code::NAVIGATION]);
            out.extend_from_slice(&(length as u16).to_be_bytes());
            out.push(kind);
            out.resize(out.len() + length - 1, 0);
        }
        if end > out.len() {
            self.pad(end, out);
        }
    }

    /// Write the pack that was chosen, and those that have to stand in front.
    fn write_packs(&mut self, offer: Offer, origin: i64, out: &mut Vec<u8>) {
        let news = self.write_news(out);
        let kind = self.options.kind;
        let lane = &self.lanes[offer.lane];
        let starts_key = lane.waiting.front().is_some_and(|mark| mark.is_key && mark.start == lane.sent);
        if kind == PsKind::Dvd && starts_key {
            self.write_navigation(out);
        }
        let end = self.start_pack(out);
        out.extend_from_slice(&news.unwrap_or_default());
        self.write_packet(offer, origin, end, out);
        let clock = self.clock - origin * FINE;
        self.note_arrival(offer.lane, clock);
    }

    /// Write a packet that fills the pack up to `end`.
    fn write_packet(&mut self, offer: Offer, origin: i64, mut end: usize, out: &mut Vec<u8>) {
        let is_mpeg1 = self.options.kind.is_mpeg1();
        let fixed = self.packet_header();
        let lane = &mut self.lanes[offer.lane];
        let is_sound = !lane.is_picture();
        // Sectors with sound are that much shorter on a Video CD.
        let pack_end = end;
        if self.options.kind == PsKind::Vcd && is_sound {
            end -= 20;
        }
        // The first packet of a track says how large its buffer is.
        let says_buffer = !std::mem::replace(&mut lane.has_begun, true);
        let buffer = if is_mpeg1 { 2 } else { 3 } * usize::from(says_buffer);
        let inner = lane.inner_header();
        let room = end - out.len() - fixed - buffer - inner;
        // The times are those of what starts first in the packet.
        let first_in = |length: usize| {
            let is_in = |mark: &&Mark| mark.start >= lane.sent && mark.start < lane.sent + length as u64;
            lane.waiting.iter().find(is_in).copied()
        };
        let stamps = |mark: Option<Mark>| match mark {
            Some(mark) if mark.dts != mark.pts => 10,
            // The first of them takes the place of the byte that says there are none.
            Some(_) => 5,
            None => 0,
        };
        let less_one = |size: usize| size - usize::from(is_mpeg1 && size > 0);
        let mut length = offer.length.min(room);
        let mark = first_in(length);
        length = length.min(room - less_one(stamps(mark)));
        length -= length % lane.grain();
        let mark = first_in(length);
        let stamps = stamps(mark);
        let left = room - less_one(stamps) - length;
        // Little is filled up with stuffing, and more with a packet of its own.
        let stuffing = if left < 16 { left } else { 0 };

        out.extend_from_slice(&[0, 0, 1, lane.stream_id]);
        let size = fixed - 6 + buffer + less_one(stamps) + stuffing + inner + length;
        out.extend_from_slice(&(size as u16).to_be_bytes());
        if is_mpeg1 {
            out.resize(out.len() + stuffing, 0xff);
        } else {
            out.push(0x80);
            out.push((stamps as u8 / 5 * 0x40 + 0x40) & 0xc0 | u8::from(says_buffer));
            out.push((stamps + buffer + stuffing) as u8);
        }
        let size = buffer_size(lane.buffer, 1, lane.stream_id);
        if is_mpeg1 && says_buffer {
            out.extend_from_slice(&size);
        }
        if let Some(mark) = mark {
            let has_two = mark.dts != mark.pts;
            out.extend_from_slice(&time_stamp(if has_two { 3 } else { 2 }, mark.pts + origin));
            if has_two {
                out.extend_from_slice(&time_stamp(1, mark.dts + origin));
            }
        } else if is_mpeg1 {
            out.push(0x0f);
        }
        if !is_mpeg1 {
            if says_buffer {
                // An extension with nothing but this.
                out.push(0x1e);
                out.extend_from_slice(&size);
            }
            out.resize(out.len() + stuffing, 0xff);
        }
        if let Some(number) = lane.number {
            let until = lane.sent + length as u64;
            let starts = lane.waiting.iter().map(|mark| mark.start);
            let count = starts.filter(|&start| start >= lane.sent && start < until).count();
            // Counted from the second byte of the place itself, or 0 if none starts.
            let is_samples = matches!(lane.content, Content::Samples(_));
            let place = mark.map_or(0, |mark| (mark.start - lane.sent) as usize + 1 + 3 * usize::from(is_samples));
            out.extend_from_slice(&[number, count as u8, (place >> 8) as u8, place as u8]);
            if let Content::Samples(samples) = &mut lane.content {
                out.extend_from_slice(&samples.description());
                samples.frames += count as u64;
            }
        }
        out.extend_from_slice(&lane.data[..length]);
        lane.data.advance(length);
        lane.sent += length as u64;
        if end > out.len() {
            self.pad(end, out);
        }
        out.resize(pack_end, 0);
    }

    /// The last pack is there at `now`: put what is whole by now into the
    /// decoder's buffer, and take out what it has decoded.
    fn note_arrival(&mut self, lane: usize, now: i64) {
        let lane = &mut self.lanes[lane];
        while let Some(mark) = lane.waiting.pop_front_if(|mark| mark.end <= lane.sent) {
            self.shortfall.late += u64::from(mark.dts * FINE < now);
            let size = (mark.end - mark.start) as usize;
            self.shortfall.oversized += u64::from(lane.is_oversized(size));
            lane.held.push_back(mark);
        }
        while lane.held.pop_front_if(|mark| mark.dts * FINE <= now).is_some() {}
    }
}

/// How large the buffer of a stream is, behind bits that say what this is. The
/// unit is 128 bytes for MPEG audio, and 1024 for all others.
fn buffer_size(bytes: usize, prefix: u16, stream_id: u8) -> [u8; 2] {
    let is_large = !matches!(stream_id, 0xb8 | 0xc0..=0xdf);
    let unit = if is_large { 1024 } else { 128 };
    let size = bytes.div_ceil(unit).min(0x1fff) as u16;
    (prefix << 14 | u16::from(is_large) << 13 | size).to_be_bytes()
}

/// Writes an MPEG programme stream. See the [module documentation](self).
///
/// H.264 and H.265 may come as Annex B or, when the track's `extra_data` is an
/// `avcC` or `hvcC` record, with a length in front of each NAL unit.
pub struct PsMuxer<W: Write> {
    out: W,
    interleaver: Interleaver,
    packer: Packer,
    buffer: Vec<u8>,
    bytes_written: u64,
}

impl<W: Write> PsMuxer<W> {
    /// Fails when a programme stream can't hold one of the tracks. Nothing is
    /// written yet.
    pub fn new(out: W, tracks: Vec<Track>, options: PsOptions) -> Result<Self, Error> {
        Ok(PsMuxer {
            out,
            packer: Packer::new(options, &tracks)?,
            interleaver: Interleaver::new(tracks),
            buffer: Vec::new(),
            bytes_written: 0,
        })
    }

    /// Add a packet, and write what can be written by now. The packets of a track
    /// come in decode order, and those of different tracks less than ten seconds
    /// apart.
    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        self.interleaver.push(packet, 0)?;
        self.send(false)
    }

    fn send(&mut self, is_over: bool) -> Result<(), Error> {
        while let Some(unit) = self.interleaver.pop(is_over)? {
            self.packer.push(&unit)?;
            self.packer.drain(false, &mut self.buffer);
            self.write_buffer()?;
        }
        Ok(())
    }

    fn write_buffer(&mut self) -> Result<(), Error> {
        self.out.write_all(&self.buffer)?;
        self.bytes_written += self.buffer.len() as u64;
        self.buffer.clear();
        Ok(())
    }

    /// Flush `out`. What is held back stays so before [`Self::finalize`], or
    /// before more packets come.
    pub fn flush(&mut self) -> Result<(), Error> {
        self.out.flush()?;
        Ok(())
    }

    /// Write everything that was held back. Gives how long the file is, and what
    /// did not come in time.
    pub fn finalize(mut self) -> Result<(u64, Shortfall), Error> {
        self.send(true)?;
        self.packer.drain(true, &mut self.buffer);
        if self.bytes_written == 0 && self.buffer.is_empty() {
            // Only when there never was a packet.
            let end = self.packer.start_pack(&mut self.buffer);
            self.buffer.extend_from_slice(&self.packer.system_header(|_| true));
            self.packer.pad(end, &mut self.buffer);
        }
        if self.packer.options.kind == PsKind::Mpeg1 {
            self.buffer.extend_from_slice(&[0, 0, 1, code::END]);
        }
        self.write_buffer()?;
        self.out.flush()?;
        Ok((self.bytes_written, self.packer.shortfall))
    }
}

impl<W: Write> Muxer for PsMuxer<W> {
    fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        PsMuxer::write_packet(self, packet)
    }

    fn flush(&mut self) -> Result<(), Error> {
        PsMuxer::flush(self)
    }
}
