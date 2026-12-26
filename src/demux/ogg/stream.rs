//! One logical stream of an Ogg file: what it holds, its packets, and where
//! their sound belongs.

use bytes::Bytes;

use super::page::{Page, CONTINUED, LAST};
use crate::audio::MAX_JITTER;
use crate::codec::flac::{frame, metadata};
use crate::codec::opus::OpusHead;
use crate::codec::vorbis;
use crate::demux::{flac, SkippedKind};
use crate::media::{Codec, TrackKind};
use crate::mux::mp4::opus;
use crate::Error;

/// Reads the first packet of a stream: its codec, or what is not carried. The
/// kind is `None` for something that is only about the other streams.
fn identify(packet: &[u8]) -> Result<Codec, (Option<SkippedKind>, String)> {
    use SkippedKind::{Audio, Other, Video};
    let known: &[(&[u8], Option<SkippedKind>, &str)] = &[
        (b"\x80theora", Some(Video), "theora"),
        (b"OVP80", Some(Video), "vp8"),
        (b"BBCD", Some(Video), "dirac"),
        (b"\x80daala", Some(Video), "daala"),
        (b"Speex   ", Some(Audio), "speex"),
        (b"CELT    ", Some(Audio), "celt"),
        (b"PCM     ", Some(Audio), "pcm"),
        (b"\x80kate", Some(Other), "kate"),
        (b"CMML", Some(Other), "cmml"),
        (b"\x01text", Some(Other), "text"),
        (b"fishead\0", None, "skeleton"),
    ];
    if packet.starts_with(b"OpusHead") {
        return Ok(Codec::Opus);
    }
    if vorbis::is_header(packet, 0) {
        return Ok(Codec::Vorbis);
    }
    if packet.starts_with(FLAC_MARK) || packet == metadata::MARKER {
        return Ok(Codec::Flac);
    }
    for (mark, kind, name) in known {
        if packet.starts_with(mark) {
            return Err((*kind, (*name).into()));
        }
    }
    // An old Windows program put AVI's formats into Ogg: eight bytes for the
    // kind, then four letters for the format.
    let format = String::from_utf8_lossy(packet.get(9..13).unwrap_or_default()).into_owned();
    Err(match packet.get(..6) {
        Some(b"\x01video") => (Some(Video), format),
        Some(b"\x01audio") => (Some(Audio), format!("0x{format}")),
        _ => (Some(Other), "unknown".into()),
    })
}

/// The start of a FLAC stream's first packet. Two bytes for the mapping's version
/// and two for the number of further header packets follow, then what a FLAC file
/// starts with. The oldest files have only that, and its marker alone in the first
/// packet.
pub(crate) const FLAC_MARK: &[u8; 5] = b"\x7fFLAC";

/// The start of an Opus stream's second packet, in front of the comments.
pub(crate) const OPUS_TAGS: &[u8; 8] = b"OpusTags";

/// What a track needs to know about a stream it is played from.
#[derive(Clone)]
pub(super) struct Setup {
    pub(super) codec: Codec,
    pub(super) kind: TrackKind,
    pub(super) extra_data: Vec<u8>,
    /// Samples at the start that are not meant to be heard, although granule
    /// positions count them.
    pub(super) skip: i64,
    /// What the stream says about itself: for FLAC all of its metadata, for the
    /// others the comments.
    pub(super) about: Bytes,
}

impl Setup {
    /// From all header packets.
    fn read(codec: Codec, headers: &[Bytes]) -> Result<Self, Error> {
        let (sample_rate, channels, skip, extra_data, about) = match codec {
            Codec::Opus => {
                let head = OpusHead::parse(&headers[0])?;
                let about = headers.get(1).filter(|tags| tags.starts_with(OPUS_TAGS));
                let about = about.map_or(Bytes::new(), |tags| tags.slice(OPUS_TAGS.len()..));
                (opus::RATE, head.channels, head.pre_skip.into(), head.to_bytes(), about)
            }
            Codec::Vorbis => {
                let info = vorbis::Info::parse(&headers[0])?;
                let [first, second, third] = headers else {
                    return Err(Error::Demux("a header is missing".into()));
                };
                let setup = vorbis::join_headers([first, second, third]);
                // Behind the packet's kind and `vorbis`.
                (info.sample_rate, info.channels, 0, setup, second.slice(second.len().min(7)..))
            }
            _ => {
                let data = flac_metadata(headers);
                let info = metadata::read(&data)?.stream_info;
                let setup = flac::setup_data(&info, flac::speaker_mask(&data));
                (info.sample_rate, info.channels, 0, setup, data.into())
            }
        };
        if sample_rate == 0 || channels == 0 {
            return Err(Error::Demux("the stream has no sample rate or no channels".into()));
        }
        let kind = TrackKind::Audio { sample_rate, channels };
        Ok(Setup { codec, kind, extra_data, skip, about })
    }

    /// The rate that granule positions count at.
    pub(super) fn rate(&self) -> u32 {
        match self.kind {
            TrackKind::Audio { sample_rate, .. } => sample_rate,
            TrackKind::Video { .. } => 0,
        }
    }

    /// The header packets of a stream that follows another in the same file, as
    /// packets of the track. Decoders and the Ogg muxer take them.
    pub(super) fn packets(&self) -> Vec<Bytes> {
        match vorbis::split_headers(&self.extra_data) {
            Some(headers) if self.codec == Codec::Vorbis => {
                headers.map(Bytes::copy_from_slice).to_vec()
            }
            _ => vec![Bytes::copy_from_slice(&self.extra_data)],
        }
    }
}

/// What a FLAC file has in front of its frames.
fn flac_metadata(headers: &[Bytes]) -> Vec<u8> {
    let first = &headers[0][..];
    let first = first.strip_prefix(FLAC_MARK).and_then(|rest| rest.get(4..)).unwrap_or(first);
    let first = first.strip_prefix(metadata::MARKER).unwrap_or(first);
    let mut data = metadata::MARKER.to_vec();
    let mut last = data.len();
    for block in std::iter::once(first).chain(headers[1..].iter().map(|header| &header[..])) {
        if !block.is_empty() {
            last = data.len();
            data.extend_from_slice(block);
        }
    }
    // Not all files mark their last block as such.
    if let Some(kind) = data.get_mut(last) {
        *kind |= 0x80;
    }
    data
}

/// How long the packets of a stream are.
pub(crate) enum Lengths {
    Opus,
    Flac,
    /// With the size of the block before.
    Vorbis(vorbis::Blocks, Option<u32>),
}

impl Lengths {
    pub(crate) fn new(codec: Codec, setup: &[u8]) -> Result<Self, Error> {
        Ok(match codec {
            Codec::Opus => Lengths::Opus,
            Codec::Vorbis => Lengths::Vorbis(vorbis::Blocks::parse(setup)?, None),
            _ => Lengths::Flac,
        })
    }

    /// Samples in the next packet. `None` if it is not sound, or damaged.
    pub(crate) fn next(&mut self, packet: &[u8]) -> Option<u32> {
        match self {
            Lengths::Opus => opus::packet_duration(packet),
            Lengths::Flac => frame::parse_header(packet).ok().map(|header| header.block_size),
            Lengths::Vorbis(blocks, before) => {
                let size = blocks.size(packet)?;
                Some((before.replace(size).unwrap_or(size) + size) / 4)
            }
        }
    }

    /// The next packet does not follow the one before. Returns whether that makes
    /// a difference to its length.
    pub(crate) fn note_gap(&mut self) -> bool {
        match self {
            Lengths::Vorbis(_, before) => {
                *before = None;
                true
            }
            _ => false,
        }
    }
}

/// A stream's packets on the way out of its pages.
#[derive(Default)]
struct Packets {
    /// The start of a packet that goes on on the next page.
    open: Option<Vec<u8>>,
    /// The number of the page that is to come.
    next: Option<u32>,
}

impl Packets {
    /// The packets that end on `page` and are whole.
    fn take(&mut self, page: &Page) -> Vec<Bytes> {
        let is_next = self.next.is_none_or(|next| next == page.sequence);
        self.next = Some(page.sequence.wrapping_add(1));
        let mut open = self.open.take().filter(|_| is_next && page.has(CONTINUED));
        // The rest of a packet whose start is not here.
        let mut is_rest = open.is_none() && page.has(CONTINUED);
        let mut packets = Vec::new();
        for (part, ends) in page.parts() {
            if is_rest {
                is_rest = !ends;
                continue;
            }
            let packet = match open.take() {
                Some(mut start) => {
                    start.extend_from_slice(&part);
                    if !ends {
                        open = Some(start);
                        continue;
                    }
                    Bytes::from(start)
                }
                None if !ends => {
                    open = Some(part.to_vec());
                    continue;
                }
                None => part,
            };
            // Packets without a byte mean nothing in any of these formats.
            if !packet.is_empty() {
                packets.push(packet);
            }
        }
        self.open = open;
        packets
    }
}

/// A packet and where its sound starts, counted in samples as the stream's
/// granule positions are.
pub(super) struct Placed {
    pub(super) start: i64,
    pub(super) data: Bytes,
}

/// Where a stream's sound is.
pub(super) struct Sound {
    pub(super) setup: Setup,
    lengths: Lengths,
    start: Option<Start>,
    /// The end of the packets so far.
    position: i64,
    /// The end of what is heard, if the last page says that it is before
    /// `position`.
    end: Option<i64>,
    /// How long the last packet was that said so.
    usual: u32,
}

/// The start of a stream's first packet, and of the sound that is heard.
#[derive(Clone, Copy)]
pub(super) struct Start {
    pub(super) packets: i64,
    pub(super) heard: i64,
}

impl Sound {
    fn new(setup: Setup) -> Result<Self, Error> {
        Ok(Sound {
            lengths: Lengths::new(setup.codec, &setup.extra_data)?,
            setup,
            start: None,
            position: 0,
            end: None,
            usual: 0,
        })
    }

    /// `None` before the first packet.
    pub(super) fn start(&self) -> Option<Start> {
        self.start
    }

    /// The end of what is heard.
    pub(super) fn end(&self) -> i64 {
        self.end.unwrap_or(self.position)
    }

    /// Whether the last packets have more than what is heard.
    pub(super) fn is_trimmed(&self) -> bool {
        self.end.is_some()
    }

    /// Finds the places of the packets that end on `page`.
    ///
    /// They follow each other, and only the end of the last one is on the page.
    /// So sound that is missing is missing in front of the first.
    fn place(&mut self, packets: Vec<Bytes>, page: &Page) -> Vec<Placed> {
        let mut lengths = self.measure(&packets);
        let mut length = total(&lengths);
        let mut start = self.position;
        match (page.granule, self.start) {
            (_, None) if length == 0 => return Vec::new(),
            (granule, None) => {
                // The first block of Vorbis finishes nothing, and positions don't
                // count what this crate counts for it.
                let uncounted = match self.lengths {
                    Lengths::Vorbis(..) => lengths.iter().flatten().next().copied().unwrap_or(0),
                    _ => 0,
                };
                let counted = length - i64::from(uncounted);
                // A stream cut out of a longer one starts anywhere, and one that
                // starts below 0 has sound in front that is not meant to be
                // heard. But a page that is also the last one tells where the
                // sound ends.
                let from = match granule {
                    Some(end) if end >= counted || !page.has(LAST) => end - counted,
                    _ => 0,
                };
                start = from - i64::from(uncounted);
                self.start = Some(Start {
                    packets: start,
                    heard: from.max(0).saturating_add(self.setup.skip),
                });
            }
            (Some(end), Some(_)) => {
                let ahead = |length| end.saturating_sub(start.saturating_add(length));
                if ahead(length) > self.most_jitter() && self.lengths.note_gap() {
                    lengths = self.measure(&packets);
                    length = total(&lengths);
                }
                start = start.saturating_add(ahead(length).max(0));
            }
            (None, Some(_)) => {}
        }
        self.position = start.saturating_add(length);
        self.end = page.granule.filter(|&end| page.has(LAST) && end < self.position);

        let mut placed = Vec::with_capacity(packets.len());
        for (data, length) in packets.into_iter().zip(lengths) {
            if let Some(length) = length {
                placed.push(Placed { start, data });
                start = start.saturating_add(length.into());
            }
        }
        placed
    }

    /// The most that positions can be ahead of the count before readers of this
    /// crate's packets see a gap.
    fn most_jitter(&self) -> i64 {
        let rate = u128::from(self.setup.rate());
        (rate * MAX_JITTER.as_nanos() / 1_000_000_000) as i64
    }

    /// The lengths of packets, `None` for those that are not sound.
    fn measure(&mut self, packets: &[Bytes]) -> Vec<Option<u32>> {
        let is_vorbis = matches!(self.lengths, Lengths::Vorbis(..));
        packets
            .iter()
            .map(|packet| match self.lengths.next(packet) {
                Some(length) => {
                    self.usual = length;
                    Some(length)
                }
                // Decoders pass over these as well.
                None if is_vorbis => None,
                None => Some(self.usual),
            })
            .collect()
    }
}

fn total(lengths: &[Option<u32>]) -> i64 {
    lengths.iter().flatten().map(|&length| i64::from(length)).sum()
}

/// What is known about a stream.
pub(super) enum State {
    /// There may be more header packets.
    Headers(Codec, Vec<Bytes>),
    Sound(Box<Sound>),
    /// It can't be used, or not by this crate. The kind is `None` for something
    /// that is only about the other streams.
    Skipped(Option<SkippedKind>, String),
}

pub(super) struct Stream {
    pub(super) serial: u32,
    packets: Packets,
    pub(super) state: State,
}

impl Stream {
    /// From its first page.
    pub(super) fn new(page: &Page) -> Self {
        let mut stream = Stream {
            serial: page.serial,
            packets: Packets::default(),
            state: State::Skipped(Some(SkippedKind::Other), "empty".into()),
        };
        if let Some(first) = stream.packets.take(page).into_iter().next() {
            stream.state = match identify(&first) {
                Ok(codec) => State::Headers(codec, vec![first]),
                Err((kind, name)) => State::Skipped(kind, name),
            };
        }
        stream
    }

    /// The packets of sound that end on `page`.
    pub(super) fn take(&mut self, page: &Page) -> Vec<Placed> {
        if let State::Skipped(..) = self.state {
            return Vec::new();
        }
        let mut packets = Vec::new();
        for packet in self.packets.take(page) {
            if let State::Headers(codec, headers) = &mut self.state {
                let is_header = is_header(*codec, headers.len(), &packet);
                if is_header {
                    headers.push(packet.clone());
                }
                if !is_header || has_all_headers(*codec, headers) {
                    self.state = match Setup::read(*codec, headers).and_then(Sound::new) {
                        Ok(sound) => State::Sound(Box::new(sound)),
                        Err(error) => State::Skipped(
                            Some(SkippedKind::Audio),
                            format!("{} ({error})", codec.name()),
                        ),
                    };
                }
                if is_header {
                    continue;
                }
            }
            packets.push(packet);
        }
        match &mut self.state {
            State::Sound(sound) => sound.place(packets, page),
            _ => Vec::new(),
        }
    }
}

/// Whether `packet` is the header packet `number` of its stream, counted from 0.
fn is_header(codec: Codec, number: usize, packet: &[u8]) -> bool {
    match codec {
        Codec::Opus => number == 1 && packet.starts_with(b"OpusTags"),
        Codec::Vorbis => vorbis::is_header(packet, number),
        // Every frame starts with these bits, and no metadata block does.
        _ => packet[0] != 0xff,
    }
}

fn has_all_headers(codec: Codec, headers: &[Bytes]) -> bool {
    match codec {
        Codec::Opus => headers.len() == 2,
        Codec::Vorbis => headers.len() == 3,
        // 0 stands for a number that wasn't known.
        _ => match headers[0].strip_prefix(FLAC_MARK) {
            Some(&[_, _, high, low, ..]) => {
                let more = usize::from(u16::from_be_bytes([high, low]));
                more > 0 && headers.len() == 1 + more
            }
            _ => false,
        },
    }
}
