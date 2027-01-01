//! How much sound a compressed packet holds, without decoding it.

use crate::codec::aac::{self, AudioSpecificConfig};
use crate::codec::ac3::PacketInfo;
use crate::codec::dts;
use crate::codec::flac::frame;
use crate::codec::mp3::FrameHeader;
use crate::codec::opus::OpusHead;
use crate::codec::vorbis;
use crate::demux::ogg::is_setup;
use crate::media::{Carried, Codec, Packet, Track, TrackKind};
use crate::mux::mp4::opus;

use super::SampleClock;

/// Samples per channel in a packet of `track`, from its first bytes or the
/// track's setup data. `None` when neither says, as in a damaged packet.
///
/// How much a packet of Vorbis finishes depends on the one before as well. This
/// is what it does behind a packet with a block of the same size;
/// [`PacketCounter`] knows it exactly.
pub fn packet_frames(track: &Track, packet: &[u8]) -> Option<u32> {
    match track.codec {
        Codec::Aac => {
            let config = AudioSpecificConfig::parse(&track.extra_data).ok()?;
            // HE-AAC is decoded to twice the rate that its setup data starts with.
            let is_double = decoded_rate(track) == config.sample_rate.saturating_mul(2);
            Some(config.samples_per_packet << u32::from(is_double))
        }
        _ if is_setup(track.codec, packet) => Some(0),
        Codec::Opus => opus::packet_duration(packet),
        Codec::Vorbis => vorbis_blocks(&track.extra_data)?.size(packet).map(|size| size / 2),
        Codec::Mp3 | Codec::Mp2 => FrameHeader::parse(packet).map(|header| header.samples),
        Codec::Ac3 | Codec::Eac3 => PacketInfo::read(packet).map(|info| info.samples),
        Codec::Flac => frame::parse_header(packet).ok().map(|header| header.block_size),
        Codec::Alac => alac_frames(track, packet),
        Codec::Carried(codec) => carried_frames(codec, track, packet),
        codec => {
            let TrackKind::Audio { channels, .. } = track.kind else {
                return None;
            };
            let width = codec.sample_bytes()? * usize::from(channels);
            u32::try_from(packet.len().checked_div(width)?).ok()
        }
    }
}

/// Gives an AAC track the rate and the channels that it has once it is decoded. For
/// HE-AAC, setup data and containers often have those of its core only.
pub(crate) fn hear_aac(track: &mut Track, first_packet: &[u8]) {
    if track.codec == Codec::Aac {
        if let Some((sample_rate, channels)) = aac::output_format(&track.extra_data, first_packet) {
            track.kind = TrackKind::Audio { sample_rate, channels };
        }
    }
}

/// What all packets have but those that say another number themselves, which is
/// the last.
fn alac_frames(track: &Track, packet: &[u8]) -> Option<u32> {
    let start = u64::from_be_bytes(*packet.first_chunk()?);
    let states_length = start >> 44 & 1 == 1;
    let usual = track.extra_data.first_chunk().copied().map(u32::from_be_bytes);
    if states_length { Some((start >> 9) as u32) } else { usual }
}

/// The same for codecs that are only copied.
fn carried_frames(codec: Carried, track: &Track, packet: &[u8]) -> Option<u32> {
    match codec {
        Carried::Dts => match dts::PacketInfo::read(packet) {
            // Some files have the rate of the core, and not that of all of it.
            Some(info) => {
                let samples = u64::from(info.samples) * u64::from(decoded_rate(track));
                Some((samples / u64::from(info.sample_rate)) as u32)
            }
            // Cut short, but this much is still there. ETSI TS 102 114, 5.3.1:
            // blocks of 32 samples, less one.
            None if packet.starts_with(&[0x7f, 0xfe, 0x80, 0x01]) => {
                let (first, second) = (*packet.get(4)?, *packet.get(5)?);
                Some(((u32::from(first) & 1) << 6 | u32::from(second) >> 2) * 32 + 32)
            }
            None => None,
        },
        // An access unit takes 1/1200 s at 48 kHz, and at twice and four times
        // that. At 44.1 kHz it has as many samples.
        Carried::TrueHd => Some(match decoded_rate(track) {
            0..=48_000 => 40,
            48_001..=96_000 => 80,
            _ => 160,
        }),
        _ => None,
    }
}

/// The block sizes in a Vorbis track's setup data. Reading all of it for every
/// packet would take longer than decoding, so the last one is kept.
fn vorbis_blocks(setup: &[u8]) -> Option<vorbis::Blocks> {
    type Kept = Option<(Vec<u8>, Option<vorbis::Blocks>)>;
    thread_local! {
        static LAST: std::cell::RefCell<Kept> = const { std::cell::RefCell::new(None) };
    }
    LAST.with_borrow_mut(|last| match last {
        Some((of, blocks)) if of == setup => blocks.clone(),
        _ => {
            let blocks = vorbis::Blocks::parse(setup).ok();
            *last = Some((setup.to_vec(), blocks.clone()));
            blocks
        }
    })
}

/// The rate at which a decoder gives the samples of `track`: 0 for video.
pub fn decoded_rate(track: &Track) -> u32 {
    match track.kind {
        // Whatever rate the sound had before it was encoded.
        TrackKind::Audio { .. } if track.codec == Codec::Opus => opus::RATE,
        TrackKind::Audio { sample_rate, .. } => sample_rate,
        TrackKind::Video { .. } => 0,
    }
}

/// Counts the samples in the packets of one track, without decoding them.
#[derive(Debug, Clone)]
pub struct PacketCounter {
    clock: SampleClock,
    /// How long the last packet was that said so.
    usual: u32,
    /// Samples that are still to come and don't count, because a later part of
    /// an Ogg file starts with them.
    skip: u32,
    vorbis: Option<VorbisCounter>,
}

/// What the length of a Vorbis packet depends on.
#[derive(Debug, Clone)]
struct VorbisCounter {
    /// `None` if the setup data is damaged.
    blocks: Option<vorbis::Blocks>,
    /// The size of the block before.
    before: Option<u32>,
    /// The length of the first packet, while there is no other.
    lead_in: Option<u32>,
    /// Then the first packet counts nothing.
    is_later_part: bool,
    /// The first header of a later part, until the last one comes.
    identification: Vec<u8>,
}

impl PacketCounter {
    /// Starts with the first packet of `track`.
    pub fn new(track: &Track, first: &Packet) -> Self {
        let mut counter = PacketCounter {
            clock: SampleClock::new(decoded_rate(track), first.pts),
            usual: 0,
            skip: 0,
            vorbis: (track.codec == Codec::Vorbis).then(|| VorbisCounter {
                blocks: vorbis_blocks(&track.extra_data),
                before: None,
                lead_in: None,
                is_later_part: false,
                identification: Vec::new(),
            }),
        };
        counter.add(track, first);
        counter
    }

    /// Count the next packet.
    pub fn add(&mut self, track: &Track, packet: &Packet) {
        if is_setup(track.codec, &packet.data) {
            self.start_part(track, packet);
            return;
        }
        let length = match &mut self.vorbis {
            Some(vorbis) => {
                if let Some(length) = vorbis.lead_in.take() {
                    let length = vorbis::lead_in(&self.clock, length.into(), packet.pts);
                    self.clock = SampleClock::new(decoded_rate(track), self.clock.time(0));
                    self.clock.advance(length);
                }
                vorbis.next(&packet.data)
            }
            None => packet_frames(track, &packet.data),
        };
        self.usual = length.unwrap_or(self.usual);
        let skipped = self.skip.min(self.usual);
        self.skip -= skipped;
        self.clock.take(packet.pts, u64::from(self.usual - skipped));
    }

    /// Setup data in front of a later part: its sound starts at this very time.
    fn start_part(&mut self, track: &Track, packet: &Packet) {
        let mut clock = SampleClock::new(decoded_rate(track), self.clock.time(0));
        clock.advance(u64::try_from(self.clock.sample_at(packet.pts)).unwrap_or(0));
        self.clock = clock;
        if let Some(vorbis) = &mut self.vorbis {
            if vorbis::is_header(&packet.data, 0) {
                vorbis.identification = packet.data.to_vec();
            } else if vorbis::is_header(&packet.data, 2) {
                let headers = (&vorbis.identification[..], &packet.data[..]);
                vorbis.blocks = vorbis::Blocks::from_headers(headers.0, headers.1).ok();
                vorbis.before = None;
                vorbis.is_later_part = true;
            }
        } else if let Ok(head) = OpusHead::parse(&packet.data) {
            self.skip = head.pre_skip.into();
        }
    }

    /// The count so far, from the time of the first packet.
    pub fn clock(&self) -> &SampleClock {
        &self.clock
    }
}

impl VorbisCounter {
    fn next(&mut self, packet: &[u8]) -> Option<u32> {
        let size = self.blocks.as_ref()?.size(packet)?;
        let Some(before) = self.before.replace(size) else {
            if self.is_later_part {
                return Some(0);
            }
            self.lead_in = Some(size / 2);
            return self.lead_in;
        };
        Some((before + size) / 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::format::SampleFormat;
    use crate::media::TrackId;

    fn track(codec: Codec, extra_data: &[u8]) -> Track {
        Track {
            id: TrackId(1),
            codec,
            kind: TrackKind::Audio {
                sample_rate: 48_000,
                channels: 2,
            },
            extra_data: extra_data.to_vec(),
        }
    }

    #[test]
    fn every_codec_says_how_long_a_packet_is() {
        let frames = |codec, extra: &[u8], packet: &[u8]| {
            packet_frames(&track(codec, extra), packet)
        };
        assert_eq!(frames(Codec::Aac, &[0x11, 0x90], &[]), Some(1024));
        assert_eq!(frames(Codec::Aac, &[0x11, 0x94], &[]), Some(960));
        assert_eq!(frames(Codec::Aac, &[], &[]), None);
        // One 20 ms CELT frame.
        assert_eq!(frames(Codec::Opus, &[], &[0xfc, 0]), Some(960));
        assert_eq!(frames(Codec::Mp3, &[], &[0xff, 0xfb, 0x90, 0x64]), Some(1152));
        assert_eq!(frames(Codec::Mp3, &[], &[0xff, 0xf3, 0x90, 0x64]), Some(576));
        assert_eq!(frames(Codec::Mp2, &[], &[0xff, 0xff, 0x40, 0]), Some(384));
        assert_eq!(frames(Codec::Mp3, &[], &[0; 4]), None);
        let mut header = Vec::new();
        let channels = frame::ChannelAssignment::Independent(2);
        frame::write_header(7, 4096, 48_000, channels, 16, &mut header);
        assert_eq!(frames(Codec::Flac, &[], &header), Some(4096));
        assert_eq!(frames(Codec::Pcm(SampleFormat::S24), &[], &[0; 60]), Some(10));
        assert_eq!(frames(Codec::Vorbis, &[], &[0; 60]), None);
    }
    #[test]
    fn a_damaged_packet_counts_as_long_as_the_one_before() {
        let track = track(Codec::Opus, &[]);
        let packet = |ms, data: &'static [u8]| Packet {
            track: TrackId(1),
            pts: std::time::Duration::from_millis(ms),
            keyframe: true,
            data: bytes::Bytes::from_static(data),
        };
        let mut counter = PacketCounter::new(&track, &packet(0, &[0xfc, 0]));
        // 20 ms at a time, and one without a single byte.
        counter.add(&track, &packet(20, &[]));
        counter.add(&track, &packet(40, &[0xfc, 0]));
        assert_eq!(counter.clock().count(), 3 * 960);
        assert_eq!(decoded_rate(&track), 48_000);
    }
}
