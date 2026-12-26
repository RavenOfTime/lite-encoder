//! How much sound a compressed packet holds, without decoding it.

use crate::codec::aac::AudioSpecificConfig;
use crate::codec::flac::frame;
use crate::codec::mp3::FrameHeader;
use crate::media::{Codec, Packet, Track, TrackKind};
use crate::mux::mp4::opus;

use super::SampleClock;

/// Samples per channel in a packet of `track`, from its first bytes or the
/// track's setup data. `None` when neither says, as in a damaged packet.
pub fn packet_frames(track: &Track, packet: &[u8]) -> Option<u32> {
    match track.codec {
        Codec::Aac => AudioSpecificConfig::parse(&track.extra_data)
            .ok()
            .map(|config| config.samples_per_packet),
        Codec::Opus => opus::packet_duration(packet),
        Codec::Mp3 | Codec::Mp2 => FrameHeader::parse(packet).map(|header| header.samples),
        Codec::Flac => frame::parse_header(packet).ok().map(|header| header.block_size),
        Codec::Pcm(format) => {
            let TrackKind::Audio { channels, .. } = track.kind else {
                return None;
            };
            let width = format.bytes() * usize::from(channels);
            u32::try_from(packet.len().checked_div(width)?).ok()
        }
        _ => None,
    }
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
}

impl PacketCounter {
    /// Starts with the first packet of `track`.
    pub fn new(track: &Track, first: &Packet) -> Self {
        let mut counter = PacketCounter {
            clock: SampleClock::new(decoded_rate(track), first.pts),
            usual: 0,
        };
        counter.add(track, first);
        counter
    }

    /// Count the next packet.
    pub fn add(&mut self, track: &Track, packet: &Packet) {
        self.usual = packet_frames(track, &packet.data).unwrap_or(self.usual);
        self.clock.take(packet.pts, u64::from(self.usual));
    }

    /// The count so far, from the time of the first packet.
    pub fn clock(&self) -> &SampleClock {
        &self.clock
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
