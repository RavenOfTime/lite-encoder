//! What a packet says about its sound, without decoding it.

use super::header::{FrameHeader, StreamType};
use crate::audio::Speaker;

/// The sound of a whole packet, by the headers of its frames.
#[derive(Debug, Clone, PartialEq)]
pub struct PacketInfo {
    /// Whether it needs a decoder for E-AC-3. An AC-3 frame can have dependent
    /// frames of E-AC-3 behind it.
    pub enhanced: bool,
    pub sample_rate: u32,
    /// Of each channel.
    pub samples: u32,
    /// Those that [`Ac3Decoder`](super::Ac3Decoder) has sound for, in the
    /// order of the bits in a WAV speaker mask.
    pub speakers: Vec<Speaker>,
}

impl PacketInfo {
    /// `None` if `packet` does not start with a frame that stands alone.
    pub fn read(packet: &[u8]) -> Option<PacketInfo> {
        let mut all = headers(packet);
        let first = all.next().filter(FrameHeader::starts_packet)?;
        let mut info = PacketInfo {
            enhanced: first.enhanced,
            sample_rate: first.sample_rate,
            samples: first.samples(),
            speakers: first.speakers().unwrap_or_default(),
        };
        let mut ours = true;
        for header in all {
            info.enhanced |= header.enhanced;
            if header.stream_type == StreamType::Independent {
                ours = header.starts_packet();
            }
            if !ours {
                continue;
            }
            if header.stream_type == StreamType::Independent {
                info.samples += header.samples();
            }
            info.speakers.extend(header.speakers().unwrap_or_default());
        }
        info.speakers.sort_by_key(|&speaker| speaker as u32);
        info.speakers.dedup();
        Some(info)
    }

    /// How many channels a decoder gives.
    pub fn channels(&self) -> u8 {
        self.speakers.len() as u8
    }
}

/// The headers of the frames in a packet. The last frame may be cut short.
pub fn headers(packet: &[u8]) -> impl Iterator<Item = FrameHeader> + '_ {
    let mut rest = packet;
    std::iter::from_fn(move || {
        let header = FrameHeader::parse(rest)?;
        rest = rest.get(header.length..).unwrap_or_default();
        Some(header)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::Speaker::*;

    /// A frame of E-AC-3 with 32 bytes, one block and nothing in it: `kind` is
    /// the type and number of its stream, `map` the channels it says it has.
    fn frame(kind: u8, mode: u8, map: Option<u16>) -> Vec<u8> {
        let mut frame = vec![0x0b, 0x77, kind, 15, mode, 16 << 3 | 7];
        // The last bits of `dialnorm`, no `compr`, and `chanmape`.
        let map = map.map_or(0, |map| 1 << 20 | u32::from(map) << 4);
        frame.extend_from_slice(&(0xc0_0000 | map).to_be_bytes()[1..]);
        frame.resize(32, 0);
        frame
    }

    #[test]
    fn all_frames_count() {
        let main = frame(0, 0x0f, None);
        let info = PacketInfo::read(&main).unwrap();
        assert_eq!((info.samples, info.sample_rate, info.enhanced), (256, 48_000, true));
        let side = [FrontLeft, FrontRight, FrontCentre, LowFrequency, SideLeft, SideRight];
        assert_eq!(info.speakers, side);

        // Two channels at the back and new ones at the sides, then another
        // programme with channels of its own, and all of it again.
        let more = frame(0x40, 0x0c, Some(0x1a00));
        let other = [frame(0x08, 0x0f, None), frame(0x40, 0x02, Some(0x0100))].concat();
        let packet = [&main[..], &more, &other].concat().repeat(2);
        let info = PacketInfo::read(&packet).unwrap();
        assert_eq!((info.samples, info.channels()), (512, 8));
        assert_eq!(info.speakers[4..], [BackLeft, BackRight, SideLeft, SideRight]);
        assert_eq!(headers(&packet).count(), 8);

        assert_eq!(PacketInfo::read(&more), None);
        assert_eq!(PacketInfo::read(&main[..7]), None);
    }
}
