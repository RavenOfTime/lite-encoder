//! What DTS consists of in a stream: core frames, and extension substreams,
//! which come behind a core or stand alone.

use crate::codec::dts::{substream_length, CoreHeader, PacketInfo};

/// What the start of a core frame or an extension substream says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::demux) struct DtsHeader {
    pub(super) is_substream: bool,
    /// How long it is played, if it stands alone. 0 if that is not known.
    pub(super) samples: u32,
    /// In bytes.
    pub(super) length: usize,
    pub(super) sample_rate: u32,
    pub(super) channels: u8,
}

impl DtsHeader {
    /// Bytes enough to read it from, but for the samples of a substream.
    pub(super) const SIZE: usize = 20;
    /// More than any packet of a disc or a broadcast has.
    pub(super) const LARGEST: usize = 1 << 16;

    pub(super) fn parse(data: &[u8]) -> Option<Self> {
        let header = match CoreHeader::parse(data) {
            Some(core) => DtsHeader {
                is_substream: false,
                samples: core.samples,
                length: core.length,
                sample_rate: core.sample_rate,
                channels: core.channels()? + u8::from(core.lfe_spread > 0),
            },
            None => {
                let length = substream_length(data)?;
                let info = PacketInfo::read(data);
                DtsHeader {
                    is_substream: true,
                    samples: info.as_ref().map_or(0, |info| info.samples),
                    length,
                    sample_rate: info.as_ref().map_or(0, |info| info.sample_rate),
                    channels: info.as_ref().map_or(0, PacketInfo::channels),
                }
            }
        };
        (header.length <= Self::LARGEST).then_some(header)
    }

    /// Whether `other` can follow in the same track.
    pub(super) fn is_like(&self, other: &DtsHeader) -> bool {
        match (self.is_substream, other.is_substream) {
            (false, false) => {
                (self.sample_rate, self.channels) == (other.sample_rate, other.channels)
            }
            (true, true) => {
                self.sample_rate == other.sample_rate || self.samples == 0 || other.samples == 0
            }
            // Extensions belong to the core in front.
            (is_substream, _) => !is_substream,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_of_a_dvd() {
        // 5.1 channels at 48 kHz with 754.5 kbit/s, as every DVD has it.
        let mut head = vec![0x7f, 0xfe, 0x80, 0x01, 0xfc, 0x3c, 0x3f, 0xf2, 0x75, 0xe0, 0x04, 0x00];
        head.resize(20, 0);
        let header = DtsHeader::parse(&head).unwrap();
        assert_eq!((header.samples, header.length, header.sample_rate), (512, 1024, 48000));
        assert!(!header.is_substream);
        assert_eq!(DtsHeader::parse(&head[..10]), None);
        assert_eq!(DtsHeader::parse(&[0; 20]), None);
    }
}
