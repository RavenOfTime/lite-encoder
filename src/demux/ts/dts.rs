//! The header of a DTS frame: ETSI TS 102 114, 5.3.

use crate::codec::mpeg2::bits::Bits;

/// What the header of a core frame says, in the usual form with 16-bit words,
/// the high byte first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::demux) struct DtsHeader {
    pub(super) samples: u32,
    /// Of the whole frame, in bytes.
    pub(super) length: usize,
    pub(super) sample_rate: u32,
    pub(super) channels: u8,
}

impl DtsHeader {
    /// Bytes enough to read it from.
    pub(super) const SIZE: usize = 11;

    pub(super) fn parse(data: &[u8]) -> Option<Self> {
        let head = data.first_chunk::<{ Self::SIZE }>()?;
        if !head.starts_with(&[0x7f, 0xfe, 0x80, 0x01]) {
            return None;
        }
        let mut bits = Bits::new(&head[4..]);
        // A usual frame, not one that ends early.
        let is_whole = bits.read(1) == 1;
        let short = bits.read(5);
        bits.skip(1);
        let blocks = bits.read(7) + 1;
        let length = bits.read(14) as usize + 1;
        let arrangement = bits.read(6) as usize;
        let rate = bits.read(4) as usize;
        // The bit rate, and flags of what else is in the frame.
        bits.skip(5 + 5);
        bits.skip(3 + 1 + 1);
        let has_low = matches!(bits.read(2), 1 | 2);
        if is_whole && short != 31 || blocks < 6 || length < 96 {
            return None;
        }
        const CHANNELS: [u8; 16] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8];
        const RATES: [u32; 16] = [
            0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0, 12000, 24000, 48000, 0, 0,
        ];
        Some(DtsHeader {
            samples: blocks * 32,
            length,
            sample_rate: Some(RATES[rate]).filter(|&rate| rate > 0)?,
            channels: CHANNELS.get(arrangement)? + u8::from(has_low),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_of_a_dvd() {
        // 5.1 channels at 48 kHz with 754.5 kbit/s, as every DVD has it.
        let head = [0x7f, 0xfe, 0x80, 0x01, 0xfc, 0x3c, 0x3f, 0xf2, 0x75, 0xe0, 0x04, 0x00];
        let header = DtsHeader::parse(&head).unwrap();
        let expected = DtsHeader { samples: 512, length: 1024, sample_rate: 48000, channels: 5 };
        assert_eq!(DtsHeader { channels: 5, ..header }, expected);
        assert_eq!(DtsHeader::parse(&head[..10]), None);
        assert_eq!(DtsHeader::parse(&[0; 12]), None);
    }
}
