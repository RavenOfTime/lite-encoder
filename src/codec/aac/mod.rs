//! AAC-LC: [`decoder`], [`encoder`], the headers of bare files ([`adts`]), and
//! here the setup data, `AudioSpecificConfig`.
//!
//! MP4 stores AAC's setup inside an `esds` box and Matroska in
//! `CodecPrivate`; both carry the same ISO/IEC 14496-3 `AudioSpecificConfig`
//! bytes. What this module reads from them is the core sample rate, channel
//! count and packet duration, which MP4's sample table and timescale need.

use crate::Error;

pub mod adts;
pub mod decoder;
pub mod encoder;

pub use decoder::{output_format, AacDecoder, AudioBlock};

/// Sample rates indexed by the 4-bit samplingFrequencyIndex.
pub(crate) const SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioSpecificConfig {
    /// The audio object type of the core, 2 for AAC-LC. High-efficiency AAC has that
    /// core too, whatever type it has itself.
    pub object_type: u32,
    /// The core rate in Hz. High-efficiency AAC plays at twice this.
    pub sample_rate: u32,
    /// `None` when the stream describes its own channel layout.
    pub channels: Option<u8>,
    /// Samples in one packet at `sample_rate`: 1024, or 960.
    pub samples_per_packet: u32,
}

struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn read_bits(&mut self, count: u32) -> Result<u32, Error> {
        let mut value = 0u32;
        for _ in 0..count {
            let byte_index = self.bit / 8;
            let shift = 7 - (self.bit % 8);
            let Some(&byte) = self.data.get(byte_index) else {
                return Err(Error::Demux("truncated AudioSpecificConfig".into()));
            };
            value = (value << 1) | u32::from((byte >> shift) & 1);
            self.bit += 1;
        }
        Ok(value)
    }
}

fn read_object_type(r: &mut BitReader<'_>) -> Result<u32, Error> {
    let value = r.read_bits(5)?;
    Ok(if value == 31 {
        32 + r.read_bits(6)?
    } else {
        value
    })
}

fn read_sample_rate(r: &mut BitReader<'_>) -> Result<u32, Error> {
    let index = r.read_bits(4)?;
    match index {
        13 | 14 => Err(Error::Demux(
            "reserved AudioSpecificConfig sample rate index".into(),
        )),
        15 => r.read_bits(24),
        _ => Ok(SAMPLE_RATES[index as usize]),
    }
}

impl AudioSpecificConfig {
    pub fn parse(data: &[u8]) -> Result<Self, Error> {
        let mut r = BitReader { data, bit: 0 };
        let object_type = read_object_type(&mut r)?;
        let sample_rate = read_sample_rate(&mut r)?;
        let channels = match r.read_bits(4)? {
            0 => None,
            7 => Some(8),
            n @ 1..=6 => Some(n as u8),
            _ => {
                return Err(Error::Demux(
                    "reserved AudioSpecificConfig channel configuration".into(),
                ))
            }
        };

        // High-efficiency AAC (SBR/PS) carries a second rate and object type
        // after the core fields. The core rate stays the one parsed above.
        let effective_type = if object_type == 5 || object_type == 29 {
            let _extension_rate = read_sample_rate(&mut r)?;
            read_object_type(&mut r)?
        } else {
            object_type
        };

        let samples_per_packet = if matches!(effective_type, 1 | 2 | 3 | 4 | 6 | 7) {
            if r.read_bits(1)? == 1 {
                960
            } else {
                1024
            }
        } else {
            1024
        };

        Ok(AudioSpecificConfig {
            object_type: effective_type,
            sample_rate,
            channels,
            samples_per_packet,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_common_configs() {
        assert_eq!(
            AudioSpecificConfig::parse(&[0x12, 0x10, 0x56, 0xe5, 0x00]).unwrap(),
            AudioSpecificConfig {
                object_type: 2,
                sample_rate: 44100,
                channels: Some(2),
                samples_per_packet: 1024,
            }
        );
        assert_eq!(
            AudioSpecificConfig::parse(&[0x11, 0x88, 0x56, 0xe5, 0x00]).unwrap(),
            AudioSpecificConfig {
                object_type: 2,
                sample_rate: 48000,
                channels: Some(1),
                samples_per_packet: 1024,
            }
        );
    }

    #[test]
    fn parses_an_extended_sample_rate() {
        // Object type 2, rate index 15 with 44100 in 24 bits, 2 channels,
        // 1024-sample flag clear.
        let mut bits = Vec::new();
        let mut push = |value: u32, count: u32| {
            for i in (0..count).rev() {
                bits.push(((value >> i) & 1) as u8);
            }
        };
        push(2, 5);
        push(15, 4);
        push(44100, 24);
        push(2, 4);
        push(0, 1);
        let mut bytes = Vec::new();
        for chunk in bits.chunks(8) {
            let mut b = 0u8;
            for (i, &bit) in chunk.iter().enumerate() {
                b |= bit << (7 - i);
            }
            bytes.push(b);
        }
        let config = AudioSpecificConfig::parse(&bytes).unwrap();
        assert_eq!(config.sample_rate, 44100);
        assert_eq!(config.channels, Some(2));
        assert_eq!(config.samples_per_packet, 1024);
    }

    #[test]
    fn parses_object_type_five_and_the_960_flag() {
        // Object type 5 (5 bits), core rate 44100 (4 bits), 2 channels,
        // extension rate 48000 (4 bits), object type 2 (5 bits), 960 flag set.
        let mut bits = Vec::new();
        let mut push = |value: u32, count: u32| {
            for i in (0..count).rev() {
                bits.push(((value >> i) & 1) as u8);
            }
        };
        push(5, 5);
        push(4, 4);
        push(2, 4);
        push(3, 4);
        push(2, 5);
        push(1, 1);
        let mut bytes = Vec::new();
        for chunk in bits.chunks(8) {
            let mut b = 0u8;
            for (i, &bit) in chunk.iter().enumerate() {
                b |= bit << (7 - i);
            }
            bytes.push(b);
        }
        let config = AudioSpecificConfig::parse(&bytes).unwrap();
        assert_eq!(config.sample_rate, 44100);
        assert_eq!(config.channels, Some(2));
        assert_eq!(config.samples_per_packet, 960);
    }

    #[test]
    fn rejects_truncated_or_reserved_data() {
        assert!(AudioSpecificConfig::parse(&[]).is_err());
        assert!(AudioSpecificConfig::parse(&[0x12]).is_err());
        // Rate index 13 is reserved: bits 5..9 = 1101.
        assert!(AudioSpecificConfig::parse(&[0x16, 0x90, 0x56, 0xe5, 0x00]).is_err());
        // Channel configuration 8 is reserved: bits 9..13 = 1000.
        assert!(AudioSpecificConfig::parse(&[0x12, 0x40, 0x56, 0xe5, 0x00]).is_err());
    }

    #[test]
    fn parses_the_960_sample_flag() {
        // Object type 2, 44100 Hz, 2 channels, 960 flag set.
        assert_eq!(
            AudioSpecificConfig::parse(&[0x12, 0x14, 0x56, 0xe5, 0x00]).unwrap(),
            AudioSpecificConfig {
                object_type: 2,
                sample_rate: 44100,
                channels: Some(2),
                samples_per_packet: 960,
            }
        );
    }
}
