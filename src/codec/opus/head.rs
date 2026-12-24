//! The `OpusHead` setup data (RFC 7845, section 5.1): Ogg's identification
//! header, which Matroska and WebM keep in `CodecPrivate`.

use super::damaged;
use crate::Error;

const MAGIC: &[u8; 8] = b"OpusHead";
/// The mapping table entry of an output channel that stays silent.
pub(crate) const SILENT: u8 = 255;

/// How a stream's channels are coded, and what a player does with them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusHead {
    /// 1 for every stream there is. The top four bits are the major version.
    pub version: u8,
    /// Output channels.
    pub channels: u8,
    /// Samples per channel at 48 kHz to drop from the start.
    pub pre_skip: u16,
    /// The rate of the sound before it was encoded, 0 if unknown. Decoding is
    /// always at 48 kHz.
    pub input_sample_rate: u32,
    /// Gain to apply to the output, in 1/256 dB.
    pub output_gain: i16,
    /// 0: mono or stereo; 1: one of eight surround layouts; 255: channels
    /// without a meaning.
    pub mapping_family: u8,
    /// Opus streams in each packet.
    pub streams: u8,
    /// How many of them, from the first, carry two channels.
    pub coupled_streams: u8,
    /// The decoded channel each output channel plays: those of the coupled
    /// streams first, two each, then one for each other stream. 255 is silence.
    pub mapping: Vec<u8>,
}

impl OpusHead {
    pub fn parse(extra_data: &[u8]) -> Result<Self, Error> {
        if extra_data.len() < 19 || &extra_data[..8] != MAGIC {
            return Err(damaged("setup data is not an OpusHead"));
        }
        let version = extra_data[8];
        if version >> 4 != 0 {
            return Err(damaged(&format!("setup data has unknown version {version}")));
        }
        let channels = extra_data[9];
        let mapping_family = extra_data[18];
        let allowed = match mapping_family {
            0 => 1..=2,
            1 => 1..=8,
            255 => 1..=255,
            other => {
                return Err(damaged(&format!("channel mapping family {other} is unknown")));
            }
        };
        if !allowed.contains(&channels) {
            return Err(damaged(&format!(
                "channel mapping family {mapping_family} cannot have {channels} channels"
            )));
        }
        // Family 0 leaves the table out: one stream, coupled if stereo.
        let (streams, coupled_streams, mapping) = if mapping_family == 0 {
            (1, channels - 1, (0..channels).collect())
        } else {
            let table = extra_data
                .get(19..21 + usize::from(channels))
                .ok_or_else(|| damaged("channel mapping table is cut short"))?;
            (table[0], table[1], table[2..].to_vec())
        };
        let decoded = u16::from(streams) + u16::from(coupled_streams);
        if streams == 0 || coupled_streams > streams || decoded > 255 {
            return Err(damaged(&format!(
                "setup data has {coupled_streams} coupled streams of {streams}"
            )));
        }
        if mapping
            .iter()
            .any(|&index| index != SILENT && u16::from(index) >= decoded)
        {
            return Err(damaged("channel mapping names a channel that is not there"));
        }
        Ok(OpusHead {
            version,
            channels,
            pre_skip: u16::from_le_bytes([extra_data[10], extra_data[11]]),
            input_sample_rate: u32::from_le_bytes([
                extra_data[12],
                extra_data[13],
                extra_data[14],
                extra_data[15],
            ]),
            output_gain: i16::from_le_bytes([extra_data[16], extra_data[17]]),
            mapping_family,
            streams,
            coupled_streams,
            mapping,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(21 + self.mapping.len());
        bytes.extend_from_slice(MAGIC);
        bytes.push(self.version);
        bytes.push(self.channels);
        bytes.extend_from_slice(&self.pre_skip.to_le_bytes());
        bytes.extend_from_slice(&self.input_sample_rate.to_le_bytes());
        bytes.extend_from_slice(&self.output_gain.to_le_bytes());
        bytes.push(self.mapping_family);
        if self.mapping_family != 0 {
            bytes.push(self.streams);
            bytes.push(self.coupled_streams);
            bytes.extend_from_slice(&self.mapping);
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 5.1 as encoders write it, 312 samples of pre-skip, -1.5 dB.
    const SURROUND: [u8; 27] = [
        b'O', b'p', b'u', b's', b'H', b'e', b'a', b'd', 1, 6, 0x38, 0x01, 0x44, 0xac, 0, 0, 0x80,
        0xfe, 1, 4, 2, 0, 4, 1, 2, 3, 5,
    ];

    #[test]
    fn reads_and_writes_the_setup_data() {
        let head = OpusHead::parse(&SURROUND).unwrap();
        assert_eq!(
            head,
            OpusHead {
                version: 1,
                channels: 6,
                pre_skip: 312,
                input_sample_rate: 44100,
                output_gain: -384,
                mapping_family: 1,
                streams: 4,
                coupled_streams: 2,
                mapping: vec![0, 4, 1, 2, 3, 5],
            }
        );
        assert_eq!(head.to_bytes(), SURROUND);

        // Family 0 has no table: it follows from the channels.
        for channels in [1, 2] {
            let mut simple = SURROUND[..19].to_vec();
            simple[9] = channels;
            simple[18] = 0;
            let head = OpusHead::parse(&simple).unwrap();
            assert_eq!((head.streams, head.coupled_streams), (1, channels - 1));
            assert_eq!(head.mapping, [0, 1][..usize::from(channels)]);
            assert_eq!(head.to_bytes(), simple);
        }
    }

    #[test]
    fn refuses_bad_setup_data() {
        let change = |at: usize, value: u8| {
            let mut data = SURROUND;
            data[at] = value;
            OpusHead::parse(&data)
        };
        // A later minor version is fine; a major one is not.
        assert!(change(8, 15).is_ok());
        assert!(change(8, 16).is_err());
        assert!(change(0, b'o').is_err());
        // Channels: none, more than family 1 has, or two for family 0.
        assert!(change(9, 0).is_err());
        assert!(change(9, 9).is_err());
        assert!(change(18, 0).is_err());
        assert!(change(18, 2).is_err());
        // Streams: none, more coupled ones than there are, or too many channels.
        assert!(change(19, 0).is_err());
        assert!(change(20, 5).is_err());
        assert!(change(19, 254).is_err());
        // Channel 6 is one more than the six there are; 255 is silence.
        assert!(change(26, 6).is_err());
        assert!(change(26, 255).is_ok());
        for size in [0, 8, 18, 19, 20, 26] {
            assert!(OpusHead::parse(&SURROUND[..size]).is_err(), "{size}");
        }
    }
}
