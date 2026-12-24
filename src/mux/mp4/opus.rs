//! Opus in MP4: the `dOps` box, packet lengths and the roll distance.
//!
//! This crate's `extra_data` for Opus is an `OpusHead` (RFC 7845, section
//! 5.1), as Matroska keeps it. `dOps` holds the same fields, but big-endian
//! and with its own version number.

use crate::Error;

/// Opus always counts time in 48 kHz samples, whatever went in.
pub(crate) const RATE: u32 = 48_000;
/// What a decoder needs to hear before its output is right: 80 ms.
const PRE_ROLL: u32 = RATE / 1000 * 80;
/// The longest an Opus packet may be: 120 ms.
const MAX_PACKET: u32 = RATE / 1000 * 120;

/// How long almost every encoder makes a packet: 20 ms.
pub(crate) const USUAL_PACKET: u32 = RATE / 1000 * 20;

/// The setup data that `OpusHead` and `dOps` both hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OpusConfig {
    pub(crate) channels: u8,
    /// Samples to drop from the start of the decoder's output.
    pub(crate) pre_skip: u16,
    input_sample_rate: u32,
    output_gain: i16,
    mapping_family: u8,
    /// Stream count, coupled stream count and one entry per channel. Empty in
    /// mapping family 0, which is mono or stereo in one stream.
    mapping: Vec<u8>,
}

impl OpusConfig {
    pub(crate) fn from_head(head: &[u8]) -> Result<Self, Error> {
        let bad = |what: &str| Error::Mux(format!("invalid OpusHead: {what}"));
        if head.len() < 19 || &head[..8] != b"OpusHead" {
            return Err(bad("it needs 19 bytes that start with \"OpusHead\""));
        }
        // The upper four bits change when the layout does.
        if head[8] & 0xf0 != 0 {
            return Err(bad(&format!("version {} is not supported", head[8])));
        }
        let config = OpusConfig {
            channels: head[9],
            pre_skip: u16::from_le_bytes([head[10], head[11]]),
            input_sample_rate: u32::from_le_bytes([head[12], head[13], head[14], head[15]]),
            output_gain: i16::from_le_bytes([head[16], head[17]]),
            mapping_family: head[18],
            mapping: mapping(head[18], head[9], &head[19..]).map_err(bad)?,
        };
        Ok(config)
    }

    /// From the body of a `dOps` box.
    pub(crate) fn from_dops(body: &[u8]) -> Result<Self, Error> {
        let bad = |what: &str| Error::Demux(format!("invalid dOps box: {what}"));
        if body.len() < 11 {
            return Err(bad("it is too short"));
        }
        if body[0] != 0 {
            return Err(bad(&format!("version {} is not supported", body[0])));
        }
        Ok(OpusConfig {
            channels: body[1],
            pre_skip: u16::from_be_bytes([body[2], body[3]]),
            input_sample_rate: u32::from_be_bytes([body[4], body[5], body[6], body[7]]),
            output_gain: i16::from_be_bytes([body[8], body[9]]),
            mapping_family: body[10],
            mapping: mapping(body[10], body[1], &body[11..]).map_err(bad)?,
        })
    }

    pub(crate) fn to_head(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(19 + self.mapping.len());
        out.extend_from_slice(b"OpusHead");
        out.push(1); // version
        out.push(self.channels);
        out.extend_from_slice(&self.pre_skip.to_le_bytes());
        out.extend_from_slice(&self.input_sample_rate.to_le_bytes());
        out.extend_from_slice(&self.output_gain.to_le_bytes());
        out.push(self.mapping_family);
        out.extend_from_slice(&self.mapping);
        out
    }

    /// The body of a `dOps` box.
    pub(crate) fn to_dops(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(11 + self.mapping.len());
        out.push(0); // version
        out.push(self.channels);
        out.extend_from_slice(&self.pre_skip.to_be_bytes());
        out.extend_from_slice(&self.input_sample_rate.to_be_bytes());
        out.extend_from_slice(&self.output_gain.to_be_bytes());
        out.push(self.mapping_family);
        out.extend_from_slice(&self.mapping);
        out
    }

    /// What the sample entry's `channelcount` holds: the number of streams
    /// plus the number of those that are stereo.
    pub(crate) fn coded_channels(&self) -> u16 {
        match self.mapping.as_slice() {
            [streams, coupled, ..] => u16::from(*streams) + u16::from(*coupled),
            _ => u16::from(self.channels),
        }
    }
}

/// The channel mapping table that follows the fixed fields.
fn mapping(family: u8, channels: u8, rest: &[u8]) -> Result<Vec<u8>, &'static str> {
    if channels == 0 {
        return Err("it has no channels");
    }
    if family == 0 {
        if channels > 2 {
            return Err("mapping family 0 holds at most two channels");
        }
        return Ok(Vec::new());
    }
    rest.get(..2 + usize::from(channels))
        .map(<[u8]>::to_vec)
        .ok_or("its channel mapping table is too short")
}

/// How long one Opus packet plays, in 48 kHz samples, from its first bytes
/// (RFC 6716, section 3.1). `None` when they are not a legal packet's.
pub(crate) fn packet_duration(packet: &[u8]) -> Option<u32> {
    let toc = *packet.first()?;
    let frame = match toc >> 3 {
        // SILK: 10, 20, 40 or 60 ms.
        config @ 0..=11 => [480, 960, 1920, 2880][usize::from(config % 4)],
        // Hybrid: 10 or 20 ms.
        config @ 12..=15 => [480, 960][usize::from(config % 2)],
        // CELT: 2.5, 5, 10 or 20 ms.
        config => [120, 240, 480, 960][usize::from(config % 4)],
    };
    let frames = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => u32::from(packet.get(1)? & 0x3f),
    };
    let duration = frame * frames;
    (1..=MAX_PACKET).contains(&duration).then_some(duration)
}

/// How many packets before a random access point must be decoded so that 80 ms
/// go by, when no packet is shorter than `shortest`.
pub(crate) fn roll_packets(shortest: u32) -> u16 {
    // At least 2.5 ms a packet, so this is 32 at most.
    PRE_ROLL.div_ceil(shortest.clamp(120, MAX_PACKET)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: [u8; 19] = [
        b'O', b'p', b'u', b's', b'H', b'e', b'a', b'd', 1, 2, 0x38, 0x01, 0x80, 0xbb, 0, 0, 0xfe,
        0xff, 0,
    ];

    #[test]
    fn head_and_dops_hold_the_same_fields_in_opposite_byte_orders() {
        let config = OpusConfig::from_head(&HEAD).unwrap();
        assert_eq!((config.channels, config.pre_skip), (2, 312));
        assert_eq!(config.coded_channels(), 2);
        let dops = [0, 2, 0x01, 0x38, 0, 0, 0xbb, 0x80, 0xff, 0xfe, 0];
        assert_eq!(config.to_dops(), dops);
        let back = OpusConfig::from_dops(&dops).unwrap();
        assert_eq!(back, config);
        assert_eq!(back.to_head(), HEAD);
    }

    #[test]
    fn a_surround_table_is_kept() {
        let mut head = HEAD.to_vec();
        head[9] = 6;
        head[18] = 1;
        assert!(OpusConfig::from_head(&head).is_err(), "no table");
        head.extend_from_slice(&[4, 2, 0, 4, 1, 2, 3, 5]);
        let config = OpusConfig::from_head(&head).unwrap();
        assert_eq!(config.coded_channels(), 6);
        assert_eq!(config.to_dops()[11..], [4, 2, 0, 4, 1, 2, 3, 5]);
        assert_eq!(
            OpusConfig::from_dops(&config.to_dops()).unwrap().to_head(),
            head
        );
    }

    #[test]
    fn broken_setup_data_is_refused() {
        assert!(OpusConfig::from_head(&HEAD[..18]).is_err());
        let mut head = HEAD;
        head[8] = 0x10;
        assert!(OpusConfig::from_head(&head).is_err(), "version 16");
        let mut head = HEAD;
        head[9] = 0;
        assert!(OpusConfig::from_head(&head).is_err(), "no channels");
        let mut head = HEAD;
        head[9] = 3;
        assert!(OpusConfig::from_head(&head).is_err(), "3 in family 0");
        assert!(OpusConfig::from_dops(&[0; 10]).is_err());
        assert!(OpusConfig::from_dops(&[1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }

    #[test]
    fn packet_lengths_come_from_the_first_bytes() {
        // A packet's first byte: its configuration, whether it is stereo, and
        // how many frames it has.
        let toc = |config: u8, stereo: u8, count: u8| config << 3 | stereo << 2 | count;
        assert_eq!(packet_duration(&[toc(0, 0, 0)]), Some(480));
        assert_eq!(packet_duration(&[toc(11, 0, 1)]), Some(5760));
        assert_eq!(packet_duration(&[toc(13, 0, 0)]), Some(960));
        assert_eq!(packet_duration(&[toc(16, 0, 0)]), Some(120));
        assert_eq!(packet_duration(&[toc(31, 1, 2)]), Some(1920));
        assert_eq!(packet_duration(&[toc(31, 1, 3), 6]), Some(5760));
        assert_eq!(packet_duration(&[toc(31, 1, 3), 7]), None, "140 ms");
        assert_eq!(packet_duration(&[toc(31, 1, 3), 0]), None, "no frames");
        assert_eq!(packet_duration(&[toc(31, 1, 3)]), None, "cut off");
        assert_eq!(packet_duration(&[]), None);
    }

    #[test]
    fn eighty_milliseconds_of_roll() {
        assert_eq!(roll_packets(960), 4);
        assert_eq!(roll_packets(120), 32);
        assert_eq!(roll_packets(2880), 2);
        assert_eq!(roll_packets(5760), 1);
    }
}
