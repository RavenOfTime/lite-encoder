//! ALAC, Apple's lossless codec: what `.m4a` files from iTunes and from CD
//! programs have if they are not AAC. Written from Apple's published
//! description of the format (`ALACMagicCookieDescription.txt` and the
//! reference code's notes, 2011).
//!
//! A packet has up to 4096 samples of each channel. A pair of channels is kept
//! as a difference and a mix of both, every channel is predicted from the
//! samples before, by a filter that learns as it goes ([`predictor`]), and what
//! is left is written with a code that follows how large the numbers are
//! ([`golomb`]).

mod bits;
pub mod decoder;
pub mod encoder;
mod golomb;
mod predictor;

pub use decoder::AlacDecoder;
pub use encoder::AlacEncoder;

use crate::Error;

/// Bytes of the setup record.
pub const SETUP_LEN: usize = 24;

/// Samples of a channel in a packet, as every encoder has them.
pub const FRAME: usize = 4096;

/// The setup record: `ALACSpecificConfig`, the "magic cookie".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Setup {
    /// Samples of a channel in every packet but the last.
    pub frame_length: u32,
    /// 16, 20, 24 or 32.
    pub bits: u8,
    /// How the code for the residuals learns.
    pub history_mult: u8,
    pub initial_history: u8,
    pub rice_limit: u8,
    pub channels: u8,
    /// Of the largest packet, or 0.
    pub max_packet: u32,
    /// Bits per second, or 0.
    pub average_rate: u32,
    pub sample_rate: u32,
}

impl Setup {
    /// What a new file gets.
    pub fn new(channels: u8, sample_rate: u32, bits: u8) -> Self {
        Setup {
            frame_length: FRAME as u32,
            bits,
            history_mult: 40,
            initial_history: 10,
            rice_limit: 14,
            channels,
            max_packet: 0,
            average_rate: 0,
            sample_rate,
        }
    }

    /// From the content of an `alac` box behind its version, or of Matroska's
    /// `CodecPrivate`. QuickTime files have two boxes around it.
    pub fn read(data: &[u8]) -> Result<Self, Error> {
        let bad = |what: &str| Error::Decode(format!("ALAC setup record {what}"));
        let mut data = data;
        for (name, length) in [(b"frma", 12), (b"alac", 12)] {
            if data.get(4..8) == Some(name) {
                data = data.get(length..).unwrap_or_default();
            }
        }
        let record: &[u8; SETUP_LEN] = data.first_chunk().ok_or_else(|| bad("is too short"))?;
        let long = |at: usize| u32::from_be_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]]);
        let setup = Setup {
            frame_length: long(0),
            bits: record[5],
            history_mult: record[6],
            initial_history: record[7],
            rice_limit: record[8],
            channels: record[9],
            max_packet: long(12),
            average_rate: long(16),
            sample_rate: long(20),
        };
        if record[4] != 0 {
            return Err(bad("is for a later version of the format"));
        }
        if !matches!(setup.bits, 16 | 20 | 24 | 32) {
            return Err(bad(&format!("has samples of {} bits", setup.bits)));
        }
        if !(1..=8).contains(&setup.channels) {
            return Err(bad(&format!("has {} channels", setup.channels)));
        }
        // Apple's own limit is 16384.
        if !(1..=1 << 16).contains(&setup.frame_length) {
            return Err(bad(&format!("has packets of {} samples", setup.frame_length)));
        }
        if !(1..=31).contains(&setup.rice_limit) {
            return Err(bad("has no usable code"));
        }
        Ok(setup)
    }

    pub fn to_bytes(self) -> [u8; SETUP_LEN] {
        let mut out = [0; SETUP_LEN];
        out[..4].copy_from_slice(&self.frame_length.to_be_bytes());
        out[5..10].copy_from_slice(&[
            self.bits,
            self.history_mult,
            self.initial_history,
            self.rice_limit,
            self.channels,
        ]);
        // The longest row of zeros, which nobody looks at.
        out[10..12].copy_from_slice(&255_u16.to_be_bytes());
        out[12..16].copy_from_slice(&self.max_packet.to_be_bytes());
        out[16..20].copy_from_slice(&self.average_rate.to_be_bytes());
        out[20..].copy_from_slice(&self.sample_rate.to_be_bytes());
        out
    }
}

/// What a part of a packet is for.
mod element {
    pub(super) const SINGLE: u32 = 0;
    pub(super) const PAIR: u32 = 1;
    pub(super) const LOW: u32 = 3;
    pub(super) const DATA: u32 = 4;
    pub(super) const FILL: u32 = 6;
    pub(super) const END: u32 = 7;
}

/// The parts of a packet for so many channels, and where each of their channels is
/// among those of a WAV file: centre first, then pairs from the front to the back.
fn elements(channels: u8) -> &'static [(u32, &'static [u8])] {
    use element::{LOW, PAIR, SINGLE};
    match channels {
        1 => &[(SINGLE, &[0])],
        2 => &[(PAIR, &[0, 1])],
        3 => &[(SINGLE, &[2]), (PAIR, &[0, 1])],
        4 => &[(SINGLE, &[2]), (PAIR, &[0, 1]), (SINGLE, &[3])],
        5 => &[(SINGLE, &[2]), (PAIR, &[0, 1]), (PAIR, &[3, 4])],
        6 => &[(SINGLE, &[2]), (PAIR, &[0, 1]), (PAIR, &[4, 5]), (LOW, &[3])],
        7 => &[(SINGLE, &[2]), (PAIR, &[0, 1]), (PAIR, &[5, 6]), (SINGLE, &[4]), (LOW, &[3])],
        // The pair next to the centre is that behind the surround pair.
        _ => &[(SINGLE, &[2]), (PAIR, &[6, 7]), (PAIR, &[0, 1]), (PAIR, &[4, 5]), (LOW, &[3])],
    }
}

/// The WAV speaker mask of so many channels, in the order that they come out of a decoder.
pub fn speaker_mask(channels: u8) -> u32 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x107,
        5 => 0x37,
        6 => 0x3f,
        7 => 0x70f,
        // Two of them stand between the centre and the front pair.
        _ => 0xff,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setups_are_read_as_they_are_written() {
        let setup = Setup { max_packet: 9_000, average_rate: 700_000, ..Setup::new(6, 96_000, 24) };
        assert_eq!(Setup::read(&setup.to_bytes()).unwrap(), setup);
        // As QuickTime files have it.
        let boxes = [&[0, 0, 0, 12][..], b"frmaalac", &[0, 0, 0, 36], b"alac", &[0; 4], &setup.to_bytes()];
        assert_eq!(Setup::read(&boxes.concat()).unwrap(), setup);
        for (at, value) in [(4, 1), (5, 17), (8, 0), (9, 0), (9, 9), (0, 1)] {
            let mut damaged = setup.to_bytes();
            damaged[at] = value;
            assert!(Setup::read(&damaged).is_err(), "{at}");
        }
        assert!(Setup::read(&[0; 23]).is_err());
    }

    #[test]
    fn every_channel_is_in_one_element() {
        for channels in 1..=8 {
            let mut places: Vec<u8> = elements(channels).iter().flat_map(|(_, places)| places.iter().copied()).collect();
            places.sort_unstable();
            assert_eq!(places, (0..channels).collect::<Vec<_>>());
            assert_eq!(speaker_mask(channels).count_ones(), channels.into());
        }
    }
}
