//! ADTS headers for the blocks of an encoder (ISO/IEC 14496-3, subpart 4,
//! section 1.A.2).

use super::rate::Reservoir;
use super::{AacSettings, Format};
use crate::Error;

/// Bytes of a header without a CRC.
const HEADER: usize = 7;

/// Writes the header that goes before every `raw_data_block` in an `.aac`
/// file. It must see all blocks of an encoder in order: at a constant rate
/// every header also says how full the bit reservoir is.
///
/// A header takes 56 bits a frame, which come on top of the encoder's rate.
#[derive(Debug, Clone)]
pub struct AdtsHeaders {
    format: Format,
    /// `None` for a constant quality.
    reservoir: Option<Reservoir>,
}

impl AdtsHeaders {
    /// For the blocks of an encoder with these settings, and with the same
    /// errors.
    pub fn new(settings: &AacSettings) -> Result<Self, Error> {
        let format = Format::new(settings)?;
        Ok(AdtsHeaders { reservoir: Reservoir::new(settings, &format), format })
    }

    /// The header of the next block, `raw_data_block_length` bytes long.
    pub fn next(&mut self, raw_data_block_length: usize) -> [u8; HEADER] {
        // Bits in hand after this block, in units of 32 per full channel. All
        // ones means a variable rate.
        let fullness = match &mut self.reservoir {
            Some(reservoir) => {
                reservoir.spend(8 * raw_data_block_length);
                (reservoir.fill().max(0.0) / (32 * self.format.full_channels) as f64) as u32
            }
            None => 0x7ff,
        };
        // An encoder's blocks stay far below the 13 bits of the length.
        let length = (raw_data_block_length + HEADER) as u32;
        debug_assert!(length < 1 << 13);
        let (rate, channels) = (self.format.sampling_index as u32, u32::from(self.format.configuration));
        // 12 bits of sync word, MPEG-4, layer 0, no CRC; the profile LC, the
        // rate, private_bit, the channels, original, home; the copyright bits;
        // the length, the fullness, and one raw data block.
        let fields = [(0xfff1u32, 16), (1, 2), (rate, 4), (0, 1), (channels, 3), (0, 4), (length, 13), (fullness, 11), (0, 2)];
        let bits = fields.iter().fold(0u64, |bits, &(value, count)| bits << count | u64::from(value));
        let mut out = [0; HEADER];
        out.copy_from_slice(&bits.to_be_bytes()[1..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::aac::adts::AdtsReader;
    use crate::codec::aac::encoder::{AacEncoder, AacRate};

    /// The buffer fullness field of a header.
    fn fullness(h: &[u8]) -> u32 {
        (u32::from(h[5]) & 0x1f) << 6 | u32::from(h[6]) >> 2
    }

    #[test]
    fn headers_say_what_the_encoder_does() {
        for (channels, rate) in [(1, AacRate::Constant(64_000)), (6, AacRate::Constant(300_000)), (8, AacRate::Quality(0.3))] {
            let settings = AacSettings { sample_rate: 44100, channels, rate, bandwidth: None };
            let mut encoder = AacEncoder::new(settings).unwrap();
            let mut headers = AdtsHeaders::new(&settings).unwrap();
            // A tone that comes and goes moves the reservoir.
            let sound: Vec<f32> = (0..60 * 1024 * usize::from(channels))
                .map(|i| if i / 30_000 % 2 == 0 { (i as f32 * 0.1).sin() * 0.5 } else { 0.0 })
                .collect();
            let mut stream = Vec::new();
            let mut seen = Vec::new();
            for part in sound.chunks(1024 * usize::from(channels)) {
                // At most one block comes out of one frame of samples.
                let Some(block) = encoder.encode(part).unwrap().pop() else {
                    continue;
                };
                let header = headers.next(block.len());
                let full = Format::new(&settings).unwrap().full_channels;
                let units = encoder.rate.fill().map_or(0x7ff, |fill| (fill / (32 * full) as f64) as u32);
                assert_eq!(fullness(&header), units);
                seen.push(units);
                stream.extend_from_slice(&header);
                stream.extend_from_slice(&block);
            }
            assert!(rate == AacRate::Quality(0.3) || seen.iter().any(|f| *f != seen[0]), "the reservoir never moved");
            let mut reader = AdtsReader::new(&stream);
            let mut frames = 0;
            while let Some(frame) = reader.next_frame().unwrap() {
                assert_eq!(frame.header.audio_specific_config().unwrap(), encoder.audio_specific_config());
                frames += 1;
            }
            assert_eq!(frames, seen.len());
        }
    }
}
