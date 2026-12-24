//! Encoding PCM into a native FLAC stream: `fLaC`, a STREAMINFO block with
//! the real MD5, sizes and sample count, then fixed-size frames of 4096
//! samples (the last one shorter).
//!
//! Each subframe is coded every way worth trying, and the smallest kept:
//! CONSTANT, VERBATIM, FIXED orders 0 to 4, and LPC orders 1 to 12 found by
//! Levinson-Durbin on the Welch-windowed autocorrelation. Stereo frames try
//! all four channel assignments.

use super::bits::BitWriter;
use super::crc::crc16;
use super::decoder::update_md5;
use super::frame::{self, ChannelAssignment};
use super::md5::Md5;
use super::metadata::{StreamInfo, BLOCK_STREAMINFO, MARKER, STREAMINFO_LEN};
use super::residual;
use super::subframe::{self, Coding, Encoded};
use super::{lpc, sample_range, PcmBlock};
use crate::Error;

/// Samples per channel in every frame but the last.
pub const BLOCK_SIZE: usize = 4096;
/// Highest FIXED predictor order the format has.
const MAX_FIXED_ORDER: usize = 4;
/// Highest LPC order the encoder tries.
pub const MAX_LPC_ORDER: usize = 12;

fn bad(message: impl Into<String>) -> Error {
    Error::Encode(message.into())
}

/// Builds a FLAC stream in memory from pushed blocks.
pub struct FlacEncoder {
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u8,
    /// Interleaved samples not yet making a whole frame.
    pending: Vec<i32>,
    /// Encoded frames so far.
    frames: Vec<u8>,
    md5: Md5,
    total_samples: u64,
    frame_number: u64,
    min_frame_size: u32,
    max_frame_size: u32,
    /// The analysis window for the last block length seen.
    window: Vec<f64>,
}

impl FlacEncoder {
    /// An encoder for 1 to 8 channels of 8-, 16- or 24-bit samples.
    pub fn new(channels: u16, sample_rate: u32, bits_per_sample: u8) -> Result<Self, Error> {
        if !(1..=8).contains(&channels) {
            return Err(bad(format!(
                "FLAC holds 1 to 8 channels, not {channels}"
            )));
        }
        if !matches!(bits_per_sample, 8 | 16 | 24) {
            return Err(bad(format!(
                "the FLAC encoder takes 8-, 16- or 24-bit samples, not {bits_per_sample}-bit"
            )));
        }
        if sample_rate == 0 || sample_rate > 0xF_FFFF {
            return Err(bad(format!(
                "FLAC sample rate {sample_rate} is outside 1 to 1048575 Hz"
            )));
        }
        Ok(FlacEncoder {
            channels,
            sample_rate,
            bits_per_sample,
            pending: Vec::new(),
            frames: Vec::new(),
            md5: Md5::new(),
            total_samples: 0,
            frame_number: 0,
            min_frame_size: u32::MAX,
            max_frame_size: 0,
            window: Vec::new(),
        })
    }

    /// Adds samples, which must match the encoder's channels, rate and
    /// sample size, and encodes every whole frame they complete.
    pub fn push(&mut self, block: &PcmBlock) -> Result<(), Error> {
        if block.channels != self.channels
            || block.sample_rate != self.sample_rate
            || block.bits_per_sample != self.bits_per_sample
        {
            return Err(bad(format!(
                "block of {} channels at {} Hz, {}-bit, pushed to an encoder for {} channels at {} Hz, {}-bit",
                block.channels,
                block.sample_rate,
                block.bits_per_sample,
                self.channels,
                self.sample_rate,
                self.bits_per_sample
            )));
        }
        let channels = usize::from(self.channels);
        if !block.samples.len().is_multiple_of(channels) {
            return Err(bad("block does not hold a whole number of samples per channel"));
        }
        let (low, high) = sample_range(u32::from(self.bits_per_sample));
        if let Some(s) = block
            .samples
            .iter()
            .find(|&&s| !(low..=high).contains(&i64::from(s)))
        {
            return Err(bad(format!(
                "sample {s} does not fit in {} bits",
                self.bits_per_sample
            )));
        }
        update_md5(&mut self.md5, &block.samples, self.bits_per_sample);
        self.total_samples += (block.samples.len() / channels) as u64;
        self.pending.extend_from_slice(&block.samples);
        let frame_len = BLOCK_SIZE * channels;
        let whole = self.pending.len() / frame_len * frame_len;
        if whole > 0 {
            let pending = std::mem::take(&mut self.pending);
            for chunk in pending[..whole].chunks_exact(frame_len) {
                self.encode_frame(chunk);
            }
            self.pending = pending[whole..].to_vec();
        }
        Ok(())
    }

    /// Encodes what is left and returns the whole stream.
    pub fn finish(mut self) -> Result<Vec<u8>, Error> {
        if !self.pending.is_empty() {
            let pending = std::mem::take(&mut self.pending);
            self.encode_frame(&pending);
        }
        if self.total_samples >= 1 << 36 {
            return Err(bad("too many samples for STREAMINFO's 36-bit count"));
        }
        let info = StreamInfo {
            min_block_size: BLOCK_SIZE as u16,
            max_block_size: BLOCK_SIZE as u16,
            min_frame_size: if self.frame_number == 0 { 0 } else { self.min_frame_size },
            max_frame_size: self.max_frame_size,
            sample_rate: self.sample_rate,
            channels: self.channels as u8,
            bits_per_sample: self.bits_per_sample,
            total_samples: self.total_samples,
            md5: self.md5.finish(),
        };
        let mut out = Vec::with_capacity(MARKER.len() + 4 + STREAMINFO_LEN + self.frames.len());
        out.extend_from_slice(MARKER);
        // The only metadata block, so marked last.
        out.extend_from_slice(&[0x80 | BLOCK_STREAMINFO, 0, 0, STREAMINFO_LEN as u8]);
        out.extend_from_slice(&info.to_bytes());
        out.extend_from_slice(&self.frames);
        Ok(out)
    }

    fn encode_frame(&mut self, interleaved: &[i32]) {
        let channels = usize::from(self.channels);
        let block_size = interleaved.len() / channels;
        let bits = u32::from(self.bits_per_sample);
        let planes: Vec<Vec<i32>> = (0..channels)
            .map(|c| interleaved.iter().skip(c).step_by(channels).copied().collect())
            .collect();

        // The subframes to write: their samples, sample size and coding.
        let mut chosen: Vec<(Vec<i32>, u32, Encoded)> = Vec::with_capacity(channels);
        let assignment;
        if let [left, right] = &planes[..] {
            let side: Vec<i32> = left.iter().zip(right).map(|(l, r)| l - r).collect();
            let mid: Vec<i32> = left.iter().zip(right).map(|(l, r)| (l + r) >> 1).collect();
            let e_left = self.encode_subframe(left, bits);
            let e_right = self.encode_subframe(right, bits);
            let e_side = self.encode_subframe(&side, bits + 1);
            let e_mid = self.encode_subframe(&mid, bits);
            let options = [
                (ChannelAssignment::Independent(2), e_left.bits + e_right.bits),
                (ChannelAssignment::LeftSide, e_left.bits + e_side.bits),
                (ChannelAssignment::RightSide, e_side.bits + e_right.bits),
                (ChannelAssignment::MidSide, e_mid.bits + e_side.bits),
            ];
            let best = options
                .iter()
                .min_by_key(|(_, size)| *size)
                .expect("four options")
                .0;
            assignment = best;
            let (first, second) = match best {
                ChannelAssignment::LeftSide => ((left.clone(), bits, e_left), (side, bits + 1, e_side)),
                ChannelAssignment::RightSide => ((side, bits + 1, e_side), (right.clone(), bits, e_right)),
                ChannelAssignment::MidSide => ((mid, bits, e_mid), (side, bits + 1, e_side)),
                ChannelAssignment::Independent(_) => {
                    ((left.clone(), bits, e_left), (right.clone(), bits, e_right))
                }
            };
            chosen.push(first);
            chosen.push(second);
        } else {
            assignment = ChannelAssignment::Independent(self.channels as u8);
            for plane in &planes {
                let encoded = self.encode_subframe(plane, bits);
                chosen.push((plane.clone(), bits, encoded));
            }
        }

        let mut header = Vec::with_capacity(16);
        frame::write_header(
            self.frame_number,
            block_size as u32,
            self.sample_rate,
            assignment,
            self.bits_per_sample,
            &mut header,
        );
        let mut writer = BitWriter::new();
        for &byte in &header {
            writer.write(u32::from(byte), 8);
        }
        for (samples, sample_bits, encoded) in &chosen {
            subframe::write(&mut writer, encoded, samples, *sample_bits);
        }
        let mut bytes = writer.into_bytes();
        let crc = crc16(&bytes);
        bytes.extend_from_slice(&crc.to_be_bytes());

        let size = bytes.len() as u32;
        self.min_frame_size = self.min_frame_size.min(size);
        self.max_frame_size = self.max_frame_size.max(size);
        self.frames.extend_from_slice(&bytes);
        self.frame_number += 1;
    }

    /// The smallest coding found for one channel of a frame.
    fn encode_subframe(&mut self, samples: &[i32], bits: u32) -> Encoded {
        let n = samples.len();
        let first = samples[0];
        if samples.iter().all(|&s| s == first) {
            return Encoded {
                coding: Coding::Constant(first),
                wasted: 0,
                bits: 8 + u64::from(bits),
            };
        }
        // Low bits that are zero in every sample need not be stored.
        let wasted = samples
            .iter()
            .fold(0, |acc, &s| acc | s)
            .trailing_zeros()
            .min(bits - 1);
        let coded_bits = bits - wasted;
        let shifted: Vec<i32> = samples.iter().map(|&s| s >> wasted).collect();
        let header_bits = 8 + u64::from(wasted);
        let warmup_bits = |order: usize| order as u64 * u64::from(coded_bits);

        let mut best = Encoded {
            coding: Coding::Verbatim,
            wasted,
            bits: header_bits + warmup_bits(n),
        };
        for order in 0..=MAX_FIXED_ORDER.min(n - 1) {
            let residual = fixed_residual(&shifted, order);
            let plan = residual::plan(&residual, order);
            let size = header_bits + warmup_bits(order) + plan.bits;
            if size < best.bits {
                best = Encoded {
                    coding: Coding::Fixed {
                        order,
                        residual,
                        plan,
                    },
                    wasted,
                    bits: size,
                };
            }
        }

        let max_order = MAX_LPC_ORDER.min(n / 2);
        if max_order == 0 {
            return best;
        }
        if self.window.len() != n {
            self.window = lpc::welch_window(n);
        }
        let autoc = lpc::autocorrelation(&shifted, &self.window, max_order);
        let precision = lpc_precision(n);
        for predictor in lpc::levinson_durbin(&autoc, max_order) {
            let order = predictor.len();
            let (coefs, shift) = lpc::quantize(&predictor, precision);
            if coefs.iter().all(|&c| c == 0) {
                continue;
            }
            let Some(residual) = lpc::residual(&shifted, &coefs, shift) else {
                continue;
            };
            let plan = residual::plan(&residual, order);
            let size = header_bits
                + warmup_bits(order)
                + 4
                + 5
                + order as u64 * u64::from(precision)
                + plan.bits;
            if size < best.bits {
                best = Encoded {
                    coding: Coding::Lpc {
                        coefs,
                        precision,
                        shift,
                        residual,
                        plan,
                    },
                    wasted,
                    bits: size,
                };
            }
        }
        best
    }
}

/// Coefficient precision for a block of `n` samples: 15 bits for full
/// blocks, fewer for short ones, where the coefficients' own cost weighs
/// more against the residual they save.
fn lpc_precision(n: usize) -> u32 {
    (n.max(1).ilog2() + 4).clamp(7, 15)
}

/// Residual under the FIXED predictor of `order`, from sample `order` on.
fn fixed_residual(samples: &[i32], order: usize) -> Vec<i32> {
    (order..samples.len())
        .map(|i| {
            let s = |back: usize| i64::from(samples[i - back]);
            let prediction = match order {
                0 => 0,
                1 => s(1),
                2 => 2 * s(1) - s(2),
                3 => 3 * s(1) - 3 * s(2) + s(3),
                _ => 4 * s(1) - 6 * s(2) + 4 * s(3) - s(4),
            };
            // Samples are at most 25 bits, so an order-4 residual stays
            // within 29.
            (s(0) - prediction) as i32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::decoder::FlacReader;
    use super::*;

    fn round_trip(channels: u16, bits: u8, samples: Vec<i32>) -> Vec<u8> {
        let block = PcmBlock {
            samples,
            channels,
            sample_rate: 44_100,
            bits_per_sample: bits,
        };
        let mut encoder = FlacEncoder::new(channels, 44_100, bits).unwrap();
        encoder.push(&block).unwrap();
        let bytes = encoder.finish().unwrap();
        let mut reader = FlacReader::new(&bytes).unwrap();
        let mut decoded = Vec::new();
        while let Some(b) = reader.next_block().unwrap() {
            decoded.extend(b.samples);
        }
        assert_eq!(decoded, block.samples);
        bytes
    }

    #[test]
    fn short_and_odd_blocks_round_trip() {
        round_trip(1, 16, vec![5]);
        round_trip(2, 16, vec![1, -1, 2, -2, 3, -3]);
        round_trip(1, 8, (0..4100).map(|i| (i % 256) - 128).collect());
        round_trip(3, 24, (0..3 * 5000).map(|i| (i * 977) % 16_000_000 - 8_000_000).collect());
        // Wasted bits: 16-bit samples that are multiples of 8.
        round_trip(1, 16, (0..9000).map(|i| ((i * 37) % 4000 - 2000) * 8).collect());
        // Full-scale noise, where VERBATIM wins.
        let mut x = 12_345u32;
        let noise = (0..8192)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (x >> 16) as i32 - 32_768
            })
            .collect();
        round_trip(2, 16, noise);
    }

    #[test]
    fn out_of_range_and_mismatched_blocks_are_refused() {
        let mut encoder = FlacEncoder::new(1, 8_000, 8).unwrap();
        let block = PcmBlock {
            samples: vec![128],
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: 8,
        };
        assert!(encoder.push(&block).is_err());
        let block = PcmBlock {
            samples: vec![1],
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: 16,
        };
        assert!(encoder.push(&block).is_err());
        assert!(FlacEncoder::new(2, 48_000, 32).is_err());
        assert!(FlacEncoder::new(9, 48_000, 16).is_err());
        assert!(FlacEncoder::new(2, 0, 16).is_err());
    }
}
